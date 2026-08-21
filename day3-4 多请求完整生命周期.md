# Day3-4：多请求完整生命周期（端到端全景）

> 本文是 **day3 系列**收官篇，把前面所有知识点串成一条**完整链路**：多个 prompt 请求从 HTTP 进入，经过 tokenization、调度、KV 缓存分配、Worker 前向、注意力、logits、采样，最后 detokenization 流式返回。覆盖 PP/SP/DP/TP 并行、Ascend 平台切入口、量化等全貌。
>
> 前置：`day2-1`（启动）、`day2-2`（请求处理）、`day3-1`（step）、`day3-2`（execute_model）、`day3-3`（Worker 初始化）。

---

## 0. 文档定位：一条"请求流水线"横切所有模块

量化是**启动阶段**（`load_model`）完成的，运行阶段直接用低精度权重。所以总图分两段：

```mermaid
flowchart TB
    subgraph START["启动阶段（量化在这里）"]
        S1["pre_register_and_update()<br/>platform.py:261 注册量化配置类"] --> S2["load_model()<br/>按量化方法转换权重"]
        S2 --> S3["低精度权重常驻显存"]
    end

    subgraph RUN["运行阶段（请求流水线）"]
        A["HTTP 请求"] --> B["Tokenization"]
        B --> C["调度 Scheduler"]
        C --> D["KV 缓存分配"]
        D --> E["Worker 前向"]
        E --> F["注意力"]
        F --> G["logits"]
        G --> H["采样"]
        H --> I["Detokenization"]
        I --> J["流式返回"]
    end

    START --> RUN
```

本文按这条流水线，逐段深入。量化的细节见 §12。

---

## 1. 三大进程 + 并行拓扑总览

```mermaid
flowchart TB
    subgraph P1["进程1: API Server (前端)"]
        A1["FastAPI 路由"]
        A2["InputProcessor: tokenization"]
        A3["OutputProcessor: detokenization"]
        A4["AsyncLLM"]
    end
    subgraph P2["进程2: EngineCore (调度脑)"]
        B1["input_thread + input_queue"]
        B2["run_busy_loop 主循环"]
        B3["Scheduler"]
        B4["KVCacheManager"]
        B5["MultiprocExecutor"]
    end
    subgraph P3["进程3: Worker x N (计算手)"]
        C1["WorkerProc.busy_loop"]
        C2["NPUWorker"]
        C3["NPUModelRunner"]
        C4["模型 + lm_head"]
        C5["AscendSampler"]
    end

    A1 --> A2 --> A4
    A4 -- "ZMQ 请求" --> B1
    B1 --> B2 --> B3
    B3 --> B4
    B2 --> B5
    B5 -- "MessageQueue RPC" --> C1
    C1 --> C2 --> C3 --> C4
    C3 --> C5
    C5 -- "结果回传" --> B5 --> B2
    B2 -- "ZMQ 响应" --> A3 --> J["用户"]
```

---

## 2. 核心时序图（端到端，多请求）

这是全文最重要的一张图，分 **初始化阶段** 和 **运行阶段** 两大段。初始化阶段包含 platform 切换、VllmConfig 构造、量化、Scheduler/KV 缓存初始化、Worker 初始化，运行阶段展示三个并发请求 `req A / B / C` 如何被批处理。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户/客户端
    participant EA as EngineArgs/VllmConfig
    participant PLAT as 平台解析器
    participant EP as entry_points 插件系统
    participant PF as NPUPlatform
    participant REG as 量化注册表
    participant EC as EngineCore
    participant SCH as Scheduler
    participant KV as KVCacheManager
    participant BP as BlockPool
    participant EX as MultiprocExecutor
    participant WP as WorkerProc
    participant WK as NPUWorker
    participant MR as NPUModelRunner
    participant ATTN as 注意力后端
    participant PA as PagedAttention
    participant FA as FlashAttention
    participant QB as 量化 LinearMethod
    participant M as 模型 lm_head
    participant SAMP as AscendSampler
    participant API as API Server
    participant IN as InputProcessor
    participant OUT as OutputProcessor

    Note over U,PF: ========== 初始化阶段 ==========

    Note over U,EP: 0. 平台切换成 ascend（惰性加载）
    U->>EA: 首次 import vllm.platforms
    EA->>PLAT: 访问 current_platform<br/>platforms/__init__.py:280 __getattr__
    PLAT->>PLAT: resolve_current_platform_cls_qualname()<br/>platforms/__init__.py:219
    PLAT->>EP: load_plugins_by_group("vllm.platform_plugins")<br/>plugins/__init__.py:36
    EP->>EP: entry_points 发现 "ascend = vllm_ascend:register"
    EP->>EP: plugin.load() 字符串 -> register 函数
    EP->>PF: register() 调用<br/>vllm_ascend/__init__.py:73
    PF-->>EP: 返回 "vllm_ascend.platform.NPUPlatform"
    EP->>PLAT: resolve_obj_by_qualname 转成类
    PLAT->>PF: NPUPlatform() 实例化
    PF-->>PLAT: 挂到全局 _current_platform

    Note over EA,REG: 1. 量化注册
    U->>EA: vllm serve --quantization fp8
    EA->>PF: pre_register_and_update()<br/>platform.py:261
    PF->>REG: import AscendFp8Config<br/>fp8_config.py:24
    REG->>REG: @register_quantization_config<br/>quantization/__init__.py:58<br/>挂进全局方法表

    Note over EA,PF: 2. VllmConfig 构造 + 平台钩子
    EA->>EA: VllmConfig(...) 构造各子 config<br/>(Model/Cache/Parallel/Scheduler...)
    EA->>EA: VllmConfig.__post_init__()<br/>vllm.py:1578
    EA->>PF: check_and_update_config()
    PF->>PF: worker_cls = "NPUWorker"<br/>scheduler_cls 也按需替换<br/>platform.py _setup_worker_and_scheduler

    Note over EC,EX: 3. EngineCore 创建 + 启动 Worker
    EA->>EC: EngineCore.__init__()<br/>core.py:107
    EC->>EX: MultiprocExecutor 初始化<br/>multiproc_executor.py:114
    EX->>WP: make_worker_process 启动子进程<br/>multiproc_executor.py:702

    Note over WP,MR: 4. Worker 初始化 + 加载模型(量化应用)
    WP->>WP: worker_main()<br/>multiproc_executor.py:850
    WP->>WK: init_worker() 建 NPUWorker 对象
    WK->>WK: init_device()<br/>worker.py:456<br/>设备+分布式+建 ModelRunner
    WK->>MR: NPUModelRunner.__init__()
    MR->>ATTN: get_attn_backend 选后端
    WK->>WK: load_model()<br/>worker.py:696
    WK->>REG: 按量化方法查配置类
    REG-->>WK: AscendFp8Config
    WK->>QB: get_quant_method -> AscendLinearMethod<br/>method_adapters.py:34
    QB->>QB: create_weights 建低精度权重 + scale<br/>method_adapters.py:49
    QB->>QB: process_weights_after_loading<br/>算 offset/bias<br/>method_adapters.py:120
    WK->>WK: 权重 float32 -> int8/fp8<br/>低精度权重常驻显存

    Note over EC,MR: 5. KV 缓存初始化(四个 RPC)
    EC->>EC: _initialize_kv_caches()<br/>core.py:253
    EC->>MR: RPC1 get_kv_cache_specs
    MR-->>EC: KV 规格(block_size/dtype...)
    EC->>MR: RPC2 determine_available_memory
    MR-->>EC: 可用显存(字节)
    EC->>EC: get_kv_cache_configs 算 num_blocks
    EC->>MR: RPC3 initialize_from_config<br/>worker.py:967
    MR->>MR: 分配 KV cache 大张量
    EC->>MR: RPC4 compile_or_warm_up_model<br/>worker.py:721
    MR->>MR: kernel_warmup + capture ACLGraph

    Note over EC,KV: 6. Scheduler + KVCacheManager 初始化
    EC->>SCH: Scheduler.__init__()<br/>scheduler.py:70
    SCH->>KV: KVCacheManager.__init__()<br/>scheduler.py:277 -> kv_cache_manager.py:119
    KV->>KV: 建 block 池 / 前缀缓存 / 指标收集
    SCH-->>EC: scheduler 就绪

    Note over WP,EC: 7. READY 握手 + 进入主循环
    WP-->>EC: READY 信号
    EC->>EC: run_busy_loop()<br/>core.py:1375

    Note over U,OUT: ========== 运行阶段 ==========

    Note over U,API: 三个请求并发到达
    U->>API: POST /v1/chat/completions (A/B/C)
    API->>IN: 每个 prompt 做 tokenization
    IN->>IN: tokenizer 文本 -> token ids
    IN->>EC: ZMQ 发送 EngineCoreRequest x 3

    Note over EC: input_thread 收到 -> input_queue
    EC->>SCH: add_request(A/B/C)

    Note over EC,KV: step 阶段1: 调度(token budget + 切块 + 分配 KV)
    EC->>EC: step() 主入口<br/>core.py:583
    EC->>SCH: schedule()<br/>scheduler.py:476
    SCH->>SCH: token_budget = max_num_scheduled_tokens<br/>scheduler.py:496
    SCH->>SCH: 遍历 running 请求<br/>chunked prefill 切块<br/>num_new_tokens = min(剩余, budget, 阈值)<br/>scheduler.py:563

    Note over SCH,KV: 前缀缓存命中检查
    SCH->>KV: get_computed_blocks 查前缀缓存<br/>kv_cache_manager.py:232
    KV->>BP: get_cached_block 按 hash 查<br/>block_pool.py:203
    BP-->>KV: 命中块(或 None)
    KV->>BP: touch 命中块<br/>ref_cnt +1<br/>block_pool.py:702
    KV-->>SCH: 已计算块(comp + new_comp)

    Note over SCH,BP: 分配新块(三段式)
    SCH->>KV: allocate_slots(request, num_new_tokens)<br/>kv_cache_manager.py:347
    KV->>KV: 段1: remove_skipped_blocks<br/>释放滑动窗口外块
    KV->>KV: 段2: 处理前缀 token
    KV->>BP: 段3: allocate_new_blocks 从空闲队列取<br/>ref_cnt 0 -> 1
    BP-->>KV: 新块列表

    Note over KV,BP: 块不够 -> 抢占
    KV-->>SCH: 返回 None(空闲块不足)
    SCH->>SCH: 选抢占目标<br/>PRIORITY: max(priority,arrival_time)<br/>FCFS: running.pop()<br/>scheduler.py:642
    SCH->>SCH: _preempt_request()<br/>scheduler.py:1336
    SCH->>KV: free_request_blocks 释放块
    KV->>BP: free_blocks 逐块 ref_cnt -1<br/>无hash块 LIFO 插队头 / 有hash块 FIFO 插队尾<br/>block_pool.py:719
    BP-->>KV: 块回空闲队列
    SCH->>SCH: num_computed_tokens=0<br/>状态 PREEMPTED, 放回 waiting
    SCH->>KV: 重新 allocate_slots
    KV-->>SCH: 新块分配成功

    SCH-->>EC: SchedulerOutput<br/>(num_scheduled_tokens + block_table)

    Note over EC,EX: step 阶段2: 执行(非阻塞)
    EC->>EX: execute_model(SchedulerOutput, non_block=True)<br/>multiproc_executor.py:337
    EX->>WK: MessageQueue 广播 RPC<br/>collective_rpc multiproc_executor.py:372
    WK->>MR: model_runner.execute_model()<br/>model_runner_v1.py:1778

    Note over MR,M: step 阶段2: 执行(非阻塞) - 准备输入 + 元数据
    MR->>MR: _prepare_inputs 算 positions/logits_indices<br/>model_runner_v1.py:851
    MR->>MR: _build_attention_metadata 生成 CommonAttentionMetadata<br/>model_runner_v1.py:2848
    MR->>ATTN: MetadataBuilder.build(common)<br/>转成后端专用 attn_metadata

    Note over MR,QB: step 阶段2 前向: 注意力 + 量化 kernel
    MR->>M: _model_forward 前向<br/>model_runner_v1.py:2658
    M->>QB: 每层线性层 apply(x)<br/>method_adapters.py:136
    QB->>QB: 低精度 GEMM (w8a8/fp8)<br/>NPU 矩阵单元直接算
    M->>ATTN: 注意力层调用后端 Impl
    ATTN->>PA: 写 KV: write_to_paged_cache<br/>reshape_and_cache(paged_attn.py:32)
    ATTN->>FA: FlashAttention 分块计算 attention
    M-->>MR: hidden_states
    MR->>M: compute_logits -> logits
    MR-->>WK: return None (logits 存 execute_model_state)
    WK-->>EC: return None

    Note over EC,SAMP: step 阶段3: 采样
    EC->>EX: sample_tokens(grammar_output)
    EX->>WK: RPC
    WK->>MR: sample_tokens()<br/>model_runner_v1.py:2205
    MR->>SAMP: _sample(logits)<br/>gpu_model_runner.py:3760
    SAMP-->>MR: 采样出 token ids
    MR-->>EC: ModelRunnerOutput

    Note over EC,OUT: step 阶段4: 更新 + 回传
    EC->>SCH: update_from_output()<br/>scheduler.py:1733
    EC->>OUT: 结果 -> detokenization
    OUT->>OUT: token ids -> 文本
    OUT->>U: 流式返回 token
```

**初始化阶段 7 步速查表**：

| 步骤 | 内容 | 代码位置 |
|---|---|---|
| 0. 平台切换 | `current_platform` 惰性加载 → 插件系统发现 ascend → 实例化 NPUPlatform | `platforms/__init__.py:219/280` + `plugins/__init__.py:36` + `vllm_ascend/__init__.py:73` |
| 1. 量化注册 | `--quantization` 触发 import 配置类 | `platform.py:261` + `fp8_config.py:24` |
| 2. VllmConfig 构造 | 建各子 config + `__post_init__` 注入 worker_cls | `vllm.py:1578` + `_setup_worker_and_scheduler` |
| 3. EngineCore 创建 | 建 EngineCore + 启动 Worker 子进程 | `core.py:107` + `multiproc_executor.py:114` |
| 4. Worker 初始化 | init_device + load_model（量化应用） | `worker.py:456` + `worker.py:696` |
| 5. KV 缓存初始化 | 四个 RPC（规格→显存→分配→编译） | `core.py:253` |
| 6. Scheduler 初始化 | Scheduler + KVCacheManager 建 block 池 | `scheduler.py:70` + `kv_cache_manager.py:119` |
| 7. READY + 主循环 | 进入 busy loop | `core.py:1375` |

> **关键顺序记忆点**：`EngineCore.__init__` 里三者顺序是 **executor（启动 Worker，含 load_model 量化）→ _initialize_kv_caches（四个 RPC）→ Scheduler（含 KVCacheManager）**。

---

## 3. 请求预处理阶段（Tokenization）

**位置**：API Server 进程，`InputProcessor`。

```mermaid
flowchart LR
    A["prompt 文本"] --> B["Tokenizer"]
    B --> C["token ids 列表"]
    C --> D["EngineCoreRequest"]
    D --> E["ZMQ 发送"]
```

| 步骤 | 说明 |
|---|---|
| tokenization | 把文本切成 token id（如 "hello world" -> [1234, 5678]） |
| 构造请求 | 包上 `request_id`、`SamplingParams`、`mm_features` 等 |
| 发送 | 通过 ZMQ 发给 EngineCore 进程 |

**关键点**：tokenization 在**前端进程**做，Worker 只看到数字 id，不碰文本。

---

## 4. EngineCore 主循环 + 调度

### 4.1 主循环（`run_busy_loop`）

```mermaid
flowchart TD
    A["while 运行中"] --> B["_process_input_queue<br/>收请求"]
    B --> C["_process_engine_step"]
    C --> D["step_fn() = step()"]
    D --> E["post_step()"]
    E --> A
```

### 4.2 调度（`Scheduler.schedule`）

调度器回答一个问题：**这一 step 跑哪些请求、每个请求跑多少 token？**

```mermaid
flowchart TD
    A["schedule()"] --> B["遍历等待中的请求"]
    B --> C["判断 prefill vs decode"]
    C --> D["chunked prefill 切分"]
    D --> E["算每个请求的 token 预算"]
    E --> F["KV 缓存分配 allocate_slots"]
    F --> G["生成 SchedulerOutput"]
```

- **prefill**：新请求第一次进来，一次性/分块处理 prompt token
- **decode**：已有请求继续生成下一个 token
- **chunked prefill**：长 prompt 切成多块，和 decode 混批

---

## 5. KV Cache 生命周期与块管理（深度专题）

本节深入 vLLM V1 的 KV 缓存**内部机制**：块的分配/回收、BlockPool、前缀缓存、token budget、抢占优先级、chunked prefill。

### 5.1 核心数据结构：块（Block）与引用计数

KV 缓存的最小管理单元是 **block（块）**，每个块存固定数量 token 的 K/V。

```mermaid
flowchart TD
    A["KVCacheBlock<br/>kv_cache_utils.py:119"] --> B["block_id: 物理块号"]
    A --> C["ref_cnt: 引用计数<br/>0=空闲 可驱逐, >0=被占用"]
    A --> D["block_hash: 内容哈希<br/>前缀缓存用"]
    A --> E["is_null: 占位块标记"]
```

**引用计数 ref_cnt 是核心**：

| ref_cnt | 含义 | 状态 |
|---|---|---|
| 0 | 无请求引用 | 在空闲队列，可被分配/驱逐 |
| >0 | 被 N 个请求引用 | 在运行中，不可驱逐 |

为什么会有 >1？**前缀缓存**：多个请求共享同一个前缀时，同一个 block 被多个请求引用，ref_cnt 就是共享它的请求数。

### 5.2 BlockPool：块的分配与回收池

`BlockPool`（`block_pool.py:145`）管理所有块，核心是**两个结构**：

```mermaid
flowchart LR
    A["BlockPool"] --> B["blocks: 所有块列表<br/>预分配 num_gpu_blocks 个"]
    A --> C["free_block_queue<br/>双向链表, 按驱逐顺序"]
    A --> D["cached_block_hash_to_block<br/>哈希 -> 块映射(前缀缓存)"]
```

**空闲队列的驱逐顺序是关键**（`free_blocks`，`block_pool.py:719`）：

```python
def free_blocks(self, ordered_blocks):
    for block in ordered_blocks:
        block.ref_cnt -= 1
        if block.ref_cnt == 0:
            if block.block_hash is None:
                blocks_to_evict_first.append(block)   # 无哈希：LIFO 优先复用
            else:
                blocks_to_evict_last.append(block)    # 有哈希：FIFO 留到最后驱逐
    self.free_block_queue.prepend_n(blocks_to_evict_first)  # 插队头
    self.free_block_queue.append_n(blocks_to_evict_last)    # 插队尾
```

**两个巧妙设计**：
1. **无哈希块 LIFO（插队头）**：刚释放、没缓存价值的块优先复用，利于 GPU 局部性（相邻分配用相邻物理块）
2. **有哈希块 FIFO（插队尾）**：有前缀缓存价值的块尽量留在内存里，实现 **LRU 驱逐**——队尾的缓存块最久没用，先被驱逐

### 5.3 KVCacheManager.allocate_slots：三段式分配

这是分配的核心入口（`kv_cache_manager.py:347`），分配一个请求的新 token 块。**三段式**：

```mermaid
flowchart TD
    A["allocate_slots(request, num_new_tokens)"] --> B["段1: 释放 skipped 块<br/>滑动窗口外的块"]
    B --> C["段2: 处理前缀 token<br/>comp + new_comp + ext_comp"]
    C --> D["段3: 分配新 token 块<br/>new + lookahead"]
    D --> E{"空闲块够吗?"}
    E -->|"够"| F["分配成功, 返回新块"]
    E -->|"不够"| G["返回 None<br/>触发抢占"]
```

**block 布局**（关键抽象）：

```
| < comp > | < new_comp > | < ext_comp > | < new > | < lookahead > |
  已计算      新命中前缀      外部缓存(connector)  新算   推测解码预留
```

各字段含义：
- `comp`：请求已计算的 token（`request.num_computed_tokens`）
- `new_comp`：本步新命中的前缀缓存 token
- `ext_comp`：由 KV connector（P/D 分离）外部缓存的 token
- `new`：本步要新计算的 token
- `lookahead`：推测解码预留的 draft 块

**watermark 机制**（`kv_cache_manager.py:170`）：

```python
self.watermark_blocks = int(watermark * kv_cache_config.num_blocks)
```

水位线：**给等待/被抢占请求留的"最少空闲块"**。当有请求已调度时，新加入的 WAITING/PREEMPTED 请求分配时要额外保留 `watermark_blocks` 空闲块，避免频繁抢占抖动。

### 5.4 前缀缓存（Prefix Caching）

前缀缓存：**内容相同的 block 只算一次，多请求共享**。

```mermaid
flowchart LR
    A["请求1: '今天天气...'"] --> B["block0 hash=H1"]
    C["请求2: '今天天气很好...'"] --> D["命中 block0<br/>hash 相同, ref_cnt +1"]
    D --> E["复用 KV, 不重新计算"]
```

关键操作：
- **`get_cached_block`**（`block_pool.py:203`）：按 hash 查缓存块
- **`touch`**（`block_pool.py:702`）：命中时 ref_cnt +1，若块在空闲队列则移除
- **`cache_full_blocks`**：块写满后计算 hash 存入缓存表
- **`evict_blocks`**（`block_pool.py:745`）：驱逐缓存块（只从 hash 表移除，ref_cnt>0 的块不释放）

> 注意（`block_pool.py` 注释）：vLLM **不去重**——即使内容相同的块，也不会合并，因为要保证 block table 是 **append-only**（只增不删），否则块 ID 变化会破坏引用。

### 5.5 Token Budget 分配（调度器的"钱袋子"）

调度器用**多个预算**控制每步能跑多少 token（`scheduler.py:496`）：

```python
token_budget = self.max_num_scheduled_tokens      # 本步最多调度多少 token
input_budget = self.scheduler_config.max_num_batched_tokens  # 输入 batch 上限
draft_slots = spec.max_num_new_slots_for_drafting  # 推测解码预留
```

```mermaid
flowchart TD
    A["token_budget = max_num_scheduled_tokens"] --> B["遍历 running 请求"]
    B --> C["算该请求 num_new_tokens<br/>(剩余待算 token)"]
    C --> D["min(num_new_tokens, token_budget,<br/>input_budget - draft_slots)"]
    D --> E["还要 min(max_model_len 限制)"]
    E --> F["分配 KV block"]
    F --> G["token_budget -= num_new_tokens"]
    G --> H{"budget > 0?"}
    H -->|"是"| B
    H -->|"否"| I["本步调度结束"]
```

**多个预算的关系**：`token_budget` 限制总 token 数，`input_budget` 限制 batch 输入大小，`draft_slots` 给推测解码预留额外位置。三者取 min 决定每个请求实际能分到的 token。

### 5.6 抢占优先级（Preemption）

当 `allocate_slots` 返回 `None`（块不够）时，触发抢占——**牺牲低优先级请求，腾出 KV 块给新请求**。

```mermaid
flowchart TD
    A["allocate_slots 返回 None"] --> B{"调度策略?"}
    B -->|"PRIORITY"| C["抢占优先级最低的请求<br/>max(priority, arrival_time)"]
    B -->|"FCFS (默认)"| D["从 running 尾部 pop<br/>后进先出"]
    C --> E["_preempt_request()"]
    D --> E
    E --> F["释放 KV 块 + encoder cache"]
    F --> G["num_computed_tokens = 0"]
    G --> H["状态置 PREEMPTED"]
    H --> I["放回 waiting 队列"]
```

**抢占做了什么**（`_preempt_request`，`scheduler.py:1336`）：

```python
def _preempt_request(self, request, timestamp, drop_stale_output=False):
    self._free_request_blocks(request)     # 释放 KV 块
    self.encoder_cache_manager.free(request)
    request.status = RequestStatus.PREEMPTED
    request.num_computed_tokens = 0        # 计算进度清零
    request.num_preemptions += 1           # 抢占计数 +1
    self.waiting.prepend_request(request)  # 放回等待队列头部
```

**两个关键点**：
1. **PRIORITY 策略**：`max(r.priority, r.arrival_time)` 选"优先级最低"（数字最大表示最低优先级？看具体语义），抢占它腾位置。
2. **FCFS 策略**：`running.pop()` 从尾部抢占（最后进 running 的，通常是最新/最不重要的）。

被抢占请求**重新从头算**（`num_computed_tokens = 0`），但它的 KV 块已被释放——除非有前缀缓存，否则要重算。

### 5.7 Chunked Prefill（分块预填充）

长 prompt 如果一次性塞进 batch，会独占 token budget。**chunked prefill** 把它切成小块，和 decode 混批，提升吞吐。

```mermaid
flowchart LR
    A["长 prompt (10000 token)"] --> B["切块: long_prefill_token_threshold"]
    B --> C["chunk1 (2048 token)"]
    B --> D["chunk2 (2048 token)"]
    B --> E["chunk3 ..."]
    C --> F["和 decode 请求混批"]
    D --> F
    E --> F
```

**切块逻辑**（`scheduler.py:563`）：

```python
num_new_tokens = request.num_tokens_with_spec + ... - request.num_computed_tokens
if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
    num_new_tokens = self.scheduler_config.long_prefill_token_threshold  # 切到阈值
num_new_tokens = min(num_new_tokens, token_budget, input_budget - draft_slots)
```

**关键点**：
- `long_prefill_token_threshold` 是单次 prefill 的最大 token 数，超过就切块
- 切块后，一个请求的 prefill 分**多个 step** 完成，中间穿插其他请求的 decode
- `request.is_prefill_chunk`（`scheduler.py:1410`）标记"还在 prefill 中的请求"，`num_computed_tokens < num_tokens` 即未完成

**chunked prefill 的权衡**：

| 优点 | 缺点 |
|---|---|
| prefill 不独占 GPU，decode 延迟低 | 一个请求的 prefill 被拉长（TTFT 变高） |
| 提升整体吞吐 | 中间 KV 块要持久保留 |
| 支持超长 prompt | 实现更复杂 |

### 5.8 KV 块生命周期完整图

把一个块从生到死串起来：

```mermaid
flowchart TB
    A["BlockPool 初始化<br/>预分配 num_gpu_blocks 个块<br/>全部进 free_block_queue"] --> B["allocate_slots 分配"]
    B --> C["ref_cnt +1<br/>从空闲队列移除"]
    C --> D["写满 KV 后 cache_full_blocks<br/>算 hash 存入前缀缓存表"]
    D --> E{"被其他请求命中前缀?"}
    E -->|"是"| F["touch: ref_cnt +1<br/>共享该块"]
    E -->|"否"| G["继续被本请求用"]
    F --> H["请求结束 free_blocks<br/>ref_cnt -1"]
    G --> H
    H --> I{"ref_cnt == 0?"}
    I -->|"是, 无hash"| J["LIFO 插队头<br/>优先复用"]
    I -->|"是, 有hash"| K["FIFO 插队尾<br/>LRU 等驱逐"]
    I -->|"否(仍被共享)"| L["留在运行中"]
    J --> M["下次分配复用"]
    K --> N["内存不足时被 evict"]
```

### 5.9 一句话总结

> KV 缓存用 **block + ref_cnt** 管理：`BlockPool` 维护空闲队列（无哈希块 LIFO、有哈希块 FIFO 实现 LRU），`KVCacheManager.allocate_slots` 三段式分配（释放→前缀→新块），前缀缓存让相同前缀共享块，`token_budget`/`input_budget`/`draft_slots` 三个预算控制每步调度量，块不够时按策略抢占低优先级请求，`chunked prefill` 把长 prompt 切块与 decode 混批。

---

## 6. Worker 端执行（execute_model）

对应 `day3-2`，这里是精简版：

```mermaid
flowchart TD
    A["execute_model(scheduler_output)"] --> B["前置检查"]
    B --> C["_prepare_inputs 准备输入"]
    C --> D["_build_attention_metadata"]
    D --> E["_preprocess 组装张量"]
    E --> F["_model_forward 前向"]
    F --> G["compute_logits"]
    G --> H["存 execute_model_state"]
    H --> I["return None"]
```

---

## 7. 输入准备 + 注意力元数据生成（重点）

这是 Ascend 定制最密集的地方。

### 7.1 注意力元数据（`_build_attention_metadata`）

```mermaid
flowchart TD
    A["_build_attention_metadata"] --> B["算 query_start_loc<br/>每个请求的 token 起止位置"]
    B --> C["算 seq_lens / positions"]
    C --> D["block_table + slot_mapping<br/>KV 缓存的物理地址"]
    D --> E["判断 attn_state<br/>Prefill/Decode/ChunkedPrefill/SpecDecoding"]
    E --> F["构建 CommonAttentionMetadata"]
    F --> G["每个 KV 组调 builder.build()"]
```

| 字段 | 作用 |
|---|---|
| `query_start_loc` | 每个请求 token 在 batch 里的偏移 |
| `seq_lens` | 每个请求当前长度 |
| `block_table` | KV block 的物理地址表 |
| `slot_mapping` | 每个 token 写到哪个 KV slot |
| `attn_state` | 区分 prefill/decode 走不同 kernel |

### 7.2 注意力后端（AttentionBackend）体系

注意力后端是**可插拔的抽象**：上游定义 `AttentionBackend` 基类，各硬件实现自己的后端。它要提供三类东西。

```mermaid
flowchart TD
    A["AttentionBackend 抽象基类<br/>backends/backend.py"] --> B["Backend 类本身<br/>选型 + 声明支持的 dtype"]
    A --> C["Impl 类<br/>真正的前向计算 kernel"]
    A --> D["MetadataBuilder 类<br/>把通用元数据转成后端专用格式"]
```

| 组件 | 职责 | 昇腾实现位置 |
|---|---|---|
| Backend | 选型、声明支持 dtype/KV cache 类型 | `vllm-ascend/attention/attention_v1.py` |
| Impl | 前向计算（调用 NPU kernel） | 同上 `get_impl_cls()` |
| MetadataBuilder | 生成后端专用元数据 | 同上 `get_builder_cls()` |

**后端注册机制**（`attention_v1.py`）：

```python
# vllm-ascend/vllm_ascend/attention/attention_v1.py:57
@register_backend(AttentionBackendEnum.CUSTOM, "ASCEND")
class AscendAttentionBackend(AttentionBackend):
    @staticmethod
    def get_impl_cls(): ...      # 返回 AscendAttentionBackendImpl
    @staticmethod
    def get_builder_cls(): ...   # 返回 AscendAttentionMetadataBuilder
    @staticmethod
    def get_kv_cache_shape(): ... # 定义 KV cache 张量形状
```

同样是「**装饰器注册**」模式，和量化一致：`@register_backend` 把昇腾后端挂进全局后端表。

### 7.3 昇腾注意力后端家族（Ascend 切入口）

```mermaid
flowchart TD
    A["get_attn_backend 选型<br/>NPUModelRunner.__init__"] --> B{"模型类型 + 配置"}
    B -->|"普通 attention"| C["AscendAttentionBackend<br/>attention_v1.py:57"]
    B -->|"MLA (DeepSeek)"| D["AscendMLABackend<br/>mla_v1.py"]
    B -->|"SFA 稀疏"| E["AscendSFABackend<br/>sfa_v1.py"]
    B -->|"DSA 压缩"| F["AscendDSABackend<br/>dsa_v1.py"]
    B -->|"FA3 (训推一致)"| G["AscendFABackend<br/>fa3_v1.py"]
```

选型由 `NPUPlatform.get_attn_backend_cls`（`platform.py`）这个**平台切入口**返回类名字符串，再 `resolve_obj_by_qualname` 实例化。

| 后端 | 文件 | 适用场景 |
|---|---|---|
| `AscendAttentionBackend` | `attention_v1.py:57` | 通用 GQA/MQA |
| `AscendMLABackend` | `mla_v1.py` | DeepSeek 的 MLA 多头潜注意力 |
| `AscendSFABackend` | `sfa_v1.py` | 稀疏注意力 |
| `AscendDSABackend` | `dsa_v1.py` | DeepSeek V4 压缩注意力 |
| `AscendFABackend` | `fa3_v1.py` | FlashAttention v3 |

### 7.4 FlashAttention 与 PagedAttention

这是 vLLM 注意力高效的两个核心概念。

**FlashAttention**：解决「**显存瓶颈**」——不把整个注意力矩阵 `QK^T` 存到显存，而是**分块（tiling）+ 重计算**，在 SRAM 里算完直接出结果，显存从 O(n^2) 降到 O(n)。

```mermaid
flowchart LR
    A["Q, K, V"] --> B["分块 tiling<br/>逐块加载到 SRAM"]
    B --> C["SRAM 内算 softmax<br/>不写回完整矩阵"]
    C --> D["输出 attention 结果"]
    D --> E["显存 O(n) 而非 O(n^2)"]
```

**PagedAttention**：解决「**显存碎片**」——把 KV 缓存切成固定大小的 **block（页）**，像操作系统分页一样管理，请求不连续也能用，省显存 + 支持共享前缀。

```mermaid
flowchart LR
    A["请求的 KV"] --> B["切成 block 页"]
    B --> C["block table 记录<br/>逻辑页 -> 物理页映射"]
    C --> D["按 slot_mapping<br/>写入/读取 KV"]
```

核心实现（`vllm/vllm/v1/attention/ops/paged_attn.py:15`）：

```python
class PagedAttention:
    @staticmethod
    def write_to_paged_cache(key, value, key_cache, value_cache,
                             slot_mapping, kv_cache_dtype, ...):
        # 把新算出的 K/V 按 slot_mapping 写进分页缓存
        ops.reshape_and_cache(key, value, key_cache, value_cache,
                              slot_mapping.flatten(), kv_cache_dtype, ...)
```

- `reshape_and_cache` 是底层 kernel：把当前 token 的 K/V **追加写**进对应的物理 block
- `slot_mapping` 就是「这个 token 写到哪个物理位置」的映射（来自 §7.1 元数据）

**三者关系**：

| 技术 | 解决什么问题 | 作用层 |
|---|---|---|
| PagedAttention | KV 缓存显存碎片 + 共享 | KV 缓存管理 |
| FlashAttention | 注意力计算显存/速度 | 注意力 kernel |
| 注意力后端 | 把上面两者 + 元数据打包成可插拔实现 | 抽象层 |

### 7.5 量化 kernel 集成

量化不只是"权重转低精度"，还要在**前向时用低精度 kernel 计算**。昇腾通过 `AscendLinearMethod` 集成。

```mermaid
flowchart TD
    A["量化配置类<br/>AscendFp8Config"] --> B["get_quant_method<br/>返回 AscendLinearMethod"]
    B --> C["create_weights<br/>创建低精度权重参数 + scale"]
    C --> D["process_weights_after_loading<br/>加载后处理(算 offset/bias)"]
    D --> E["apply()<br/>前向时低精度 GEMM"]
```

核心代码（`vllm-ascend/vllm_ascend/quantization/method_adapters.py:34`）：

```python
class AscendLinearMethod(LinearMethodBase):
    """Linear method for Ascend quantization."""
    def create_weights(self, layer, ...):
        # 创建低精度权重 + per-tensor/per-channel/per-group scale

    def process_weights_after_loading(self, layer):
        # 加载后计算 weight_offset / quant_bias / deq_scale

    def apply(self, layer, x, bias=None):
        # 前向时执行低精度矩阵乘（w8a8 等）
```

`apply()` 就是每次前向真正执行的地方：它拿到低精度权重和 scale，调用昇腾 NPU 的矩阵单元做低精度 GEMM，而不是先反量化到 fp16 再算。

**量化与注意力 kernel 的呼应**：注意力后端也声明 `supported_kv_cache_dtypes`（如 fp8/int8），KV 缓存本身也可量化存储，写入时 `reshape_and_cache` 带 `kv_cache_dtype` + `k_scale/v_scale` 参数做量化写入。

### 7.6 注意力元数据生成（`_build_attention_metadata`）

这是 §7.1 的深入，重点讲「通用 → 专用」的转换链路。

```mermaid
flowchart TD
    A["_build_attention_metadata<br/>model_runner_v1.py:2255"] --> B["构造 CommonAttentionMetadata<br/>通用字段"]
    B --> C["遍历每个 KV 组"]
    C --> D["取该组的 MetadataBuilder"]
    D --> E["builder.build(common_metadata)<br/>转成后端专用格式"]
    E --> F["得到 PerLayerAttnMetadata<br/>喂给各层注意力"]
```

**关键字段的用途**：

| 字段 | 用途 | 谁消费 |
|---|---|---|
| `query_start_loc` | 每个请求 token 起止 | kernel 定位 batch 内 token |
| `seq_lens` | 每个请求当前长度 | attention 算子 |
| `block_table` | 物理 block 地址 | PagedAttention 找 KV |
| `slot_mapping` | token → 物理 slot | `reshape_and_cache` 写 KV |
| `attn_state` | prefill/decode 状态 | 选不同 kernel |

昇腾的 `AscendCommonAttentionMetadata`（`attention/utils.py`）在上游通用元数据基础上**扩展了 NPU 特有字段**（如 `_seq_lens_cpu`、`attn_state`、`decode_token_per_req` 等），builder 再把它转成后端最终格式。

---

## 8. 模型前向 + logits

```mermaid
flowchart LR
    A["input_ids + positions"] --> B["Transformer block x N"]
    B --> C["hidden_states"]
    C --> D["lm_head 线性层<br/>无激活函数"]
    D --> E["logits<br/>每个候选 token 的分数"]
```

- logits 是 `lm_head`（线性层）的输出，**不是激活函数结果**
- 之后接 softmax 变概率，再采样

---

## 9. 采样（Sample）

```mermaid
flowchart TD
    A["logits"] --> B["softmax 变概率"]
    B --> C{"采样策略"}
    C -->|"temperature=0"| D["贪心: 选最高分"]
    C -->|"temperature>0"| E["随机采样"]
    C -->|"top-p / top-k"| F["截断后采样"]
    D --> G["token id"]
    E --> G
    F --> G
```

**Ascend 采样器**：`AscendSampler`（普通）/ `AscendRejectionSampler`（推测解码）。结构化输出时先用 grammar bitmask 屏蔽不合法 token。

---

## 10. 输出 + Detokenization

```mermaid
flowchart LR
    A["token ids"] --> B["update_from_output 更新请求状态"]
    B --> C["EngineCoreOutputs 回传"]
    C --> D["OutputProcessor detokenize"]
    D --> E["token id -> 文本"]
    E --> F["流式 yield 给用户"]
```

detokenization 是 tokenization 的逆操作，同样在**前端进程**完成。

---

## 11. Ascend 平台切入口汇总

昇腾通过 `NPUPlatform` 这个**单一平台类**在多个时机插入自己的实现：

```mermaid
flowchart TD
    A["NPUPlatform 切入口"] --> B["pre_register_and_update<br/>配置前: 打补丁+加量化选项"]
    A --> C["check_and_update_config<br/>配置末: 改 worker_cls/scheduler_cls"]
    A --> D["get_attn_backend_cls<br/>选注意力后端"]
    A --> E["register_custom_kv_cache_specs<br/>注册昇腾 KV 规格"]
    A --> F["import_kernels<br/>懒加载昇腾算子"]
    A --> G["get_static_graph_wrapper_cls<br/>ACLGraph"]
```

| 切入口 | 时机 | 注入什么 |
|---|---|---|
| `pre_register_and_update` | 配置前 | monkey patch + `--quantization ascend` |
| `check_and_update_config` | 配置末 | `worker_cls = NPUWorker` |
| `get_attn_backend_cls` | runner init | MLA/SFA/DSA 后端 |
| `get_static_graph_wrapper_cls` | 图捕获 | `ACLGraphWrapper` |

---

## 12. 量化（Quantization）详解

### 12.1 一句话回顾

量化 = **用更少的 bit 存储/计算权重与激活值**，用一点精度换显存和速度。对 LLM 推理，权重量化收益最大。

```
原权重: 0.12345678 (float32, 32 bit)
量化后: 0.12        (int8 / fp8, 8 bit)   -> 显存省 4 倍
```

### 12.2 昇腾量化的完整代码链路（标注文件位置）

```mermaid
flowchart TD
    A["用户启动 --quantization fp8"] --> B["EngineArgs.quantization<br/>arg_utils.py:682 附近"]
    B --> C["pre_register_and_update()<br/>platform.py:261<br/>import 量化配置类"]
    C --> D["配置类被 @register_quantization_config 装饰<br/>quantization/__init__.py:58"]
    D --> E["写入全局 QUANTIZATION_METHODS 表<br/>quantization/__init__.py:93"]
    E --> F["resolve_quantization_config()<br/>按名字查表拿配置类"]
    F --> G["load_model() 加载权重时<br/>按量化方法做权重转换"]
    G --> H["低精度权重常驻显存<br/>推理时按需反量化计算"]
```

### 12.3 三个关键环节的代码定位

**(1) 注册装饰器 —— 上游 vLLM 提供的扩展点**

```python
# vllm/vllm/model_executor/layers/quantization/__init__.py:58
def register_quantization_config(quantization: str):
    def _wrapper(quant_config_cls):
        if quantization not in QUANTIZATION_METHODS:
            QUANTIZATION_METHODS.append(quantization)      # :93 加进全局方法表
        _CUSTOMIZED_METHOD_TO_QUANT_CONFIG[quantization] = quant_config_cls
        return quant_config_cls
    return _wrapper
```

这就是之前讲的「**导入即注册**」的落地：`@register_quantization_config("fp8")` 装饰器在 import 时执行，把方法名和配置类挂进全局表。

**(2) 昇腾的量化配置类 —— 用装饰器注册**

```python
# vllm-ascend/vllm_ascend/quantization/fp8_config.py:24
@register_quantization_config(FP8_METHOD)          # FP8_METHOD = "fp8"
class AscendFp8Config(Fp8Config):
    ...
```

```python
# vllm-ascend/vllm_ascend/quantization/compressed_tensors_config.py:57
@register_quantization_config(COMPRESSED_TENSORS_METHOD)   # "compressed-tensors"
class AscendCompressedTensorsConfig(QuantizationConfig):
    ...
```

```python
# vllm-ascend/vllm_ascend/quantization/modelslim_config.py:544
@register_quantization_config(ASCEND_QUANTIZATION_METHOD)  # "ascend"
class AscendModelSlimConfig(...):
    ...
```

**(3) 触发注册的切入口**

```python
# vllm-ascend/vllm_ascend/platform.py:261  pre_register_and_update() 里
if is_310p():
    from vllm_ascend._310p.quantization import AscendModelSlimConfig310  # noqa: F401
else:
    from vllm_ascend.quantization import (
        AscendCompressedTensorsConfig, AscendFp8Config, AscendModelSlimConfig
    )  # noqa: F401
```

`# noqa: F401` 表示"这个 import 没被用是**故意的**"——因为 import 的副作用（注册）才是目的。

### 12.4 昇腾支持的量化方法总表

| 方法名 | 配置类 | 注册位置 | 说明 |
|---|---|---|---|
| `fp8` | `AscendFp8Config` | `quantization/fp8_config.py:24` | FP8 权重+激活量化 |
| `deepseek_v4_fp8` | `AscendDeepseekV4FP8Config` | `quantization/fp8_config.py:43` | DeepSeek V4 专用 FP8 |
| `compressed-tensors` | `AscendCompressedTensorsConfig` | `quantization/compressed_tensors_config.py:57` | LLM-Compressor 格式 |
| `ascend` | `AscendModelSlimConfig` | `quantization/modelslim_config.py:544` | 昇腾模型瘦身 |

这些方法名同时声明在 `platform.py` 的类属性里（`NPUPlatform.supported_quantization`），用于 auto-detect 和 `--quantization` 选项校验。

### 12.5 昇腾量化方法实现（methods 目录）

配置类只是"登记"，真正的量化计算在 `methods/` 下的实现类：

```
vllm-ascend/vllm_ascend/quantization/methods/
├── w8a8_static.py       # 权重 int8 + 激活 int8，静态量化
├── w8a8_dynamic.py      # 权重 int8 + 激活 int8，动态量化
├── w8a8fp8_dynamic.py   # 权重 int8 + 激活 fp8
├── w8a8_mxfp8.py        # MXFP8（微缩放 FP8）
├── w4a8.py              # 权重 int4 + 激活 int8
├── w4a4_mxfp4.py        # 权重 int4 + 激活 int4
├── w4a4_flatquant.py    # FlatQuant 格式
└── ...
```

命名规则 `wXaY` = **权重 X bit + 激活 Y bit**。例如 `w4a8` = 权重 4bit、激活 8bit（更激进、更省显存但精度风险更高）。

### 12.6 量化在推理时怎么生效

```mermaid
flowchart LR
    A["低精度权重(常驻显存)"] --> B["反量化 dequant<br/>int8 -> fp16"]
    B --> C["矩阵乘法 GEMM<br/>fp16 计算"]
    C --> D["输出"]
```

- **weight-only 量化**：权重存低精度，计算时反量化回 fp16 再算（省显存，不省算力）
- **weight+activation 量化**：权重和激活都低精度，直接低精度矩阵乘（省显存又省算力，需硬件支持如 NPU 的矩阵单元）

昇腾 NPU 的 Cube 单元原生支持 fp8/int8 矩阵乘，所以 `w8a8` 这类"权重+激活都量化"在昇腾上收益尤其大。

### 12.7 量化重点时序图（启动到推理）

这张时序图聚焦"量化"这条线，从用户指定量化方法到推理时低精度计算的完整过程，标注了每个环节的代码位置。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant EA as EngineArgs
    participant PF as NPUPlatform
    participant REG as 量化注册表
    participant MC as ModelConfig
    participant LM as load_model
    participant MD as methods(wXaY)
    participant NPU as NPU 矩阵单元

    Note over U,PF: 阶段1: 指定 + 注册（启动早期）
    U->>EA: 启动 --quantization fp8
    Note right of EA: arg_utils.py:682 worker_cls 同区块
    EA->>PF: create_engine_config() 触发
    PF->>PF: pre_register_and_update()<br/>platform.py:261
    PF->>REG: import AscendFp8Config<br/>fp8_config.py:24
    Note right of REG: @register_quantization_config 装饰器<br/>quantization/__init__.py:58
    REG->>REG: QUANTIZATION_METHODS.append("fp8")<br/>quantization/__init__.py:93

    Note over EA,MC: 阶段2: 解析配置（配置构造）
    EA->>MC: resolve_quantization_config("fp8")
    MC->>REG: 查表拿 AscendFp8Config 类
    REG-->>MC: 返回配置类实例

    Note over MC,LM: 阶段3: 应用量化（load_model）
    MC->>LM: load_model() 加载权重
    LM->>LM: 按配置类选择量化方法
    LM->>MD: get_quant_method(layer)<br/>返回 w8a8 / w4a8 等实现
    MD->>MD: 权重 float32 -> int8/fp8<br/>计算 scale 缩放系数
    MD-->>LM: 低精度权重常驻显存

    Note over LM,NPU: 阶段4: 推理时使用（运行期）
    LM->>NPU: 每个 token 前向时
    NPU->>NPU: 反量化 + 低精度 GEMM<br/>Cube 单元直接算 int8/fp8
    NPU-->>LM: hidden_states / logits
```

**四个阶段总结**：

| 阶段 | 时机 | 代码位置 | 做什么 |
|---|---|---|---|
| 1. 注册 | 启动早期 | `platform.py:261` + `fp8_config.py:24` | import 时用装饰器把方法挂进全局表 |
| 2. 解析 | 配置构造 | `resolve_quantization_config` | 按名字查表拿配置类 |
| 3. 应用 | `load_model` | `get_quant_method` + `methods/` | 权重转低精度 + 算 scale |
| 4. 使用 | 运行期每次前向 | NPU Cube 单元 | 反量化 + 低精度 GEMM |

### 12.8 一句话总结

> 量化链路 = **用户 `--quantization fp8` → `pre_register_and_update` import 配置类 → `@register_quantization_config` 装饰器把它挂进全局表 → `resolve_quantization_config` 查表 → `load_model` 时按方法把权重转成低精度**。昇腾通过 4 个量化配置类（fp8 / deepseek_v4_fp8 / compressed-tensors / ascend）+ 一堆 `wXaY` 方法实现，把低精度计算下推到 NPU 的矩阵单元。

---

## 13. 并行维度 PP / SP / DP / TP

```mermaid
flowchart TB
    subgraph TP["TP 张量并行"]
        T1["单层权重切到多卡"]
    end
    subgraph PP["PP 流水线并行"]
        P1["不同层放不同卡<br/>中间张量逐级传递"]
    end
    subgraph DP["DP 数据并行"]
        D1["完整模型多副本<br/>请求分流"]
    end
    subgraph SP["SP 序列并行"]
        S1["序列维度切分<br/>Ascend FlashComm v1"]
    end
```

| 维度 | 切什么 | 通信 | 对应代码 |
|---|---|---|---|
| TP | 单层权重 | all-reduce / all-gather | `get_tp_group()` |
| PP | 层 | 中间张量 send/recv | `get_pp_group().irecv_tensor_dict` |
| DP | 模型副本 | 请求分流 + all-reduce | `get_dp_group()` |
| SP | 序列长度 | FlashComm v1 | `enable_sp()` |

**关键关系**：`world_size = tp_size x pp_size x pcp_size`（`day3-3` 讲过）。PP 非最后 rank 的 `execute_model` 返回 `IntermediateTensors` 而不是 `None`。

---

## 14. 主循环完整回顾

把整条链路压缩成一次"心跳"：

```mermaid
flowchart TD
    A["收请求"] --> B["调度 + 分 KV"]
    B --> C["提交前向(非阻塞)"]
    C --> D["等结果"]
    D --> E["采样"]
    E --> F["回传 + detokenize"]
    F --> G{"还有请求?"}
    G -->|"是"| A
    G -->|"否"| H["等待新请求"]
    H --> A
```

---

## 15. 一句话总结

> vLLM 的多请求生命周期 = **「前端 tokenize → EngineCore 调度+分 KV → Worker 前向(准备输入/注意力/logits) → 采样 → detokenize 回传」** 的流水线，靠 `step()` 这个原子操作高频循环驱动。昇腾通过 `NPUPlatform` 在「配置、worker_cls、注意力后端、算子、图」等多个切入口把自己的实现注入进来，实现不改上游源码的硬件适配。并行维度 TP/PP/DP/SP 决定"模型怎么切、请求怎么分、中间结果怎么传"。
