# Day3-3：NPU Worker 初始化、启动与响应全流程

> 本文是 **day3 系列**第三篇，回答一个完整的问题：**Worker（GPU/NPU 计算进程）是怎么被创建、初始化、启动，并在运行时响应 EngineCore 的？**
> 前置知识：`day2-1`（启动与请求流程）、`day3-1`（step）、`day3-2`（execute_model）。
>
> 核心源码：
> - `vllm/vllm/v1/executor/multiproc_executor.py`（`MultiprocExecutor` + `WorkerProc`）
> - `vllm/vllm/v1/worker/worker_base.py`（`WorkerWrapperBase` / `WorkerBase`）
> - `vllm/vllm/v1/worker/gpu_worker.py`（`Worker`）
> - `vllm-ascend/vllm_ascend/worker/model_runner_v1.py`（`NPUModelRunner`）

---

## 0. 三个进程 + 对象层级全景

vLLM 生产环境默认跑在**三个独立进程**里，这是理解后续一切的基础。

```mermaid
flowchart TB
    subgraph P1["进程 1：API Server（前端）"]
        A["FastAPI + AsyncLLM"]
    end
    subgraph P2["进程 2：EngineCore（调度脑）"]
        B["EngineCoreProc"]
        B1["Scheduler"]
        B2["MultiprocExecutor<br/>(父进程，管理 worker)"]
        B --> B1
        B --> B2
    end
    subgraph P3["进程 3：Worker × N（计算手）"]
        C["WorkerProc"]
        C1["WorkerWrapperBase"]
        C2["Worker"]
        C3["NPUModelRunner"]
        C --> C1 --> C2 --> C3
    end

    A -- "ZMQ (请求)" --> B
    B -- "MessageQueue (RPC)" --> C
    C -- "MessageQueue (响应)" --> B
```

**对象层级（Worker 进程内）**：

```
WorkerProc（进程 wrapper，跑 busy loop）
  └─ WorkerWrapperBase（懒加载 wrapper，负责生命周期）
       └─ Worker（硬件无关的 worker 基类逻辑）
            └─ NPUModelRunner（真正干活的：输入准备/前向/采样/KV cache）
```

---

## 1. Worker 进程创建与启动全流程（时序图）

这是最核心的一张图，覆盖"从 EngineCore 起来 → worker 就绪"的每一步。

```mermaid
sequenceDiagram
    autonumber
    participant EC as EngineCore(MultiprocExecutor)
    participant OS as 操作系统
    participant WM as WorkerProc.worker_main
    participant WP as WorkerProc.__init__
    participant WW as WorkerWrapperBase
    participant W as Worker
    participant MR as NPUModelRunner

    Note over EC: _init_executor()
    EC->>EC: 计算 tp/pp/pcp sizes
    EC->>EC: set_multiprocessing_worker_envs()
    EC->>EC: 建 rpc_broadcast_mq (共享内存消息队列)

    loop 每个 local_rank
        EC->>OS: WorkerProc.make_worker_process()<br/>创建 ready_pipe + death_pipe
        EC->>OS: Process(target=worker_main).start()
    end

    OS->>WM: worker_main(args)
    WM->>WM: 注册 SIGTERM/SIGINT 处理器
    WM->>WM: set_worker_net_device() 设置网络设备
    WM->>WP: WorkerProc(...)
    
    WP->>WW: WorkerWrapperBase(rpc_rank, global_rank)
    WP->>WW: wrapper.init_worker(all_kwargs)
    WW->>WW: resolve worker_cls (Worker)
    WW->>W: worker = Worker(**kwargs)   # 只存 config，不加载模型
    WW-->>WP: worker 就绪

    WP->>WW: wrapper.init_device()
    WW->>W: worker.init_device()
    W->>W: 设 device (cuda/npu)
    W->>W: init_worker_distributed_environment()<br/>初始化 NCCL/HCCL 通信组
    W->>W: 内存快照 MemorySnapshot
    W->>MR: model_runner = NPUModelRunner(vllm_config, device)
    MR->>MR: _torch_cuda_wrapper() 把 cuda→npu
    MR->>MR: super().__init__() = GPUModelRunner init
    MR->>MR: Ascend 专项初始化(sampler/attn/drafter/EPLB)
    MR-->>W: runner 就绪

    WP->>WW: wrapper.load_model()
    WW->>W: worker.load_model()
    W->>MR: model_runner.load_model()
    MR->>MR: get_model() 加载权重
    MR->>MR: drafter.load_model() (若 spec decode)
    MR->>MR: ACLGraphWrapper (若 full cudagraph)
    MR-->>W: 模型已加载

    WP->>WP: _init_message_queues() 建响应队列
    WP->>WP: enable_envs_cache()
    WP-->>WM: 返回

    WM->>EC: ready_writer.send({status: "READY", handle})
    WM->>WM: worker_busy_loop()  # 进入等待 RPC 的死循环

    EC->>EC: wait_for_ready() 收集所有 worker 的 READY
```

**关键点**：
1. **`init_worker` 只建对象不加载模型**，真正的重活（device、模型、KV cache）分阶段在 `init_device` / `load_model` / `initialize_from_config` 里做。
2. **ready_pipe / death_pipe** 是两根单向管道：ready 用于"我准备好了"信号，death 用于"父进程死了没"的检测（父进程退出时子进程读 death pipe 得到 EOF）。
3. Worker 发 READY 后**立即进入 `worker_busy_loop()`** 死等 RPC，不再主动做任何事。

---

## 2. WorkerWrapperBase.init_worker() 做了什么

```python
def init_worker(self, all_kwargs: list[dict[str, Any]]) -> None:
    kwargs = all_kwargs[self.rpc_rank]
    vllm_config = kwargs["vllm_config"]
    self.vllm_config = vllm_config

    load_general_plugins()          # 加载插件

    # 解析 worker 类（字符串 → 类）
    worker_class = resolve_obj_by_qualname(parallel_config.worker_cls)

    # 可选：worker_extension_cls 动态注入（多继承扩展 collective_rpc 调用）

    # 提取 shared_worker_lock（用于 mm cache shm 模式）
    # 建立 mm_receiver_cache（多模态接收缓存）

    with set_current_vllm_config(self.vllm_config):
        self.worker = worker_class(**kwargs)   # ← 真正创建 Worker 对象
```

- `worker_cls` 是**字符串**，通过 `resolve_obj_by_qualname` 转成类，这样昇腾可以把自己的 worker 类通过配置注入（插件机制）。
- `all_kwargs` 是一个 `world_size` 长度的列表，**只有 `rpc_rank` 位置有值**，其余是空 dict。这就是"每个 wrapper 只关心自己的 rank"的设计。

---

## 3. Worker 基类初始化（WorkerBase / Worker）

### 3.1 WorkerBase.__init__（纯配置存储）

```python
def __init__(self, vllm_config, local_rank, rank, distributed_init_method, is_driver_worker):
    self.vllm_config = vllm_config
    self.model_config = vllm_config.model_config
    self.cache_config = vllm_config.cache_config
    self.lora_config = vllm_config.lora_config
    self.parallel_config = vllm_config.parallel_config
    self.scheduler_config = vllm_config.scheduler_config
    ...
    self.device = None                 # 稍后在 init_device 设置
    self.model_runner = None           # 稍后创建
```

**注意**：`__init__` 只做**配置解包**，不碰任何设备/模型。这是一个重要设计——worker 的创建非常轻量。

### 3.2 Worker.__init__（额外状态）

```python
def __init__(self, ...):
    super().__init__(...)
    torch.set_float32_matmul_precision(precision)   # 精度配置
    self.elastic_ep_executor = ElasticEPScalingExecutor(self)  # 弹性 EP
    self._sleep_saved_buffers = {}                  # sleep 模式的 buffer 备份
    ...
```

---

## 4. Worker.init_device() —— 设备 + 分布式 + ModelRunner

这是 worker 初始化的**重头戏之一**（`gpu_worker.py:315`）。

```mermaid
flowchart TD
    A["init_device()"] --> B["根据 device_type 分支"]
    B --> C["设 device: torch.device('cuda:n')"]
    C --> D["init_worker_distributed_environment()<br/>初始化 NCCL/HCCL"]
    D --> E["set_random_seed() 随机种子"]
    E --> F["gc.collect + empty_cache"]
    F --> G["MemorySnapshot 内存快照"]
    G --> H["request_memory() 计算可用显存"]
    H --> I["init_workspace_manager()"]
    I --> J["创建 model_runner"]
    J --> K["NPUModelRunner(vllm_config, device)"]
```

关键代码：

```python
# 1) 设置设备
self.device = torch.device(f"cuda:{visible_device_index}")
torch.accelerator.set_device_index(self.device)

# 2) 初始化分布式环境（NCCL buffer 在此时分配）
init_worker_distributed_environment(
    self.vllm_config, self.rank, self.distributed_init_method, self.local_rank, backend
)

# 3) 内存快照（在 NCCL 初始化后，因为 NCCL 会占内存）
gc.collect()
torch.accelerator.empty_cache()
self.init_snapshot = MemorySnapshot(device=self.device)
self.requested_memory = request_memory(init_snapshot, self.cache_config)

# 4) 创建 model runner
self.model_runner = GPUModelRunner(self.vllm_config, self.device)  # 昇腾实际是 NPUModelRunner
```

> **为什么内存快照要在分布式初始化之后？** 因为 NCCL/HCCL 会分配通信 buffer，如果不算进去，后面估算 KV cache 可用显存就会偏大，导致 OOM。

---

## 5. NPUModelRunner.__init__ 详解

这是昇腾定制版 runner 的构造。结构：**先做 CUDA→NPU 兼容层，再调父类，最后做 Ascend 专项**。

```mermaid
flowchart TD
    A["NPUModelRunner.__init__"] --> B["_torch_cuda_wrapper()<br/>torch.cuda.* 全部替换为 torch.npu.*"]
    B --> C["super().__init__() = GPUModelRunner.__init__<br/>（通用：buffers/输入批次/KV cache 规格等）"]
    C --> D["Ascend 专项初始化"]
    D --> D1["AscendSampler 采样器"]
    D --> D2["get_attn_backend 选注意力后端(SFA/MLA/DSA)"]
    D --> D3["各种 CPU/NPU 缓冲区<br/>(query_start_loc/group_len/positions...)"]
    D --> D4["_set_up_drafter() 推测解码 draft 器"]
    D --> D5["EPLB 动态专家并行(可选)"]
    D --> D6["NPUInputBatch 输入批次"]
```

关键点（对照源码）：

```python
# 1) CUDA→NPU 兼容：把上游 GPUModelRunner 里的 torch.cuda.* 全部替换
with _torch_cuda_wrapper():
    super().__init__(vllm_config, device)

# 2) 采样器（昇腾自己的 sampler）
self.sampler = AscendSampler()

# 3) 注意力后端（根据 MLA/SFA/稀疏等配置选）
self.attn_backend = get_attn_backend(0, self.dtype, None, use_mla=..., use_sparse=...)

# 4) 推测解码 draft 器（EAGLE/MTP/Medusa/Ngram...）
self._set_up_drafter()

# 5) 输入批次（NPUInputBatch 持有所有输入 buffer）
self.input_batch = NPUInputBatch(...)
```

> `_torch_cuda_wrapper()` 的设计很巧妙：vllm-ascend **不改上游 GPUModelRunner 源码**，而是在运行时把 `torch.cuda.Event/Stream/synchronize` 等全部动态替换成 `torch.npu.*`，让上游"以为自己在跑 CUDA"。

---

## 6. load_model() —— 加载权重

`Worker.load_model()` → `NPUModelRunner.load_model()`（`model_runner_v1.py`）。

```mermaid
flowchart TD
    A["load_model()"] --> B["get_model() 加载权重<br/>(含 LoRA/量化/EPLB 相关处理)"]
    B --> C["drafter.load_model() 加载 draft 模型(若 spec decode)"]
    C --> D["配置 EAGLE3 aux hidden states(若需要)"]
    D --> E["load_lora_model(若 LoRA)"]
    E --> F["记录 model_memory_usage"]
    F --> G{"cudagraph 需要 full 图?"}
    G -->|是| H["ACLGraphWrapper 包裹模型<br/>(昇腾图模式)"]
    G -->|否| I["结束"]
```

关键：`get_model()` 用 `DeviceMemoryProfiler` 统计**模型权重占用显存**，这个值后面 KV cache 显存规划要用。

---

## 7. KV Cache 初始化全流程（跨 EngineCore ↔ Worker）

这是初始化里**最复杂的一环**，因为它需要 EngineCore 和 Worker **来回 RPC 协作**。

```mermaid
sequenceDiagram
    autonumber
    participant EC as EngineCore
    participant EX as MultiprocExecutor
    participant W as Worker(NPUModelRunner)

    Note over EC: _initialize_kv_caches()
    EC->>EC: register_all_kvcache_specs()
    EC->>EX: get_kv_cache_specs() [RPC]
    EX->>W: 收集每层 KV cache 规格
    W-->>EC: kv_cache_specs (block_size/head_size/dtype...)

    EC->>EX: determine_available_memory() [RPC]
    EX->>W: profile_run() 用 dummy 输入跑一次前向
    W->>W: 测峰值激活内存
    W-->>EC: 可用 KV cache 显存(字节)

    EC->>EC: get_kv_cache_configs()<br/>根据可用显存 + spec 算 num_blocks
    EC->>EC: 可能 auto-fit 调整 max_model_len

    EC->>EX: initialize_from_config(kv_cache_config) [RPC]
    EX->>W: initialize_kv_cache()
    W->>W: initialize_kv_cache_tensors()<br/>真正分配 KV cache 大张量
    W->>W: bind_kv_cache() 绑定到各层
    W-->>EC: 完成

    EC->>EX: compile_or_warm_up_model() [RPC]
    EX->>W: kernel_warmup() 预热算子
    EX->>W: capture_model() 捕获 cudagraph/ACLGraph
    W-->>EC: 完成
```

**四个关键 RPC**（都在 `EngineCore._initialize_kv_caches` 里，`core.py`）：

| 步骤 | RPC 方法 | Worker 侧动作 |
|---|---|---|
| 1. 拿规格 | `get_kv_cache_specs()` | 遍历模型各层，返回 KV cache 格式 |
| 2. 测显存 | `determine_available_memory()` | `profile_run()` 跑 dummy 前向测峰值 |
| 3. 分配 | `initialize_from_config()` | `initialize_kv_cache_tensors()` 分大张量 |
| 4. 编译/预热 | `compile_or_warm_up_model()` | `kernel_warmup()` + `capture_model()` 捕获图 |

### 7.1 Worker 侧 `initialize_kv_cache()`（`model_runner_v1.py`）

```python
def initialize_kv_cache(self, kv_cache_config):
    self.kv_cache_config = kv_cache_config
    self.initialize_attn_backend(kv_cache_config)   # 初始化注意力后端
    kv_caches = self.initialize_kv_cache_tensors(kv_cache_config)  # 分大张量
    # 绑定 KV cache 到每层(deepseek_v4 特殊处理 / 通用 bind_kv_cache)
    ...
```

昇腾特殊点：KV cache 是 `int8` 原始字节分配，再通过 `.view(dtype)` 转成目标 dtype（bf16/fp16）；MLA 会拆成 nope cache（k）和 rope cache（v）两个张量；prefill disaggregation 要求地址 2MB 对齐。

### 7.2 `capture_model()` —— 图捕获（昇腾 ACLGraph）

```python
def capture_model(self) -> int:
    # 把上游 EncoderCudaGraphManager 替换成昇腾的 EncoderAclGraphManager
    with _torch_cuda_wrapper(), _replace_gpu_model_runner_function_wrapper(...):
        cuda_graph_size = GPUModelRunner.capture_model(self)
    return cuda_graph_size
```

昇腾用 **ACLGraph**（昇腾自己的图）替代 CUDA Graph，捕获时把上游的 `graph_capture` 上下文管理器替换成昇腾版本（`graph_capture` 函数，用 `torch.npu` stream）。

### 7.3 四个 RPC 在 Executor 侧的封装

这四个 RPC 在 `Executor` 基类（`vllm/vllm/v1/executor/abstract.py`）里，**全都是 `collective_rpc` 的一层薄封装**：

```python
def initialize_from_config(self, kv_cache_configs):
    self.collective_rpc("initialize_from_config", args=(kv_cache_configs,))

def compile_or_warm_up_model(self):
    compilation_times = self.collective_rpc("compile_or_warm_up_model")
    # 把 worker 进程里的编译耗时回传到主进程 config（TP>1 时主进程不编译）

def determine_available_memory(self) -> list[int]:   # 单位字节
    return self.collective_rpc("determine_available_memory")

def get_kv_cache_specs(self):
    return self.collective_rpc("get_kv_cache_spec")
```

> 注意：这几个方法返回的都是 **`list`**（每个 worker 一个元素）。`get_kv_cache_spec` 返回 `list[dict]`，`determine_available_memory` 返回 `list[int]`。EngineCore 拿到 list 后再做汇总（比如取 min）。

---

### 7.4 深度拆解：`determine_available_memory()` 的显存 profiling

这是四个 RPC 里**最复杂的一个**，决定"能用多少显存给 KV cache"。整条链路：

```mermaid
flowchart TD
    A["Worker.determine_available_memory()"] --> B["request_memory()<br/>显存利用率 × 总显存"]
    B --> C["profile_run()<br/>dummy 前向测峰值激活内存"]
    C --> D["profile_cudagraph_memory()<br/>估计 cudagraph 内存(可选)"]
    D --> E["算 available_kv_cache_memory_bytes"]
    E --> F["reserve_mm_ipc_gpu_memory()<br/>预留多模态 IPC 内存"]
    F --> G["返回可用 KV cache 字节数"]
```

#### 7.4.1 显存的三分类模型（`MemorySnapshot`）

vLLM 把一块 GPU 的显存分成三类（`mem_utils.py:109`）：

| 类别 | 含义 | 例子 |
|---|---|---|
| ① 非本实例 | 其他进程/框架占用的显存 | 别的程序、驱动 |
| ② torch 占用 | 当前实例里 PyTorch 管的显存 | 模型权重、激活张量 |
| ③ 非 torch | 当前实例里非 PyTorch 管的显存 | NCCL/HCCL buffer、attention 后端 buffer |

`MemorySnapshot.measure()` 用两个 API 采集：
```python
stats = torch.accelerator.memory_stats(device)
self.torch_peak     = stats["allocated_bytes.all.peak"]   # torch 峰值
self.torch_allocated = stats["allocated_bytes.all.current"] # torch 当前

self.free_memory, self.total_memory = torch.accelerator.get_memory_info(device)
self.cuda_memory = total_memory - free_memory            # 已用总量
self.torch_memory = torch.accelerator.memory_reserved(device)  # torch 保留量
self.non_torch_memory = cuda_memory - torch_memory       # 非 torch 量
```

#### 7.4.2 第一步：`request_memory`（显存利用率）

```python
requested_memory = math.ceil(init_snapshot.total_memory * gpu_memory_utilization)
```

- `gpu_memory_utilization` 默认 0.9，即"我最多用总显存的 90%"。
- 这是**上限**，不是实际分配量。

#### 7.4.3 第二步：`profile_run`（dummy 前向测峰值）

`GPUModelRunner.profile_run()`（`gpu_model_runner.py:6558`）：

```python
def profile_run(self):
    # 1) 多模态 encoder profiling（若支持多模态）
    # 2) 用最大 token 数跑一次 dummy 前向
    hidden_states, last_hidden_states = self._dummy_run(self.max_num_tokens, is_profile=True)
    # 3) 最后 rank 再跑一次 dummy sampler/pooler
    output = self._dummy_sampler_run(last_hidden_states)  # 或 _dummy_pooler_run
    # 4) 清理
    self._sync_device()
    del hidden_states, output
    self.encoder_cache.clear()
    gc.collect()
```

目的：**用最大 batch（`max_num_tokens`）跑一次前向，测出峰值激活内存**。这个峰值决定了 KV cache 之外还要预留多少。

> 昇腾 `NPUModelRunner.profile_run()` 会先 `eplb_warmup()`（动态专家并行预热），再调父类。

#### 7.4.4 第三步：`memory_profiling` 上下文管理器（精确计算）

`Worker.determine_available_memory()` 用 `memory_profiling` 包裹 `profile_run`：

```python
with memory_profiling(self.init_snapshot, weights_memory=model_memory_usage) as profile_result:
    self.model_runner.profile_run()
```

`memory_profiling`（`mem_utils.py:237`）在前后各测一次快照，然后算出：

```python
total_consumed = before_create.free_memory - after_profile.free_memory   # 总消耗
transient_peak_headroom = after_profile.torch_peak - after_profile.torch_allocated  # 峰值余量
non_kv_cache_memory = total_consumed + transient_peak_headroom          # 非 KV cache 内存
```

其中 `non_kv_cache_memory` 包含三块：
1. **模型权重**（`weights_memory` 直接传入）
2. **峰值激活**（profiling 期间 torch peak 的增量）
3. **非 torch 组件**（NCCL/HCCL + attention backend buffer）

#### 7.4.5 第四步：cudagraph 内存估计（可选）

```python
cudagraph_memory_estimate = self.model_runner.profile_cudagraph_memory()
```

- 用**最小 KV cache**（每序列 1 block）去捕获所有 cudagraph，测出图占多少内存。
- 受 `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` 开关控制。

#### 7.4.6 最终公式

```python
self.available_kv_cache_memory_bytes = (
    requested_memory              # 我最多用多少（利用率上限）
    - profile_result.non_kv_cache_memory   # 权重+激活+NCCL
    - cudagraph_memory_estimate_applied    # 图占的内存
)
```

**一句话**：`可用 KV cache 显存 = 显存上限 − 权重/激活/NCCL − 图内存`。算完后再 `reserve_mm_ipc_gpu_memory()` 预留多模态 IPC 内存，最后返回给 EngineCore。

```mermaid
flowchart LR
    A["总显存 × 利用率"] --> B["requested_memory"]
    B --> C["减 非KV内存(权重+激活+NCCL)"]
    C --> D["减 cudagraph 内存"]
    D --> E["= 可用 KV cache 显存"]
```

---

### 7.5 深度拆解：昇腾 KV cache 张量布局（`initialize_kv_cache_tensors`）

EngineCore 算出 `num_blocks` 后，通过 `initialize_from_config` RPC 让 worker 真正分配。昇腾版（`model_runner_v1.py`）有几个特殊布局：

```mermaid
flowchart TD
    A["_allocate_kv_cache_tensors()"] --> B["按层类型分派"]
    B --> C["MLA 注意力<br/>拆 nope(k) + rope(v) 两个张量"]
    B --> D["普通 Attention<br/>k/v 分开"]
    B --> E["SFA indexer<br/>k + scale 两个张量"]
    B --> F["Mamba<br/>conv + ssm 多个状态张量"]
    A --> G["int8 原始字节分配"]
    G --> H["_reshape_kv_cache_tensors()<br/>.view(dtype) 转目标类型"]
```

**关键点**：

1. **int8 字节分配**：所有 KV cache 先用 `torch.zeros(size, dtype=torch.int8)` 分配**原始字节**，再用 `.view(目标dtype).view(目标shape)` 转成 bf16/fp16。这样 prefill disaggregation 可以按 2MB 对齐地址。

2. **prefill disaggregation 2MB 对齐**：
```python
alignment = 2 * 1024 * 1024
if kv_transfer_config is not None:
    cache_size_aligned = size + alignment
    tensor = torch.zeros(cache_size_aligned, dtype=torch.int8)
    tensor = self._align_memory(tensor, alignment)[:size]   # 对齐后切回
```

3. **MLA（DeepSeek）nope/rope 拆分**：
```python
k_dim, v_dim = self._get_attention_kv_cache_dims(layer_name, spec)
# DeepSeek MLA: K = kv_lora_rank (nope 部分), V = qk_rope_head_dim (rope 部分)
k_cache = raw_k_tensor.view(dtype).view(k_shape)   # nope cache
v_cache = raw_v_tensor.view(dtype).view(v_shape)   # rope cache
```

4. **DeepSeek V4 特殊排序**：`initialize_kv_cache_tensors` 里对 `deepseek_v4` 模型按层索引排序后填入 `self.kv_caches`，因为 DSA 压缩注意力对层顺序敏感。

---

### 7.6 深度拆解：`compile_or_warm_up_model()`（kernel 预热 + 图捕获）

```mermaid
flowchart TD
    A["compile_or_warm_up_model()"] --> B["算 warmup_sizes<br/>(compile_sizes + cudagraph capture sizes)"]
    B --> C["对每个 size 调 _dummy_run()<br/>编译/预热该 batch size"]
    C --> D["kernel_warmup()<br/>预热/tune 各算子"]
    D --> E{"enforce_eager?"}
    E -->|否| F["capture_model()<br/>捕获 cudagraph/ACLGraph"]
    E -->|是| G["跳过图捕获"]
    F --> H["返回 CompilationTimes"]
```

关键代码（`gpu_worker.py:694`）：

```python
# 1) 编译/预热每个 size
for size in sorted(warmup_sizes, reverse=True):
    self.model_runner._dummy_run(size, skip_eplb=True, remove_lora=False)

# 2) 预热/tune kernel
kernel_warmup(self)

# 3) 捕获图（非 eager 模式）
if not self.model_config.enforce_eager:
    cuda_graph_memory_bytes = self.model_runner.capture_model()
```

- `warmup_sizes` = `compile_sizes`（用户指定）+ `cudagraph_capture_sizes`（图捕获的 batch 大小）+ 每个 compile_range 的边界。
- `enforce_eager=True` 时跳过图捕获，纯 eager 执行。
- 捕获返回 `cuda_graph_memory_bytes`（实际图内存），会与之前估计的 `cudagraph_memory_estimate` 对比打日志。

---

## 8. 运行时请求 → 响应全流程（Worker 视角）

EngineCore 与 Worker 通过**共享内存 MessageQueue**（不是 ZMQ）通信。EngineCore 侧 `collective_rpc` 广播，Worker 侧 `worker_busy_loop` 消费。

```mermaid
sequenceDiagram
    autonumber
    participant EC as EngineCore(MultiprocExecutor)
    participant MQ as MessageQueue(共享内存)
    participant WB as Worker.worker_busy_loop
    participant W as Worker
    participant MR as NPUModelRunner

    Note over EC: step() 里调 execute_model(non_block=True)
    EC->>MQ: rpc_broadcast_mq.enqueue(("execute_model", args, output_rank))

    WB->>MQ: dequeue(indefinite=True)  # 阻塞等
    MQ-->>WB: ("execute_model", scheduler_output)
    WB->>W: getattr(worker, "execute_model")(scheduler_output)
    W->>MR: model_runner.execute_model()
    MR->>MR: 准备输入 + 前向 + 算 logits
    MR-->>W: return None (logits 存入 execute_model_state)

    Note over WB: output_rank 匹配则回传
    WB->>MQ: enqueue_output(None)

    Note over EC: step() 拿到 None → 调 sample_tokens()
    EC->>MQ: rpc_broadcast_mq.enqueue(("sample_tokens", grammar_output))
    WB->>MQ: dequeue
    WB->>W: sample_tokens(grammar_output)
    W->>MR: model_runner.sample_tokens()
    MR->>MR: 取 logits + 采样 + 生成 ModelRunnerOutput
    MR-->>W: ModelRunnerOutput
    WB->>MQ: enqueue_output(ModelRunnerOutput)

    EC->>MQ: response_mq.dequeue()
    MQ-->>EC: (SUCCESS, ModelRunnerOutput)
```

### 8.1 worker_busy_loop 核心（`multiproc_executor.py`）

```python
def worker_busy_loop(self):
    while True:
        method, args, kwargs, output_rank = self.rpc_broadcast_mq.dequeue(indefinite=True)
        try:
            func = getattr(self.worker, method)      # 字符串 → 方法
            output = func(*args, **kwargs)
            if output_rank is None or self.rank == output_rank:
                self.handle_output(output)           # 回传结果
        except Exception as e:
            self.handle_output(e)                    # 异常也回传
```

**`output_rank` 机制**：只有特定 rank 需要回传结果。例如 TP=8/PP=1 时，只有最后一个 PP stage 的第一个 TP rank 才算 logits，其他 rank 的 `output_rank` 不匹配就不回传，减少通信。

### 8.2 响应怎么回 EngineCore

```python
def enqueue_output(self, output):
    if isinstance(output, AsyncModelRunnerOutput):
        output = output.get_output()        # 异步输出先等 D2H 完成
    if isinstance(output, Exception):
        result = (FAILURE, str(output))
    else:
        result = (SUCCESS, output)
    self.worker_response_mq.enqueue(result)  # 写共享内存响应队列
```

EngineCore 侧 `collective_rpc` 里的 `get_response()` 从 `response_mqs` 里 `dequeue`，拿到 `(SUCCESS, result)` 或 `(FAILURE, error)`。

---

## 9. 完整生命周期状态机

```mermaid
stateDiagram-v2
    [*] --> 进程创建: Process.start()
    进程创建 --> 对象初始化: WorkerProc.__init__
    对象初始化 --> init_worker: 只建对象
    init_worker --> init_device: 设备+分布式+runner
    init_device --> load_model: 加载权重
    load_model --> READY握手: 发 READY 信号
    READY握手 --> KV分配: initialize_from_config
    KV分配 --> 预热编译: compile_or_warm_up_model
    预热编译 --> BusyLoop: 进入死循环
    BusyLoop --> BusyLoop: 反复 execute_model/sample_tokens
    BusyLoop --> 停机: SIGTERM/death_pipe EOF
    停机 --> [*]: shutdown + 释放资源
```

---

## 10. 停机流程（Worker 侧）

```mermaid
sequenceDiagram
    participant EC as EngineCore
    participant W as Worker

    Note over EC: shutdown()
    EC->>W: 关闭 death_writer（信号子进程退出）
    W->>W: death_pipe_monitor 读到 EOF
    W->>W: shutdown_requested.set()
    W->>W: 消息队列 shutdown
    EC->>W: _ensure_worker_termination()
    Note over W: 宽限期 → SIGTERM → SIGKILL
    W->>W: worker.shutdown()（释放模型/KV cache/分布式状态）
```

要点：
1. 父进程关 `death_writer` → 子进程的 `death_pipe_monitor` 线程读到 EOF → 触发优雅退出。
2. `_ensure_worker_termination` 三级递进：**宽限期等待 → SIGTERM → SIGKILL**。
3. 子进程 finally 里 `worker.shutdown()` 释放模型权重、KV cache、销毁分布式通信组。

---

## 11. 一句话总结

> Worker 进程的生命周期是 **"轻量建对象 → 分段重初始化（device → 模型 → KV cache → 图捕获）→ READY 握手 → 死循环服务 RPC"**。`init_worker` 只搭骨架，真正的设备/模型/KV cache 由 EngineCore 通过四次 RPC（`get_kv_cache_specs` → `determine_available_memory` → `initialize_from_config` → `compile_or_warm_up_model`）驱动完成，运行时则靠共享内存 MessageQueue 的 `execute_model`/`sample_tokens` 两个核心 RPC 反复响应。
