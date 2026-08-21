# Day2-1：vLLM V1 启动与请求处理流程

> 本文梳理 `vllm serve` 从进程启动到处理第一个请求的完整链路，覆盖三个核心进程：
> **API Server 进程**、**EngineCore 进程**、**Worker 进程**。

## 0. 三个进程与核心组件

| 进程 | 关键类/组件 | 角色 |
|---|---|---|
| API Server | `AsyncLLM`、`AsyncMPClient`、`InputProcessor`、`OutputProcessor`、`Renderer` | 异步前端：接收 HTTP、预处理、发请求、收结果 |
| EngineCore | `EngineCoreProc`、`EngineCore`、`Scheduler`、`Executor`、busy loop | 同步引擎：调度 + 驱动模型执行 |
| Worker | `WorkerProc`、`worker_main` | 真正的 GPU 推理执行者 |

它们之间不共享内存，通过 **ZMQ** 通信：
- API Server ↔ EngineCore：`ROUTER↔DEALER`（请求）、`PULL↔PUSH`（结果）
- EngineCore ↔ Worker：`multiprocessing` 进程 + RPC

---

## 1. 完整流程图（纵向）

```mermaid
flowchart TD
    subgraph S1["阶段一：启动（API Server 进程）"]
        A1["vllm serve CLI → serve.py → run_server"]
        A2["build_async_engine_client_from_engine_args"]
        A3["engine_args.create_engine_config()<br/>得到 vllm_config"]
        A4["AsyncLLM.from_vllm_config()"]
        A5["AsyncLLM.__init__"]
        A6["maybe_register_config_serialize_by_value()"]
        A7["创建 Renderer / InputProcessor / OutputProcessor"]
        A8["make_async_mp_client()"]
        A9["MPClient.__init__<br/>建 ZMQ ROUTER(input) + PULL(output)"]
        A10["launch_core_engines()"]
        A11["CoreEngineProcManager()<br/>proc.start() ★ spawn EngineCore"]
        A12["yield launch → MPClient 拿到 engine_manager"]
        A13["wait_for_engine_startup()<br/>阻塞等 HELLO→READY"]
        A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> A7 --> A8 --> A9 --> A10 --> A11 --> A12 --> A13
    end

    subgraph S2["阶段二：启动（EngineCore 进程）"]
        B1["run_engine_core()"]
        B2["EngineCoreProc.__init__"]
        B3["建 input_queue / output_queue"]
        B4["_perform_handshakes()<br/>发 HELLO、收 init 拿 ZMQ 地址"]
        B5["EngineCore.__init__"]
        B6["load_general_plugins()"]
        B7["executor_class(vllm_config)<br/>★ spawn Worker 进程"]
        B8["_initialize_kv_caches()<br/>加载权重 + 分配KV + warmup"]
        B9["创建 Scheduler"]
        B10["起 input / output IO 线程"]
        B11["发 READY 给前端"]
        B1 --> B2 --> B3 --> B4 --> B5 --> B6 --> B7 --> B8 --> B9 --> B10 --> B11
    end

    subgraph S3["阶段三：启动（Worker 进程）"]
        C1["worker_main()"]
        C2["init_device()"]
        C3["load_model() 加载权重"]
        C4["等待 execute_model RPC"]
        C1 --> C2 --> C3 --> C4
    end

    subgraph S4["阶段四：处理请求（API Server 进程）"]
        D1["HTTP 请求 → FastAPI 路由"]
        D2["OpenAI 服务层"]
        D3["AsyncLLM.generate()"]
        D4["add_request()"]
        D5["InputProcessor.process_inputs_async()<br/>tokenize → EngineCoreRequest"]
        D6["_add_request()"]
        D7["① OutputProcessor 本地登记"]
        D8["② add_request_async()<br/>ZMQ 发送"]
        D1 --> D2 --> D3 --> D4 --> D5 --> D6 --> D7
        D6 --> D8
    end

    subgraph S5["阶段五：处理请求（EngineCore 进程）"]
        E1["input 线程 recv + decode"]
        E2["preprocess_add_request()"]
        E3["input_queue.put()"]
        E4["busy loop: _process_input_queue"]
        E5["_handle_client_request → add_request"]
        E6["scheduler.add_request()"]
        E7["_process_engine_step → step()"]
        E8["scheduler.schedule()"]
        E9["model_executor.execute_model()"]
        E10["future.result() 等 Worker 返回"]
        E11["scheduler.update_from_output()"]
        E12["output_queue.put()"]
        E13["output 线程 encode + PUSH 发送"]
        E1 --> E2 --> E3 --> E4 --> E5 --> E6 --> E7 --> E8 --> E9 --> E10 --> E11 --> E12 --> E13
    end

    subgraph S6["阶段六：返回结果（API Server 进程）"]
        F1["process_outputs_socket 收 + decode"]
        F2["outputs_queue.put()"]
        F3["output_handler → OutputProcessor<br/>detokenize"]
        F4["RequestOutput → generate yield"]
        F1 --> F2 --> F3 --> F4
    end

    A11 -.->|"spawn 子进程"| B1
    B7 -.->|"spawn 子进程"| C1
    B11 -.->|"握手 READY"| A13
    D8 -.->|"ZMQ 发请求"| E1
    E9 -.->|"RPC 执行模型"| C4
    E13 -.->|"ZMQ 发结果"| F1
```

---

## 2. 三进程时序图（启动 → 处理第一个请求）

```mermaid
sequenceDiagram
    autonumber
    participant API as API Server 进程<br/>(AsyncLLM + AsyncMPClient)
    participant EC as EngineCore 进程<br/>(EngineCoreProc + busy loop)
    participant W as Worker 进程<br/>(WorkerProc)

    Note over API, W: ═══════ 阶段一：启动 ═══════

    API->>API: AsyncLLM.__init__
    API->>API: maybe_register_config_serialize_by_value()
    API->>API: 创建 Renderer / InputProcessor / OutputProcessor
    API->>API: make_async_mp_client() → MPClient.__init__
    API->>API: 建 ZMQ ROUTER(input) + PULL(output)

    Note over API, EC: spawn EngineCore 子进程
    API->>EC: proc.start() → run_engine_core()
    activate EC

    EC->>EC: EngineCoreProc.__init__<br/>建 input_queue / output_queue
    EC->>API: 握手 HELLO
    API-->>EC: 回 init(ZMQ 地址)
    EC->>EC: EngineCore.__init__
    EC->>EC: load_general_plugins()

    Note over EC, W: spawn Worker 子进程
    EC->>W: executor_class(vllm_config) → proc.start()
    activate W
    W->>W: init_device() + load_model()
    W-->>EC: Worker READY

    EC->>EC: _initialize_kv_caches()
    EC->>W: RPC: determine_available_memory()
    W-->>EC: 可用显存
    EC->>EC: 计算 KV cache 配置
    EC->>W: RPC: initialize_from_config()<br/>分配KV + warmup
    W-->>EC: 完成
    EC->>EC: 创建 Scheduler
    EC->>EC: 起 input / output IO 线程
    EC-->>API: 握手 READY (num_gpu_blocks 等)
    deactivate W

    API->>API: wait_for_engine_startup 收到 READY
    API->>API: _apply_ready_response 同步配置
    API->>API: start_engine_core_monitor()
    API->>API: StatLoggerManager + _run_output_handler
    Note over API: AsyncLLM.__init__ 返回，引擎就绪

    Note over API, W: ═══════ 阶段二：处理一个请求 ═══════

    API->>API: HTTP → FastAPI → OpenAI 服务层
    API->>API: AsyncLLM.generate()
    API->>API: add_request() → InputProcessor<br/>tokenize → EngineCoreRequest
    API->>API: OutputProcessor.add_request() 本地登记
    API->>EC: add_request_async() ZMQ 发送

    EC->>EC: input 线程 recv + decode
    EC->>EC: preprocess_add_request()
    EC->>EC: input_queue.put()
    EC->>EC: busy loop: _process_input_queue
    EC->>EC: scheduler.add_request()
    EC->>EC: _process_engine_step → step()
    EC->>EC: scheduler.schedule()
    EC->>W: execute_model(scheduler_output)
    activate W
    W-->>EC: ModelRunnerOutput
    deactivate W
    EC->>EC: scheduler.update_from_output()
    EC->>EC: output_queue.put()
    EC-->>API: output 线程 PUSH 发送 EngineCoreOutputs

    API->>API: process_outputs_socket 收 + decode
    API->>API: output_handler → OutputProcessor detokenize
    API->>API: RequestOutput → generate yield 给用户
```

---

## 3. 重要澄清：有两层「READY」握手

容易混淆的是，启动阶段其实有**两个不同 socket 上的 READY**，分别由不同的代码路径等待：

| 握手 | 通信通道 | 谁在等 | 作用 |
|---|---|---|---|
| **握手 READY** | `handshake_socket`（DEALER↔ROUTER） | `launch_core_engines` 里的 `wait_for_engine_startup()` | 启动屏障：确认引擎进程已跑完初始化 |
| **input socket READY** | `input_socket`（DEALER→ROUTER） | `MPClient.__init__` 里的 `while identities` 循环 | 同步配置：`_apply_ready_response` 把 KV 参数回写到前端 `vllm_config` |

**顺序关系**：

```mermaid
flowchart TD
    A["EngineCore 发 HELLO"] --> B["前端回 init(ZMQ 地址)"]
    B --> C["EngineCore 加载模型<br/>spawn Worker + KV + warmup"]
    C --> D["发握手 READY"]
    D --> E["wait_for_engine_startup 通过"]
    C --> F["input 线程发 ready_response"]
    F --> G["MPClient while identities 收到"]
    G --> H["_apply_ready_response 同步配置"]
```

两者都发生在模型加载完成**之后**，但走的是不同 socket，等待方也不同：
- 握手 READY → 让 `launch_core_engines` 这个启动屏障放行；
- input socket READY → 让 `MPClient` 拿到真实的 `num_gpu_blocks`/`block_size`/`max_model_len` 等配置回填。

---

## 4. 关键时间点对照表

| 阶段 | 事件 | 发生位置 | 关键代码 |
|---|---|---|---|
| 启动 | 创建配置 | `engine_args.create_engine_config()` | `api_server.py` |
| 启动 | EngineCore 进程诞生 | `CoreEngineProcManager.proc.start()` | `utils.py:210` |
| 启动 | 握手 HELLO | `startup_handshake()` | `core.py:1245` |
| 启动 | Worker 进程诞生 | `executor_class(vllm_config)` | `core.py:131` → `multiproc_executor.py:745` |
| 启动 | 权重加载 + KV 分配 + warmup | `_initialize_kv_caches()` | `core.py:131` 之后 |
| 启动 | 前端"引擎就绪" | `AsyncLLM.__init__` 等到 READY 返回 | `async_llm.py:152` |
| 请求 | 跨进程瞬间 | `add_request_async()` → ZMQ | `async_llm.py` → `core_client.py` |
| 请求 | 请求入调度器 | `scheduler.add_request()` | `core.py:438` |
| 请求 | 真正推理 | `step()` → `execute_model()` | `core.py:583` |
| 请求 | 结果回传 | `output_queue` → `process_output_sockets` → ZMQ | `core.py:1754` |

---

## 5. `executor_class` 从哪来（对应流程图 B7）

流程图 B7 的 `executor_class(vllm_config)` 是**真正 spawn Worker 进程的那一步**。这里补充它是谁、值从哪来。

### 5.1 它是什么

`executor_class` 是 `EngineCore.__init__` 的**参数**（定义在 `core.py:110`），类型是 `type[Executor]`：

```python
def __init__(
    self,
    vllm_config: VllmConfig,
    executor_class: type[Executor],   # ← 一个「类」，不是实例
    log_stats: bool,
    ...
):
    ...
    self.model_executor = executor_class(vllm_config)   # core.py:131 实例化
```

- `type[Executor]` 表示「Executor 这个类本身，或它的某个子类」。
- `executor_class(vllm_config)` 就是**用这个类 + 配置去 new 一个 executor 实例**，赋给 `self.model_executor`。
- 对默认的 `mp` 后端来说，这一实例化的过程会触发 `MultiprocExecutor.__init__` → `_init_executor()` → `WorkerProc.make_worker_process()` → `proc.start()`，即 **Worker 进程诞生点**。

### 5.2 它的值从哪来

`executor_class` 不是凭空传入，而是由 **`Executor.get_class(vllm_config)`** 工厂方法算出来的。完整链路：

```mermaid
flowchart TD
    A["AsyncLLM.from_vllm_config()<br/>async_llm.py:222"] --> B["Executor.get_class(vllm_config)<br/>abstract.py:49"]
    B --> C{"distributed_executor_backend?"}
    C -->|"mp"| C1["MultiprocExecutor"]
    C -->|"uni"| C2["UniProcExecutor"]
    C -->|"ray"| C3["RayDistributedExecutor / RayExecutorV2"]
    C -->|"external_launcher"| C4["ExecutorWithExternalLauncher"]
    C -->|"自定义 type / str"| C5["直接返回类 / resolve_obj_by_qualname 解析"]
    C1 --> D["得到 executor_class（一个类）"]
    C2 --> D
    C3 --> D
    C4 --> D
    C5 --> D
    D --> E["透传给 AsyncLLM.__init__"]
    E --> F["spawn 时随 vllm_config 一起 pickle 进 EngineCore 子进程"]
    F --> G["EngineCore.__init__<br/>executor_class(vllm_config) 实例化 → self.model_executor"]
```

**关键点**：`executor_class` 的值在 **API 侧**（`AsyncLLM.from_vllm_config`）就算好了，然后随 `vllm_config` 一起被 `multiprocessing` pickle 进 EngineCore 子进程，最终在 `EngineCore.__init__` 里被实例化。这也是为什么 `run_engine_core` 开头要先 `maybe_register_config_serialize_by_value()` —— 保证这个"类"能跨进程序列化。

### 5.3 `Executor.get_class` 的选择逻辑（`abstract.py:49`）

| backend | 返回的 executor 类 | 说明 |
|---|---|---|
| `mp` | `MultiprocExecutor` | **默认、最常见**：多进程，一个 GPU 一个 worker 进程 |
| `uni` | `UniProcExecutor` | 单进程单卡 |
| `ray` | `RayDistributedExecutor` / `RayExecutorV2` | 用 Ray 编排 |
| `external_launcher` | `ExecutorWithExternalLauncher` | 外部启动器 |
| 是 `type` | 直接用那个类 | 用户自定义 executor 类 |
| 是 `str` | `resolve_obj_by_qualname(...)` | 按完整限定名动态解析 |

`distributed_executor_backend` 的值在 `VllmConfig.__post_init__` 里确定（源码注释明确写了）。

### 5.4 传递入口汇总

`Executor.get_class(vllm_config)` 的主要调用点：

- `vllm/vllm/v1/engine/async_llm.py:222`（`from_vllm_config`）、`:246`（`from_engine_args`）
- `vllm/vllm/v1/engine/llm_engine.py:153`、`:172`（V0 风格 `LLMEngine`）
- `vllm/vllm/config/vllm.py:1129`
- `vllm/vllm/entrypoints/cli/serve.py:246`、`:304`

---

## 6. KV cache 初始化流程（对应流程图 B8）

流程图 B8 的 `_initialize_kv_caches()` 是整个启动里**最耗时的一步**（加载权重后的 profiling + 分配 KV + warmup）。这里拆解它的三层调用链：**EngineCore 编排 → Executor 转发 → Worker 真正分配**。

### 6.1 三层调用链全景

```mermaid
flowchart TD
    subgraph L1["① 调度层（EngineCore 进程）"]
        A["EngineCore._initialize_kv_caches()<br/>core.py:228"] --> B["get_kv_cache_specs()<br/>collective_rpc('get_kv_cache_spec')"]
        A --> C["determine_available_memory()<br/>collective_rpc('determine_available_memory')"]
        A --> D["get_kv_cache_configs(...)<br/>计算每个 KV group 的 block 数"]
        A --> E["initialize_from_config(kv_cache_configs)<br/>collective_rpc('initialize_from_config')"]
        A --> F["compile_or_warm_up_model()<br/>warmup + 抓 cudagraph"]
    end
    subgraph L2["② 执行器层（继承 Executor）"]
        B --> B2["Executor.get_kv_cache_specs<br/>abstract.py:151"]
        C --> C2["Executor.determine_available_memory<br/>abstract.py:148"]
        E --> E2["Executor.initialize_from_config<br/>abstract.py:120"]
    end
    subgraph L3["③ Worker 层（真正干活）"]
        B2 --> B3["GPUWorker.get_kv_cache_spec<br/>gpu_worker.py:649 → model_runner"]
        C2 --> C3["GPUWorker.determine_available_memory<br/>gpu_worker.py:475 → profile_run()"]
        E2 --> E3["GPUWorker.initialize_from_config<br/>gpu_worker.py:665 → model_runner.initialize_kv_cache()"]
    end
```

### 6.2 ① 调度层：`EngineCore._initialize_kv_caches`（编排入口）

它是 KV 初始化的**指挥者**，但自己**不碰显存**，只按顺序发起 RPC：

```python
# core.py:228 附近
def _initialize_kv_caches(self, vllm_config):
    register_all_kvcache_specs(vllm_config)                      # 注册 spec 类型
    kv_cache_specs = self.model_executor.get_kv_cache_specs()    # 1) 拿规格
    available_gpu_memory = self.model_executor.determine_available_memory()  # 2) profiling
    kv_cache_configs = get_kv_cache_configs(vllm_config, kv_cache_specs, available_gpu_memory)  # 3) 计算 block 数
    self.model_executor.initialize_from_config(kv_cache_configs) # 4) 真正分配
    self.model_executor.compile_or_warm_up_model()               # 5) warmup
```

这些 `self.model_executor.xxx` 全是**跨进程 RPC**，把方法名发给 worker 去执行。

### 6.3 ② 执行器层：`Executor` 基类（转发 RPC）

`abstract.py` 里的这些方法只是"传声筒"，不干实际分配：

```python
def initialize_from_config(self, kv_cache_configs):   # abstract.py:120
    self.collective_rpc("initialize_from_config", args=(kv_cache_configs,))

def determine_available_memory(self):                  # abstract.py:148
    return self.collective_rpc("determine_available_memory")

def get_kv_cache_specs(self):                          # abstract.py:151
    return self.collective_rpc("get_kv_cache_spec")
```

> 这也是上一问的答案：`UniProcExecutor` / `MultiprocExecutor` 里看不到 KV cache 代码，因为它们都继承自 `Executor`，而 `collective_rpc` 是唯一按"单进程直调 / 多进程 IPC"分化的点。

### 6.4 ③ Worker 层：`GPUWorker`（真正分配 GPU 显存）

真正的落点在 `vllm/v1/worker/gpu_worker.py` 三个方法：

**a) 拿规格**（`gpu_worker.py:649`）

```python
def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
    return self.model_runner.get_kv_cache_spec()
```

**b) profiling**（`gpu_worker.py:475`）

```python
@torch.inference_mode()
def determine_available_memory(self) -> int:
    ...
    with memory_profiling(self.init_snapshot, ...) as profile_result:
        self.model_runner.profile_run()      # 跑一次 dummy 前向，测峰值显存
    ...
    self.available_kv_cache_memory_bytes = (
        self.requested_memory - profile_result.non_kv_cache_memory - ...
    )
    return reserve_mm_ipc_gpu_memory(int(self.available_kv_cache_memory_bytes), ...)
```

作用：测出「模型 + 激活 + 其他」占多少显存，剩下多少能留给 KV cache。

**c) 真正分配**（`gpu_worker.py:665`）

```python
@instrument(span_name="Allocate KV cache")
def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
    """Allocate GPU KV cache with the specified kv_cache_config."""
    self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
    ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)
    with self._maybe_get_memory_pool_context(tag="kv_cache"):
        self.model_runner.initialize_kv_cache(kv_cache_config)   # ← 真正分配显存的调用
```

`model_runner.initialize_kv_cache(kv_cache_config)` 在 `gpu_model_runner.py` 里，按 `num_blocks`、`block_size` 等参数 `torch.empty` / 走内存池分配 GPU 显存。

### 6.5 时序（profiling → 分配 → warmup）

```mermaid
sequenceDiagram
    autonumber
    participant EC as EngineCore<br/>(_initialize_kv_caches)
    participant EX as Executor 基类<br/>(collective_rpc)
    participant W as GPUWorker<br/>(真正干活)

    EC->>EX: get_kv_cache_specs()
    EX->>W: RPC get_kv_cache_spec
    W-->>EC: 返回 KVCacheSpec

    EC->>EX: determine_available_memory()
    EX->>W: RPC determine_available_memory
    W->>W: profile_run() 测峰值显存
    W-->>EC: 返回可用显存

    EC->>EC: get_kv_cache_configs()<br/>算出 num_blocks / block_size

    EC->>EX: initialize_from_config(kv_cache_configs)
    EX->>W: RPC initialize_from_config
    W->>W: model_runner.initialize_kv_cache()<br/>★ 分配 GPU 显存
    W-->>EC: 完成

    EC->>EX: compile_or_warm_up_model()
    EX->>W: RPC compile_or_warm_up_model
    W->>W: warmup + 抓 cudagraph
    W-->>EC: 完成
```

### 6.6 小结表

| 层 | 文件 | 角色 | 关键方法 |
|---|---|---|---|
| ① EngineCore | `core.py:228` | **编排**：按序发起 4 次 RPC | `_initialize_kv_caches` |
| ② Executor 基类 | `abstract.py:120/148/151` | **转发**：`collective_rpc` 发给 worker | `initialize_from_config` 等 |
| ③ GPUWorker | `gpu_worker.py:475/649/665` | **真正干活**：profiling + 分配 KV 显存 | `initialize_from_config` → `model_runner.initialize_kv_cache()` |

**KV cache 真正"初始化"（分配 GPU 显存）的落点在 `gpu_worker.py:665` 的 `initialize_from_config` → `model_runner.initialize_kv_cache()`**，而 `EngineCore._initialize_kv_caches` 只是调度者。

---

## 7. 一句话总结

- **启动**：`AsyncLLM.__init__` → `MPClient` spawn `EngineCore` → `EngineCore.__init__` spawn `Worker` 并加载模型 → 两层 READY 握手完成后引擎就绪。
- **executor_class**：由 `Executor.get_class(vllm_config)` 按 `distributed_executor_backend` 选出（默认 `MultiprocExecutor`），在 API 侧算好、跨进程透传，最终在 `EngineCore.__init__` 实例化成 `self.model_executor`。
- **KV cache 初始化**：`EngineCore._initialize_kv_caches` 编排 → `Executor` 基类 `collective_rpc` 转发 → `GPUWorker.initialize_from_config` → `model_runner.initialize_kv_cache()` 真正分配 GPU 显存。
- **通信**：请求经 `InputProcessor` 转成 `EngineCoreRequest`，ZMQ 发给 EngineCore 的 input 线程 → busy loop 调度执行 → 结果经 output 线程 ZMQ 回传，`OutputProcessor` 转成文本返回。
- **解耦关键**：EngineCore 内部用「IO 线程 + 队列」把 ZMQ 收发与 GPU 前向计算解耦，busy loop 只碰队列、不碰 socket。
