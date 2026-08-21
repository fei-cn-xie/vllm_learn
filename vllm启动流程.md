# vLLM Server 启动流程详解

> 本文以 `vllm serve`（OpenAI 兼容 API Server）为例，基于 vLLM **V1 引擎**源码，梳理完整启动流程，重点覆盖**各类初始化（KV Cache、模型、调度器）**与**插件注册（vllm-ascend 如何接入）**。

---

## 前置知识

### 1. vLLM 与 vllm-ascend 的关系

**一句话**：vLLM 是通用的 LLM 推理引擎，vllm-ascend 是它的**官方硬件后端之一**，让 vLLM 能跑在华为昇腾（Ascend NPU）上。

| 维度 | vLLM | vllm-ascend |
|------|------|-------------|
| 定位 | 核心推理框架（调度、KV cache、批处理、多模型） | 昇腾 NPU 的硬件适配层 |
| 作用 | 通用引擎，默认面向 NVIDIA CUDA GPU | 把算子/显存/通信映射到 CANN + torch_npu |
| 归属 | `vllm-project/vllm` | `vllm-project/vllm-ascend`（同为官方维护） |
| 依赖 | 不依赖 Ascend | 强依赖 vLLM（作为插件安装） |

**核心关系**：vLLM 决定「怎么推理」（调度、批处理、内存管理、算法），vllm-ascend 决定「在昇腾上怎么执行」（算子、显存、通信、CANN 适配）。两者是**核心框架 + 官方硬件插件**的关系，不是两个互斥的推理框架。

vllm-ascend 通过 vLLM 的**插件化机制**接入，不改 vLLM 任何源码。安装后 `vllm serve` 会自动探测到 NPU 并切换到 Ascend 后端，用法与标准 vLLM 完全一致。

> 注意：NPU（昇腾）推理目前**只支持 Linux**。Windows 上 `torch_npu` 无 wheel 包，因此无法安装 `vllm-ascend`。

### 2. 插件（Plugin）的含义与原理

**插件 = vLLM 预留好扩展点，第三方包通过 Python 的 entry points 机制"登记"进来。**

原理基于 Python 打包生态的 **entry points（入口点）** 标准机制，分三步：

```mermaid
flowchart LR
    A["① 登记<br/>第三方包在 pyproject.toml 声明<br/>[project.entry-points.组名]"] --> B["② 发现<br/>标准库 importlib.metadata<br/>entry_points(group=组名) 读取"]
    B --> C["③ 加载<br/>entry.load() 动态 import<br/>拿到函数并调用"]
```

具体例子（vllm-ascend 的 `setup.py` 里，用旧式 `entry_points=` 声明）：

```python
# vllm-ascend/setup.py
entry_points={
    "vllm.platform_plugins": ["ascend = vllm_ascend:register"],
    "vllm.general_plugins": [
        "ascend_kv_connector = vllm_ascend:register_connector",
        "ascend_model_loader = vllm_ascend:register_model_loader",
        "ascend_service_profiling = vllm_ascend:register_service_profiling",
        "ascend_model = vllm_ascend:register_model",
    ],
}
```

> 注：entry points 有两种声明方式——新式是 `pyproject.toml` 的 `[project.entry-points]`（PEP 621），旧式是 `setup.py` 的 `entry_points=`。vllm-ascend 用的是后者。

vLLM 运行时用标准库读取（`plugins/__init__.py`）：

```python
from importlib.metadata import entry_points

discovered = entry_points(group="vllm.platform_plugins")  # 发现插件
for ep in discovered:
    func = ep.load()      # 动态 import 并取出 register 函数
    cls_name = func()     # 调用探测函数，返回平台类名或 None
```

**核心要点**：`entry_point = "name -> module:attr"` 的映射；`.load()` = `import module` + `getattr(module, attr)`。框架本身**不需要提前知道插件在哪、叫什么**，因此能不改 vLLM 源码就接入新硬件。

### 2.1 两类插件：platform 插件 vs general 插件

vLLM 的插件按**用途分成两个组**，vllm-ascend 同时注册了这两类：

| 维度 | `vllm.platform_plugins`（平台插件） | `vllm.general_plugins`（通用插件） |
|------|------------------------------------|-----------------------------------|
| 职责 | 决定「用哪个硬件平台」 | 登记「各种能力」到注册表 |
| 加载方式 | 探测函数**返回类名**，再实例化 | 直接调用函数，**忽略返回值** |
| 调用结果 | 得到 `AscendPlatform`/`CudaPlatform` 实例 | 产生**副作用**（注册连接器/加载器/模型） |
| 触发时机 | 首次访问 `current_platform`（硬件探测） | `load_general_plugins()`（多处调用） |
| 例子 | `ascend = vllm_ascend:register` | `ascend_kv_connector`、`ascend_model_loader` 等 |

**平台插件**：`register()` 探测到 NPU 就返回 `AscendPlatform` 类名，vLLM 实例化它作为全局的 `current_platform`，后续注意力后端、显存、算子都走昇腾实现。

**通用插件**：`register_xxx()` 函数执行**副作用**——把昇腾的 KV 连接器、模型加载器、profiling 服务、模型实现注册进 vLLM 的对应注册表，之后 vLLM 按字符串名字就能取到昇腾版本。

```mermaid
flowchart LR
    subgraph PLAT["vllm.platform_plugins"]
        A1["register() 探测硬件"] --> A2["返回平台类名"] --> A3["实例化 current_platform"]
    end
    subgraph GEN["vllm.general_plugins"]
        B1["register_connector()"] --> B2["塞进 KV 连接器注册表"]
        B3["register_model_loader()"] --> B4["塞进模型加载器注册表"]
        B5["register_model()"] --> B6["塞进模型架构注册表"]
    end
```

> **一句话区分**：平台插件负责「选硬件」，通用插件负责「登记能力」。

### 3. patch（猴子补丁）的含义与原理

**patch = 猴子补丁（monkey-patch）= 运行时直接替换 vLLM 内部的函数/类。**

插件机制只能接入 vLLM **预留好的扩展点**。但有些地方 vLLM 没留接口、或行为需要改（比如某个调度 bug、某个算子分发、某个还没合并进上游的 PR），这时 vllm-ascend 就在**运行时替换 vLLM 内部函数**。

原理极简单——Python 里一行赋值就能替换函数：

```python
import vllm.model_executor.layers.fused_moe.layer as _layer

_original = _layer.FusedMoEFactory          # ① 保存原函数
def _ascend_FusedMoE(*args, **kwargs):      # ② 定义新函数（wrapper）
    return _original(*args, **kwargs)       #    内部仍调用原函数
_layer.FusedMoEFactory = _ascend_FusedMoE   # ③ 重新赋值 → 完成替换
```

之后任何 `from ... import FusedMoEFactory` 拿到的都是新函数。

**插件 vs patch 的分工**：

| | 插件（Plugin） | patch（猴子补丁） |
|---|---------------|------------------|
| 原理 | entry points 登记 | 运行时替换函数 |
| 侵入性 | 无侵入、干净 | 侵入式、版本强耦合 |
| 适用 | 能走扩展点的场景（首选） | 扩展点覆盖不到的场景（临时） |
| 生命周期 | 长期 | 临时，等上游 vLLM 合并 PR 后移除 |

> **小结**：插件负责「登记进来」，patch 负责「改掉那些没留接口的行为」。两者共同构成 vllm-ascend 接入 vLLM 的完整手段。

---

## 0. 启动流程与模型初始化总览（中文流程图）

```mermaid
flowchart TD
    START(["🚀 启动：vllm serve 模型名"]) --> CLI["命令行入口<br/>解析参数、加载通用插件"]

    CLI --> CFG["构建引擎配置<br/>create_engine_config()"]

    CFG --> DETECT["🔍 硬件平台探测<br/>读取 entry points 插件"]
    DETECT --> NPU{"检测到 NPU?<br/>(vllm-ascend 插件)"}
    NPU -->|"是"| ASC["实例化 AscendPlatform<br/>应用平台补丁(patch)"]
    NPU -->|"否"| CUDA{"检测到 GPU?"}
    CUDA -->|"是"| GP["实例化 CudaPlatform"]
    CUDA -->|"否"| CP["使用 CPU / 未指定平台"]

    ASC --> ENGINE["创建异步引擎 AsyncLLM"]
    GP --> ENGINE
    CP --> ENGINE

    ENGINE --> TOK["① 初始化 tokenizer"]
    TOK --> PROC["② 创建 Processor<br/>(输入 → 引擎请求)"]

    PROC --> CORE["启动 EngineCore 进程<br/>(调度核心)"]
    CORE --> WORKER["拉起 Worker 进程"]

    subgraph MODELINIT["🧩 模型初始化（Worker 内）"]
        direction TB
        W1["③ 初始化设备 init_device()<br/>设置 NPU/GPU、分布式环境、内存快照"]
        W2["④ 加载模型权重 load_model()"]
        W3["⑤ 探测 KV Cache 规格<br/>get_kv_cache_specs()"]
        W4["⑥ profile 显存<br/>determine_available_memory()"]
        W5["⑦ 计算 block 数并分配 KV Cache<br/>initialize_from_config() + 预热"]
        W1 --> W2 --> W3 --> W4 --> W5
    end

    WORKER --> MODELINIT

    W5 --> SCHED["创建调度器 Scheduler<br/>+ 结构化输出管理器"]

    SCHED --> HTTP["构建 FastAPI 应用<br/>注册路由、中间件"]

    HTTP --> READY(["✅ HTTP 服务就绪<br/>开始接收推理请求"])

    style DETECT fill:#fff3cd,stroke:#f0ad4e
    style ASC fill:#fff3cd,stroke:#f0ad4e
    style CFG fill:#fff3cd,stroke:#f0ad4e
    style MODELINIT fill:#f8d7da,stroke:#dc3545
    style W5 fill:#f8d7da,stroke:#dc3545
    style CORE fill:#d1ecf1,stroke:#0dcaf0
    style WORKER fill:#d1ecf1,stroke:#0dcaf0
    style READY fill:#d4edda,stroke:#28a745
```

> 图例：🟡 黄色 = 配置构建 + 硬件探测/插件；🔵 蓝色 = 进程创建；🔴 红色 = 模型初始化（含 KV cache）；🟢 绿色 = 服务就绪。
>
> 模型初始化的 5 个关键步骤都在 Worker 进程内完成：**设备初始化 → 权重加载 → KV cache 规格 → 显存探测 → 分配 KV cache + 预热**。

---

## 0.1 完整时序图（初始化 + 启动 + 请求）

下图用**时序图**展示从启动到处理请求的完整过程，按**进程**分区，标注了关键函数所在的 Python 文件。

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户/客户端
    participant CLI as CLI 入口<br/>entrypoints/cli/main.py
    participant SRV as APIServer 进程<br/>entrypoints/openai/api_server.py
    participant ASY as AsyncLLM<br/>v1/engine/async_llm.py
    participant CORE as EngineCore 进程<br/>v1/engine/core.py
    participant WKR as Worker 进程<br/>v1/worker/gpu_worker.py

    %% ============ 初始化阶段 ============
    rect rgb(255, 243, 205)
    Note over U, WKR: 【一】初始化阶段
    U->>CLI: vllm serve 模型名
    CLI->>SRV: cmd_init() → ServeSubcommand.cmd()
    SRV->>SRV: run_server() → run_server_worker()
    SRV->>SRV: AsyncEngineArgs.from_cli_args(args)
    Note over SRV: EngineArgs.__post_init__()<br/>load_general_plugins() 【插件①】

    SRV->>SRV: create_engine_config()
    Note over SRV: 首次访问 current_platform<br/>platforms/__init__.py::__getattr__()
    SRV->>SRV: resolve_current_platform_cls_qualname()<br/>读取 vllm.platform_plugins 插件
    Note over SRV: 实例化 AscendPlatform / CudaPlatform<br/>应用平台 patch (vllm_ascend/patch/)
    SRV-->>SRV: 返回 VllmConfig

    SRV->>ASY: AsyncLLM.from_vllm_config(vllm_config)
    ASY->>ASY: init_tokenizer_from_configs()
    ASY->>ASY: 创建 Processor / OutputProcessor
    end

    %% ============ 启动阶段 ============
    rect rgb(209, 236, 241)
    Note over U, WKR: 【二】启动阶段（进程创建）
    ASY->>CORE: EngineCoreClient.make_async_mp_client()
    Note over CORE: EngineCore.__init__()<br/>load_general_plugins() 【插件③】
    CORE->>WKR: executor_class(vllm_config)<br/>拉起 Worker 进程
    Note over WKR: Worker.__init__()<br/>load_general_plugins() 【插件④】
    end

    %% ============ 模型初始化 ============
    rect rgb(248, 215, 218)
    Note over U, WKR: 【三】模型初始化（Worker 内）
    WKR->>WKR: init_device()<br/>set_device / 分布式 / 内存快照
    WKR->>WKR: load_model() 加载模型权重
    WKR->>CORE: 汇报已就绪
    CORE->>WKR: get_kv_cache_specs()
    WKR-->>CORE: 返回 KV cache 规格
    CORE->>WKR: determine_available_memory()
    Note over WKR: profile dummy forward<br/>计算可用显存
    WKR-->>CORE: 返回可用显存
    CORE->>CORE: get_kv_cache_configs()<br/>计算 block 数
    CORE->>WKR: initialize_from_config()<br/>分配 KV cache + warmup
    WKR-->>CORE: 完成
    CORE->>CORE: 创建 Scheduler + StructuredOutputManager
    end

    %% ============ 服务就绪 ============
    rect rgb(212, 237, 218)
    Note over U, WKR: 【四】服务就绪
    CORE-->>ASY: 引擎就绪
    ASY-->>SRV: engine_client 可用
    SRV->>SRV: build_app() 构建 FastAPI 路由
    SRV->>SRV: init_app_state() 注入 engine_client
    SRV->>SRV: serve_http() uvicorn 启动
    SRV-->>U: HTTP 服务就绪 (监听端口)
    end

    %% ============ 请求阶段 ============
    rect rgb(239, 239, 239)
    Note over U, WKR: 【五】处理推理请求（以 /v1/completions 为例）
    U->>SRV: POST /v1/completions
    SRV->>SRV: create_completion() 路由处理
    SRV->>ASY: add_request(prompt, sampling_params)
    ASY->>ASY: Processor 处理输入 → EngineCoreRequest
    ASY->>CORE: add_request_async(request) (ZMQ)
    CORE->>CORE: Scheduler 调度请求
    CORE->>WKR: execute_model() (collective_rpc)
    WKR->>WKR: forward 推理
    WKR-->>CORE: ModelRunnerOutput
    CORE-->>ASY: EngineCoreOutputs (ZMQ)
    ASY->>ASY: OutputProcessor 处理输出
    ASY-->>SRV: RequestOutput (流式)
    SRV-->>U: HTTP 响应 (SSE/JSON)
    end
```

> **阶段说明**：
> 1. **【一】初始化**：CLI 解析 → 生成 VllmConfig（触发硬件探测 + 插件注册）→ 创建 AsyncLLM。
> 2. **【二】启动**：AsyncLLM 拉起 EngineCore 进程，EngineCore 再拉起 Worker 进程。
> 3. **【三】模型初始化**：Worker 内完成设备初始化、权重加载、KV cache 分配（profile 显存 → 算 block → 分配 + warmup）。
> 4. **【四】服务就绪**：EngineCore 就绪后回传，构建 FastAPI 应用并启动 uvicorn。
> 5. **【五】请求**：HTTP 请求经 APIServer → AsyncLLM → EngineCore → Worker，逐层下发并返回。

---

## 1. 启动流程总览（Mermaid 流程图）

```mermaid
flowchart TD
    A["$ vllm serve facebook/opt-125m"] --> B["entrypoints/cli/main.py::main()"]
    B --> C["cmd_init() 返回 ServeSubcommand"]
    C --> D["ServeSubcommand.cmd(args)"]
    D --> E["uvloop.run(run_server(args))"]

    E --> F["api_server.py::run_server"]
    F --> G["run_server_worker"]
    G --> H["build_async_engine_client(args)"]

    H --> H1["AsyncEngineArgs.from_cli_args(args)<br/>解析命令行参数"]
    H1 --> H2["EngineArgs.__post_init__<br/>load_general_plugins() 【插件①】"]
    H2 --> I["build_async_engine_client_from_engine_args"]

    I --> J["create_engine_config()<br/>★ 配置构建 + 硬件探测"]

    J --> J1["current_platform.pre_register_and_update()<br/>★ 首次触发硬件探测"]
    J1 --> J2["resolve_current_platform_cls_qualname()"]
    J2 --> J3["load_plugins_by_group('vllm.platform_plugins')<br/>★ 读取 entry points 发现 vllm-ascend"]
    J3 --> J4{"探测结果?<br/>第三方优先, 只激活一个"}
    J4 -->|NPU 可用| J5["实例化 AscendPlatform"]
    J4 -->|GPU 可用| J6["实例化 CudaPlatform"]
    J4 -->|都没有| J7["UnspecifiedPlatform / CPU"]

    J --> J8["构建 DeviceConfig / ModelConfig / CacheConfig"]
    J8 --> J9["load_general_plugins() 【插件②】"]
    J9 --> K["返回 VllmConfig"]

    K --> L["AsyncLLM.from_vllm_config(vllm_config)"]
    L --> L1["Executor.get_class(vllm_config)<br/>选择执行器(mp/uni/ray)"]
    L1 --> L2["AsyncLLM.__init__()"]
    L2 --> L3["init_tokenizer_from_configs()<br/>初始化 tokenizer"]
    L2 --> L4["Processor / OutputProcessor"]
    L2 --> L5["EngineCoreClient.make_async_mp_client()<br/>★ 启动 EngineCore 进程"]

    L5 --> M["EngineCore.__init__()"]
    M --> M1["load_general_plugins() 【插件③】"]
    M --> M2["executor_class(vllm_config)<br/>★ 启动 Worker 进程"]
    M2 --> M3["Worker: load_general_plugins() 【插件④】"]
    M3 --> M4["Worker: init_device()<br/>set_device / 分布式 / 内存快照"]
    M4 --> M5["Worker: load_model()<br/>加载模型权重"]

    M --> M6["_initialize_kv_caches() ★★★"]
    M6 --> M6a["get_kv_cache_specs()<br/>获取 KV cache 规格"]
    M6a --> M6b["determine_available_memory()<br/>profile 显存, 算可用内存"]
    M6b --> M6c["get_kv_cache_configs()<br/>计算 block 数量"]
    M6c --> M6d["initialize_from_config()<br/>★ 分配 KV cache + warmup"]

    M --> M7["StructuredOutputManager"]
    M --> M8["Scheduler(vllm_config, kv_cache_config)<br/>创建调度器"]

    L5 --> N["run_server_worker 继续"]
    N --> N1["build_app(args) 构建 FastAPI 路由"]
    N1 --> N2["init_app_state() 注入 engine_client"]
    N2 --> O["serve_http()<br/>★ uvicorn 启动 HTTP 服务"]

    style J fill:#fff3cd,stroke:#f0ad4e
    style J1 fill:#fff3cd,stroke:#f0ad4e
    style J3 fill:#fff3cd,stroke:#f0ad4e
    style L5 fill:#d1ecf1,stroke:#0dcaf0
    style M2 fill:#d1ecf1,stroke:#0dcaf0
    style M6 fill:#f8d7da,stroke:#dc3545
    style M6d fill:#f8d7da,stroke:#dc3545
    style O fill:#d4edda,stroke:#28a745
```

> 图例：🟡 黄色 = 配置构建 + 插件注册/硬件探测；🔵 蓝色 = 引擎/Worker 进程创建；🔴 红色 = KV cache 初始化；🟢 绿色 = HTTP 服务就绪。

---

## 2. 进程架构（V1 多进程）

```mermaid
flowchart LR
    subgraph APIServer["APIServer 进程 (Frontend)"]
        A1["uvicorn / FastAPI"]
        A2["AsyncLLM: tokenizer + Processor + OutputProcessor"]
    end

    subgraph EngineCore["EngineCore 进程 (Scheduler)"]
        B1["EngineCore: Scheduler + KV cache 规划"]
    end

    subgraph Worker["Worker 进程 (执行)"]
        C1["GPUWorker / NPUWorker"]
        C2["模型权重 + KV cache 张量 + forward"]
    end

    A1 -->|HTTP 请求| A2
    A2 -->|ZMQ: EngineCoreRequest| B1
    B1 -->|collective_rpc: 调度结果| C1
    C1 -->|forward 输出| B1
    B1 -->|ZMQ: EngineCoreOutputs| A2
    A2 -->|HTTP 响应| A1
```

- **APIServer**：接收 HTTP 请求，把用户输入转成 `EngineCoreRequest`，把结果转回 `RequestOutput`。
- **EngineCore**：核心调度循环（调度 → 执行 → 返回），管理 KV cache 的"规划"。
- **Worker**：真正加载模型、分配 KV cache、执行 forward。

---

## 3. 分步详解

### 3.1 CLI 入口

**`entrypoints/cli/main.py::main()`**

```python
def main():
    import vllm.entrypoints.cli.serve   # 子命令模块
    ...
    CMD_MODULES = [openai, serve, benchmark, collect_env, run_batch]
    for cmd_module in CMD_MODULES:
        new_cmds = cmd_module.cmd_init()
        for cmd in new_cmds:
            cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)
    args = parser.parse_args()
    args.dispatch_function(args)   # 分发到 ServeSubcommand.cmd()
```

**`entrypoints/cli/serve.py::ServeSubcommand.cmd()`**

```python
@staticmethod
def cmd(args):
    if args.headless or args.api_server_count < 1:
        run_headless(args)               # headless：只跑引擎不跑 HTTP
    else:
        if args.api_server_count > 1:
            run_multi_api_server(args)
        else:
            uvloop.run(run_server(args)) # ← 标准单 API server 主线
```

### 3.2 构建引擎客户端

**`entrypoints/openai/api_server.py`**

```python
async def run_server(args, **uvicorn_kwargs):
    listen_address, sock = setup_server(args)
    await run_server_worker(listen_address, sock, args, **uvicorn_kwargs)

async def run_server_worker(...):
    async with build_async_engine_client(args, ...) as engine_client:
        app = build_app(args)                              # FastAPI 路由
        vllm_config = await engine_client.get_vllm_config()
        await init_app_state(engine_client, vllm_config, app.state, args)
        shutdown_task = await serve_http(app, sock=sock, ...)  # uvicorn 启动
```

`build_async_engine_client` 内部：

```python
engine_args = AsyncEngineArgs.from_cli_args(args)   # ① 解析 CLI 参数
...
async with build_async_engine_client_from_engine_args(engine_args, ...) as engine:
    yield engine
```

`build_async_engine_client_from_engine_args`：

```python
vllm_config = engine_args.create_engine_config(usage_context=...)  # ② 生成配置 + 探测
assert envs.VLLM_USE_V1                                         # ③ 断言 V1 引擎

async_llm = AsyncLLM.from_vllm_config(vllm_config=vllm_config, ...)  # ④ 创建引擎
yield async_llm
```

---

## 4. 插件注册机制（重点）

### 4.1 机制基础：Python entry points

vLLM 插件注册**本质是 Python 打包生态的 entry points 机制**：

```toml
# vllm-ascend 的 pyproject.toml（安装时登记到元数据）
[project.entry-points."vllm.platform_plugins"]
ascend = "vllm_ascend.platform:register"
```

运行时用标准库读取（`plugins/__init__.py`）：

```python
def load_plugins_by_group(group: str):
    from importlib.metadata import entry_points
    allowed_plugins = envs.VLLM_PLUGINS          # 环境变量过滤

    discovered_plugins = entry_points(group=group)  # ★ 读取 entry points
    ...
    for plugin in discovered_plugins:
        func = plugin.load()                     # 动态加载插件函数
        plugins[plugin.name] = func
    return plugins
```

### 4.2 通用插件（general plugins）的 4 个加载点

| # | 位置 | 时机 |
|---|------|------|
| ① | `arg_utils.py` `EngineArgs.__post_init__` | 构造 EngineArgs 时 |
| ② | `arg_utils.py` `create_engine_config` | 生成 VllmConfig 时 |
| ③ | `v1/engine/core.py` `EngineCore.__init__` | 引擎核心初始化时 |
| ④ | `worker/worker_base.py` | Worker 初始化时 |

都用 `load_general_plugins()`，全局标志 `plugins_loaded` 保证**同一进程只执行一次**（多进程各自加载一次）。

### 4.3 硬件平台插件：vllm-ascend 接入

核心在 `platforms/__init__.py`：

```python
builtin_platform_plugins = {
    'tpu': tpu_platform_plugin,     # 探测 libtpu
    'cuda': cuda_platform_plugin,   # 探测 pynvml
    'rocm': rocm_platform_plugin,   # 探测 amdsmi
    'xpu': xpu_platform_plugin,     # 探测 intel_extension_for_pytorch
    'cpu': cpu_platform_plugin,     # 探测版本号/macos
}

def resolve_current_platform_cls_qualname() -> str:
    platform_plugins = load_plugins_by_group('vllm.platform_plugins')  # 第三方进来

    # 逐个调用探测函数
    activated_oot = [n for n, f in platform_plugins.items() if f() is not None]
    activated_builtin = [n for n, f in builtin_platform_plugins.items() if f() is not None]

    if len(activated_oot) >= 2:
        raise RuntimeError("Only one platform plugin can be activated ...")
    elif activated_oot:
        return platform_plugins[activated_oot[0]]()   # 第三方优先
    elif len(activated_builtin) == 1:
        return builtin_platform_plugins[activated_builtin[0]]()
    else:
        return "vllm.platforms.interface.UnspecifiedPlatform"
```

`current_platform` **惰性求值**（模块级 `__getattr__`）：

```python
_current_platform = None

def __getattr__(name):
    if name == 'current_platform':
        global _current_platform
        if _current_platform is None:
            qname = resolve_current_platform_cls_qualname()
            _current_platform = resolve_obj_by_qualname(qname)()  # 动态 import + 实例化
        return _current_platform
```

**vllm-ascend 接入链路**：

```
第一次访问 current_platform
  → resolve_current_platform_cls_qualname()
      → load_plugins_by_group('vllm.platform_plugins')
          → entry_points() 读到 "ascend" → 加载 register()
      → 调用 register() → NPU 可用则返回 "vllm_ascend.platform.AscendPlatform"
  → resolve_obj_by_qualname() → 实例化 AscendPlatform
  → 缓存到 _current_platform（全项目复用）
```

> 关键结论：**代码零修改**，装好 `torch_npu` + `vllm-ascend`（仅 Linux），`vllm serve` 会自动探测到 NPU 并切到 Ascend 平台。

### 4.4 插件之外的手段：patch（猴子补丁）

#### 4.4.1 patch 是什么

前面讲的**插件机制**只能接入 vLLM **预留好的扩展点**（entry points）。但昇腾后端很多地方需要改 vLLM 的行为，而这些位置 vLLM **没有留接口**（比如某个调度 bug、某个算子分发逻辑、某个还没合并进上游的 PR）。

这时 vllm-ascend 用 **patch（猴子补丁 / monkey-patch）**：**在运行时直接替换 vLLM 内部的函数/类**，而不改 vLLM 的源码本身。

| 手段 | 原理 | 侵入性 | 适用场景 |
|------|------|--------|---------|
| 插件机制（entry points） | vLLM 预留接口，第三方"登记" | 无侵入、干净 | 平台探测、通用扩展 |
| patch（猴子补丁） | 运行时替换 vLLM 内部函数 | 侵入式、有版本耦合风险 | 改 vLLM 没留接口、或上游未合并的行为 |

#### 4.4.2 两类 patch 与触发时机

`vllm_ascend/patch/` 下分两个文件夹，对应两个不同的触发时机：

```mermaid
flowchart LR
    subgraph PLAT["patch/platform/（进程级全局）"]
        P1["patch_balance_schedule.py"]
        P2["patch_fused_moe.py"]
        P3["patch_kv_cache_utils.py"]
        P4["... 共 20+ 个"]
    end

    subgraph WORKER["patch/worker/（每个 worker）"]
        W1["worker 专属补丁"]
    end

    A["NPUPlatform.pre_register_and_update()"] -->|"adapt_patch(is_global_patch=True)"| PLAT
    B["每个 Worker.__init__()"] -->|"adapt_patch(is_global_patch=False)"| WORKER
```

**platform patch 与 worker patch 的区别**：

| 维度 | platform patch | worker patch |
|------|---------------|--------------|
| 目录 | `patch/platform/` | `patch/worker/` |
| 应用时机 | **worker 启动前**（引擎/调度器初始化阶段） | **worker 启动后**（每个 worker 的 `__init__` 里） |
| 作用范围 | 进程级全局（EngineCore/调度器等） | 每个 worker 进程内部 |
| 触发入口 | `adapt_patch(is_global_patch=True)` | `adapt_patch()`（默认 `False`） |
| 触发位置 | `platform.py::pre_register_and_update()` + `__init__.py::_ensure_global_patch()` | `worker/worker.py::Worker.__init__()` |
| 典型内容 | `patch_balance_schedule.py`（改 Scheduler）、`patch_fused_moe.py`（改工厂）、`patch_kv_cache_utils.py` | `patch_triton.py`（算子）、`patch_deepseek_v2.py`（模型）、`patch_bind_kv_cache.py`（KV cache 绑定） |

**为什么分两类**：时序不同，能改的东西也不同。

```mermaid
flowchart LR
    A["EngineCore 进程启动"] --> B["platform patch 应用<br/>(worker 启动前)"]
    B --> C["拉起 Worker 进程"]
    C --> D["worker patch 应用<br/>(worker 启动后)"]
    D --> E["加载模型 + 执行推理"]
```

- **platform patch 应用得早**，可以改 **EngineCore / 调度器** 这类在 worker 启动前就初始化好的东西（如 `Scheduler`）。
- **worker patch 应用得晚**，只能改 **worker 进程内部** 的东西（模型、算子、权重、KV cache 物理分配）。

> 注意 `patch_fused_moe.py` 在两个目录里**都有**：`patch/platform/` 里的是在模型 import 之前替换 `FusedMoEFactory`（工厂），`patch/worker/` 里的是复用前者避免重复包装——这正体现了"platform 提前、worker 延后"的分工。

核心入口（`vllm_ascend/platform.py` 的 `pre_register_and_update`）：

```python
@classmethod
def pre_register_and_update(cls, parser=None) -> None:
    from vllm_ascend.utils import adapt_patch
    adapt_patch(is_global_patch=True)   # ★ 触发 platform 补丁
    ...
```

`adapt_patch` 本身（`vllm_ascend/utils.py`）：

```python
def adapt_patch(is_global_patch: bool = False):
    if is_global_patch:
        from vllm_ascend.patch import platform   # import 即触发替换
    else:
        from vllm_ascend.patch import worker
```

> 关键点：patch 的触发**不是靠"注册"**，而是 **`import` 这个模块的瞬间，模块内的代码就执行了替换动作**（典型的 monkey-patch 写法）。

#### 4.4.3 monkey-patch 具体写法（以 `patch_fused_moe.py` 为例）

目标：把 vLLM 的 `FusedMoEFactory`（MoE 算子工厂）替换成昇腾自己的实现，让模型加载时拿到昇腾版 MoE 算子。

完整的三段式写法：

```python
import vllm.model_executor.layers.fused_moe as _fused_moe_pkg
import vllm.model_executor.layers.fused_moe.layer as _fused_moe_layer

# ① 先保存原始函数（后面 wrapper 里要调用它）
_original_FusedMoE = _fused_moe_layer.FusedMoEFactory

# ② 定义新的 wrapper 函数
def _ascend_FusedMoE(num_experts, top_k, *args, **kwargs):
    # ... 处理昇腾特有的 EPLB 路由、冗余专家等逻辑 ...
    # 最终还是调用原始工厂，只是注入昇腾的 router/runner
    runner = _original_FusedMoE(num_experts=num_experts, top_k=top_k, ...)
    _adapt_eplb_router(runner.router, enable_router_eplb)
    return runner

# ③ 关键：把模块属性重新赋值，指向新函数（这就是"替换"）
_fused_moe_layer.FusedMoEFactory = _ascend_FusedMoE
_fused_moe_pkg.FusedMoEFactory = _ascend_FusedMoE
```

**monkey-patch 的本质**就是最后两行：**直接给模块属性重新赋值**。Python 里 `module.Func = new_func` 一行就能替换，之后任何 `from module import Func` 拿到的都是新函数。

这也解释了注释里强调的**导入顺序**：

```
# Import order in worker.__init__:
#   1. adapt_patch()  ->  this file runs  ->  MoE factory patched
#   2. from vllm_ascend import ops
#   3. model loading  ->  deepseek_v2 imported  ->  gets patched factory  ✓
```

**必须先 patch，再 import 模型**，否则模型已经绑定了原始工厂，替换就晚了。

#### 4.4.4 patch 的临时性

`patch/__init__.py` 里每个 patch 都标注了 **Why / How / Future Plan**，几乎都有这样一句：

```
Future Plan:
    Remove this patch when vLLM merge the PR.
```

这说明 **patch 是临时性桥接手段**——因为 monkey-patch 直接替换了 vLLM 内部实现，vLLM 一升级就可能失效（版本强耦合）。所以 vllm-ascend 的原则是：等上游 vLLM 原生支持后，就**删除对应 patch**，而不是长期维护猴子补丁。

#### 4.4.5 小结：插件 vs patch 的分工

```
能走插件/entry points 的 → 用插件（干净、无侵入、首选）
插件覆盖不到的        → 用 patch（猴子补丁，侵入式、临时性、版本耦合）
```

两者共同构成 vllm-ascend 接入 vLLM 的完整手段：**插件负责"登记进来"，patch 负责"改掉那些没留接口的行为"。**

---

## 5. create_engine_config：生成 VllmConfig

**`engine/arg_utils.py::create_engine_config`**

```python
def create_engine_config(self, usage_context=None, headless=False) -> VllmConfig:
    # ① 平台预注册（out-of-tree 平台可注册自定义配置）→ 首次触发硬件探测
    current_platform.pre_register_and_update()

    # ② 设备配置（device_type 由 current_platform 决定）
    device_config = DeviceConfig(device=cast(Device, current_platform.device_type))

    # ③ 投机解码覆盖
    (self.model, self.tokenizer, self.speculative_config) = \
        maybe_override_with_speculators(...)

    # ④ 模型配置
    model_config = self.create_model_config()

    # ⑤ V0/V1 引擎选择
    use_v1 = False
    try_v1 = envs.VLLM_USE_V1 or not envs.is_set("VLLM_USE_V1")
    if try_v1 and self._is_v1_supported_oracle(model_config):
        use_v1 = True
    ...
    envs.set_vllm_use_v1(use_v1)

    # ⑥ 设置 V1 默认参数
    self._set_default_args(usage_context, model_config)

    # ⑦ CacheConfig（KV cache 的"计划"参数）
    cache_config = CacheConfig(
        block_size=self.block_size,
        gpu_memory_utilization=self.gpu_memory_utilization,
        kv_cache_memory_bytes=self.kv_cache_memory_bytes,
        swap_space=self.swap_space,
        cache_dtype=self.kv_cache_dtype,
        enable_prefix_caching=self.enable_prefix_caching, ...)

    # ⑧ 并行/DP/Ray 配置 ...

    # ⑨ 加载通用插件（第 2 个加载点）
    load_general_plugins()

    # ⑩ 组装 VllmConfig
    return VllmConfig(model_config=..., cache_config=..., parallel_config=..., ...)
```

> `CacheConfig` 只是"计划"，**KV cache 真正分配发生在引擎初始化阶段**（见第 7 节）。

---

## 6. AsyncLLM 创建

**`v1/engine/async_llm.py`**

### 6.1 `from_vllm_config`（工厂方法）

```python
@classmethod
def from_vllm_config(cls, vllm_config, ...) -> "AsyncLLM":
    if not envs.VLLM_USE_V1:
        raise ValueError("Using V1 AsyncLLMEngine, but envs.VLLM_USE_V1=False. ...")
    return cls(
        vllm_config=vllm_config,
        executor_class=Executor.get_class(vllm_config),  # ★ 选执行器
        ...)
```

### 6.2 `Executor.get_class`（`v1/executor/abstract.py`）

根据 `distributed_executor_backend` 选择：

```python
if isinstance(backend, type):        executor_class = backend
elif backend == "ray":               executor_class = RayDistributedExecutor
elif backend == "mp":                executor_class = MultiprocExecutor    # 多进程(默认多卡)
elif backend == "uni":               executor_class = UniProcExecutor      # 单进程
elif backend == "external_launcher": executor_class = ExecutorWithExternalLauncher
```

### 6.3 `AsyncLLM.__init__`

```python
def __init__(self, vllm_config, executor_class, log_stats, ...):
    # ① tokenizer
    self.tokenizer = init_tokenizer_from_configs(model_config=...)

    # ② Processor: 用户输入 → EngineCoreRequest
    self.processor = Processor(vllm_config=..., tokenizer=..., mm_registry=...)

    # ③ OutputProcessor: EngineCoreOutput → RequestOutput
    self.output_processor = OutputProcessor(self.tokenizer, log_stats=...)

    # ④ EngineCore: 后台进程启动引擎核心（触发模型加载 + KV cache 初始化）
    self.engine_core = EngineCoreClient.make_async_mp_client(
        vllm_config=..., executor_class=..., log_stats=...)

    # ⑤ 统计日志管理器
    if self.log_stats:
        self.logger_manager = StatLoggerManager(...)
```

---

## 7. EngineCore 初始化 + KV cache（重点）

**`v1/engine/core.py::EngineCore.__init__`**

```python
def __init__(self, vllm_config, executor_class, log_stats, ...):
    # ① 引擎层加载插件（第 3 个加载点）
    load_general_plugins()

    # ② 创建 model executor（拉起 worker 进程，加载模型权重）
    self.model_executor = executor_class(vllm_config)

    # ③ ★★★ KV cache 初始化
    num_gpu_blocks, num_cpu_blocks, kv_cache_config = \
        self._initialize_kv_caches(vllm_config)
    vllm_config.cache_config.num_gpu_blocks = num_gpu_blocks
    vllm_config.cache_config.num_cpu_blocks = num_cpu_blocks
    self.collective_rpc("initialize_cache", args=(num_gpu_blocks, num_cpu_blocks))

    # ④ 结构化输出管理器
    self.structured_output_manager = StructuredOutputManager(vllm_config)

    # ⑤ 调度器
    self.scheduler = Scheduler(vllm_config=..., kv_cache_config=kv_cache_config, ...)

    # ⑥ 多模态注册表
    self.mm_registry = MULTIMODAL_REGISTRY

    # ⑦ prefix caching block hasher
    if self.vllm_config.cache_config.enable_prefix_caching or ...:
        self.request_block_hasher = get_request_block_hasher(...)
```

### 7.1 `_initialize_kv_caches`：三步走

```python
def _initialize_kv_caches(self, vllm_config):
    # ① 获取模型 KV cache 规格（每层 shape/dtype/分组）
    kv_cache_specs = self.model_executor.get_kv_cache_specs()

    if any(kv_cache_specs):
        # ② profile 显存：跑 dummy forward，算峰值占用后剩余多少给 KV cache
        available_gpu_memory = self.model_executor.determine_available_memory()
    else:
        available_gpu_memory = [0] * len(kv_cache_specs)   # 无注意力模型

    # ③ 根据可用显存 + spec 计算 block 数，生成 KV cache 配置
    kv_cache_configs = get_kv_cache_configs(vllm_config, kv_cache_specs, available_gpu_memory)
    scheduler_kv_cache_config = generate_scheduler_kv_cache_config(kv_cache_configs)
    num_gpu_blocks = scheduler_kv_cache_config.num_blocks

    # ④ ★ 让 worker 真正分配 KV cache 张量 + warmup
    self.model_executor.initialize_from_config(kv_cache_configs)
    ...
    return num_gpu_blocks, num_cpu_blocks, scheduler_kv_cache_config
```

### 7.2 显存探测（`v1/worker/gpu_worker.py::determine_available_memory`）

```python
@torch.inference_mode()
def determine_available_memory(self) -> int:
    # 显式指定 kv_cache_memory_bytes 则跳过 profile
    if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
        self.model_runner.profile_run()
        return kv_cache_memory_bytes

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # ★ 跑 dummy forward，profile 模型峰值内存
    with memory_profiling(self.init_snapshot, weights_memory=...) as profile_result:
        self.model_runner.profile_run()

    # 可用 KV cache 内存 = 请求内存 - 非 KV cache 内存
    self.available_kv_cache_memory_bytes = \
        self.requested_memory - profile_result.non_kv_cache_memory
    return self.available_kv_cache_memory_bytes
```

其中 `requested_memory = init_snapshot.total_memory * gpu_memory_utilization`。

> **KV cache 三步走**：`CacheConfig`（计划）→ 显存 profile（探测）→ block 计算 + 张量分配 + warmup（执行）。`gpu_memory_utilization` 决定预留多少显存给 KV cache。

---

## 8. Worker 初始化与模型加载

**`v1/worker/gpu_worker.py`**

```python
def init_device(self):
    if self.device_config.device.type == "cuda":
        self.device = torch.device(f"cuda:{self.local_rank}")
        current_platform.set_device(self.device)
        current_platform.check_if_supports_dtype(...)

        # 先初始化分布式环境（NCCL 缓冲已分配）
        init_worker_distributed_environment(...)
        set_random_seed(self.model_config.seed)

        # 再拍内存快照
        gc.collect(); torch.cuda.empty_cache()
        self.init_snapshot = MemorySnapshot()
        self.requested_memory = self.init_snapshot.total_memory * self.cache_config.gpu_memory_utilization

    # 构造 model runner
    self.model_runner = GPUModelRunner(self.vllm_config, self.device)

def load_model(self):
    with self._maybe_get_memory_pool_context(tag="weights"):
        self.model_runner.load_model(eep_scale_up=...)
```

> 昇腾（NPU）后端会把 `GPUModelRunner` 换成 NPU 对应 runner，`set_device` / `determine_available_memory` 走 `torch_npu` API，流程与 CUDA 一致。

---

## 9. 关键结论

1. **硬件切换靠插件自动探测，代码零修改**：`vllm.platform_plugins` entry point 发现 vllm-ascend，`current_platform` 惰性求值后全项目复用。
2. **插件有 4 个加载点**：`EngineArgs.__post_init__`、`create_engine_config`、`EngineCore.__init__`、`Worker`，同一进程只执行一次。
3. **KV cache 三步走**：`CacheConfig`（计划）→ 显存 profile（探测）→ block 计算 + 张量分配（执行）。
4. **V1 多进程架构**：APIServer（前端）→ EngineCore（调度）→ Worker（执行），通过 ZMQ + `collective_rpc` 通信。
5. **第三方平台插件优先于内置**，只允许激活一个，多平台同时命中报 `RuntimeError`。
6. **V0/V1 切换**由 `VLLM_USE_V1` 控制，默认自动判断（兼容 V1 就用 V1，否则回退 V0）。
