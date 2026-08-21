# Day4-2：注意力后端（Attention Backend）深度专题

> 本文是 **day4 系列**第二篇，系统梳理 vLLM-Ascend 的注意力后端机制。按**由浅入深**组织：从「什么是注意力后端」→「抽象基类接口」→「三件套」→「昇腾后端家族」→「四阶段」→「注意力元数据生成」→「FlashAttention」→「PagedAttention」→「完整调用栈与时序图」。
>
> 前置知识：`day3-4`（完整生命周期）、`day3-3`（Worker 初始化）、`day4-1`（量化）。

## 文档结构导航（由浅入深）

| 层级 | 章节 | 深度 |
|---|---|---|
| 概念 | §0 什么是注意力后端 | 入门 |
| 接口 | §1 抽象基类 + 三件套 | 基础 |
| 实现 | §2 昇腾后端家族 | 基础 |
| 流程 | §3 四阶段 + §4 完整调用栈 | 进阶 |
| 深入 | §6 注意力元数据生成 | 深入 |
| 深入 | §7 FlashAttention 实现 | 深入 |
| 深入 | §8 PagedAttention 实现 | 深入 |
| 综合 | §10 一次前向时序图 | 综合 |

---

## 0. 什么是注意力后端

注意力后端（Attention Backend）是 vLLM 对"注意力计算"做的**可插拔抽象层**——把"注意力怎么算"抽象成一个接口，让不同硬件/算法/模型能各自实现，运行时按需切换。

### 为什么需要后端抽象

注意力是 LLM 推理的**性能核心**，但实现方式五花八门：

| 维度 | 差异 |
|---|---|
| 硬件 | NVIDIA / AMD / 昇腾 NPU 各不相同 |
| 算法 | FlashAttention / PagedAttention / Triton / FlashInfer |
| 模型 | 普通 GQA / DeepSeek MLA / 稀疏 SFA |
| 精度 | fp16 / fp8 / int8 KV cache |

如果写死一种实现，就没法适配。所以 vLLM 抽象出 `AttentionBackend` 接口，每种实现是一个"后端"。

### 和两个容易混的概念区分

| 概念 | 是什么 | 关系 |
|---|---|---|
| **注意力后端** | 抽象接口 + 各实现 | 上层"框架" |
| **FlashAttention** | 一种具体算法（分块 + online softmax） | 是后端里的一种实现 |
| **PagedAttention** | 一种 KV 缓存管理方式 | 后端会用到它读写 KV |

> 一句话：FlashAttention / PagedAttention 是"技术"，注意力后端是"把它们 + 元数据打包成可插拔实现的框架"。

---

## 1. 一个后端的「三件套」

一个完整的注意力后端要提供三类东西：

```mermaid
flowchart TD
    A[AttentionBackend 抽象基类]
    B[AscendAttentionBackend 具体 Backend]
    C[AscendAttentionBackendImpl 具体 Impl]
    D[AscendAttentionMetadataBuilder 具体 Builder]
    E[Attention Kernel]
    F[AscendMetadata]

    A -. inherits .-> B
    B -->|get_impl_cls| C
    B -->|get_builder_cls| D
    C -->|forward| E
    D -->|build| F
```

> 只有 `AscendAttentionBackend` 继承 `AttentionBackend`。`AscendAttentionBackendImpl` 和 `AscendAttentionMetadataBuilder` 分别继承各自的 `AttentionImpl`、`AttentionMetadataBuilder`，再由 Backend 通过工厂方法关联起来。

### 1.0 AttentionBackend 抽象基类（接口定义）

这是所有后端的**根**，定义在 `vllm/vllm/v1/attention/backend.py:55`。它继承 `ABC`（抽象基类），后端实现必须遵守这个契约。

```python
class AttentionBackend(ABC):
    """Abstract class for attention backends."""

    # ===== 类变量：声明"能力"（子类可覆盖）=====
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list["CacheDType"]] = ["auto", "float16", "bfloat16"]
    forward_includes_kv_cache_update: bool = True   # 前向是否包含 KV 缓存更新

    # ===== 4 个抽象方法：子类必须实现 =====
    @staticmethod
    @abstractmethod
    def get_name() -> str: ...              # 后端名字（如 "CUSTOM"）

    @staticmethod
    @abstractmethod
    def get_impl_cls() -> type["AttentionImplBase"]: ...   # 返回 Impl 类

    @staticmethod
    @abstractmethod
    def get_builder_cls(): ...              # 返回 MetadataBuilder 类

    @staticmethod
    @abstractmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size) -> tuple[int, ...]:
        ...                                  # 定义 KV cache 张量形状

    # ===== 非抽象方法：提供默认实现（能力查询）=====
    @classmethod
    def supports_dtype(cls, dtype) -> bool: ...            # 是否支持某 dtype
    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype) -> bool: ...  # 是否支持某 KV cache dtype
    @classmethod
    def get_supported_head_sizes(cls) -> list[int]: ...     # 支持哪些 head_size
    @classmethod
    def supports_head_size(cls, head_size) -> bool: ...     # 是否支持某 head_size
```

**两类成员的区分**：

| 类型 | 成员 | 作用 |
|---|---|---|
| 抽象方法（`@abstractmethod`） | `get_name`/`get_impl_cls`/`get_builder_cls`/`get_kv_cache_shape` | **子类必须实现**，定义了"后端怎么做" |
| 类变量 | `supported_dtypes`/`supported_kv_cache_dtypes` | **声明能力**，"后端支持什么" |
| 非抽象方法 | `supports_dtype`/`supports_kv_cache_dtype` | **能力查询**，有默认实现 |

> 关键理解：`AttentionBackend` 基类本质是一个**契约（接口）**——它声明"一个注意力后端必须能回答：你是谁（get_name）、你的计算实现在哪（get_impl_cls）、你的元数据构建器在哪（get_builder_cls）、你的 KV cache 长什么样（get_kv_cache_shape）"。昇腾的 `AscendAttentionBackend` 就是这个契约的实现。

### 1.0.1 这个契约还约束了什么

`AttentionBackend` 不只是一个“返回三个类”的工厂，它还参与 KV cache 规划和 kernel 能力校验。上层在创建 KV cache 前，会利用这些类方法判断配置是否能被当前 kernel 接受：

```python
backend.supports_dtype(model_dtype)
backend.supports_kv_cache_dtype(kv_cache_dtype)
backend.supports_block_size(block_size)

cache_shape = backend.get_kv_cache_shape(
    num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str
)
```

其中几个接口的边界如下：

| 接口 | 决定的问题 | 昇腾普通后端的结果 |
|---|---|---|
| `supported_dtypes` | Q/K/V 的模型计算 dtype 是否支持 | 继承默认的 fp16、bf16 |
| `supported_kv_cache_dtypes` | KV cache 是否支持某种存储 dtype | 继承默认能力，再由具体配置校验 |
| `get_supported_kernel_block_sizes()` | kernel 能接受哪些分页大小 | `[128]`，因此分页 block 需要满足 kernel 要求 |
| `get_kv_cache_shape()` | 物理 cache 如何排列 | `(2, num_blocks, block_size, num_kv_heads, head_size)` |
| `get_kv_cache_block_dim()` | 哪一维是 block 维 | 通过在 shape 中放入哨兵值自动发现 |

注意：`block_size` 同时出现在两层语义中。vLLM 调度器用它分配逻辑 KV 页，attention kernel 用它解释页内布局；两者不匹配时，即使张量 dtype 正确，kernel 也会按错误地址读取 KV。因此 block size 是后端契约的一部分，而不是普通的性能参数。

### 1.0.2 Backend、Builder、Impl 的调用边界

```mermaid
sequenceDiagram
    participant R as Runtime/ModelRunner
    participant B as AttentionBackend
    participant M as MetadataBuilder
    participant I as AttentionImpl
    participant K as Device kernel

    R->>B: get_impl_cls / get_builder_cls / get_kv_cache_shape
    B-->>R: Impl 类、Builder 类、cache shape
    R->>M: build(common_attn_metadata)
    M-->>R: 后端专用 attn_metadata
    R->>I: forward(layer, Q, K, V, kv_cache, metadata, output)
    I->>K: reshape_and_cache 写 KV
    I->>K: fused attention 或 paged attention
    K-->>I: attention output
```

因此，`Backend` 通常不在每个 token 的计算循环里做数学运算；它在初始化阶段提供“怎么组装实现”的答案。每 step 真正被频繁调用的是 `Builder.build()` 和 `Impl.forward()`。

### 1.1 Impl 和 MetadataBuilder 的基类

**`AttentionImpl`**（`backend.py:963`）：真正做计算的抽象类。

```python
class AttentionImpl(AttentionImplBase, Generic[T]):
    kv_cache_dtype: str

    @abstractmethod
    def __init__(self, num_heads, head_size, scale, num_kv_heads=None, ...):
        raise NotImplementedError

    @abstractmethod
    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, ...):
        raise NotImplementedError   # 真正执行注意力前向
```

**`AttentionMetadataBuilder`**（`backend.py:678`）：元数据构建器抽象类。

```python
class AttentionMetadataBuilder(ABC, Generic[M]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER
    reorder_batch_threshold: int | None = None

    @abstractmethod
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device): ...

    @abstractmethod
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        ...   # 把通用元数据转成后端专用格式
```

---

| 组件 | 职责 | 昇腾实现位置 |
|---|---|---|
| Backend | 选型、声明支持的 dtype/KV cache 类型 | `attention/attention_v1.py` |
| Impl | 前向计算（调用 NPU kernel） | 同上 `get_impl_cls()` |
| MetadataBuilder | 生成后端专用元数据 | 同上 `get_builder_cls()` |

**后端注册机制**（`attention_v1.py:57`）：

```python
@register_backend(AttentionBackendEnum.CUSTOM, "ASCEND")
class AscendAttentionBackend(AttentionBackend):
    @staticmethod
    def get_impl_cls(): ...      # 返回 AscendAttentionBackendImpl
    @staticmethod
    def get_builder_cls(): ...   # 返回 AscendAttentionMetadataBuilder
    @staticmethod
    def get_kv_cache_shape(): ... # 定义 KV cache 张量形状
```

和量化一样，都是「**装饰器注册**」模式。

---

## 2. 昇腾的注意力后端家族

| 后端 | 文件 | 适用场景 |
|---|---|---|
| `AscendAttentionBackend` | `attention_v1.py:57` | 通用 GQA/MQA |
| `AscendMLABackend` | `mla_v1.py` | DeepSeek 的 MLA 多头潜注意力 |
| `AscendSFABackend` | `sfa_v1.py` | 稀疏注意力 |
| `AscendDSABackend` | `dsa_v1.py` | DeepSeek V4 压缩注意力 |
| `AscendFABackend` | `fa3_v1.py` | FlashAttention v3 |

选型由 `NPUPlatform.get_attn_backend_cls`（平台切入口）返回类名字符串，再 `resolve_obj_by_qualname` 实例化。

---

## 3. 四阶段：注册 → 选型 → 初始化 → 前向

```mermaid
flowchart TD
    subgraph 注册["阶段1: 注册(import 时)"]
        A["@register_backend(CUSTOM, ASCEND)"] --> B["_ATTN_OVERRIDES 存类名字符串<br/>registry.py:242"]
    end

    subgraph 选型["阶段2: 选型(NPUModelRunner.__init__)"]
        C["get_attn_backend()<br/>model_runner_v1.py:386"] --> D["_cached_get_attn_backend<br/>selector.py:193"]
        D --> E["current_platform.get_attn_backend_cls<br/>platform.py:223"]
        E --> F["按 use_mla/use_sparse 查 backend_map"]
        F --> G["resolve_obj_by_qualname<br/>字符串 -> 类"]
    end

    subgraph 初始化["阶段3: 初始化(KV 缓存初始化时)"]
        H["initialize_attn_backend<br/>model_runner_v1.py:4581"] --> I["遍历 kv_cache_group"]
        I --> J["get_builder_cls 建 MetadataBuilder"]
        J --> K["建 AttentionGroup"]
    end

    subgraph 前向["阶段4: 前向(每 step)"]
        L["_build_attention_metadata<br/>model_runner_v1.py:2848"] --> M["builder.build 生成后端元数据"]
        M --> N["_model_forward 逐层前向"]
        N --> O["Attention 层调 Impl 执行 kernel"]
    end

    B --> C
    G --> H
    K --> L
```

### 3.1 阶段 1：注册（模块 import 时）

昇腾后端在 import 时通过 `@register_backend` 装饰器注册：

```python
# registry.py:242  register_backend()
def decorator(cls):
    _ATTN_OVERRIDES[backend] = f"{cls.__module__}.{cls.__qualname__}"
    # 存的是 "类名字符串"，不是类本身
    return cls
```

**关键**：注册阶段存的是**类名字符串**（和量化、平台插件一致的「字符串反射」模式）。

### 3.2 阶段 2：选型（`NPUModelRunner.__init__`）

```python
# model_runner_v1.py:386
self.attn_backend = get_attn_backend(
    0, self.dtype, None,
    use_mla=self.model_config.use_mla,
    use_sparse=self.use_sparse,
    use_mm_prefix=...,
)
```

选型核心是**平台切入口**（`platform.py:223`）：

```python
@classmethod
def get_attn_backend_cls(cls, selected_backend, attn_selector_config, num_heads=None):
    use_compress = getattr(attn_selector_config, "use_compress", False)
    key = (attn_selector_config.use_mla, attn_selector_config.use_sparse)

    backend_map = {
        (True, False, False): "vllm_ascend.attention.mla_v1.AscendMLABackend",
        (False, False, False): "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
        (True, True, False): "vllm_ascend.attention.sfa_v1.AscendSFABackend",
        (True, False, True): "vllm_ascend.attention.dsa_v1.AscendDSABackend",
    }
    return backend_map[(attn_selector_config.use_mla, attn_selector_config.use_sparse, use_compress)]
```

按 `(use_mla, use_sparse, use_compress)` 三个标志查表，返回类名字符串，再由 `_cached_get_attn_backend`（`selector.py:193`）里的 `resolve_obj_by_qualname` 转成类。

### 3.2.1 选型详解：谁选、怎么选、选什么

这是注意力后端最核心的机制。答案是：**主要由昇腾自动选，用户基本无法干预**。

#### 谁选：三层决策，最终由平台切入口决定

```mermaid
flowchart TD
    A["用户 --attention-backend 指定"] --> B{"昇腾处理"}
    B -->|"指定的不是 FLASH_ATTN"| C["忽略用户指定<br/>重置为 None"]
    B -->|"FLASH_ATTN + 训推一致"| D["用 AscendFABackend"]
    C --> E["按模型架构自动选<br/>use_mla / use_sparse / use_compress"]
    E --> F["普通→AscendAttentionBackend<br/>MLA→AscendMLABackend<br/>SFA→AscendSFABackend<br/>DSA→AscendDSABackend"]
```

**用户指定会被忽略**。在 `platform.py` 的 `_fix_incompatible_config`（配置修正阶段）里：

```python
if getattr(att_config, "backend", None) is not None and att_config.backend != AttentionBackendEnum.FLASH_ATTN:
    logger.info(
        "User specified attention backend '%s'. Note that Ascend NPU "
        "will use its registered plugin backend instead. Resetting to None.",
        att_config.backend,
    )
    att_config.backend = None   # ← 把用户指定的 backend 重置为 None
```

唯一例外是 `FLASH_ATTN`（且要满足训推一致 `use_batch_invariant` 等条件，见 `_validate_fa3_backend`），此时用 `AscendFABackend`。

#### 怎么选：不是看 prompt，是看模型架构

选型依据是**模型架构属性**，在模型加载时自动检测，不是运行时看 prompt 内容。

| 标志 | 含义 | 从哪来 |
|---|---|---|
| `use_mla` | 是否 MLA 多头潜注意力 | 模型架构自动检测（DeepSeek 系） |
| `use_sparse` | 是否稀疏注意力（SFA） | 模型架构自动检测 |
| `use_compress` | 是否压缩注意力（DSA） | 模型架构自动检测（DeepSeek V4） |

#### 选择依据：三标志查表

```python
# platform.py:230  backend_map（key 顺序 = use_mla, use_sparse, use_compress）
backend_map = {
    (True,  False, False): "vllm_ascend.attention.mla_v1.AscendMLABackend",
    (False, False, False): "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
    (True,  True,  False): "vllm_ascend.attention.sfa_v1.AscendSFABackend",
    (True,  False, True):  "vllm_ascend.attention.dsa_v1.AscendDSABackend",
}
```

| 模型类型 | (use_mla, use_sparse, use_compress) | 后端 |
|---|---|---|
| 普通 LLM（Llama/Qwen） | (False, False, False) | `AscendAttentionBackend` |
| DeepSeek（MLA） | (True, False, False) | `AscendMLABackend` |
| 稀疏注意力模型 | (True, True, False) | `AscendSFABackend` |
| DeepSeek V4（DSA） | (True, False, True) | `AscendDSABackend` |

#### 为什么这样设计

昇腾插件化设计的核心思路：**屏蔽底层差异，让用户"无感"地跑在正确的后座上**。用户不用操心"我的模型该用哪个注意力后端"，只要加载模型，昇腾自动根据模型架构选对。

**用户可以控制的（有限）**：
1. `--attention-backend`：大部分被忽略（除 FLASH_ATTN 特殊场景）
2. `--enforce-eager`：强制 eager 模式（跳过图捕获）
3. 间接通过选模型决定：用哪个模型，就自动用对应的后端

### 3.3 阶段 3：初始化（KV 缓存初始化时）

```python
# model_runner_v1.py:4581  initialize_attn_backend()
def initialize_attn_backend(self, kv_cache_config):
    assert len(self.attn_groups) == 0
    # 遍历每个 kv_cache_group
    for kv_cache_group_spec in kv_cache_config.kv_cache_groups:
        attn_backends = get_attn_backends_for_group(kv_cache_group_spec)  # 每组选后端
        ...
    # 建 AttentionGroup + MetadataBuilder
    for attn_backend_map in attention_backend_maps:
        self.attn_groups.append(create_attn_groups(attn_backend_map, i))
```

**关键**：这里比选型更细——**按 KV cache group 逐个选后端**（不同层可能有不同后端，如 MLA + SFA 混合），并为每个组创建 `MetadataBuilder`。

### 3.4 阶段 4：前向（每个 step）

```python
# model_runner_v1.py:2848  _build_attention_metadata()
# 遍历 attn_groups，调用 builder.build(common_attn_metadata)
#   生成后端专用的 attn_metadata

# model_runner_v1.py:2658  _model_forward()
#   model(input_ids, positions, ...) 逐层前向
#     每层 Attention 层 forward → 该层绑定后端的 Impl.forward()
```

---

## 4. 从 `vllm serve` 启动的完整调用栈

注意力后端要经历 **API Server → EngineCore → Worker 三次进程、两次 fork**。

### 进程 1：API Server（不涉及注意力后端）

```
vllm serve model --quantization fp8
│
├─ entrypoints/cli/main.py:17            main()
│    ├─ cmd_module.cmd_init()            # 注册 serve 子命令
│    └─ args.dispatch_function(args)     # 分发到 serve 的 cmd
│
├─ entrypoints/cli/serve.py:50           cmd(args)
│    └─ uvloop.run(run_server(args))
│
├─ entrypoints/openai/api_server.py:622  run_server(args)
│    └─ async with build_async_engine_client(args)
│
├─ api_server.py:102  build_async_engine_client()
│    ├─ engine_args = AsyncEngineArgs.from_cli_args(args)
│    └─ build_async_engine_client_from_engine_args(...)
│
├─ api_server.py:133  build_async_engine_client_from_engine_args()
│    ├─ vllm_config = engine_args.create_engine_config()   ★ 配置构造
│    └─ AsyncLLM.from_vllm_config(vllm_config, ...)
│
└─ v1/engine/async_llm.py:AsyncLLM.__init__()
     └─ EngineCoreClient.make_async_mp_client(...)
          └─ 启动 EngineCore 子进程（跨进程边界 ①）
```

### 进程 2：EngineCore（启动 Worker 子进程）

```
core.py:run_engine_core()                # EngineCoreProc 后台进程入口
│
├─ engine_core = EngineCoreProc(...)
│    └─ super().__init__() → EngineCore.__init__()   core.py:107
│         └─ self.model_executor = executor_class(...)  # MultiprocExecutor
│
├─ multiproc_executor.py:114  MultiprocExecutor._init_executor()
│    └─ WorkerProc.make_worker_process(...)   # 启动 Worker 子进程
│         └─ Process(target=worker_main).start()
│
└─ multiproc_executor.py:850  worker_main()
     └─ worker = WorkerProc(...)          # multiproc_executor.py:637
          ├─ wrapper.init_worker()        # 建 NPUWorker 对象
          └─ worker.init_device()         # ↓ 注意力后端选型在这里
```

### 进程 3：Worker（注意力后端选型 + 初始化）

```
vllm-ascend/worker/worker.py:456  NPUWorker.init_device()
│
├─ self.device = self._init_device()     # 设备 + 分布式初始化
│
└─ self.model_runner = NPUModelRunner(self.vllm_config, self.device)   # worker.py:471
     │
     └─ model_runner_v1.py:293  NPUModelRunner.__init__()
          │
          └─ model_runner_v1.py:386  ★ 注意力后端「选型」
               │
               ├─ self.attn_backend = get_attn_backend(...)
               │
               └─ selector.py:103  get_attn_backend()
                    ├─ 构造 AttentionSelectorConfig
                    └─ selector.py:193  _cached_get_attn_backend()
                         ├─ current_platform.get_attn_backend_cls(...)  ★ 平台切入口
                         │     └─ platform.py:223 查 backend_map 返回类名字符串
                         └─ resolve_obj_by_qualname(attention_cls)  # 字符串 -> 类
```

```
回到 EngineCore 主流程：
core.py:253  EngineCore._initialize_kv_caches()
│
├─ RPC1 get_kv_cache_specs（拿 KV 规格）
├─ RPC2 determine_available_memory（测显存）
│
├─ RPC3 initialize_from_config → worker.py:967
│    └─ NPUModelRunner.initialize_kv_cache()
│         └─ model_runner_v1.py:4581  ★ 注意力后端「初始化」
│              ├─ 遍历 kv_cache_config.kv_cache_groups
│              │    └─ get_attn_backends_for_group()  每组选后端
│              ├─ create_attn_groups()
│              │    └─ get_builder_cls()(...)  建 MetadataBuilder
│              └─ self.attn_groups.append(AttentionGroup(...))
│
├─ RPC4 compile_or_warm_up_model（kernel 预热 + 图捕获）
│
└─ 就绪，进入 busy loop
```

### 前向时（每个 step，注意力真正计算）

```
model_runner_v1.py:1778  execute_model()
│
├─ model_runner_v1.py:2848  _build_attention_metadata()
│    └─ 遍历 attn_groups
│         └─ builder.build(common_attn_metadata)   ★ MetadataBuilder 生成后端专用元数据
│
└─ model_runner_v1.py:2658  _model_forward()
     └─ model(input_ids, positions, ...)           # 逐层前向
          └─ 每层 Attention 层 forward
               └─ 该层绑定后端的 Impl.forward()     ★ 真正执行注意力 kernel
```

### 三次进程总览

```mermaid
flowchart TD
    subgraph P1["进程1: API Server"]
        A["vllm serve<br/>cli/main.py:17"] --> B["run_server<br/>api_server.py:622"]
        B --> C["create_engine_config"]
        C --> D["AsyncLLM.__init__"]
    end

    D -- "fork ①" --> E

    subgraph P2["进程2: EngineCore"]
        E["run_engine_core"] --> F["EngineCore.__init__<br/>core.py:107"]
        F --> G["MultiprocExecutor"]
    end

    G -- "fork ②" --> H

    subgraph P3["进程3: Worker"]
        H["worker_main"] --> I["init_device<br/>worker.py:456"]
        I --> J["NPUModelRunner.__init__<br/>model_runner_v1.py:293"]
        J --> K["get_attn_backend 选型<br/>model_runner_v1.py:386"]
        K --> L["平台切入口<br/>platform.py:223"]
        L --> M["initialize_attn_backend<br/>model_runner_v1.py:4581"]
        M --> N["前向 builder.build + Impl"]
    end
```

---

## 6. 注意力元数据生成（深度）

注意力元数据是**连接「调度结果」和「注意力 kernel」的桥梁**——它把"这 step 要算哪些 token、它们的 KV 在哪"编码成 kernel 能直接读的张量。

### 6.0 元数据不是 QKV：它是注意力计算的控制信息

Q/K/V 是真正参与数学计算的激活张量：

$$
O = \operatorname{softmax}(QK^T + M)V
$$

而 attention metadata 是描述这次计算**如何解释和访问 Q/K/V** 的辅助信息。它通常不包含 Q、K、V 的数值本身，而是包含长度、边界、mask、cache 地址和运行状态等信息。

```text
Q/K/V                         Attention metadata
-------------------------     -----------------------------
真正参与矩阵乘法的数据          描述如何组织和访问这些数据
由线性投影层产生                由 scheduler / runner / builder 产生
参与 QK^T、softmax、PV          被 attention kernel 读取
```

以一个混合 batch 为例：

```text
请求 A：prefill 3 个 token，当前 KV 长度 8
请求 B：decode 1 个 token，当前 KV 长度 20

Q/K/V：拼接后的实际激活张量
metadata：
    query_start_loc = [0, 3, 4]
    seq_lens        = [8, 20]
    block_tables    = [A 的物理 block 列表, B 的物理 block 列表]
    slot_mapping    = [新 token 对应的物理 slot]
    attn_state      = ChunkedPrefill
```

如果没有 `query_start_loc`，kernel 无法知道拼接后的第 0～2 个 Q 属于请求 A，最后一个 Q 属于请求 B；如果没有 `block_tables` 和 `seq_lens`，kernel 也无法知道每个请求应该从 KV cache 的哪些物理 block 中读取多少历史 KV。

### 6.0.1 元数据可以分成三类

| 类别 | 典型字段 | 作用 |
|---|---|---|
| **分段/形状信息** | `query_start_loc`、`seq_lens`、`actual_seq_lengths_q`、`actual_seq_lengths_kv` | 解释 TND 等变长 batch 布局，确定每个请求的 Q/KV 边界 |
| **寻址/写入信息** | `block_tables`、`slot_mapping` | 找到历史 KV 的物理 block，并把当前 K/V 写入正确 slot |
| **计算控制信息** | `attn_mask`、`causal`、`attn_state`、`max_query_len` | 控制可见范围、选择 kernel 分支和适配 graph replay |

因此，metadata 不是“另一份 QKV”，也不是单纯的 mask。它是 attention kernel 的一组**控制面参数**，而 Q/K/V 是 kernel 的**数据面输入**。

### 6.1 完整调用栈

```
NPUModelRunner.execute_model()                    # model_runner_v1.py:1778
│
├─ _prepare_inputs()                              # model_runner_v1.py:851
│    └─ 算 positions / logits_indices / spec_decode_metadata
│
├─ _build_attention_metadata(...)                 # model_runner_v1.py:2848  ★ 核心
│    │
│    ├─ 1. 算 max_seq_len（本批最大序列长度）
│    │
│    ├─ 2. _get_block_table_and_slot_mapping()    # 拿 block_table + slot_mapping
│    │    └─ input_batch.block_table.compute_slot_mapping(...)  # 算 token->slot 映射
│    │
│    ├─ 3. 构造 AscendCommonAttentionMetadata     # 通用元数据
│    │    ├─ query_start_loc      # 每个请求 token 起止位置
│    │    ├─ seq_lens             # 每个请求当前长度
│    │    ├─ block_table_tensor   # KV block 物理地址
│    │    ├─ slot_mapping         # token -> 物理 slot
│    │    └─ attn_state           # Prefill/Decode/ChunkedPrefill/SpecDecoding
│    │
│    ├─ 4. 遍历每个 kv_cache_group
│    │    └─ _build_attn_group_metadata()
│    │         └─ builder.build(common_attn_metadata)   ★ 转成后端专用格式
│    │
│    └─ 5. 返回 PerLayerAttnMetadata（每层的注意力元数据）
│
└─ _model_forward() → 每层 Attention 用 attn_metadata 做前向
```

### 6.2 通用 → 专用 的转换（builder.build）

`AscendAttentionMetadataBuilder.build()`（`attention_v1.py:287`）把通用的 `AscendCommonAttentionMetadata` 转成昇腾专用的 `AscendMetadata`：

```python
def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
    # 1. 拆分 decode 和 prefill
    num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = \
        self._split_decodes_and_prefills(common_attn_metadata)

    # 2. 提取关键字段
    seq_lens = common_attn_metadata._seq_lens_cpu[:num_reqs]
    slot_mapping = common_attn_metadata.slot_mapping[:num_actual_tokens]
    block_table = common_attn_metadata.block_table_tensor

    # 3. 生成 attention mask
    attn_mask = self.attn_mask_builder.get_attention_mask(
        common_attn_metadata.causal, self.model_config)

    # 4. 组装成 AscendMetadata
    attn_metadata = self.metadata_cls(
        num_actual_tokens=..., block_tables=block_table,
        query_start_loc=..., seq_lens=..., slot_mapping=...,
        attn_mask=attn_mask, attn_state=attn_state, ...)
    return attn_metadata
```

### 6.3 关键字段的用途

| 字段 | 用途 | 谁消费 |
|---|---|---|
| `query_start_loc` | 每个请求 token 在 batch 里的偏移 | kernel 定位 batch 内 token |
| `seq_lens` | 每个请求当前长度 | 注意力算子（算 KV 要读多少） |
| `block_table` | 物理 block 地址 | PagedAttention 找 KV |
| `slot_mapping` | token → 物理 slot | `reshape_and_cache` 写 KV |
| `attn_state` | prefill/decode 状态 | 选不同 kernel（paged_attn vs fused_infer） |
| `attn_mask` | 因果掩码 | 屏蔽未来 token |

### 6.3.1 一个字段如何参与一次注意力计算

```text
Q/K/V 投影结果
    |
    |  query_start_loc / actual_seq_lengths_q
    |  确定每个请求的 query 范围
    v
Attention kernel 为每个请求取出 Q
    |
    |  block_tables + seq_lens
    |  找到并限制读取的历史 KV
    v
读取 paged KV cache
    |
    |  attn_mask / causal / sliding window
    |  决定哪些 Q-K 配对有效
    v
QK^T -> mask -> softmax -> PV
    |
    |  slot_mapping
    |  在计算前把当前 K/V 写入正确 cache slot
    v
输出 attention result
```

在 Decode 阶段，`attn_mask` 可能不需要显式构造完整矩阵，因为 `seq_lens` 已经限制 kernel 只能读取当前有效上下文；在 Prefill 或滑动窗口阶段，则还需要 causal/sliding-window 规则来限制 Q-K 配对。这也是为什么 metadata 同时包含长度信息和 mask 信息：两者分别解决“读多少”和“哪些位置可见”。

### 6.3.2 为什么要把元数据封装成一个对象

把这些字段封装成 `AscendMetadata`，而不是把十几个 tensor 逐个参数传递，有几个直接收益：

1. **统一调度层和 kernel 的接口**：scheduler 只产生通用的 `CommonAttentionMetadata`，Builder 负责转换成 Ascend、MLA 或 SFA 所需的专用格式。上层不需要知道每个后端的字段布局。
2. **避免参数错配**：`block_tables`、`seq_lens`、`query_start_loc` 必须描述同一个 batch；封装后它们作为一个整体传递，减少把 A 请求的长度和 B 请求的 block table 配在一起的风险。
3. **支持不同 attention 状态**：`attn_state`、decode/prefill token 数和序列边界放在同一对象中，Impl 可以据此选择 `paged_attention` 或 `fused_infer_attention`。
4. **复用和性能优化**：Builder 可以预先保存 mask builder、最大 block 数、decode threshold 等稳定配置；每个 step 只更新动态字段，减少重复初始化。
5. **适配不同后端**：同一套通用调度结果可以通过不同 Builder 转换为不同 kernel 需要的布局，新增后端时主要扩展 Backend/Builder/Impl，不必改动 scheduler 的核心逻辑。
6. **支持图捕获和元数据更新**：图模式要求输入 buffer 和字段顺序稳定。集中管理 metadata 后，可以只更新 block table、seq lens 等动态内容，而保留已捕获的执行结构。

可以把这种封装理解为：

```text
CommonAttentionMetadata
        ↓ Builder
AscendMetadata / MLAMetadata / SFAMetadata
        ↓ Impl.forward
具体设备 kernel
```

它不是为了隐藏 QKV，而是为了把“本次 QKV 计算的上下文、边界、寻址和约束”作为一个版本明确、后端可适配的计算描述传下去。

### 6.4 元数据生成流程图

```mermaid
flowchart TD
    A["execute_model"] --> B["_prepare_inputs<br/>算 positions"]
    B --> C["_build_attention_metadata<br/>model_runner_v1.py:2848"]
    C --> D["算 max_seq_len"]
    D --> E["compute_slot_mapping<br/>token -> slot"]
    E --> F["构造 CommonAttentionMetadata<br/>query_start_loc/seq_lens/block_table/slot_mapping/attn_state"]
    F --> G["遍历 kv_cache_group"]
    G --> H["builder.build(common)<br/>通用 -> 专用"]
    H --> I["AscendMetadata<br/>后端直接可用"]
    I --> J["_model_forward<br/>注意力前向"]
```

---

## 7. FlashAttention 实现（深度）

FlashAttention 解决**注意力计算的显存/带宽瓶颈**，核心是「分块 + online softmax」。

### 7.0 硬件背景：为什么会有显存问题

GPU/NPU 有两层存储，速度差一个数量级：

| 存储 | 速度 | 大小 | 作用 |
|---|---|---|---|
| **HBM（显存）** | 慢 | 大（几十 GB） | 存权重、KV 缓存、中间结果 |
| **SRAM（片上缓存）** | 快（约 20×） | 小（几十 KB） | 计算单元的临时工作区 |

**传统注意力的瓶颈**：中间矩阵 `S`、`P` 是 n×n，太大放不进 SRAM，只能写回 HBM，再读回来——**大量时间浪费在搬运数据，而不是计算**。

### 7.1 数学原理（三步）

**传统注意力**的显存问题：

$$
S = QK^T \quad (n \times n), \quad P = \text{softmax}(S), \quad O = PV
$$

`S` 和 `P` 都是 **n×n**，序列越长显存 O(n²) 爆炸，且要反复在 HBM（显存）和计算单元间搬运。

#### softmax 的数值稳定性（理解 online softmax 的前提）

softmax 直接算 `exp(x)` 会**数值溢出**——x 很大时 `exp(x)` 变无穷大。所以实际用"减最大值"的稳定版：

$$
\text{softmax}(x_i) = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}, \quad m = \max(x)
$$

**关键观察**：`m = max(x)` 需要**先看完整一行**才能算。这就是传统注意力必须"先算完存完 S、再回来求最大值"的根本原因。

#### 三个核心技巧

| 技巧 | 作用 |
|---|---|
| **Tiling（分块）** | 把 Q/K/V 切小块，逐块加载到 SRAM，不把完整 S 写回 HBM |
| **Online Softmax（在线 softmax）** | 用增量更新 + 缩放因子，不用先看完整行 |
| **Recomputation（重计算）** | 训练反向时重算 S/P，不存中间激活（推理用不上） |

**FlashAttention 的三步递推式**（核心数学）：

处理新块 `[S_block, V_block]` 时，维护三个量 `m`（当前最大值）、`l`（softmax 分母）、`O`（输出累积）：

$$
m_{new} = \max(m_{old}, \text{rowmax}(S_{block}))
$$

$$
l_{new} = l_{old} \cdot e^{m_{old} - m_{new}} + \text{rowsum}(e^{S_{block} - m_{new}})
$$

$$
O_{new} = O_{old} \cdot e^{m_{old} - m_{new}} + e^{S_{block} - m_{new}} \cdot V_{block}
$$

最后归一化：$O_{final} = O_{new} / l_{new}$。

**为什么缩放因子 `e^{m_old - m_new}` 是对的**（online softmax 的数学直觉）：

假设先处理了 `[x_1, x_2]`，维护最大值 `m_1` 和分母 `l_1 = e^{x_1-m_1} + e^{x_2-m_1}`。第二批 `[x_3, x_4]` 来了，发现 `x_3 > m_1`，新最大值变成 `m_2`。

旧的 `l_1` 是"按旧最大值 `m_1` 算的"，现在最大值变了，要**把旧和乘一个缩放因子**校正到新尺度：

$$
l_2 = l_1 \cdot e^{m_1 - m_2} + e^{x_3 - m_2} + e^{x_4 - m_2}
$$

`e^{m_1 - m_2}` 就是把旧结果"从 m_1 尺度换算到 m_2 尺度"的缩放因子。同理，输出累积 `O` 也要乘同样的因子校正，这就是递推式里 `O_old · e^{m_old - m_new}` 的由来。

**关键**：整个过程**不保存完整的 S 和 P**，只用缩放因子 `e^{m_old - m_new}` 校正旧结果，数据始终留在 SRAM 里。

### 7.1.1 关键澄清：计算量还是 O(n²)，省的是显存和带宽

这是最容易误会的点：**FlashAttention 没有减少计算量，它优化的是显存和带宽**。

| 指标 | 传统注意力 | FlashAttention | 有没有省？ |
|---|---|---|---|
| **计算量（FLOPs）** | O(n²) | **O(n²)** | ❌ 没省 |
| **显存（中间矩阵 S/P）** | O(n²) | **O(n)** | ✅ 省了 |
| **HBM 读写次数** | O(n²) | O(n²·d²/M) | ✅ 省了 |

**为什么计算量还是 O(n²)**：注意力本质上就是"每个 token 和所有 token 算相关性"，`QK^T` 的矩阵乘法（n 个 query × n 个 key）**数学上就必须算 n² 次乘法**。FlashAttention 不能少算这些乘法，只是让它们**在 SRAM 里做、不写回显存**。

**那 FlashAttention 到底快在哪**：关键是**很多时候瓶颈不是"算得慢"，而是"搬得慢"**。现代 GPU/NPU 上，算 n² 次乘法的时间，可能比"把这 n² 结果从显存搬进搬出"的时间还短。

```mermaid
flowchart LR
    A["传统: 算 n² + 搬 n² 进显存 + 再搬 n² 出来"] --> B["慢（带宽瓶颈）"]
    C["FlashAttention: 算 n²（在 SRAM 内）<br/>不搬 n² 中间结果"] --> D["快（算力密集）"]
```

**类比**：算 100 道题，传统做法把每道题的草稿纸全存下来再翻出来汇总（存 + 翻 = 慢）；FlashAttention 边算边心算汇总，草稿纸用完就扔（不存 = 快）。**题的数量（计算量）没变，但"存草稿 + 翻草稿"的额外开销没了**。

**本质**：FlashAttention 是 **memory-bound 优化，不是 compute-bound 优化**。它把注意力从"受限于显存带宽"变成"受限于算力"，而算力恰好是 GPU/NPU 的强项。

### 7.1.4 Prefill 和 Decode 中的 FlashAttention 输入不同

FlashAttention 的核心公式不变，但 `Q/K/V` 的来源和形状随阶段变化：

| 阶段 | Q 的形状/含义 | K/V 的来源 | 主要困难 |
|---|---|---|---|
| Prefill | 一次包含多个新 token，常用 TND 的变长布局 | 当前输入投影出的 K/V，可同时写入 cache | Q 和 K 的 token 数可能很大，需 causal mask |
| Decode | 每个请求通常只有 1 个新 Q | 历史 K/V 主要来自 paged KV cache | Q 很少，但要访问每个请求的历史 KV |
| Chunked prefill | 一批中同时有 decode 和 prefill | 当前 K/V + 已有 cache | 需要 `query_start_loc`、`seq_lens` 区分请求边界 |

昇腾实现中，`AscendAttentionBackendImpl.forward_impl()` 的决策可以概括为：

```python
if state == DecodeOnly and sliding_window is None and using_paged_attention(...):
    forward_paged_attention(query, metadata, output)
else:
    forward_fused_infer_attention(query, key, value, metadata, output, kv_cache)
```

这里的 `fused_infer_attention_score` 是设备侧融合 attention 算子，负责在一个 kernel 流程中完成缩放、mask、softmax 和 PV 聚合；它可以使用 block table 读取分页 KV。也就是说，“FlashAttention”在源码中不一定以一个名为 `FlashAttention` 的 Python 类出现，可能由设备侧 fused attention kernel 承担同样的分块和在线归一化职责。

### 7.1.5 为什么要传 `actual_seq_lengths`

昇腾实现使用 `input_layout="TND"`：第一个维度把不同请求的 token 拼接到一起，`N` 表示 head 数，`D` 表示 head size。拼接后 kernel 需要知道每个请求在 T 维的边界：

```text
query_start_loc = [0, q_len(request_0), q_len(request_0) + q_len(request_1), ...]
actual_seq_lengths_q = query_start_loc[1:]
actual_seq_lengths_kv = [request_0_kv_len, request_1_kv_len, ...]
```

例如两个请求的 query 长度是 `[2, 1]`，那么 `actual_seq_lengths_q=[2, 3]`，kernel 会把拼接的 3 个 query 解读为“第一个请求 2 个，第二个请求 1 个”，而不是一个长度为 3 的请求。`seq_lens` 决定每个请求要读取多少历史 KV，`block_tables` 决定这些 KV 位于哪些物理 block。

### 7.1.2 完整算法流程（伪代码 + 三层循环）

```
把 Q, K, V 都切成 T_r × T_c 的小块

for 每个 Q 块:                     # 外层循环
    for 每个 K/V 块:                # 内层循环
        1. 加载 Q块、K块 到 SRAM
        2. 算 S_ij = Q_i · K_j^T    # 只在 SRAM 里
        3. 用 online softmax 更新 m, l, O   # 不写回 HBM
    # 内层循环结束
    4. 把最终的 O_i 写回 HBM
```

```mermaid
flowchart TD
    A["外层循环: 每个 Q 块"] --> B["内层循环: 每个 K/V 块"]
    B --> C["SRAM 内算 S_ij = Q_i x K_j^T"]
    C --> D["online softmax 增量更新 m, l, O"]
    D --> E{"还有 K 块?"}
    E -->|"是"| B
    E -->|"否"| F["O_i / l_i 归一化<br/>写回 HBM"]
    F --> G{"还有 Q 块?"}
    G -->|"是"| A
    G -->|"否"| H["完成"]
```

### 7.1.3 IO 复杂度对比（为什么快）

衡量标准是**读写 HBM 的次数**（memory accesses）：

| 方法 | HBM 读写复杂度 |
|---|---|
| 传统注意力 | O(n²) |
| FlashAttention | 仍是 O(n²) 级别，但减少中间矩阵带来的额外 HBM 读写；经典 IO 分析可写成 O(n² · d² / M)，M 是 SRAM 大小 |

**关键**：FlashAttention 的 HBM 访问在序列长度上仍然是 n² 级别，因为 `QK^T` 的 token 配对仍要被计算；它减少的是中间 `S/P` 矩阵反复写入和读取造成的额外 IO。`d²/M` 体现 tile 在 SRAM 中复用数据的收益，不能理解为把注意力的渐进复杂度变成了低于 O(n²)。

直观理解：
- 传统：S 矩阵（n×n）写一次、读一次，P 矩阵又写又读 → 4 次 n² 量级搬运
- FlashAttention：S 和 P 根本不写回 HBM，只在 SRAM 流转 → 只有 O 和 Q/K/V 块写回

### 7.2 完整调用栈（昇腾）

```
AscendAttentionBackendImpl.forward()               # attention_v1.py:1604
│
├─ 1. reshape_and_cache()                          # 写当前 token 的 KV 到缓存
│    └─ DeviceOperator.reshape_and_cache(...)      # attention_v1.py:1541
│
└─ 2. forward_impl()                               # attention_v1.py:1581
     │
     ├─ 判断 attn_state 选 kernel：
     │    ├─ DecodeOnly + 无滑动窗口 + paged_attention
     │    │    └─ forward_paged_attention()        # attention_v1.py:1482
     │    │         └─ torch_npu._npu_paged_attention(...)   ★ PagedAttention kernel
     │    │
     │    └─ 其他（prefill/chunked/spec decode）
     │         └─ forward_fused_infer_attention()  # attention_v1.py:1268
     │              └─ torch_npu 的 fused_infer_attention_score  ★ FlashAttention 类 kernel
```
```python
fa3_v1.py:78 # flashattention 实现
```

### 7.2.1 FIA 调用参数如何对应 FlashAttention 信息

昇腾的 `npu_fused_infer_attention_score` 是设备侧融合算子。Python 层不再显式创建完整的 `S` 和 `P`，而是把分块计算所需的信息一次性传给 kernel：

| 参数 | 算法含义 |
|---|---|
| `query`, `key`, `value` | 当前 query，以及当前 K/V 或 cache 视图 |
| `block_table` | 逻辑 KV page 到物理 page 的映射 |
| `actual_seq_lengths` / `actual_seq_lengths_kv` | TND 布局下每个请求的 query/KV 边界 |
| `block_size` | 每个物理 page 包含的 token 数 |
| `atten_mask`, `sparse_mode` | 因果、滑窗等可见性规则 |
| `scale` / `softmax_scale` | 通常为 $1/\sqrt{d_k}$ 的 QK 缩放 |
| `num_heads` / `num_key_value_heads` | 支持 GQA/MQA 的 head 映射 |

kernel 内部仍然执行 `QK^T -> mask -> softmax -> PV`，只是以 tile 为单位加载 K/V，并在片上完成中间结果的归约。因此“调用 fused attention”不等于没有 FlashAttention 思想，而是把 FlashAttention 风格的分块和在线归一化封装进 NPU 算子。

### 7.2.2 `forward_impl()` 的实际分流

昇腾普通实现的分流条件可以概括为：

```python
if (
    attn_state == DecodeOnly
    and sliding_window is None
    and using_paged_attention(num_tokens, config, head_size)
):
    forward_paged_attention(...)
else:
    forward_fused_infer_attention(...)
```

这说明两件事：

1. PagedAttention 路径是针对纯 decode、非滑动窗口的专用快速路径。
2. Prefill、chunked prefill、speculative decoding，以及滑动窗口场景通常进入 FIA；FIA 仍可通过 `block_table` 读取分页 KV，因此两者不是互斥关系。

### 7.2.3 为什么前向先写 cache，再算 attention

对 decoder self-attention 来说，本 step 新得到的 K/V 也属于当前 token 可见的上下文：

```text
当前层得到 Q/K/V
    |
    +--> reshape_and_cache(K, V, slot_mapping)
    |       把新 K/V 写入对应物理 slot
    |
    +--> attention kernel(Q, paged KV)
            读取包含当前 token 的完整上下文
```

`PrefillNoCache` 是例外：整段 prompt 尚未建立 cache 时，kernel 可以直接使用当前 K/V；`DecodeOnly` 则主要从已有 cache 读取历史 K/V，而当前 token 的 K/V 已先写入 cache。

### 7.3 FlashAttention vs PagedAttention 的分工（关键区分）

| 技术 | 解决什么 | 作用层 |
|---|---|---|
| **FlashAttention** | 注意力**计算**的显存 O(n²)→O(n) + 带宽 | 注意力 kernel（怎么算注意力） |
| **PagedAttention** | KV 缓存**存储**的碎片 + 共享 | KV 缓存管理（KV 存哪） |

昇腾里两者**协作**：PagedAttention 决定"KV 按 block 存、按 slot_mapping 读写"，FlashAttention 类 kernel（`fused_infer_attention_score`）决定"算注意力时分块、数据留 SRAM"。

### 7.4 FlashAttention 原理流程图

```mermaid
flowchart TD
    A["Q, K, V 在 HBM"] --> B["分块 tiling<br/>逐块加载到 SRAM"]
    B --> C["SRAM 内算 S_ij = Q_i x K_j^T"]
    C --> D["online softmax 增量更新 m/l/O"]
    D --> E{"还有 K 块?"}
    E -->|"是"| B
    E -->|"否"| F["O_i / l_i 归一化<br/>写回 HBM"]
    F --> G["显存 O(n) 而非 O(n^2)"]
```

---

## 8. PagedAttention 实现（深度）

PagedAttention 解决**KV 缓存显存碎片 + 共享**，把 KV 缓存切成固定 block，像操作系统分页一样管理。

### 8.1 完整调用栈

```
写 KV（前向时）：
AscendAttentionBackendImpl.reshape_and_cache()     # attention_v1.py:1549
│
└─ DeviceOperator.reshape_and_cache(...)           # attention_v1.py:1541
     └─ ops.reshape_and_cache(key, value, key_cache, value_cache,
                              slot_mapping, kv_cache_dtype, k_scale, v_scale)
        # 底层 kernel：按 slot_mapping 把 K/V 追加写进分页缓存

读 KV（注意力计算时）：
forward_paged_attention()                          # attention_v1.py:1482
│
└─ torch_npu._npu_paged_attention(query, key_cache, value_cache,
                                   block_table, context_lens, ...)
   # 底层 kernel：按 block_table 从分页缓存读 KV 做注意力
```

### 8.2 上游 `PagedAttention` 类（`paged_attn.py:15`）

```python
class PagedAttention:
    @staticmethod
    def split_kv_cache(kv_cache, num_kv_heads, head_size):
        # 把 [2, num_blocks, ...] 拆成 key_cache 和 value_cache

    @staticmethod
    def write_to_paged_cache(key, value, key_cache, value_cache,
                             slot_mapping, kv_cache_dtype, k_scale, v_scale):
        ops.reshape_and_cache(key, value, key_cache, value_cache,
                              slot_mapping.flatten(), kv_cache_dtype, k_scale, v_scale)
```

**关键**：`write_to_paged_cache` 就是"把新算出的 K/V 按 `slot_mapping` 写进分页缓存"——`slot_mapping` 来自 §6 的元数据生成。

### 8.2.1 KV cache 的实际布局

昇腾普通 attention backend 声明的逻辑 cache shape 是：

```text
[2, num_blocks, block_size, num_kv_heads, head_size]
```

第一维的 `2` 分别表示 key cache 和 value cache。一个请求不会获得一整段连续的显存，而是获得若干物理 block 的编号：

```text
block_table[request_id] = [physical_block_7, physical_block_2, physical_block_19, ...]
```

逻辑 token 的位置 `t` 经过分页映射后：

```text
logical_block = t // block_size
block_offset  = t % block_size
physical_block = block_table[request_id][logical_block]
```

写入时，`slot_mapping` 通常已经把上面的计算结果压平成 kernel 所需的 slot 编号；读出时，paged attention kernel 使用 `block_table + context_lens` 遍历请求的有效 KV。这样请求的逻辑序列可以保持连续，而物理 block 可以不连续、复用或通过 copy-on-write 共享。

### 8.2.2 一次 Decode 的逐步过程

以每个请求生成一个 token 为例：

1. 模型投影得到当前 token 的 `Q/K/V`。
2. Scheduler/BlockManager 为新 token 分配一个物理 slot，并在元数据中写入 `slot_mapping` 和 `block_tables`。
3. `reshape_and_cache` 把当前 `K/V` 写入对应 block；历史 KV 不需要搬到连续张量。
4. `forward_paged_attention` 将 `Q`、`block_tables`、`seq_lens` 和分离后的 key/value cache 传给 `_npu_paged_attention`。
5. kernel 按请求遍历物理 block，取出有效历史 KV，完成 `QK^T -> mask -> softmax -> PV`，输出当前 token 的 attention result。

因此 PagedAttention 不是“把 attention 变成分页矩阵乘法”，而是让 attention kernel 能够直接消费分页 KV。真正的打分和 softmax 仍由 paged attention 或 fused attention kernel 完成。

### 8.2.3 `split_kv_cache` 为什么要变形

上游通用代码中的 `split_kv_cache()` 将带有 key/value 首维的 cache 拆成两个视图：

```python
key_cache = kv_cache[0].view(num_blocks, num_kv_heads, head_size // x, -1, x)
value_cache = kv_cache[1].view(num_blocks, num_kv_heads, head_size, -1)
```

这里的 `x = 16 // element_size()` 体现了 kernel 对 cache 内存对齐/向量化布局的要求。它不是改变数学上的 K/V，而是把连续存储解释成设备 kernel 需要的物理视图；因此不能只根据 Python 逻辑 shape 推断底层地址排列，必须同时看 backend 的 `get_kv_cache_shape()` 和 kernel 的 cache view 约定。

### 8.3 slot 与 block 的关系（回顾）

$$ \text{slot\_id} = \text{block\_number} \times \text{block\_size} + \text{block\_offset} $$

- **block**：KV 缓存的物理分配单元（每块存 `block_size` 个 token）
- **slot**：block 内部存单个 token K/V 的位置
- **slot_mapping**：`token → 全局 slot 号` 的扁平映射数组

PagedAttention 靠这个公式，把"逻辑连续的 token"映射到"物理可能不连续的 block"，实现分页。

### 8.4 PagedAttention 流程图

```mermaid
flowchart LR
    A["请求的 KV"] --> B["切成 block 页"]
    B --> C["block_table 记录<br/>逻辑页 -> 物理页"]
    C --> D["compute_slot_mapping<br/>token -> slot_id"]
    D --> E["写: reshape_and_cache<br/>按 slot 写 KV"]
    D --> F["读: paged_attention<br/>按 block_table 读 KV"]
```

---

## 9. 三个关键设计点

### 9.1 两级选型

- 先 `get_attn_backend`（`__init__` 里）：确定**全局默认后端**
- 再 `initialize_attn_backend`（KV 缓存初始化）：**按 KV cache group 逐个选**（不同层可能有不同后端，如 MLA + SFA 混合）

### 9.2 字符串反射贯穿始终

注册存字符串 → 平台切入口返回字符串 → `resolve_obj_by_qualname` 转成类。和量化、平台插件完全一致。

### 9.3 后端和 MetadataBuilder 分离

- **Backend 类**：负责"选型 + 声明能力"
- **MetadataBuilder**：负责"前向时把通用元数据转成后端专用格式"
- **Impl**：负责"真正算"

三者协作完成一次注意力计算。

---

## 10. 一次注意力前向的完整时序图

把 §6/§7/§8 串起来，看一次注意力计算从元数据到 kernel 的完整流程。

```mermaid
sequenceDiagram
    autonumber
    participant MR as NPUModelRunner
    participant BM as _build_attention_metadata
    participant BU as MetadataBuilder
    participant MF as _model_forward
    participant AT as Attention 层
    participant IM as AttentionImpl
    participant RC as reshape_and_cache
    participant K as NPU kernel

    Note over MR,BU: 阶段1: 生成元数据
    MR->>BM: _build_attention_metadata()<br/>model_runner_v1.py:2848
    BM->>BM: 算 query_start_loc/seq_lens/block_table/slot_mapping
    BM->>BU: builder.build(common_attn_metadata)
    BU->>BU: 拆分 decode/prefill + 生成 attn_mask
    BU-->>BM: AscendMetadata（后端专用）
    BM-->>MR: PerLayerAttnMetadata

    Note over MR,AT: 阶段2: 前向 + 写 KV
    MR->>MF: _model_forward()<br/>model_runner_v1.py:2658
    MF->>AT: 每层 Attention.forward(query, key, value, kv_cache, attn_metadata)
    AT->>IM: impl.forward(...)<br/>attention_v1.py:1604
    IM->>RC: reshape_and_cache(key, value, slot_mapping)
    RC->>K: ops.reshape_and_cache<br/>按 slot 写 KV 到分页缓存

    Note over IM,K: 阶段3: 算注意力
    IM->>IM: forward_impl 选 kernel<br/>按 attn_state
    IM->>K: _npu_paged_attention 或 fused_infer_attention
    K-->>IM: attention 输出
    IM-->>AT: output
    AT-->>MF: hidden_states
```

---

## 11. 总结

> 注意力后端是 vLLM 把"注意力计算"抽象成的**可插拔接口**，走「**注册（import 存字符串）→ 选型（平台切入口按配置返回类名）→ 初始化（建 MetadataBuilder）→ 前向（builder 生成元数据 + Impl 执行）**」四阶段。核心是平台切入口 `get_attn_backend_cls`（`platform.py:223`）——按 `use_mla`/`use_sparse`/`use_compress` 查表决定用 MLA/SFA/DSA/普通哪个后端。从 `vllm serve` 到它，经历 API Server → EngineCore → Worker 三次进程两次 fork，选型在 `init_device`，初始化在 `initialize_kv_cache`，执行在每个 step。
