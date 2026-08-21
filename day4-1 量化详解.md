# Day4-1：量化（Quantization）深度专题

> 本文是 **day4 系列**第一篇，系统梳理 vLLM-Ascend 的量化机制：从「什么是量化」到「量化在启动全链路的每一环」，覆盖原理、代码链路、调用栈、昇腾实现细节。
>
> 前置知识：`day3-4`（完整生命周期）、`day3-3`（Worker 初始化）、`day2-1`（启动流程）。

---

## 0. 什么是量化

量化（Quantization）= **用更少的 bit 存储/计算权重与激活值**，用一点精度换显存和速度。

```
原权重: 0.12345678 (float32, 32 bit)
量化后: 0.12        (int8 / fp8, 8 bit)   -> 显存省 4 倍
```

核心公式（以 int8 为例）：

$$
q = \text{round}(x / scale), \quad x \approx q \cdot scale
$$

- `scale` 是缩放因子，让浮点值"装进"低精度范围
- 存的时候存整数 `q`（8 bit），算的时候用 `q * scale` 还原

| 精度 | bit 数 | 特点 |
|---|---|---|
| FP32 | 32 | 原始精度，基线 |
| FP16/BF16 | 16 | 半精度，几乎无损，最常用 |
| FP8 | 8 | 浮点 8 位，硬件加速友好 |
| INT8 | 8 | 整数 8 位，经典 |
| INT4 | 4 | 更激进，精度损失明显 |

**对 LLM 推理，权重量化收益最大**（模型能装进更小的卡、跑得更快）。

---

## 0.5 量化 vs 量化 kernel（最易混淆的概念）

"量化"和"量化 kernel"是**两件不同的事**，很多人会困惑：既然量化已经存了低精度权重，计算时不就是用这个低精度吗？为什么还要"量化 kernel"？

### 核心答案：存的精度 ≠ 算的精度

你存了 int8 权重，但**硬件做矩阵乘时，默认是 fp16/fp32 的指令**。要让硬件真正用 int8 算，必须显式调用**专门的 int8 矩阵乘指令（量化 kernel）**。

```mermaid
flowchart LR
    A["int8 权重存在显存里"] --> B{"计算时用什么算?"}
    B -->|"用普通 fp16 kernel"| C["先反量化 int8->fp16<br/>再用 fp16 算<br/>= 只省显存, 不省算力"]
    B -->|"用量化 kernel"| D["直接 int8 矩阵乘<br/>= 显存算力都省"]
```

### 两者分工

| 概念 | 做什么 | 时机 | 解决什么 |
|---|---|---|---|
| **量化（quantization）** | 把权重**转成低精度**（`create_weights`） | 加载模型时 | **省显存** |
| **量化 kernel** | 用低精度**做计算**（`apply`） | 每次前向 | **省算力** |

量化只解决了"存得省"，**量化 kernel 才解决"算得快"**。

### 用生活例子理解

把书从"彩色高清"转成"黑白缩印"（= 量化，书变薄省空间）。但如果还用"看彩色书的普通眼睛"去看缩印版，得先把黑白**还原成彩色**（反量化）——书省了空间，但看的速度没变快。而"量化 kernel"就是那个**专为黑白缩印优化的机器**，直接读缩印版，又快又省。

### 技术层面的真实原因

硬件（GPU Tensor Core / NPU Cube 单元）有**两类矩阵乘指令**，是**不同的函数/算子，不会自动切换**：

| 指令 | 输入类型 | 速度 |
|---|---|---|
| 普通 GEMM | fp16 / fp32 | 基准 |
| **低精度 GEMM** | int8 / fp8 | **更快**（硬件专门加速） |

- 存了 int8 权重，但调普通 fp16 GEMM → 先反量化，还是 fp16 算，没占到低精度的便宜（weight-only 模式）
- 调低精度 GEMM（量化 kernel）→ 硬件真正用 int8 矩阵单元算，又快又省（w8a8 模式）

**量化 kernel 更快的两个原因**：
1. **数据搬运量减半**：int8 是 fp16 的一半大小，同样带宽能搬更多数据
2. **硬件吞吐更高**：Tensor Core / Cube 单元对 int8/fp8 有专门的加速电路

### 回到代码：`apply` 就是"选哪个 kernel"的地方

```python
# method_adapters.py  AscendLinearMethod
def apply(self, layer, x, bias=None):
    # 这里决定：用低精度 GEMM，还是反量化后用普通 GEMM
```

- **weight-only 量化**：`apply` 里先 `dequantize` 权重回 fp16，再调普通 fp16 GEMM
- **weight+activation 量化**（`w8a8`）：`apply` 里直接调 int8 GEMM kernel，不反量化

### 一句话总结

> 量化决定"数据是什么精度"，量化 kernel 决定"用哪个精度的指令来算"。**两者要配套**：只量化权重却用普通 kernel，等于只省显存、没省算力；只有用对应的量化 kernel，才能把低精度的红利（省显存 + 省算力）都拿到手。

---

## 1. 量化的三个阶段

量化不是"一个动作"，而是**三个阶段**，分别落在不同的时机和进程。

| 阶段 | 操作 | 时机 | 进程 |
|---|---|---|---|
| ① 注册 | 把量化方法名挂进全局表 | VllmConfig 构造**前** | API Server |
| ② 解析 | 按名字查表拿配置类 | VllmConfig 构造**前** | API Server |
| ③ 应用 | **权重 float32 → int8/fp8** | VllmConfig 构造**后** | Worker |

```mermaid
flowchart LR
    A["① 注册<br/>pre_register_and_update<br/>import 配置类"] --> B["② 解析<br/>resolve_quantization_config<br/>查表拿配置类"]
    B --> C["VllmConfig(...) 构造<br/>校验量化合法"]
    C --> D["③ 应用<br/>load_model<br/>权重转低精度"]
```

**为什么"注册"必须在"构造"前**：VllmConfig 构造时要校验量化方法是否合法（`resolve_quantization_config` 查全局表），如果 `"fp8"` 没注册就报错。所以 import（注册）必须赶在配置解析之前。

---

## 2. 昇腾量化的完整代码链路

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

### 2.1 注册装饰器（上游 vLLM 提供的扩展点）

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

这就是「**导入即注册**」的落地：`@register_quantization_config("fp8")` 装饰器在 import 时执行，把方法名和配置类挂进全局表。

### 2.2 昇腾的量化配置类（用装饰器注册）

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

### 2.3 触发注册的切入口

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

---

## 3. "ascend" 量化选项的注入（在线服务）

在线服务（`vllm serve`）时，`ascend` 量化方法**不在上游的 `--quantization` choices 里**，需要手动塞进去。

```python
# platform.py:270  pre_register_and_update() 里
if parser is not None:
    quant_action = parser._option_string_actions.get("--quantization")
    if quant_action and hasattr(quant_action, "choices") and quant_action.choices:
        if ASCEND_QUANTIZATION_METHOD not in quant_action.choices:
            quant_action.choices.append(ASCEND_QUANTIZATION_METHOD)
```

| 行 | 作用 |
|---|---|
| `if parser is not None:` | 只有 CLI 场景才做；库调用（`parser=None`）跳过 |
| `parser._option_string_actions.get("--quantization")` | 从 argparse 内部字典取 action 对象 |
| 三重防御判断 | action 存在、有 choices、choices 非空 |
| `if ASCEND_QUANTIZATION_METHOD not in ...` | 幂等性：防止重复加 |
| `choices.append(...)` | **把 `ascend` 追加进可选值列表** |

**注意**：`_option_string_actions` 是 argparse 的**私有属性**（下划线开头），直接访问属于"钻内部实现"，因为 argparse 没有公开的"改已有参数 choices"接口。

加完之后，`vllm serve model --quantization ascend` 从"非法参数报错"变成"合法参数"。

> 这里和「导入即注册」是**两件事**：改 CLI 选项是让 argparse **不拒绝** `ascend`；import 配置类是让 `ascend` **能被解析成配置类**。两者配合才能完整工作。

### 3.1 `--quantization fp8` vs `--quantization ascend`（同一个级别，不同含义）

`fp8` 和 `ascend` 是**同一个级别**的东西（都是 `--quantization` 的可选值，都是"量化方法名"），但代表的**量化方案完全不同**。

| | `--quantization fp8` | `--quantization ascend` |
|---|---|---|
| 值 | `"fp8"`（`FP8_METHOD`） | `"ascend"`（`ASCEND_QUANTIZATION_METHOD`） |
| 配置类 | `AscendFp8Config` | `AscendModelSlimConfig` |
| 本质 | **精度格式**：FP8 权重+激活量化 | **昇腾工具**：ModelSlim 模型瘦身方案 |
| 来源 | 标准量化格式，各硬件通用 | 昇腾自研的 ModelSlim 工具导出的格式 |

**关键区别：一个是"精度格式"，一个是"工具方案"**

- **`fp8`** 是一种**数值精度**（8 位浮点数），和 INT8、INT4、BF16 一样。`--quantization fp8` 就是"用 FP8 精度存权重和激活"。这是**通用概念**，NVIDIA、昇腾都支持。
- **`ascend`** 对应 `AscendModelSlimConfig`，它的 docstring 写得很清楚：`ModelSlim quantization configuration and model mappings for Ascend`。**ModelSlim** 是昇腾的**模型瘦身工具**（不只做量化，还可能做剪枝、压缩等）。`--quantization ascend` 是"用 ModelSlim 工具导出的配置来加载模型"——内部可能包含多种量化精度，是个**打包好的方案**，不是单一精度格式。

**用类比理解**：

| | 类比 |
|---|---|
| `fp8` | 指定"用 **8 位浮点**这种精度" |
| `ascend` | 指定"用**昇腾 ModelSlim 工具**处理过的模型" |

前者是"选一种精度"，后者是"选一个工具/流程"。

**为什么 §3 专门给 `ascend` 加选项，而 `fp8` 不用？**

- `fp8` 是**上游 vLLM 本来就有**的量化方法（原生 choices 里就有），所以不用手动加
- `ascend` 是**昇腾自研**的，上游不认识它，所以 §3 那段代码要手动把它塞进 `--quantization` 的 choices

看 `supported_quantization` 列表（`platform.py`）也能印证——四个方法里，`fp8` 和 `compressed-tensors` 是上游通用的，`ascend` 和 `deepseek_v4_fp8` 是昇腾特有的：

```python
supported_quantization: list[str] = [
    ASCEND_QUANTIZATION_METHOD,       # "ascend"              ← 昇腾自研
    COMPRESSED_TENSORS_METHOD,        # "compressed-tensors"  ← 上游通用
    FP8_METHOD,                       # "fp8"                 ← 上游通用
    "deepseek_v4_fp8",                # ← 昇腾特有（DeepSeek V4 专用）
]
```

> 一句话：`fp8` 是**精度格式**，`ascend` 是**工具方案**，两者同级别但不同含义。

---

## 4. 昇腾支持的量化方法总表

| 方法名 | 配置类 | 注册位置 | 说明 |
|---|---|---|---|
| `fp8` | `AscendFp8Config` | `quantization/fp8_config.py:24` | FP8 权重+激活量化 |
| `deepseek_v4_fp8` | `AscendDeepseekV4FP8Config` | `quantization/fp8_config.py:43` | DeepSeek V4 专用 FP8 |
| `compressed-tensors` | `AscendCompressedTensorsConfig` | `quantization/compressed_tensors_config.py:57` | LLM-Compressor 格式 |
| `ascend` | `AscendModelSlimConfig` | `quantization/modelslim_config.py:544` | 昇腾模型瘦身 |

这些方法名同时声明在 `platform.py` 的类属性里（`NPUPlatform.supported_quantization`），用于 auto-detect 和 `--quantization` 选项校验。

---

## 5. 昇腾量化方法实现（methods 目录）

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

**命名规则 `wXaY`** = 权重 X bit + 激活 Y bit。例如 `w4a8` = 权重 4bit、激活 8bit（更激进、更省显存但精度风险更高）。

---

## 6. 量化 kernel 集成（AscendLinearMethod）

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

**三个方法的分工**：

| 方法 | 时机 | 干什么 |
|---|---|---|
| `create_weights` | 加载权重时 | 建低精度权重 + 各种 scale |
| `process_weights_after_loading` | 加载权重后 | 算 offset/bias/deq_scale |
| `apply` | 每次前向 | 用低精度权重做 GEMM |

### 6.1 量化 kernel 的完整调用栈（前向时）

量化 kernel 的最终落点是 **`torch_npu.npu_quant_matmul`**（昇腾 NPU 的低精度矩阵乘算子）。以 `w8a8` 为例，从模型前向到 kernel 执行的完整链路：

```
模型前向（每个 step，Worker 进程）
│
├─ NPUModelRunner._model_forward()        # model_runner_v1.py:2658
│    └─ model(input_ids, positions, ...)  # 逐层前向
│
├─ 每一层 Linear 层 forward
│    └─ vllm/model_executor/layers/linear.py:379  Linear.forward()
│          └─ self.quant_method.apply(self, x, bias)   # :385 调量化方法
│
├─ AscendLinearMethod.apply()             # method_adapters.py:136
│    ├─ 算 tp_rank（o_proj/down_proj 特殊处理）
│    └─ self.quant_method.apply(layer, x, bias, tp_rank)   # 委托给具体 scheme
│
├─ 具体 scheme 的 apply（以 w8a8_static 为例）  # w8a8_static.py:88
│    ├─ if x.dtype != int8:
│    │     x = torch.ops.vllm.quantize(...)   # 输入激活量化成 int8
│    │
│    └─ output = torch_npu.npu_quant_matmul(   # ★ 量化 kernel
│          x,                                   #   int8 输入
│          layer.weight,                        #   int8 权重
│          layer.deq_scale,                     #   反量化 scale
│          bias=quant_bias,
│          output_dtype=layer.params_dtype,
│        )
│
└─ torch_npu.npu_quant_matmul              # torch_npu 底层算子
     └─ NPU Cube 单元执行 int8 矩阵乘（硬件加速）
```

### 6.2 关键代码证据（w8a8_static.py:88）

```python
def apply(self, layer, x, bias=None, tp_rank=0):
    if x.dtype != torch.int8:
        # 输入激活还不是 int8，先量化
        x = torch.ops.vllm.quantize(
            x,
            layer.aclnn_input_scale,
            layer.aclnn_input_scale_reciprocal,
            layer.aclnn_input_offset,
        )

    quant_bias = layer.quant_bias if tp_rank == 0 else None

    # ★ 真正的量化 kernel：低精度矩阵乘
    output = torch_npu.npu_quant_matmul(
        x,                        # int8 激活
        layer.weight,             # int8 权重
        layer.deq_scale,          # 反量化 scale（还原量纲）
        bias=quant_bias,
        output_dtype=layer.params_dtype,
    )
    return output
```

**两个关键步骤**：
1. **输入量化**：`torch.ops.vllm.quantize` 把 fp16 激活量化成 int8（带 scale/offset）
2. **量化矩阵乘**：`torch_npu.npu_quant_matmul` 用 int8 权重 × int8 激活，`deq_scale` 负责把结果还原回正确数值范围

### 6.3 不同量化方法的 kernel 落点

| 方法 | kernel | 说明 |
|---|---|---|
| `w8a8_static` | `torch_npu.npu_quant_matmul` | int8 权重 × int8 激活 |
| `w8a8_dynamic` | `torch_npu.npu_dynamic_quant` + `npu_quant_matmul` | 激活动态量化 |
| `w8a16` | `torch_npu.npu_weight_quant_batchmatmul` | 只量化权重，激活 fp16 |
| `w4a16` | `torch_npu.npu_convert_weight_to_int4pack` + 打包 | int4 权重 |
| `w4a4_*` | `torch_npu.npu_quant_matmul`（int4） | int4 权重 × int4 激活 |
| `*_mxfp4/mxfp8` | `torch_npu.npu_dynamic_mx_quant` + `npu_quant_matmul` | MX 格式微缩放 |

**规律**：权重+激活都量化的方法（`w8a8`、`w4a4`）走 `npu_quant_matmul`（真低精度 GEMM）；只量化权重的方法（`w8a16`、`w4a16`）走 `npu_weight_quant_batchmatmul`（权重低精度，激活仍是高精度）。

---

## 7. 量化在推理时怎么生效

```mermaid
flowchart LR
    A["低精度权重(常驻显存)"] --> B["反量化 dequant<br/>int8 -> fp16"]
    B --> C["矩阵乘法 GEMM<br/>fp16 计算"]
    C --> D["输出"]
```

- **weight-only 量化**：权重存低精度，计算时反量化回 fp16 再算（省显存，不省算力）
- **weight+activation 量化**：权重和激活都低精度，直接低精度矩阵乘（省显存又省算力，需硬件支持）

昇腾 NPU 的 **Cube 单元**原生支持 fp8/int8 矩阵乘，所以 `w8a8` 这类"权重+激活都量化"在昇腾上收益尤其大。

**量化与注意力 kernel 的呼应**：注意力后端也声明 `supported_kv_cache_dtypes`（如 fp8/int8），KV 缓存本身也可量化存储，写入时 `reshape_and_cache` 带 `kv_cache_dtype` + `k_scale/v_scale` 参数做量化写入。

---

## 8. 量化重点时序图（启动到推理）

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

---

## 9. 从 `vllm serve` 启动的完整调用栈

量化「注册」在 **API Server 进程**，量化「应用」在 **Worker 进程**，中间跨了两次进程 fork。

### 进程 1：API Server（量化「注册」）

```
vllm serve model --quantization ascend
│
├─ entrypoints/cli/main.py:17          main()
│    ├─ cmd_module.cmd_init()          # 注册 serve 子命令
│    └─ args.dispatch_function(args)   # 分发到 serve 子命令的 cmd
│
├─ entrypoints/cli/serve.py:50         cmd(args)
│    └─ uvloop.run(run_server(args))
│
├─ entrypoints/openai/api_server.py:622  run_server(args)
│    └─ async with build_async_engine_client(args)
│
├─ api_server.py:102  build_async_engine_client()
│    ├─ engine_args = AsyncEngineArgs.from_cli_args(args)
│    └─ async with build_async_engine_client_from_engine_args(...)
│
├─ api_server.py:133  build_async_engine_client_from_engine_args()
│    ├─ vllm_config = engine_args.create_engine_config()   ★ 关键
│    │     ├─ arg_utils.py:create_engine_config()
│    │     │    ├─ current_platform.pre_register_and_update()   ★ 量化「注册」
│    │     │    │     └─ platform.py:261  pre_register_and_update()
│    │     │    │          ├─ import AscendFp8Config 等 (fp8_config.py:24)
│    │     │    │          │     └─ @register_quantization_config 装饰器执行
│    │     │    │          │           └─ QUANTIZATION_METHODS.append("fp8")
│    │     │    │          └─ 给 --quantization 加 "ascend" 选项
│    │     │    └─ VllmConfig(...) 构造
│    │     │          └─ __post_init__() → check_and_update_config()
│    │     │                └─ resolve 量化配置类 (确认 "ascend" 合法)
│    │
│    └─ AsyncLLM.from_vllm_config(vllm_config, ...)
│
└─ v1/engine/async_llm.py:AsyncLLM.__init__()
     └─ self.engine_core = EngineCoreClient.make_async_mp_client(...)
          └─ 启动 EngineCore 子进程（跨进程边界）
```

### 进程 2：Worker（量化「应用」）

```
EngineCore 进程启动
│
├─ core.py:run_engine_core()          # EngineCoreProc 后台进程入口
│    └─ engine_core = EngineCoreProc(...)
│         └─ super().__init__() → EngineCore.__init__()   core.py:107
│              └─ self.model_executor = executor_class(...)  # MultiprocExecutor
│
├─ multiproc_executor.py:114  MultiprocExecutor._init_executor()
│    └─ WorkerProc.make_worker_process(...)   # 启动 Worker 子进程
│         └─ Process(target=worker_main).start()
│
├─ multiproc_executor.py:850  worker_main()
│    └─ worker = WorkerProc(...)       # multiproc_executor.py:637
│         ├─ wrapper.init_worker()     # 建 NPUWorker 对象
│         ├─ worker.init_device()      # 设备 + 建 NPUModelRunner
│         └─ worker.load_model()       ★ 量化「应用」
│
└─ vllm-ascend/worker/worker.py:696  NPUWorker.load_model()
     └─ self.model_runner.load_model()
          └─ vllm-ascend/worker/model_runner_v1.py  NPUModelRunner.load_model()
               └─ get_model() 加载权重时
                    └─ 每层调 quantization.get_quant_method(layer)
                         └─ 返回 AscendLinearMethod   method_adapters.py:34
                              ├─ create_weights()               ★ 建低精度权重 + scale
                              └─ process_weights_after_loading() ★ 算 offset/bias
```****

### 两个进程的分工

```mermaid
flowchart LR
    subgraph API["API Server 进程"]
        A["vllm serve"] --> B["create_engine_config"]
        B --> C["pre_register_and_update<br/>★ 量化注册"]
        C --> D["VllmConfig 构造<br/>校验量化合法"]
    end
    D -- "启动 EngineCore 子进程" --> E

    subgraph WC["Worker 进程"]
        E["worker_main"] --> F["init_worker"]
        F --> G["init_device"]
        G --> H["load_model<br/>★ 量化应用"]
        H --> I["create_weights<br/>权重转低精度"]
    end
```

---

## 10. 总结

> 量化 = **用更少 bit 存储/计算**，分「注册 → 解析 → 应用」三阶段：注册（`pre_register_and_update` import 配置类，装饰器挂进全局表）和解析（`resolve_quantization_config` 查表）在 **API Server 进程**的 `create_engine_config` 里；应用（`load_model` 里 `create_weights`/`process_weights_after_loading` 把权重转低精度）在 **Worker 进程**。昇腾通过 4 个量化配置类（fp8/deepseek_v4_fp8/compressed-tensors/ascend）+ 一堆 `wXaY` 方法实现，把低精度计算下推到 NPU 的 Cube 单元。
