# Day3-2：NPUModelRunner.execute_model() 逐段详解

> 本文是 **day3 系列**第二篇，聚焦 **Worker 侧**的模型执行入口 `execute_model()`。
> 前置知识：`day3-1`（EngineCore.step()）。EngineCore 的 `step()` 通过 RPC 调 `model_executor.execute_model()`，最终落到 Worker 进程的 `NPUModelRunner.execute_model()`。
>
> 源码位置：`vllm-ascend/vllm_ascend/worker/model_runner_v1.py`（`NPUModelRunner.execute_model`，约 1777 行）。
> 注意：本文讲的是 **Ascend 定制版**（`NPUModelRunner`），它继承自上游 `GPUModelRunner`，在此基础上增加了大量昇腾 NPU 专用逻辑（ACLGraph、SFA/MLA、EPLB 等）。

---

## 0. execute_model() 在整个调用链中的位置

```mermaid
flowchart LR
    A["EngineCore.step()<br/>② execute_model(non_block=True)"] -->|RPC| B["UniProcExecutor.execute_model()"]
    B -->|collective_rpc| C["Worker.execute_model()"]
    C --> D["NPUModelRunner.execute_model() ← 本文"]
    D --> E["_model_forward()<br/>真正的模型前向"]
```

关键认知：**`execute_model()` 主要负责"准备输入 + 跑前向 + 算出 logits"，但它往往不负责"采样"**。采样被拆到 `sample_tokens()` 里，两者通过 `self.execute_model_state` 这个临时状态中转。

---

## 1. 函数签名与返回值

```python
@torch.inference_mode()
def execute_model(
    self,
    scheduler_output: "SchedulerOutput",
    intermediate_tensors: IntermediateTensors | None = None,
) -> ModelRunnerOutput | IntermediateTensors | None:
```

| 部分 | 含义 |
|---|---|
| `@torch.inference_mode()` | 推理模式：禁用梯度追踪、降低内存、加速，是推理场景的标配 |
| `scheduler_output` | 调度器给的本步计划（跑哪些 token、分哪些 KV block） |
| `intermediate_tensors` | 流水线并行（PP）时，前一个 rank 传来的中间张量 |
| 返回类型 | **三选一**，见下表 |

**三种返回值的含义（重点）**：

| 返回值 | 场景 | 后续动作 |
|---|---|---|
| `None` | **最常见**：前向完成、logits 已算好并存入 `self.execute_model_state`，但**采样延迟** | 调用方必须接着调 `sample_tokens()` |
| `IntermediateTensors` | PP 模式下**非最后一个 rank**：只算出中间层，要传给下一个 rank | 传给下游 PP rank |
| `ModelRunnerOutput` | 无 token 可跑 / pooling 模型 / EC 消费方等**无需采样**的场景 | 直接返回结果 |

> 对应 `step()` 里的逻辑：
> ```python
> model_output = future.result()          # ← 这里通常拿到 None
> if model_output is None:
>     model_output = self.model_executor.sample_tokens(grammar_output)  # 接着采样
> ```

---

## 2. 整体流程总览

```mermaid
flowchart TD
    A["① 前置检查<br/>计时/状态/版本"] --> B["② 拷贝保护 scheduler_output<br/>防止污染 EngineCore 进程"]
    B --> C["③ KV 抢占处理"]
    C --> D["④ 准备输入 _prepare_inputs<br/>算 positions/logits_indices/spec_metadata"]
    D --> E["⑤ 决定 batch 执行方式<br/>cudagraph/padding/ubatch"]
    E --> F["⑥ 构建 attention metadata"]
    F --> G["⑦ _preprocess 组装张量"]
    G --> H["⑧ 前向 _model_forward<br/>得到 hidden_states"]
    H --> I["⑨ 后处理<br/>算 logits + 存入 execute_model_state"]
    I --> J["return None<br/>等待 sample_tokens()"]
```

---

## 3. 逐段详解

### 3.1 前置检查（第 1~13 行）

```python
if vllm_version_is("0.27.1"):
    if self.vllm_config.model_config.enable_return_routed_experts and self.routed_experts_initialized:
        self.routed_experts_capturer.clear_buffer()   # 清空路由专家采集 buffer（仅 0.27.1 版本）
```

- 版本兼容逻辑：0.27.1 支持返回路由专家信息，每次前向前先清空上一轮的采集 buffer。

```python
if self.ascend_config.scheduler_config.profiling_chunk_config.need_timing:
    if getattr(scheduler_output, "disable_profiling_timing", False):
        self.ascend_config.scheduler_config.profiling_chunk_config.need_timing = False
    else:
        self._sync_device()
        self._execution_start_time = time.perf_counter()   # 记录前向开始时间，用于 profiling
```

- **profiling 计时**：`need_timing` 标志跨进程通过 `scheduler_output` 传递（因为 scheduler 进程改配置单例不影响 worker 进程）。

```python
if self.execute_model_state is not None:
    raise RuntimeError("State error: sample_tokens() must be called after execute_model() returns None.")
```

- **状态一致性断言**：上一次 `execute_model()` 返回 `None` 后，必须调用 `sample_tokens()` 消费掉 `execute_model_state`，否则这里直接报错。防止"两次前向之间漏采样"。

---

### 3.2 拷贝保护 scheduler_output（第 15~40 行）

核心目的：`scheduler_output` 是**跨进程共享**的（EngineCore 进程也持有），worker 不能原地修改它。

```python
# 场景1：ngram_gpu 推测解码
if self.speculative_config is not None and self.speculative_config.use_ngram_gpu():
    num_scheduled_tokens_copy = scheduler_output.num_scheduled_tokens.copy()
    spec_decode_tokens_copy = scheduler_output.scheduled_spec_decode_tokens.copy()
    scheduler_output = replace(scheduler_output, ...)   # dataclass.replace 浅拷贝，比 deepcopy 快
```

- `replace()` 是 dataclass 的浅拷贝工具，只替换指定字段，**比 deepcopy 快很多**。

```python
# 场景2：async_scheduling + 有 spec tokens + draft_token_ids 为空
if self.use_async_scheduling and self.num_spec_tokens and self._draft_token_ids is None:
    scheduler_output = deepcopy(scheduler_output)   # 需要改内部结构，只能 deepcopy
```

```python
# 场景3：PP 且非最后一个 rank
if pp_group.world_size > 1 and not pp_group.is_last_rank:
    new_token_ids = scheduler_output.scheduled_cached_reqs.new_token_ids
    if new_token_ids and all(not token_ids for token_ids in new_token_ids):
        scheduler_output = deepcopy(scheduler_output)
        scheduler_output.scheduled_cached_reqs.new_token_ids = []   # 清空，避免下游误用
```

---

### 3.3 KV 抢占处理（第 42~47 行）

```python
if has_kv_transfer_group():
    kv_connector_metadata = scheduler_output.kv_connector_metadata
    get_kv_transfer_group().handle_preemptions(kv_connector_metadata)
```

- 启用 KV 传输（disaggregation）时，**抢占的 KV store 必须在 `_update_states()` 之前执行**，因为后者会把新分配的 block 清零，而这些 block 可能复用同样的物理 KV cache ID。

---

### 3.4 准备输入阶段（`prepare input`，第 49~175 行）

这是**方法的主体**，用 `record_function_or_nullcontext("prepare input")` 包裹，方便 profiling。

```python
with self.synchronize_input_prep():
```

- 同步输入准备（保证上一步的非阻塞 H2D DMA 完成，避免覆盖正在读取的 pinned memory）。

**(a) 修复 prev_req_id_to_index**

```python
if self.use_async_scheduling and self.num_spec_tokens and self.input_batch.prev_req_id_to_index is not None:
    for req_id in scheduler_output.scheduled_cached_reqs.req_ids:
        if req_id not in self.input_batch.prev_req_id_to_index and ... and req_state.prev_num_draft_len:
            req_state.prev_num_draft_len = 0   # 防止父类 _update_states 触发 KeyError
```

- 处理"上一步被 discard 的请求"：如果请求有 `prev_num_draft_len > 0` 但不在 `prev_req_id_to_index` 里，会 KeyError，所以先归零。

**(b) 更新持久 batch 状态**

```python
deferred_state_corrections_fn = self._update_states(scheduler_output)
```

- `_update_states` 更新 `input_batch` 和每个请求的持久状态（`num_computed_tokens` 等）。
- 返回一个 `deferred_state_corrections_fn`，是**延迟校正函数**，后面在前向之后才调用（为了不破坏异步调度）。

**(c) 各种提前返回分支**

```python
# EC transfer 且非消费方：跑 encoder，返回空 encoder 输出
if has_ec_transfer() and not get_ec_transfer().is_consumer:
    ... self._execute_mm_encoder(scheduler_output) ...
    return make_empty_encoder_model_runner_output(scheduler_output)

# 没有 token 可跑
if not num_scheduled_tokens:
    ...
    return EMPTY_MODEL_RUNNER_OUTPUT   # 或 kv_connector_no_forward
```

**(d) 提取本步要跑的 token 信息**

```python
num_reqs = self.input_batch.num_reqs
tokens = [scheduler_output.num_scheduled_tokens[i] for i in req_ids]
num_scheduled_tokens_np = np.array(tokens, dtype=np.int32)
max_num_scheduled_tokens = int(num_scheduled_tokens_np.max())
```

**(e) `_prepare_inputs()` —— 算 positions、logits_indices、spec metadata**

```python
logits_indices, spec_decode_metadata, total_num_scheduled_tokens = self._prepare_inputs(
    scheduler_output, num_scheduled_tokens_np
)
```

- 这是**输入准备的核心**，产出：
  - `logits_indices`：哪些位置需要采样（每个请求最后一个 token 的索引）
  - `spec_decode_metadata`：推测解码的元数据（draft token 布局等）
  - `total_num_scheduled_tokens`：总 token 数

**(f) 决定 batch 执行方式**

```python
cudagraph_mode, batch_desc, should_ubatch, num_tokens_across_dp, cudagraph_stats = \
    self._determine_batch_execution_and_padding(...)
```

- 决定用哪种 **cudagraph 模式**（NONE / PIECEWISE / FULL）、**padding 到多少**、是否 **ubatch**（微批）、**DP 跨 rank 的 token 数**。

**(g) 各 Ascend 专项处理**

```python
if self.cache_config.mamba_cache_mode == "align":
    mamba_utils.preprocess_mamba(...)          # Mamba 状态对齐预处理
if self.use_compress:
    ... 计算 dsa_positions_np ...              # DeepSeek V4 压缩注意力位置
```

**(h) 构建 attention metadata**

```python
attn_metadata, spec_decode_common_attn_metadata = self._build_attention_metadata(...)
self._sanitize_placeholder_input_ids_for_forward(...)
```

---

### 3.5 组装张量（`_preprocess`，第 176~183 行）

```python
input_ids, inputs_embeds, positions, intermediate_tensors, model_kwargs, ec_connector_output = \
    self._preprocess(scheduler_output, num_tokens_padded, intermediate_tensors)
update_cos_sin(positions)   # 更新 RoPE 的 cos/sin 表
```

- 把前面准备的 CPU 侧索引/位置，最终整理成喂给模型的张量。

---

### 3.6 前向执行（`forward`，第 191~213 行）

```python
with (
    record_function_or_nullcontext("forward"),
    set_ascend_forward_context(...),   # 设置 Ascend 前向上下文（aclgraph 模式、batch 描述等）
    self.maybe_get_kv_connector_output(...) as kv_connector_output,
):
    if self.cache_config.mamba_cache_mode == "align":
        mamba_utils.do_mamba_copy_block(preprocess_bufs)
    hidden_states = self._model_forward(num_tokens_padded, input_ids, positions, ...)
```

- `set_ascend_forward_context`：Ascend 特有的前向上下文，注入 ACLGraph 运行时模式、EPLB 热收集状态等。
- `_model_forward`：**真正的模型前向**（可能是 eager 也可能是 ACLGraph replay）。

---

### 3.7 后处理（`post process`，第 214~248 行）

```python
if self.use_aux_hidden_state_outputs:
    hidden_states, aux_hidden_states = hidden_states   # EAGLE3 拆出辅助隐藏状态

if not self.broadcast_pp_output:
    # —— 常见分支 ——
    if not get_pp_group().is_last_rank:
        return hidden_states   # PP 非最后 rank：返回中间张量
    if self.is_pooling_model:
        return self._pool(...) # pooling 模型：返回池化输出

    sample_hidden_states = hidden_states[logits_indices]  # 只取需要采样的位置
    logits = self.model.compute_logits(sample_hidden_states)  # 算 logits
else:
    # —— 罕见分支：broadcast_pp_output ——
    # PP 最后一个 rank 算 logits，然后广播给所有 rank
    ...
```

**(关键) 把结果存起来**

```python
self.execute_model_state = ExecuteModelState(
    scheduler_output, logits, spec_decode_metadata,
    spec_decode_common_attn_metadata, hidden_states,
    sample_hidden_states, aux_hidden_states, attn_metadata,
    positions, ec_connector_output, cudagraph_stats, batch_desc,
)
self.kv_connector_output = kv_connector_output
```

- `ExecuteModelState` 是一个 `NamedTuple`（见文件顶部），把前向产出（logits、hidden_states、metadata 等）**打包存到 `self.execute_model_state`**，供 `sample_tokens()` 后续消费。

---

### 3.8 延迟校正 + 返回 None（第 249~253 行）

```python
# batch 已经 launch，现在可以等上一步的校正了
if deferred_state_corrections_fn:
    deferred_state_corrections_fn()
return None
```

- **`deferred_state_corrections_fn` 在 batch 启动后才执行**：这是为了不阻塞异步调度，让前向先 launch 出去，再回头处理状态校正。
- **返回 `None`**：告诉调用方"前向已完成，logits 在 `execute_model_state` 里，请调 `sample_tokens()` 完成采样"。

---

## 4. 为什么要拆成 execute_model + sample_tokens 两段？

| 原因 | 说明 |
|---|---|
| **异步调度** | 前向（GPU 重活）和采样（相对轻）解耦，可以让调度器在两次之间做其他事 |
| **结构化输出** | grammar bitmask 在 EngineCore 端算，采样时再应用，需要把 logits 先存起来 |
| **PP 中间态** | 非最后 rank 只算中间层就返回，不需要采样 |

`ExecuteModelState` 这个 NamedTuple 就是两者之间的"信使"，注释里也明确写了：

> Ephemeral cached state transferred between execute_model() and sample_tokens(), after execute_model() returns None.

---

## 5. 各种 return 分支汇总

| 行号 | 条件 | 返回值 | 含义 |
|---|---|---|---|
| EC 消费方 | `has_ec_transfer() and not is_consumer` | `make_empty_encoder_model_runner_output` | 只跑 encoder，无需主模型前向 |
| 无 token | `not num_scheduled_tokens` | `EMPTY_MODEL_RUNNER_OUTPUT` | 没有活干 |
| PP 非最后 rank | `not is_last_rank` | `hidden_states`(IntermediateTensors) | 传给下游 PP |
| pooling 模型 | `is_pooling_model` | `_pool(...)` 输出 | 池化任务直接返回 |
| 正常生成 | 走到最后 | `None` | logits 已存，等 `sample_tokens()` |

---

## 6. 与 EngineCore.step() 的完整闭环

```mermaid
sequenceDiagram
    participant EC as EngineCore
    participant W as NPUModelRunner

    EC->>W: execute_model(scheduler_output)
    W->>W: 准备输入 + 前向 + 算 logits
    W-->>EC: return None（logits 存入 execute_model_state）
    EC->>W: sample_tokens(grammar_output)
    W->>W: 取 logits + 采样 + 生成 ModelRunnerOutput
    W-->>EC: return ModelRunnerOutput
```

这就是 `day3-1` 里 `step()` 中那两行代码的 Worker 侧真相：

```python
model_output = future.result()          # → 拿到 None
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)  # → 真正采样
```

---

## 7. 一句话总结

> `NPUModelRunner.execute_model()` 是 Worker 侧的**"准备输入 → 前向 → 算 logits"三段式**：它做大量 Ascend 专用处理（ACLGraph、SFA/MLA、EPLB、Mamba 对齐），前向完成后把 logits 及中间状态打包进 `execute_model_state` 并返回 `None`，**把采样任务留给 `sample_tokens()`**，从而支持异步调度和结构化输出的解耦设计。
