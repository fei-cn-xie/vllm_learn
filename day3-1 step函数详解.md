# Day3-1：EngineCore.step() 函数逐行详解

> 本文是 **day3 系列**的第一篇，聚焦 EngineCore 的**最小执行单元**：`step()` 函数。
> 前置知识：`day2-1`（启动与请求流程）、`day2-2`（请求处理流程）。本文回答一个问题——**每调一次 `step()`，EngineCore 内部到底发生了什么**。
>
> 源码位置：`vllm/vllm/v1/engine/core.py`（`EngineCore.step`，约 583 行）。

---

## 0. step() 在整个架构中的位置

`step()` 是 EngineCore 的**内层循环心脏**。它被 busy loop 反复调用：

```mermaid
flowchart TD
    A["run_busy_loop()<br/>while _handle_shutdown()"] --> B["_process_input_queue()<br/>等待/收取请求"]
    B --> C["_process_engine_step()"]
    C --> D["self.step_fn()"]
    D --> E["step() ← 本文主角"]
    E --> F["post_step(model_executed)"]
```

关键点：
- `self.step_fn` 在 `__init__` 里被赋值为 `self.step`（普通场景）或 `self.step_with_batch_queue`（PP 流水线并行场景，`batch_queue_size > 1`）。
- 本文只讲 `step()`，即**没有 batch queue** 的同步（一次调度 → 一次执行 → 一次采样）路径。

---

## 1. 函数签名与返回值

```python
def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
```

| 部分 | 含义 |
|---|---|
| `self` | EngineCore 实例 |
| 返回类型 `dict[int, EngineCoreOutputs]` | **输出字典**，key 是 `client_index`（哪个客户端），value 是该客户端的输出 |
| 返回类型 `bool` | **`model_executed` 标志**：本次 step 是否真正执行了模型前向 |

> `EngineCoreOutputs` 里装的是本轮新采样出的 token、结束的请求、统计信息等，最终会被放进 `output_queue` 回传给 API Server。

```python
    """Schedule, execute, and make output.

    Returns tuple of outputs and a flag indicating whether the model
    was executed.
    """
```

Docstring 一句话概括了三大职责：
1. **Schedule** —— 调度（决定跑哪些请求、分 KV block）
2. **Execute** —— 执行（让 Worker 做前向）
3. **Make output** —— 产出（采样出 token、生成结果）

---

## 2. 逐行注释版源码

```python
def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
    """Schedule, execute, and make output.
    调度、执行并产出结果。

    Returns tuple of outputs and a flag indicating whether the model
    was executed.
    返回 (输出字典, 模型是否被执行) 二元组。
    """

    # 检查调度器里是否还剩下请求：
    # —— 未完成的请求；或者已完成但还没从 batch 里移除的请求。
    if not self.scheduler.has_requests():
        # 没有任何请求，本次 step 什么都不做，
        # 返回空输出 + False（模型没有执行）。
        return {}, False

    # ① 调度：让调度器决定这一 step 要运行哪些请求、分配多少 KV cache block。
    # 参数 _should_throttle_prefills()：DP（数据并行）场景下是否节流 prefill，
    #   普通 EngineCore 恒返回 False（不节流）。
    # 返回值 scheduler_output：本次调度的结果（含每个请求分到的 token/block 计划）。
    scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())

    # ② 执行：把调度结果交给 executor，非阻塞地提交给 Worker 做前向计算。
    # non_block=True 表示"提交后立刻返回一个 Future"，不等结果，
    #   真正的 GPU 计算在 Worker 进程里异步进行。
    future = self.model_executor.execute_model(scheduler_output, non_block=True)

    # 提前获取结构化输出（grammar 约束）的 bitmask，
    # 它限制了采样时哪些 token 可以被选中（如 JSON 模式、正则约束）。
    grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)

    # with 同时进入两个上下文管理器：
    with (
        # ① 捕获本次迭代的统计细节（迭代序号、ctx/generation 请求数等）
        self.capture_iteration_details(scheduler_output) as iteration_details,
        # ② 若下面代码抛异常，则 dump 详细日志便于排查
        self.log_error_detail(scheduler_output),
    ):
        # ③ 阻塞等待：等 Worker 前向完成，拿到模型输出（logits / 已采样 token）。
        model_output = future.result()

        # 如果输出是 None（通常发生在需要延迟采样的结构化输出场景），
        # 则在这里手动调用 sample_tokens 用 grammar bitmask 采样出 token。
        if model_output is None:
            model_output = self.model_executor.sample_tokens(grammar_output)

    # 处理模型执行期间发生的 abort（取消）请求：
    # 把 aborts_queue 里积压的请求批量 abort 掉。
    self._process_aborts_queue()

    # ④ 更新调度器状态：根据模型输出采样出最终 token，
    # 产出 EngineCoreOutputs（新 token、结束请求、统计等）。
    engine_core_outputs = self.scheduler.update_from_output(
        scheduler_output, model_output
    )

    # 把刚才捕获的迭代统计细节附加到输出上。
    self._attach_iteration_details(engine_core_outputs, iteration_details)

    # 返回结果：
    #  - engine_core_outputs：本轮产出
    #  - total_num_scheduled_tokens > 0：本次是否真的调度了 token
    #    （> 0 说明模型真正跑了一次，用作 model_executed 标志）
    return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

---

## 3. 逐行详解表

| 行 | 代码 | 作用 |
|---|---|---|
| 1 | `def step(self) -> ...` | 定义函数，返回 `(输出字典, bool)` |
| 2-5 | docstring | 说明职责：调度、执行、产出 |
| 10 | `if not self.scheduler.has_requests():` | 无请求快速退出 |
| 11 | `return {}, False` | 空输出 + 未执行 |
| 13 | `scheduler_output = self.scheduler.schedule(...)` | **① 调度** |
| 14 | `future = self.model_executor.execute_model(..., non_block=True)` | **② 执行**（异步提交） |
| 16 | `grammar_output = self.scheduler.get_grammar_bitmask(...)` | 取结构化输出 bitmask |
| 17-20 | `with (...)` | 进入统计捕获 + 异常日志两个上下文 |
| 22 | `model_output = future.result()` | **③ 阻塞等结果** |
| 23-24 | `if model_output is None:` | 补采样（结构化输出场景） |
| 28 | `self._process_aborts_queue()` | 处理执行期间的 abort |
| 29-31 | `engine_core_outputs = self.scheduler.update_from_output(...)` | **④ 更新 + 采样产出** |
| 33 | `self._attach_iteration_details(...)` | 附加迭代统计 |
| 36 | `return ...` | 返回输出 + `model_executed` 标志 |

---

## 4. 四大阶段（核心记忆点）

```mermaid
flowchart LR
    A["① schedule()<br/>调度：挑请求 + 分 KV block"] --> B["② execute_model()<br/>非阻塞提交给 Worker"]
    B --> C["③ future.result()<br/>阻塞等前向完成"]
    C --> D["④ update_from_output()<br/>采样 token + 产出结果"]
```

| 阶段 | 方法 | 阻塞？ | 说明 |
|---|---|---|---|
| ① 调度 | `scheduler.schedule()` | 否 | CPU 端决定本 step 跑什么，返回 `SchedulerOutput` |
| ② 执行 | `model_executor.execute_model(non_block=True)` | 否 | 把计划发给 Worker，立即返回 `Future` |
| ③ 等待 | `future.result()` | **是** | 等 GPU 前向 + 采样完成 |
| ④ 产出 | `scheduler.update_from_output()` | 否 | 用输出更新调度器状态，生成最终结果 |

> **为什么 `execute_model` 用 `non_block=True`？**
> 因为 Worker 是独立进程，通过 RPC 通信。非阻塞提交后，EngineCore 可以先去拿 grammar bitmask、做其他准备工作，最后再用 `future.result()` 统一等待，减少空等。

---

## 5. 关键细节解读

### 5.1 `has_requests()` 检查

```python
if not self.scheduler.has_requests():
    return {}, False
```

这是**快速退出**：如果调度器里既没有未完成请求，也没有"已完成但还没从 batch 移除"的请求，整个 step 就跳过，直接返回 `({}, False)`。busy loop 靠 `model_executed=False` 判断本步没跑模型，进而决定是否 sleep/等新请求。

### 5.2 `model_executed` 标志怎么来的

```python
return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

`total_num_scheduled_tokens > 0` 表示本次调度**真的安排了 token 去算**。如果调度结果里没有任何 token（比如所有请求都在等待中），则为 `False`，上层（`_process_engine_step`）会据此决定是否 `time.sleep` 让出 GIL。

### 5.3 `grammar_output` 与补采样

```python
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
...
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
```

正常情况：Worker 在前向 + 采样一步完成，`model_output` 直接有值。
特殊场景（结构化输出 / 延迟采样）：`model_output` 为 `None`，需要 EngineCore 端用 grammar bitmask 手动 `sample_tokens`。bitmask 的作用是**屏蔽掉不符合语法约束的 token**。

### 5.4 `_process_aborts_queue()` 的位置

它放在 `future.result()` 之后、`update_from_output` 之前。原因是：在模型执行的这段时间里，可能有用户取消了请求（abort）。先处理这些 abort，再更新调度器状态，避免对已取消的请求继续产出结果。

---

## 6. 与 busy loop 的衔接

`step()` 本身只管"一步"，它被 `_process_engine_step()` 调用：

```python
def _process_engine_step(self) -> bool:
    # Step the engine core.
    outputs, model_executed = self.step_fn()      # ← 调 step()
    # Put EngineCoreOutputs into the output queue.
    for output in outputs.items() if outputs else ():
        self.output_queue.put_nowait(output)       # 结果进 output_queue
    # Post-step hook.
    self.post_step(model_executed)                 # 处理 draft token 等后置逻辑

    if not model_executed and self.scheduler.has_requests():
        time.sleep(0.001)                          # 没跑模型但有活，短暂让出 GIL
    return model_executed
```

而 `_process_engine_step()` 又被 `run_busy_loop()` 的 `while` 循环反复调用。所以整体节奏是：

```
while 运行:
    收请求 → step()（调度→执行→采样）→ 结果进队列 → 回传前端 → 循环
```

---

## 7. 一句话总结

> `step()` 是 EngineCore 的原子操作：**一次"调度 → 提交前向 → 等结果 → 采样产出"的完整闭环**，返回本轮输出和"是否真跑了模型"的标志。它被 busy loop 高频调用，构成了 vLLM 持续生成 token 的根本动力。
