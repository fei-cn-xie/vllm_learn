# Day2-2：vLLM V1 请求处理流程

> 本文接续 `day2-1启动和请求流程.md`，聚焦**运行期**：一个 HTTP 请求从进来到返回完整结果，走过了哪些代码路径。
> 前置知识：EngineCore 已启动就绪，`engine_client`（`AsyncLLM` 实例）已注入 FastAPI 的 `app.state`。

## 0. 一个请求的完整生命周期（总览）

```mermaid
flowchart TD
    subgraph 前端["API Server 进程（异步）"]
        A["HTTP 请求"] --> B["FastAPI 路由"]
        B --> C["OpenAI 服务层<br/>OpenAIServingChat"]
        C --> D["AsyncLLM.generate()"]
        D --> E["InputProcessor<br/>prompt → EngineCoreRequest"]
        E --> F["OutputProcessor 本地登记"]
        F --> G["add_request_async() ZMQ 发送"]
    end

    subgraph 后端["EngineCore 进程（同步 busy loop）"]
        G --> H["input 线程 recv + decode"]
        H --> I["input_queue"]
        I --> J["busy loop → scheduler.add_request"]
        J --> K["step() → schedule()<br/>分配 KV block"]
        K --> L["execute_model() → Worker 前向"]
        L --> M["update_from_output() 采样"]
        M --> N["output_queue"]
        N --> O["output 线程 ZMQ 回传"]
    end

    subgraph 前端2["API Server 进程（异步）"]
        O --> P["process_outputs_socket 收 + decode"]
        P --> Q["output_handler → OutputProcessor<br/>detokenize"]
        Q --> R["yield 流式返回给用户"]
    end
```

---

## 1. 第一步从哪走读：HTTP 到 `AsyncLLM.generate()`

这是最关键的走读入口。**从路由装饰器开始**。

### 1.1 路由入口（`api_router.py`）

```python
# vllm/vllm/entrypoints/openai/chat_completion/api_router.py:40
@router.post(
    "/v1/chat/completions",                    # ← 请求路径
    dependencies=[Depends(validate_json_request)],
    ...
)
@with_cancellation
@load_aware_call
async def create_chat_completion(request: ChatCompletionRequest, raw_request: Request):
    ...
    handler = chat(raw_request)                              # 拿 serving 处理器
    generator = await handler.create_chat_completion(request, raw_request)  # 核心调用
```

- **chat 接口**：`openai/chat_completion/api_router.py:40`
- **completion 接口**：`openai/completion/api_router.py:34`

### 1.2 拿处理器（`api_router.py:32`）

```python
def chat(request: Request) -> OpenAIServingChat | None:
    return request.app.state.openai_serving_chat   # ← 从 app.state 取出处理器
```

`openai_serving_chat` 是**启动时**注入的（见 §1.5）。

### 1.3 调 serving 处理器（`serving.py`）

```python
# api_router.py:60
generator = await handler.create_chat_completion(request, raw_request)
```

跳到 `OpenAIServingChat.create_chat_completion`（`serving.py:225`），这里是**业务处理**：校验模型、渲染 prompt、构造 `SamplingParams`。

### 1.4 调 `engine_client.generate()`（`serving.py:351`）

```python
generator = self.engine_client.generate(
    engine_input,
    sampling_params,
    sub_request_id,
    lora_request=lora_request,
    ...
)
```

`self.engine_client` 就是 **`AsyncLLM` 实例**，这一步调用 `AsyncLLM.generate()`，进入 v1 引擎前端。

### 1.5 `engine_client` 从哪来（启动时注入）

```mermaid
flowchart TD
    A["启动: build_async_engine_client()<br/>返回 AsyncLLM"] --> B["init_app_state(engine_client, ...)<br/>api_server.py:551"]
    B --> C["init_generate_state(engine_client, ...)<br/>generate/api_router.py:173"]
    C --> D["OpenAIServingChat(engine_client=engine_client, ...)"]
    D --> E["state.openai_serving_chat = OpenAIServingChat(...)"]
    E --> F["请求时: handler = app.state.openai_serving_chat"]
    F --> G["handler.engine_client.generate()<br/>= AsyncLLM.generate()"]
```

**走读顺序表**：

| 顺序 | 文件 | 方法/位置 | 看什么 |
|---|---|---|---|
| 1 | `openai/chat_completion/api_router.py:40` | `create_chat_completion` | 路由入口 + 拿 handler |
| 2 | `openai/chat_completion/serving.py:225` | `create_chat_completion` | 业务处理（校验、渲染） |
| 3 | `openai/chat_completion/serving.py:351` | `self.engine_client.generate(...)` | 调引擎 |
| 4 | `v1/engine/async_llm.py` | `AsyncLLM.generate()` | v1 异步前端入口 |

---

## 2. 前端处理（API Server 进程，异步）

### 2.1 `AsyncLLM.generate()`（异步生成器）

`generate()` 是 **API 层和引擎层的交界**。它是个 `async generator`，返回 `RequestOutput` 流：

```python
async def generate(self, prompt, sampling_params, request_id, ...):
    q = await self.add_request(request_id, prompt, sampling_params, ...)
    finished = False
    while not finished:
        out = q.get_nowait() or await q.get()
        finished = out.finished
        if out is not STREAM_FINISHED:
            yield out   # ← 流式吐给用户
```

### 2.2 `add_request()` → `InputProcessor`

`generate()` 内部第一步是 `add_request()`，核心是**把用户输入转成引擎能消费的标准请求**：

```python
request = await self.input_processor.process_inputs_async(
    request_id, prompt, params, ...
)
```

`InputProcessor` 的产物是 **`EngineCoreRequest`**（含 `prompt_token_ids`、`sampling_params` 等）。

### 2.3 `_add_request()` 分两路

```python
async def _add_request(self, request, prompt, parent_req, index, queue):
    # ① 本地登记（等结果回来 detokenize）
    self.output_processor.add_request(request, prompt, parent_req, index, queue)
    # ② 跨进程发送（真正"进入 v1 引擎"）
    await self.engine_core.add_request_async(request)
```

- ① `OutputProcessor`：本地登记，负责后续 detokenize。
- ② `add_request_async()`：**跨进程瞬间**——ZMQ `ROUTER→DEALER` 发请求。

---

## 3. 后端处理（EngineCore 进程，同步 busy loop）

### 3.1 input 线程收包（`process_input_sockets`）

```python
type_frame, *data_frames = input_socket.recv_multipart()
if request_type == EngineCoreRequestType.ADD:
    req = add_request_decoder.decode(data_frames)     # 反序列化
    request = self.preprocess_add_request(req)        # 转成内部 Request
self.input_queue.put_nowait((request_type, request))  # 塞进队列
```

### 3.2 busy loop 主循环（`run_busy_loop`，`core.py:1375`）

这是 EngineCore 进程的**心脏**——一个同步的无限循环，每轮做「消费输入 → 调度执行 → 出结果」三件事：

```python
# core.py:1375
@fault_tolerant_wrapper
def run_busy_loop(self):
    while self._handle_shutdown():
        # 1) Poll the input queue until there is work to do.
        self._process_input_queue()
        # Publish request counts before and after GPU step to ensure freshness.
        self._maybe_publish_request_counts()
        # 2) Step the engine core and return the outputs.
        self._process_engine_step()
        self._maybe_publish_request_counts()
    raise SystemExit
```

#### 循环结构逐行拆解

| 行 | 调用 | 作用 |
|---|---|---|
| `while self._handle_shutdown()` | 循环条件 | 检查是否要停机，正常时返回 `True` 继续跑 |
| `self._process_input_queue()` | **消费输入** | 从 `input_queue` 取请求，喂给 scheduler |
| `self._maybe_publish_request_counts()` | 发布计数 | DP 模式下把请求计数发给 coordinator（单卡无操作） |
| `self._process_engine_step()` | **真正推理** | 调 `step_fn()` → `step()`，调度 + 执行 + 出结果 |
| `self._maybe_publish_request_counts()` | 再次发布 | GPU 步之后刷新计数 |

#### 关键：`_process_input_queue()` 做了什么（`core.py:1398`）

```python
def _process_input_queue(self):
    while not self.has_work() and self.is_running():
        # 没有工作就阻塞等 input_queue 来活
        req = self.input_queue.get(block=True)
        self._handle_client_request(*req)   # 分发请求
    # 处理积压的所有请求
    while not self.input_queue.empty():
        req = self.input_queue.get_nowait()
        self._handle_client_request(*req)
```

`_handle_client_request` 按类型分发（`core.py:1573`）：

```python
if request_type == EngineCoreRequestType.ADD:
    self.add_request(req, request_wave)      # → scheduler.add_request()
elif request_type == EngineCoreRequestType.ABORT:
    self.abort_requests(request)
elif request_type == EngineCoreRequestType.UTILITY:
    ...                                       # utility 方法（LoRA、sleep 等）
```

#### 关键：`_process_engine_step()` 做了什么（`core.py:1432`）

```python
def _process_engine_step(self) -> bool:
    outputs, model_executed = self.step_fn()   # 调 step() 或 step_with_batch_queue()
    for output in outputs.items():
        self.output_queue.put_nowait(output)   # 结果塞进 output_queue
    self.post_step(model_executed)
    return model_executed
```

**这就是"生成"的触发点**：`step_fn()` 内部走到 `step()`（`core.py:583`），完成调度 → Worker 前向 → 采样，产出的 `EngineCoreOutputs` 被放进 `output_queue`。

#### 循环整体节奏

```mermaid
flowchart TD
    A["while _handle_shutdown()"] --> B["_process_input_queue()<br/>消费新请求"]
    B --> C["_maybe_publish_request_counts()"]
    C --> D["_process_engine_step()<br/>★ 调度 + 执行 + 采样"]
    D --> E["_maybe_publish_request_counts()"]
    E --> A
    D -.->|"产出结果"| F["output_queue"]
    F -.->|"output 线程搬运"| G["ZMQ 回传前端"]
```

### 3.3 Scheduler 入队（`Scheduler.add_request`）

```python
self._enqueue_waiting_request(request)     # 放进 waiting 队列
self.requests[request.request_id] = request  # 登记
```

此时请求状态是 `WAITING`。

---

## 4. 真正的推理（调度 + 执行）

### 4.1 `_process_engine_step()` —— 触发推理的入口（`core.py:1432`）

busy loop 的 `_process_engine_step()` 是「真正产生 token」的地方，它内部调 `step_fn()`：

```python
# core.py:1432
def _process_engine_step(self) -> bool:
    """Called only when there are unfinished local requests."""
    # Step the engine core.
    outputs, model_executed = self.step_fn()   # ★ 调 step() 或 step_with_batch_queue()
    # Put EngineCoreOutputs into the output queue.
    for output in outputs.items() if outputs else ():
        self.output_queue.put_nowait(output)   # 结果塞进 output_queue
    # Post-step hook.
    self.post_step(model_executed)

    # If no model execution happened but there is still scheduler work
    # (e.g. WAITING_FOR_REMOTE_KVS or delayed KV connector frees), yield
    # the GIL briefly to allow background transfer threads to make progress.
    if not model_executed and self.scheduler.has_requests():
        time.sleep(0.001)

    return model_executed
```

#### 逐步拆解

| 行 | 作用 |
|---|---|
| `self.step_fn()` | **真正推理**：`step()` 或 `step_with_batch_queue()`（`__init__` 里二选一绑定），完成「调度 → Worker 前向 → 采样」 |
| `output_queue.put_nowait(output)` | 把生成的 `EngineCoreOutputs` 交给 output 线程，output 线程再 ZMQ 发回前端 |
| `self.post_step(model_executed)` | 步后 hook：推测解码时更新 draft token ids，普通模型基本 no-op |
| `time.sleep(0.001)` | 模型没执行但还有活（如等远程 KV transfer），主动让出 GIL，让后台传输线程推进 |

#### `step_fn()` 内部（`step()`，`core.py:583`）

```python
def step(self):
    if not self.scheduler.has_requests():
        return {}, False
    scheduler_output = self.scheduler.schedule(...)        # ★ ① 调度
    future = self.model_executor.execute_model(scheduler_output, non_block=True)  # ② 执行
    model_output = future.result()                          # ③ 等 Worker 算完
    engine_core_outputs = self.scheduler.update_from_output(  # ④ 采样出 token
        scheduler_output, model_output
    )
    return engine_core_outputs, ...
```

### 4.2 `schedule()` 做两件事

- 从 `waiting` 挑请求，计算能调度多少 token。
- 调 `kv_cache_manager.allocate_slots()` **分配 KV cache block**。
- 请求状态 `WAITING → RUNNING`，产出 `SchedulerOutput`。

### 4.3 Worker 前向

`execute_model()` 通过 executor（`collective_rpc`）把 `SchedulerOutput` 发给 **Worker**，GPU 前向计算，返回 `ModelRunnerOutput`。

### 4.4 采样 + 更新状态

```python
engine_core_outputs = self.scheduler.update_from_output(scheduler_output, model_output)
```

`update_from_output` 采样、检查 stop、更新 `num_computed_tokens`、释放 KV block，产出 `EngineCoreOutputs`。

### 4.5 核心结论：生成 / 传输 / 取结果 三段式

容易混淆的是：`outputs = await self.outputs_queue.get()` 只是**取结果**，真正的**生成**在更早的 `step()`。下面这张图把整条链路切成三段：

```mermaid
flowchart TD
    subgraph 生成["① 真正的生成（EngineCore + Worker 进程）"]
        A["busy loop: _process_engine_step()"] --> B["step()  core.py:583"]
        B --> C["scheduler.schedule() 分配 KV block"]
        C --> D["model_executor.execute_model()"]
        D --> E["★ Worker GPU 前向计算<br/>产生 logits/token"]
        E --> F["scheduler.update_from_output() 采样"]
        F --> G["产出 EngineCoreOutputs<br/>含 new_token_ids"]
    end

    subgraph 传输["② 传输（跨进程搬运）"]
        G --> H["output_queue"]
        H --> I["output 线程 ZMQ PUSH"]
        I --> J["前端 process_outputs_socket 收"]
        J --> K["outputs_queue.put()"]
    end

    subgraph 取结果["③ 取结果（API Server 进程）"]
        K --> L["outputs = await outputs_queue.get()<br/>★ 只是取出，不生成"]
    end
```

**对应关系**：

| 段 | 位置 | 关键代码 | 干什么 |
|---|---|---|---|
| ① 生成 | `core.py:583` 的 `step()` → `execute_model()` → Worker | `execute_model()` + `update_from_output()` | 前向算 logits + 采样出新 token |
| ② 传输 | `output_queue` → output 线程 → ZMQ → `outputs_queue` | `process_output_sockets` | 把结果搬运到前端 |
| ③ 取结果 | `core_client.py:1102` 的 `get()` | `await self.outputs_queue.get()` | 只是从队列拿，**不产生任何东西** |

---

## 5. 回传与输出（API Server 进程）

### 5.1 结果出队 + ZMQ 回传

busy loop 把 `EngineCoreOutputs` 放进 `output_queue`，**output 线程**（`process_output_sockets`）序列化后 `PUSH→PULL` 发回 API 进程。

### 5.2 前端接收

`AsyncMPClient` 的 `process_outputs_socket` 任务收消息 → 放进 `outputs_queue`。

### 5.3 Detokenize + 流式返回

`AsyncLLM._run_output_handler` 后台任务取出结果 → `OutputProcessor`：
- token ids **detokenize** 成文本。
- 推到对应请求的 `RequestOutputCollector` 队列。
- `generate()` 的 `yield` 把 `RequestOutput` 吐给用户。

---

## 6. 三进程时序图（一个请求）

```mermaid
sequenceDiagram
    autonumber
    participant U as 客户端(HTTP)
    participant API as API Server 进程
    participant EC as EngineCore 进程
    participant W as Worker 进程

    U->>API: POST /v1/chat/completions
    API->>API: FastAPI 路由 → OpenAI 服务层
    API->>API: AsyncLLM.generate()
    API->>API: InputProcessor 转成 EngineCoreRequest
    API->>API: OutputProcessor 本地登记
    API->>EC: ZMQ 发 add_request
    EC->>EC: input 线程 → input_queue
    EC->>EC: busy loop → scheduler.add_request
    EC->>EC: step() → schedule() 分配 KV block
    EC->>W: execute_model() 前向计算
    W-->>EC: ModelRunnerOutput
    EC->>EC: update_from_output() 采样
    EC-->>API: ZMQ 回传 EngineCoreOutputs
    API->>API: OutputProcessor detokenize
    API-->>U: 流式返回 token
```

---

## 7. 关键触发点对照表

| 阶段 | 触发点 | 进程 | 文件 |
|---|---|---|---|
| 路由入口 | `create_chat_completion` | API | `api_router.py:40` |
| 业务处理 | `OpenAIServingChat.create_chat_completion` | API | `serving.py:225` |
| 调引擎 | `self.engine_client.generate()` | API | `serving.py:351` |
| v1 前端 | `AsyncLLM.generate()` | API | `async_llm.py` |
| 跨进程 | `add_request_async()` | API → EngineCore | `core_client.py` |
| 入队 | `scheduler.add_request()` | EngineCore | `scheduler.py` |
| 真正推理 | `step()` → `execute_model()` | EngineCore → Worker | `core.py` |
| 结果回传 | `output_queue` → `process_output_sockets` | EngineCore → API | `core.py` |
| 给用户 | `OutputProcessor` detokenize + `yield` | API | `async_llm.py` |

---

## 8. EngineCore 停机（shutdown）流程

停机 ≠ 暂停/睡眠，而是**彻底关闭 EngineCore 进程并释放所有资源**。

### 8.1 三个概念区分

| 概念 | 英文 | 进程还活着吗 | 做了什么 |
|---|---|---|---|
| **停机/关闭** | shutdown | ❌ 进程退出 | 释放模型权重、KV cache、退出 busy loop |
| 暂停 | pause | ✅ 活着 | 暂停调度，不接受新请求 |
| 睡眠 | sleep | ✅ 活着 | offload 权重到 CPU、释放 KV，可唤醒 |

### 8.2 停机触发链（Ctrl+C / kill）

```mermaid
flowchart TD
    A["收到 SIGINT/SIGTERM<br/>(Ctrl+C 或 kill)"] --> B["signal_handler<br/>run_engine_core 里注册"]
    B --> C["shutdown_state = REQUESTED<br/>signal_callback.trigger() 唤醒循环"]
    C --> D["busy loop 下一轮<br/>while _handle_shutdown() 检测到"]
    D --> E{"shutdown_timeout == 0?"}
    E -- 是(abort) --> F["立即中止所有 in-flight 请求<br/>finish_requests(FINISHED_ABORTED)"]
    E -- 否(drain) --> G["慢慢等 in-flight 请求跑完"]
    F --> H["has_work() == False"]
    G --> H
    H --> I["返回 False，退出 while 循环"]
    I --> J["raise SystemExit"]
    J --> K["finally: engine_core.shutdown()<br/>★ 真正释放资源"]
```

### 8.3 关键代码

**① 信号处理器（`run_engine_core` 里，`core.py:1300` 附近）** —— 只改状态，不杀进程：

```python
def signal_handler(signum, frame):
    engine_core.shutdown_state = EngineShutdownState.REQUESTED   # ★ 只改状态
    signal_callback.trigger()                                     # 唤醒阻塞的循环

signal.signal(signal.SIGTERM, signal_handler)   # 注册 SIGTERM
signal.signal(signal.SIGINT, signal_handler)    # 注册 SIGINT（Ctrl+C）
```

**② 停机状态机（`_handle_shutdown`，`core.py:1477`）** —— 三态：

| 状态 | 含义 | 循环表现 |
|---|---|---|
| `RUNNING` | 正常运行 | `return True` 继续跑 |
| `REQUESTED` | 收到信号 | 转成 `SHUTTING_DOWN`，按 abort/drain 处理 |
| `SHUTTING_DOWN` | 正在停机 | 等 `has_work()` 为 False 时退出 |

**③ 真正释放资源（`EngineCore.shutdown`，`core.py:908`）**：

```python
def shutdown(self):
    self.model_executor.shutdown()   # 释放 Worker 进程 + GPU 显存（模型权重、KV cache）
    self.scheduler.shutdown()        # 关闭 scheduler（connector、event publisher）
    gc.unfreeze()                    # 撤销启动时的 gc.freeze
    cleanup_dist_env_and_memory()    # 清理分布式环境
```

### 8.4 关键点

1. **信号处理器只"改状态"，不"杀进程"**：`signal_handler` 里没有 `sys.exit()` 或 `raise`，只是设状态 + 唤醒循环，真正的退出由 busy loop 完成，保证优雅停机。

2. **每轮循环开头才检查**：信号随时到达，但 busy loop 只在**下一轮 `while self._handle_shutdown()`** 才处理。当前正在执行的 GPU 步会跑完。

3. **`abort` vs `drain`**：由 `shutdown_timeout` 决定——`0` 则立即中止所有请求，否则慢慢排空。

---

## 9. 一句话总结

请求进来后：
1. **路由**（`api_router.py`）→ **服务层**（`serving.py`）→ **`engine_client.generate()`**（即 `AsyncLLM.generate()`）。
2. **前端**：`InputProcessor` 转成 `EngineCoreRequest`，`OutputProcessor` 本地登记，`add_request_async()` 跨进程发送。
3. **后端**：input 线程 → input_queue → busy loop → `scheduler.add_request()` → `step()` 调度分配 KV block → Worker 前向 → 采样。
4. **回传**：output 线程 ZMQ 回传 → `OutputProcessor` detokenize → `yield` 流式返回。

整个过程是 **异步前端 + 同步引擎 + 多进程 Worker** 三层协作，通过 ZMQ + 内部队列解耦。
