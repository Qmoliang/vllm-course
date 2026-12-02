# 第 5 讲　调度与结构化输出
> [English](../en/lesson-05-scheduling.md) | 中文

| 项目 | 内容 |
|---|---|
| 时长 | 约 60 分钟 |
| 前置知识 | 第 1 讲（批大小与算术强度）、第 4 讲（KV 块的分配） |

## 学习目标

1. 说明静态批处理为什么浪费，连续批处理（迭代级调度）怎样解决。
2. 解释长 prompt 为什么会让正在生成的请求“卡一下”，chunked prefill 怎样缓解。
3. 讲清 vLLM V1 调度器的“统一 token 预算”，以及它为什么不再区分 prefill 和 decode 阶段。
4. 写出一个混合批在 GPU 上的真实形状（拼平的 token、`query_start_loc`）。
5. 知道 KV 不够时调度器怎样抢占。
6. 理解结构化输出（JSON Schema 约束）在解码时怎样工作，以及 `json_object` 与 `json_schema` 的区别。

## 课堂流程

| 时间 | 内容 |
|---|---|
| 0–10 分钟 | 静态批处理与连续批处理 |
| 10–25 分钟 | 生成停顿与 chunked prefill |
| 25–40 分钟 | V1 统一 token 预算；混合批的形状；抢占 |
| 40–55 分钟 | 结构化输出：语法约束解码与实测 |
| 55–60 分钟 | 小结 |

---

## 1. 从静态批处理到连续批处理

第 1 讲说过：decode 时让更多请求共享一次权重读取，吞吐就能大幅提高。问题是请求的到达时间不同，输出长度也不同。

**静态批处理**：攒够一批，一起跑到全部结束，再接下一批。

- 批内最长的请求决定整批的结束时间，短请求早就生成完了，它的位置一直空转。
- 新请求必须等整批结束才能进入，排队时间长。

**连续批处理**（Orca，OSDI 2022 提出的**迭代级调度**）：调度单位从“一个请求”缩小为“模型的一次前向”。每一步结束后：

- 完成的请求立即退出，释放资源；
- 新请求立即加入，下一步就参与计算。

批的成员每一步都可以变化。vLLM 从一开始就采用这种方式，PagedAttention 则保证了显存能装下动态变化的批。

## 2. 新问题：长 prompt 卡住正在生成的请求

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)。*

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)。*

*图 5-1　两种调度下的时间线（A、B 正在生成；C、D、E、F 是新到达的请求）。上：Orca 把新请求的整段 prefill 和其他请求的 decode 放进同一批（hybrid batch）；下：早期 vLLM 优先做 prefill，新请求到达时先单独做它的 prefill。两种方式中，一旦出现长 prefill（图中 D、F 的长条），A、B 的生成都会被拖住，红字标出了“generation stall”（生成停顿）。来源：Agrawal et al., Sarathi-Serve, OSDI 2024（arXiv:2403.02310）。*

一个新请求的 prefill 可能有几千甚至几万个 token。整段塞进某一步，这一步就会很长，同批所有正在 decode 的请求都被拖慢，用户看到的输出会“卡顿”一下。

### 2.1 Chunked prefill

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)。*

*图 5-2　Sarathi-Serve 把长 prefill 切成小块（D_p0、D_p1、F_p0、F_p1……），每一步只做一块，和正在进行的 decode 放在同一批。每一步的耗时变得平稳，没有生成停顿。来源：Agrawal et al., 2024（arXiv:2403.02310）。*

为什么把 prefill 块塞进 decode 批几乎不增加耗时？

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)。*

*图 5-3　线性层（MLP）一次前向的耗时随 token 数的变化。token 数较少时曲线几乎是平的：受带宽限制，读权重的时间是固定成本，多算几百个 token 几乎不花时间；token 数很大后才随计算量线性增长。来源：Agrawal et al., 2024（arXiv:2403.02310）。*

这正是第 1 讲的 Roofline：decode 批只有几个 token，处在带宽受限区，算力闲着。把一块 prefill 放进来，用的是本来就闲着的算力。代价是长 prompt 的首 token 时间会略有增加，因为它的 prefill 被分到了多步。

## 3. vLLM V1：调度器里没有“prefill 阶段”

vLLM 0.32 `vllm/v1/core/sched/scheduler.py` 中的注释原文：

```text
# There's no "decoding phase" nor "prefill phase" in the scheduler.
# Each request just has the num_computed_tokens and
# num_tokens_with_spec. ...
# At each step, the scheduler tries to assign tokens to the requests
# so that each request's num_computed_tokens can catch up its
# num_tokens_with_spec. This is general enough to cover
# chunked prefills, prefix caching, speculative decoding, ...
```

每个请求只有两个数字：“已经算到第几个 token”和“应该算到第几个 token”。调度器每一步拿着一个 **token 预算**（`max_num_batched_tokens`）分给各个请求：

1. **先排正在运行的请求**：decode 的请求通常要 1 个 token（投机解码时更多）；prefill 没做完的请求要剩下的部分。每个请求调用 `allocate_slots` 申请新块；申请失败就**抢占**优先级最低的运行中请求，释放它的块后重试。
2. **预算有剩余，再接纳等待中的请求**：先查前缀缓存（命中的 token 计为“已算”，不消耗预算），再检查 KV 块是否够、并发数是否超过 `max_num_seqs`。
3. 某个请求要的 token 超过剩余预算时，只给它一部分，这就是 chunked prefill。

同一套逻辑覆盖了 prefill、decode、chunked prefill、前缀缓存和投机解码，不需要为每种情况写专门的分支。

![统一 token 预算](../figures/ours-token-budget.png)

*图 5-4　我们服务的 token 预算是 2,048：两个 decode 请求各占 1 个 token，剩下的预算给新请求的 prefill；两个新请求同时到达时，第二个会被切块。*

### 3.1 我们的部署

| 参数 | 值 | 来源 |
|---|---|---|
| `max_num_seqs` | 24 | 启动命令 |
| `max_num_batched_tokens` | 2,048（未显式设置；0.32 在显存小于 70 GiB 的 GPU 上，API 服务器默认 2,048） | `vllm/engine/arg_utils.py`；启动日志 `compile_ranges_endpoints: [2048]` |
| `enable_chunked_prefill` | True（默认） | 启动日志 |

一个 1,392 token 的请求，一步就能做完 prefill。两个新请求同时到达（共 2,784 token）时，第二个会被切块。目前服务 `num_requests_waiting` 为 0、`num_preemptions_total` 为 0，历史上最多同时运行 3 个请求：负载远低于容量。

### 3.2 混合批在 GPU 上的形状

某一步有三个请求：A、B 在 decode，C 是新到达的 1,392 token 请求。

| 请求 | 本步 token 数 | 历史 KV 长度 | 本步后 KV 长度 |
|---|---|---|---|
| A | 1 | 1,500 | 1,501 |
| B | 1 | 1,420 | 1,421 |
| C | 1,392 | 0 | 1,392 |

GPU 看到的是一个**拼平**的输入：`input_ids` 长 1,394，`query_start_loc = [0, 1, 2, 1394]`，各请求的 KV 长度 = `[1501, 1421, 1392]`。所有线性层把这 1,394 个 token 当作一个矩阵一次算完；只有注意力需要按请求分开，由这些元数据告诉 kernel 边界在哪里。“prefill 和 decode 混在同一步”在代码层面就是这个样子。

**混批会改变计算结果吗？** 不会。注意力 kernel 按每个请求的 token 范围分别计算。

### 3.3 参数怎么调

| 参数 | 调大 | 调小 |
|---|---|---|
| `max_num_batched_tokens` | 长 prompt 一步做完，首 token 时间降低；但这一步更长，同批 decode 的 token 间隔出现尖峰 | token 间隔更平稳；长 prompt 首 token 时间变长 |
| `max_num_seqs` | 可同时生成的请求更多，吞吐上限更高 | 每步更短，单请求延迟更稳 |

`max_num_seqs` 只是上限，真正的并发还受 KV 容量和 token 预算约束。

### 3.4 对照：Nano-vLLM 的简化调度

教学实现 Nano-vLLM 每一步**要么全是 prefill，要么全是 decode**：等待队列里有请求就先做一步 prefill，没有才做 decode。代码容易读懂，但长 prompt 到来时，正在 decode 的请求会停一步。对比两者，就能理解统一预算的意义（第 6 讲）。

## 4. 结构化输出：让模型只能输出合法的 JSON

我们的业务要求模型输出 JSON。有三种做法：

1. 只在提示词里要求“请输出 JSON”：模型通常会照做，但不保证。
2. `response_format: {"type": "json_object"}`：保证输出是**合法 JSON**，不保证字段符合 Schema。
3. `response_format: {"type": "json_schema", ...}`：把 JSON Schema 编译成文法，解码时**屏蔽所有会违反 Schema 的 token**。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)。*

*图 5-5　把正则表达式（或 JSON Schema）编译成有限状态机，解码时根据当前状态，只允许能让状态机继续走下去的 token（√），其余 token 的 logits 被设为负无穷（×）。来源：Zheng et al., SGLang, NeurIPS 2024（arXiv:2312.07104）。*

在 vLLM 中，这一步发生在采样之前。第 6 讲会看到：`EngineCore.step` 在 GPU 做前向的同时，CPU 计算每个请求的**语法掩码**（`get_grammar_bitmask`），采样前把掩码加到 logits 上。Schema 第一次出现时要编译文法，有一次性开销；之后可以复用。vLLM 支持 xgrammar、guidance、outlines 等结构化输出后端。

### 4.1 实测：`json_object` 与 `json_schema`

同一张图、同一段指令、temperature = 0 的测试中，`json_object` 返回的字段名和取值都不符合 Schema，`json_schema` 返回的字段与 Schema 完全一致。

结论：

- `json_object` 只保证“是 JSON”，`json_schema` 才保证“符合 Schema”。
- 即使符合 Schema，**内容是否正确**仍要业务校验。
- 只用 `json_object`、靠提示词约束字段的客户端会遇到这个问题；改传 Schema（`json_schema`），返回后再用 `jsonschema` 校验，是成本很低的改进。

## 要点回顾

- 连续批处理按“一次前向”调度，请求随时进出。
- 长 prefill 会造成生成停顿；chunked prefill 把它切块，和 decode 混批，用的是 decode 时闲置的算力。
- vLLM V1 只用一个 token 预算分配每步的计算，不区分阶段；我们的预算是 2,048。
- 混合批在 GPU 上是拼平的 token 序列，注意力靠 `query_start_loc` 等元数据分开各请求。
- KV 不够时抢占优先级最低的请求，之后重新计算。
- `json_schema` 在解码时用语法掩码约束 token；`json_object` 不保证字段。

## 课后练习

- 题库第 33–37 题。
- 计算：预算 2,048，有 10 个请求在 decode，同时到达一个 3,000 token 的新请求。它的 prefill 要分几步？每步各算多少？
- 动手（可选）：在测试实例上，用同一张图分别以 `json_object` 和 `json_schema` 各请求 20 次，统计字段符合 Schema 的比例。

## 延伸阅读

- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022.
- Agrawal et al., *SARATHI*, 2023；*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, OSDI 2024.
- Willard & Louf, *Efficient Guided Generation for Large Language Models*（Outlines），2023；Dong et al., *XGrammar*, 2024.
- 教材 `vllm-series/01-request-lifecycle/06-scheduling.md`、`11-code-walkthrough.md`。
