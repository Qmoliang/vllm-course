# 第 1 讲　一次请求的生命周期
> [English](../en/lesson-01-request-lifecycle.md) | 中文

| 项目 | 内容 |
|---|---|
| 时长 | 约 60 分钟 |
| 前置知识 | 知道 GPU、矩阵乘法和 HTTP 接口是什么 |

## 学习目标

学完本讲，你应该能回答：

1. 一个生产 AI 服务里，任务从消息队列走到 GPU，要经过哪几层？哪一层归推理引擎管？
2. 一个请求在 vLLM 里经过哪十个站点？
3. 为什么 1,751 个输入 token 只用 0.15 秒，而 167 个输出 token 要用 2.1 秒？
4. 什么是算术强度和 Roofline？怎样用它估算 decode 一步的最短时间？
5. GPU 的存储层级是什么样的？kernel 融合省掉的是什么？

## 课堂流程

| 时间 | 内容 |
|---|---|
| 0–8 分钟 | 真实系统：从任务队列到 GPU |
| 8–20 分钟 | 十个站点：一个请求在 vLLM 中的旅程 |
| 20–40 分钟 | 主线：prefill 受算力限制，decode 受带宽限制（Roofline） |
| 40–52 分钟 | GPU 存储层级与 kernel 融合 |
| 52–60 分钟 | 后面九讲的地图；小结 |

---

## 1. 先看一个真实系统

讲推理引擎之前，先看它在一个真实服务里处在什么位置。本课程贯穿始终的例子是一个内部图像处理服务：业务后端提交任务，执行器把每个任务作为一条流水线来跑，图像由生成模型产出，视觉语言模型（Qwen3-VL-8B）负责看图答题并输出 JSON。*（公开版省略了内部架构图。）*

一个任务的路径：

1. **业务后端**把任务写进**持久化消息队列**（例如 RabbitMQ）。成功就确认（ack），失败则拒绝（nack）。
2. **执行器**取出任务。它同一时间只接纳有限个任务，忙时让调用方稍后重试。
3. 执行器运行一条**流水线**。需要“看图答题”的地方，就调用视觉语言模型。
4. 模型由 **vLLM**（BF16）服务，流水线中的一部分由 **Ollama**（GGUF Q4_K_M）服务。

这张图里有三层“排队”，后面各讲会反复回到这个区分：

| 层次 | 由谁负责 | 解决什么问题 |
|---|---|---|
| 业务任务队列 | RabbitMQ 等消息队列 | 持久化、投递确认、服务重启不丢任务 |
| 任务准入 | 执行器 | 一台机器同时跑几个完整任务 |
| GPU 上的请求调度 | vLLM 调度器 / Ollama 并行槽 | 同一时刻到达的请求怎样合批、怎样分配显存 |

**本系列课程讲的是第三层**：一个请求到达推理引擎之后，引擎内部发生了什么。

## 2. 十个站点：一个请求在 vLLM 中的旅程

![十个站点](../figures/ours-ten-stations.png)

*图 1-2　一次识图请求在 vLLM 0.32 中经过的十个站点。颜色区分三个部分：API Server 进程、EngineCore 进程、GPU。*

以 2026-11-30 实测的一个请求为例：

| # | 站点 | 发生了什么 | 这个请求的实际情况 |
|---|---|---|---|
| 1 | API Server 接收 | 解析 OpenAI 格式的 `messages`、`response_format` | `POST /v1/chat/completions` |
| 2 | 聊天模板 + 分词 | 套用 Qwen 的对话模板，把文本切成 token | 文本 354 个 token |
| 3 | 图像预处理 | 缩放到 32 像素的整数倍，切成 16×16 的 patch，每 2×2 个合并成一个 token | 28 × 37 = 1,036 个视觉 token，加 2 个边界标记，共 **1,038** |
| 4 | 结构化输出准备 | 把 JSON Schema 编译成文法约束 | `json_schema` |
| 5 | 调度器接纳 | 检查 token 预算、KV 显存、并发上限 | 直接接纳 |
| 6 | 前缀缓存查询 | 每 16 个 token 一块，查有没有算过 | 第一次未命中 |
| 7 | **Prefill** | 一次前向处理全部 1,392 个输入 token，写入 KV Cache | 首 token 时间 584 ms |
| 8 | **Decode 循环** | 每一步为每个请求生成 1 个 token | 110 个 token，中位间隔 10.3 ms |
| 9 | 采样与约束 | 按文法屏蔽不合法的 token 后采样 | temperature = 0 |
| 10 | 结束与释放 | 遇到停止条件，释放 KV 显存 | `finish_reason = stop` |

两点值得先记住：

- **图像很“贵”**：一张图 1,038 个 token，是文字指令的 3 倍。视觉 token 和文字 token 一样进入 KV Cache（第 2 讲）。
- **第二次快 10 倍**：同一请求再发一次，首 token 时间从 584 ms 降到 55 ms，因为 1,392 个输入 token 中有 1,376 个命中了前缀缓存（第 4 讲）。decode 时间几乎不变（1.12 s 对 1.10 s），因为 decode 与前缀缓存无关。

## 3. 主线：prefill 受算力限制，decode 受带宽限制

### 3.1 一个反直觉的数字

我们服务累计的 `/metrics`（10,527 个请求）：

| 指标 | 平均值 |
|---|---|
| 输入 token | 1,751 |
| 输出 token | 167 |
| prefill 时间 | 0.152 s |
| decode 时间 | 2.10 s |

![时间花在哪](../figures/ours-time-split.png)

*图 1-3　输入 token 是输出的 10 倍，耗时却只有 7%。按每个 token 算，prefill 比 decode 快约 140 倍。*

prefill 一次处理一千多个 token，decode 每步只产出一个 token。为什么后者反而慢这么多？答案在于两者受不同的硬件资源限制。

### 3.2 算术强度

**算术强度** = 计算量 ÷ 显存读写量，单位是 FLOP/Byte。

看一个线性层 y = W·x。权重 W 是 BF16，每个元素 2 字节：

- **decode**：每个请求每步只有 1 个新 token。读出一个权重（2 字节），只和这 1 个 token 做一次乘加（2 FLOP）。强度约 **1 FLOP/Byte**。批里有 B 个请求，强度约 B FLOP/Byte。
- **prefill**：读出的权重要和 N 个 token 相乘。N = 1,392 时，强度约 **1,392 FLOP/Byte**。

### 3.3 Roofline 模型

**Roofline**（屋顶线）模型用一张图回答“这个操作受算力限制还是受带宽限制”：横轴是算术强度，纵轴是能达到的算力。

- 强度低于**拐点**（峰值算力 ÷ 显存带宽）时，性能 = 强度 × 带宽，受带宽限制，图上是斜线；
- 强度高于拐点时，性能 = 峰值算力，受算力限制，图上是平顶。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2402.16363](https://arxiv.org/abs/2402.16363)。*

*图 1-4　Roofline 模型的基本形状（以 A6000 为例）：左侧红色区域受带宽限制，右侧绿色区域受算力限制，拐点约在 200 OPs/Byte。来源：Yuan et al., LLM Inference Unveiled, 2024（arXiv:2402.16363）。*

把 prefill 和 decode 放到这张图上：

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)。*

*图 1-5　算术强度随一步处理的 token 数增长。decode（红点，token 很少）落在带宽受限区；prefill（蓝点，token 很多）落在算力受限区。来源：Agrawal et al., Sarathi-Serve, OSDI 2024（arXiv:2403.02310）。*

真实模型的每一类算子也可以画在 Roofline 上：

![Llama 7B 各算子的 Roofline](../figures/l1-medusa-roofline-a100.png)

*图 1-6　Llama 7B 在 A100 上各算子的 Roofline。左下角的点是 decode（“ar”）时的各个矩阵乘，强度约为 1；随批大小（bs）或序列长度增加，点向右上移动。来源：Cai et al., Medusa, ICML 2024（arXiv:2401.10774），CC BY 4.0。*

### 3.4 用我们的数字验证

decode 每一步，至少要把全部权重从显存读一遍：

- 权重：16.49 GiB ≈ 17.7 GB（BF16）
- RTX 5090 显存带宽：1,792 GB/s
- 下限：17.7 ÷ 1,792 ≈ **9.9 ms**

实测单请求 decode 的中位间隔是 **10.3 ms**，几乎贴着下限。也就是说，**decode 一步的时间几乎全花在读权重上**，GPU 的计算单元大部分时间在等数据。

![我们的 Roofline](../figures/ours-roofline.png)

*图 1-7　我们的服务：理论下限 9.9 ms，实测 10.3 ms。*

### 3.5 这条主线解释了后面的一切

| 技术 | 回应的问题 | 第几讲 |
|---|---|---|
| 连续批处理 | 让更多请求共享一次权重读取，提高 decode 的批大小 B | 5 |
| PagedAttention | KV 显存不浪费，才能装下更大的 B | 4 |
| 前缀缓存 | 重复的前缀不再做 prefill | 4 |
| FlashAttention | 注意力本身少读写显存 | 3 |
| CUDA Graph | decode 步太短，CPU 发射 kernel 的开销不能忽略 | 6 |
| 量化 | 每个参数更少字节，直接减少 decode 的读取量 | 7 |
| 投机解码 | 读一次权重验证多个 token，用闲置算力换带宽 | 8 |
| PD 分离 | 两种受限资源不同的阶段，分到不同的机器 | 9 |

## 4. GPU 存储层级与 kernel 融合

### 4.1 数据在哪一层

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)。*

*图 1-8　左：GPU 的存储层级，越往上越快、越小（A100：片上 SRAM 约 19 TB/s、20 MB；HBM 1.5 TB/s、40 GB；CPU 内存 12.8 GB/s）。右侧的 FlashAttention 示意在第 3 讲展开。来源：Dao et al., FlashAttention, NeurIPS 2022（arXiv:2205.14135）。*

| 层级 | 位置 | 容量量级 | 速度 |
|---|---|---|---|
| 寄存器 | 每个线程 | 每 SM 数百 KB | 最快 |
| 共享内存 / L1（SRAM） | 每个 SM 片上 | 每 SM 约 100–200+ KB | 极快 |
| L2 缓存 | 全芯片共享 | 数十 MB | 快 |
| 显存（GDDR7 / HBM） | 芯片外 | RTX 5090 为 32 GB；数据中心卡 80–192 GB | RTX 5090 为 1,792 GB/s |

只需记住一点：**片上 SRAM 比显存快一个数量级以上，但小三到四个数量级。** 高性能 kernel 的核心技巧，是把数据搬进 SRAM 后尽量多用几次，再写回显存。

GPU 的执行层次：一个 kernel 启动一个由**线程块**组成的网格；每个线程块被分配到一个 **SM**（流式多处理器）上运行；每 32 个线程组成一个 **warp**，同步执行同一条指令。RTX 5090 有 170 个 SM。

### 4.2 kernel 融合

一个 kernel 读进数据、计算、写回结果；下一个 kernel 再把结果读回来。如果中间结果只是给下一个操作用，这一来一回就是白白浪费的显存流量。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2402.16363](https://arxiv.org/abs/2402.16363)。*

*图 1-9　(a) 不融合：线性层把结果写回显存，SiLU 再读回来。(b) 融合：线性层的结果直接在片上做 SiLU，只写一次。来源：Yuan et al., 2024（arXiv:2402.16363）。*

vLLM 中常见的融合：RMSNorm + 残差相加、SiLU × 乘法（SwiGLU 激活）、RoPE + 写入 KV Cache、量化 + 矩阵乘。`torch.compile` 会自动生成很多这类融合（第 6 讲）。

**融合省的是中间结果的显存往返，不是计算量。** 这和第 3 讲的 FlashAttention 是同一个道理：FlashAttention 本质上是把注意力的三步融合成一个 kernel。

### 4.3 一段可以运行的融合 kernel

下面是一个 Triton 写的逐行 softmax：读一次输入、在片上完成求最大值、求指数、求和、归一化，只写一次输出。不融合的写法要 4 次读写显存。

```python
import triton, triton.language as tl

@triton.jit
def softmax_kernel(out_ptr, in_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)                      # 每个程序实例处理一行
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(in_ptr + row * n_cols + offs, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                   # 减去最大值，防止溢出
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * n_cols + offs, y, mask=mask)
```

当一行放不进片上存储（例如注意力里很长的一行）时，就需要第 3 讲的“在线 softmax”。

## 5. 后面九讲的地图

| 讲 | 回答的问题 |
|---|---|
| 2 注意力与 KV Cache | KV Cache 缓存的是什么，有多大？ |
| 3 FlashAttention | 计算量不变，为什么能快几倍？ |
| 4 PagedAttention 与前缀缓存 | 显存怎样分给几十个长度不同的请求？ |
| 5 调度与结构化输出 | 怎样组批，既不让短请求等，又不让长 prompt 卡住？ |
| 6 执行层与源码走读 | 调度结果怎样变成 GPU 上的计算？ |
| 7 量化 | 位数减半，代价是什么？ |
| 8 投机解码 | 读一次权重，能不能确认好几个 token？ |
| 9 分布式与 PD 分离 | 多张卡怎么分工？ |
| 10 生产运维与端侧 | 从“能跑”到“能运维” |

## 要点回顾

- 生产服务有三层排队：任务队列、任务准入、推理引擎内部的调度。本课程讲第三层。
- 一个请求在 vLLM 中经过十个站点；最重要的两个是 prefill 和 decode。
- 算术强度决定受什么限制：prefill 强度高、受算力限制；decode 强度约等于批大小、受带宽限制。
- 我们服务 decode 一步的下限是 权重字节 ÷ 带宽 = 9.9 ms，实测 10.3 ms。
- 片上 SRAM 快而小；kernel 融合省的是中间结果的显存往返。

## 课后练习

- 题库第 1–6 题。
- 动手（可选）：向你自己部署的 vLLM 服务连发两次同一请求，对比首 token 时间和 `/metrics` 中前缀缓存命中数的变化。先确认服务空闲。
- 思考：如果把权重换成 4 位，decode 一步的下限变成多少？（提示：第 7 讲）

## 延伸阅读

- Williams, Waterman, Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, CACM 2009.
- Yuan et al., *LLM Inference Unveiled: Survey and Roofline Model Insights*, 2024.
- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, OSDI 2024.
- 教材 `vllm-series/01-request-lifecycle/00-overview.md`、`01-gpu-cuda-basics.md`、`10-text-vs-image-serving.md`；附录 A。
