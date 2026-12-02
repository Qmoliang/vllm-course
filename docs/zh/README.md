# 大模型推理工程：vLLM 系列课程

本目录是课程的**讲义**：先给出整套课程的大纲，再按课逐讲展开，每讲都有学习目标、课堂流程、正文（图文）、要点回顾和课后练习。

各讲中的教材路径（如 `vllm-series/`）、题库中的章节号（如 1.2、第 2 章）以及 `lecture01/`，指的是配套的中文教材和第 1 讲演示稿，不在本站中。

## 面向谁

公司里会用大模型、想知道它“为什么这样快或这样慢”的同事，以开发者（日常使用 Codex 等编程工具的同事）为主。不要求读过推理引擎的代码，但默认大家知道什么是 GPU、矩阵乘法和 HTTP 服务。

## 贯穿全课的两条线索

1. **一条主线**：prefill 受算力限制，decode 受显存带宽限制。后面几乎每一种技术，都是在回应这个失衡（第 1 讲建立，之后反复使用）。
2. **一个真实系统**：一个内部图像处理服务。业务后端把任务写进消息队列，执行器把每个任务作为流水线来跑，看图答题由 Qwen3-VL-8B 负责，它由 vLLM 0.32（BF16）服务，流水线中的一部分由 Ollama（GGUF Q4_K_M）服务。课上的数字都来自这个服务的日志、`/metrics` 和 vLLM 源码。

## 课程大纲

| 讲 | 题目 | 核心问题 | 主要内容 | 教材 |
|---|---|---|---|---|
| [1](lesson-01-request-lifecycle.md) | 一次请求的生命周期 | 一个请求从发出到返回，时间都花在哪里？ | 十个站点；我们的系统从消息队列到 GPU 的路径；Roofline 与算术强度；GPU 存储层级与 kernel 融合 | 1.0、1.1、1.10 |
| [2](lesson-02-attention-kv-cache.md) | 注意力与 KV Cache | KV Cache 缓存的是什么，有多大？ | 注意力的矩阵形状；KV 大小的计算；MHA/GQA/MQA/MLA；RoPE 与 M-RoPE；注意力变体 | 1.2 |
| [3](lesson-03-flashattention.md) | FlashAttention | 计算量不变，为什么能快几倍？ | IO 感知；分块与在线 softmax；Triton kernel；FA1–FA4 与硬件；Flash-Decoding | 1.3 |
| [4](lesson-04-paged-prefix.md) | PagedAttention 与前缀缓存 | 显存怎样分给几十个长度不同的请求？ | 碎片问题；块表与写入槽位；共享与写时复制；链式哈希前缀缓存；RadixAttention | 1.4、1.5 |
| [5](lesson-05-scheduling.md) | 调度与结构化输出 | 怎样组批，既不让短请求等，又不让长 prompt 卡住？ | 连续批处理；chunked prefill；V1 统一 token 预算；抢占；混合批的真实形状；语法约束解码 | 1.6、1.11 |
| [6](lesson-06-execution-source.md) | 执行层与源码走读 | 调度结果怎样变成 GPU 上的计算？ | 进程结构；源码逐站对照；注意力后端；CUDA Graph 与 torch.compile；MoE；多模态与 vLLM-Omni | 1.7–1.11 |
| [7](lesson-07-quantization.md) | 量化 | 位数减半，代价是什么？ | 尺度与粒度；异常值；SmoothQuant、GPTQ、AWQ；FP8、MXFP4、NVFP4；解剖我们的 Q4_K_M 模型；评测流程 | 第 2 章 |
| [8](lesson-08-speculative-decoding.md) | 投机解码 | 读一次权重，能不能确认好几个 token？ | 起草与验证；修正的拒绝采样；加速比上界；Medusa、EAGLE、MTP、N-gram；何时变慢 | 第 3 章 |
| [9](lesson-09-distributed-pd.md) | 分布式推理与 PD 分离 | 多张卡怎么分工？prefill 和 decode 要不要拆开？ | TP/PP/DP/EP 的显存与通信账；Megatron 切分；PD 干扰；DistServe、Splitwise、Mooncake；KV 传输 | 第 4、5 章 |
| [10](lesson-10-production-edge.md) | 生产运维与端侧推理 | 从“能跑”到“能运维”，再到“跑在小设备上” | 容器与 K8s；指标与告警；扩缩容与前缀感知路由；容量规划；安全；端侧运行时与可复现评测 | 第 6、7 章 |

**依赖关系**：第 1、2 讲是基础，必须先讲。第 3–6 讲依次深入引擎内部，可以按需删减。第 7–10 讲彼此独立，任选顺序；但第 9 讲的 EP 部分要先讲第 6 讲的 MoE。

**时长**：每讲按约 60 分钟准备，单人讲授，不安排分组互动。每讲末尾的“课后练习”指向题库编号，供学员自测。

## 每讲的结构

1. **基本信息**：时长、前置知识、对应教材章节。
2. **学习目标**：学完能回答的问题。
3. **课堂流程**：分段与时间。
4. **正文**：图文讲解。论文插图都注明来源，图注里写明这张图要看什么。
5. **要点回顾**。
6. **课后练习**：题库题号，以及可选的动手实验。
7. **延伸阅读**：一手来源。

## 关于插图

论文插图取自作者在 arXiv 发布的源文件，只转成了 PNG，内容未改动。公开版只收录许可允许转载的插图（CC BY / CC BY-SA）；其余插图在正文中给出原论文链接。`ours-*` 是本课程自制演示稿的页面。来源与许可见 [figures/CREDITS.md](../figures/CREDITS.md)。

## 版本基线

vLLM 0.32.0、PyTorch 2.13.0+cu130、Qwen3-VL-8B-Instruct（BF16）、RTX 5090（SM120，32 GB，1,792 GB/s）。源码行号以 GPU 服务器 上安装的 vLLM 0.32.0 为准，版本升级后用函数名搜索。
