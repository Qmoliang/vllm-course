# 第 9 讲　分布式推理与 PD 分离
> [English](../en/lesson-09-distributed-pd.md) | 中文

| 项目 | 内容 |
|---|---|
| 时长 | 约 60 分钟 |
| 前置知识 | 第 1 讲（Roofline）、第 4 讲（KV 块）、第 5 讲（调度）、第 6 讲（MoE） |

## 学习目标

1. 说出 TP、PP、DP、EP 各自切的是什么，以及各自的显存和通信代价。
2. 解释 Megatron 式张量并行为什么每层需要两次 all-reduce，并估算我们模型的通信量。
3. 判断在 GPU 服务器（8 × RTX 5090，PCIe 互联）上应该怎样选择并行布局。
4. 说明 prefill 和 decode 混在一起时的相互干扰，以及 PD 分离解决什么问题。
5. 比较 DistServe、Splitwise、Mooncake 三种方案，估算 KV 传输的代价。
6. 理解 goodput，并判断什么规模才值得做 PD 分离。

## 课堂流程

| 时间 | 内容 |
|---|---|
| 0–8 分钟 | 四种切法总览 |
| 8–25 分钟 | 张量并行：Megatron 切分、通信账、PCIe 的影响 |
| 25–32 分钟 | 流水线并行、数据并行、专家并行；布局选择 |
| 32–50 分钟 | PD 分离：干扰、goodput、三种方案、KV 传输 |
| 50–60 分钟 | vLLM 中的实现；什么规模值得；小结 |

---

## 1. 四种切法

| 并行方式 | 切什么 | 每层通信 | 主要解决 | 主要代价 |
|---|---|---|---|---|
| **TP**（张量并行） | 每个矩阵按行或列切到 n 张卡 | 每层 2 次 all-reduce | 单卡放不下；降低单请求延迟 | 通信频繁，对互联带宽和延迟极敏感 |
| **PP**（流水线并行） | 按层切成 n 段 | 段间传一次激活 | 单机放不下，跨机扩展 | 流水线空泡；单请求延迟不降 |
| **DP**（数据并行） | 不切模型，复制 n 份 | 无 | 吞吐不够 | 每份都要完整显存 |
| **EP**（专家并行） | 不同专家放到不同卡 | 每个 MoE 层 2 次 all-to-all | 大 MoE 放不下 | all-to-all 通信、负载不均 |

## 2. 张量并行

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:1909.08053](https://arxiv.org/abs/1909.08053)。*

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:1909.08053](https://arxiv.org/abs/1909.08053)。*

*图 9-1　Megatron 式张量并行（两张卡）。上：MLP 的第一个矩阵 A 按列切（A₁、A₂），每张卡独立算 GeLU；第二个矩阵 B 按行切（B₁、B₂），两张卡的部分结果在 g 处做一次 all-reduce 求和。下：注意力按头切分，每张卡算一部分头，输出投影按行切，同样在 g 处 all-reduce。f 和 g 是一对共轭的通信操作（前向时 f 为恒等，g 为 all-reduce）。来源：Shoeybi et al., Megatron-LM, 2019（arXiv:1909.08053）。*

所以 TP 每层两次 all-reduce：注意力输出之后一次，MLP 输出之后一次。

### 2.1 显存账

- TP = n：每卡权重约 W/n。KV 按 KV 头切分，每卡约 1/n。
- **TP 大于 KV 头数时，KV 头要复制**。我们的模型有 8 个 KV 头，TP 最多开到 8 而不复制。MLA 只有 1 个潜向量“头”，TP 下每张卡都要存完整的 KV；**DCP**（decode context parallel）改为沿序列切分 KV，每张卡存一段，注意力算完再用第 3 讲的在线 softmax 公式合并。

### 2.2 通信账（我们的模型，hidden = 4096）

每次 all-reduce 的数据量 = 本步 token 数 × 4096 × 2 字节：

- **decode，批 8**：每次 64 KiB，很小，**延迟主导**。每层 2 次 × 36 层 = 每步 72 次 all-reduce。若每次固定延迟 10–30 µs，每步多出约 0.7–2 ms，相对约 10 ms 的步长，代价不小。
- **prefill，2,048 token**：每次 16 MiB，**带宽主导**。

**互联很关键**：数据中心卡用 NVLink，单卡带宽为数百 GB/s 到 TB/s 级；RTX 5090 不支持 NVLink，卡间只能走 PCIe（PCIe 5.0 x16 单向约 64 GB/s），GeForce 卡之间的 P2P 能力还取决于平台和驱动。所以在 GPU 服务器 上，TP 的通信代价远高于 NVLink 机器。

## 3. 流水线、数据和专家并行

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)。*

*图 9-2　两路流水线并行（GPU0 放前半部分层，GPU1 放后半部分）。上：Orca 式调度中，不同批的 prefill 长度不同，或 prefill 与 decode 互相干扰，GPU 出现空闲（灰色的“bubble”）。下：Sarathi-Serve 把每步的 token 数做得更均匀，空泡最少。来源：Agrawal et al., Sarathi-Serve, OSDI 2024（arXiv:2403.02310）。*

- **PP**：单个请求仍要依次经过所有层，**PP 不降低单请求延迟**，只在多个批同时在流水线上时提高吞吐。通信只发生在段边界，通信量小。
- **DP**：复制整个模型，没有通信，吞吐线性扩展。模型放得下时往往最划算。
- **EP**（MoE）：所有卡上的 token 通过 all-to-all 发到各自专家所在的卡，算完再送回。大规模 MoE（如 DeepSeek-V3）常用“注意力 DP + 专家 EP”：注意力部分各卡处理不同请求，不需要通信，也避免了 MLA 的 KV 复制。vLLM 中对应 `--data-parallel-size`、`--enable-expert-parallel`、`enable_eplb`。

### 3.1 布局选择的经验规则

1. **单卡放得下**（含足够的 KV）：优先 DP（多副本）。我们的 8B 模型属于这种情况。
2. **单卡放不下、单机放得下**：机内 TP（有 NVLink 时首选）；PCIe 机器上也可以考虑 PP。
3. **单机放不下**：机内 TP + 跨机 PP，或 MoE 用 DP + EP。
4. **延迟敏感**：TP 能降低单请求延迟（每卡读的权重变少），PP 不能。

## 4. PD 分离：把两种受限资源拆开

### 4.1 混在一起的问题

![prefill 与 decode 的相互干扰](../figures/l8-distserve-interference.png)

*图 9-3　横轴是批大小，纵轴是每步延迟。橙线是纯 decode 批，蓝线是在 decode 批里加入一个 prefill。加入 prefill 后，decode 每步明显变慢（“decoding slowdown”）；prefill 本身也比单独执行时慢（“prefill slowdown”）。来源：Zhong et al., DistServe, OSDI 2024（arXiv:2401.09670），CC BY-SA 4.0。*

- **相互干扰**：一个长 prefill 进入批次，这一步变长，同批 decode 的每 token 时间出现尖峰；反过来，为了保护 decode 限制每步的 prefill 量，首 token 时间又会变差。
- **资源耦合**：两个阶段只能用同一种并行方式和同一批卡。prefill 可能适合较大的 TP（缩短首 token 时间），decode 可能适合较大的批和 DP（提高吞吐）。
- **SLO 难以同时满足**：业务通常同时要求首 token 时间（例如 < 1 s）和每 token 时间（例如 < 50 ms）。

### 4.2 Goodput

```text
goodput = 同时满足 TTFT ≤ T₁ 且 TPOT ≤ T₂ 的请求数 ÷ 时间 ÷ GPU 数
```

它只统计**达标的请求**。一个系统可以吞吐很高，但大量请求超时，goodput 却很低。

![goodput 对比](../figures/l8-distserve-teaser.png)

*图 9-4　横轴是请求到达率，上图是 P90 首 token 时间，下图是 P90 每 token 时间，虚线是 SLO。现有系统（蓝线）在 1.6 请求/秒时就无法同时满足两个 SLO；只做 prefill 的实例（橙线）能撑到 5.6 请求/秒，只做 decode 的实例（绿线）能撑到 10 请求/秒。拆开后分别配置，每张卡的 goodput 更高。来源：Zhong et al., 2024（arXiv:2401.09670），CC BY-SA 4.0。*

### 4.3 三种代表方案

![DistServe 架构](../figures/l8-distserve-arch.png)

*图 9-5　DistServe：控制器把请求发给 prefill 实例，算完的 KV Cache 传给 decode 实例继续生成；两类实例各自选择并行方式和数量。来源：同上，CC BY-SA 4.0。*

**DistServe**（OSDI 2024）：以 goodput 为目标，分别选择 prefill 和 decode 实例的并行方式与数量。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2311.18677](https://arxiv.org/abs/2311.18677)。*

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2311.18677](https://arxiv.org/abs/2311.18677)。*

*图 9-6　上：一个请求的 prompt 处理（第一次前向）与 token 生成（之后每次前向都读 KV Cache）。下：Splitwise 的集群结构，集群调度器把机器分成 prompt 池、token 池和混合池，两个池之间通过 InfiniBand 传 KV。来源：Patel et al., Splitwise, ISCA 2024（arXiv:2311.18677），CC BY-NC-SA 4.0。*

**Splitwise**（ISCA 2024）：两个阶段用**不同代际的硬件**，prefill 用算力强的新卡，decode 用带宽性价比高的卡。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2407.00079](https://arxiv.org/abs/2407.00079)。*

*图 9-7　Mooncake：以 KV Cache 为中心，prefill 池和 decode 池共享一个由 GPU 显存、CPU 内存和 SSD 组成的分布式 KV 池，通过 RDMA 在节点间传输 KV；全局调度器同时考虑缓存命中、负载和 SLO。来源：Qin et al., Mooncake, FAST 2025（arXiv:2407.00079）。*

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2407.00079](https://arxiv.org/abs/2407.00079)。*

*图 9-8　Mooncake 中一个请求的流程：(1) 在 prefill 节点复用前缀 KV；(2) 增量 prefill；(3) 把 KV 传给 decode 节点（按层流式传输，与计算重叠）；(4) decode。来源：同上。*

### 4.4 代价：KV 传输

prefill 实例算完的 KV 必须传给 decode 实例。用我们的模型估算：1,500 token × 144 KiB ≈ 211 MiB / 请求。

| 链路 | 带宽（约） | 传输时间（约） |
|---|---|---|
| 机内 NVLink（数据中心卡） | 数百 GB/s | 1 ms 以下 |
| 机内 PCIe 5.0 x16 | 约 50 GB/s | 约 4 ms |
| 跨机 RDMA 400 Gb/s | 约 50 GB/s | 约 4 ms |
| 跨机 100 Gb/s | 约 12.5 GB/s | 约 17 ms |
| 跨机 25 Gb/s TCP | 约 3 GB/s | 约 70 ms |

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2311.18677](https://arxiv.org/abs/2311.18677)。*

*图 9-9　按层传输：prefill 一边计算，一边把已经算完的层的 KV 传出去，decode 端只需等待最后一小部分（Δ cache）。来源：Patel et al., 2024（arXiv:2311.18677），CC BY-NC-SA 4.0。*

对比我们平均 0.15 s 的 prefill，高速链路上的传输开销可以接受；慢网络会明显增加首 token 时间。KV 量化、按层流式传输都能降低这部分开销；GQA/MLA 模型的 KV 更小，更适合分离。

## 5. vLLM 中的实现

vLLM 通过 **KV connector** 抽象支持 PD 分离：prefill 实例（`kv_producer`）、decode 实例（`kv_consumer`），或同一实例兼任两种角色（`kv_both`）。0.32 中的实现包括 `nixl`、`mooncake`、`lmcache` 等：

```bash
vllm serve <model> --kv-transfer-config '{"kv_connector": "NixlConnector", "kv_role": "kv_both"}'
```

前面还需要一个路由：先把请求发给 prefill 实例（只生成 1 个 token 并保存 KV），再转给 decode 实例继续生成。生产环境常用 llm-d、Dynamo 等编排框架。参数随版本变化很快，以所用版本的文档为准。

## 6. 什么规模值得

- **值得**：请求量大、输入长（RAG、长文档、多模态）、首 token 时间和每 token 时间都有严格 SLO、有高速互联、实例多到可以分别调整两类实例的比例。
- **不值得**：单卡或少量卡、负载低、没有高速网络。chunked prefill 已经足够平衡。

**我们的部署**：单卡、低并发、无排队，不需要 PD 分离，也不需要 TP。8B 模型要扩容时，优先在其他 GPU 上加 DP 副本，前面放一个前缀感知的负载均衡（第 10 讲）。

## 要点回顾

- TP 切矩阵（每层 2 次 all-reduce），PP 切层（有空泡，不降延迟），DP 复制（无通信），EP 分专家（all-to-all）。
- TP 不能超过 KV 头数而不复制 KV；MLA 用 DCP 沿序列切分。
- RTX 5090 没有 NVLink，TP 的通信代价高；单卡放得下的模型优先 DP。
- prefill 与 decode 互相干扰；PD 分离优化的是 goodput，不一定是吞吐。
- KV 传输量 = token 数 × 每 token KV；按层传输可以与计算重叠。

## 课后练习

- 题库第 68–71 题。
- 计算：TP = 2、decode 批 16，每步 all-reduce 的总数据量是多少？如果 PCIe 上每次 all-reduce 的固定延迟是 20 µs，每步多出多少时间？
- 动手（可选）：在 GPU 服务器 的空闲 GPU 上，用一个单卡放得下的模型对比 TP=1、DP=2（两个独立实例）、TP=2、PP=2，在 1、8、32 并发下测首 token 时间、每 token 时间和吞吐。运行前检查空闲内存并限制进程内存。

## 延伸阅读

- Shoeybi et al., *Megatron-LM*, 2019；Huang et al., *GPipe*, 2019.
- Zhong et al., *DistServe*, OSDI 2024；Patel et al., *Splitwise*, ISCA 2024；Qin et al., *Mooncake*, FAST 2025.
- vLLM 文档：Distributed Inference and Serving、Data Parallel Deployment、Expert Parallel Deployment、Disaggregated Prefilling。
- 教材 `vllm-series/04-distributed-inference.md`、`05-pd-disaggregation.md`。
