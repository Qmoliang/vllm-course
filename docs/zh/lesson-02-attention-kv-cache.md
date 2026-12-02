# 第 2 讲　注意力与 KV Cache
> [English](../en/lesson-02-attention-kv-cache.md) | 中文

| 项目 | 内容 |
|---|---|
| 时长 | 约 60 分钟 |
| 前置知识 | 第 1 讲（算术强度、prefill 与 decode） |

## 学习目标

1. 写出一层注意力的矩阵形状，说明 prefill 和 decode 在形状上的区别。
2. 解释 KV Cache 为什么成立、缓存的是什么。
3. 用 `config.json` 算出每个 token 的 KV 大小，并与启动日志的 55,568 个 token 对上。
4. 比较 MHA、GQA、MQA、MLA，知道它们各自用什么换来了更小的 KV。
5. 说出 RoPE 的核心性质，以及它对前缀缓存的影响；理解 Qwen3-VL 的 M-RoPE。
6. 知道滑动窗口、线性注意力等变体在 vLLM 中怎样管理缓存。

## 课堂流程

| 时间 | 内容 |
|---|---|
| 0–12 分钟 | 一层注意力：公式、形状、因果掩码 |
| 12–25 分钟 | KV Cache：为什么成立，有多大 |
| 25–38 分钟 | MHA / GQA / MQA / MLA |
| 38–50 分钟 | 位置编码：RoPE、M-RoPE、QK-Norm |
| 50–60 分钟 | 注意力变体全景；参数核算；小结 |

---

## 1. 一层注意力做了什么

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)。*

*图 2-1　缩放点积注意力：Q 与 K 做矩阵乘，缩放，（可选）加掩码，softmax，再乘 V。来源：Vaswani et al., Attention Is All You Need, 2017（arXiv:1706.03762）。*

对每个位置 i，模型算出查询 qᵢ、键 kᵢ、值 vᵢ。写成矩阵（单个请求、单个头，序列长度 n，头维度 d = 128）：

```text
Q = X·W_q   [n, d]      K = X·W_k   [n, d]      V = X·W_v   [n, d]
S = Q·Kᵀ / √d           [n, n]      ← 注意力分数
S[i, j] = −∞  (j > i)               ← 因果掩码：位置 i 看不到它后面的 token
P = softmax(S, 按行)     [n, n]
O = P·V                  [n, d]
```

几个要点：

- **因果掩码**：生成式模型的第 i 个位置只能看前 i 个 token。
- **缩放 1/√d**：d = 128 时约为 0.088。不缩放时，点积的方差随 d 增大，softmax 会接近“只选一个”，梯度变小。
- **prefill 与 decode 的形状不同**：prefill 时 n 个查询一起算，Q·Kᵀ 是 [n, d] × [d, n] 的矩阵乘，计算密集；decode 时只有 1 个新查询，变成 [1, d] × [d, n] 的矩阵-向量乘，每读一个 K 元素只做一次乘加，受带宽限制。这就是第 1 讲主线在注意力里的体现。

## 2. KV Cache：缓存的到底是什么

生成第 t 个 token 时，需要它之前所有位置的 k 和 v。由于因果掩码，**历史 token 的 k、v 只依赖已经确定的 token，以后不会再变**。所以把每层算过的 k、v 存起来，下一步直接读取，不再重算。这就是 KV Cache。

- 它存的是**中间张量**，不是答案，也不是权重。
- 它让每步 decode 的计算从“重算整个序列”变成“只算新 token”，代价是显存，而且每步要读的 KV 随序列长度增长。

### 2.1 每个 token 占多少

```text
每 token KV 字节数 = 2（K 和 V）× 层数 × KV 头数 × 头维度 × 每元素字节数
```

我们的 Qwen3-VL-8B（读自 `config.json`）：36 层，32 个查询头，8 个 KV 头，头维度 128，BF16。

```text
2 × 36 × 8 × 128 × 2 = 147,456 字节 = 144 KiB / token
```

![KV Cache 有多大](../figures/ours-kv-size.png)

*图 2-2　我们的服务：每 token 144 KiB；7.63 GiB 的 KV 显存可放 55,568 个 token。右侧对比不同注意力结构下的每 token KV。*

启动日志：`Available KV cache memory: 7.63 GiB`，`GPU KV cache size: 55,568 tokens`。7.63 GiB ÷ 144 KiB ≈ 55,560，与日志一致。

**一个常见误解**：把 `--max-model-len` 从 16,384 调到 4,096，能多装请求吗？不能。KV 总量由显存决定，`max-model-len` 只限制单个请求的最大长度；日志里的“最大并发 3.39x”变成“13.57x”，只是除数变了。

### 2.2 decode 时要读多少 KV

一个 1,500 token 的请求，每步 decode 要读 1,500 × 144 KiB ≈ 211 MiB 的 KV，远小于 16.5 GiB 的权重。所以在我们的业务里，decode 主要花在读权重上。上下文很长（例如 10 万 token）时情况相反：KV 读取会超过权重，注意力成为瓶颈。这就是长上下文模型普遍采用 GQA、MLA 和 KV 量化的原因。

### 2.3 视觉 token 也进 KV Cache

视觉编码器把图像变成视觉 token，它们进入语言模型后和文字 token 一样产生 KV。我们的一张图占 1,038 个 token，KV 约 146 MiB。vLLM 另外有**编码器缓存**和**多模态缓存**：同一张图再次出现时，可以跳过视觉编码。

## 3. 用更少的 KV：MHA、GQA、MQA、MLA

![MHA、GQA、MQA](../figures/l2-gqa.png)

*图 2-3　多头注意力（每个查询头一组 K、V）、分组查询注意力（几个查询头共用一组 K、V）、多查询注意力（所有查询头共用一组）。来源：Ainslie et al., GQA, EMNLP 2023（arXiv:2305.13245），CC BY 4.0。*

| 方案 | KV 头数 | 本模型若采用，每 token KV | 代表模型 |
|---|---|---|---|
| MHA | = 查询头数 32 | 576 KiB | 早期 Llama |
| GQA | 8（每 4 个查询头一组） | **144 KiB（实际）** | Llama 3、Qwen3 |
| MQA | 1 | 18 KiB | PaLM 等 |
| MLA | 不存逐头的 K/V，只存压缩潜向量 | 见下 | DeepSeek-V2/V3 |

GQA 在 decode 时省带宽的直接原因：kernel 读一次 K/V 块，同时供 4 个查询头使用。公开实验表明，多数任务上 GQA 的质量接近 MHA，而且 MHA 模型可以通过少量继续训练转换成 GQA。注意：**KV 头数是训练时确定的结构，推理时不能更改。**

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)。*

*图 2-4　MHA、GQA、MQA 与 MLA。MLA 把 K、V 压缩成一个低维潜向量缓存（右侧阴影），用时再投影还原。来源：DeepSeek-AI, DeepSeek-V2, 2024（arXiv:2405.04434）。*

**MLA 的思路**：把 K、V 先低秩压缩成维度 d_c 的潜向量，只缓存它；推理时还可以把还原矩阵吸收进查询投影和输出投影，不必显式还原。RoPE 与低秩压缩不兼容，所以另外缓存一个很小的“解耦 RoPE 键”。DeepSeek-V3：d_c = 512，RoPE 键 64 维，61 层：

```text
每 token = (512 + 64) × 61 × 2 字节 ≈ 68.6 KiB（BF16）
```

一个 671B 参数的模型，每 token KV 比我们 8B 模型的 144 KiB 还小。代价是注意力的计算形态变了，需要专门的 kernel（vLLM 的 `v1/attention/backends/mla/`、FlashMLA 等）。

## 4. 位置编码：RoPE、M-RoPE 与 QK-Norm

### 4.1 RoPE

注意力本身不知道 token 的顺序，位置信息由位置编码提供。现代大模型几乎都用 **RoPE（旋转位置编码）**。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)。*

*图 2-5　RoPE：把查询或键的每两维看成一个二维向量，按“位置 m × 频率 θ”旋转。来源：Su et al., RoFormer, 2021（arXiv:2104.09864），CC BY-NC-ND 4.0。*

- 把 q、k 的 128 维看成 64 对二维坐标；第 i 对在位置 m 处旋转角度 m·θᵢ，θᵢ = base^(−2i/d)。我们模型的 base（`rope_theta`）= 5,000,000。
- 旋转后，q_m · k_n **只依赖 m − n**，即相对位置。这是 RoPE 的核心性质。
- base 越大，低频维度转得越慢，越有利于处理长距离。

**与 KV Cache 的关系**：vLLM 缓存的是**已经旋转过**的 K。所以缓存里的 K 绑定了它的绝对位置：同样一段文字出现在不同位置，K 不同，不能复用。这是前缀缓存只能命中“从第 0 个 token 开始完全相同的前缀”的原因之一（第 4 讲）。

### 4.2 M-RoPE：给图像 token 二维位置

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2409.12191](https://arxiv.org/abs/2409.12191)。*

*图 2-6　M-RoPE 把旋转位置编码拆成时间、高、宽三个分量，文本、图像、视频共用一套编码。来源：Wang et al., Qwen2-VL, 2024（arXiv:2409.12191）。*

我们模型的 `rope_scaling` 是 `{"mrope_section": [24, 20, 20], "mrope_interleaved": true}`：64 对旋转维度分给时间 24 对、高 20 对、宽 20 对，三个轴交错排列。文本 token 三个轴的位置相同，退化成普通 RoPE；图像 token 用它在网格中的 (t, h, w) 坐标，模型因此知道每个视觉 token 在图中的二维位置。

### 4.3 QK-Norm

Qwen3 在 RoPE 之前，对每个头的 q 和 k 各做一次 RMSNorm（`q_norm`、`k_norm`），限制 q·k 的数值范围，防止注意力分数过大导致 softmax 饱和。推理时每层多两个很小的归一化操作，对 KV Cache 没有影响。

vLLM 0.32 中 `Qwen3Attention.forward`（`model_executor/models/qwen3.py:156`）的顺序正是：QKV 投影 → 拆分 → q/k 逐头归一化 → RoPE → 注意力层（写 KV、算注意力）→ 输出投影。第 6 讲会逐行读这段代码。

## 5. 注意力变体全景

不同模型的注意力不同，需要的缓存也不同。vLLM 0.32 在 `v1/kv_cache_interface.py` 里为每种情况定义了一种缓存规格：

| 变体 | 思路 | 缓存需求 | vLLM 规格类 | 代表模型 |
|---|---|---|---|---|
| 全注意力 | 看全部历史 | 随长度线性增长 | `FullAttentionSpec` | Qwen3、Llama 3（我们的模型） |
| 滑动窗口 | 只看最近 w 个 token | 最多 w 个 token | `SlidingWindowSpec` | Mistral 7B、Gemma 2/3 的部分层 |
| 分块局部注意力 | 只看同一块内的 token | 最多一块 | `ChunkedLocalAttentionSpec` | Llama 4 的部分层 |
| MLA | 缓存压缩潜向量 | 每 token 很小 | `MLAAttentionSpec` | DeepSeek-V2/V3 |
| 线性注意力 / 状态空间 | 用固定大小的状态代替 KV | 每请求固定大小 | `MambaSpec` | Mamba、Qwen3-Next |
| 交叉注意力 | 解码器看编码器输出 | 编码器输出的 K/V | `CrossAttentionSpec` | Whisper 等 |
| 仅编码器（双向） | 无因果掩码 | 不需要跨步缓存 | `EncoderOnlyAttentionSpec` | 嵌入、分类模型 |

**混合模型**（部分层全注意力、部分层滑动窗口或线性注意力）同时有几种缓存。vLLM 把同类层分成“KV Cache 组”，每组有自己的块表。

## 6. 核算：8B 模型的参数在哪里

| 部分 | 每层参数 | 36 层合计 |
|---|---|---|
| 注意力（QKV 4096→6144，输出 4096→4096） | 41.9 M | 1.51 B |
| MLP（gate、up、down，4096↔12288） | 151.0 M | 5.44 B |
| 词嵌入 151,936 × 4096 | — | 0.62 B |
| 输出层（不与词嵌入共享） | — | 0.62 B |
| **语言部分合计** | | **约 8.19 B** |

BF16 权重 16.49 GiB 约合 8.85 B 参数，差额约 0.66 B 是视觉编码器和投影层。**MLP 占语言部分参数的三分之二**，这也是 MoE 选择把 MLP 拆成多个专家的原因（第 6 讲）。

每个 token 每层的计算量（上下文长度 c）：QKV 投影 25.2 M 次乘加、输出投影 16.8 M、MLP 151 M，注意力本身约 8,192 × c。c = 1,500 时注意力只占一层的约 6%。在我们的业务里，计算主要在 MLP 和投影上。

## 要点回顾

- KV Cache 成立的前提是因果掩码：历史 token 的 K、V 不再改变。
- 每 token KV = 2 × 层数 × KV 头数 × 头维度 × 字节数；我们是 144 KiB。
- KV 总量由显存决定，`max-model-len` 只限制单个请求。
- GQA/MQA 共享 KV 头，MLA 缓存压缩潜向量；KV 头数是训练时定的。
- 缓存的 K 已经过 RoPE 旋转，绑定了绝对位置，所以前缀缓存只能命中前缀。
- 不同注意力变体需要不同的缓存，vLLM 用不同的规格类分别管理。

## 课后练习

- 题库第 7–20 题。
- 计算：如果我们的模型是 MHA（32 个 KV 头），7.63 GiB 能放多少 token？最大并发（16,384 长度）是多少？
- 计算：DeepSeek-V3 的一个 10 万 token 请求，KV 占多少显存？

## 延伸阅读

- Vaswani et al., *Attention Is All You Need*, 2017.
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need*（MQA），2019.
- Ainslie et al., *GQA*, 2023.
- DeepSeek-AI, *DeepSeek-V2*（MLA），2024.
- Su et al., *RoFormer*, 2021；Wang et al., *Qwen2-VL*（M-RoPE），2024.
- 教材 `vllm-series/01-request-lifecycle/02-attention-kv-cache.md`。
