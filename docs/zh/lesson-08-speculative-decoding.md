# 第 8 讲　投机解码：用闲置的算力换带宽
> [English](../en/lesson-08-speculative-decoding.md) | 中文

| 项目 | 内容 |
|---|---|
| 时长 | 约 60 分钟 |
| 前置知识 | 第 1 讲（decode 受带宽限制）、第 5 讲（调度） |

## 学习目标

1. 讲清“起草 + 验证”的流程，以及为什么一次前向能验证多个 token。
2. 解释修正的拒绝采样为什么保证输出分布与原模型完全相同。
3. 用接受率 α 和草稿长度 k 估算每步前进的 token 数。
4. 比较独立草稿模型、N-gram、Medusa、EAGLE、MTP 等起草方法。
5. 判断什么时候投机解码没有收益甚至变慢。
6. 为我们的业务设计一个投机解码实验。

## 课堂流程

| 时间 | 内容 |
|---|---|
| 0–10 分钟 | 动机与基本流程 |
| 10–25 分钟 | 拒绝采样与加速比 |
| 25–45 分钟 | 起草方法：Medusa、EAGLE、MTP、N-gram |
| 45–55 分钟 | 性能边界；在我们的业务上怎么试 |
| 55–60 分钟 | 小结 |

---

## 1. 动机

decode 每步要读一遍全部权重，却只产出 1 个 token（第 1 讲），GPU 的算力大部分闲着。能不能**读一次权重，确认多个 token**，而且输出分布与原模型完全相同？

## 2. 基本流程：起草 + 验证

1. **起草**：用一个便宜的方法猜出接下来的 k 个 token：d₁…d_k。
2. **验证**：把 [当前序列, d₁, …, d_k] 一次送进目标模型。这 k 个位置的 token 已知，可以像 prefill 一样并行计算（因果掩码保证每个位置只看到它前面的内容），一次前向同时得到 k+1 个位置的目标分布。
3. **接受**：从左到右检查草稿，接受到第一个被拒绝的位置为止；在拒绝位置（或全部接受时的第 k+1 个位置）由目标分布补出 1 个 token。

所以每次验证**至少前进 1 个 token**（与普通 decode 相同），最多前进 k+1 个。验证这一步读一遍权重，计算量是 k+1 个 token；decode 本来就受带宽限制，多出的计算几乎是免费的。

![投机解码的实际轨迹](../figures/l6-specdec-trace.png)

*图 8-1　一段实际生成的轨迹：每一行是一次目标模型的前向。绿色是草稿模型提出并被接受的 token，红色是被拒绝的草稿，蓝色是目标模型在拒绝位置补出的 token。很多行一次前进了好几个 token。来源：Leviathan et al., Fast Inference from Transformers via Speculative Decoding, ICML 2023（arXiv:2211.17192），CC BY 4.0。*

## 3. 为什么不改变输出分布

设草稿分布为 q，目标分布为 p。对草稿 token x：

- 以概率 min(1, p(x)/q(x)) 接受；
- 若拒绝，从归一化的 max(0, p − q) 中重新采样一个 token。

可以证明，按这个规则得到的 token 恰好服从 p。贪心解码（temperature = 0）时，规则退化为“草稿 token 等于目标模型的 argmax 就接受”。

所以投机解码的“质量不变”是分布意义上的严格结论，与量化不同，它不引入近似；草稿质量只影响速度。（实际系统中，浮点计算形状变化带来的细微差异仍然存在，与第 4 讲前缀缓存的情况相同。）

## 4. 能快多少

设每个草稿 token 被接受的概率为 α（假设独立），起草 k 个，每次验证期望前进的 token 数为

```text
E[前进] = (1 − α^(k+1)) / (1 − α)
```

α = 0.8、k = 4 时约为 3.4。

![期望前进的 token 数](../figures/l6-specdec-alpha-tokens.png)

*图 8-2　每次迭代期望前进的 token 数与接受率 α 的关系，γ 是草稿长度。α 越高、γ 越大，前进越多；但 γ 增大带来的收益递减。来源：Leviathan et al., 2023（arXiv:2211.17192），CC BY 4.0。*

![速度与计算量](../figures/l6-specdec-arith.png)

*图 8-3　实线是速度提升，虚线是总计算量的增加倍数。γ 越大，速度可能越高，但浪费在被拒绝草稿上的计算也越多。来源：同上，CC BY 4.0。*

实际加速 = 期望前进数 ÷（验证一步的耗时 + 起草耗时，以普通 decode 一步为单位）。**k 不是越大越好**：第 i 个草稿被接受的前提是前 i−1 个都被接受，靠后草稿的边际收益按 α^i 衰减，而验证成本随 k 线性增加。常见的最优值在 2–6 之间。

## 5. 起草方法

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2401.15077](https://arxiv.org/abs/2401.15077)。*

*图 8-4　四种起草方式的对比：独立草稿模型（Speculative Sampling）、Medusa 头、Lookahead（基于 n-gram）、EAGLE（在特征层上自回归）。来源：Li et al., EAGLE, ICML 2024（arXiv:2401.15077）。*

| 方法 | 草稿从哪来 | 需要训练吗 | 适合 | vLLM 0.32 的 `method` |
|---|---|---|---|---|
| 独立草稿模型 | 同词表的小模型 | 通常用现成小模型 | 通用 | `draft_model` |
| N-gram / Prompt Lookup | 在提示词里找与当前结尾匹配的片段，抄写后面的 token | 否 | 摘要、改写、代码编辑、RAG 等大量复制输入的任务 | `ngram` |
| Suffix Decoding | 用后缀树索引提示词和历史输出 | 否 | 智能体、重复性高的多轮任务 | `suffix` |
| Medusa | 在最后的隐状态上加多个头，分别预测 +1、+2…；树状候选一次验证 | 训练这些头 | 不想维护独立草稿模型 | `medusa` |
| EAGLE / EAGLE-3 | 一个轻量层在目标模型的特征上自回归预测 | 训练草稿层 | 通用任务接受率高，当前主流 | `eagle`、`eagle3` |
| MTP | 模型训练时自带的多 token 预测模块（如 DeepSeek-V3） | 模型自带 | 原生支持 MTP 的模型 | 各种 `*_mtp` |

### 5.1 Medusa：多个头 + 树注意力

![Medusa 结构](../figures/l6-medusa.png)

*图 8-5　Medusa 在原模型最后一层隐状态上加若干个“Medusa 头”，第 i 个头预测第 i 个后续 token。各头的前几名候选组合成一棵树。来源：Cai et al., Medusa, ICML 2024（arXiv:2401.10774），CC BY 4.0。*

![树注意力](../figures/l6-medusa-tree.png)

*图 8-6　树注意力：把候选树拼平成一个序列，用特殊的注意力掩码（右侧√）保证每个候选 token 只看到自己的祖先。这样一次前向就能验证整棵树。来源：同上，CC BY 4.0。*

### 5.2 EAGLE：在特征层上起草

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2401.15077](https://arxiv.org/abs/2401.15077)。*

*图 8-7　EAGLE 的草稿模块（FeatExtrapolator）读取目标模型的倒数第二层特征和已采样的 token，自回归地预测下一个特征，再用目标模型的 LM Head 得到 token。来源：Li et al., 2024（arXiv:2401.15077）。*

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2401.15077](https://arxiv.org/abs/2401.15077)。*

*图 8-8　为什么要把采样得到的 token 也输入草稿模块：同一个特征 f_I 之后，可能采样到 “am” 或 “always”，下一个特征随之不同。只看特征无法区分这两种情况。来源：同上。*

EAGLE 的接受率比独立小模型高，因为它直接用目标模型的高层特征预测，草稿和目标“看到的信息”高度一致。EAGLE-2 使用动态草稿树，EAGLE-3 融合多层特征。

### 5.3 MTP 与 Medusa 的区别

Medusa 的头是在训练好的模型上后加并单独训练的，各头独立预测；MTP 模块在预训练时就与主模型一起训练，按顺序预测后续 token，保持因果链，通常接受率更高，但只有原生训练了 MTP 的模型才有。

## 6. 什么时候没用，甚至变慢

- **批大**：并发高时 decode 已经接近算力受限，验证多出的 k 个 token 不再免费。公开评测普遍显示，加速比随并发上升而下降，高并发下可能低于 1。投机解码主要降低**单请求延迟**，服务满载时常常降低总吞吐。
- **接受率低**：开放式创作、高温采样时，草稿与目标的分布差得远。
- **草稿太贵**：草稿模型过大，起草时间吃掉收益。
- **功能交互**：结构化输出、多模态输入、某些注意力后端或量化方案对投机解码的支持程度不同，以所用版本的文档和实测为准。

在 vLLM V1 中，投机解码被统一进 token 预算：一个请求本步要验证 k 个草稿，就向调度器要 k+1 个 token（第 5 讲）。

## 7. 在我们的业务上怎么试

有利条件：

- 并发低（历史最多 3 个请求同时运行），decode 占总延迟约 90%，单请求 decode 受带宽限制。
- 输出是 JSON，字段名都在提示词的 Schema 里出现过，**N-gram / Suffix** 方法可能有可观的接受率。这是一个**待验证的假设**。

实验设计（不在生产服务上做，另起一个实例）：

```bash
vllm serve /path/to/Qwen3-VL-8B-Instruct ... \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4}'
```

对比 k ∈ {2, 4, 6} 与关闭投机解码，在 1 和 8 并发下记录每 token 时间、接受率（`/metrics` 中的 spec decode 指标）和 JSON 结果的一致性。

## 要点回顾

- 起草 k 个，一次前向验证，每次至少前进 1 个、最多 k+1 个 token。
- 修正的拒绝采样保证输出分布与目标模型严格相同。
- E[前进] = (1 − α^(k+1)) / (1 − α)；k 的边际收益递减。
- 起草方法：独立模型、N-gram、Suffix、Medusa、EAGLE、MTP；EAGLE 系列是当前主流。
- 收益来自 decode 的闲置算力；并发高时收益消失，甚至变慢。

## 课后练习

- 题库第 65–67 题。
- 计算：α = 0.6，k 分别为 2、4、8 时，期望前进多少个 token？如果验证一步比普通 decode 慢 20%，起草成本忽略，各自的加速比是多少？
- 思考：为什么端侧设备（单用户）比服务端更容易从投机解码中获益？（第 10 讲）

## 延伸阅读

- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023；Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling*, 2023.
- Cai et al., *Medusa*, ICML 2024；Li et al., *EAGLE*, ICML 2024，以及 EAGLE-2、EAGLE-3.
- Saxena, *Prompt Lookup Decoding*, 2023；Oliaro et al., *SuffixDecoding*, 2024；DeepSeek-AI, *DeepSeek-V3 Technical Report*（MTP），2024.
- 教材 `vllm-series/03-speculative-decoding.md`。
