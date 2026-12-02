# 第 3 讲　FlashAttention：计算量不变，显存读写大幅减少
> [English](../en/lesson-03-flashattention.md) | 中文

| 项目 | 内容 |
|---|---|
| 时长 | 约 60 分钟 |
| 前置知识 | 第 1 讲（存储层级、kernel 融合）、第 2 讲（注意力的矩阵形状） |

## 学习目标

1. 说明标准注意力实现慢在哪里：N×N 矩阵在显存中往返。
2. 讲清楚分块和在线 softmax 的每一步，以及修正因子 α 的作用。
3. 读懂一个 Triton 写的 FlashAttention 前向 kernel。
4. 知道 FlashAttention-2 在并行划分上做了什么改进。
5. 解释为什么我们的 RTX 5090 跑的是 FA2，而不是 FA3 或 FA4。
6. 知道 decode 为什么需要 Flash-Decoding（split-KV）。

## 课堂流程

| 时间 | 内容 |
|---|---|
| 0–10 分钟 | 标准实现的问题 |
| 10–25 分钟 | 分块 + 在线 softmax |
| 25–40 分钟 | Triton 代码逐行讲解 |
| 40–50 分钟 | FA2 的并行划分；FA1–FA4 与硬件 |
| 50–60 分钟 | Flash-Decoding；小结 |

---

## 1. 标准实现的问题：N×N 矩阵往返显存

标准注意力分三步，每步都是一个独立的 kernel：

1. S = QKᵀ（N×N），写回显存；
2. P = softmax(S)：读 S，写 P；
3. O = PV：读 P。

序列长度 N = 8k 时，单个头的 S 就有 6,400 万个元素。三次往返的流量远大于 Q、K、V 本身。用第 1 讲的语言：这是一串**算术强度很低、受带宽限制**的操作。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)。*

*图 3-1　左：存储层级，片上 SRAM 比 HBM 快一个数量级以上。中：FlashAttention 的循环结构，外层循环遍历 K、V 块，内层循环遍历 Q 块，每个块在 SRAM 中算完。右：GPT-2 注意力的耗时，PyTorch 实现中矩阵乘只占一小部分，大部分时间花在 dropout、softmax、mask 等读写密集的操作上；融合后的 FlashAttention kernel 明显更快。来源：Dao et al., FlashAttention, NeurIPS 2022（arXiv:2205.14135）。*

右图是本讲的出发点：**注意力慢，不是因为乘法多，而是因为读写多。**

## 2. 核心思路：分块 + 在线 softmax

把 Q 按行分成块（每块 B_r 行），把 K、V 也按行分成块（每块 B_c 行）。对每个 Q 块，依次读入 K、V 块，在片上算出这一小块的 S，立即用于更新输出，然后丢掉。完整的 S 和 P 从不写回显存。

难点在 softmax：它需要整行的最大值和分母，而我们一次只看到一块。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)。*

*图 3-2　把 K、V 分成两块时的计算：先用第一块算出局部结果，再读入第二块，用新的最大值和分母对之前的结果做“重新缩放”，得到与一次算完相同的结果。蓝色在 HBM，橙色只在 SRAM 中。来源：Dao, FlashAttention-2, 2023（arXiv:2307.08691）。*

**在线 softmax** 维护每行到目前为止的最大值 m、分母 ℓ 和未归一化的输出 acc。每读入一个新块：

```text
m_new = max(m, rowmax(S_blk))
α     = exp(m − m_new)          # 旧结果的缩放因子
P_blk = exp(S_blk − m_new)
ℓ     = α·ℓ + rowsum(P_blk)
acc   = α·acc + P_blk·V_blk
m     = m_new
```

全部块处理完后，O = acc / ℓ。数学上与先求整行再做 softmax 完全相同。

**α 为什么必要**：之前的累加是以旧最大值 m 为基准算的指数。最大值更新为 m_new 后，要把旧结果统一换算到新基准，否则新旧两部分的指数不可比。

**两个常见误解**：

- FlashAttention **不是近似注意力**，它是精确计算的重新排列。
- 它**没有减少 FLOPs**，前向的计算量基本相同；减少的是显存读写。论文给出的 IO 复杂度从 Θ(N²) 降到 Θ(N²d²/M)，M 是 SRAM 大小。

## 3. 一个可读的 Triton 前向 kernel

教学版：单头、非因果、无 dropout。对照第 2 节的公式逐行读。

```python
import triton, triton.language as tl

@triton.jit
def flash_attn_fwd(Q, K, V, O, N, scale,
                   D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)                       # 每个程序实例负责 BM 行查询
    offs_m = pid * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + offs_m[:, None] * D + offs_d[None, :],
                mask=offs_m[:, None] < N, other=0.0)          # Q 块只读一次，留在片上
    m_i = tl.full([BM], -float("inf"), tl.float32)          # 每行当前最大值
    l_i = tl.zeros([BM], tl.float32)                        # 每行当前分母
    acc = tl.zeros([BM, D], tl.float32)                     # 未归一化输出
    for start in range(0, N, BN):                           # 依次扫过 K/V 块
        offs_n = start + tl.arange(0, BN)
        kv_mask = offs_n[:, None] < N
        k = tl.load(K + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale                   # BM×BN 分数，只存在于片上
        s = tl.where(offs_n[None, :] < N, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)                          # 旧累加量的缩放
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + offs_m[:, None] * D + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N)
```

| 代码 | 对应公式 |
|---|---|
| `q = tl.load(...)` 在循环外 | Q 块只读一次 |
| `s = tl.dot(q, tl.trans(k)) * scale` | S_blk = Q·K_blkᵀ / √d |
| `m_new = tl.maximum(...)` | m_new = max(m, rowmax) |
| `alpha = tl.exp(m_i - m_new)` | α |
| `acc = acc * alpha[:, None] + tl.dot(p, v)` | acc = α·acc + P·V |
| `acc / l_i` | O = acc / ℓ |

生产版本还要处理：多头与批次、因果掩码（跳过完全被遮挡的块）、变长序列打包（`cu_seqlens`，第 5 讲）、分页 KV（按块表寻址，第 4 讲）。

## 4. FlashAttention-2：换一种并行划分

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)。*

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)。*

*图 3-3　上：FlashAttention 把 K、V 切给 4 个 warp，每个 warp 算出部分结果后，要经过共享内存交换和合并（“split-K”）。下：FlashAttention-2 改为把 Q 切给 4 个 warp，K、V 所有 warp 共用，每个 warp 独立算出自己那几行的完整结果，不需要 warp 之间通信。来源：Dao, FlashAttention-2, 2023（arXiv:2307.08691）。*

FA2 的主要改进：

1. **减少非矩阵乘运算**。GPU 的 Tensor Core 做矩阵乘比做指数、除法快得多，FA2 把重新缩放推迟到最后统一做。
2. **在序列维度上并行**：长序列、小批量时也能占满 GPU。
3. **改进 warp 间分工**（上图）：按 Q 划分，避免 warp 间的共享内存同步。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)。*

*图 3-4　A100 上因果注意力前向（头维度 128）的速度。FlashAttention-2 在长序列下达到约 200 TFLOPs/s，约为 PyTorch 标准实现的 10 倍。来源：Dao, FlashAttention-2, 2023（arXiv:2307.08691）。*

## 5. 版本与硬件：为什么我们是 FA2

| 版本 | 年份 | 目标硬件 | 主要改进 |
|---|---|---|---|
| FlashAttention | 2022 | Ampere 及以后 | 分块 + 在线 softmax |
| FlashAttention-2 | 2023 | Ampere / Ada / Hopper 通用 | 减少非矩阵乘运算；序列维并行；改进 warp 分工 |
| FlashAttention-3 | 2024 | **Hopper（SM90）专用** | WGMMA、TMA 异步搬运、warp 特化，让 softmax 与矩阵乘重叠；支持 FP8 |
| FlashAttention-4 | 2025 起 | **数据中心 Blackwell（SM100）** | 针对 SM100 的新指令和片上存储；用多项式近似部分指数运算，在最大值变化不大时跳过重新缩放 |

我们的 RTX 5090 是 **SM120**（消费级 Blackwell），既不是 SM90，也不是 SM100。FA3 依赖的 Hopper 指令和 FA4 依赖的 SM100 指令在这张卡上都不存在。服务启动日志原文：

```text
Using FLASH_ATTN attention backend out of potential backends:
  ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION']
Using FlashAttention version 2
```

vLLM 会按硬件自动选择可用的后端和版本。FA3、FA4 的性能数字只能引用公开资料，我们无法在这台机器上复现。

## 6. Decode 与 Flash-Decoding

decode 时每个请求只有 1 个查询行（GQA 下每个 KV 组对应几行），按“查询块”并行几乎没有并行度：一个请求只能用到一个线程块，GPU 上大部分 SM 空着。

**Flash-Decoding（split-KV）** 改为沿 KV 长度切分：多个线程块各处理一段 KV，各自得出局部的 (m, ℓ, acc)，最后用同样的在线 softmax 公式合并。长上下文的 decode 因此能用满 GPU。合并局部 softmax 的思路，在第 9 讲的 DCP（沿序列切分 KV 的并行方式）里还会出现。

## 7. 对我们业务的意义

我们的请求约 1,500 个 token，注意力只占每层计算的约 6%（第 2 讲），decode 主要在读权重。所以 **FlashAttention 对我们总延迟的影响不大**。它的价值在长上下文 prefill 和高并发 decode 中更明显。分页 KV（第 4 讲）不会让它失效：kernel 加载 K/V 块时先查块表，把逻辑位置换算成物理地址。

## 要点回顾

- 标准注意力慢在 N×N 中间矩阵的显存往返，不在乘法。
- FlashAttention = 分块 + 在线 softmax + 融合成一个 kernel；结果精确，FLOPs 不减。
- α = exp(m − m_new) 把旧结果换算到新的最大值基准。
- FA2 按 Q 划分 warp，减少同步；FA3 需要 Hopper，FA4 需要 SM100，RTX 5090（SM120）用 FA2。
- decode 只有一个查询行，需要沿 KV 长度切分（Flash-Decoding）。

## 课后练习

- 题库第 21–24 题。
- 动手（可选）：在一台有 GPU 的开发机上运行第 3 节的 kernel，与 `torch.softmax(q @ k.T * scale) @ v` 对比结果（误差应在 1e-2 以内，取决于数据类型）和耗时。
- 思考：在线 softmax 的合并公式，怎样用在多张卡各自算一段 KV 的情况？

## 延伸阅读

- Dao et al., *FlashAttention*, NeurIPS 2022；Dao, *FlashAttention-2*, 2023；Shah et al., *FlashAttention-3*, 2024.
- Dao et al., *Flash-Decoding for long-context inference*（PyTorch 博客），2023.
- Milakov & Gimelshein, *Online normalizer calculation for softmax*, 2018.
- 教材 `vllm-series/01-request-lifecycle/03-flashattention.md`。
