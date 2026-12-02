# Lesson 3 — FlashAttention: Same Compute, Far Less Memory Traffic

> English | [中文](../zh/lesson-03-flashattention.md)

| Item | Details |
|---|---|
| Length | About 60 minutes |
| Prerequisites | Lesson 1 (memory hierarchy, kernel fusion), Lesson 2 (matrix shapes of attention) |

## Learning objectives

1. Explain why the standard attention implementation is slow: the N×N matrix travels to and from GPU memory.
2. Walk through tiling and online softmax step by step, including the role of the correction factor α.
3. Read a FlashAttention forward kernel written in Triton.
4. Know what FlashAttention-2 changed in how work is partitioned.
5. Explain why our RTX 5090 runs FA2 rather than FA3 or FA4.
6. Know why decode needs Flash-Decoding (split-KV).

## Class plan

| Time | Content |
|---|---|
| 0–10 min | The problem with the standard implementation |
| 10–25 min | Tiling + online softmax |
| 25–40 min | The Triton code, line by line |
| 40–50 min | FA2's partitioning; FA1–FA4 and hardware |
| 50–60 min | Flash-Decoding; recap |

---

## 1. The standard implementation: an N×N matrix round-trips through memory

Standard attention has three steps, each its own kernel:

1. S = QKᵀ (N×N), written to memory;
2. P = softmax(S): read S, write P;
3. O = PV: read P.

At sequence length N = 8k, S for a single head already has 64 million elements. The traffic of these three round trips is far larger than Q, K and V themselves. In Lesson 1's terms: a chain of **low-intensity, bandwidth-bound** operations.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135).*

*Figure 3-1. Left: memory hierarchy; on-chip SRAM is more than an order of magnitude faster than HBM. Middle: FlashAttention's loop structure — the outer loop walks over K/V blocks, the inner loop over Q blocks, and each block is computed in SRAM. Right: GPT-2 attention time; in the PyTorch implementation the matrix multiplies are only a small part, and most time goes into read/write-heavy ops such as dropout, softmax and masking; the fused FlashAttention kernel is clearly faster. Source: Dao et al., FlashAttention, NeurIPS 2022 (arXiv:2205.14135).*

The right panel is where this lesson starts: **attention is slow not because of many multiplications, but because of many reads and writes.**

## 2. The core idea: tiling + online softmax

Split Q into row blocks (B_r rows each), and K and V into row blocks (B_c rows each). For each Q block, read K/V blocks one after another, compute that small piece of S on chip, use it immediately to update the output, then discard it. The full S and P are never written to memory.

The difficulty is softmax: it needs the maximum and the denominator of the whole row, but we only see one block at a time.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).*

*Figure 3-2. Computation with K and V split into two blocks: compute a partial result from the first block, then read the second block and "rescale" the earlier result with the new maximum and denominator, giving exactly the result of computing everything at once. Blue lives in HBM; orange only in SRAM. Source: Dao, FlashAttention-2, 2023 (arXiv:2307.08691).*

**Online softmax** keeps, for each row, the running maximum m, denominator ℓ and unnormalized output acc. For each new block:

```text
m_new = max(m, rowmax(S_blk))
α     = exp(m − m_new)          # scale factor for the old result
P_blk = exp(S_blk − m_new)
ℓ     = α·ℓ + rowsum(P_blk)
acc   = α·acc + P_blk·V_blk
m     = m_new
```

After all blocks, O = acc / ℓ. Mathematically identical to computing the whole row first and then applying softmax.

**Why α is needed**: earlier sums were exponentials relative to the old maximum m. Once the maximum becomes m_new, the old results must be converted to the new reference, otherwise old and new exponentials are not comparable.

**Two common misconceptions**:

- FlashAttention is **not approximate attention**; it is an exact reordering of the computation.
- It does **not reduce FLOPs**; forward compute is essentially the same. What it reduces is memory traffic. The paper's IO complexity goes from Θ(N²) to Θ(N²d²/M), where M is the SRAM size.

## 3. A readable Triton forward kernel

Teaching version: single head, non-causal, no dropout. Read it against the formulas in Section 2.

```python
import triton, triton.language as tl

@triton.jit
def flash_attn_fwd(Q, K, V, O, N, scale,
                   D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)                       # each program handles BM query rows
    offs_m = pid * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + offs_m[:, None] * D + offs_d[None, :],
                mask=offs_m[:, None] < N, other=0.0)          # Q block read once, stays on chip
    m_i = tl.full([BM], -float("inf"), tl.float32)          # running row max
    l_i = tl.zeros([BM], tl.float32)                        # running row denominator
    acc = tl.zeros([BM, D], tl.float32)                     # unnormalized output
    for start in range(0, N, BN):                           # sweep over K/V blocks
        offs_n = start + tl.arange(0, BN)
        kv_mask = offs_n[:, None] < N
        k = tl.load(K + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        v = tl.load(V + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale                   # BM×BN scores, only on chip
        s = tl.where(offs_n[None, :] < N, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)                          # rescale old accumulators
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + offs_m[:, None] * D + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N)
```

| Code | Formula |
|---|---|
| `q = tl.load(...)` outside the loop | Q block read once |
| `s = tl.dot(q, tl.trans(k)) * scale` | S_blk = Q·K_blkᵀ / √d |
| `m_new = tl.maximum(...)` | m_new = max(m, rowmax) |
| `alpha = tl.exp(m_i - m_new)` | α |
| `acc = acc * alpha[:, None] + tl.dot(p, v)` | acc = α·acc + P·V |
| `acc / l_i` | O = acc / ℓ |

Production versions also handle multiple heads and batches, causal masking (skipping fully masked blocks), packed variable-length sequences (`cu_seqlens`, Lesson 5), and paged KV (addressing through a block table, Lesson 4).

## 4. FlashAttention-2: a different work partition

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).*

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).*

*Figure 3-3. Top: FlashAttention splits K and V across 4 warps; each warp computes a partial result that must be exchanged and merged through shared memory ("split-K"). Bottom: FlashAttention-2 instead splits Q across the 4 warps while all warps share K and V; each warp independently computes complete results for its own rows, with no inter-warp communication. Source: Dao, FlashAttention-2, 2023 (arXiv:2307.08691).*

FA2's main improvements:

1. **Fewer non-matmul operations**. Tensor Cores do matrix multiplies far faster than exponentials or divisions, so FA2 defers rescaling to the end.
2. **Parallelism along the sequence dimension**: the GPU stays busy even with long sequences and small batches.
3. **Better division of work between warps** (figure above): partitioning by Q avoids shared-memory synchronization between warps.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).*

*Figure 3-4. Speed of causal attention forward (head dim 128) on A100. FlashAttention-2 reaches about 200 TFLOPs/s on long sequences, roughly 10× the standard PyTorch implementation. Source: Dao, FlashAttention-2, 2023 (arXiv:2307.08691).*

## 5. Versions and hardware: why we run FA2

| Version | Year | Target hardware | Main change |
|---|---|---|---|
| FlashAttention | 2022 | Ampere and later | Tiling + online softmax |
| FlashAttention-2 | 2023 | Ampere / Ada / Hopper | Fewer non-matmul ops; sequence parallelism; better warp partitioning |
| FlashAttention-3 | 2024 | **Hopper (SM90) only** | WGMMA, TMA async copies, warp specialization to overlap softmax with matmul; FP8 support |
| FlashAttention-4 | 2025 onward | **Data-center Blackwell (SM100)** | New SM100 instructions and on-chip memory; polynomial approximation of some exponentials; skips rescaling when the max changes little |

Our RTX 5090 is **SM120** (consumer Blackwell) — neither SM90 nor SM100. The Hopper instructions FA3 relies on and the SM100 instructions FA4 relies on do not exist on this card. The service's startup log:

```text
Using FLASH_ATTN attention backend out of potential backends:
  ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION']
Using FlashAttention version 2
```

vLLM picks the available backend and version automatically based on the hardware. FA3 and FA4 numbers can only be quoted from public sources; we cannot reproduce them on this machine.

## 6. Decode and Flash-Decoding

In decode, each request has only 1 query row (a few rows per KV group under GQA), so parallelizing over "query blocks" gives almost no parallelism: a request can use only one thread block, and most SMs sit idle.

**Flash-Decoding (split-KV)** splits along the KV length instead: several thread blocks each process a segment of the KV, each producing a partial (m, ℓ, acc), and the partials are merged with the same online-softmax formulas. Long-context decode can then use the whole GPU. The same idea of merging partial softmaxes reappears in Lesson 9's DCP (splitting KV along the sequence across GPUs).

## 7. What it means for our workload

Our requests are about 1,500 tokens; attention is only about 6% of a layer's compute (Lesson 2), and decode is mostly reading weights. So **FlashAttention has little effect on our total latency**. Its value shows in long-context prefill and high-concurrency decode. Paged KV (Lesson 4) does not break it: the kernel looks up the block table before loading K/V blocks, converting logical positions into physical addresses.

## Recap

- Standard attention is slow because of N×N intermediate round trips, not because of the multiplications.
- FlashAttention = tiling + online softmax + fusion into one kernel; exact results, same FLOPs.
- α = exp(m − m_new) rescales old results to the new maximum.
- FA2 partitions warps by Q to reduce synchronization; FA3 needs Hopper, FA4 needs SM100; the RTX 5090 (SM120) uses FA2.
- Decode has a single query row and needs splitting along the KV length (Flash-Decoding).

## Exercises

- Question bank 21–24.
- Hands-on (optional): on a development machine with a GPU, run the kernel in Section 3 and compare its result (error should be within about 1e-2, depending on dtype) and run time with `torch.softmax(q @ k.T * scale) @ v`.
- Think: how would the online-softmax merge formula be used when several GPUs each compute one segment of the KV?

## Further reading

- Dao et al., *FlashAttention*, NeurIPS 2022; Dao, *FlashAttention-2*, 2023; Shah et al., *FlashAttention-3*, 2024.
- Dao et al., *Flash-Decoding for long-context inference* (PyTorch blog), 2023.
- Milakov & Gimelshein, *Online normalizer calculation for softmax*, 2018.
- Textbook `vllm-series/01-request-lifecycle/03-flashattention.md`.
