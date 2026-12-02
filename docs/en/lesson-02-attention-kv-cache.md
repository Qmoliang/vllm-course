# Lesson 2 — Attention and the KV Cache

> English | [中文](../zh/lesson-02-attention-kv-cache.md)

| Item | Details |
|---|---|
| Length | About 60 minutes |
| Prerequisites | Lesson 1 (arithmetic intensity, prefill vs decode) |

## Learning objectives

1. Write down the matrix shapes of one attention layer and explain how prefill and decode differ in shape.
2. Explain why the KV cache works and what it stores.
3. Compute the KV size per token from `config.json` and match it to the 55,568 tokens in the startup log.
4. Compare MHA, GQA, MQA and MLA, and what each trades for a smaller KV.
5. State the key property of RoPE and its effect on prefix caching; understand Qwen3-VL's M-RoPE.
6. Know how vLLM manages caches for variants such as sliding-window and linear attention.

## Class plan

| Time | Content |
|---|---|
| 0–12 min | One attention layer: formula, shapes, causal mask |
| 12–25 min | KV cache: why it works, how big it is |
| 25–38 min | MHA / GQA / MQA / MLA |
| 38–50 min | Position encoding: RoPE, M-RoPE, QK-Norm |
| 50–60 min | Attention variants; parameter accounting; recap |

---

## 1. What one attention layer does

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).*

*Figure 2-1. Scaled dot-product attention: multiply Q and K, scale, (optionally) mask, softmax, then multiply by V. Source: Vaswani et al., Attention Is All You Need, 2017 (arXiv:1706.03762).*

For each position i, the model computes a query qᵢ, key kᵢ and value vᵢ. In matrix form (one request, one head, sequence length n, head dimension d = 128):

```text
Q = X·W_q   [n, d]      K = X·W_k   [n, d]      V = X·W_v   [n, d]
S = Q·Kᵀ / √d           [n, n]      ← attention scores
S[i, j] = −∞  (j > i)               ← causal mask: position i cannot see later tokens
P = softmax(S, per row)  [n, n]
O = P·V                  [n, d]
```

Key points:

- **Causal mask**: position i of a generative model may only look at the first i tokens.
- **Scaling by 1/√d**: about 0.088 for d = 128. Without it, the variance of dot products grows with d and softmax approaches "pick only one", shrinking gradients.
- **Prefill and decode have different shapes**: in prefill, n queries are processed together and Q·Kᵀ is an [n, d] × [d, n] matrix multiply — compute-heavy. In decode there is only 1 new query, giving a [1, d] × [d, n] matrix-vector product: each K element read is used for one multiply-add — bandwidth-bound. This is Lesson 1's main idea, seen inside attention.

## 2. The KV cache: what is actually stored

To generate token t, the model needs k and v for every earlier position. Because of the causal mask, **the k and v of past tokens depend only on tokens that are already fixed, so they never change**. So we store each layer's k and v and read them in the next step instead of recomputing. That is the KV cache.

- It stores **intermediate tensors** — not answers, not weights.
- It turns each decode step from "recompute the whole sequence" into "compute only the new token", at the cost of memory, and the KV read per step grows with sequence length.

### 2.1 How much per token

```text
KV bytes per token = 2 (K and V) × layers × KV heads × head dim × bytes per element
```

Our Qwen3-VL-8B (from `config.json`): 36 layers, 32 query heads, 8 KV heads, head dim 128, BF16.

```text
2 × 36 × 8 × 128 × 2 = 147,456 bytes = 144 KiB / token
```

![How big the KV cache is](../figures/ours-kv-size.png)

*Figure 2-2. Our service: 144 KiB per token; 7.63 GiB of KV memory holds 55,568 tokens. The right side compares KV per token under different attention structures. Slide text is in Chinese.*

Startup log: `Available KV cache memory: 7.63 GiB`, `GPU KV cache size: 55,568 tokens`. 7.63 GiB ÷ 144 KiB ≈ 55,560, matching the log.

**A common misconception**: will lowering `--max-model-len` from 16,384 to 4,096 fit more requests? No. Total KV is set by memory; `max-model-len` only caps the length of a single request. The log's "maximum concurrency 3.39x" turning into "13.57x" is just a different divisor.

### 2.2 How much KV a decode step reads

A 1,500-token request reads 1,500 × 144 KiB ≈ 211 MiB of KV per decode step, far less than 16.5 GiB of weights. So in our workload, decode time goes into reading weights. With very long contexts (say 100k tokens) it flips: KV reads exceed the weights and attention becomes the bottleneck. That is why long-context models widely use GQA, MLA and KV quantization.

### 2.3 Vision tokens enter the KV cache too

The vision encoder turns an image into vision tokens; once inside the language model they produce KV just like text tokens. One of our images is 1,038 tokens, about 146 MiB of KV. vLLM also has an **encoder cache** and a **multimodal cache**: when the same image appears again, vision encoding can be skipped.

## 3. Less KV: MHA, GQA, MQA, MLA

![MHA, GQA, MQA](../figures/l2-gqa.png)

*Figure 2-3. Multi-head attention (one K/V pair per query head), grouped-query attention (several query heads share one K/V pair), multi-query attention (all query heads share one). Source: Ainslie et al., GQA, EMNLP 2023 (arXiv:2305.13245), CC BY 4.0.*

| Scheme | KV heads | KV per token if our model used it | Example models |
|---|---|---|---|
| MHA | = 32 query heads | 576 KiB | Early Llama |
| GQA | 8 (one per 4 query heads) | **144 KiB (actual)** | Llama 3, Qwen3 |
| MQA | 1 | 18 KiB | PaLM and others |
| MLA | Stores a compressed latent instead of per-head K/V | See below | DeepSeek-V2/V3 |

The direct reason GQA saves bandwidth in decode: the kernel reads one K/V block and uses it for 4 query heads. Published experiments show GQA quality is close to MHA on most tasks, and an MHA model can be converted to GQA with a little continued training. Note: **the number of KV heads is fixed at training time and cannot be changed at inference.**

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434).*

*Figure 2-4. MHA, GQA, MQA and MLA. MLA compresses K and V into a low-dimensional latent vector that is cached (shaded, right) and projected back when used. Source: DeepSeek-AI, DeepSeek-V2, 2024 (arXiv:2405.04434).*

**The idea of MLA**: compress K and V into a latent vector of dimension d_c and cache only that; at inference the up-projection can even be absorbed into the query and output projections. RoPE does not combine with low-rank compression, so a small "decoupled RoPE key" is cached separately. DeepSeek-V3: d_c = 512, RoPE key 64 dims, 61 layers:

```text
per token = (512 + 64) × 61 × 2 bytes ≈ 68.6 KiB (BF16)
```

A 671B-parameter model with less KV per token than our 8B model's 144 KiB. The price is a different attention computation that needs dedicated kernels (vLLM's `v1/attention/backends/mla/`, FlashMLA and others).

## 4. Position encoding: RoPE, M-RoPE and QK-Norm

### 4.1 RoPE

Attention by itself does not know token order; position encoding supplies it. Nearly all modern LLMs use **RoPE (rotary position embedding)**.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864).*

*Figure 2-5. RoPE treats every two dimensions of a query or key as a 2-D vector and rotates it by "position m × frequency θ". Source: Su et al., RoFormer, 2021 (arXiv:2104.09864), CC BY-NC-ND 4.0.*

- The 128 dims of q and k are treated as 64 pairs of 2-D coordinates; pair i at position m is rotated by m·θᵢ, with θᵢ = base^(−2i/d). Our model's base (`rope_theta`) is 5,000,000.
- After rotation, q_m · k_n **depends only on m − n**, the relative position. This is RoPE's key property.
- A larger base makes the low-frequency dimensions rotate more slowly, which helps with long distances.

**Relation to the KV cache**: vLLM caches K **after** rotation. So a cached K is tied to its absolute position: the same text at a different position has a different K and cannot be reused. This is one reason prefix caching can only hit "a prefix identical from token 0" (Lesson 4).

### 4.2 M-RoPE: 2-D positions for image tokens

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2409.12191](https://arxiv.org/abs/2409.12191).*

*Figure 2-6. M-RoPE splits rotary position embedding into temporal, height and width components, so text, images and video share one encoding. Source: Wang et al., Qwen2-VL, 2024 (arXiv:2409.12191).*

Our model's `rope_scaling` is `{"mrope_section": [24, 20, 20], "mrope_interleaved": true}`: the 64 rotary pairs are split into 24 for time, 20 for height and 20 for width, interleaved across the three axes. Text tokens have the same position on all three axes and reduce to ordinary RoPE; image tokens use their (t, h, w) grid coordinates, so the model knows where each vision token sits in the image.

### 4.3 QK-Norm

Before RoPE, Qwen3 applies an RMSNorm to each head's q and k (`q_norm`, `k_norm`), bounding q·k so attention scores don't grow so large that softmax saturates. At inference this adds two tiny normalization ops per layer and has no effect on the KV cache.

In vLLM 0.32, `Qwen3Attention.forward` (`model_executor/models/qwen3.py:156`) runs exactly in this order: QKV projection → split → per-head q/k norm → RoPE → attention layer (write KV, compute attention) → output projection. Lesson 6 reads this code line by line.

## 5. Attention variants

Different models use different attention and need different caches. vLLM 0.32 defines one cache spec for each case in `v1/kv_cache_interface.py`:

| Variant | Idea | Cache needed | vLLM spec class | Example models |
|---|---|---|---|---|
| Full attention | Attend to all history | Grows linearly with length | `FullAttentionSpec` | Qwen3, Llama 3 (our model) |
| Sliding window | Only the last w tokens | At most w tokens | `SlidingWindowSpec` | Mistral 7B, some layers of Gemma 2/3 |
| Chunked local attention | Only tokens in the same chunk | At most one chunk | `ChunkedLocalAttentionSpec` | Some layers of Llama 4 |
| MLA | Cache a compressed latent | Very small per token | `MLAAttentionSpec` | DeepSeek-V2/V3 |
| Linear attention / state space | A fixed-size state replaces KV | Fixed size per request | `MambaSpec` | Mamba, Qwen3-Next |
| Cross attention | Decoder attends to encoder output | Encoder K/V | `CrossAttentionSpec` | Whisper and others |
| Encoder-only (bidirectional) | No causal mask | No cross-step cache | `EncoderOnlyAttentionSpec` | Embedding and classification models |

**Hybrid models** (some layers full attention, others sliding window or linear) have several kinds of cache at once. vLLM groups layers of the same kind into "KV cache groups", each with its own block table.

## 6. Accounting: where an 8B model's parameters are

| Part | Per layer | 36 layers |
|---|---|---|
| Attention (QKV 4096→6144, output 4096→4096) | 41.9 M | 1.51 B |
| MLP (gate, up, down; 4096↔12288) | 151.0 M | 5.44 B |
| Token embedding 151,936 × 4096 | — | 0.62 B |
| Output layer (not tied to the embedding) | — | 0.62 B |
| **Language part total** | | **about 8.19 B** |

16.49 GiB of BF16 weights is about 8.85 B parameters; the remaining ~0.66 B is the vision encoder and projection. **The MLP is two-thirds of the language parameters**, which is why MoE splits the MLP into experts (Lesson 6).

Compute per token per layer (context length c): QKV projection 25.2 M multiply-adds, output projection 16.8 M, MLP 151 M, attention itself about 8,192 × c. At c = 1,500, attention is only about 6% of a layer. In our workload, compute is mostly in the MLP and projections.

## Recap

- The KV cache works because of the causal mask: past K and V never change.
- KV per token = 2 × layers × KV heads × head dim × bytes; ours is 144 KiB.
- Total KV is set by memory; `max-model-len` only caps one request.
- GQA/MQA share KV heads, MLA caches a compressed latent; the number of KV heads is fixed in training.
- Cached K is already rotated by RoPE and tied to its absolute position, so prefix caching can only hit prefixes.
- Different attention variants need different caches, managed by different spec classes in vLLM.

## Exercises

- Question bank 7–20.
- Compute: if our model were MHA (32 KV heads), how many tokens would 7.63 GiB hold? What would maximum concurrency at length 16,384 be?
- Compute: how much KV memory does a 100k-token request take on DeepSeek-V3?

## Further reading

- Vaswani et al., *Attention Is All You Need*, 2017.
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA), 2019.
- Ainslie et al., *GQA*, 2023.
- DeepSeek-AI, *DeepSeek-V2* (MLA), 2024.
- Su et al., *RoFormer*, 2021; Wang et al., *Qwen2-VL* (M-RoPE), 2024.
- Textbook `vllm-series/01-request-lifecycle/02-attention-kv-cache.md`.
