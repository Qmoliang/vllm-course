# Lesson 7 — Quantization: Halve the Bits, Pay What?

> English | [中文](../zh/lesson-07-quantization.md)

| Item | Details |
|---|---|
| Length | About 60 minutes |
| Prerequisites | Lesson 1 (decode is bandwidth-bound), Lesson 6 (linear layers and MoE) |

## Learning objectives

1. Explain scale, granularity, symmetric vs asymmetric, and static vs dynamic quantization.
2. Quantize a group of numbers to INT4 by hand, and explain why one outlier ruins the precision of its whole group.
3. Explain why LLM activations are hard to quantize, and how SmoothQuant, GPTQ and AWQ each deal with it.
4. Compare the formats and scales of FP8, MXFP4 and NVFP4.
5. Dissect the Ollama Q4_K_M model we already use: which tensors have how many bits.
6. Know how quantization plugs into vLLM's code, and how to evaluate a quantization scheme on business data.

## Class plan

| Time | Content |
|---|---|
| 0–5 min | Why quantize: decode's read volume |
| 5–18 min | Basics: scale, granularity, a hand-worked example |
| 18–35 min | Outliers and three classic methods |
| 35–45 min | Low-bit floating-point formats |
| 45–55 min | Our Q4_K_M; implementation in vLLM; choosing and evaluating |
| 55–60 min | Recap |

---

## 1. Why quantize

Lesson 1 showed that a decode step on our service is spent almost entirely reading 16.5 GiB of BF16 weights (9.9 ms bound, 10.3 ms measured). With 8-bit weights, reads halve; with 4-bit, they halve again.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2402.16363](https://arxiv.org/abs/2402.16363).*

*Figure 7-1. On the same hardware, INT8 has a higher compute peak than FP16 (a higher roof), and with smaller weights the same computation reads fewer bytes, moving arithmetic intensity to the right. Bandwidth-bound decode benefits directly. Source: Yuan et al., 2024 (arXiv:2402.16363).*

| Scheme | Weight memory (approx.) | KV memory available (est.) | Decode bound (est.) |
|---|---|---|---|
| Current BF16 | 16.5 GiB | 7.63 GiB → 55,568 tokens | 9.9 ms |
| W8A8-FP8 | About 9 GiB (vision encoder, embeddings etc. may stay BF16) | About 15 GiB | About 5.5 ms |
| W4A16 (AWQ/GPTQ) | About 5–6 GiB | About 18 GiB | About 3.5 ms |

These are estimates: real speedups are usually below these ratios, and at large batch sizes 4-bit can lose its advantage to dequantization overhead.

## 2. Basics: scale and granularity

**Linear quantization**: q = round(x / s) (symmetric), reconstructed as x̂ = s · q. s is the **scale**. Asymmetric quantization adds a zero point z. Error comes from two places: rounding error (grid spacing) and clipping error (values outside the representable range).

**Granularity** is how many elements share one scale:

![Quantization granularity](../figures/l5-quant-scheme.png)

*Figure 7-2. (a) Per-tensor: one scale for the whole activation X and one for the whole weight W. (b) Per-token + per-channel: one scale per activation row (per token) and one per weight output channel. Source: Xiao et al., SmoothQuant, ICML 2023 (arXiv:2211.10438), CC BY 4.0.*

| Granularity | Shared by | Used for |
|---|---|---|
| Per-tensor | The whole tensor | Simplest; most sensitive to outliers |
| Per-channel | Each output channel of a weight | Common default for weights |
| Per-token | Each activation row | Dynamic activation quantization |
| Per-group | Every g elements (commonly g = 128) | 4-bit weights (GPTQ/AWQ) |
| Block-wise | 2-D blocks (e.g. 128×128) | DeepSeek-V3's FP8 |
| Microscaling | Every 16 or 32 elements, with the scale itself in a low-bit format | MXFP4, NVFP4 |

**Static vs dynamic**: weight scales are fixed offline; activation scales can be fixed offline with calibration data (static) or computed from actual values at run time (dynamic).

### 2.1 A hand-worked example

A group of 8 weights (per-group, group size 8):

```text
x  = [ 0.12, -0.53,  0.98,  0.07, -1.40,  0.33,  0.61, -0.05]
```

Symmetric INT4 uses [−7, 7], so s = max|x| / 7 = 1.40 / 7 = 0.20:

```text
x/s   = [ 0.60, -2.65,  4.90,  0.35, -7.00,  1.65,  3.05, -0.25]
q     = [ 1,    -3,     5,     0,    -7,     2,     3,     0   ]
x̂     = [ 0.20, -0.60,  1.00,  0.00, -1.40,  0.40,  0.60,  0.00]
error = [ 0.08,  0.07,  0.02,  0.07,  0.00,  0.07,  0.01,  0.05]
```

No error exceeds s/2 = 0.10.

**Add one outlier**: replace −1.40 with 14.0. The scale becomes 2.0, and the other 7 numbers divided by 2.0 all fall within ±0.5 — **all of them round to 0**. One outlier wipes out the information in the rest of its group.

**The same numbers in FP8 E4M3**: floating-point grid points are not uniform; each power-of-two interval has 8 of them. 0.33 lies in [0.25, 0.5), with spacing 0.03125, and quantizes to 0.34375 — about 4% relative error; 0.05 quantizes to 0.05078 — about 1.6%. E4M3's relative error never exceeds 1/16 (about 6%), regardless of magnitude; INT4 has a fixed absolute error, so the smaller the number, the larger its relative error.

## 3. Why activations are hard to quantize

![Distributions of activations and weights](../figures/l5-act-weight-dist.png)

*Figure 7-3. Left to right: original activations (a few channels have huge outliers — hard to quantize); activations after SmoothQuant (easy); original weights (flat — very easy); weights after SmoothQuant (a bit harder, but still fine). Source: Xiao et al., 2023 (arXiv:2211.10438), CC BY 4.0.*

In LLM activations, a few channels show **systematic outliers** 10–100× larger than the others (the LLM.int8() paper observed this is common in models above 6.7B). With a per-tensor scale, the scale has to accommodate the outliers, so all other channels are squeezed onto a handful of grid points. Weights are much flatter. So **weight-only quantization** (W4A16, W8A16) is far easier than **quantizing both weights and activations** (W8A8, W4A4).

## 4. Three classic methods

### 4.1 SmoothQuant (W8A8): move the difficulty from activations to weights

![SmoothQuant intuition](../figures/l5-smooth-intuition.png)

*Figure 7-4. (a) Original: activations have outliers and few effective bits; weights are flat. (b) SmoothQuant "migrates" part of the activation magnitude into the weights, so both are easy to quantize. Source: Xiao et al., 2023 (arXiv:2211.10438), CC BY 4.0.*

![SmoothQuant transformation](../figures/l5-smooth-transform.png)

*Figure 7-5. A numeric example: take s = √(max|X| / max|W|) per channel, divide activations by s and multiply weights by s. The matrix product is unchanged, but the activation maximum drops from 16 to 4. Source: as above, CC BY 4.0.*

The linear layer Y = XW equals Y = (X·diag(s)⁻¹)(diag(s)·W). Per channel, sⱼ = max|Xⱼ|^α / max|Wⱼ|^(1−α) (default α = 0.5). The scaling can be folded into the previous layer offline, with no run-time cost.

### 4.2 GPTQ (W4A16): quantize column by column, push the error to later columns

![GPTQ procedure](../figures/l5-gptq-procedure.png)

*Figure 7-6. GPTQ quantizes the weight matrix block by block, column by column: orange columns are already quantized, purple columns are not yet quantized and are being updated. After each column is quantized, its error is spread over the remaining columns using the inverse Hessian (left, in precomputed Cholesky form). Source: Frantar et al., GPTQ, ICLR 2023 (arXiv:2210.17323), CC BY 4.0.*

The goal is to minimize ‖WX − ŴX‖² for each layer. The Hessian H = 2XXᵀ comes from calibration data. With a Cholesky decomposition and blocked "lazy updates", a model with tens of billions of parameters can be quantized on one GPU in a few hours. It needs a few hundred calibration samples.

### 4.3 AWQ (W4A16): protect a few "salient" channels

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2306.00978](https://arxiv.org/abs/2306.00978).*

*Figure 7-7. (a) Plain round-to-nearest quantization: perplexity 43.2. (b) Find about 1% salient weights by activation magnitude and keep them in FP16: perplexity drops to 13.0, but mixed precision is hardware-unfriendly. (c) AWQ: instead of keeping FP16, multiply the salient channels by a scale factor before quantizing; same result (13.0), with a uniform 4-bit format. Source: Lin et al., AWQ, MLSys 2024 (arXiv:2306.00978).*

The scale factors are found by grid search on calibration data, with no backpropagation; AWQ depends less on the calibration distribution than GPTQ.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2306.00978](https://arxiv.org/abs/2306.00978).*

*Figure 7-8. (a) The generation stage (decode) is much slower than the context stage (prefill); (b) the generation stage is bandwidth-bound, with arithmetic intensity around 1; (c) weight reads far exceed activation reads. So weight-only quantization (W4A16) substantially speeds up decode. Source: Lin et al., 2024 (arXiv:2306.00978).*

**Why can't W4A16 use 4-bit Tensor Cores?** Activations are 16-bit, so the matrix multiply runs in 16-bit. The kernel dequantizes 4-bit weights to 16-bit in registers, then computes. What it saves is **memory reads**, not compute — exactly decode's bottleneck.

## 5. Low-bit floating-point formats

| Format | Element bits | Range / grid | Scale | Hardware |
|---|---|---|---|---|
| FP8 E4M3 | 8 (4 exponent, 3 mantissa) | Max ±448 | Typically per-tensor, per-channel, per-token or block, FP32 scale | Ada, Hopper, Blackwell |
| FP8 E5M2 | 8 (5 exponent, 2 mantissa) | Max ±57,344, lower precision | Same | Same |
| MXFP4 | 4 (E2M1) | 0, 0.5, 1, 1.5, 2, 3, 4, 6 and negatives | One E8M0 (power-of-two) scale per 32 elements | Blackwell |
| NVFP4 | 4 (E2M1) | Same | One FP8 E4M3 scale per 16 elements, plus a per-tensor FP32 scale | Blackwell |

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2310.10537](https://arxiv.org/abs/2310.10537).*

*Figure 7-9. Microscaling (MX) formats: k elements P₁…P_k share one scale X. Source: Rouhani et al., Microscaling Data Formats for Deep Learning, 2023 (arXiv:2310.10537).*

NVFP4 uses smaller blocks and finer scales (E4M3 can represent non-powers of two), so it usually loses less accuracy than MXFP4. The reason for two levels of scale: an E4M3 scale tops out at 448, so a per-tensor FP32 scale is needed to cover the whole tensor's range.

The RTX 5090 (SM120) has FP8 Tensor Cores; whether vLLM's FP4 kernels support SM120 depends on the version you actually run. NVFP4 results on data-center Blackwell can only be quoted from public data.

## 6. Dissecting the 4-bit model we already use

The pipeline's vision questions are served by `qwen3-vl:8b-instruct` (GGUF Q4_K_M) on Ollama. Parsing the model file's header on the GPU server (metadata only) gives the format of every tensor:

| Format | Tensors | Parameters | Which tensors |
|---|---|---|---|
| Q4_K | 219 | 6.60 B | Q, K, O projections; gate, up; token embedding; V and down projections in about half the layers |
| Q6_K | 35 | 1.60 B | Output layer; V projection in layers 0–6 and every 3rd layer after; down projection in layers 0–3, 30–35 and every 3rd layer in between |
| F16 | 145 | 0.54 B | Most vision-encoder weights |
| Q8_0 / Q5_0 | 27 | 0.04 B | Vision-encoder V projections |
| F32 | 432 | 0.001 B | Normalization layers |
| **Total** | | **8.767 B** | About **5.6 bits per parameter** on average; file 6.14 GB |

- **"K" means k-quant's two-level scales**: Q4_K groups 256 weights into a super-block split into 8 sub-blocks of 32; each sub-block has a 6-bit scale and a 6-bit minimum (asymmetric), and the super-block has FP16 overall scales. That averages 4.5 bits per weight. Q6_K averages 6.5625 bits. Same idea as MXFP4/NVFP4: small blocks plus low-bit scales.
- **"M" means mixed precision**: the tensors most sensitive to error (output layer, some V and down projections, concentrated in the first and last layers) get 6 bits; the rest get 4.
- **The vision encoder is barely quantized**: only 6% of parameters, but critical for image understanding.

| | vLLM | Ollama |
|---|---|---|
| Weights | BF16, 16.49 GiB | GGUF Q4_K_M, 6.14 GB |
| Weights read per decode token | About 16.5 GiB | About 5.7 GiB |

**Different answers from the two deployments can't all be blamed on quantization**: image preprocessing, chat template and default sampling parameters (this Ollama model defaults to `temperature 1`, `top_k 20`, `top_p 0.95`, which callers can override) may all differ. To measure quantization alone, compare within the same engine. Also, vLLM 0.32.0's list of quantization methods has no GGUF entry; to compare 4-bit models in vLLM, use AWQ, GPTQ or compressed-tensors models.

## 7. How quantization plugs into vLLM

Using FP8 as the example (`model_executor/layers/quantization/`):

1. At load time, `quantization_config` or `--quantization` is read, giving `Fp8Config`.
2. Each linear layer calls `get_quant_method` when constructed and gets an `Fp8LinearMethod`; layers outside the quantization scope get `UnquantizedLinearMethod`.
3. `create_weights` registers FP8 weights and scales; `process_weights_after_loading` converts formats (with online quantization, BF16 → FP8 plus scale computation).
4. In the forward pass, the linear layer calls `self.quant_method.apply(self, x, bias)`, which picks the kernel.
5. MoE layers use `Fp8MoEMethod`; KV-cache quantization comes from `Fp8KVCacheMethod`, which supplies `k_scale` and `v_scale` that end up in Lesson 6's `reshape_and_cache_flash`.

Switching quantization schemes needs no model-code changes; only the "quantization method" object behind each linear layer changes.

Common entry points: `--quantization fp8` (online quantization, no prepared model needed); offline-quantized models (produced with LLM Compressor, AutoAWQ/GPTQModel or ModelOpt); `--kv-cache-dtype fp8_e4m3` and similar (KV quantization).

## 8. Choosing and evaluating

**Rules of thumb (confirm by measurement)**:

- GPU supports FP8 and you want safety: try W8A8-FP8 first.
- Small batches, clear bandwidth bottleneck, tight memory: try W4A16 (AWQ or GPTQ with Marlin kernels).
- Long contexts, high concurrency, KV is the bottleneck: try an FP8 KV cache.
- Data-center Blackwell, maximum throughput: consider NVFP4, with stricter quality evaluation.

**Evaluation procedure**:

1. Fix variables: same model, same vLLM version, same GPU, same configuration, same prompt set.
2. Quality: build an evaluation set from business data (for example 200 product images checked by people) and record JSON-schema validity, agreement with human labels, and agreement with BF16 outputs. Unchanged perplexity does not mean unchanged business quality.
3. Performance: use `vllm bench serve` at concurrency 1, 4 and 16 to measure time to first token, time per token and throughput.
4. Decide: set a quality floor first (e.g. agreement drops by no more than 1 percentage point), then pick the fastest scheme that meets it.

## Recap

- Quantization = scale × low-bit integers (or low-bit floats); finer granularity means less error but more scale overhead.
- One outlier ruins its group's precision; activations have systematic outliers, so weight-only quantization is easier.
- SmoothQuant moves activation difficulty to weights; GPTQ compensates error column by column; AWQ protects salient channels by scaling.
- W4A16 saves reads, not compute — exactly decode's bottleneck.
- MXFP4: 32 elements + E8M0 scale; NVFP4: 16 elements + E4M3 scale + FP32 tensor scale.
- Our Q4_K_M averages 5.6 bits: 6-bit for sensitive tensors, vision encoder basically unquantized.
- Evaluate on business data, comparing within the same engine.

## Exercises

- Question bank 51–64.
- Compute: with W8A8-FP8 weights, how many more tokens fit in the KV cache? What is the maximum concurrency at length 16,384?
- Hands-on (optional): start a test instance on a free GPU, load the same model with `--quantization fp8`, and compare JSON field agreement and per-token time with the BF16 instance on 50 product images. Check free memory and cap the process's memory first.

## Further reading

- Dettmers et al., *LLM.int8()*, 2022; Xiao et al., *SmoothQuant*, 2023; Frantar et al., *GPTQ*, 2023; Lin et al., *AWQ*, 2024.
- Micikevicius et al., *FP8 Formats for Deep Learning*, 2022; OCP, *Microscaling Formats (MX) Specification v1.0*, 2023.
- llama.cpp: k-quant implementation and the GGUF specification.
- Textbook `vllm-series/02-quantization.md`.
