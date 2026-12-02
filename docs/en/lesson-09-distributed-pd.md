# Lesson 9 — Distributed Inference and PD Disaggregation

> English | [中文](../zh/lesson-09-distributed-pd.md)

| Item | Details |
|---|---|
| Length | About 60 minutes |
| Prerequisites | Lesson 1 (Roofline), Lesson 4 (KV blocks), Lesson 5 (scheduling), Lesson 6 (MoE) |

## Learning objectives

1. Say what TP, PP, DP and EP each split, and their memory and communication costs.
2. Explain why Megatron-style tensor parallelism needs two all-reduces per layer, and estimate the traffic for our model.
3. Decide how to lay out parallelism on our GPU server (8 × RTX 5090, PCIe interconnect).
4. Explain how prefill and decode interfere when mixed, and what PD disaggregation solves.
5. Compare DistServe, Splitwise and Mooncake, and estimate the cost of KV transfer.
6. Understand goodput and judge at what scale PD disaggregation is worth it.

## Class plan

| Time | Content |
|---|---|
| 0–8 min | Overview of the four ways to split |
| 8–25 min | Tensor parallelism: Megatron splitting, communication cost, the effect of PCIe |
| 25–32 min | Pipeline, data and expert parallelism; choosing a layout |
| 32–50 min | PD disaggregation: interference, goodput, three designs, KV transfer |
| 50–60 min | Implementation in vLLM; when it's worth it; recap |

---

## 1. Four ways to split

| Parallelism | What is split | Communication per layer | Main purpose | Main cost |
|---|---|---|---|---|
| **TP** (tensor) | Each matrix split by rows or columns over n GPUs | 2 all-reduces | Model doesn't fit on one GPU; lower per-request latency | Frequent communication, very sensitive to interconnect bandwidth and latency |
| **PP** (pipeline) | Layers split into n stages | One activation transfer between stages | Doesn't fit on one machine; scale across machines | Pipeline bubbles; per-request latency doesn't drop |
| **DP** (data) | Nothing split; n full copies | None | Not enough throughput | Every copy needs full memory |
| **EP** (expert) | Different experts on different GPUs | 2 all-to-alls per MoE layer | Large MoE doesn't fit | All-to-all traffic, load imbalance |

## 2. Tensor parallelism

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:1909.08053](https://arxiv.org/abs/1909.08053).*

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:1909.08053](https://arxiv.org/abs/1909.08053).*

*Figure 9-1. Megatron-style tensor parallelism on two GPUs. Top: the MLP's first matrix A is split by columns (A₁, A₂) so each GPU applies GeLU independently; the second matrix B is split by rows (B₁, B₂), and the two partial results are summed by one all-reduce at g. Bottom: attention is split by heads, each GPU computes some heads, the output projection is split by rows, and again there is an all-reduce at g. f and g are a conjugate pair of communication ops (in the forward pass, f is identity and g is all-reduce). Source: Shoeybi et al., Megatron-LM, 2019 (arXiv:1909.08053).*

So TP needs two all-reduces per layer: one after attention's output, one after the MLP's output.

### 2.1 Memory

- TP = n: about W/n weights per GPU. KV is split by KV heads, about 1/n per GPU.
- **If TP exceeds the number of KV heads, KV heads must be replicated.** Our model has 8 KV heads, so TP can go up to 8 without replication. MLA has only one latent "head", so under TP every GPU stores the full KV; **DCP** (decode context parallel) instead splits KV along the sequence, each GPU storing one segment, and merges attention results with Lesson 3's online-softmax formulas.

### 2.2 Communication (our model, hidden = 4096)

Each all-reduce moves tokens-this-step × 4096 × 2 bytes:

- **Decode, batch 8**: 64 KiB each — tiny, so **latency dominates**. 2 per layer × 36 layers = 72 all-reduces per step. At a fixed 10–30 µs each, that adds about 0.7–2 ms per step — significant against a step of about 10 ms.
- **Prefill, 2,048 tokens**: 16 MiB each, so **bandwidth dominates**.

**The interconnect matters**: data-center GPUs use NVLink, with hundreds of GB/s to TB/s per GPU; the RTX 5090 has no NVLink, so GPUs talk over PCIe only (about 64 GB/s per direction for PCIe 5.0 x16), and peer-to-peer support between GeForce cards also depends on the platform and driver. On our GPU server, TP communication therefore costs far more than on an NVLink machine.

## 3. Pipeline, data and expert parallelism

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2403.02310](https://arxiv.org/abs/2403.02310).*

*Figure 9-2. Two-way pipeline parallelism (GPU0 holds the first half of the layers, GPU1 the second). Top: with Orca-style scheduling, batches with different prefill lengths, or interference between prefill and decode, leave GPUs idle (grey "bubbles"). Bottom: Sarathi-Serve makes the tokens per step more uniform, minimizing bubbles. Source: Agrawal et al., Sarathi-Serve, OSDI 2024 (arXiv:2403.02310).*

- **PP**: a single request still passes through every layer in order, so **PP does not lower per-request latency**; it raises throughput only when several batches are in the pipeline at once. Communication happens only at stage boundaries and is small.
- **DP**: copies the whole model; no communication; throughput scales linearly. Often the best deal when the model fits.
- **EP** (MoE): tokens on all GPUs are sent by all-to-all to the GPUs holding their experts, then sent back. Large MoE serving (e.g. DeepSeek-V3) often uses "DP for attention + EP for experts": each GPU handles different requests' attention with no communication, which also avoids MLA's KV replication. In vLLM: `--data-parallel-size`, `--enable-expert-parallel`, `enable_eplb`.

### 3.1 Rules of thumb for choosing a layout

1. **Fits on one GPU** (with enough KV): prefer DP (multiple replicas). Our 8B model is in this case.
2. **Doesn't fit on one GPU but fits on one machine**: TP within the machine (first choice with NVLink); on PCIe machines also consider PP.
3. **Doesn't fit on one machine**: TP within machines + PP across machines, or DP + EP for MoE.
4. **Latency-sensitive**: TP lowers per-request latency (each GPU reads fewer weights); PP doesn't.

## 4. PD disaggregation: separate the two bottlenecks

### 4.1 Problems when they share a GPU

![Prefill-decode interference](../figures/l8-distserve-interference.png)

*Figure 9-3. x-axis: batch size; y-axis: step latency. Orange is a decode-only batch; blue is a decode batch with one prefill added. With the prefill, each decode step is clearly slower ("decoding slowdown"), and the prefill itself is slower than when run alone ("prefill slowdown"). Source: Zhong et al., DistServe, OSDI 2024 (arXiv:2401.09670), CC BY-SA 4.0.*

- **Interference**: a long prefill entering the batch lengthens that step, spiking the per-token time of every decode in the batch; conversely, limiting prefill per step to protect decode worsens time to first token.
- **Coupled resources**: both phases must use the same parallelism and the same GPUs. Prefill may want larger TP (shorter time to first token); decode may want larger batches and DP (higher throughput).
- **Hard to meet both SLOs**: businesses usually require both time to first token (e.g. < 1 s) and time per token (e.g. < 50 ms).

### 4.2 Goodput

```text
goodput = requests meeting both TTFT ≤ T₁ and TPOT ≤ T₂ ÷ time ÷ number of GPUs
```

It counts only **requests that meet the targets**. A system can have high throughput while many requests time out, giving low goodput.

![Goodput comparison](../figures/l8-distserve-teaser.png)

*Figure 9-4. x-axis: request rate; top: P90 time to first token; bottom: P90 time per token; dashed lines are the SLOs. The existing system (blue) can no longer meet both SLOs at 1.6 requests/s; a prefill-only instance (orange) holds up to 5.6 requests/s and a decode-only instance (green) up to 10. Split and configured separately, each GPU delivers more goodput. Source: Zhong et al., 2024 (arXiv:2401.09670), CC BY-SA 4.0.*

### 4.3 Three representative designs

![DistServe architecture](../figures/l8-distserve-arch.png)

*Figure 9-5. DistServe: a controller sends requests to prefill instances; the computed KV cache is transferred to decode instances that continue generating. Each kind of instance chooses its own parallelism and count. Source: as above, CC BY-SA 4.0.*

**DistServe** (OSDI 2024): targets goodput, choosing parallelism and instance counts separately for prefill and decode.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2311.18677](https://arxiv.org/abs/2311.18677).*

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2311.18677](https://arxiv.org/abs/2311.18677).*

*Figure 9-6. Top: a request's prompt processing (the first forward pass) and token generation (every later pass reads the KV cache). Bottom: Splitwise's cluster design; a cluster-level scheduler divides machines into a prompt pool, a token pool and a mixed pool, with KV transferred between pools over InfiniBand. Source: Patel et al., Splitwise, ISCA 2024 (arXiv:2311.18677), CC BY-NC-SA 4.0.*

**Splitwise** (ISCA 2024): runs the two phases on **different hardware generations** — prefill on compute-strong new GPUs, decode on GPUs with better bandwidth per dollar.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2407.00079](https://arxiv.org/abs/2407.00079).*

*Figure 9-7. Mooncake: KV-cache-centric; prefill and decode pools share a distributed KV pool made of GPU memory, CPU memory and SSD, moving KV between nodes over RDMA; a global scheduler considers cache hits, load and SLOs together. Source: Qin et al., Mooncake, FAST 2025 (arXiv:2407.00079).*

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2407.00079](https://arxiv.org/abs/2407.00079).*

*Figure 9-8. The flow of one request in Mooncake: (1) reuse prefix KV on the prefill node; (2) incremental prefill; (3) transfer KV to the decode node (streamed layer by layer, overlapping compute); (4) decode. Source: as above.*

### 4.4 The cost: KV transfer

KV computed by the prefill instance must be sent to the decode instance. For our model: 1,500 tokens × 144 KiB ≈ 211 MiB per request.

| Link | Bandwidth (approx.) | Transfer time (approx.) |
|---|---|---|
| In-machine NVLink (data-center GPUs) | Hundreds of GB/s | Under 1 ms |
| In-machine PCIe 5.0 x16 | About 50 GB/s | About 4 ms |
| Cross-machine RDMA 400 Gb/s | About 50 GB/s | About 4 ms |
| Cross-machine 100 Gb/s | About 12.5 GB/s | About 17 ms |
| Cross-machine 25 Gb/s TCP | About 3 GB/s | About 70 ms |

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2311.18677](https://arxiv.org/abs/2311.18677).*

*Figure 9-9. Layer-wise transfer: prefill sends the KV of finished layers while still computing, so the decode side only waits for a small final piece (Δ cache). Source: Patel et al., 2024 (arXiv:2311.18677), CC BY-NC-SA 4.0.*

Compared with our average prefill of 0.15 s, the transfer cost on fast links is acceptable; on slow networks it noticeably adds to time to first token. KV quantization and layer-wise streaming both reduce it; GQA/MLA models have smaller KV and suit disaggregation better.

## 5. Implementation in vLLM

vLLM supports PD disaggregation through the **KV connector** abstraction: prefill instances (`kv_producer`), decode instances (`kv_consumer`), or one instance in both roles (`kv_both`). Implementations in 0.32 include `nixl`, `mooncake`, `lmcache` and others:

```bash
vllm serve <model> --kv-transfer-config '{"kv_connector": "NixlConnector", "kv_role": "kv_both"}'
```

A router is also needed in front: first send the request to a prefill instance (which generates 1 token and keeps the KV), then forward it to a decode instance to continue. Production setups often use orchestration frameworks such as llm-d or Dynamo. Parameters change quickly between versions; follow the docs of your version.

## 6. When it's worth it

- **Worth it**: high request volume, long inputs (RAG, long documents, multimodal), strict SLOs on both time to first token and time per token, fast interconnect, and enough instances to tune the ratio of the two kinds independently.
- **Not worth it**: one or a few GPUs, low load, no fast network. Chunked prefill already balances things well enough.

**Our deployment**: one GPU, low concurrency, no queueing — no need for PD disaggregation or TP. To scale our 8B model, first add DP replicas on other GPUs, with a prefix-aware load balancer in front (Lesson 10).

## Recap

- TP splits matrices (2 all-reduces per layer), PP splits layers (bubbles, no latency gain), DP copies (no communication), EP splits experts (all-to-all).
- TP can't exceed the number of KV heads without replicating KV; MLA uses DCP to split along the sequence.
- The RTX 5090 has no NVLink, so TP communication is expensive; models that fit on one GPU should prefer DP.
- Prefill and decode interfere; PD disaggregation optimizes goodput, not necessarily throughput.
- KV transfer volume = tokens × KV per token; layer-wise transfer can overlap with compute.

## Exercises

- Question bank 68–71.
- Compute: with TP = 2 and a decode batch of 16, what is the total all-reduce volume per step? If each all-reduce over PCIe has a fixed latency of 20 µs, how much time is added per step?
- Hands-on (optional): on free GPUs of our server, use a model that fits on one GPU and compare TP=1, DP=2 (two independent instances), TP=2 and PP=2 at concurrency 1, 8 and 32, measuring time to first token, time per token and throughput. Check free memory and cap process memory first.

## Further reading

- Shoeybi et al., *Megatron-LM*, 2019; Huang et al., *GPipe*, 2019.
- Zhong et al., *DistServe*, OSDI 2024; Patel et al., *Splitwise*, ISCA 2024; Qin et al., *Mooncake*, FAST 2025.
- vLLM docs: Distributed Inference and Serving, Data Parallel Deployment, Expert Parallel Deployment, Disaggregated Prefilling.
- Textbook `vllm-series/04-distributed-inference.md`, `05-pd-disaggregation.md`.
