# Lesson 1 — The Life of a Request

> English | [中文](../zh/lesson-01-request-lifecycle.md)

| Item | Details |
|---|---|
| Length | About 60 minutes |
| Prerequisites | Know what a GPU, matrix multiplication and an HTTP API are |

## Learning objectives

After this lesson you should be able to answer:

1. In a production AI service, which layers does a job pass through between the message queue and the GPU? Which layer is the inference engine's job?
2. What are the ten stations a request passes through in vLLM?
3. Why do 1,751 input tokens take only 0.15 s, while 167 output tokens take 2.1 s?
4. What are arithmetic intensity and the Roofline model? How do you use them to estimate the minimum time of one decode step?
5. What does the GPU memory hierarchy look like? What does kernel fusion save?

## Class plan

| Time | Content |
|---|---|
| 0–8 min | A real system: from the job queue to the GPU |
| 8–20 min | Ten stations: a request's journey through vLLM |
| 20–40 min | The main idea: prefill is compute-bound, decode is bandwidth-bound (Roofline) |
| 40–52 min | GPU memory hierarchy and kernel fusion |
| 52–60 min | Map of the remaining nine lessons; recap |

---

## 1. Start with a real system

Before looking inside the inference engine, look at where it sits in a real service. The running example in this course is an internal image-processing service: a business backend submits jobs, a worker runs each job as a pipeline, image-generation models produce images, and a vision-language model (Qwen3-VL-8B) answers structured questions about images and returns JSON. *(The internal architecture diagram is omitted from the public edition.)*

A job travels like this:

1. The **business backend** puts the job on a **durable message queue** (for example RabbitMQ). A successful job is acknowledged (ack); a failed one is rejected (nack).
2. A **worker** takes the job. It admits only a limited number of jobs at a time and tells callers to retry while busy.
3. The worker runs a **pipeline**. Wherever it needs to "answer a question about an image", it calls the vision-language model.
4. The model is served by **vLLM** (BF16) and, in part of the pipeline, by **Ollama** (GGUF Q4_K_M).

There are three layers of "queueing" in this picture. Later lessons keep coming back to this distinction:

| Layer | Who handles it | What it solves |
|---|---|---|
| Business job queue | A message queue such as RabbitMQ | Persistence, delivery acknowledgement, no lost jobs on restart |
| Job admission | The worker | How many complete jobs run per machine at a time |
| Request scheduling on the GPU | vLLM scheduler / Ollama parallel slots | How requests arriving at the same time are batched and given memory |

**This course is about the third layer**: what happens inside the inference engine after a request arrives.

## 2. Ten stations: a request's journey through vLLM

![Ten stations](../figures/ours-ten-stations.png)

*Figure 1-2. The ten stations of one image-question request in vLLM 0.32 (measured on an 880×1184 product image). Colors mark the three parts: the API Server process, the EngineCore process, and the GPU. Slide text is in Chinese; the table below gives the same content.*

Using one request measured on 2026-11-30:

| # | Station | What happens | This request |
|---|---|---|---|
| 1 | API Server receives | Parses OpenAI-style `messages` and `response_format` | `POST /v1/chat/completions` |
| 2 | Chat template + tokenization | Applies Qwen's chat template and splits text into tokens | 354 text tokens |
| 3 | Image preprocessing | Resizes to a multiple of 32 pixels, cuts 16×16 patches, merges each 2×2 into one token | 28 × 37 = 1,036 vision tokens, plus 2 boundary markers: **1,038** |
| 4 | Structured-output setup | Compiles the JSON Schema into a grammar | `json_schema` |
| 5 | Scheduler admission | Checks token budget, KV memory and concurrency limit | Admitted immediately |
| 6 | Prefix-cache lookup | Checks, 16 tokens per block, whether anything was already computed | First time: miss |
| 7 | **Prefill** | One forward pass over all 1,392 input tokens, writing the KV cache | Time to first token 584 ms |
| 8 | **Decode loop** | Each step generates 1 token per request | 110 tokens, median interval 10.3 ms |
| 9 | Sampling with constraints | Masks illegal tokens by the grammar, then samples | temperature = 0 |
| 10 | Finish and release | Stops on a stop condition and frees the KV memory | `finish_reason = stop` |

Two things to remember now:

- **Images are expensive**: one image is 1,038 tokens, three times the text instruction. Vision tokens enter the KV cache just like text tokens (Lesson 2).
- **The second time is 10× faster**: sending the same request again drops time to first token from 584 ms to 55 ms, because 1,376 of the 1,392 input tokens hit the prefix cache (Lesson 4). Decode time barely changes (1.12 s vs 1.10 s), because decode has nothing to do with prefix caching.

## 3. The main idea: prefill is compute-bound, decode is bandwidth-bound

### 3.1 A counter-intuitive number

Cumulative `/metrics` of our service (10,527 requests):

| Metric | Average |
|---|---|
| Input tokens | 1,751 |
| Output tokens | 167 |
| Prefill time | 0.152 s |
| Decode time | 2.10 s |

![Where the time goes](../figures/ours-time-split.png)

*Figure 1-3. Input tokens are 10× the output, yet take only 7% of the time. Per token, prefill is about 140× faster than decode. Slide text is in Chinese.*

Prefill handles over a thousand tokens at once; decode produces one token per step. Why is the latter so much slower? Because the two are limited by different hardware resources.

### 3.2 Arithmetic intensity

**Arithmetic intensity** = compute ÷ memory traffic, in FLOP/Byte.

Take a linear layer y = W·x with BF16 weights (2 bytes each):

- **Decode**: each request has only 1 new token per step. One weight read (2 bytes) is used for one multiply-add (2 FLOP) with that single token. Intensity ≈ **1 FLOP/Byte**. With B requests in the batch, intensity ≈ B FLOP/Byte.
- **Prefill**: each weight read is multiplied with N tokens. With N = 1,392, intensity ≈ **1,392 FLOP/Byte**.

### 3.3 The Roofline model

The **Roofline** model answers "is this operation limited by compute or by bandwidth?" in one picture: the x-axis is arithmetic intensity, the y-axis is achievable throughput.

- Below the **ridge point** (peak compute ÷ memory bandwidth), performance = intensity × bandwidth: bandwidth-bound, the sloped line.
- Above the ridge point, performance = peak compute: compute-bound, the flat roof.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2402.16363](https://arxiv.org/abs/2402.16363).*

*Figure 1-4. The basic shape of the Roofline model (A6000 example): the red region on the left is memory-bound, the green region on the right is compute-bound, and the ridge point is around 200 OPs/Byte. Source: Yuan et al., LLM Inference Unveiled, 2024 (arXiv:2402.16363).*

Place prefill and decode on this picture:

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2403.02310](https://arxiv.org/abs/2403.02310).*

*Figure 1-5. Arithmetic intensity grows with the number of tokens processed in one step. Decode (red dot, few tokens) sits in the memory-bound region; prefill (blue dot, many tokens) sits in the compute-bound region. Source: Agrawal et al., Sarathi-Serve, OSDI 2024 (arXiv:2403.02310).*

Each operator of a real model can be placed on the Roofline too:

![Roofline of Llama 7B operators](../figures/l1-medusa-roofline-a100.png)

*Figure 1-6. Roofline of Llama 7B operators on an A100. The points at the lower left are the matrix multiplications during decode ("ar"), with intensity around 1; as batch size (bs) or sequence length grows, they move up and to the right. Source: Cai et al., Medusa, ICML 2024 (arXiv:2401.10774), CC BY 4.0.*

### 3.4 Checking with our numbers

Each decode step must read all the weights from GPU memory at least once:

- Weights: 16.49 GiB ≈ 17.7 GB (BF16)
- RTX 5090 memory bandwidth: 1,792 GB/s
- Lower bound: 17.7 ÷ 1,792 ≈ **9.9 ms**

The measured median decode interval for a single request is **10.3 ms**, almost exactly at the bound. In other words, **a decode step is spent almost entirely reading weights**; the compute units mostly sit waiting for data.

![Our Roofline](../figures/ours-roofline.png)

*Figure 1-7. Our service: theoretical lower bound 9.9 ms, measured 10.3 ms. Slide text is in Chinese.*

### 3.5 This idea explains everything that follows

| Technique | Problem it responds to | Lesson |
|---|---|---|
| Continuous batching | Let more requests share one weight read — raise decode batch size B | 5 |
| PagedAttention | Waste no KV memory, so a larger B fits | 4 |
| Prefix caching | Don't prefill a repeated prefix again | 4 |
| FlashAttention | Attention itself reads and writes less memory | 3 |
| CUDA Graph | Decode steps are so short that CPU kernel-launch overhead matters | 6 |
| Quantization | Fewer bytes per parameter directly cut decode reads | 7 |
| Speculative decoding | One weight read verifies several tokens — trade idle compute for bandwidth | 8 |
| PD disaggregation | Put the two phases, limited by different resources, on different machines | 9 |

## 4. GPU memory hierarchy and kernel fusion

### 4.1 Which level does the data live in

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135).*

*Figure 1-8. Left: the GPU memory hierarchy — higher is faster and smaller (A100: on-chip SRAM about 19 TB/s and 20 MB; HBM 1.5 TB/s and 40 GB; CPU memory 12.8 GB/s). The FlashAttention diagram on the right is covered in Lesson 3. Source: Dao et al., FlashAttention, NeurIPS 2022 (arXiv:2205.14135).*

| Level | Location | Capacity (order of magnitude) | Speed |
|---|---|---|---|
| Registers | Per thread | Hundreds of KB per SM | Fastest |
| Shared memory / L1 (SRAM) | On chip, per SM | About 100–200+ KB per SM | Extremely fast |
| L2 cache | Shared across the chip | Tens of MB | Fast |
| GPU memory (GDDR7 / HBM) | Off chip | 32 GB on RTX 5090; 80–192 GB on data-center cards | 1,792 GB/s on RTX 5090 |

Remember one thing: **on-chip SRAM is more than an order of magnitude faster than GPU memory, but three to four orders of magnitude smaller.** The core trick of high-performance kernels is to bring data into SRAM, use it as many times as possible, and only then write it back.

GPU execution hierarchy: a kernel launches a grid of **thread blocks**; each block runs on one **SM** (streaming multiprocessor); every 32 threads form a **warp** that executes the same instruction together. The RTX 5090 has 170 SMs.

### 4.2 Kernel fusion

A kernel reads data, computes, and writes the result; the next kernel reads that result back. If the intermediate result is only used by the next operation, this round trip is wasted memory traffic.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2402.16363](https://arxiv.org/abs/2402.16363).*

*Figure 1-9. (a) Unfused: the linear layer writes its result to memory and SiLU reads it back. (b) Fused: SiLU is applied on chip to the linear layer's result, with a single write. Source: Yuan et al., 2024 (arXiv:2402.16363).*

Common fusions in vLLM: RMSNorm + residual add, SiLU × multiply (SwiGLU activation), RoPE + KV-cache write, quantization + matrix multiply. `torch.compile` generates many of these automatically (Lesson 6).

**Fusion saves the memory round trip of intermediate results, not compute.** FlashAttention in Lesson 3 works the same way: in essence it fuses the three steps of attention into one kernel.

### 4.3 A fused kernel you can run

A row-wise softmax written in Triton: read the input once, compute the max, exponent, sum and normalization on chip, write the output once. The unfused version reads and writes memory four times.

```python
import triton, triton.language as tl

@triton.jit
def softmax_kernel(out_ptr, in_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)                      # one program instance per row
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(in_ptr + row * n_cols + offs, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                   # subtract the max to avoid overflow
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * n_cols + offs, y, mask=mask)
```

When a row does not fit on chip (for example a very long row in attention), you need Lesson 3's "online softmax".

## 5. Map of the next nine lessons

| Lesson | Question it answers |
|---|---|
| 2 Attention and KV cache | What does the KV cache store, and how big is it? |
| 3 FlashAttention | Same compute — why several times faster? |
| 4 PagedAttention and prefix caching | How is memory shared among dozens of requests of different lengths? |
| 5 Scheduling and structured output | How to batch so short requests don't wait and long prompts don't stall others? |
| 6 Execution and source walkthrough | How does a scheduling decision become GPU work? |
| 7 Quantization | Halve the bits — what does it cost? |
| 8 Speculative decoding | Can one weight read confirm several tokens? |
| 9 Distributed and PD disaggregation | How do multiple GPUs split the work? |
| 10 Production and edge | From "it runs" to "it's operable" |

## Recap

- A production service has three layers of queueing: the job queue, job admission, and scheduling inside the inference engine. This course covers the third.
- A request passes ten stations in vLLM; the two that matter most are prefill and decode.
- Arithmetic intensity decides the limit: prefill has high intensity and is compute-bound; decode has intensity ≈ batch size and is bandwidth-bound.
- Our service's decode step lower bound is weight bytes ÷ bandwidth = 9.9 ms; measured 10.3 ms.
- On-chip SRAM is fast and small; kernel fusion saves the memory round trip of intermediate results.

## Exercises

- Question bank 1–6.
- Hands-on (optional): send the same request twice to a vLLM server you run, and compare time to first token and the change in prefix-cache hits in `/metrics`. Make sure the server is idle first.
- Think: if the weights were 4-bit, what would the decode step lower bound be? (Hint: Lesson 7.)

## Further reading

- Williams, Waterman, Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, CACM 2009.
- Yuan et al., *LLM Inference Unveiled: Survey and Roofline Model Insights*, 2024.
- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, OSDI 2024.
- Textbook `vllm-series/01-request-lifecycle/00-overview.md`, `01-gpu-cuda-basics.md`, `10-text-vs-image-serving.md`; Appendix A.
