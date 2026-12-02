# vLLM Course Question Bank

> English | [中文](../zh/question-bank.md)

This question bank covers every chapter, for self-testing and review. Each question is marked with a difficulty (★ concept, ★★ understanding and calculation, ★★★ source code and engineering judgment) and its chapter; answers are kept short, and the full derivations are in the corresponding chapters. Chapter numbers (such as 1.2 or Chapter 3) refer to the companion Chinese textbook, which is not in this repository; the lessons in this repository cover the same material.

Numbers about "our service" come from vLLM 0.32.0 + Qwen3-VL-8B (BF16, RTX 5090) on our GPU server.

---

## 1. Overview and Roofline (1.0, 1.1)

**1. ★ What are the two phases of a request? What limits each?**
Prefill (all input tokens processed at once; compute-bound) and decode (1 token per request per step; memory-bandwidth-bound).

**2. ★★ What is arithmetic intensity? Why is decode about 1 FLOP/Byte?**
Arithmetic intensity = compute ÷ memory traffic. In decode, each BF16 weight (2 bytes) takes part in one multiply-add (2 FLOP), so about 1 FLOP/B for a single request, and about b FLOP/B with b requests in the batch.

**3. ★★ What is the theoretical lower bound of one decode token on our service, and how do you compute it?**
Weights 16.49 GiB ÷ memory bandwidth 1,792 GB/s ≈ 9.9 ms; measured about 10.3 ms.

**4. ★ Why do 1,751 input tokens take only 0.15 s, while 167 output tokens take 2.1 s?**
Prefill processes all inputs in one forward pass, reading the weights once; decode reads all the weights again for every token.

**5. ★★ Why does a larger batch raise decode throughput? Where is the ceiling?**
One weight read serves more requests, and arithmetic intensity grows with batch size. The ceiling is reached when compute saturates (the compute-bound region), when KV-cache memory runs out, or at the scheduler limit (`--max-num-seqs`, 24 for us).

**6. ★ What does kernel fusion save?**
Writing intermediate results to GPU memory and reading them back. Compute stays the same.

## 2. Attention and the KV cache (1.2)

**7. ★ What does the KV cache store? Why can it be cached?**
The K and V tensors of every past token in every layer. Under causal attention, past tokens' K and V depend only on tokens already fixed, so later steps never change them.

**8. ★★ Compute our model's KV size per token.**
2 × 36 layers × 8 KV heads × 128 dims × 2 B = 147,456 B = 144 KiB.

**9. ★★ How many tokens fit in 7.63 GiB of KV memory? What is the 3.39x in the log?**
7.63 GiB ÷ 144 KiB ≈ 55,568 tokens. 3.39x = 55,568 ÷ 16,384 (`max-model-len`): 3.39 full-length requests fit at once.

**10. ★★ Does lowering `--max-model-len` fit more requests?**
No. Total KV is set by memory; `max-model-len` only caps one request's length.

**11. ★ How do MHA, GQA and MQA differ? Which is our model?**
The number of KV heads equals the number of query heads, lies between, or equals 1. Our model is GQA: 32 query heads share 8 KV groups, 4 query heads per group.

**12. ★★ How does MLA give the 671B DeepSeek-V3 less KV per token than our 8B model?**
It caches not per-head K/V but a 512-dim compressed latent plus a 64-dim decoupled RoPE key: (512 + 64) × 61 layers × 2 B ≈ 68.6 KiB.

**13. ★★ Why divide by √d in attention?**
The variance of q·k grows with dimension d; without scaling, softmax tends toward one-hot and gradients shrink. For d = 128 the factor is about 0.088.

**14. ★★ What is RoPE's key property? How does it affect prefix caching?**
After rotation, q_m·k_n depends only on m − n. vLLM caches K after rotation, so K is tied to its absolute position: the same text at a different position can't reuse KV, and prefix caching only matches prefixes identical from token 0.

**15. ★★ How does Qwen3-VL's M-RoPE allocate dimensions?**
Each head's 64 rotary pairs are split by `mrope_section = [24, 20, 20]` among time, height and width, interleaved. Text tokens have the same position on all three axes and reduce to ordinary RoPE.

**16. ★★ How many tokens is an 880×1184 image on our service? How do you compute it?**
Patch size 16 with 2×2 merging means each vision token covers 32×32 pixels: 28 × 37 = 1,036, plus 2 start/end markers, 1,038 in total.

**17. ★★★ With a 1,500-token context, what share of a layer's compute is attention?**
About 6%. Per token per layer: QKV 25.2 M, output projection 16.8 M, MLP 151 M multiply-adds; attention about 8,192 × 1,500 ≈ 12.3 M.

**18. ★★ Where are an 8B model's parameters?**
The language part is about 8.19 B: MLP 5.44 B (about two-thirds), attention 1.51 B, token embedding and output layer 0.62 B each; the vision encoder and projection about 0.6 B.

**19. ★★ Why don't linear-attention / Mamba layers need a KV cache? How does vLLM manage their state?**
They compress history into a fixed-size state that is updated each step. vLLM allocates a fixed-size state cache per request with `MambaSpec`.

**20. ★★★ How does vLLM allocate KV for hybrid models (some layers full attention, some sliding window)?**
Layers of the same kind form a KV cache group (`KVCacheGroupSpec`), each with its own cache spec and block table; the sliding-window group keeps blocks only for tokens inside the window.

## 3. FlashAttention (1.3)

**21. ★ Does FlashAttention reduce compute?**
No; FLOPs are essentially unchanged and the result is exact. It reduces reads and writes of the N×N intermediate matrix in GPU memory.

**22. ★★ How is online softmax computed block by block?**
Read K and V block by block, keeping each row's running maximum m and denominator ℓ; when a new block arrives, rescale the previously accumulated denominator and output by exp(m_old − m_new), and divide by ℓ at the end.

**23. ★ Which FA version does our 5090 run, and why?**
FA2. The 5090 is SM120 (consumer Blackwell); FA3 targets Hopper (SM90) and FA4 targets data-center Blackwell (SM100).

**24. ★★ Why does decode still need Flash-Decoding (split-KV)?**
Decode has only 1 query, so parallelizing over queries can't fill the GPU; splitting along the KV length lets many thread blocks work in parallel, and their partial results are merged at the end.

## 4. PagedAttention and prefix caching (1.4, 1.5)

**25. ★ Which operating-system mechanism does PagedAttention borrow? What problem does it solve?**
Virtual-memory paging. KV is allocated in fixed-size blocks, so no contiguous memory has to be reserved for each request's maximum length, eliminating most fragmentation.

**26. ★★ How big is one KV block on our service? How many blocks are there?**
16 tokens × 144 KiB = 2.25 MiB; 55,568 ÷ 16 = 3,473 blocks.

**27. ★★★ For a request with block table `[7, 3, 12]`, which slot does position 37's K/V go to?**
37 // 16 = 2 → physical block 12; 37 % 16 = 5; slot = 12 × 16 + 5 = 197.

**28. ★★ How does prefix caching decide two requests share a prefix? Why only prefixes?**
Each full block gets a chained hash of "parent block hash + this block's tokens". The hash covers all preceding text, so a difference anywhere makes every later block differ.

**29. ★★ When the same request was sent a second time, 1,376 of 1,392 tokens hit. Why not all?**
The last token has to be recomputed to produce the logits for the next token, so the last block isn't fully reused.

**30. ★★ After a prefix-cache hit, is temperature=0 output guaranteed identical to the first run?**
No. After a hit the computation path (batch shape, kernel reduction order) differs, floating-point results differ slightly, and greedy choices can change. In our measurement one word differed.

**31. ★ How can applications raise the prefix-cache hit rate?**
Put fixed content (system prompt, schema, instructions) first and variable content (images, user input) after; don't put timestamps or random IDs at the start.

**32. ★★ How does RadixAttention differ from vLLM's prefix caching?**
RadixAttention (SGLang) organizes cached prefixes in a radix tree and matches by token sequence; vLLM uses a hash table of chained block hashes. Same goal, different data structures.

## 5. Scheduling (1.6)

**33. ★ How do continuous batching and static batching differ?**
Static batching waits for the whole batch to finish before taking new requests; continuous batching lets requests join and leave at every iteration.

**34. ★★ Does the vLLM V1 scheduler still separate prefill batches and decode batches?**
No. Each step it hands out a token budget (2,048 for us) as "how many tokens each request computes this step", and prefill and decode can share a step.

**35. ★★ When does chunked prefill happen?**
When a request's remaining prompt tokens exceed the remaining budget of the step, it is split across several steps. A single prompt longer than 2,048 tokens is always chunked.

**36. ★★ What does the scheduler do when KV blocks run out?**
It preempts the lowest-priority running request and frees its blocks; the preempted request returns to the waiting queue and is prefilled again later (prefix blocks not yet evicted can still hit the cache).

**37. ★★★ One step has two decoding requests A and B and a new 1,392-token request. What does the GPU input look like?**
Flattened to 1,394 tokens; `query_start_loc = [0, 1, 2, 1394]`; `seqused_k` holds each request's total KV length. Linear layers compute everything at once; attention separates requests using the metadata.

## 6. MoE (1.7)

**38. ★ What do MoE's "three sizes" determine?**
Total parameters determine memory; active parameters determine compute per token; the union of experts chosen in a step determines how many weights decode reads.

**39. ★★ Why does an MoE model's read advantage shrink at large batch sizes?**
The larger the batch, the closer the union of selected experts gets to all experts, so the weights read per step approach the total parameters.

**40. ★★ Is our model MoE?**
No, Qwen3-VL-8B is a dense model.

## 7. Execution: backends, CUDA Graph, torch.compile (1.8)

**41. ★ What problem does CUDA Graph solve?**
Each decode step does very little compute, so the CPU cost of launching hundreds of kernels is significant; recording them into a graph and replaying it once removes the per-kernel launches.

**42. ★★ Why does PIECEWISE mode keep attention outside the graph?**
Attention's input shapes (each request's KV length, block tables) change every step and are hard to record; the other layers are recorded for fixed batch sizes.

**43. ★★★ How does vLLM make `torch.compile` break the graph at attention?**
The attention layer calls `torch.ops.vllm.unified_attention_with_output`, registered as a custom PyTorch op; the compiler treats it as an opaque node and splits the graph there.

## 8. Nano-vLLM and source code (1.9, 1.11)

**44. ★★ How does Nano-vLLM's scheduling mainly differ from vLLM's?**
Each Nano-vLLM step is either all prefill or all decode; vLLM V1 mixes them with a unified token budget. Nano-vLLM uses blocks of 256; vLLM defaults to 16.

**45. ★★ Which two main processes does a vLLM service run? Why separate them?**
The API Server (HTTP, templates, tokenization, detokenization) and EngineCore (scheduling, KV management, GPU execution), talking over ZeroMQ. Separation keeps CPU work from blocking GPU scheduling (Python's GIL).

**46. ★★★ Why does `EngineCore.step` call `execute_model` and `sample_tokens` separately?**
While the GPU runs the forward pass, the CPU computes the structured-output grammar mask in parallel; the mask is applied just before sampling.

**47. ★★★ Who uses `slot_mapping` and who uses `block_table`?**
`slot_mapping` is for the KV-writing kernel (`reshape_and_cache_flash`), one slot per new token; `block_table` is for the attention kernel, which reads the full KV history block by block.

**48. ★★★ What is the KV cache tensor's shape in the FlashAttention backend?**
Per layer `[num_blocks, num_kv_heads, block_size, 2 * head_size]`, with K and V concatenated on the last dimension. For our model, one block of one layer = 8 × 16 × 256 × 2 B = 64 KiB.

**49. ★★★ How would you single-step debug the scheduler locally?**
Use the offline `vllm.LLM` API with `VLLM_ENABLE_V1_MULTIPROCESSING=0` so EngineCore runs in the caller's process, then put a breakpoint in `Scheduler.schedule`.

**50. ★★ What does Qwen3-VL's DeepStack do?**
It projects the vision encoder's layer 8, 16 and 24 features and adds them to the hidden states at the vision-token positions of the language model's first three layers.

## 9. Quantization (Chapter 2)

**51. ★ What are scale and granularity?**
The scale is the factor between real values and quantized values; granularity is how many elements share one scale (per-tensor, per-channel, per-group, microscaling blocks and so on).

**52. ★★ Quantizing `[0.12, -0.53, 0.98, 0.07, -1.40, 0.33, 0.61, -0.05]` to symmetric INT4: what is the scale, and what is the maximum error?**
s = 1.40 / 7 = 0.20; rounding error is at most s/2 = 0.10 (actual maximum 0.08).

**53. ★★ Why does one outlier ruin quantization of its group?**
The scale is set by the largest absolute value. An outlier makes the scale large, so the other small values divided by the scale all round to 0.

**54. ★★ How does SmoothQuant handle activation outliers?**
It divides activations by sⱼ per channel and multiplies weights by sⱼ (mathematically equivalent), moving the difficulty from activations to weights; the scaling can be folded into the previous layer.

**55. ★★ What are the core ideas of GPTQ and AWQ?**
GPTQ: quantize column by column and use the inverse Hessian to push each column's error onto unquantized columns. AWQ: find the roughly 1% of salient channels with large activations and protect them by scaling before quantization.

**56. ★★ Can W4A16 use 4-bit Tensor Cores? What does it save?**
No; activations are 16-bit and compute runs in 16-bit. It saves memory reads of the weights, which helps bandwidth-bound decode.

**57. ★★ How do MXFP4 and NVFP4 differ?**
Both use E2M1 elements. MXFP4 shares one E8M0 (power-of-two) scale per 32 elements; NVFP4 shares one FP8 E4M3 scale per 16 elements plus a per-tensor FP32 scale, and is usually more accurate.

**58. ★★ Why is FP8 friendlier to activations than INT8?**
Floating-point grids have the same number of points in every power-of-two interval, so relative error doesn't depend on magnitude (at most about 6% for E4M3); INT8's uniform grid gives small values large relative errors.

**59. ★★ How many bits is our Ollama Q4_K_M model really? Which parts aren't 4-bit?**
About 5.6 bits per parameter on average; file 6.14 GB. The output layer and some layers' V and down projections are Q6_K; the vision encoder stays mostly F16; normalization layers are F32.

**60. ★★ What do "K" and "M" mean in Q4_K_M?**
K: k-quant's two-level scales (256-element super-blocks with 32-element sub-blocks whose scales and minimums are 6-bit). M: medium mixed precision, with more bits for sensitive tensors.

**61. ★★ Going from BF16 to FP8 weights, roughly what becomes our decode lower bound?**
Reads roughly halve, so the bound drops from 9.9 ms to about 5.5 ms (the vision encoder, embeddings etc. may stay BF16, so not exactly half). An estimate to be measured.

**62. ★★ What do FP8 KV cache and FP8 weights each improve?**
FP8 weights cut the bytes of weights read per step, speeding up decode; FP8 KV cuts KV memory and reads, raising concurrency capacity and long-context performance.

**63. ★★★ How does quantization plug into linear layers in vLLM?**
`QuantizationConfig.get_quant_method` returns a quantization-method object for each layer (e.g. `Fp8LinearMethod`) that handles `create_weights`, `process_weights_after_loading` and `apply`; the linear layer calls `quant_method.apply` in its forward pass. Model code doesn't change.

**64. ★★ How do you evaluate quantization's effect on our business?**
Same engine, same configuration, on an evaluation set of human-checked product images: compare JSON validity, agreement with human labels and agreement with BF16 output; also measure TTFT, TPOT and throughput with `vllm bench serve`. Set a quality floor first, then pick the fastest scheme that meets it.

## 10. Speculative decoding, distributed inference, PD disaggregation, operations, edge (Chapters 3–7)

**65. ★ Why doesn't speculative decoding change the output distribution?**
The target model verifies drafts by rejection sampling: accept with probability min(1, p/q), and on rejection resample from the corrected distribution (p − q)⁺; this mathematically guarantees the target model's distribution.

**66. ★★ With acceptance rate α and draft length k, how many tokens are advanced per step on average?**
(1 − α^(k+1)) / (1 − α).

**67. ★★ Why does speculative decoding gain less at high concurrency?**
At high concurrency decode is already close to compute-bound, so the extra compute of verifying several drafts is no longer "free".

**68. ★ What do TP, PP, DP and EP each split?**
TP splits each layer's matrices; PP splits layers into stages; DP copies the whole model to share requests; EP puts MoE experts on different GPUs.

**69. ★★ What limits TP on our 5090s?**
No NVLink: GPUs talk over PCIe, so TP's per-layer all-reduces cost more than on data-center GPUs; when an 8B model fits on one GPU, DP (multiple replicas) is usually the better deal.

**70. ★★ What problem does PD disaggregation solve, and at what cost?**
Prefill and decode interfere (long prefills interrupt decode and raise TPOT); separated, they can scale independently and meet TTFT and TPOT SLOs separately. The cost: KV must be transferred between instances, and the system is more complex.

**71. ★ How does goodput differ from throughput?**
Goodput counts only requests that meet the SLO (for example TTFT P90 < 1 s and TPOT P90 < 50 ms).

**73. ★★ Which metrics should drive autoscaling?**
Queueing (`vllm:num_requests_waiting`) and latency percentiles (TTFT, TPOT), not GPU utilization, which reads high even when bandwidth-bound decode is waiting on memory.

**74. ★ Why does edge inference commonly use 4-bit quantization?**
Edge devices have little memory and low bandwidth (Apple chips, for example, 70–800 GB/s), and decode speed is set directly by weight size.
