# Lesson 6 — The Execution Layer and a Source Walkthrough

> English | [中文](../zh/lesson-06-execution-source.md)

| Item | Details |
|---|---|
| Length | About 60 minutes |
| Prerequisites | Lessons 1–5 |

## Learning objectives

1. Draw the process structure of a vLLM service and explain why the API Server and EngineCore are separate.
2. Follow the code from the HTTP entry point all the way to the KV write and the FlashAttention call.
3. Read the three things `EngineCore.step` does: schedule, execute, update.
4. Explain what overhead CUDA Graph and `torch.compile` each remove, and why PIECEWISE mode leaves attention outside the graph.
5. State the "three sizes" of MoE and how they affect inference memory, bandwidth and batch size.
6. Understand how Qwen3-VL's vision part joins the language model; distinguish the two meanings of "vLLM runs diffusion models".

## Class plan

| Time | Content |
|---|---|
| 0–8 min | Process structure |
| 8–25 min | Station-by-station source map; `EngineCore.step`; the code of one attention layer |
| 25–37 min | Attention backends, CUDA Graph, torch.compile |
| 37–47 min | MoE |
| 47–57 min | Multimodal: Qwen3-VL's vision part; vLLM-Omni |
| 57–60 min | Nano-vLLM reading map; recap |

---

## 1. Process structure

Our service (single GPU, tensor parallel size 1) runs two main processes, both visible in `ps`:

| Process | Name in `ps` | What it does |
|---|---|---|
| API Server | `vllm serve ...` | HTTP, OpenAI protocol, chat template, image preprocessing, tokenization, detokenization, streaming |
| EngineCore | `VLLM::EngineCore` | Scheduler, KV cache management, driving GPU execution (on one GPU the worker lives in this process) |

The two processes talk over ZeroMQ. They are separate because of Python's GIL: if HTTP handling, tokenization and GPU scheduling shared one process, CPU work would slow the GPU's launch rhythm. Separated, the API Server can tokenize the next request while EngineCore schedules the current step.

## 2. Station-by-station source map

Line numbers are from vLLM 0.32.0 as installed on our GPU server; after an upgrade, search by function name.

| Station | What | File : line | Key function / class |
|---|---|---|---|
| 1 | Receive HTTP | `entrypoints/openai/chat_completion/serving.py:281` | `OpenAIServingChat.create_chat_completion` |
| 2 | Template, image processing, tokenization | `v1/engine/input_processor.py:373` | `InputProcessor.process_inputs` |
| 3 | Hand to the engine, await asynchronously | `v1/engine/async_llm.py:698` | `AsyncLLM.generate` |
| 4 | Send across processes | `v1/engine/core_client.py:1296` | `AsyncMPClient.add_request_async` |
| 5 | Main loop | `v1/engine/core.py:1547` | `EngineCoreProc.run_busy_loop` |
| 6 | One step | `v1/engine/core.py:657` | `EngineCore.step` |
| 7 | Schedule | `v1/core/sched/scheduler.py:591` | `Scheduler.schedule` |
| 8 | Prefix lookup, block allocation | `v1/core/kv_cache_manager.py:264`, `:371` | `get_computed_blocks`, `allocate_slots` |
| 9 | Prepare GPU inputs | `v1/worker/gpu_model_runner.py:1920` | `_prepare_inputs` |
| 10 | Vision encoding | `gpu_model_runner.py:2787` | `_execute_mm_encoder` |
| 11 | Forward pass | `gpu_model_runner.py:3940` | `execute_model` |
| 12 | One attention layer | `model_executor/models/qwen3.py:156` | `Qwen3Attention.forward` |
| 13 | Write KV, call FlashAttention | `v1/attention/backends/flash_attn.py:1177`, `:1452` | `FlashAttentionImpl.forward`, `reshape_and_cache_flash` |
| 14 | Sampling | `v1/sample/sampler.py:73` | `Sampler.forward` |
| 15 | Bookkeeping, free blocks | `v1/core/sched/scheduler.py:2026` | `Scheduler.update_from_output` |
| 16 | Detokenize, build response | `v1/engine/output_processor.py:681` | `OutputProcessor.process_outputs` |

### 2.1 `EngineCore.step`: three things per step

```python
# vllm/v1/engine/core.py:657 (excerpt)
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
...
model_output = future.result()
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)
...
engine_core_outputs = self.scheduler.update_from_output(scheduler_output, model_output)
```

1. **Schedule**: decide how many tokens each request computes this step (Lesson 5).
2. **Execute**: start the forward pass without blocking; while the GPU computes, the CPU computes the structured-output grammar mask; after the forward pass, sample (the mask applies before sampling).
3. **Update**: append new tokens, check stop conditions, free KV blocks of finished requests.

### 2.2 The code of one attention layer

```python
# vllm/model_executor/models/qwen3.py:156
qkv, _ = self.qkv_proj(hidden_states)              # [T, 4096] → [T, 6144]
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
# Add qk-norm (per-head RMSNorm, see Lesson 2)
...
q, k = self.rotary_emb(positions, q, k)            # Qwen3-VL uses M-RoPE
attn_output = self.attn(q, k, v)                   # write KV + FlashAttention
output, _ = self.o_proj(attn_output)
```

- The Q, K and V projections are one matrix multiply (output 32×128 + 2×8×128 = 6,144 dims), saving two kernel launches.
- `self.attn` calls `torch.ops.vllm.unified_attention_with_output`, registered as a custom PyTorch op. `torch.compile` treats it as an opaque node and splits the graph there (Section 3).
- Inside `FlashAttentionImpl.forward`: first `reshape_and_cache_flash` writes this step's K and V into the cache by slot (the slot formula from Lesson 4), then `flash_attn_varlen_func` reads the full K/V history through the block table and computes attention. Its arguments `cu_seqlens_q`, `seqused_k` and `block_table` are exactly the mixed-batch metadata from Lesson 5.

Shape of the KV cache tensor (FlashAttention backend): per layer `[num_blocks, num_kv_heads, block_size, 2 × head_size]`, with K and V concatenated on the last dimension. For our model, one block of one layer = 8 × 16 × 256 × 2 bytes = 64 KiB; 2.25 MiB across 36 layers, matching Lesson 4.

## 3. Keeping the GPU from waiting on the CPU: backends, CUDA Graph, torch.compile

### 3.1 Pluggable attention backends

vLLM abstracts "how attention is computed" into **backends**; the scheduler and model code stay the same, only the attention kernel changes: `FLASH_ATTN` (our service), `FLASHINFER`, `TRITON_ATTN`, `FLEX_ATTENTION`, the MLA backends under `mla/`, and others. The choice is made automatically at startup from the hardware and model; pick one manually only for comparison experiments.

### 3.2 CUDA Graph

A decode step on our service takes about 10 ms. One forward pass launches hundreds of kernels, each costing a few microseconds of CPU launch time — milliseconds in total.

A **CUDA Graph** records a sequence of kernel launches and then replays the whole sequence at once: the CPU makes one call and there are no CPU gaps between kernels. The catch: tensor addresses and shapes are fixed at recording time, so graphs are recorded for several batch sizes, and at run time the batch is padded up to the nearest recorded size.

![CUDA Graph](../figures/ours-cudagraph.png)

*Figure 6-1. Top: kernels launched one by one, with CPU gaps between them. Bottom: the whole sequence replayed. Right: our service's log, `cudagraph_mode: FULL_AND_PIECEWISE`; torch.compile took 24.17 s the first time and 0.50 s from the AOT cache. Slide text is in Chinese.*

| Mode | What is recorded | Used for |
|---|---|---|
| `PIECEWISE` | Split at attention; everything except attention is recorded, attention runs eagerly | Mixed batches (attention metadata changes every step) |
| `FULL` | The whole forward pass, including attention | Uniform decode-only batches |
| `FULL_AND_PIECEWISE` | FULL for decode-only batches, PIECEWISE otherwise | The common default in 0.32 on supporting backends |

**CUDA Graph doesn't make kernels themselves faster**; it removes launch overhead and gaps between kernels. Decode steps have short kernels, so decode benefits more than prefill.

### 3.3 torch.compile

vLLM uses `torch.compile` (Dynamo graph capture + Inductor generating Triton kernels) to fuse elementwise ops automatically (RMSNorm, activations, quantization steps) and to cut the model into recordable pieces for CUDA Graph (the cut points are attention). Compilation is slow, so results are cached: our service's first compile took 24.17 s, and later starts load the cached AOT result in 0.50 s.

`--enforce-eager` turns off CUDA Graph; useful for debugging, but in production it costs decode performance.

## 4. MoE: many parameters, only a few used per token

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2101.03961](https://arxiv.org/abs/2101.03961).*

*Figure 6-2. An MoE layer: the FFN is replaced by several "experts", and a router picks an expert for each token (top-1 here), weighting the output by the gate probability. The two tokens ("More" and "Parameters") go to different experts. Source: Fedus et al., Switch Transformers, JMLR 2022 (arXiv:2101.03961).*

Structure: the router scores each token → the top k experts are chosen → the token passes only through those k experts. Many models also keep **shared experts** that every token passes through.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434).*

*Figure 6-3. DeepSeek-V2: attention is MLA (Lesson 2); the FFN is DeepSeekMoE, made of shared experts and many routed experts. Source: DeepSeek-AI, DeepSeek-V2, 2024 (arXiv:2405.04434).*

| Model (public config) | Total params | Active per token | Routed experts / top-k | Shared experts |
|---|---|---|---|---|
| Mixtral 8x7B | about 47B | about 13B | 8 / 2 | 0 |
| DeepSeek-V3 | 671B | about 37B | 256 / 8 | 1 |
| Qwen3-30B-A3B | about 30B | about 3B | 128 / 8 | 0 |

### 4.1 Three different "sizes"

| Dimension | Set by | MoE behavior |
|---|---|---|
| Memory capacity | Total parameters | All experts must fit; 671B needs multiple GPUs |
| Compute per token | Active parameters | About that of a 37B dense model |
| Weights read per step | The **union** of experts chosen by all tokens in the step | Larger batches select more experts, approaching all of them |

The last row is the key: at batch size 1, each layer reads only k experts; server batches are often tens to hundreds, so nearly every expert is selected, each step reads close to all parameters, and each expert gets only a few tokens. **An expert's arithmetic intensity ≈ the number of tokens routed to it**, so MoE models depend more on large batches.

### 4.2 Engineering issues at inference

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2101.03961](https://arxiv.org/abs/2101.03961).*

*Figure 6-4. Expert capacity: the maximum tokens per expert per batch = capacity factor × tokens ÷ number of experts. With capacity factor 1.0, uneven routing makes tokens overflow and be dropped; 1.5 leaves headroom. This is the training-time approach; inference engines usually don't drop tokens, but imbalance still creates bottlenecks. Source: Fedus et al., 2022 (arXiv:2101.03961).*

- **Load imbalance**: popular experts become bottlenecks. At inference, EPLB (expert-parallel load balancing: replicate hot experts, rearrange placement) helps; in vLLM it's `enable_eplb`.
- **Expert parallelism (EP)**: experts spread over GPUs need two all-to-all exchanges per layer (Lesson 9).
- **Grouped matrix multiply**: experts get different token counts, so grouped GEMMs or sort-by-expert batching are used (vLLM's `fused_moe` kernels).
- **Quantization**: expert weights are most of the parameters and are often quantized to fewer bits (Lesson 7).

Our Qwen3-VL-8B is a dense model; MoE doesn't apply.

## 5. Multimodal: how the vision part joins

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2409.12191](https://arxiv.org/abs/2409.12191).*

*Figure 6-5. Architecture of Qwen's vision-language models: a vision encoder processes images and video at native resolution, and its vision tokens enter the language-model decoder together with text tokens. The figure shows how many tokens images of different sizes become. Source: Wang et al., Qwen2-VL, 2024 (arXiv:2409.12191). Qwen3-VL keeps this structure and adds DeepStack.*

Our Qwen3-VL-8B:

| Parameter (`vision_config`) | Value | Meaning |
|---|---|---|
| `patch_size` | 16 | One patch per 16×16 pixels |
| `spatial_merge_size` | 2 | 2×2 patches merge into 1 token (each token covers 32×32 pixels) |
| `depth` / `hidden_size` | 27 / 1152 | 27-layer vision encoder |
| `deepstack_visual_indexes` | [8, 16, 24] | Features also taken from layers 8, 16 and 24 |

- **The vision encoder runs once per image** (`_execute_mm_encoder`), and its output is spliced into the text embeddings at the image positions. Attention inside the encoder is bidirectional and its K/V are not cached; what enters the KV cache is the K/V the language model computes for those vision tokens.
- **DeepStack**: features from layers 8, 16 and 24 are projected and added to the hidden states at the vision-token positions of the language model's **first three layers** (around `qwen3_vl.py:1879`).
- **M-RoPE**: image tokens encode position with 2-D grid coordinates (Lesson 2).

### 5.1 Two meanings of "vLLM can run diffusion models"

![vLLM-Omni architecture](../figures/l4-omni-arch.png)

*Figure 6-6. vLLM-Omni's architecture: a model is split into a stage graph; each stage has its own engine (the vLLM engine for autoregressive stages, a DiT engine for diffusion stages), and connectors pass data between stages. Source: vLLM-Omni, 2026 (arXiv:2602.02204), CC BY 4.0.*

![Model shapes supported by vLLM-Omni](../figures/l4-omni-model.png)

*Figure 6-7. Three kinds of models vLLM-Omni targets: (a) Thinker-Talker (text + speech), (b) autoregressive + DiT (text to image), (c) autoregressive + a specialized generator. Source: as above, CC BY 4.0.*

1. **vLLM-Omni (a separate project)**: serves image, video and audio generation, for example `vllm serve Qwen/Qwen-Image-Edit-2511 --omni`, which exposes an OpenAI-compatible image-editing API.
2. **`DiffusionScheduler` in core vLLM 0.32**: reading the code confirms it serves **text diffusion language models** (which denoise text in parallel on a fixed-width token "canvas"); it has nothing to do with image generation.

A diffusion model runs a full forward pass over the whole latent image at every step, with no KV cache that grows with generation. So FlashAttention (Lesson 3), `torch.compile` (this lesson) and quantization (Lesson 7) help it; PagedAttention, prefix caching and speculative decoding mostly don't. In our project, all image generation happens in ComfyUI.

## 6. Nano-vLLM: a reading map

Nano-vLLM (MIT license) implements vLLM's core ideas in very little code — a good first read for anyone who wants to get hands-on:

| File | vLLM concept | Difference from vLLM 0.32 |
|---|---|---|
| `engine/scheduler.py` | Scheduling | Each step is either all prefill or all decode |
| `engine/block_manager.py` | Block allocation and prefix caching | Block size 256, chained hashing with xxhash |
| `engine/model_runner.py` | Input prep, execution, CUDA Graph | CUDA Graph recorded for decode only |
| `layers/linear.py` | Tensor parallelism | Column-parallel / row-parallel linear layers |
| `layers/sampler.py` | Sampling | Samples with an exponential race (equivalent to Gumbel-max); requires temperature > 1e-10, so pure greedy isn't supported |

Suggested reading order: `engine/llm_engine.py` → `engine/scheduler.py` → `engine/block_manager.py` → `engine/model_runner.py` → `layers/attention.py`.

## Recap

- Two processes: the API Server does CPU work, EngineCore drives the GPU; they talk over ZeroMQ.
- `EngineCore.step` = schedule → execute (computing the grammar mask in parallel) → sample → update.
- The attention layer writes KV by slot, then reads KV through the block table to compute.
- CUDA Graph removes launch overhead; PIECEWISE keeps the ever-changing attention outside the graph; `torch.compile` handles fusion and its results are cached.
- MoE: memory follows total parameters, compute follows active parameters, reads follow the union of selected experts; it depends on large batches.
- The vision encoder runs once per image; "vLLM runs diffusion" means vLLM-Omni, while core vLLM's `DiffusionScheduler` is for text diffusion models.

## Exercises

- Question bank 38–50.
- Hands-on (optional): load a small model (e.g. Qwen3-0.6B) with the offline `vllm.LLM(...)` API, set `VLLM_ENABLE_V1_MULTIPROCESSING=0`, put breakpoints in `Scheduler.schedule` and `FlashAttentionImpl.forward`, and look at `query_start_loc` and `slot_mapping`.
- Hands-on (optional): start the same model with the default settings and with `--enforce-eager`, and compare per-token decode time for a single request.

## Further reading

- vLLM docs: Architecture Overview, torch.compile integration, CUDA Graphs.
- Fedus et al., *Switch Transformers*, 2022; DeepSeek-AI, *DeepSeek-V2*, *DeepSeek-V3*, 2024.
- Wang et al., *Qwen2-VL*, 2024; the Qwen3-VL technical report.
- *vLLM-Omni*, arXiv:2602.02204.
- Nano-vLLM repository (MIT license).
- Textbook `vllm-series/01-request-lifecycle/07-moe.md` to `11-code-walkthrough.md`.
