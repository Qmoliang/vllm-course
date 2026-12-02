# LLM Inference Engineering: A vLLM Course

> English | [中文](../zh/README.md)

The course has 10 lessons, each designed for about one hour, with text and figures: the instructor teaches from it, and learners read it before and after class. Every lesson has learning objectives, a class plan, the main text, a recap and exercises; the exercises point to question numbers in the [question bank](question-bank.md).

## Who it is for

Colleagues who use large language models and want to know *why* they are fast or slow — mainly developers (people who use coding tools such as Codex every day). You don't need to have read inference-engine code, but you should know what a GPU, a matrix multiplication and an HTTP service are.

## Two threads through the whole course

1. **One main idea**: prefill is limited by compute, decode is limited by memory bandwidth. Almost every technique later in the course is a response to this imbalance (set up in Lesson 1 and used throughout).
2. **One real system**: an internal image-processing service. A business backend puts jobs on a message queue, a worker runs each job as a pipeline, and Qwen3-VL-8B answers structured questions about images. That model is served by vLLM 0.32 (BF16) and, in part of the pipeline, by Ollama (GGUF Q4_K_M). Numbers in the course come from this service's logs, `/metrics` and the vLLM source code.

## Course outline

| # | Title | Core question | Main content |
|---|---|---|---|
| [1](lesson-01-request-lifecycle.md) | The life of a request | Where does the time go between sending a request and getting the answer? | Ten stations; our system from message queue to GPU; Roofline and arithmetic intensity; GPU memory hierarchy and kernel fusion |
| [2](lesson-02-attention-kv-cache.md) | Attention and the KV cache | What exactly does the KV cache store, and how big is it? | Matrix shapes of attention; computing KV size; MHA/GQA/MQA/MLA; RoPE and M-RoPE; attention variants |
| [3](lesson-03-flashattention.md) | FlashAttention | Same amount of compute — why several times faster? | IO awareness; tiling and online softmax; a Triton kernel; FA1–FA4 and hardware; Flash-Decoding |
| [4](lesson-04-paged-prefix.md) | PagedAttention and prefix caching | How is GPU memory shared among dozens of requests of different lengths? | Fragmentation; block tables and slots; sharing and copy-on-write; chained-hash prefix caching; RadixAttention |
| [5](lesson-05-scheduling.md) | Scheduling and structured output | How do you batch so short requests don't wait and long prompts don't stall others? | Continuous batching; chunked prefill; the V1 unified token budget; preemption; the real shape of a mixed batch; grammar-constrained decoding |
| [6](lesson-06-execution-source.md) | Execution layer and source walkthrough | How does a scheduling decision become GPU work? | Process structure; station-by-station source map; attention backends; CUDA Graph and torch.compile; MoE; multimodal and vLLM-Omni |
| [7](lesson-07-quantization.md) | Quantization | Halve the bits — what does it cost? | Scales and granularity; outliers; SmoothQuant, GPTQ, AWQ; FP8, MXFP4, NVFP4; dissecting our Q4_K_M model; evaluation |
| [8](lesson-08-speculative-decoding.md) | Speculative decoding | Can one read of the weights confirm several tokens? | Draft and verify; corrected rejection sampling; speedup bound; Medusa, EAGLE, MTP, n-gram; when it slows things down |
| [9](lesson-09-distributed-pd.md) | Distributed inference and PD disaggregation | How do multiple GPUs split the work? Should prefill and decode be separated? | Memory and communication costs of TP/PP/DP/EP; Megatron splitting; PD interference; DistServe, Splitwise, Mooncake; KV transfer |
| [10](lesson-10-production-edge.md) | Production operations and edge inference | From "it runs" to "it's operable", and onto small devices | Containers and K8s; metrics and alerts; autoscaling and prefix-aware routing; capacity planning; security; edge runtimes and reproducible benchmarks |
| [Question bank](question-bank.md) | 83 self-test questions | — | Organized by chapter and difficulty |

**Dependencies**: Lessons 1 and 2 are the foundation and must come first. Lessons 3–6 go progressively deeper into the engine and can be trimmed as needed. Lessons 7–10 are independent of each other and can be taught in any order, except that the EP part of Lesson 9 needs the MoE section of Lesson 6.

**Length**: each lesson is prepared for about 60 minutes, taught by one presenter, with no group activities.

## Structure of each lesson

1. **Basics**: length, prerequisites, matching textbook sections.
2. **Learning objectives**: questions you can answer afterwards.
3. **Class plan**: segments and timing.
4. **Main text**: explanation with figures. Every paper figure names its source, and the caption says what to look at.
5. **Recap**.
6. **Exercises**: question-bank numbers, plus optional hands-on experiments.
7. **Further reading**: primary sources.

"Matching textbook" entries in each lesson, chapter numbers in the question bank (such as 1.2 or Chapter 2), and paths such as `vllm-series/` and `lecture01/` refer to the companion Chinese textbook and the Lecture 1 slide deck, which are not in this repository.

## About the figures

Paper figures come from the source files the authors published on arXiv, converted to PNG without changes. This public edition includes only figures whose licence allows redistribution (CC BY / CC BY-SA); for the others, the text links to the original paper. `ours-*` images are pages from this course's own slide deck; their text is in Chinese. Sources and licences: [figures/CREDITS.md](../figures/CREDITS.md).

## Version baseline

vLLM 0.32.0, PyTorch 2.13.0+cu130, Qwen3-VL-8B-Instruct (BF16), RTX 5090 (SM120, 32 GB, 1,792 GB/s). Source line numbers refer to vLLM 0.32.0; after upgrading, search by function name.
