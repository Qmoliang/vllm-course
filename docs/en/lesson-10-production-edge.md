# Lesson 10 — Production Operations and Edge Inference

> English | [中文](../zh/lesson-10-production-edge.md)

| Item | Details |
|---|---|
| Length | About 60 minutes |
| Prerequisites | Lesson 1 (Roofline), Lessons 4–5 (prefix caching, scheduling), Lesson 7 (quantization) |

## Learning objectives

1. Assess the operational state of our current vLLM service and name the three most urgent fixes.
2. Write a container launch command fit for production and know the essentials of a Kubernetes deployment.
3. Know which metrics to watch, and why GPU utilization is a poor autoscaling signal.
4. Explain why prefix-aware routing beats round-robin.
5. Do capacity planning with our measured numbers.
6. List a security checklist for inference services.
7. Estimate decode speed on edge devices from "weight bytes ÷ bandwidth", choose a runtime, and design a reproducible benchmark.

## Class plan

| Time | Content |
|---|---|
| 0–8 min | Current state |
| 8–20 min | Containers and Kubernetes |
| 20–32 min | Metrics; autoscaling and load balancing |
| 32–42 min | Capacity planning; security checklist |
| 42–57 min | Edge inference: principles, runtimes, benchmarking |
| 57–60 min | Course summary |

---

## 1. Auditing a first deployment

A first vLLM deployment, started by hand from a shell script, often looks like this:

| Item | Common state | Assessment |
|---|---|---|
| Startup | `exec vllm serve ...` in a shell script | Works; no process supervisor, so it won't restart after a crash |
| Listen address | `--host 0.0.0.0` | Open on every network interface |
| Authentication | No `--api-key` | **Any machine that can reach the port can call it** |
| Offline operation | `HF_HUB_OFFLINE=1`, model in a local directory | Good |
| Version pinning | Dedicated venv, pinned vLLM version | Good |
| Monitoring | `/metrics` available, not connected to Prometheus | Data exists, but no dashboards or alerts |
| Logs | Written wherever the shell redirected them | Needs a defined location and rotation |

**The three most urgent fixes**: ① add authentication (`--api-key`, or listen only on an internal address behind a gateway); ② supervise the process with systemd or a container restart policy, and define where logs go; ③ connect `/metrics` to Prometheus with alerts on queue length, P99 time to first token and `finished_reason=length`.

## 2. Containers and Kubernetes

### 2.1 Containers

The official image `vllm/vllm-openai:<version>` starts the OpenAI-compatible server, with the same arguments as `vllm serve`.

```bash
docker run --gpus '"device=0"' --ipc=host -p <host-port>:8000 \
  -v /path/to/models:/models:ro \
  -v vllm-cache:/root/.cache/vllm \
  -e HF_HUB_OFFLINE=1 \
  vllm/vllm-openai:v0.32.0 \
  --model /models/Qwen3-VL-8B-Instruct --served-model-name Qwen/Qwen3-VL-8B-Instruct \
  --max-model-len 16384 --gpu-memory-utilization 0.85 --api-key "$VLLM_API_KEY"
```

Key points:

- **Pin the version tag**; don't use `latest`. The image's CUDA version must be compatible with the host driver. (Check the actual tag spelling on Docker Hub.)
- **Shared memory**: multiple processes rely on `/dev/shm`; add `--ipc=host` or a large enough `--shm-size`.
- **Persist the compile cache**: mount `~/.cache/vllm` as a volume. Our first compile took 24 s; with the cache it takes 0.5 s (Lesson 6).

### 2.2 Kubernetes

- **Resources**: `nvidia.com/gpu: 1` (requires the NVIDIA device plugin or GPU Operator); mount `/dev/shm` as `emptyDir: {medium: Memory}`.
- **Probes**: `/health` returns success only once the engine is ready, so it suits liveness and readiness probes; checking only that the port is open is not enough. Give the startup probe enough time: our service takes about 47 seconds from start to ready, and large models can take minutes.
- **Model storage**: a PVC or pre-warmed local node disk, so pods don't download the model each time they start.
- **Rolling updates**: remove old pods only after new ones are ready; set a graceful termination period so in-flight requests finish.
- **Ecosystem tools**: vLLM production-stack, llm-d, KServe and others. At small scale a Deployment + Service is enough.

## 3. Observability and autoscaling

### 3.1 Which metrics to watch

`/metrics` is in Prometheus format. Actual metric names in 0.32:

| Metric | Meaning | Alert idea |
|---|---|---|
| `vllm:num_requests_running` / `num_requests_waiting` | Running / queued requests | Queue persistently > 0: not enough capacity |
| `vllm:kv_cache_usage_perc` | KV block usage | Persistently > 90%: preemption likely |
| `vllm:num_preemptions_total` | Preemptions | Growing: not enough KV |
| `vllm:time_to_first_token_seconds` | Time-to-first-token histogram | P99 above SLO |
| `vllm:inter_token_latency_seconds` | Inter-token latency histogram | P99 above SLO |
| `vllm:request_prefill_time_seconds` / `request_decode_time_seconds` | Time per phase | Which phase is the bottleneck |
| `vllm:prefix_cache_queries_total` / `prefix_cache_hits_total` | Prefix cache | Sudden drop in hit rate: prompt structure changed |
| `vllm:request_success_total{finished_reason=...}` | Count by finish reason | More `length`: outputs being truncated (17 so far on ours) |
| `vllm:prompt_tokens_total` / `generation_tokens_total` | Token counts | Cost accounting |

Add GPU-level metrics (DCGM exporter: memory, power, temperature) and business-level metrics (JSON parse failure rate, human review rate). Only with all three layers can you tell which layer a problem is in.

### 3.2 Autoscaling

- **GPU utilization is a poor signal**: when decode is bandwidth-bound, utilization still reads high while the GPU actually waits on memory (Lesson 1). Better signals are queue length, KV usage, or P99 time to first token and time per token.
- **Cold start**: a new replica takes tens of seconds to minutes to become ready. Bursts need headroom and queue limits; latency-sensitive services usually keep at least 1 replica.

### 3.3 Load balancing: prefix-aware routing

Round-robin scatters requests with the same prefix across replicas, lowering prefix-cache hit rates (Lesson 4). **Prefix-aware / KV-aware routing** (consistent hashing on the prefix, or consulting each replica's cache and queue state) raises hit rates markedly. The difference from session affinity: affinity only helps one user's multi-turn chat; prefix-aware routing lets different users who share a system prompt hit the same replica's cache.

## 4. Capacity planning with our numbers

Known (measured): average 1,751 input and 167 output tokens; single-request end-to-end about 2.3 s; KV capacity 55,568 tokens; `max_num_seqs` 24.

1. **Concurrency ceiling per replica**: KV allows ≈ 55,568 ÷ (1,751 + 167) ≈ 29; capped by `max_num_seqs` → 24.
2. **Throughput ceiling per replica (rough)**: at concurrency 24 each decode step gets a little longer; assume 15 ms per step (needs measuring), so 167 tokens take about 2.5 s, plus prefill and queueing, about 3 s per request → about 24 ÷ 3 ≈ 8 requests/s.
3. **Replica count**: a peak of 20 requests/s → at least 3 replicas; with 30% headroom → 4.
4. **Verify**: load-test with `vllm bench serve` using the real length distribution to find the highest request rate that meets the SLO.

Step 2 is an estimate and may be far off; load tests decide. The value of this method is that you know where every number came from, so when test results arrive you can see which estimate was wrong.

## 5. Security checklist

- Set `--api-key`, or listen only on an internal address with a gateway doing authentication in front.
- Never expose an inference port directly to the internet; in production use a reverse proxy (TLS, authentication, rate limiting, audit logs).
- For multiple tenants, isolate prefix caches with `cache_salt`, so nobody can infer another tenant's prompt from time to first token.
- `--trust-remote-code` runs Python code from the model repository; enable it only for trusted sources.
- Scrub request logs: prompts may contain business data or personal information.
- Set concurrency limits, request timeouts and a cap on `max_tokens` for external APIs.

## 6. Edge inference: the constraints change, the principles don't

When a model runs on an industrial PC, a Jetson, a laptop or a phone, memory is small, bandwidth is low, and power and cooling are limited. Lesson 1's conclusion holds **even more strongly**: single-user decode is almost entirely limited by memory bandwidth.

```text
lower bound per token ≈ model weight bytes ÷ memory bandwidth
```

| Device (public specs) | Memory bandwidth (approx.) | Bound for a 4-bit 8B model (about 4.5 GB) |
|---|---|---|
| RTX 5090 (reference) | 1,792 GB/s | About 2.5 ms/token |
| Jetson AGX Orin 64GB | 204.8 GB/s | About 22 ms/token |
| Apple M series (base to Ultra) | About 70–800 GB/s | About 6–65 ms/token |
| Flagship phone (LPDDR5X) | About 60–80 GB/s | About 60–75 ms/token |

The first rule of edge inference: **cut the bytes read per token**. Means: smaller models, lower-bit quantization (Lesson 7), and speculative decoding (Lesson 8; with a single user at batch size 1, there is the most idle compute and the biggest gain).

### 6.1 Common runtimes

| Runtime | Characteristics | Typical hardware |
|---|---|---|
| llama.cpp (GGUF) | C/C++, mixed CPU/GPU, many k-quant formats | Almost every platform |
| Ollama | Local serving wrapper around llama.cpp, with model management | Desktops, servers (our pipeline's vision questions use it) |
| MLC-LLM | Compiled with TVM | Phones, browsers (WebGPU) |
| ExecuTorch | PyTorch's official on-device runtime | Phones, embedded |
| ONNX Runtime (GenAI) | Cross-platform | Windows, mobile |
| TensorRT-LLM | NVIDIA-optimized | Jetson and other NVIDIA devices |
| OpenVINO | Intel CPU/GPU/NPU | Intel platforms |
| MLX / Core ML | Apple silicon | Mac, iPhone |

Serving a pipeline's vision questions from Ollama with GGUF Q4_K_M (about 5.6 bits per parameter, Lesson 7, Section 6) is already an "edge-style" deployment. Its contrast with vLLM sums up this course: Ollama is simple and quantization saves memory, which suits low concurrency; vLLM's continuous batching, paged KV and prefix caching only show their advantage when many requests arrive at the same time.

### 6.2 Edge optimizations

- **Quantization**: Q4_K_M, Q5_K_M and so on; phone NPUs commonly use INT8/INT4. The same name "Q4" means different quality in different runtimes; evaluate each.
- **Model choice**: in the 1B–8B range, "a smaller model with more bits" often beats "a larger model with very few bits".
- **Context and KV**: cap context length; quantize KV (e.g. llama.cpp's q8_0 KV).
- **Heterogeneous execution**: some layers on GPU/NPU, the rest on CPU (llama.cpp's `-ngl`); count the cost of cross-device copies.
- **Thermals**: devices throttle during sustained generation; the first minute is often faster than steady state.

### 6.3 A reproducible benchmark procedure

1. **Pin versions**: model file hash, quantization format, runtime version, build options, driver or firmware version.
2. **Pin hardware state**: power mode (e.g. Jetson's `nvpmodel`), clocks, on battery or mains, ambient temperature.
3. **Pin the workload**: one set of prompts (short and long inputs), fixed output length (e.g. force 128 tokens), fixed thread count and batch size.
4. **Warm-up and steady state**: discard the first few runs; run continuously for at least a few minutes and report initial and steady-state values separately.
5. **Measure**: time to first token, decode tokens/s, peak memory, energy per token, temperature.
6. **Repeat and summarize**: at least 5 runs per configuration; report the median and the spread.
7. **Quality**: compare with the server baseline on the same set of business samples.

## 7. Course summary

Back to Lesson 1's main idea: **prefill is limited by compute, decode by bandwidth.** All ten lessons respond to it:

| Technique | How it responds | Lesson |
|---|---|---|
| KV cache, GQA, MLA | Decode doesn't recompute history, and history gets smaller | 2 |
| FlashAttention | Attention reads and writes less memory | 3 |
| PagedAttention, prefix caching | No wasted memory; nothing computed twice | 4 |
| Continuous batching, chunked prefill | More requests share one weight read; idle compute does prefill | 5 |
| CUDA Graph, torch.compile | Short steps aren't held back by the CPU | 6 |
| Quantization | Read fewer bytes each time | 7 |
| Speculative decoding | One weight read confirms several tokens | 8 |
| Parallelism and PD disaggregation | GPUs share the work; the two bottlenecks are handled separately | 9 |
| Operations and edge | Applying all of the above correctly under real constraints | 10 |

## Recap

- A first deployment's three most urgent needs: authentication, process supervision and logs, monitoring and alerts.
- Use `/health` for readiness probes; persist the compile cache.
- Scale on queue length and latency percentiles, not GPU utilization; balance load with prefix-aware routing.
- Capacity planning: KV concurrency ceiling → per-replica throughput → replica count → load-test verification.
- Edge: per-token bound = weight bytes ÷ bandwidth; estimate first, then choose model and quantization, then benchmark reproducibly.

## Exercises

- Question bank 73–74.
- Compute: with W4A16 quantization, what is the KV concurrency ceiling of one replica?
- Compute: running our Ollama Q4_K_M model (6.14 GB) on a Jetson AGX Orin, what is the decode lower bound?
- Hands-on (optional): add `--api-key` to a test instance, scrape `/metrics` with Prometheus, and plot P99 time to first token and queue length.

## Further reading

- vLLM docs: Deployment (Docker, Kubernetes), Production Metrics, Security.
- vLLM production-stack, llm-d, Kubernetes Gateway API Inference Extension.
- llama.cpp and the GGUF specification; official docs for MLC-LLM, ExecuTorch, TensorRT-LLM, OpenVINO and MLX.
- Textbook `vllm-series/06-production-ops.md`, `07-edge-inference.md`.
