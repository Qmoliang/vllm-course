# Lesson 5 — Scheduling and Structured Output

> English | [中文](../zh/lesson-05-scheduling.md)

| Item | Details |
|---|---|
| Length | About 60 minutes |
| Prerequisites | Lesson 1 (batch size and arithmetic intensity), Lesson 4 (KV block allocation) |

## Learning objectives

1. Explain why static batching wastes capacity and how continuous (iteration-level) batching fixes it.
2. Explain why a long prompt makes in-progress requests "stall", and how chunked prefill helps.
3. Describe the "unified token budget" of the vLLM V1 scheduler and why it no longer distinguishes prefill and decode phases.
4. Write down the real GPU-side shape of a mixed batch (flattened tokens, `query_start_loc`).
5. Know how the scheduler preempts when KV runs out.
6. Understand how structured output (JSON Schema constraints) works during decoding, and the difference between `json_object` and `json_schema`.

## Class plan

| Time | Content |
|---|---|
| 0–10 min | Static vs continuous batching |
| 10–25 min | Generation stalls and chunked prefill |
| 25–40 min | V1 unified token budget; shape of a mixed batch; preemption |
| 40–55 min | Structured output: grammar-constrained decoding and measurements |
| 55–60 min | Recap |

---

## 1. From static to continuous batching

Lesson 1 showed that letting more requests share one weight read in decode raises throughput dramatically. The problem: requests arrive at different times and produce outputs of different lengths.

**Static batching**: collect a batch, run it until every request finishes, then take the next batch.

- The longest request decides when the batch ends; short requests finish early and their slots idle.
- New requests wait for the whole batch to finish, so queueing is long.

**Continuous batching** (the **iteration-level scheduling** introduced by Orca, OSDI 2022): the scheduling unit shrinks from "a request" to "one forward pass of the model". After every step:

- finished requests leave immediately and release their resources;
- new requests join immediately and take part in the next step.

Batch membership can change at every step. vLLM has worked this way from the start, and PagedAttention ensures memory can hold a batch that changes constantly.

## 2. A new problem: long prompts stall generating requests

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2403.02310](https://arxiv.org/abs/2403.02310).*

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2403.02310](https://arxiv.org/abs/2403.02310).*

*Figure 5-1. Timelines under two schedulers (A and B are generating; C, D, E, F are new arrivals). Top: Orca puts a new request's entire prefill into the same batch as other requests' decode (hybrid batch). Bottom: early vLLM prioritizes prefill, running a new request's prefill by itself first. In both, a long prefill (the long bars for D and F) holds up A and B; the red text marks "generation stall". Source: Agrawal et al., Sarathi-Serve, OSDI 2024 (arXiv:2403.02310).*

A new request's prefill can be thousands or tens of thousands of tokens. Putting it all into one step makes that step long, slowing every request decoding in the same batch; users see the output "hiccup".

### 2.1 Chunked prefill

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2403.02310](https://arxiv.org/abs/2403.02310).*

*Figure 5-2. Sarathi-Serve cuts long prefills into chunks (D_p0, D_p1, F_p0, F_p1, …), does one chunk per step, and puts it in the same batch as ongoing decodes. Step times become even, with no generation stalls. Source: Agrawal et al., 2024 (arXiv:2403.02310).*

Why does adding a prefill chunk to a decode batch barely add time?

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2403.02310](https://arxiv.org/abs/2403.02310).*

*Figure 5-3. Time of one linear-layer (MLP) forward pass as the number of tokens grows. With few tokens the curve is almost flat: it's bandwidth-bound, reading the weights is a fixed cost, and a few hundred more tokens cost almost nothing; only with many tokens does time grow linearly with compute. Source: Agrawal et al., 2024 (arXiv:2403.02310).*

This is Lesson 1's Roofline again: a decode batch has only a few tokens, sits in the bandwidth-bound region, and leaves compute idle. A prefill chunk uses that idle compute. The cost: time to first token of a long prompt rises a little, since its prefill is spread over several steps.

## 3. vLLM V1: no "prefill phase" in the scheduler

From `vllm/v1/core/sched/scheduler.py` in vLLM 0.32:

```text
# There's no "decoding phase" nor "prefill phase" in the scheduler.
# Each request just has the num_computed_tokens and
# num_tokens_with_spec. ...
# At each step, the scheduler tries to assign tokens to the requests
# so that each request's num_computed_tokens can catch up its
# num_tokens_with_spec. This is general enough to cover
# chunked prefills, prefix caching, speculative decoding, ...
```

Each request has just two numbers: "computed up to which token" and "should be computed up to which token". At every step the scheduler hands out a **token budget** (`max_num_batched_tokens`):

1. **Running requests first**: a decoding request usually needs 1 token (more with speculative decoding); a request with unfinished prefill needs the rest. For each request it calls `allocate_slots` to get new blocks; if that fails, it **preempts** the lowest-priority running request, frees its blocks and retries.
2. **Then, with budget left, admit waiting requests**: first check the prefix cache (hit tokens count as computed and use no budget), then check whether there are enough KV blocks and whether concurrency exceeds `max_num_seqs`.
3. If a request wants more tokens than the remaining budget, it gets only part — that is chunked prefill.

One mechanism covers prefill, decode, chunked prefill, prefix caching and speculative decoding, with no special branch for each.

![Unified token budget](../figures/ours-token-budget.png)

*Figure 5-4. Our service's token budget is 2,048: two decoding requests take 1 token each, and the rest goes to a new request's prefill; when two new requests arrive together, the second is chunked. Slide text is in Chinese.*

### 3.1 Our deployment

| Parameter | Value | Source |
|---|---|---|
| `max_num_seqs` | 24 | Launch command |
| `max_num_batched_tokens` | 2,048 (not set explicitly; in 0.32 the API server defaults to 2,048 on GPUs with less than 70 GiB) | `vllm/engine/arg_utils.py`; startup log `compile_ranges_endpoints: [2048]` |
| `enable_chunked_prefill` | True (default) | Startup log |

A 1,392-token request finishes prefill in one step. When two new requests arrive together (2,784 tokens), the second is chunked. Currently `num_requests_waiting` is 0 and `num_preemptions_total` is 0, and at most 3 requests have ever run at once: load is far below capacity.

### 3.2 The shape of a mixed batch on the GPU

Three requests in one step: A and B are decoding, C is a new 1,392-token request.

| Request | Tokens this step | KV length before | KV length after |
|---|---|---|---|
| A | 1 | 1,500 | 1,501 |
| B | 1 | 1,420 | 1,421 |
| C | 1,392 | 0 | 1,392 |

The GPU sees one **flattened** input: `input_ids` of length 1,394, `query_start_loc = [0, 1, 2, 1394]`, and per-request KV lengths `[1501, 1421, 1392]`. Every linear layer treats the 1,394 tokens as one matrix and computes them at once; only attention has to separate requests, and these metadata tell the kernel where the boundaries are. That is what "prefill and decode in the same step" looks like in code.

**Does mixing change the results?** No. The attention kernel computes each request over its own token range.

### 3.3 Tuning

| Parameter | Larger | Smaller |
|---|---|---|
| `max_num_batched_tokens` | Long prompts finish in one step, lower time to first token; but that step is longer and same-batch decode intervals spike | Smoother token intervals; longer time to first token for long prompts |
| `max_num_seqs` | More requests can generate at once, higher throughput ceiling | Shorter steps, steadier per-request latency |

`max_num_seqs` is only a cap; real concurrency is also limited by KV capacity and the token budget.

### 3.4 Contrast: Nano-vLLM's simplified scheduler

The teaching implementation Nano-vLLM makes each step **either all prefill or all decode**: if the waiting queue has requests it does a prefill step first, and only otherwise a decode step. Easy to read, but when a long prompt arrives, decoding requests pause for a step. Comparing the two shows the value of the unified budget (Lesson 6).

## 4. Structured output: only legal JSON

Our workload needs JSON output. Three approaches:

1. Ask for JSON in the prompt only: models usually comply, but nothing guarantees it.
2. `response_format: {"type": "json_object"}`: guarantees **valid JSON**, not that the fields match a schema.
3. `response_format: {"type": "json_schema", ...}`: compiles the JSON Schema into a grammar and, during decoding, **masks every token that would violate the schema**.

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2312.07104](https://arxiv.org/abs/2312.07104).*

*Figure 5-5. A regular expression (or JSON Schema) is compiled into a finite-state machine; at each decoding step, only tokens that keep the machine moving are allowed (√), and the logits of all others are set to negative infinity (×). Source: Zheng et al., SGLang, NeurIPS 2024 (arXiv:2312.07104).*

In vLLM this happens just before sampling. Lesson 6 shows that `EngineCore.step` computes each request's **grammar mask** on the CPU (`get_grammar_bitmask`) while the GPU runs the forward pass, and the mask is applied to the logits before sampling. The first time a schema appears, compiling the grammar has a one-time cost; after that it can be reused. vLLM supports structured-output backends such as xgrammar, guidance and outlines.

### 4.1 Measurement: `json_object` vs `json_schema`

In a test with the same image and instruction at temperature 0, `json_object` returned field names and values that did not match the schema, while `json_schema` returned exactly the schema's fields.

Conclusions:

- `json_object` only guarantees "it's JSON"; `json_schema` guarantees "it matches the schema".
- Even when it matches, **whether the content is correct** still needs business validation.
- A client that sends `json_object` and relies on the prompt to constrain fields is exposed to this; passing the schema (`json_schema`) and validating the reply with `jsonschema` is a low-cost improvement.

## Recap

- Continuous batching schedules per forward pass; requests can join and leave at any step.
- Long prefills cause generation stalls; chunked prefill splits them and mixes them with decode, using compute that decode leaves idle.
- vLLM V1 uses a single token budget for each step, without phases; ours is 2,048.
- A mixed batch is a flattened token sequence on the GPU; attention separates requests using metadata such as `query_start_loc`.
- When KV runs out, the lowest-priority request is preempted and later recomputed.
- `json_schema` constrains tokens with a grammar mask during decoding; `json_object` does not guarantee fields.

## Exercises

- Question bank 33–37.
- Compute: budget 2,048, 10 requests decoding, and a new 3,000-token request arrives. How many steps does its prefill take, and how many tokens in each?
- Hands-on (optional): on a test instance, send the same image 20 times each with `json_object` and `json_schema`, and count how often the fields match the schema.

## Further reading

- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022.
- Agrawal et al., *SARATHI*, 2023; *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, OSDI 2024.
- Willard & Louf, *Efficient Guided Generation for Large Language Models* (Outlines), 2023; Dong et al., *XGrammar*, 2024.
- Textbook `vllm-series/01-request-lifecycle/06-scheduling.md`, `11-code-walkthrough.md`.
