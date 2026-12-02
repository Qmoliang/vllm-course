# Lesson 4 — PagedAttention and Prefix Caching

> English | [中文](../zh/lesson-04-paged-prefix.md)

| Item | Details |
|---|---|
| Length | About 60 minutes |
| Prerequisites | Lesson 2 (size and shape of the KV cache) |

## Learning objectives

1. Name the three ways early inference systems wasted KV memory.
2. Explain logical blocks, block tables and physical blocks, and compute which slot a token is written to.
3. Use our numbers to compute block size, block count and the blocks one request occupies.
4. Describe three extra capabilities paging brings: sharing (copy-on-write), preemption, cross-machine transfer.
5. Explain vLLM's chained-hash rule for prefix caching and why it can only match prefixes.
6. Compare vLLM's block hashing with SGLang's RadixAttention.
7. Advise on prompt structure to raise cache hit rates.

## Class plan

| Time | Content |
|---|---|
| 0–10 min | The problem: three kinds of KV waste |
| 10–28 min | PagedAttention: block tables, slots, our numbers |
| 28–35 min | Sharing, copy-on-write, preemption |
| 35–52 min | Prefix caching: chained hashes, RadixAttention, measurements |
| 52–60 min | Advice for people writing applications; recap |

---

## 1. The problem: where does KV memory go

![Memory layout of a 13B model on A100](../figures/l1-memory-distribution.png)

*Figure 4-1. Memory layout when serving a 13B model on an A100 40GB: parameters take about 65%, the KV cache more than 30%. KV is the only part that changes with the number and length of requests, so how well it is managed decides how many requests can be served at once. Source: Kwon et al., PagedAttention, SOSP 2023 (arXiv:2309.06180), CC BY 4.0.*

The KV cache grows with each request, and when a request starts nobody knows how many tokens it will eventually generate. Early systems reserved contiguous memory for the "maximum length" of every request.

![KV waste in early systems](../figures/l3-baseline-memory.png)

*Figure 4-2. KV memory layout in early systems: each request reserves a contiguous region for the maximum length. You can see slots reserved for future tokens but not yet used (reserved), slots allocated for the maximum length that will never be used (internal fragmentation), and unusable gaps between requests (external fragmentation). Source: Kwon et al., 2023 (arXiv:2309.06180), CC BY 4.0.*

| Waste | Cause | Analogy |
|---|---|---|
| Reservation | Space held for tokens that may come later | Booking 10 rooms when only 3 guests have arrived |
| Internal fragmentation | Allocated for the maximum length, never filled | One person in a large room |
| External fragmentation | Contiguous allocation leaves scattered free gaps; a large request doesn't fit | Many empty rooms, none adjacent |

The paper measured that in systems of the time only 20.4%–38.2% of KV memory actually held token state.

## 2. PagedAttention: paging, like an operating system

Borrow virtual memory from operating systems: a program sees a contiguous address space while physical memory is scattered in pages, mapped by a page table.

![Logical blocks, block table, physical blocks](../figures/l3-block-table.png)

*Figure 4-3. Request A's prompt is "Four score and seven years ago our", and it has generated "fathers" and "brought". Left: logical KV blocks (contiguous). Middle: the block table (logical block → physical block, number filled). Right: physical blocks in GPU memory (not contiguous). Source: Kwon et al., 2023 (arXiv:2309.06180), CC BY 4.0.*

- KV memory is cut into fixed-size **physical blocks**, each holding K/V for `block_size` tokens. vLLM's default is 16 tokens.
- Each request has a **block table**: logical block i → some physical block. Physical blocks need not be contiguous.
- A new block is taken from the free pool only when the current one is full: allocation on demand, no reservation.

![PagedAttention computation](../figures/l3-pagedattention.png)

*Figure 4-4. When computing attention, the query vector "forth" reads K and V from physical blocks scattered across memory. The kernel looks up the block table first, then reads by physical address. Source: Kwon et al., 2023 (arXiv:2309.06180), CC BY 4.0.*

Waste drops to a minimum: no reservation; internal fragmentation is at most the unfilled part of each request's last block (fewer than 16 tokens); all blocks are the same size, so no external fragmentation. The paper reports KV waste under 4% and 2–4× the throughput of systems at the time.

**Note**: PagedAttention is not a new attention algorithm. The math of attention is unchanged; what changes is where KV is stored, plus an attention kernel that can read through a block table.

### 2.1 Where a token is written

```text
slot = block_table[position // block_size] × block_size + position % block_size
```

Example: a request with block table `[7, 3, 12]` writes position 37 (counting from 0): 37 // 16 = 2 → physical block 12; 37 % 16 = 5; slot = 12 × 16 + 5 = 197. vLLM's KV-writing CUDA kernel `reshape_and_cache_flash` scatters K/V to exactly such slots (we'll see it in the source in Lesson 6).

### 2.2 Our numbers

![Our paging numbers](../figures/ours-paged.png)

*Figure 4-5. Our service: 2.25 MiB per block, 3,473 blocks in total; a typical request uses 94 blocks. Slide text is in Chinese.*

- 144 KiB per token × 16 tokens per block = **2.25 MiB per block** (all 36 layers).
- 55,568 tokens ÷ 16 = **3,473 physical blocks**.
- A typical request (1,392 input + about 110 output ≈ 1,502 tokens) uses ⌈1,502 / 16⌉ = **94 blocks**; the last block wastes fewer than 16 tokens, about 0.1%.
- Reserving contiguous space for `max-model-len` = 16,384 would give the same request a utilization of only about 9%.

**Are smaller blocks always better?** No. Smaller blocks mean longer block tables, more kernel addressing and metadata overhead, and finer-grained prefix hashing. 16 is the default compromise on common GPUs. (The teaching implementation Nano-vLLM defaults to 256.)

## 3. Extra capabilities from paging

### 3.1 Sharing and copy-on-write

![Two requests mapping to physical blocks](../figures/l3-multi-seq.png)

*Figure 4-6. The logical blocks of requests A and B each map to physical blocks allocated on demand, without interfering. Source: Kwon et al., 2023 (arXiv:2309.06180), CC BY 4.0.*

When several requests share a prefix, their block tables can point to the same physical blocks, managed by reference counts. This underpins parallel sampling (n > 1), beam search and prefix caching. When a request needs to modify a shared block, it copies it first (**copy-on-write**).

![Shared prompt](../figures/l3-share-prompt.png)

*Figure 4-7. Two translation requests share the same few-shot prefix and differ only in the final task input. The shared prefix's KV is stored once. Source: Kwon et al., 2023 (arXiv:2309.06180), CC BY 4.0.*

### 3.2 Preemption

When memory runs short, a request's blocks can be freed (and recomputed later) or swapped out to CPU. vLLM V1 uses recomputation by default. Our service's `num_preemptions_total` is 0, meaning capacity is ample.

### 3.3 Cross-machine transfer

Blocks are the natural unit for KV transfer in PD disaggregation (Lesson 9).

![vLLM system overview](../figures/l3-vllm-system.png)

*Figure 4-8. vLLM's overall structure (paper version): a central scheduler and KV cache manager maintain block tables; GPU and CPU each have a block allocator; each worker holds a model shard and a cache engine. Source: Kwon et al., 2023 (arXiv:2309.06180), CC BY 4.0.*

Where it lives in vLLM 0.32:

| Concept | Location |
|---|---|
| Physical block pool, free queue, hash table | `vllm/v1/core/block_pool.py` |
| Per-request allocation, prefix-cache lookup | `vllm/v1/core/kv_cache_manager.py` (`get_computed_blocks`, `allocate_slots`) |
| Block hashing | `vllm/v1/core/kv_cache_utils.py` (`hash_block_tokens`) |
| Default block size 16 | `vllm/config/cache.py` |

## 4. Prefix caching: don't recompute a computed prefix

### 4.1 Why reuse is possible

KV depends only on "this position and all tokens before it". If two requests share their first k tokens exactly, the KV of those k positions is identical (same model, same precision). Common shared prefixes: system prompts, tool definitions, JSON Schemas, few-shot examples, multi-turn chat history.

### 4.2 vLLM's approach: block-level chained hashing

- Only **full blocks** (16 tokens) are cached.
- Each block's hash = H(parent block hash, this block's token IDs, extra keys). Extra keys include the hash of multimodal inputs, the LoRA name, `cache_salt` and so on, so identical tokens under different images or adapters don't falsely match.
- A new request hashes block by block from the first block and looks each up until the first miss; matched blocks go straight into its block table with their reference count incremented.
- When a request ends, its blocks enter the free queue still carrying their hashes and are evicted LRU; a later match "revives" them.

```python
# vllm/v1/core/kv_cache_utils.py (vLLM 0.32.0)
def hash_block_tokens(
    hash_function: Callable[[Any], bytes],
    parent_block_hash: BlockHash | None,
    curr_block_token_ids: Sequence[int],
    extra_keys: tuple[Any, ...] | None = None,
) -> BlockHash:
    """Computes a hash value corresponding to the contents of a block and
    the contents of the preceding block(s). ..."""
```

**Chained hashing guarantees that a hit on block i means the first i blocks are all identical.** So only prefixes can match, never a segment in the middle. Together with Lesson 2 (cached K is tied to absolute position), the same text at a different position cannot be reused either.

Prefix caching is **on by default** in the V1 engine.

### 4.3 SGLang's approach: RadixAttention

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2312.07104](https://arxiv.org/abs/2312.07104).*

*Figure 4-9. RadixAttention organizes the cache as a radix tree: (1) empty tree; (2)–(3) two chat turns share a system prompt and reuse it along the tree; (4)–(5) a new request branches from the middle, and when memory is short leaves are evicted LRU (dashed boxes); (6)–(9) branches from few-shot Q&A, multiple samples and so on. Source: Zheng et al., SGLang, NeurIPS 2024 (arXiv:2312.07104).*

| Aspect | vLLM (block hash) | SGLang (radix tree) |
|---|---|---|
| Match granularity | Whole blocks (16 tokens) | Down to tokens (in practice also limited by page size) |
| Lookup | Hash and look up block by block | Longest-prefix match along the tree |
| Strong at | Shared system prompts, multi-turn chat | Tree-shaped branching: agent search, few-shot templates, multiple samples |
| Scheduling | No reordering by prefix | The paper proposes cache-aware scheduling order |

Both do the same thing at heart: reuse already-computed prefix KV. They differ in data structure and scheduling policy.

### 4.4 Our measurements

![Prefix cache measurement](../figures/ours-prefix-cache.png)

*Figure 4-10. The same request sent twice: time to first token 584 ms → 55 ms; the second time 1,376 of 1,392 input tokens hit the cache. Slide text is in Chinese.*

| Observation | Value | Interpretation |
|---|---|---|
| Cumulative hit rate | 35.9% (6.62 M of 18.43 M input tokens) | The instruction text is the same every time; the images differ |
| Same request resent | Time to first token 584 → 55 ms | 1,376 / 1,392 tokens hit |
| Decode time | 1.117 s → 1.098 s | Prefix caching doesn't speed up decode |

Why 1,376 and not 1,392? 1,392 = 87 × 16 is exactly 87 blocks, but the last block must still be recomputed: it is needed to produce the logits of the first output token.

**Does a cache hit change the output?** Mathematically no, but bit-for-bit equality is not guaranteed: after a hit the remaining tokens are computed with a different shape, floating-point accumulation order differs, logits differ slightly, and greedy decoding may pick a different word where two candidates are nearly tied. In our measurement, one word differed between the two answers.

## 5. Advice for people writing applications

1. **Put fixed content first**: system prompt, JSON Schema, tool definitions, few-shot examples. Variable content (images, user input) goes after.
2. **Don't put timestamps, random IDs or request numbers at the start of a prompt**: the first block differs and the whole prefix is lost.
3. An image-question client that puts the text instruction first and the image after it has a good order. Putting a different image first each time would drive the hit rate close to 0.
4. In multi-tenant setups, isolate tenants' caches with `cache_salt`, so nobody can infer another tenant's prompt from time to first token (Lesson 10).

## Recap

- Early systems wasted KV three ways: reservation, internal fragmentation, external fragmentation.
- PagedAttention: fixed-size blocks + block tables; allocation on demand, waste only in the last block.
- slot = block_table[position // 16] × 16 + position % 16.
- Our service: 2.25 MiB per block, 3,473 blocks, about 94 blocks per request.
- Paging makes sharing (copy-on-write), preemption and cross-machine transfer easy.
- Prefix caching uses chained hashes and only matches prefixes from the start; it speeds up prefill, not decode.
- Fixed content first, variable content last.

## Exercises

- Question bank 25–32.
- Compute: with parallel sampling n = 4, a 1,000-token prompt and 200 output tokens per sample, how many blocks does prefix sharing save?
- Hands-on (optional): send the same request twice with `live_probe.py`, record the increments of `prefix_cache_queries_total` and `prefix_cache_hits_total` in `/metrics`, and confirm 1,376 / 1,392.

## Further reading

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023.
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*, NeurIPS 2024.
- vLLM docs: Automatic Prefix Caching design.
- Textbook `vllm-series/01-request-lifecycle/04-pagedattention.md`, `05-prefix-cache.md`.
