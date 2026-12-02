# 第 4 讲　PagedAttention 与前缀缓存
> [English](../en/lesson-04-paged-prefix.md) | 中文

| 项目 | 内容 |
|---|---|
| 时长 | 约 60 分钟 |
| 前置知识 | 第 2 讲（KV Cache 的大小与形状） |

## 学习目标

1. 说出早期推理系统浪费 KV 显存的三种方式。
2. 解释逻辑块、块表、物理块之间的关系，并能算出一个 token 写到哪个槽位。
3. 用我们的数字算出块大小、块数和一个请求占用的块数。
4. 说明分页带来的三种额外能力：共享（写时复制）、抢占、跨机传输。
5. 讲清 vLLM 前缀缓存的链式哈希规则，以及为什么只能命中前缀。
6. 比较 vLLM 的块哈希与 SGLang 的 RadixAttention。
7. 能为业务提示词的结构给出提高命中率的建议。

## 课堂流程

| 时间 | 内容 |
|---|---|
| 0–10 分钟 | 问题：KV 显存的三种浪费 |
| 10–28 分钟 | PagedAttention：块表、槽位、我们的数字 |
| 28–35 分钟 | 共享、写时复制、抢占 |
| 35–52 分钟 | 前缀缓存：链式哈希、RadixAttention、实测 |
| 52–60 分钟 | 给写应用的同事的建议；小结 |

---

## 1. 问题：KV 显存都去哪了

![13B 模型在 A100 上的显存分布](../figures/l1-memory-distribution.png)

*图 4-1　13B 模型在 A100 40GB 上服务时的显存分布：参数约占 65%，KV Cache 占 30% 以上。KV 是唯一随请求数和长度变化的部分，管得好不好直接决定能同时服务多少请求。来源：Kwon et al., PagedAttention, SOSP 2023（arXiv:2309.06180），CC BY 4.0。*

KV Cache 随请求增长，而请求开始时并不知道最终会生成多少 token。早期系统给每个请求预留“最大长度”的连续显存。

![早期系统中的 KV 浪费](../figures/l3-baseline-memory.png)

*图 4-2　早期系统的 KV 显存布局：每个请求按最大长度预留一段连续空间。图中可以看到为未来 token 预留但尚未使用的槽位（reserved）、按最大长度分配但永远用不到的内部碎片（internal fragmentation），以及请求之间无法利用的外部碎片（external fragmentation）。来源：Kwon et al., 2023（arXiv:2309.06180），CC BY 4.0。*

| 浪费 | 成因 | 类比 |
|---|---|---|
| 预留浪费 | 为未来可能生成的 token 提前占位 | 订了 10 间房，现在只住 3 间 |
| 内部碎片 | 按最大长度分配，实际用不满 | 一间大房只住一个人 |
| 外部碎片 | 连续分配后，空闲区间零散，大请求放不下 | 空房很多，但不相邻 |

论文统计，当时的系统中 KV 显存实际只有 20.4%–38.2% 用于存放 token 状态。

## 2. PagedAttention：像操作系统一样分页

借鉴操作系统的虚拟内存：程序看到连续的地址空间，物理内存却按页分散存放，由页表做映射。

![逻辑块、块表与物理块](../figures/l3-block-table.png)

*图 4-3　请求 A 的 prompt 是 “Four score and seven years ago our”，已生成 “fathers”、“brought”。左侧是逻辑 KV 块（连续），中间是块表（逻辑块号 → 物理块号、已填数量），右侧是 GPU 显存中的物理块（不连续）。来源：Kwon et al., 2023（arXiv:2309.06180），CC BY 4.0。*

- KV 显存被切成固定大小的**物理块**，每块存 `block_size` 个 token 的 K/V。vLLM 默认 16 个 token。
- 每个请求有一张**块表**：第 i 个逻辑块 → 某个物理块。物理块之间不需要连续。
- 当前块写满时，才从空闲池取一个新块：按需分配，没有预留。

![PagedAttention 计算](../figures/l3-pagedattention.png)

*图 4-4　计算注意力时，查询向量 “forth” 依次读取分散在不同物理块中的 K、V。kernel 先查块表，再按物理地址读取。来源：Kwon et al., 2023（arXiv:2309.06180），CC BY 4.0。*

浪费由此降到最低：没有预留；内部碎片最多是每个请求最后一块中没用满的部分（少于 16 个 token）；块大小统一，没有外部碎片。论文报告 KV 浪费降到 4% 以下，吞吐比当时的系统高 2–4 倍。

**注意**：PagedAttention 不是一种新的注意力算法。注意力的数学没有变，变的是 KV 的存放方式，以及一个能按块表读取的注意力 kernel。

### 2.1 一个 token 写到哪里

```text
槽号 = block_table[位置 // block_size] × block_size + 位置 % block_size
```

例：块表为 `[7, 3, 12]` 的请求，要写第 37 个位置（从 0 计）：37 // 16 = 2 → 物理块 12；37 % 16 = 5；槽号 = 12 × 16 + 5 = 197。vLLM 中写入 KV 的 CUDA kernel `reshape_and_cache_flash` 就是按这样的槽号逐个散写（第 6 讲会在源码中看到）。

### 2.2 用我们的数字算一遍

![我们的分页数字](../figures/ours-paged.png)

*图 4-5　我们的服务：每块 2.25 MiB，共 3,473 块；一个典型请求占 94 块。*

- 每 token 144 KiB × 每块 16 token = 每块 **2.25 MiB**（36 层合计）。
- 55,568 个 token ÷ 16 = **3,473 个物理块**。
- 一个典型请求（1,392 输入 + 约 110 输出 ≈ 1,502 token）占 ⌈1,502 / 16⌉ = **94 块**，最后一块浪费不到 16 个 token，约 0.1%。
- 如果按 `max-model-len` = 16,384 预留连续空间，同一请求的利用率只有约 9%。

**块越小越好吗？** 不是。块太小，块表变长，kernel 寻址和元数据开销上升，前缀哈希的粒度也更碎。16 是常见 GPU 上的默认折中。（教学实现 Nano-vLLM 的默认块大小是 256。）

## 3. 分页带来的额外能力

### 3.1 共享与写时复制

![两个请求共享物理块](../figures/l3-multi-seq.png)

*图 4-6　请求 A 和 B 的逻辑块分别映射到物理块，物理块按需分配，互不干扰。来源：Kwon et al., 2023（arXiv:2309.06180），CC BY 4.0。*

多个请求的前缀相同时，块表可以指向同一批物理块，用引用计数管理。这是并行采样（n > 1）、beam search 和前缀缓存的基础。某个请求要修改共享块时，先复制一份再写（**写时复制**，copy-on-write）。

![共享提示词](../figures/l3-share-prompt.png)

*图 4-7　两个翻译请求共享同一段少样本示例前缀，只有最后的任务输入不同。共享前缀的 KV 只需存一份。来源：Kwon et al., 2023（arXiv:2309.06180），CC BY 4.0。*

### 3.2 抢占

显存不够时，可以释放某个请求的块（之后重新计算），或者换出到 CPU。vLLM V1 默认用重新计算。我们服务的 `num_preemptions_total` 为 0，说明容量充足。

### 3.3 跨机传输

块是 PD 分离（第 9 讲）中 KV 传输的自然单位。

![vLLM 系统概览](../figures/l3-vllm-system.png)

*图 4-8　vLLM 的整体结构（论文版本）：集中式调度器和 KV Cache 管理器维护块表，GPU 和 CPU 各有一个块分配器，各个 Worker 持有模型分片和缓存。来源：Kwon et al., 2023（arXiv:2309.06180），CC BY 4.0。*

vLLM 0.32 中的对应代码：

| 概念 | 位置 |
|---|---|
| 物理块池、空闲队列、哈希表 | `vllm/v1/core/block_pool.py` |
| 每请求块分配、查前缀缓存 | `vllm/v1/core/kv_cache_manager.py`（`get_computed_blocks`、`allocate_slots`） |
| 按块哈希 | `vllm/v1/core/kv_cache_utils.py`（`hash_block_tokens`） |
| 默认块大小 16 | `vllm/config/cache.py` |

## 4. 前缀缓存：算过的前缀不再算

### 4.1 为什么能复用

KV 只取决于“这个位置及之前的所有 token”。两个请求的前 k 个 token 完全相同，这 k 个位置的 KV 就完全相同（同一模型、同一精度）。常见的共享前缀：系统提示词、工具定义、JSON Schema、少样本示例、多轮对话的历史。

### 4.2 vLLM 的做法：块级链式哈希

- 只缓存**写满的块**（16 个 token）。
- 每块的哈希 = H(父块哈希, 本块的 token ID, 额外键)。额外键包括多模态输入的哈希、LoRA 名称、`cache_salt` 等，防止不同图像或适配器下的相同 token 误命中。
- 新请求从第一块开始逐块计算哈希、查表，直到第一个未命中的块为止；命中的块直接放进它的块表，引用计数加一。
- 请求结束后，块带着哈希进入空闲队列，按 LRU 淘汰；被再次命中就“复活”。

```python
# vllm/v1/core/kv_cache_utils.py（vLLM 0.32.0）
def hash_block_tokens(
    hash_function: Callable[[Any], bytes],
    parent_block_hash: BlockHash | None,
    curr_block_token_ids: Sequence[int],
    extra_keys: tuple[Any, ...] | None = None,
) -> BlockHash:
    """Computes a hash value corresponding to the contents of a block and
    the contents of the preceding block(s). ..."""
```

**链式哈希保证：第 i 块命中，意味着前 i 块全部相同。** 所以只能命中前缀，不能命中中间的某一段。再加上第 2 讲的结论（缓存的 K 绑定了绝对位置），同一段文字出现在不同位置也不能复用。

V1 引擎中前缀缓存**默认开启**。

### 4.3 SGLang 的做法：RadixAttention

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)。*

*图 4-9　RadixAttention 用基数树组织缓存：(1) 空树；(2)–(3) 两轮对话共享系统提示词，沿树复用；(4)–(5) 新请求从中间分叉，显存不足时按 LRU 从叶子淘汰（虚线框）；(6)–(9) 少样本问答、多次采样等形成的分支。来源：Zheng et al., SGLang, NeurIPS 2024（arXiv:2312.07104）。*

| 维度 | vLLM（块哈希） | SGLang（基数树） |
|---|---|---|
| 匹配粒度 | 整块（16 token） | 可到 token 级（实际也受页大小影响） |
| 查找方式 | 逐块哈希查表 | 沿树做最长前缀匹配 |
| 擅长场景 | 共享系统提示词、多轮对话 | 树状分叉：agent 搜索、少样本模板、多次采样 |
| 调度 | 不按前缀重新排序 | 论文提出缓存感知的调度顺序 |

两者的本质相同：复用已经算过的前缀 KV。差别在数据结构和调度策略。

### 4.4 我们的实测

![前缀缓存实测](../figures/ours-prefix-cache.png)

*图 4-10　同一请求连续发送两次：首 token 时间 584 ms → 55 ms；第二次命中 1,392 个输入 token 中的 1,376 个。*

| 观测 | 数值 | 解读 |
|---|---|---|
| 累计命中率 | 35.9%（1,843 万个输入 token 中命中 662 万个） | 每次的指令文本相同，图像不同 |
| 同一请求重发 | 首 token 时间 584 → 55 ms | 命中 1,376 / 1,392 个 token |
| decode 时间 | 1.117 s → 1.098 s | 前缀缓存不加速 decode |

为什么是 1,376 而不是 1,392？1,392 = 87 × 16 正好是 87 块，但最后一块仍要重算：需要它产生第一个输出 token 的 logits。

**命中缓存后输出会变吗？** 数学上不变，但浮点上不保证逐位一致：命中后剩余 token 的计算形状不同，浮点累加顺序不同，logits 有微小差异，贪心解码可能在接近平局的位置选了另一个词。我们的实测中，两次回答有一个词不同。

## 5. 给写应用的同事的建议

1. **把固定内容放在最前面**：系统提示词、JSON Schema、工具定义、少样本示例。变化的内容（图像、用户输入）放在后面。
2. **不要在提示词开头放时间戳、随机 ID、请求编号**：第一个块就不同，整个前缀全部失效。
3. 看图答题的客户端先放文字指令、再放图像，顺序是合理的。如果把每次不同的图像放到最前面，命中率会接近 0。
4. 多租户场景用 `cache_salt` 隔离不同租户的缓存，防止通过首 token 时间推测别人的提示词（第 10 讲）。

## 要点回顾

- 早期系统的 KV 有三种浪费：预留、内部碎片、外部碎片。
- PagedAttention：固定大小的块 + 块表；按需分配，浪费只剩最后一块。
- 槽号 = 块表[位置 // 16] × 16 + 位置 % 16。
- 我们的服务：每块 2.25 MiB，共 3,473 块，一个请求约 94 块。
- 分页让共享（写时复制）、抢占和跨机传输变得容易。
- 前缀缓存用链式哈希，只能命中从头开始的前缀；只加速 prefill，不加速 decode。
- 固定内容放前面，变化内容放后面。

## 课后练习

- 题库第 25–32 题。
- 计算：并行采样 n = 4、prompt 1,000 token、每个样本输出 200 token 时，共享前缀能省多少块？
- 动手（可选）：用 `live_probe.py` 发两次同一请求，记录 `/metrics` 中 `prefix_cache_queries_total` 和 `prefix_cache_hits_total` 的增量，验证 1,376 / 1,392。

## 延伸阅读

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023.
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*, NeurIPS 2024.
- vLLM 文档：Automatic Prefix Caching 设计说明。
- 教材 `vllm-series/01-request-lifecycle/04-pagedattention.md`、`05-prefix-cache.md`。
