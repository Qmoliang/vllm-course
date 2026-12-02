# 第 6 讲　执行层与源码走读
> [English](../en/lesson-06-execution-source.md) | 中文

| 项目 | 内容 |
|---|---|
| 时长 | 约 60 分钟 |
| 前置知识 | 第 1–5 讲 |

## 学习目标

1. 画出 vLLM 服务的进程结构，说明为什么要把 API Server 和 EngineCore 拆开。
2. 能从 HTTP 入口一路找到写 KV 和调用 FlashAttention 的代码。
3. 读懂 `EngineCore.step` 的三件事：调度、执行、更新。
4. 解释 CUDA Graph 和 `torch.compile` 各消除了什么开销，以及 PIECEWISE 模式为什么把注意力留在图外。
5. 说出 MoE 的“三种大小”，理解它对推理显存、带宽和批大小的影响。
6. 理解 Qwen3-VL 的视觉部分怎样接入语言模型；区分“vLLM 跑扩散模型”的两种含义。

## 课堂流程

| 时间 | 内容 |
|---|---|
| 0–8 分钟 | 进程结构 |
| 8–25 分钟 | 源码逐站对照；`EngineCore.step`；一层注意力的代码 |
| 25–37 分钟 | 注意力后端、CUDA Graph、torch.compile |
| 37–47 分钟 | MoE |
| 47–57 分钟 | 多模态：Qwen3-VL 的视觉部分；vLLM-Omni |
| 57–60 分钟 | Nano-vLLM 阅读地图；小结 |

---

## 1. 进程结构

我们的服务（单卡，张量并行度 1）运行时有两个主要进程，`ps` 可以直接看到：

| 进程 | `ps` 中的名字 | 做什么 |
|---|---|---|
| API Server | `vllm serve ...` | HTTP、OpenAI 协议、聊天模板、图像预处理、分词、反分词、流式返回 |
| EngineCore | `VLLM::EngineCore` | 调度器、KV Cache 管理、驱动 GPU 执行（单卡时 Worker 就在这个进程里） |

两个进程之间用 ZeroMQ 通信。拆开的原因是 Python 的 GIL：如果 HTTP 处理、分词和 GPU 调度挤在一个进程里，CPU 工作会拖慢 GPU 的发射节奏。拆开后，API Server 处理下一个请求的分词时，EngineCore 可以同时调度当前这一步。

## 2. 源码逐站对照

行号来自 GPU 服务器 上安装的 vLLM 0.32.0，版本升级后用函数名搜索。

| 站 | 做什么 | 文件 : 行 | 关键函数 / 类 |
|---|---|---|---|
| 1 | 接收 HTTP | `entrypoints/openai/chat_completion/serving.py:281` | `OpenAIServingChat.create_chat_completion` |
| 2 | 模板、图像处理、分词 | `v1/engine/input_processor.py:373` | `InputProcessor.process_inputs` |
| 3 | 交给引擎、异步等待 | `v1/engine/async_llm.py:698` | `AsyncLLM.generate` |
| 4 | 跨进程发送 | `v1/engine/core_client.py:1296` | `AsyncMPClient.add_request_async` |
| 5 | 主循环 | `v1/engine/core.py:1547` | `EngineCoreProc.run_busy_loop` |
| 6 | 一步 | `v1/engine/core.py:657` | `EngineCore.step` |
| 7 | 调度 | `v1/core/sched/scheduler.py:591` | `Scheduler.schedule` |
| 8 | 查前缀、分配块 | `v1/core/kv_cache_manager.py:264`、`:371` | `get_computed_blocks`、`allocate_slots` |
| 9 | 准备 GPU 输入 | `v1/worker/gpu_model_runner.py:1920` | `_prepare_inputs` |
| 10 | 视觉编码 | `gpu_model_runner.py:2787` | `_execute_mm_encoder` |
| 11 | 前向 | `gpu_model_runner.py:3940` | `execute_model` |
| 12 | 一层注意力 | `model_executor/models/qwen3.py:156` | `Qwen3Attention.forward` |
| 13 | 写 KV、调 FlashAttention | `v1/attention/backends/flash_attn.py:1177`、`:1452` | `FlashAttentionImpl.forward`、`reshape_and_cache_flash` |
| 14 | 采样 | `v1/sample/sampler.py:73` | `Sampler.forward` |
| 15 | 记账、释放块 | `v1/core/sched/scheduler.py:2026` | `Scheduler.update_from_output` |
| 16 | 反分词、组装响应 | `v1/engine/output_processor.py:681` | `OutputProcessor.process_outputs` |

### 2.1 `EngineCore.step`：一步做三件事

```python
# vllm/v1/engine/core.py:657（节选）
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

1. **调度**：决定每个请求这一步算多少个 token（第 5 讲）。
2. **执行**：非阻塞地启动前向；GPU 计算的同时，CPU 算结构化输出的语法掩码；前向结束后再采样（掩码在采样前生效）。
3. **更新**：追加新 token，检查停止条件，完成的请求释放 KV 块。

### 2.2 一层注意力的代码

```python
# vllm/model_executor/models/qwen3.py:156
qkv, _ = self.qkv_proj(hidden_states)              # [T, 4096] → [T, 6144]
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
# Add qk-norm（逐头 RMSNorm，见第 2 讲）
...
q, k = self.rotary_emb(positions, q, k)            # Qwen3-VL 用 M-RoPE
attn_output = self.attn(q, k, v)                   # 写 KV + FlashAttention
output, _ = self.o_proj(attn_output)
```

- Q、K、V 三个投影合成一个矩阵乘（输出 32×128 + 2×8×128 = 6,144 维），少两次 kernel 发射。
- `self.attn` 调用注册为 PyTorch 自定义算子的 `torch.ops.vllm.unified_attention_with_output`。`torch.compile` 把它当成不透明节点，图在这里断开（见第 3 节）。
- 进入 `FlashAttentionImpl.forward` 后：先用 `reshape_and_cache_flash` 按槽号把本步的 K、V 写进缓存（第 4 讲的槽号公式），再用 `flash_attn_varlen_func` 按块表读取全部历史 K、V 计算注意力。参数 `cu_seqlens_q`、`seqused_k`、`block_table` 就是第 5 讲混合批的那些元数据。

KV Cache 张量的形状（FlashAttention 后端）：每层 `[num_blocks, num_kv_heads, block_size, 2 × head_size]`，K 和 V 拼在最后一维。我们的模型一层一块 = 8 × 16 × 256 × 2 字节 = 64 KiB，36 层合计 2.25 MiB，与第 4 讲一致。

## 3. 让 GPU 不必等 CPU：后端、CUDA Graph、torch.compile

### 3.1 可插拔的注意力后端

vLLM 把“注意力怎么算”抽象成**后端**，调度器和模型代码不变，只换注意力 kernel：`FLASH_ATTN`（我们的服务）、`FLASHINFER`、`TRITON_ATTN`、`FLEX_ATTENTION`、`mla/` 目录下的 MLA 专用后端等。启动时按硬件和模型自动选择；手动指定只用于对比实验。

### 3.2 CUDA Graph

我们服务每步 decode 约 10 ms。一次前向要发射几百个 kernel，每个的 CPU 发射开销是几微秒，加起来是毫秒级。

**CUDA Graph** 把一串 kernel 发射录制下来，之后一次重放整串：CPU 只发起一次调用，kernel 之间也没有 CPU 间隙。限制是录制时的张量地址和形状固定，所以要为若干个批大小分别录制，运行时向上取最近的尺寸并填充。

![CUDA Graph](../figures/ours-cudagraph.png)

*图 6-1　上：逐个发射 kernel，kernel 之间有 CPU 间隙；下：整串重放。右侧是我们服务的日志原文：`cudagraph_mode: FULL_AND_PIECEWISE`。*

| 模式 | 录制范围 | 适用 |
|---|---|---|
| `PIECEWISE` | 以注意力为切分点，录制注意力之外的部分；注意力即时执行 | 混合批（注意力的元数据每步都变） |
| `FULL` | 整个前向（含注意力） | 形状统一的纯 decode 批 |
| `FULL_AND_PIECEWISE` | 纯 decode 批用 FULL，其他用 PIECEWISE | 0.32 在支持的后端上的常用默认 |

**CUDA Graph 不会让 kernel 本身更快**，它消除的是发射开销和 kernel 间的空隙。decode 每步的 kernel 很短，所以 decode 比 prefill 更受益。

### 3.3 torch.compile

vLLM 用 `torch.compile`（Dynamo 抓图 + Inductor 生成 Triton kernel）自动融合逐元素操作（RMSNorm、激活、量化步骤等），并为 CUDA Graph 切出可录制的分段（切分点就是注意力）。编译很慢，结果会缓存：我们服务首次启动编译用了 24.17 秒，之后直接加载缓存的 AOT 编译结果，只要 0.50 秒。

`--enforce-eager` 会关闭 CUDA Graph，调试时有用，生产环境会损失 decode 性能。

## 4. MoE：参数很多，每个 token 只用一小部分

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)。*

*图 6-2　MoE 层：把 FFN 换成多个“专家”，路由器为每个 token 选出专家（这里是 top-1），输出按门控概率加权。两个 token（“More”和“Parameters”）被分到不同的专家。来源：Fedus et al., Switch Transformers, JMLR 2022（arXiv:2101.03961）。*

结构：路由器为每个 token 打分 → 选出得分最高的 k 个专家 → token 只经过这 k 个专家。许多模型还保留所有 token 都经过的**共享专家**。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)。*

*图 6-3　DeepSeek-V2：注意力部分是 MLA（第 2 讲），FFN 部分是 DeepSeekMoE，由共享专家和大量路由专家组成。来源：DeepSeek-AI, DeepSeek-V2, 2024（arXiv:2405.04434）。*

| 模型（公开配置） | 总参数 | 每 token 激活 | 路由专家 / top-k | 共享专家 |
|---|---|---|---|---|
| Mixtral 8x7B | 约 47B | 约 13B | 8 / 2 | 0 |
| DeepSeek-V3 | 671B | 约 37B | 256 / 8 | 1 |
| Qwen3-30B-A3B | 约 30B | 约 3B | 128 / 8 | 0 |

### 4.1 三种不同的“大小”

| 维度 | 由什么决定 | MoE 的特点 |
|---|---|---|
| 显存容量 | 总参数 | 所有专家都要放下，671B 必须多卡 |
| 每 token 计算量 | 激活参数 | 约等于 37B 的稠密模型 |
| 每步读取的权重 | 这一步所有 token 选中的专家的**并集** | 批越大，被选中的专家越多，最终接近全部专家 |

最后一行是关键：批大小为 1 时每层只读 k 个专家；服务端批大小常常是几十到几百，几乎所有专家都被选中，每步要读的权重接近总参数，而每个专家只分到少量 token。**专家的算术强度 ≈ 分到这个专家的 token 数**，所以 MoE 模型更依赖大批量。

### 4.2 推理中的工程问题

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)。*

*图 6-4　专家容量：每个专家每批最多处理的 token 数 = 容量因子 × token 数 ÷ 专家数。容量因子 1.0 时，分配不均会导致 token 溢出被丢弃（红线）；1.5 时有余量。这是训练时的做法，推理引擎通常不丢 token，但负载不均同样会造成瓶颈。来源：Fedus et al., 2022（arXiv:2101.03961）。*

- **负载不均**：热门专家成为瓶颈。推理时可以用 EPLB（专家并行负载均衡：复制热门专家、重新排布），vLLM 中对应 `enable_eplb`。
- **专家并行（EP）**：专家分布在多张卡上，每层两次 all-to-all（第 9 讲）。
- **分组矩阵乘**：每个专家分到的 token 数不同，用分组 GEMM 或按专家排序后批量计算（vLLM 的 `fused_moe` 系列 kernel）。
- **量化**：专家权重占绝大部分参数，常被量化到更低位数（第 7 讲）。

我们的 Qwen3-VL-8B 是稠密模型，不涉及 MoE。

## 5. 多模态：视觉部分怎样接入

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2409.12191](https://arxiv.org/abs/2409.12191)。*

*图 6-5　Qwen 视觉语言模型的结构：视觉编码器以原生分辨率处理图像和视频，输出的视觉 token 与文本 token 一起进入语言模型解码器。图中标出了不同尺寸的图片对应的 token 数。来源：Wang et al., Qwen2-VL, 2024（arXiv:2409.12191）。Qwen3-VL 沿用这一结构并加入 DeepStack。*

我们的 Qwen3-VL-8B：

| 参数（`vision_config`） | 值 | 含义 |
|---|---|---|
| `patch_size` | 16 | 每 16×16 像素一个 patch |
| `spatial_merge_size` | 2 | 2×2 个 patch 合并成 1 个 token（每个 token 覆盖 32×32 像素） |
| `depth` / `hidden_size` | 27 / 1152 | 视觉编码器 27 层 |
| `deepstack_visual_indexes` | [8, 16, 24] | 额外取出第 8、16、24 层的特征 |

- **视觉编码器每张图只跑一次**（`_execute_mm_encoder`），结果按位置拼进文本嵌入。编码器内部是双向注意力，它的 K/V 不进 KV Cache；进 KV Cache 的是语言模型对这些视觉 token 算出的 K/V。
- **DeepStack**：第 8、16、24 层的视觉特征投影后，加到语言模型**前三层**视觉 token 位置的隐状态上（`qwen3_vl.py:1879` 附近）。
- **M-RoPE**：图像 token 用二维网格坐标编码位置（第 2 讲）。

### 5.1 “vLLM 能跑扩散模型”的两种含义

![vLLM-Omni 架构](../figures/l4-omni-arch.png)

*图 6-6　vLLM-Omni 的架构：把一个模型拆成阶段图（Stage Graph），每个阶段有自己的引擎（自回归阶段用 vLLM 引擎，扩散阶段用 DiT 引擎），阶段之间通过连接器传递数据。来源：vLLM-Omni, 2026（arXiv:2602.02204），CC BY 4.0。*

![vLLM-Omni 支持的模型形态](../figures/l4-omni-model.png)

*图 6-7　vLLM-Omni 面向的三类模型：(a) Thinker-Talker（文本 + 语音），(b) 自回归 + DiT（文本生成图像），(c) 自回归 + 专门的生成器。来源：同上，CC BY 4.0。*

1. **vLLM-Omni（独立项目）**：服务图像、视频、音频生成。例如 `vllm serve Qwen/Qwen-Image-Edit-2511 --omni`，提供 OpenAI 兼容的图像编辑接口。
2. **核心 vLLM 0.32 中的 `DiffusionScheduler`**：读代码可以确认，它服务的是**文本扩散语言模型**（在固定宽度的 token “画布”上并行去噪生成文本），与图像生成无关。

扩散模型每步对整张潜图做一次完整前向，没有随生成增长的 KV Cache。所以第 3 讲的 FlashAttention、本讲的 `torch.compile` 和第 7 讲的量化对它有用；PagedAttention、前缀缓存、投机解码基本用不上。我们的项目中，图像生成全部在 ComfyUI 里完成。

## 6. Nano-vLLM：一张阅读地图

Nano-vLLM（MIT 许可）用很少的代码实现了 vLLM 的核心思路，适合想动手的同事先读：

| 文件 | 对应 vLLM 概念 | 与 vLLM 0.32 的差异 |
|---|---|---|
| `engine/scheduler.py` | 调度 | 每步要么全 prefill、要么全 decode |
| `engine/block_manager.py` | 块分配与前缀缓存 | 块大小 256，用 xxhash 做链式哈希 |
| `engine/model_runner.py` | 准备输入、执行、CUDA Graph | 只为 decode 录制 CUDA Graph |
| `layers/linear.py` | 张量并行 | 列并行 / 行并行线性层 |
| `layers/sampler.py` | 采样 | 用指数分布竞争（Gumbel-max 的等价形式）实现采样；要求 temperature > 1e-10，不支持纯贪心 |

建议阅读顺序：`engine/llm_engine.py` → `engine/scheduler.py` → `engine/block_manager.py` → `engine/model_runner.py` → `layers/attention.py`。

## 要点回顾

- 两个进程：API Server 处理 CPU 工作，EngineCore 驱动 GPU，用 ZeroMQ 通信。
- `EngineCore.step` = 调度 → 执行（同时算语法掩码）→ 采样 → 更新。
- 注意力层先按槽号写 KV，再按块表读 KV 计算。
- CUDA Graph 消除发射开销；PIECEWISE 把每步都变的注意力留在图外；`torch.compile` 负责融合，结果缓存。
- MoE：显存看总参数，计算看激活参数，读取看被选中专家的并集；依赖大批量。
- 视觉编码器每张图只跑一次；“vLLM 跑扩散”指 vLLM-Omni，核心 vLLM 的 `DiffusionScheduler` 是给文本扩散模型用的。

## 课后练习

- 题库第 38–50 题。
- 动手（可选）：用离线接口 `vllm.LLM(...)` 加载一个小模型（如 Qwen3-0.6B），设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`，在 `Scheduler.schedule` 和 `FlashAttentionImpl.forward` 上打断点，观察 `query_start_loc` 和 `slot_mapping`。
- 动手（可选）：同一模型分别用默认配置和 `--enforce-eager` 启动，比较单请求 decode 的每 token 时间。

## 延伸阅读

- vLLM 文档：Architecture Overview、torch.compile integration、CUDA Graphs。
- Fedus et al., *Switch Transformers*, 2022；DeepSeek-AI, *DeepSeek-V2*、*DeepSeek-V3*, 2024.
- Wang et al., *Qwen2-VL*, 2024；Qwen3-VL 技术报告。
- *vLLM-Omni*, arXiv:2602.02204.
- Nano-vLLM 仓库（MIT 许可）。
- 教材 `vllm-series/01-request-lifecycle/07-moe.md` 至 `11-code-walkthrough.md`。
