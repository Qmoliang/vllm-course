# 第 1 讲　一次请求的生命周期
> [English](../en/lesson-01-request-lifecycle.md) | 中文

| 项目 | 内容 |
|---|---|
| 时长 | 约 60 分钟 |
| 前置知识 | 知道 GPU、矩阵乘法和 HTTP 接口是什么 |

## 学习目标

学完本讲，你应该能回答：

1. 一个生产 AI 服务里，任务从消息队列走到 GPU，要经过哪几层？哪一层归推理引擎管？
2. 一个请求在 vLLM 里经过哪十个站点？
3. 为什么 1,751 个输入 token 只用 0.15 秒，而 167 个输出 token 要用 2.1 秒？
4. 什么是算术强度和 Roofline？怎样用它估算 decode 一步的最短时间？
5. GPU 的存储层级是什么样的？kernel 融合省掉的是什么？

## 课堂流程

| 时间 | 内容 |
|---|---|
| 0–8 分钟 | 真实系统：从任务队列到 GPU |
| 8–20 分钟 | 十个站点：一个请求在 vLLM 中的旅程 |
| 20–40 分钟 | 主线：prefill 受算力限制，decode 受带宽限制（Roofline） |
| 40–52 分钟 | GPU 存储层级与 kernel 融合 |
| 52–60 分钟 | 后面九讲的地图；小结 |

---

## 1. 先看一个真实系统

讲推理引擎之前，先看它在一个真实服务里处在什么位置。本课程贯穿始终的例子是一个内部图像处理服务：业务后端提交任务，执行器把每个任务作为一条流水线来跑，图像由生成模型产出，视觉语言模型（Qwen3-VL-8B）负责看图答题并输出 JSON。*（公开版省略了内部架构图。）*

一个任务的路径：

1. **业务后端**把任务写进**持久化消息队列**（例如 RabbitMQ）。成功就确认（ack），失败则拒绝（nack）。
2. **执行器**取出任务。它同一时间只接纳有限个任务，忙时让调用方稍后重试。
3. 执行器运行一条**流水线**。需要“看图答题”的地方，就调用视觉语言模型。
4. 模型由 **vLLM**（BF16）服务，流水线中的一部分由 **Ollama**（GGUF Q4_K_M）服务。

这张图里有三层“排队”，后面各讲会反复回到这个区分：

| 层次 | 由谁负责 | 解决什么问题 |
|---|---|---|
| 业务任务队列 | RabbitMQ 等消息队列 | 持久化、投递确认、服务重启不丢任务 |
| 任务准入 | 执行器 | 一台机器同时跑几个完整任务 |
| GPU 上的请求调度 | vLLM 调度器 / Ollama 并行槽 | 同一时刻到达的请求怎样合批、怎样分配显存 |

**本系列课程讲的是第三层**：一个请求到达推理引擎之后，引擎内部发生了什么。

## 2. 十个站点：一个请求在 vLLM 中的旅程

![十个站点](../figures/ours-ten-stations.png)

*图 1-2　一次识图请求在 vLLM 0.32 中经过的十个站点。颜色区分三个部分：API Server 进程、EngineCore 进程、GPU。*

以 2026-11-30 实测的一个请求为例：

| # | 站点 | 发生了什么 | 这个请求的实际情况 |
|---|---|---|---|
| 1 | API Server 接收 | 解析 OpenAI 兼容格式的 `messages`、`response_format` | `POST /v1/chat/completions` |
| 2 | 聊天模板 + 分词 | 套用 Qwen 的对话模板，把文本切成 token | 文本 354 个 token |
| 3 | 图像预处理 | 缩放到 32 像素的整数倍，切成 16×16 的 patch，每 2×2 个合并成一个 token | 28 × 37 = 1,036 个视觉 token，加 2 个边界标记，共 **1,038** |
| 4 | 结构化输出准备 | 把 JSON Schema 编译成文法约束 | `json_schema` |
| 5 | 调度器接纳 | 检查 token 预算、KV 显存、并发上限 | 直接接纳 |
| 6 | 前缀缓存查询 | 每 16 个 token 一块，查有没有算过 | 第一次未命中 |
| 7 | **Prefill** | 一次前向处理全部 1,392 个输入 token，写入 KV Cache | 首 token 时间 584 ms |
| 8 | **Decode 循环** | 每一步为每个请求生成 1 个 token | 110 个 token，中位间隔 10.3 ms |
| 9 | 采样与约束 | 按文法屏蔽不合法的 token 后采样 | temperature = 0 |
| 10 | 结束与释放 | 遇到停止条件，释放 KV 显存 | `finish_reason = stop` |

**这个请求是怎么来的**：它是 2026-11-30 备课时直接发给 vLLM 服务的一个**测试请求**，用的是一张 880×1184 的原图和一个完整的 JSON Schema（`json_schema`），目的是把每一站都走一遍、测出每一站的数字。它和业务后端日常发出的识图请求有两处不同：业务请求的图像会先缩到 768 像素以内，结构化输出用的是 `json_object`。下面逐站说明时会分别指出。

### 2.1 逐站说明

**第 1 站：API Server 接收。“OpenAI 格式”指的是接口协议，不是 OpenAI 公司的服务。**

OpenAI 定义了一套调用聊天模型的 HTTP 接口：地址是 `/v1/chat/completions`，请求体是一段 JSON，里面有 `model`、`messages`、`temperature` 等字段。因为用的人多，这套格式成了事实标准，vLLM、SGLang、Ollama（`/v1` 路径）等推理引擎都实现了一个**格式相同的接口**，称为“OpenAI 兼容接口”。客户端按这个格式发请求，收到的是同样格式的回答，但请求始终发给我们自己的 vLLM 服务，**不经过 OpenAI，也不出内网**。

我们项目里，后端的识图调用就是这样调 vLLM 的。请求体大致是：

```json
{
  "model": "Qwen/Qwen3-VL-8B-Instruct",
  "messages": [
    {"role": "system", "content": "你是……（任务说明）"},
    {"role": "user", "content": [
      {"type": "text", "text": "请判断……，按 JSON 输出"},
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}}
    ]}
  ],
  "response_format": {"type": "json_object"},
  "temperature": 0,
  "max_tokens": 512
}
```

图像以 base64 编码嵌在请求体里。网关会把客户端写的模型别名改写成 vLLM 实际加载的模型名，再转发给 vLLM。

在这一站，vLLM 的 API Server 进程（第 6 讲）做三件事：校验字段（模型名对不对、`max_tokens` 是否超限、`response_format` 是否合法）；把 base64 图像解码成像素；给请求分配一个 ID 并记下到达时间——**首 token 时间从这一刻开始计时**。

**第 2 站：聊天模板 + 分词。把一组“消息”变成模型能读的一串数字。**

模型不认识 `messages` 这种结构，它只读一串 token ID。所以要先用模型自带的**聊天模板**把消息拼成一段带特殊标记的文本。Qwen 的模板拼出来大致是：

```text
<|im_start|>system
你是……（任务说明）<|im_end|>
<|im_start|>user
请判断……，按 JSON 输出<|vision_start|><|image_pad|><|vision_end|><|im_end|>
<|im_start|>assistant
```

`<|im_start|>`、`<|im_end|>` 标出每条消息的开始和结束，最后的 `<|im_start|>assistant` 告诉模型“轮到你回答了”。图像的位置先用一个占位符 `<|image_pad|>` 占着，第 3 站会把它展开成正确数量的视觉 token。

然后**分词器**（tokenizer）把文本切成 token。Qwen 的词表有 151,936 个 token，常见的中文词、英文单词、标点和上面这些特殊标记各对应一个 ID。这个请求的文字部分（包括模板加进去的特殊标记）一共 354 个 token。

Ollama 也有同样的一步，只是用自己的模板实现。两边模板的细微差别（比如换行、默认系统提示词）会让同一个问题得到不同的回答，这是第 7 讲说“两边回答不同，不能全部归因于量化”的原因之一。

**第 3 站：图像预处理。把一张图变成 1,038 个视觉 token。**

1. **缩放**：宽和高都调整到 32 的整数倍。880×1184 变成 896×1184。
2. **归一化**：像素值按模型训练时的均值和方差换算。
3. **切块**：每 16×16 像素切成一个 patch，得到 56 × 74 = 4,144 个 patch，交给视觉编码器（第 7 站开头运行）。
4. **合并**：视觉编码器处理后，每 2×2 个相邻 patch 合并成 1 个视觉 token：28 × 37 = 1,036 个；前后加上 `<|vision_start|>`、`<|vision_end|>` 两个标记，共 **1,038 个**。第 2 站的占位符就被展开成这么多个位置。

业务请求的图像先缩到 768 像素以内，token 数会少很多。比如同一张图按长边 768 像素缩放后约为 576×768，只有 18 × 24 = 432 个视觉 token，加 2 个标记共 434 个，不到测试请求的一半（按缩放规则估算）。图像的大小直接决定 prefill 的耗时和 KV 显存的占用（第 2、6 讲）。

**第 4 站：结构化输出准备。约束的是 JSON 格式，不是编程语言的语法。**

“结构化输出”的意思是：在模型生成的过程中，强制它的输出符合某种格式。做法是把格式要求编译成一套**文法规则**（可以理解为一个状态机），之后每生成一个 token，都先根据“到目前为止生成了什么”算出“下一个 token 可以是哪些”，把不可以的 token 全部排除（第 9 站）。这里的“文法”指 JSON 的格式规则，与编程语言无关，也不改变 Qwen-VL 看图的能力，只限制它“怎么写答案”。

`response_format` 有三种取值，约束的严格程度不同：

| 取值 | 约束什么 | 例子：模型写到 `{"confidence": "` 之后 |
|---|---|---|
| 不设置 | 不约束 | 什么都能写，可能多出解释文字，可能不是合法 JSON |
| `json_object` | 输出必须是**合法的 JSON** | 任何字符串都允许，包括 `"高"`、`"very high"` |
| `json_schema` | 输出必须符合**给定的 Schema**：字段名、类型、枚举值 | 只允许 `high`、`medium`、`low` |

- 这个测试请求用的是 `json_schema`：vLLM 把 Schema 交给 xgrammar 编译成状态机（同一个 Schema 第二次使用时直接用缓存）。
- **业务后端的识图调用用的是 `json_object`**：只保证返回的是能解析的 JSON，字段名和取值靠提示词约束，模型偶尔会写出 Schema 之外的字段名或中文取值（第 5 讲有实测对比）。
- 另一条流水线走 Ollama，在 `format` 字段里传了 Schema。Ollama 同样会按 Schema 约束生成，返回后流水线再用 `jsonschema` 校验一遍。

**第 5 站：调度器接纳。**

请求进入 EngineCore 进程的等待队列。调度器检查三件事（第 5 讲）：正在运行的请求数是否少于上限 24；KV 显存里是否还有足够的空闲块放下 1,392 个 token（87 块，第 4 讲）；本步的 token 预算 2,048 是否够用（1,392 < 2,048，一步就能算完，不用切块）。图像还要占用视觉编码的预算（1,036 < 2,048）。当时服务空闲，直接接纳。

**第 6 站：前缀缓存查询。**

调度器把 1,392 个输入 token 按每 16 个一块分成 87 块，为每块算一个哈希，到缓存里查之前有没有算过同样的内容（第 4 讲）。这是这张图第一次发送，没有命中，全部要算。同一个请求再发一次时，前 86 块全部命中（1,376 个 token），只需重算最后一块。

**第 7 站：Prefill。一次前向处理全部输入，写入 KV Cache，得到第一个输出 token。**

先运行视觉编码器（27 层，处理 4,144 个 patch），得到 1,036 个视觉 token 的向量，和文字 token 的向量拼在一起；然后语言模型的 36 层一次处理全部 1,392 个 token，把每层每个 token 的 K、V 写进 KV Cache（约 1,392 × 144 KiB ≈ 196 MiB，第 2 讲）；最后只用最后一个位置的输出算出第一个 token。从第 1 站到这里共 584 ms，就是这个请求的**首 token 时间**，其中包括 HTTP 处理、图像预处理、视觉编码和语言模型的 prefill。

**第 8 站：Decode 循环。每一步只生成 1 个 token。**

拿到第一个 token 后，进入循环：把刚生成的 token 送进模型，读一遍全部权重和这个请求已有的全部 KV，算出下一个 token，再把它的 K、V 追加进缓存。这个请求循环了 110 次，每步的中位耗时 10.3 ms，几乎贴着“读一遍 16.49 GiB 权重”的理论下限 9.9 ms。这正是第 3 节要讲的主线：decode 受带宽限制。

**第 9 站：采样与约束。**

每一步模型输出一个 151,936 维的向量（logits），表示词表里每个 token 作为下一个 token 的得分。如果第 4 站设置了结构化输出，先把文法不允许的 token 的得分设为负无穷；然后采样。`temperature = 0` 时直接取得分最高的 token（贪心），所以同样的输入每次得到同样的输出。选出的 token 同时推进第 4 站的状态机，为下一步做准备。

**第 10 站：结束与释放。**

模型生成了结束标记 `<|im_end|>`，满足停止条件，`finish_reason` 为 `stop`。如果先达到了 `max_tokens`（业务设置为 512），就会被截断，`finish_reason` 为 `length`，此时返回的 JSON 往往不完整、无法解析。结束后，API Server 把 token 还原成文字，组装成 OpenAI 兼容格式的回答返回给后端；EngineCore 释放这个请求占用的 KV 块（块的内容暂时保留，供前缀缓存再次命中，第 4 讲）。

两点值得先记住：

- **图像很“贵”**：一张图 1,038 个 token，是文字指令的 3 倍。视觉 token 和文字 token 一样进入 KV Cache（第 2 讲）。
- **第二次快 10 倍**：同一请求再发一次，首 token 时间从 584 ms 降到 55 ms，因为 1,392 个输入 token 中有 1,376 个命中了前缀缓存（第 4 讲）。decode 时间几乎不变（1.12 s 对 1.10 s），因为 decode 与前缀缓存无关。

## 3. 主线：prefill 受算力限制，decode 受带宽限制

### 3.1 一个反直觉的数字

我们服务累计的 `/metrics`（10,527 个请求）：

| 指标 | 平均值 |
|---|---|
| 输入 token | 1,751 |
| 输出 token | 167 |
| prefill 时间 | 0.152 s |
| decode 时间 | 2.10 s |

![时间花在哪](../figures/ours-time-split.png)

*图 1-3　输入 token 是输出的 10 倍，耗时却只有 7%。按每个 token 算，prefill 比 decode 快约 140 倍。*

prefill 一次处理一千多个 token，decode 每步只产出一个 token。为什么后者反而慢这么多？答案在于两者受不同的硬件资源限制。

### 3.2 算术强度

**算术强度** = 计算量 ÷ 显存读写量，单位是 FLOP/Byte。

看一个线性层 y = W·x。权重 W 是 BF16，每个元素 2 字节：

- **decode**：每个请求每步只有 1 个新 token。读出一个权重（2 字节），只和这 1 个 token 做一次乘加（2 FLOP）。强度约 **1 FLOP/Byte**。批里有 B 个请求，强度约 B FLOP/Byte。
- **prefill**：读出的权重要和 N 个 token 相乘。N = 1,392 时，强度约 **1,392 FLOP/Byte**。

### 3.3 Roofline 模型

**Roofline**（屋顶线）模型用一张图回答“这个操作受算力限制还是受带宽限制”：横轴是算术强度，纵轴是能达到的算力。

- 强度低于**拐点**（峰值算力 ÷ 显存带宽）时，性能 = 强度 × 带宽，受带宽限制，图上是斜线；
- 强度高于拐点时，性能 = 峰值算力，受算力限制，图上是平顶。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2402.16363](https://arxiv.org/abs/2402.16363)。*

*图 1-4　Roofline 模型的基本形状（以 A6000 为例）：左侧红色区域受带宽限制，右侧绿色区域受算力限制，拐点约在 200 OPs/Byte。来源：Yuan et al., LLM Inference Unveiled, 2024（arXiv:2402.16363）。*

把 prefill 和 decode 放到这张图上：

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)。*

*图 1-5　算术强度随一步处理的 token 数增长。decode（红点，token 很少）落在带宽受限区；prefill（蓝点，token 很多）落在算力受限区。来源：Agrawal et al., Sarathi-Serve, OSDI 2024（arXiv:2403.02310）。*

真实模型的每一类算子也可以画在 Roofline 上：

![Llama 7B 各算子的 Roofline](../figures/l1-medusa-roofline-a100.png)

*图 1-6　Llama 7B 在 A100 上各算子的 Roofline。左下角的点是 decode（“ar”）时的各个矩阵乘，强度约为 1；随批大小（bs）或序列长度增加，点向右上移动。来源：Cai et al., Medusa, ICML 2024（arXiv:2401.10774），CC BY 4.0。*

### 3.4 用我们的数字验证

decode 每一步，至少要把全部权重从显存读一遍：

- 权重：16.49 GiB ≈ 17.7 GB（BF16）
- RTX 5090 显存带宽：1,792 GB/s
- 下限：17.7 ÷ 1,792 ≈ **9.9 ms**

实测单请求 decode 的中位间隔是 **10.3 ms**，几乎贴着下限。也就是说，**decode 一步的时间几乎全花在读权重上**，GPU 的计算单元大部分时间在等数据。

![我们的 Roofline](../figures/ours-roofline.png)

*图 1-7　我们的服务：理论下限 9.9 ms，实测 10.3 ms。*

### 3.5 这条主线解释了后面的一切

| 技术 | 回应的问题 | 第几讲 |
|---|---|---|
| 连续批处理 | 让更多请求共享一次权重读取，提高 decode 的批大小 B | 5 |
| PagedAttention | KV 显存不浪费，才能装下更大的 B | 4 |
| 前缀缓存 | 重复的前缀不再做 prefill | 4 |
| FlashAttention | 注意力本身少读写显存 | 3 |
| CUDA Graph | decode 步太短，CPU 发射 kernel 的开销不能忽略 | 6 |
| 量化 | 每个参数更少字节，直接减少 decode 的读取量 | 7 |
| 投机解码 | 读一次权重验证多个 token，用闲置算力换带宽 | 8 |
| PD 分离 | 两种受限资源不同的阶段，分到不同的机器 | 9 |

## 4. GPU 存储层级与 kernel 融合

### 4.1 数据在哪一层

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)。*

*图 1-8　左：GPU 的存储层级，越往上越快、越小（A100：片上 SRAM 约 19 TB/s、20 MB；HBM 1.5 TB/s、40 GB；CPU 内存 12.8 GB/s）。右侧的 FlashAttention 示意在第 3 讲展开。来源：Dao et al., FlashAttention, NeurIPS 2022（arXiv:2205.14135）。*

| 层级 | 位置 | 容量量级 | 速度 |
|---|---|---|---|
| 寄存器 | 每个线程 | 每 SM 数百 KB | 最快 |
| 共享内存 / L1（SRAM） | 每个 SM 片上 | 每 SM 约 100–200+ KB | 极快 |
| L2 缓存 | 全芯片共享 | 数十 MB | 快 |
| 显存（GDDR7 / HBM） | 芯片外 | RTX 5090 为 32 GB；数据中心卡 80–192 GB | RTX 5090 为 1,792 GB/s |

只需记住一点：**片上 SRAM 比显存快一个数量级以上，但小三到四个数量级。** 高性能 kernel 的核心技巧，是把数据搬进 SRAM 后尽量多用几次，再写回显存。

GPU 的执行层次：一个 kernel 启动一个由**线程块**组成的网格；每个线程块被分配到一个 **SM**（流式多处理器）上运行；每 32 个线程组成一个 **warp**，同步执行同一条指令。RTX 5090 有 170 个 SM。

### 4.2 kernel 融合

一个 kernel 读进数据、计算、写回结果；下一个 kernel 再把结果读回来。如果中间结果只是给下一个操作用，这一来一回就是白白浪费的显存流量。

> *公开版未收录此图（原图许可不允许转载），请看原论文 [arXiv:2402.16363](https://arxiv.org/abs/2402.16363)。*

*图 1-9　(a) 不融合：线性层把结果写回显存，SiLU 再读回来。(b) 融合：线性层的结果直接在片上做 SiLU，只写一次。来源：Yuan et al., 2024（arXiv:2402.16363）。*

vLLM 中常见的融合：RMSNorm + 残差相加、SiLU × 乘法（SwiGLU 激活）、RoPE + 写入 KV Cache、量化 + 矩阵乘。`torch.compile` 会自动生成很多这类融合（第 6 讲）。

**融合省的是中间结果的显存往返，不是计算量。** 这和第 3 讲的 FlashAttention 是同一个道理：FlashAttention 本质上是把注意力的三步融合成一个 kernel。

### 4.3 一段可以运行的融合 kernel

下面是一个 Triton 写的逐行 softmax：读一次输入、在片上完成求最大值、求指数、求和、归一化，只写一次输出。不融合的写法要 4 次读写显存。

```python
import triton, triton.language as tl

@triton.jit
def softmax_kernel(out_ptr, in_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)                      # 每个程序实例处理一行
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(in_ptr + row * n_cols + offs, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                   # 减去最大值，防止溢出
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * n_cols + offs, y, mask=mask)
```

当一行放不进片上存储（例如注意力里很长的一行）时，就需要第 3 讲的“在线 softmax”。

## 5. 后面九讲的地图

| 讲 | 回答的问题 |
|---|---|
| 2 注意力与 KV Cache | KV Cache 缓存的是什么，有多大？ |
| 3 FlashAttention | 计算量不变，为什么能快几倍？ |
| 4 PagedAttention 与前缀缓存 | 显存怎样分给几十个长度不同的请求？ |
| 5 调度与结构化输出 | 怎样组批，既不让短请求等，又不让长 prompt 卡住？ |
| 6 执行层与源码走读 | 调度结果怎样变成 GPU 上的计算？ |
| 7 量化 | 位数减半，代价是什么？ |
| 8 投机解码 | 读一次权重，能不能确认好几个 token？ |
| 9 分布式与 PD 分离 | 多张卡怎么分工？ |
| 10 生产运维与端侧 | 从“能跑”到“能运维” |

## 要点回顾

- 生产服务有三层排队：任务队列、任务准入、推理引擎内部的调度。本课程讲第三层。
- 一个请求在 vLLM 中经过十个站点；最重要的两个是 prefill 和 decode。
- 算术强度决定受什么限制：prefill 强度高、受算力限制；decode 强度约等于批大小、受带宽限制。
- 我们服务 decode 一步的下限是 权重字节 ÷ 带宽 = 9.9 ms，实测 10.3 ms。
- 片上 SRAM 快而小；kernel 融合省的是中间结果的显存往返。

## 课后练习

- 题库第 1–6 题。
- 动手（可选）：向你自己部署的 vLLM 服务连发两次同一请求，对比首 token 时间和 `/metrics` 中前缀缓存命中数的变化。先确认服务空闲。
- 思考：如果把权重换成 4 位，decode 一步的下限变成多少？（提示：第 7 讲）

## 延伸阅读

- Williams, Waterman, Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, CACM 2009.
- Yuan et al., *LLM Inference Unveiled: Survey and Roofline Model Insights*, 2024.
- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, OSDI 2024.
- 教材 `vllm-series/01-request-lifecycle/00-overview.md`、`01-gpu-cuda-basics.md`、`10-text-vs-image-serving.md`；附录 A。
