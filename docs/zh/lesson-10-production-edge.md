# 第 10 讲　生产运维与端侧推理
> [English](../en/lesson-10-production-edge.md) | 中文

| 项目 | 内容 |
|---|---|
| 时长 | 约 60 分钟 |
| 前置知识 | 第 1 讲（Roofline）、第 4–5 讲（前缀缓存、调度）、第 7 讲（量化） |

## 学习目标

1. 盘点我们现有 vLLM 服务的运维状况，说出最需要改的三件事。
2. 写出一个可用于生产的容器启动命令，知道 Kubernetes 部署的要点。
3. 知道该监控哪些指标，为什么 GPU 利用率不是好的扩缩容依据。
4. 解释前缀感知路由为什么比轮询好。
5. 用我们的实测数字做一次容量规划。
6. 列出推理服务的安全清单。
7. 用“权重字节 ÷ 带宽”估算端侧设备的 decode 速度，选择运行时，设计可复现的评测。

## 课堂流程

| 时间 | 内容 |
|---|---|
| 0–8 分钟 | 现状盘点 |
| 8–20 分钟 | 容器与 Kubernetes |
| 20–32 分钟 | 观测指标；扩缩容与负载均衡 |
| 32–42 分钟 | 容量规划；安全清单 |
| 42–57 分钟 | 端侧推理：原理、运行时、评测 |
| 57–60 分钟 | 系列总结 |

---

## 1. 盘点一个初版部署

手工用脚本拉起的初版 vLLM 部署，常见状态如下：

| 项目 | 常见状态 | 评价 |
|---|---|---|
| 启动方式 | 脚本中 `exec vllm serve ...` | 能用；没有进程守护，崩溃后不会自动重启 |
| 监听地址 | `--host 0.0.0.0` | 对所有网卡开放 |
| 鉴权 | 未设置 `--api-key` | **任何能访问该端口的机器都可以调用** |
| 离线运行 | `HF_HUB_OFFLINE=1`，模型在本地目录 | 好 |
| 版本固定 | 独立 venv，固定 vLLM 版本 | 好 |
| 监控 | `/metrics` 可用，未接入 Prometheus | 有数据，没有面板和告警 |
| 日志 | 写到启动脚本重定向的位置 | 需要固定位置并轮转 |

**最需要改的三件事**：① 加鉴权（`--api-key`，或只监听内网地址并在前面加网关）；② 用 systemd 或容器重启策略守护进程，并确定日志位置；③ 把 `/metrics` 接入 Prometheus，对排队数、首 token 时间 P99 和 `finished_reason=length` 设置告警。

## 2. 容器与 Kubernetes

### 2.1 容器

官方镜像 `vllm/vllm-openai:<版本>` 的入口就是 OpenAI 兼容服务器，参数与 `vllm serve` 相同。

```bash
docker run --gpus '"device=0"' --ipc=host -p <宿主端口>:8000 \
  -v /path/to/models:/models:ro \
  -v vllm-cache:/root/.cache/vllm \
  -e HF_HUB_OFFLINE=1 \
  vllm/vllm-openai:v0.32.0 \
  --model /models/Qwen3-VL-8B-Instruct --served-model-name Qwen/Qwen3-VL-8B-Instruct \
  --max-model-len 16384 --gpu-memory-utilization 0.85 --api-key "$VLLM_API_KEY"
```

要点：

- **固定版本标签**，不要用 `latest`；镜像的 CUDA 版本要与宿主机驱动兼容。（标签写法以 Docker Hub 实际标签为准。）
- **共享内存**：多进程依赖 `/dev/shm`，加 `--ipc=host` 或足够大的 `--shm-size`。
- **编译缓存持久化**：把 `~/.cache/vllm` 挂成卷。我们首次编译用了 24 秒，命中缓存只要 0.5 秒（第 6 讲）。

### 2.2 Kubernetes

- **资源**：`nvidia.com/gpu: 1`（需要 NVIDIA device plugin 或 GPU Operator）；`/dev/shm` 用 `emptyDir: {medium: Memory}`。
- **探针**：`/health` 在引擎就绪后才返回成功，适合做存活和就绪探针；不能只检查端口是否打开。启动探针要预留足够时间：我们的服务从启动到就绪约 47 秒，大模型可能要几分钟。
- **模型存储**：PVC 或节点本地盘预热，避免每次拉起 Pod 都下载模型。
- **滚动更新**：新 Pod 就绪后再摘除旧 Pod；设置优雅退出时间，让进行中的请求完成。
- **生态工具**：vLLM production-stack、llm-d、KServe 等。小规模直接用 Deployment + Service 即可。

## 3. 观测与扩缩容

### 3.1 该看哪些指标

`/metrics` 输出 Prometheus 格式。0.32 的实际指标名：

| 指标 | 含义 | 告警思路 |
|---|---|---|
| `vllm:num_requests_running` / `num_requests_waiting` | 运行中 / 排队请求数 | 排队持续大于 0：容量不足 |
| `vllm:kv_cache_usage_perc` | KV 块使用率 | 持续大于 90%：可能抢占 |
| `vllm:num_preemptions_total` | 抢占次数 | 增长：KV 不够 |
| `vllm:time_to_first_token_seconds` | 首 token 时间直方图 | P99 超出 SLO |
| `vllm:inter_token_latency_seconds` | token 间隔直方图 | P99 超出 SLO |
| `vllm:request_prefill_time_seconds` / `request_decode_time_seconds` | 两阶段耗时 | 判断瓶颈在哪个阶段 |
| `vllm:prefix_cache_queries_total` / `prefix_cache_hits_total` | 前缀缓存 | 命中率骤降：提示词结构被改动 |
| `vllm:request_success_total{finished_reason=...}` | 按结束原因计数 | `length` 增多：输出被截断（我们累计 17 次） |
| `vllm:prompt_tokens_total` / `generation_tokens_total` | token 计数 | 成本核算 |

再加上 GPU 层面（DCGM exporter：显存、功耗、温度）和业务层面（JSON 解析失败率、人工复核率）的指标。三层指标都有，才能定位问题出在哪一层。

### 3.2 扩缩容

- **GPU 利用率不是好指标**：decode 受带宽限制时，利用率也显示很高，实际在等显存（第 1 讲）。更合适的是排队数、KV 使用率，或首 token 时间、每 token 时间的 P99。
- **冷启动**：新副本从启动到就绪需要几十秒到几分钟。突发流量要靠预留余量和排队限流应对；延迟敏感的服务通常保留至少 1 个副本。

### 3.3 负载均衡：前缀感知路由

普通的轮询会把相同前缀的请求打散到不同副本，降低前缀缓存命中率（第 4 讲）。**前缀感知 / KV 感知路由**（按前缀哈希做一致性路由，或参考各副本的缓存和队列状态）能显著提高命中率。它与会话粘滞的区别：会话粘滞只照顾同一用户的多轮对话；前缀感知路由让共享系统提示词的不同用户也能命中同一副本的缓存。

## 4. 容量规划：用我们的数字算一遍

已知（实测）：平均输入 1,751 token、输出 167 token；单请求端到端约 2.3 s；KV 容量 55,568 token；`max_num_seqs` 24。

1. **单副本并发上限**：KV 允许的并发 ≈ 55,568 ÷ (1,751 + 167) ≈ 29；再受 `max_num_seqs` 限制 → 24。
2. **单副本吞吐上限（粗估）**：并发 24 时每步 decode 略变长，设每步 15 ms（需实测），167 个 token 约 2.5 s，加上 prefill 和排队，单请求约 3 s → 约 24 ÷ 3 ≈ 8 请求/秒。
3. **副本数**：峰值 20 请求/秒 → 至少 3 个副本，加 30% 余量 → 4 个副本。
4. **验证**：用 `vllm bench serve` 按真实的长度分布压测，找出满足 SLO 的最大请求率。

第 2 步是估算，误差可能很大，必须以压测为准。这套算法的价值在于：知道每个数从哪里来，压测结果出来后能看出哪一项估错了。

## 5. 安全清单

- 设置 `--api-key`，或只监听内网地址，在前面加网关做鉴权。
- 不要把推理服务端口直接暴露到公网；生产环境用反向代理（TLS、鉴权、限流、审计日志）。
- 多租户时用 `cache_salt` 隔离前缀缓存，防止通过首 token 时间推测其他租户的提示词。
- `--trust-remote-code` 会执行模型仓库里的 Python 代码，只对可信来源开启。
- 请求日志注意脱敏：提示词中可能有业务数据或个人信息。
- 对外接口设置并发上限、请求超时和 `max_tokens` 上限。

## 6. 端侧推理：约束变了，原理没变

模型要跑在工控机、Jetson、笔记本或手机上时，显存小、带宽低、功耗和散热受限。第 1 讲的结论在这里**更加成立**：单用户 decode 几乎完全受内存带宽限制。

```text
每 token 时间下限 ≈ 模型权重字节数 ÷ 内存带宽
```

| 设备（公开规格） | 内存带宽（约） | 4 位 8B 模型（约 4.5 GB）的下限 |
|---|---|---|
| RTX 5090（参照） | 1,792 GB/s | 约 2.5 ms/token |
| Jetson AGX Orin 64GB | 204.8 GB/s | 约 22 ms/token |
| Apple M 系列（基础款到 Ultra） | 约 70–800 GB/s | 约 6–65 ms/token |
| 旗舰手机（LPDDR5X） | 约 60–80 GB/s | 约 60–75 ms/token |

端侧推理的第一原则：**减少每个 token 要读的字节数**。手段是更小的模型、更低位的量化（第 7 讲），以及投机解码（第 8 讲；单用户、批大小为 1 时，闲置算力最多，收益最大）。

### 6.1 常用运行时

| 运行时 | 特点 | 典型硬件 |
|---|---|---|
| llama.cpp（GGUF） | C/C++，CPU/GPU 混合，多种 k-quant | 几乎所有平台 |
| Ollama | 基于 llama.cpp 的本地服务封装，带模型管理 | 桌面、服务器（我们的流水线 VL 就在用） |
| MLC-LLM | 基于 TVM 编译 | 手机、浏览器（WebGPU） |
| ExecuTorch | PyTorch 官方端侧运行时 | 手机、嵌入式 |
| ONNX Runtime（GenAI） | 跨平台 | Windows、移动端 |
| TensorRT-LLM | NVIDIA 优化 | Jetson 等 NVIDIA 设备 |
| OpenVINO | Intel CPU/GPU/NPU | Intel 平台 |
| MLX / Core ML | Apple 芯片 | Mac、iPhone |

用 Ollama 以 GGUF Q4_K_M（平均每参数约 5.6 位，见第 7 讲第 6 节）服务流水线的 VL 问答，本身就是一种“类端侧”部署。它与 vLLM 的对比正好概括本课程：Ollama 简单、量化省显存，适合低并发；vLLM 的连续批处理、分页 KV 和前缀缓存，要在大量请求同时到达时才显出优势。

### 6.2 端侧优化手段

- **量化**：Q4_K_M、Q5_K_M 等；手机 NPU 常用 INT8/INT4。同一个“Q4”名字在不同运行时里质量不同，必须分别评测。
- **模型选择**：在 1B–8B 区间，“较小的模型 + 较高位数”常常优于“较大的模型 + 极低位数”。
- **上下文与 KV**：限制上下文长度；KV 量化（如 llama.cpp 的 q8_0 KV）。
- **异构执行**：部分层放 GPU/NPU，其余放 CPU（llama.cpp 的 `-ngl`）；跨设备拷贝的开销要计入。
- **散热**：持续生成时设备会降频，第一分钟的速度往往高于稳态。

### 6.3 可复现的评测流程

1. **固定版本**：模型文件哈希、量化格式、运行时版本、编译选项、驱动或固件版本。
2. **固定硬件状态**：功耗模式（如 Jetson 的 `nvpmodel`）、频率、是否接电源、环境温度。
3. **固定负载**：同一组提示词（短输入和长输入），固定输出长度（例如强制 128 个 token），固定线程数和批大小。
4. **预热与稳态**：丢弃前几次运行；连续运行至少几分钟，分别报告初始值和稳态值。
5. **测量项**：首 token 时间、decode token/s、峰值内存、每 token 能耗、温度。
6. **重复与统计**：每个配置至少 5 次，报告中位数和波动范围。
7. **质量**：在同一组业务样本上与服务端基线对比。

## 7. 系列总结

回到第 1 讲的主线：**prefill 受算力限制，decode 受带宽限制。** 十讲内容都是对它的回应：

| 手段 | 怎样回应 | 第几讲 |
|---|---|---|
| KV Cache、GQA、MLA | decode 不重算历史，并让历史更小 | 2 |
| FlashAttention | 注意力少读写显存 | 3 |
| PagedAttention、前缀缓存 | 显存不浪费、算过的不再算 | 4 |
| 连续批处理、chunked prefill | 更多请求共享一次权重读取，用闲置算力做 prefill | 5 |
| CUDA Graph、torch.compile | 短步骤不再被 CPU 拖住 | 6 |
| 量化 | 每次读更少的字节 | 7 |
| 投机解码 | 读一次权重确认多个 token | 8 |
| 并行与 PD 分离 | 多卡分工，两种瓶颈分开处理 | 9 |
| 运维与端侧 | 在真实约束下把以上手段用对 | 10 |

## 要点回顾

- 初版部署最需要的三件事：鉴权、进程守护与日志、监控告警。
- 就绪探针用 `/health`；编译缓存要持久化。
- 扩缩容看排队和延迟分位数，不看 GPU 利用率；负载均衡用前缀感知路由。
- 容量规划：KV 并发上限 → 单副本吞吐 → 副本数 → 压测验证。
- 端侧：每 token 下限 = 权重字节 ÷ 带宽；先估算，再选模型和量化，再做可复现评测。

## 课后练习

- 题库第 73–74 题。
- 计算：如果改用 W4A16 量化，单副本的 KV 并发上限是多少？
- 计算：在 Jetson AGX Orin 上跑我们 Ollama 的 Q4_K_M 模型（6.14 GB），decode 下限是多少？
- 动手（可选）：在测试实例上加 `--api-key`，用 Prometheus 抓取 `/metrics`，画出首 token 时间 P99 和排队数两条曲线。

## 延伸阅读

- vLLM 文档：Deployment（Docker、Kubernetes）、Production Metrics、Security。
- vLLM production-stack、llm-d、Kubernetes Gateway API Inference Extension。
- llama.cpp 与 GGUF 规范；MLC-LLM、ExecuTorch、TensorRT-LLM、OpenVINO、MLX 官方文档。
- 教材 `vllm-series/06-production-ops.md`、`07-edge-inference.md`。
