# Figure sources and licenses · 图片来源与许可

**English.** Paper figures in this folder were taken from the source files the authors published on arXiv (images in the LaTeX source packages) or from arXiv's HTML versions, and only converted to PNG, with no changes to their content. `ours-*.png` are pages from this course's own Lecture 1 slide deck (text in Chinese); `ours-architecture.png` and `ours-time-split.png` were re-rendered with internal hostnames and ports removed.

**Scope of use**: this public edition only includes figures licensed CC BY / CC BY-SA, plus the course's own slides. Figures licensed under the "arXiv non-exclusive license" in the table below were licensed by their authors only for distribution by arXiv; **no right to redistribute them was granted**. If the course is ever published (public repository, public website, external training), remove those figures or redraw them with attribution. CC BY-NC / CC BY-NC-SA / CC BY-NC-ND figures restrict commercial use, and ND also forbids adaptation; assess them as well before any external use. In the table, "arXiv 非独占许可" = arXiv non-exclusive license, "本课程自制" = made for this course.

---

**中文。**

本目录中的论文插图取自 arXiv 上作者发布的源文件（LaTeX 源码包中的图片）或 arXiv HTML 版本，仅转换为 PNG，没有修改内容。`ours-*.png` 是本课程第 1 讲演示稿的页面，属于本课程自制内容。

**使用范围**：这些插图用于公司内部培训。下表中许可为 “arXiv 非独占许可” 的插图，作者只授权 arXiv 分发，**没有授予转载权**；课程资料如果要公开发布（公开仓库、公开网站、对外培训），请删除这些插图，或者按原图重绘并注明出处。CC BY-NC / CC BY-NC-SA / CC BY-NC-ND 的插图限制商业用途，ND 还禁止改编，对外使用前同样需要评估。

| 文件 | 论文 | arXiv | 许可 |
|---|---|---|---|
| l1-memory-distribution、l3-baseline-memory、l3-pagedattention、l3-block-table、l3-multi-seq、l3-share-prompt、l3-vllm-system | Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023 | 2309.06180 | CC BY 4.0 |
| l1-medusa-roofline-a100、l6-medusa、l6-medusa-tree | Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, ICML 2024 | 2401.10774 | CC BY 4.0 |
| l2-gqa | Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, EMNLP 2023 | 2305.13245 | CC BY 4.0 |
| l4-omni-arch、l4-omni-model | *vLLM-Omni: Fully Disaggregated Serving for Any-to-Any Multimodal Models*, 2026 | 2602.02204 | CC BY 4.0 |
| l5-quant-scheme、l5-smooth-intuition、l5-smooth-transform、l5-act-weight-dist | Xiao et al., *SmoothQuant*, ICML 2023 | 2211.10438 | CC BY 4.0 |
| l5-gptq-procedure | Frantar et al., *GPTQ*, ICLR 2023 | 2210.17323 | CC BY 4.0 |
| l6-specdec-trace、l6-specdec-alpha-tokens、l6-specdec-arith | Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023 | 2211.17192 | CC BY 4.0 |
| l8-distserve-interference、l8-distserve-teaser、l8-distserve-arch | Zhong et al., *DistServe*, OSDI 2024 | 2401.09670 | CC BY-SA 4.0 |
| ours-* | 本课程第 1 讲演示稿（`lecture01/`） | — | 本课程自制 |

`_sources.json` 记录了每张图在论文源码包中的原始文件名，便于核对。