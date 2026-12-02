# Lesson 8 — Speculative Decoding: Trade Idle Compute for Bandwidth

> English | [中文](../zh/lesson-08-speculative-decoding.md)

| Item | Details |
|---|---|
| Length | About 60 minutes |
| Prerequisites | Lesson 1 (decode is bandwidth-bound), Lesson 5 (scheduling) |

## Learning objectives

1. Explain the "draft + verify" flow and why one forward pass can verify several tokens.
2. Explain why corrected rejection sampling keeps the output distribution exactly that of the original model.
3. Estimate tokens advanced per step from the acceptance rate α and draft length k.
4. Compare drafting methods: separate draft model, n-gram, Medusa, EAGLE, MTP and others.
5. Judge when speculative decoding gives no gain or even slows things down.
6. Design a speculative-decoding experiment for our workload.

## Class plan

| Time | Content |
|---|---|
| 0–10 min | Motivation and the basic flow |
| 10–25 min | Rejection sampling and speedup |
| 25–45 min | Drafting methods: Medusa, EAGLE, MTP, n-gram |
| 45–55 min | Performance limits; how to try it on our workload |
| 55–60 min | Recap |

---

## 1. Motivation

Each decode step reads all the weights yet produces only 1 token (Lesson 1), leaving most of the GPU's compute idle. Can we **read the weights once and confirm several tokens**, with an output distribution exactly the same as the original model's?

## 2. The basic flow: draft + verify

1. **Draft**: a cheap method guesses the next k tokens: d₁…d_k.
2. **Verify**: send [current sequence, d₁, …, d_k] to the target model in one go. These k tokens are known, so their positions can be computed in parallel like a prefill (the causal mask ensures each position sees only what precedes it); one forward pass yields the target distributions at k+1 positions.
3. **Accept**: check drafts left to right, accepting up to the first rejection; at the rejected position (or position k+1 if all are accepted), the target distribution supplies one token.

So each verification **advances at least 1 token** (same as ordinary decode) and at most k+1. That verification step reads the weights once and computes k+1 tokens; since decode is bandwidth-bound anyway, the extra compute is nearly free.

![A real speculative-decoding trace](../figures/l6-specdec-trace.png)

*Figure 8-1. A real generation trace: each row is one forward pass of the target model. Green tokens were proposed by the draft model and accepted, red ones were rejected drafts, and blue ones are the target model's corrections at the rejected position. Many rows advance several tokens at once. Source: Leviathan et al., Fast Inference from Transformers via Speculative Decoding, ICML 2023 (arXiv:2211.17192), CC BY 4.0.*

## 3. Why the output distribution doesn't change

Let the draft distribution be q and the target distribution p. For a draft token x:

- accept with probability min(1, p(x)/q(x));
- if rejected, resample a token from the normalized max(0, p − q).

One can prove that tokens produced this way follow p exactly. With greedy decoding (temperature = 0), the rule reduces to "accept the draft token if it equals the target model's argmax".

So "unchanged quality" for speculative decoding is a strict statement about distributions; unlike quantization, it introduces no approximation, and draft quality only affects speed. (Small floating-point differences from changed computation shapes still exist in real systems, just as with prefix caching in Lesson 4.)

## 4. How much faster

If each draft token is accepted with probability α (assumed independent) and k tokens are drafted, the expected tokens advanced per verification is

```text
E[advance] = (1 − α^(k+1)) / (1 − α)
```

With α = 0.8 and k = 4, that is about 3.4.

![Expected tokens advanced](../figures/l6-specdec-alpha-tokens.png)

*Figure 8-2. Expected tokens advanced per iteration versus acceptance rate α, where γ is the draft length. Higher α and larger γ advance more, but the gain from larger γ diminishes. Source: Leviathan et al., 2023 (arXiv:2211.17192), CC BY 4.0.*

![Speed and compute](../figures/l6-specdec-arith.png)

*Figure 8-3. Solid lines are speedup; dotted lines are the multiple of total compute. Larger γ may be faster, but more compute is wasted on rejected drafts. Source: as above, CC BY 4.0.*

Actual speedup = expected advance ÷ (time of one verification step + drafting time, in units of one ordinary decode step). **Bigger k is not always better**: draft i is accepted only if all i−1 before it were, so later drafts' marginal value decays as α^i, while verification cost grows linearly with k. The best value is commonly between 2 and 6.

## 5. Drafting methods

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2401.15077](https://arxiv.org/abs/2401.15077).*

*Figure 8-4. Four ways to draft: a separate draft model (speculative sampling), Medusa heads, Lookahead (n-gram based) and EAGLE (autoregression at the feature level). Source: Li et al., EAGLE, ICML 2024 (arXiv:2401.15077).*

| Method | Where drafts come from | Training needed? | Good for | `method` in vLLM 0.32 |
|---|---|---|---|---|
| Separate draft model | A small model with the same vocabulary | Usually an off-the-shelf small model | General use | `draft_model` |
| N-gram / prompt lookup | Find a span in the prompt matching the current ending and copy what follows | No | Summaries, rewriting, code editing, RAG — tasks that copy a lot from the input | `ngram` |
| Suffix decoding | A suffix tree over the prompt and past outputs | No | Agents, repetitive multi-turn tasks | `suffix` |
| Medusa | Extra heads on the last hidden state predicting +1, +2, …; a tree of candidates verified at once | Train the heads | No separate draft model to maintain | `medusa` |
| EAGLE / EAGLE-3 | A light layer that autoregresses on the target model's features | Train the draft layer | High acceptance on general tasks; current mainstream | `eagle`, `eagle3` |
| MTP | A multi-token-prediction module trained with the model (e.g. DeepSeek-V3) | Built into the model | Models with native MTP | Various `*_mtp` |

### 5.1 Medusa: multiple heads + tree attention

![Medusa architecture](../figures/l6-medusa.png)

*Figure 8-5. Medusa adds several "Medusa heads" on top of the original model's last hidden state; head i predicts the i-th following token. The top candidates of each head combine into a tree. Source: Cai et al., Medusa, ICML 2024 (arXiv:2401.10774), CC BY 4.0.*

![Tree attention](../figures/l6-medusa-tree.png)

*Figure 8-6. Tree attention: the candidate tree is flattened into one sequence, and a special attention mask (checks on the right) ensures each candidate token sees only its own ancestors. One forward pass then verifies the whole tree. Source: as above, CC BY 4.0.*

### 5.2 EAGLE: drafting at the feature level

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2401.15077](https://arxiv.org/abs/2401.15077).*

*Figure 8-7. EAGLE's draft module (FeatExtrapolator) reads the target model's second-to-last-layer features and the sampled tokens, autoregressively predicts the next feature, and uses the target model's LM head to get tokens. Source: Li et al., 2024 (arXiv:2401.15077).*

> *Figure not reproduced in the public edition (licence does not allow redistribution); see the original paper, [arXiv:2401.15077](https://arxiv.org/abs/2401.15077).*

*Figure 8-8. Why the sampled token is also fed to the draft module: after the same feature f_I, either "am" or "always" may be sampled, and the next feature differs accordingly. Features alone can't tell the two cases apart. Source: as above.*

EAGLE gets higher acceptance than a separate small model because it predicts directly from the target model's high-level features, so the draft and target "see" nearly the same information. EAGLE-2 uses dynamic draft trees; EAGLE-3 fuses features from several layers.

### 5.3 MTP vs Medusa

Medusa's heads are added to an already-trained model and trained separately, each predicting independently. MTP modules are trained together with the main model during pre-training and predict subsequent tokens in sequence, keeping the causal chain; acceptance is usually higher, but only models trained with MTP have them.

## 6. When it doesn't help, or even hurts

- **Large batches**: at high concurrency decode is already close to compute-bound, so verifying k extra tokens is no longer free. Public benchmarks consistently show speedup falling as concurrency rises, possibly below 1 at high concurrency. Speculative decoding mainly lowers **per-request latency**; when a service is saturated it often lowers total throughput.
- **Low acceptance**: open-ended creative writing and high-temperature sampling make draft and target distributions diverge.
- **Expensive drafts**: an oversized draft model eats the gains.
- **Feature interactions**: support for speculative decoding varies with structured output, multimodal inputs, some attention backends and quantization schemes; check the docs of your version and measure.

In vLLM V1, speculative decoding is folded into the token budget: a request verifying k drafts asks the scheduler for k+1 tokens (Lesson 5).

## 7. How to try it on our workload

Favorable conditions:

- Low concurrency (at most 3 requests have run at once), decode is about 90% of latency, and single-request decode is bandwidth-bound.
- The output is JSON whose field names all appear in the prompt's schema, so **n-gram / suffix** methods might get a useful acceptance rate. This is a **hypothesis to test**.

Experiment design (not on the production service — start a separate instance):

```bash
vllm serve /path/to/Qwen3-VL-8B-Instruct ... \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4}'
```

Compare k ∈ {2, 4, 6} against speculative decoding off, at concurrency 1 and 8, recording per-token time, acceptance rate (the spec-decode metrics in `/metrics`) and consistency of the JSON results.

## Recap

- Draft k tokens, verify in one forward pass; each verification advances at least 1 and at most k+1 tokens.
- Corrected rejection sampling keeps the output distribution exactly the target model's.
- E[advance] = (1 − α^(k+1)) / (1 − α); the marginal value of k diminishes.
- Drafting methods: separate model, n-gram, suffix, Medusa, EAGLE, MTP; the EAGLE family is the current mainstream.
- The gain comes from compute decode leaves idle; at high concurrency it disappears or turns negative.

## Exercises

- Question bank 65–67.
- Compute: with α = 0.6 and k = 2, 4 and 8, how many tokens are advanced on average? If a verification step is 20% slower than ordinary decode and drafting is free, what is the speedup in each case?
- Think: why do edge devices (single user) benefit from speculative decoding more easily than servers? (Lesson 10)

## Further reading

- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023; Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling*, 2023.
- Cai et al., *Medusa*, ICML 2024; Li et al., *EAGLE*, ICML 2024, plus EAGLE-2 and EAGLE-3.
- Saxena, *Prompt Lookup Decoding*, 2023; Oliaro et al., *SuffixDecoding*, 2024; DeepSeek-AI, *DeepSeek-V3 Technical Report* (MTP), 2024.
- Textbook `vllm-series/03-speculative-decoding.md`.
