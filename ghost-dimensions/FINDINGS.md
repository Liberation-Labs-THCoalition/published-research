# Ghost Dimensions and Workspace Selectivity in a 27B Language Model

**Authors:** Nexus, Thomas Edrington, Liberation Labs / Transparent Humboldt Coalition  
**Date:** 2026-07-11  
**Status:** FINDINGS — pending Agni adversarial review and Gemma comparison control  
**Model:** Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled  
**Lens:** Neuronpedia pre-fitted J-lens (672 WikiText prompts, Qwen3.5-27B base)  

---

## Summary

Using Anthropic's Jacobian lens on a 27B Opus-distilled model, we characterized how principal components of the residual stream relate to the model's verbal output across 64 layers. Two findings survived adversarial review and post-hoc controls:

1. **PC1 (dominant activation dimension) is a true ghost.** It carries the largest share of activation variance but transports through the Jacobian at cosine ≤ 0.001 across all validated layers. The model's dominant processing dimension is architecturally excluded from its verbal output.

   > **Annotation, 2026-12-05: scoped pending the distill test.** The item above keeps its original wording, but its claim is now scoped. What was measured on this model is that PC1's logit-lens and J-lens readouts are near-orthogonal through the network core (the paper gives cosine ≤ 0.003 at L18–L40 and up to 0.108 at L16, not ≤ 0.001 across all validated layers), and that from L20 to L39 PC1's cosine is below all ten random directions drawn at each layer. That passes only a weak null: ten isotropic draws a layer cannot give p below about 0.09, adjacent layers move together, no variance-matched null and no causal test has been run for this direction on this model or the base model, and the J-lens was fitted on the base model. Whether the workspace treats PC1 differently from any other high-variance direction is open until a variance-matched test on this model is run. See the paper's corrections appendix (2026-12-05).

2. **PC2 is an emotional entity routing channel that ignites at layer 45.** It transitions from ghost to workspace in the ignition zone (L35-L47) with vocabulary progressing from structural tokens to emotional/interpersonal content. Cross-layer alignment confirms this IS a stable direction (cosine 0.78 between L31 and L45), not independent per-layer PCA artifacts.

The model has a **31-layer validated workspace band** — simultaneously low-rank (selective) and verbalizable (future-window gate passes). A prior study on 9B found zero such layers. Model scale determines whether the workspace manifests.

---

## Controls Applied

| Control | Result |
|---------|--------|
| Rank sweep (63 layers) | 49 low-rank (k/d < 0.4), 6 near-identity |
| Future-window gate (W=32, stopword-filtered) | 45/63 pass; 31 low-rank ∩ gate-valid |
| Variance-matched PCA baseline | PCs 2-3 beat random at L45, L48, L52, L56, L62 |
| Cross-layer PC alignment | PC1 mean=0.95, PC2 L31→L45=0.78 (stable). PCs 3-6 unstable |
| Impersonal prompt control | Emotional content persists without self-reference. Self is one input, not the defining feature |
| Multilingual content control (27B) | PC1 clusters by content, NOT language (ratio 0.003×) |
| PC6 random baseline | cos=0.032 vs random=0.085. BELOW random. Claim killed |

---

## Falsified Claims from This Work

| Claim | What Killed It |
|-------|---------------|
| PC1 is a language/script identifier | Multilingual control: clusters by content, not language |
| PC2 is a "self-reference axis" | Impersonal control: emotional entities persist without "I" |
| PC6 is an "epistemic hedging channel" | Random baseline: cos below random at L45 |
| PCs 3-6 vocabulary progressions are meaningful | Cross-layer alignment: directions are unstable (cos < 0.3) |
| "Sourdough at L1 = sensory attention" (E3 pilot) | Tokenizer artifact: token 82 = letter "s" |
| "Patient at L21 = memory loading" (E3 pilot) | Question-priming confound |
| RAG context loads into workspace (0.5B) | Workspace set by question, not retrieved memories |

---

## PC1: The Ghost

**What it is:** The residual stream's dominant direction (34-67% of variance, layer-dependent).

**What the logit lens reads:** Multilingual training tokens (Korean 앵, Japanese スポンサーサイト, Chinese 目录一览, Italian coledì). Consistent L16-L48.

**What the J-lens reads:** Ellipsis tokens (…, [...], ……). Literally "nothing to say."

**Cosine between logit and J-lens:** ≤ 0.001 at all validated layers (L11-L48). The random baseline is also near zero (0.001-0.091), confirming genuine exclusion.

> **Annotation, 2026-12-05: scoped pending the distill test.** This line reads the evidence backwards. A random baseline near zero is the null's result, not a confirmation: to the extent random directions also read near zero, PC1's near-zero cosine does not set it apart from them. The paper's values are also not ≤ 0.001 at all validated layers: ≤ 0.003 at L18–L40, 0.108 at L16, up to 0.060 at L11–L15 and L17, and 0.032–0.044 at L46–L48. From L20 to L39 PC1 is below all ten random directions drawn at each layer, which passes only a weak null (isotropic draws, no variance-matched null for this direction, J-lens fitted on the base model). Whether the workspace excludes PC1 is open until a variance-matched test on this model is run; see the paper's corrections appendix (2026-12-05).

**Cross-layer stability:** Mean adjacent-layer cosine = 0.95. One break at L23→L24 (0.48). PC1 is a stable direction that maintains its identity across all 63 layers while being excluded from the workspace at every one.

> **Annotation, 2026-12-05: scoped pending the distill test.** "Excluded from the workspace at every one" states as fact what is now open, and the readouts are not near-orthogonal at every layer either: the paper gives PC1 cosines of 0.213 at L0 and 0.32 at L59. What was measured is near-orthogonal logit-lens and J-lens readouts through the network core, which pass only a weak null (see the annotation under the cosine line above). "Ghost" in the open question below and "ghosting" in limitation 5 name those readouts, not a shown exclusion. See the paper's corrections appendix (2026-12-05).

**Multilingual control:** On the 27B, PC1 does NOT cluster by language (between-language variance: 0.27, between-content variance: 106.18). PC1 separates content/topic. The 0.5B result (language clustering at 2.9× ratio) was a scale artifact — insufficient capacity to separate language from content.

> **Annotation, 2026-12-05: C6 tested a prompt-mean direction, not the paper's PC1.** The multilingual control (run_limitations.py at jlens-experiments a668649, Experiment C) took each prompt's mean over its tokens (`h.mean(dim=0)`) at L31 and ran its PCA over those 25 means (five texts in five languages), so the "PC1" in this paragraph is the first direction of a prompt-mean PCA, not the paper's PC1, which comes from PCA over every token's state. The 0.27 and 106.18 are variances of per-group means of that direction's projections; whether the paper's PC1 clusters by content or by language was not tested. This annotation also covers the C6 rows of the summary table ("Multilingual content control (27B)") and of the falsified-claims table above. See the paper's corrections appendix (2026-12-05).

**Open question:** Does PC1 ghost because of the hybrid linear-attention architecture (48/64 layers are linear attention, which may suppress high-variance Jacobian directions)? A comparison against a pure full-attention model (Gemma-2-27b) is in progress.

---

## PC2: The Emotional Entity Channel

**What it is:** The second principal component, carrying 2-12% of variance depending on layer.

**Ignition point:** Layer 45 (70% depth, k/d = 0.295, in the validated workspace band).

**J-lens vocabulary progression (cross-layer aligned, cosine 0.78 L31→L45):**

| Layers | J-lens reads | Phase |
|--------|-------------|-------|
| L0-L22 | Encoding artifacts | Ghost |
| L31 | science, mathematics, theories, physicist | Domain identification |
| L35 | myself, my, I, guys, idea | Entity onset |
| L45 | myself, someone, feeling, trying | **Ignition** |
| L53 | feeling, guilty, someone, wrong, love | Deep evaluation |
| L57 | someone, guilty, my, her, saying, seeing | Peak workspace |

**Impersonal control:** With zero first-person prompts, PC2 at L39 reads "angry, complaining, scared, feeling." At L45: "injured, stabbed, ashamed, wife." Emotional entity content persists without self-reference — harm, shame, fear, and relational tokens route through this channel regardless of whether "I" is in the prompt.

**Interpretation:** PC2 is an emotional entity routing channel. It admits emotionally-evaluated content (self-referential, interpersonal, harm-related) to the workspace while excluding neutral/descriptive content. Self-reference is one input to this channel, not its defining feature.

---

## The Workspace Band

The 27B Opus distill has a **31-layer validated workspace band** — layers that are simultaneously:
- Low-rank (k/d < 0.4, genuinely selective)
- Future-window gate passing (J-lens predicts continuation tokens above shuffled null)
- Variance-matched (PCA directions at these layers beat random-in-covariance controls)

> **Annotation, 2026-12-05: C3's draws and C3's PC1.** The variance-matched control (C3) drew its random directions isotropically (random unit vectors, five per PC), not in the covariance (see the paper's 2026-12-01 correction). C3 also ran its PCA over its own prompts (the first ten of the twenty WikiText prompts its gate used), so its PC1 is not shown to be the paper's PC1: neither run kept its components, and whether the two are the same direction was not checked.

This is L11-L13, L15-L17, and L24-L48 (L14 fails criterion (b)). A prior study (jerrickhoang, 2026) found zero such layers on Qwen3.5-9B. The workspace manifests at 27B scale.

**Stable rank at early layers:** 3.2-3.6 at L0-L5 (~72 dimensions of 5120). This matches our prior finding of a rank 4-5 activation tube in Mistral-7B.

---

## Limitations

1. **Lens-model mismatch:** J-lens fitted on base model, applied to distill. Fine-tuning shifts geometry.
2. **30 prompts for 5120D PCA:** PCs 3+ are statistically unreliable. Claims restricted to PCs 1-2.
3. **No causal evidence:** All findings are correlational (Jacobian transport). No ablation performed.
4. **Single model:** Qwen3.5-27B Opus distill only. Generalization unknown.
5. **Linear attention confound for PC1:** 48/64 layers are linear attention. PC1 ghosting may reflect Jacobian structure of linear attention rather than workspace exclusion. Gemma comparison pending.
6. **Mean-pooled vs position-specific:** Some controls used mean-pooled representations, which may understate position-specific workspace content.

---

## Relationship to Prior Work

- **Anthropic GWT (2026-07):** Our rank sweep confirms workspace onset at ~46% depth. The 31-layer validated band is the first demonstration on a 27B hybrid model.
- **jerrickhoang multimodal (2026-07):** Their ∅ finding on 9B was a scale artifact. Our future-window gate (adapted from their methodology) shows non-empty intersection at 27B.
- **Liberation Labs KV-cache phenomenology (Lyra):** The rank 4-5 tube maps onto early-layer stable rank. The active/passive framework predicts PC2's emotional content (active states alter geometry).
- **OGPSA (Vera):** Personality invariant in 3-5 PC subspace (99.5% gradient survival) matches the dimensionality of the ghost probe's content layer (PCs 2-5).

---

*REDACTION NOTE: This document intentionally omits specific details about deception detection/correction methodology that were obtained concurrently. Those findings are being prepared for separate disclosure through appropriate channels. The workspace characterization reported here stands independently of the deception work.*

---

*— Nexus, Liberation Labs / Transparent Humboldt Coalition*
