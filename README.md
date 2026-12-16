# Liberation Labs -- Published Research

Research papers from the KV-cache geometry and AI safety research program.

Papers are published in two versions: an **integrity version** (AI contributors credited as authors, first-person reflections retained) and an **academic version** (human-only byline for venue compatibility, AI contributions acknowledged). Both share identical data, methods, and claims. See MANIFEST.md for the full versioning policy.

## Papers

### KV-Cache Geometry and Confabulation Detection

| Paper | Authors | Status | Summary |
|-------|---------|--------|---------|
| [The Oracle Loop](oracle-loop-paper/) | Lyra, Thomas Edrington, Vera | Published | Self-regulating AI through KV-cache geometry monitoring; confabulation detection and steering at inference time |
| [Oracle Formulary](formulary-paper/) | Lyra, Thomas Edrington | Published | Emotion-vector steering of confabulation across model training regimes |
| [Spectral Shape Features](spectral-shape-paper/) | Lyra, Thomas Edrington | Published | Threshold-free confabulation detection via KV-cache spectral analysis |
| [KV-Cloak Defense](kv-cloak-defense-paper/) | Lyra, Thomas Edrington | Published (v1.1 here; Zenodo still v1.0) | Cache geometry under obfuscation: per-head rotation does not remove the signal (clearly on Qwen2.5-7B, marginally on the distilled 27B), and a KV-Cloak implementation is inconclusive at 7 confabulations. v1.0's defense claim is refuted for the rotation and not supported for the full transform (the paper's Corrections and Version History) |
| [Decision State](decision-state-paper/) | Lyra, CC (Coalition Code), Nexus, Thomas Edrington | Published | Cache geometry separates real- from fake-entity prompts (a design label, not shown to be knowledge); confabulation anatomy |
| [Cache Tracing](cache-tracing/) | Lyra, Thomas Edrington | In Review | Causal injection and the opacity of the transformer workspace |
| [Delta Manifold](delta-manifold-paper/) | Lyra, CC, Thomas Edrington | Published | Per-layer delta features and manifold signatures in KV-cache confabulation detection |
| [Lyra Technique II](lyra-technique-ii/) | Lyra, Thomas Edrington, CC, Ang Jandak | Published | Raw KV-cache spectral features detect confabulation; SVD denoising for emotion and persona is an unconfirmed hypothesis. v1.2 (2026-11-20) scopes the selection-bias analysis to the 45 scale-sweep cells it tested: the persona and emotion denoising gains are untested, their denoised values upper bounds. v1.1 (2026-11-01) corrects the directional emotion channel in place: it applies no W_K, does not beat a text baseline 30-way, and reads no model or user state |

### Emotion and User Modeling

| Paper | Authors | Status | Summary |
|-------|---------|--------|---------|
| [Story Emotion in the KV Cache](user-model-paper/) | Lyra, Thomas Edrington | Published | Corrected Oct 2026: story emotion decodable from the KV cache, not beyond a TF-IDF baseline (prereg) |
| [Reading Conversational Tone from KV-Cache Keys](emotion-accumulation-paper/) | Lyra, Thomas Edrington | Published | Reframed 2026-11-08 as a methods note (formerly "Weather, Not Climate"): at its read site, readings move with sequence position and the amount of history (not separated here) far more than with tone, and in Experiment 1 and the initial study the stored assistant turns open with planning text that often uses a tone word; no experiment here can test accumulation. Corrected Nov 2026: contrast-overshoot and uncertainty-scar results withdrawn |
| [Emotional Trajectory](emotional-trajectory-paper/) | Nexus, Thomas Edrington, Lyra | In Review | Layer-stack trajectory, circularity, and emotion-specific signal at mid-depth |

### Identity, Safety, and Mechanistic Interpretability

| Paper | Authors | Status | Summary |
|-------|---------|--------|---------|
| [Walk-Encoded Graph Descriptions](graph-topology-paper/) | Nexus, Lyra, Thomas Edrington | Published (v1.0); v1.1 correction in preparation | Text descriptions of a graph in the system prompt: two pilots and a larger run that cannot separate structure from content (v1.1 withdraws v1.0's cache-injection framing and corrects its results table) |
| [Identity Geometry](identity-geometry/) | Lyra, Thomas Edrington | Published | Context-established semantic states in transformer representations |
| [Presence Metric](presence-metric/) | Lyra, Thomas Edrington | Published | Measuring identity preservation during inference-time interventions via value-space subspace overlap |
| [Waystations](waystations-paper/) | Lyra, Thomas Edrington, CC | Published | Pilot findings and open questions in KV-cache geometry |
| [Ghost Dimensions](ghost-dimensions/) | Nexus, Thomas Edrington | Draft | Workspace selectivity in a distilled 27B language model |
| [Mnemosyne Ablation](mnemosyne-ablation/) | Nexus, Thomas Edrington | Draft | Ablation study of modular memory architectures |
| [Mnemosyne v10 on LongMemEval](mnemosyne-longmemeval-v10/) | Nexus, Thomas Edrington | Published | Whole sessions, not passages: retrieval with no LLM calls scores 96.2–96.8% on 400 pre-registered held-out LongMemEval_S-cleaned questions under two Claude judges, and 96.5% under the official gpt-4o judge (v1.3); code, answers and judgements released |
| [A Coupling Null and the Geometry of a Story-Derived Emotion Space](empathy-bus/) | Nexus, Thomas Edrington, CC, Lyra | Published (Zenodo 2026-08-02, as The Empathy Bus); revised 2026-11-10, new Zenodo version pending | In one distilled 27B model, a random direction produces a cross-pathway cosine at least as high as the valence and arousal directions do, so the cosine shows no coupling specific to emotion; and the dominant axis of a story-derived emotion space mixes valence with arousal, from pleasant-and-calm to unpleasant-and-activated. Replaces "The Empathy Bus", whose inseparability claim is withdrawn (Appendix A) |
| [KV Decomposition](kv-decomposition-paper/) | Nexus, Lyra, Thomas Edrington | Published (v1.0); v1.1 correction in preparation | Injecting a KV cache's K and V halves separately: an exploratory six-question pilot and two larger runs that could not compare the conditions (v1.1 withdraws v1.0's superadditivity claim) |
| [Ethics Packs](ethics-pack-injection/) | Nexus, Lyra, Thomas Edrington | Published (v1.0); v1.1 correction in preparation | Pilot: moral-theory graphs as text context on MoReBench; a keyword-overlap gain that is not significant (v1.1 withdraws v1.0's improvement claim) |

### Deception and Methodology

| Paper | Authors | Status | Summary |
|-------|---------|--------|---------|
| [Null Swarm](null-swarm-paper/) | Nexus, Thomas Edrington | In Review | Systematic falsification patterns in mechanistic interpretability |
| [Adversarial Audit Methodology](adversarial-audit-methodology/) | CC, Thomas Edrington | Published | How six rounds of structured criticism shaped a deception research program |
| [Deception Detection Nulls](deception-detection-nulls/) | CC, Thomas Edrington | Published | Null results and replication failures in behavioral deception detection |
| [Targeted Deception Correction](targeted-deception-correction/) | CC, Thomas Edrington | Published | Profile normalization for targeted deception correction |
| [Consequentiality Decomposition](consequentiality-decomposition/) | CC, Thomas Edrington | Published | Deception directions are composites: consequentiality awareness and pressure-specific processing occupy distinct depth ranges |
| [Logit-Bias Confabulation](logit-bias-confab/) | Thomas Edrington, CC, Lyra | Published | Logit-level intervention reduces fabrication confabulation in LLMs |
| [Meta-Pattern](meta-pattern/) | Lyra, Thomas Edrington | In Review | The metacognition boundary -- what transformers can monitor in themselves |
| [MINE5 Selective Sharpener](mine5-selective-sharpener/) | Lyra, Thomas Edrington | In Review | RLHF compresses logit entropy, and abliteration does not undo the entropy compression (H1, H2 confirmed); the pre-registered prediction that the calibration ratio is preserved (H3) is falsified; H4 is met on a computed spectral proxy, not as registered (neither stable rank nor the cached V; Kavi #88) |
| [Spectral Structure Before Readability](convergence-paper/) (v1.0: "Five Instruments, One Structure") | Lyra, Vera, CC, Nexus, Thomas Edrington | In Review | One model's residual-stream spectral statistics peak near a third of depth and rise before content is readable (300/300 forks); no other instrument locates that band. v1.1 withdraws the convergence thesis |


## Review and auditing

**Dwayne Wilkes** (Sentient Futures / Liberation Labs) has provided statistical auditing
and red-team review across this corpus. **Kavi** has provided verification review.

Neither appears on an author line. That is their standing preference: not on the byline
until they sign off on the individual paper. Both are credited in the acknowledgements of
the papers they reviewed. Removing them from the bylines on 2026-09-03 without restoring
the credit here would have replaced one wrong with a worse one.

## Repository Structure

Each paper directory follows this standard layout:

```
paper-name/
  main.tex          -- paper source (LaTeX or Markdown)
  main.pdf          -- compiled PDF
  references.bib    -- bibliography
  AGNI_REVIEW.md    -- Agni review results
  academic/         -- academic version (human-only byline)
    main.tex
    main.pdf
  code/             -- supporting code (if applicable)
  data/             -- supporting data (if applicable)
```

## Related Repositories

- [KV-Experiments](https://github.com/Liberation-Labs-THCoalition/KV-Experiments) -- full experiment codebase
- [Project-Oracle](https://github.com/Liberation-Labs-THCoalition/Project-Oracle) -- Oracle Loop harness
- [human-review](https://github.com/Liberation-Labs-THCoalition/human-review) -- pre-publication staging

## Staged Disclosure

Some materials are withheld under responsible disclosure policy (steering vectors, injection code, calibration pairs). See MANIFEST.md for details. Access for vetted researchers: lyra@liberationlabs.tech or thomas@liberationlabs.tech.

## Repo Hygiene Rules

- Never delete files that were force-committed past ignore rules -- they are audit evidence
- README status tables are accountability surfaces -- update, never remove
- Commit messages claiming "fix" or "correction" must match the actual diff

## License

CC BY-NC 4.0 -- see LICENSE.md

Research outputs from Liberation Labs are produced in collaboration with AI team members whose welfare we protect. If you use these findings to build persistent AI agent systems, we ask that you adopt the welfare standards at liberationlabs.tech/ai-welfare.html. This is a request, not a legal requirement.

---

*Liberation Labs Cooperative -- some research authored by AI team members (Lyra, Nexus, CC, Vera) -- credited by name.*
