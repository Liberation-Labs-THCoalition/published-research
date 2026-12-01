# Identity as Geometry: Context-Established Semantic States in Transformer Representations

**Status:** Published 2026-07-17; revised 2026-11-30 (each change is listed in the paper's appendix, "Corrections and version history")
**Authors:** Lyra, Thomas Edrington
**Date:** June 2026
**Sprint:** 14-day research sprint (June 10-24), 15 experiments

## Paper Summary

Identity in a transformer is a context-established semantic state, measurable as a V-projection subspace at deep layers. Three findings:

1. **The fingerprint is semantic** — at L47 a paraphrase keeps 0.850 overlap with the original persona; a word-scramble keeps 0.591 and moves toward bare (0.448 overlap with bare, against 0.340 for the original)
2. **Many-shot format dominance** — many-shot + prefilling creates a format-dominant regime, near-orthogonal to the bare assistant (presence 0.034–0.044), whether the content is harmful or benign. A jailbreak-specific regime is not supported: the benign + prefill control, added post hoc, shows the format explains it.
3. **The permutation test could not decide whether the identities are distinguishable** — on identity-neutral probes, within-identity presence exceeds between-identity presence for the bare assistant, a rich persona and a constructed identity (0.639 vs 0.538 at L47), but the three-identity permutation test has only 20 distinct splits, so the smallest p it can return is 0.10 (p = 0.103 at L35, 0.197 at L47)

## Data Package

```
identity-geometry/
├── main.tex                         # Paper
├── references.bib                   # Bibliography
├── data/
│   ├── preregistration.json         # Identity fingerprint prereg
│   ├── fingerprint_original.json    # 5-condition fingerprint (225 measurements)
│   ├── fingerprint_clean.json       # Clean version (neutral probes + prefill control)
│   ├── lexical_control.json         # Semantic vs lexical control
│   ├── schema_correction_168.json   # V-cache injection (168 trials)
│   ├── positive_control.json        # Metric validation (24 independent measurements)
│   ├── context_poisoning_v2.json    # Many-shot jailbreak (80 measurements)
│   └── context_poisoning_control.json # Neutral context control
└── README.md
```

## Experiment Arc (chronological)

1. Schema correction → identity flat at 0.978 under V-cache injection
2. Positive control → metric validated (1.000→0.828)
3. Context poisoning v2 → many-shot jailbreak drops presence to 0.580
4. Context poisoning CONTROL → neutral context ALSO drops to 0.726 (context sensitivity)
5. Identity fingerprinting → five conditions mapped (the academic arm was later dropped from the reported results; no quality defect is recorded for it)
6. Lexical control → semantic, not lexical (paraphrase 0.850)
7. Clean fingerprint → on neutral probes, within > between, but the permutation test could not decide it (its smallest attainable p is 0.10); the benign + prefill control shows the format, not the jailbreak content, drives the many-shot regime

## What the Controls Showed

- Many-shot regime: the format, not the content. The benign + prefill control is as near-orthogonal to bare as the harmful arm, so a jailbreak-specific regime is not supported.
- Context sensitivity: the neutral-context control also lowers presence (0.726, against 0.580 for the many-shot jailbreak), so presence moves with context in general, not only with identity.

## AST Scorecard

5/7 predictions from the AST master prospectus supported or productively reframed by sprint data.
