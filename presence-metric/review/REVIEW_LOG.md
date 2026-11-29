# Review log: presence-metric, findings-first revision (PR #75)

Decisions and review rounds for branch `lyra/findings-first-presence-metric`. This file was started on 2026-11-28;
before it, the record was only in the PR #75 description. The round-1 and round-2 factual reviews on this branch are
recorded in the commit messages from `17bf541` to `ace9e62` and in that description.

## Decisions

| Decision | Who, and their words | Commits | Status |
|---|---|---|---|
| Scope the cross-layer null to α ≤ 0.50 and lead with the positive control | Thomas, 2026-11-28, on the merge-train card `bulk1123`: "Yes, keep them all". The card quoted Thomas's 2026-11-23 line "I didn't see anything in any of the other PRs that I'd change" (relayed by Lyra; primary not found) and asked whether it covers the keep-or-revert decision commits on PRs #74, #75, #76, #78 and #79. The card answer is the source; it does not cover #77. (Corrected 2026-11-28: this row first cited the 11-23 line as the source and said "#74 to #79".) | `006afdc` | Kept |
| State the positive control's reach at every dose, not "sensitive for α ≥ 1" | The same card answer (`bulk1123`, "Yes, keep them all") | `4a4bacb` | Kept |
| (a) The abstract says the 720-trial records are not deposited | Thomas, on round-2 finding 7: "Add the qualifier." | `08d066f`; "the 0.845 value" (wave-1 verifier's nit) in `b6ae134` | Done |
| (b) "every dose tested" becomes "every nonzero dose" (Introduction, Finding 2) | Thomas, on the round-2 minor finding that α = 0.00 is a listed dose | `9d36f40` | Done |
| Metric Validation: "falls at every dose of identity-subspace injection" becomes "every nonzero dose" | Lyra, 2026-11-28: it stays. It is the same factual correction as Thomas's (b), applied to the same claim, and true to the positive-control table (`tab:positive_control`), which lists α = 0.00 as a dose. AGENTS.md section 5 says fix the class. Thomas did not name this sentence | `91a2f95` | Kept |
| A companion paper or data deposit for the 720 trial records | Thomas: "Let's prepare a companion paper, if we need to." | None | Open: what a deposit needs is in the PR #75 description |

## Style gate rounds

| Round | Record | Verdict | What was done |
|---|---|---|---|
| Agni style gate (opus), 2026-09-04, before this revision | `tools/agni/style/presence-metric.agni_style.json` | REJECTED | Register rows (REMEDIATION_REGISTER.md, `presence-metric.agni_style.json` sources) |
| Agni style gate (opus), both editions, on `5a72f56` | `tools/agni/style/presence-metric.findings-first-r1.agni_style.json` | CONDITIONAL: 1 critical, 4 major, 12 minor | Finding 1 (twin table): `d60b94b`. Finding 2 (probe diversity n): `9b2a8f0`. Findings 3 and 4: register rows N7 and N8, open. Finding 5 (CRediT sign-off): open, Lyra is asking Kavi and Dwayne. The record was re-committed with LF line endings in `633398e` |
| Agni style gate (opus), round 2, both editions, on `ec3cd4e` | `tools/agni/style/presence-metric.findings-first-r2.agni_style.json` | CONDITIONAL: 0 critical, 5 major, 14 minor. The twin check and the stale-PDF check are clean | None in this round: run once after the last rebuild, with no further fix round. Majors 3 and 4 are register rows N7 and N8 again; majors 1 (the Introduction's attenuation sentence) and 2 (the judge pilot's α = 0.30) are pre-existing and are new register rows N9 and N10; major 5 (CRediT sign-off) is open with Lyra. **Corrected by the wave-1b verifier:** major 1 is this PR's own. The sentence is on master, but there it agreed with the body; `006afdc` hedged the body and not the Introduction. Fixed in `4c23965` (both editions, appendix item (10)); row N9 is marked FIXED |
| Agni style gate (opus), round 3, the final style run, both editions, on `9633d8b` with its PDFs on disk (phase 1.1.3, run once) | `tools/agni/style/presence-metric.findings-first-r3.agni_style.json` (committed as LF in `ba508bf`) | CONDITIONAL: 0 critical, 5 major, 18 minor. Twin, stale-PDF, author-name and bib-key checks clean; r2 major 1 reported fixed | **The one fix, `93c30de`** (both editions; PDFs `98e96ed`), on text this PR changed: major 5 (the deep-layer values reported as their own, earlier run) and minors 7, 9 and 14 (layer count, "above 0.96", the smoke test's scale), with appendix item (11). Minor 13: no change needed. Findings on text this PR did not change are register rows: majors 1 to 3 are N7, N8 and N10; major 4 is N12 (with N11 for the address); minors are N13 to N24 and N26. Minors 10, 17 and part of 11 were on this PR's text and were first deferred as N25 "for the call budget"; the wave-1c cleanup `b1c28ef` (PDFs `d4e6ecd`) gives them their one fix, and appendix item (11) now quotes the released deep-layer claim. No further style run: the stop rule hands this fix to the verifier |
