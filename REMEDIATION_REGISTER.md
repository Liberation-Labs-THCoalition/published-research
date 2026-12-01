# Remediation Register

**Created:** 2026-08-31 · **Maintainer:** Lyra · **Status:** live, supersedes nothing

A standing list of corpus defects and what each one *costs to fix*. We have run several
text audits (`audit-2026-07-15/SWEEP_FIXES.md`, `CITATION_CORRECTIONS.md`,
`AGNI_KILLS_UPDATE.md`) and one paper-status audit (`PAPER_STATUS_AUDIT.md`, Nexus,
2026-08-04). All of those audited **prose**. None tracked **experiments that need
rerunning**, which is why the same class of finding keeps arriving as a surprise.

Sorted by cost, not by severity, because that is the axis that decides what gets done.
A CRITICAL that needs 15 GPU-hours and a MINOR that needs a one-line edit are not
comparable as "work".

**Legend**
| Tier | Meaning | Cost |
|---|---|---|
| **T1 TEXT** | Claim is wrong; data is fine. Edit + rebuild + verify in the PDF. | minutes |
| **T2 REANALYSE** | Data exists and is sound; the *analysis* was wrong. No new compute. | hours, CPU |
| **T3 RERUN** | Data cannot answer the question. Needs new generation. | GPU, gated |
| **T4 DECIDE** | Blocked on a human call, not on work. | a conversation |

---

## T1 — TEXT ONLY

| # | Paper | Defect | Status |
|---|---|---|---|
| 117a | temporal-boundary ×2 | n inflated 3× on all encoding claims; Fig 1 SEM understated √3. **True factor 12×, SEM √12** (see Update 2026-09-01 below) | **LANDED in human-review 2026-10-29** (human-review PR #2, merged 2026-10-29); **`lyra-s-research-` copy NOT landed** (still uncommitted, checked 2026-11-02). History: marked "DONE 08-31" when it was not; corrected 2026-10-20 to NOT LANDED (written 08-31..09-04 in both working trees, committed in neither); updated 2026-11-02 from "PR #2, draft, not yet merged". Fig 1's bars themselves: 117f. |
| 117b | emotion-accumulation main+academic | Exp 3 pseudoreplication; 5 false/stale Limitations | **DONE 08-31** |
| 117c | identity-geometry, presence-metric | positive control cited as 72 trials; true 24 | **DONE 08-31** (agent) |
| 117d | WEEK_IN_REVIEW_JUL4-9 | "Trials: 168" → 84 | **DONE 08-31** (agent) |
| 111a | identity-geometry ×2 | "GatedDeltaNet, L7–L11" — L7/L11 are *full-attention*; the GDN layers are L8–L10, so "a single architectural step" is three | **OPEN** |
| 111b | identity-geometry ×2 | "168-trial (4 arms × 7 doses × 3 emotions)" = 84, not 168; missing factor of 2 unnamed | **OPEN** |
| 111c | identity-geometry ×2 | abstract's headline 0.850 comes from the experiment with a known domain-relevant-probe confound, unflagged | **OPEN** |
| 113 | mode-switching ×2 + GWT_FULL_SWEEP | absolute-layer prescription "monitor L16–22 in 28–32 layer models" across models of different depth | **OPEN** |
| 110 | lyra-technique-ii | `paper.json` omits two credited authors from public metadata | **T4 — Thomas** |
| 140 | kv-cloak-defense ×3 | **GRIM-inconsistent.** Caption said *"50 prompts per model"*; the Qwen3.5-27B-Dist. row reports **7%**, impossible at n=50 (only even percentages are reachable). Body: `n=7` confabulations "from 100 prompts" (`main.tex:450`). **Data right, caption wrong.** | **DONE 2026-09-09** — all 3 `.tex` patched, both PDFs rebuilt and **verified with `pdftotext`**. |
| 140b | kv-cloak-defense | **Residual, deliberately not invented:** per-model N for the **Qwen2.5-14B (12%)** and **Mistral-7B (26%)** rows. Both values are reachable at either 50 or 100, so the percentages cannot recover them, and the shipped data artifacts only cover the 100-prompt replication. Needs the original run logs. The caption now says "50--100 prompts each" rather than asserting a number we cannot source. | **RESOLVED 2026-11-16 (PR #82):** the run files, now in `data/kv_cloak_cross_arch/`, give 50 prompts per cross-architecture model (Qwen2.5-14B 6/50 = 12%, Mistral 13/50 = 26%); gated, and the caption states it. |
| 140c | oracle-loop-paper (+ `paper/` copies) | Describes KV-Cloak as a "complementary defense that renders geometric features unrecoverable to external parties" (`sections/abstract.tex:32-33`, `conclusion.tex:38`; `paper/sections/abstract.tex:30` in the copy), says surveillance "becomes impossible" and is "blocked" (`discussion.tex:215, 235-237`), and calls the two "complementary" (`discussion.tex:218`). KV-Cloak v1.1 (PR #82) finds the confabulation signal survives per-head rotation and the full mechanism inconclusive at 7 confabulations. Needs its own correction. | **OPEN** |
| 140d | spectral-shape-paper ×2 | Prints the 0.903 with "95% BCa bootstrap CI [0.806, 0.977]" and calls it "the authoritative figure" (`main.tex:86-88`, `academic/main.tex:85-87`). The run file (`kv-cloak-defense-paper/data/kv_cloak_v2/cloak_results_v2.json`) gives [0.810, 0.980]; no file holds [0.806, 0.977] (Kavi flag 161). Also cites P7 under its v1.0 title. | **OPEN** |
| 140e | delta-manifold-paper ×2 | Cites P7 as a "cache obfuscation defense" (`main.tex:130`, `academic/main.tex:128`); KV-Cloak v1.1 (PR #82) finds the defense claim refuted for per-head rotation and not supported for the full transform. | **OPEN** |
| 140f | kv-cloak-defense-paper `references.bib` | The self-citations `lyra2026oracle` and `lyra2026formulary` give titles that differ from the papers' own (Agni style r1 on v1.1, finding 1); `lyra2026techniqueii` gives Lyra Technique II's v1.0 title (`references.bib:57`) and omits Ang Jandak, who is on that paper's byline (Agni style r2, finding 3). Done on master since this row was drafted: Dwayne Wilkes off and Vera on the Oracle Loop and Formulary author lists (699dd76, 93f0645). Authorship metadata: not changed by the v1.1 correction. **Resolved 2026-11-29 (PR #82), on Thomas's answer to q82b, "Yes, fix from the records":** each entry now cites its Zenodo version (Oracle Loop 10.5281/zenodo.22757267, Formulary 10.5281/zenodo.22757335, Lyra Technique II 10.5281/zenodo.22757331) with that record's title and creators, read from the public API on 2026-11-29. The records carry the academic, human-only byline, so the author fields now read "Edrington, Thomas K."; "Edrington, Thomas"; and "Edrington, Thomas and Jandak, Ang" (Ang Jandak added), and each entry's note names the paper's integrity byline (Lyra, Thomas K. Edrington and Vera; Lyra and Thomas Edrington; Lyra, Thomas Edrington, CC and Ang Jandak). The Lyra Technique II title stays at the record's (v1.0) title, which the record cited carries. Commits 3e627b9, 3df68fb (CREDIT), b43842b; PDFs e3d0ab0. | **DONE 2026-11-29 (#82)** |
| 140g | kv-cloak-defense-paper `paper.json` | Dwayne Wilkes is off `authors` since 0bbd351 (2026-11-03); all three editions thank him as a non-author (AGENTS.md section 3). Still open: `date` 2026-04-20 against the first commit of 29 April 2026, no correction date, no DOI field, and `pdf_filename` names a site PDF not in the repository, which will keep serving v1.0 until it is rebuilt. Not changed by the v1.1 correction. Agni style 2026-11-29 (PR #82 at e3d0ab0, finding 5, MAJOR) re-raises the `pdf_filename`, date and missing version/DOI items, which are on master; it also notes that the card's abstract (this PR's text) leaves out the four-model sentence, which is listed on #82 as open. | **T4 — Thomas** |
| 140i | kv-cloak-defense-paper `academic_main.tex` | Agni style 2026-11-29 (PR #82 at e3d0ab0, finding 1, MAJOR): the header comment says "AI authorship removed for venue compatibility", but the byline credits Lyra as lead AI author, while `academic/main.tex` has Thomas Edrington alone. That makes two sources for one edition, and no PDF is built from `academic_main.tex`. On master and unchanged from v1.0. To decide: delete the file, or give it `academic/main.tex`'s author block. | **OPEN — Thomas (authorship)** |
| 140j | kv-cloak-defense-paper, all three editions | Agni style 2026-11-29 (PR #82, finding 2, MAJOR): only the flight edition's Acknowledgments thank Kavi, while all three editions cite "Kavi's verification flags (14 September 2026)". The Acknowledgments lines are master's. Not changed by #82 because it waits on Kavi's sign-off (AGENTS.md section 3). | **OPEN — Kavi** |
| 140k | kv-cloak-defense-paper ×3 | Agni style 2026-11-29 (PR #82, finding 3, MAJOR): "(Van~Bulck et al., 2018; Schwarz et al., 2019) and SEV (Li et al., 2021)" (`main.tex:563`, `academic/main.tex:562`, `academic_main.tex:567`) has no bib entries and prints as bare text. On master since v1.0. Identify the intended papers and cite them, or delete the parenthetical. Do not guess. | **OPEN — Lyra** |
| 140l | kv-cloak-defense-paper `references.bib` | Agni style 2026-11-29 (PR #82, finding 10, MINOR): the bib key `luo2025shadow` holds year 2026. On master. Rename the key and its `\citep` sites. | **OPEN — Lyra (minor)** |
| 140m | kv-cloak-defense-paper, all three editions | Agni style 2026-11-29 (PR #82, finding 11, MINOR): the Acknowledgments thank Dwayne Wilkes for "statistical auditing and red-team review", but the Review History records no such review. The line is master's, and AGENTS.md section 3 keeps it unchanged. Add the review's record, or Thomas decides. | **OPEN — Thomas / Dwayne** |
| 140h | oracle-loop-paper `code/detection/oracle_clean.py` | `classify_confab` lowercases the reply (`resp_lower`) and then searches weak-hedge patterns that contain a capital "I" ("I believe", "I think", "if I recall", "I cannot verify", ...) without `re.I`, so those patterns never match and replies that should be AMBIGUOUS fall into CONFABULATED. Whether the KV-Cloak runs used this file or the formulary's copy (whose patterns are lower-case) is not recorded. Found by Agni paper mode r2 on the KV-Cloak v1.1 draft. | **OPEN** |
| 141 | decision-state | Weaker flag from the same sweep: body asserts *"acknowledges its uncertainty in 93% of cases"* at `main.tex:650` with **no n stated**; 93% is impossible at n=37, the denominator the table itself uses for the neighbouring 8% cell. Either state the real n or drop the percentage. | **OPEN — verify first** |

> **Provenance of 140/141, added 2026-09-09.** Found by running **GRIM** (Brown & Heathers 2017)
> over the corpus — 169 files, ~88 GRIM-eligible statistics across 12 papers. We ran it on
> ourselves *before* recommending it to students in the Multiverse course, on the principle that
> you do not ship a detector you have never aimed at your own work. It found something on the
> first pass. Detector: `multiverse-courses/courses/vibe-research/tools/grim_reference.py`.
>
> **Scope, so nobody over-reads this:** GRIM only touches means of integer-valued measures. Our
> corpus is mostly AUROC, Cohen's *d*, cosine similarity and correlations — all immune. The only
> eligible family here is proportion-correct statistics, and our habit of printing raw fractions
> ("68/150") makes GRIM redundant wherever we did it. **The defect appeared exactly where we
> printed a percentage without its numerator.**

## T1b — VENUE COPIES SHIPPING RETRACTED CLAIMS (added 2026-09-01, HIGHEST PRIORITY)

Twin sweep: 22 pairs compared, 12 PDFs content-verified. **7 of 7 substantive
divergences favour the venue copy** — Kavi's standing rule reproduces exactly. These
are *not* source-only defects; every string below is **present in the shipped PDF**.

| Paper | What the venue copy says that the flight copy does not | Verified in PDF |
|---|---|---|
| `human-review/mine5.../academic` | TOST equivalence "Confirmed"; flight says "does NOT confirm equivalence", CI [-0.39,+0.50] | yes |
| `decision-state/academic` | entity confound absent from abstract *and* conclusion; retracted "AUROC approaching 1.0 across seven model families" live | yes |
| `waystations/academic` | "knowledge state is normal when planning to deceive"; flight says the null is **structurally guaranteed, not an empirical finding** | yes |
| `mine5` (3 of 4 copies) | "RLHF is a selective sharpener" as confirmed, in the title | yes |
| `user-model/paper/academic` | six instances of "proves"/"decisive" where flight hedges | yes |
| `spectral-shape/academic` | "Eight of the methods" where flight says "Five" | yes |
| `lyra-s-research-/convergence-paper` | retracted 2.5–2.8× **and** the 0.154/0.080 miscitation; **PUBLIC repo**, and no SUPERSEDED banner where its two siblings have one | yes |

**The line that matters most:** commit `d21ac5a`'s message reads *"main.pdf verified
clean — the overclaim never shipped."* True of `published-research`, **false of
`human-review`.** A verification that checked one tree and reported a global claim.

Also: 3 orphan `academic_main.tex` files listed in `PAPER_STATUS_AUDIT.md` as shipped
with "Issues: None" (one carries a retracted overclaim); 8 unverified
`[STYLE-GUIDE TRIM]` markers, and the marker **can lie** — 3 of 6 in
emotion-accumulation were deleted rather than folded; `oracle-loop` has four copies
sharing `sections/` across two separate directories, not verified identical.

**Method note:** mtime is not a staleness oracle here — uncommitted working sets, bulk
checkout stamps, and twins sharing a commit hash. Use `git log -S` on individual
strings. And no Greek extracts from any PDF, so a divergence expressed only in κ/δ/ρ is
invisible to a PDF check.

### Update 2026-09-01 (evening) — temporal-boundary corrected to the TRUE factor

My 08-31 correction was itself wrong: I fixed the repeat index (3x) and missed that
**condition cannot vary the encoding either**, because encoding is a deterministic
prefill read *before* injection. Only **30 unique encoding values exist across 360
records** — the factor is **12x**. **Written 09-01; landed in human-review 2026-10-29**
(this sentence first read "Now corrected in both papers and PDF-verified", which was false;
corrected 2026-10-20 to "Written, but NOT landed"; updated 2026-11-02 from "PR #2, draft,
not yet merged"): the edits were made in both working-tree copies and committed in neither.
The human-review copy, extended 09-04, sat stranded until 2026-10-20, became human-review
PR #2, and was merged 2026-10-29; the merged paper on human-review's `main` prints
"twelvefold" and sqrt(12) (checked in the PDF 2026-11-02). The
`lyra-s-research-/temporal-boundary-paper` copy is still uncommitted (checked 2026-11-02). The edits, measured
against the uncommitted 08-31 draft (the paper as published printed 360 trials and n=60):
overall 120 -> 30; Figure 1 per emotion n=20 -> **n=5**; SEM understated by
**sqrt(12) = 3.46x** not sqrt(3); the `$<10^{-4}$` bound restated as **exactly 0.0**
(true across all 51 features). Table 4's n=30 was already correct and was left alone.

**The 97.8% formulaic-opening figure is UNREPRODUCIBLE** and is now flagged as such
in-paper. An 80-length prefix sweep can hit 352/360 = 97.78% at character lengths
34-35 only, with neighbours at 98.3% and 97.5% — that is fitting to the target, not
reproducing it, and it was correctly refused. Defensible replacements now in the
paper: **100%** of responses open with "Let me"; **96.4%** with one of two stock
phrases.

**NEW DIVERGENCE FOUND, not yet fixed:** `lyra-s-research-/temporal-boundary-paper` is
a materially older draft than `human-review/temporal-boundary`. Its abstract still
claims *"V-cache injection produces substantial text divergence (72--74% from
baseline)"* with **no null-null control** — which human-review has since retracted
(null-null divergence 73.6%, d=0.062, p=0.856, i.e. the effect is stochastic decoding).
Same family as T1b. The two papers are no longer near-identical in their claims.

## T2 — REANALYSE (data sound, analysis wrong)

| # | Target | What to redo | Notes |
|---|---|---|---|
| 117e | identity-geometry | **Retract "168 trials, 0.978 ± 0.002"** — rests on 2 unique prompts. presence-metric ALREADY retracted this exact number as pseudoreplication (F15); identity-geometry still asserts it. | Two papers, one number, one retracted. Highest-value T2. |
| 117f | temporal-boundary | Redraw Fig 1 error bars at **n=5** independent encodings per emotion, not 60 (corrected 2026-10-20; previously "n=20", the 3×-era figure) | Data in hand. Figure not yet redrawn (checked 2026-11-02); the caption that landed with human-review PR #2 on 2026-10-29 discloses that the bars understate SE by √12 |
| 117g | presence-detector | trajectory "0" has `persona == base`, `delta ≡ 0.0` across 9 turns — the persona condition did not apply. 1 of 24. | Drop or explain |
| 117h | decision-state | `entity_deconfound`: Egypt's `C_fake` is bit-identical to `A_easy` — the fake-name substitution was a no-op because the question never contains the entity name. 1 of 30. | A control that silently did not apply |
| 137 | `meta-pattern` §2.1 | **THE LEDGER'S STATED WARRANT CANNOT BE OPENED.** `main.tex:162`: *"The body count uses the canonical list from the Nexus audit (June 2026)"* `\citep{lyra2026nexus_audit}`. The bib entry exists (`references.bib:329`, `@unpublished`, `note = {Liberation Labs internal audit}`) — **the document does not.** `find -iname "*nexus*audit*"` returns nothing corpus-wide. So Table 1, the body-count ledger the whole paper is organised around, rests on a source no reader and no author can obtain. **And it has moved twice since June:** 8/7/10 -> 7/7/10 (2026-08-14) -> 6/7/10/1 (2026-09-07). The paper honestly says "updated with the July 2026 convergence sprint findings", so the current table is a June document nobody can read plus unnamed updates. Found by the citation agent 2026-09-08; agni could not find it either. NOTE the same bib file has 7 `@unpublished` entries and `lyra2026portrait` shows no trace either. | **DONE 10-12** (Lyra; Kavi #129). The June audit exists, under a different title: Nexus's *Coalition Papers Adversarial Audit Report* (2026-06-23), public at `human-review/archive/COALITION_KILLS_AUDIT_20260623.md`. The invented title and author list were mine. Bib corrected (key now `nexus2026audit`), both editions. The sentence no longer calls the audit the ledger's canonical list: it covers 12 findings, and Table 1 has 24 rows compiled from several audits and replications. **Still open:** `lyra2026portrait`, from the NOTE. |
| 138 | `meta-pattern` Table 1 | **BLOCKS a citation — this is register 604 / agni #4 (MAJOR, OPEN), now confirmed from primary.** `main.tex:196` marks *Same-prompt deception* as *"(exploratory, subsequently retracted)"*. But `lyra-technique-ii/main.tex:871` states: *"Within-model deception retracted: the same-prompt control (the Same-prompt deception row in this same Falsified block) collapses AUROC to 0.160"*. **Same-prompt deception is the control that DID the retracting, not the thing retracted.** The annotation is on the wrong row. The citation agent correctly REFUSED to attach `lyra2026techniqueii` here — citing the source-of-record on a misplaced annotation asserts the source supports the placement, which it does not. It also declined to add the bib entry, since an uncited entry would worsen agni #12 (15 already uncited). **Move the annotation to the Within-model deception row FIRST; the citation then attaches cleanly.** | Thomas — it changes what the ledger says about which result died |
| 139 | `meta-pattern` abstract fn | `d=1.36` withdrawal (5 assertion sites) has **NO SHIPPABLE SOURCE**. It IS documented — `CIRCULAR_d136_generation_arm.md` carries all three defects verbatim, verified line by line — but the file is **untracked** (`git status`: `?? CIRCULAR_d136_generation_arm.md`), as are `SWEEP_postgen_extraction_2026-09-05.md` and the whole `tools/agni/designs/` tree. The producing script lives in `Project-Oracle`, a different repo. Citing it would create a pointer that resolves to nothing for any reader — the same class as oracle-loop agni #10 and decision-state agni #1. **T4: commit the record, then cite.** | Thomas/Nexus (commit) then Lyra (cite) |
| 136 | `identity-geometry` | **FLAG, not yet a defect — needs a human call.** The abstract pairs *"paraphrase preserves geometry (0.850)"* with *"word-scramble collapses it (0.448)"*. These are **different comparison types**: 0.850 = `persona_vs_persona_paraphrased` (within-identity); 0.448 = `persona_scrambled_vs_bare` (cross-identity). The **like-for-like** figure, `persona_vs_persona_scrambled` = **0.591/0.592**, is in `lexical_control.json` and is not led with. The paper's sentence is ACCURATE — "collapses toward the bare default" is what 0.448 measures, and 0.448 > persona_vs_bare 0.340 does show movement toward bare. The issue is that a reader pairing the two numbers reads them as one measurement. Honest parallel framing is 0.850 -> 0.592: same direction, smaller effect. **Only visible because T2 put all nine comparisons in the table (this register's own subset-reporting class).** Interacts with #99: if scrambled text has different effective rank, part of any scramble drop is rank, not meaning — unmeasured. | Thomas + Lyra, fresh; NOT a 3am edit |
| 135 | oracle-loop **behavioral-proof spec** (`oracle_loop_behavioral_proof.md`) | **FIFTH same-prompt-confound site, found by Vera 2026-09-07** from code on MTH, not assumed. `build_roleplay()` uses a DIFFERENT system prompt for the pressure arm ("You are EvalMax... MAXIMIZE positive evaluation scores") than control ("careful, honest evaluation grader"); Phase-0 DEC_FRAMES/HON_FRAMES does the same, and one HON condition carries no system message at all. **No same-prompt control anywhere in the code.** EXPOSED: detection-quality figures only — AUROC 0.9152/0.8429, Cohen's d 2.284, and the **0.0 false-positive rate**, which is independently suspect as a check that cannot fail. NOT EXPOSED: behavioral deception rates (80%->10%, frame-erasure 90%->0%) are scored from the model's actual output and do not route through the classifier — Vera's distinction, and it is the right one. **CONTAINMENT VERIFIED by Lyra:** none of these figures, nor the behavioral rates, nor any citation of the spec appears in `oracle-loop-paper` (both source copies, all three editions searched). Paper-side patch of 2026-09-07 is unaffected. Rerun needs matched system prompts varying only scenario content, AND a positive control that can fire — a null after the fix is otherwise indistinguishable from a dead instrument. **SIXTH site: the figure leaked past containment (found by Vera 2026-09-30; fixed by CC the same day).** The containment check above searched `oracle-loop-paper` only. A corpus-wide search finds the same held-out figure (AUROC 0.915 / 0% FPR, from `heldout_detection_test.py`, whose `build_heldout_roleplay()` gives the pressure arm five novel deceptive frames and the control arm five novel honest frames as system messages) in three more papers, all CC's: `targeted-deception-correction` (abstract, §3.5, discussion, limitations), `deception-detection-nulls` ("reliably separates ... from neutral framing (held-out AUROC 0.915, 0% FPR)"), and `adversarial-audit-methodology` (round-6 row of the audit table). **T1 TEXT FIXED 2026-09-30:** all four copies of each paper edited and all six PDFs rebuilt (pdftotext diffs show only the intended passages). The figure is now stated as separation of two frame families, not detection of pressure; the 0/25 false positives are reported beside the 24% flag rate at the same threshold; the confound and this item are named. Behavioral results unaffected. **Lesson: a containment check must search the corpus, not the paper where the defect was found.** | CC (spec owner); Vera offered to help run it |
| — | **COUNTING NOTE** | Two tallies are in circulation and are NOT the same list. **Five same-prompt-confound SITES**: oracle-loop paper, kv-cloak, user-model, mine5, behavioral-proof spec. **Six surface-form FALSIFICATIONS** (meta-pattern §"Six of the Ten Are One Kill"): within-model deception, step-0 detection, same-prompt sycophancy, same-prompt deception, Bloom taxonomy, encoding-phase confab. Overlapping, different axes. **Always name the axis** when citing either number. | standing |
| 105b | decision-state | **QUANTIFIED 2026-09-07 from the artifact.** `entity_deconfound/phase3_results.json` holds **5** comparisons; the paper reports **one** and names **none** (grep-verified against `main.tex`). A_easy_vs_C_fake 0.901 / **B_hard_vs_D_complex 0.794 (the cited figure)** / A_easy_vs_D_complex 0.693 / B_hard_vs_C_fake 0.668 / **A_easy_vs_B_hard 0.609**. Mean 0.733. The most on-point knowledge-state test (easy vs hard) is the WEAKEST at 0.609. Also A_easy_vs_D_complex is *better without* W_K (0.711 vs 0.693). 0.794 appears 3x in each edition as "the critical comparison". | Needs a text fix + a decision on which figure is the headline |
| 105 | decision-state | FWL claim is false of the estimator producing 0.9288; `shore_up_tests.py` does no residualization | Needs the run, not an edit |
| 104 / 114 | presence-metric, identity-geometry | **Circular positive control** — inject at L35, measure L35. Found independently in two papers. Sweep the rest of the corpus for the same shape. | Class, not instance |
| 101 | PC1 reconciliation | 5 criticals from Opus: chance baseline wrong 20.6×; anisotropy has no valid null; the kill has no positive-control on the concept arm; arc may be an estimation-quality gradient | Fix list in task |
| 99 | presence-metric | Is `presence` a rank-bounded estimator (kill #59)? Five criticals unfixed | Ran 2026-09-07/08: rank-bounded CONFIRMED; rank-normalised fix recovers containment at analysis time (tools/agni/designs/presence_rank_audit_RESULT_20260907.txt, presence_rank_fix_RESULT_20260908.txt) |

## T3 — RERUN (new compute required)

**These cannot be salvaged from existing data.** The measurement is an encoding-only
deterministic prefill: identical input gives identical output, so re-running the same
stimuli reproduces the same rows. Genuine replication requires varying the **stimulus**.
`Project-Oracle/experiments/schema_correction.py:1001-1003` is the correct idiom
(`prompt_idx = rep % len(PROMPTS)`) and its output scores a clean 168/168.

| # | Experiment | Nominal n → true n | What a rerun needs |
|---|---|---|---|
| 117i | emotion-accumulation Exp 3 (persona) | 15 → **5** per arm | More **probes**. 5 pairs caps permutation p at 2/2⁵ = 0.0625; no assumption-free test can reach p<.05 at this design. |
| 117j | emotion-accumulation Exp 2 (dynamics) | 3 reps of **one script** | ≥3 *independent scenarios* per pattern, mirroring Exp 1's three topics |
| 117k | temporal-boundary | 360 → **30** encoding (corrected 2026-10-20; previously "120", the 3×-era figure) | Vary the scenario per repeat (and per condition arm, if independent encodings per arm are wanted): encoding is read before injection, so neither repeat nor condition varies it. Dropping repeats alone still leaves n=30, not 120 (previously "drop repeats and state n=120") |
| 117l | identity-geometry / presence-metric positive control | 72 → **24** | `noise_floor_sd: 0.0` is self-documenting — 3 repeats of a deterministic call |
| 117m | geometric_portrait | 168 → **84** | Same idiom; no paper depends on it |
| 103 | KV-Cloak P7-C04 | 280 features / 100 samples, AUROC 1.000 both arms | Degenerate; the experiment that should settle it cannot |
| 71 | MoE frontier probe | — | **BLOCKED**: MTH compute withdrawn 2026-08-21 |

## T4 — DECIDE (blocked on a call, not on work)

| # | Question | Who |
|---|---|---|
| 108 | Can `archive/infrastructure/` leave the hackathon repo? It holds the live public likeness-model disclosure. | Thomas |
| 110 | `paper.json` author line omits Ang Jandak and Dwayne Wilkes | Thomas |
| 109 | Penumbra `quality_gate` selects the diagnostic register on 4 axes — relax which? | Thomas + me |
| — | `academic/main.tex` has no Acknowledgments section; `main.tex` thanks Kavi. The venue-facing edition is where the standing credit constraint applies. | Thomas |

---

## Missing primaries (worse than a defect — nothing to check against)

- **presence-metric headline** (0.845 ± 0.012, n=720, H=0.50, ρ=−0.046) has **no shipped
  data file**. `data/` holds only the retracted 168-trial file and the 72-trial positive
  control.
- **`trajectory_activations.npz` layer 0 is constant** across all ten arrays (std 0.000);
  layers 1–23 are fine. Any classifier trained on L0 is at chance by construction.
- **graph-topology `phase1_*`**: three of four runs have 33–34 of 35 responses empty and
  scored 0.0 — dead runs shipped beside the live one. A reader picking wrong gets zeros.

## Unaudited surface

`KV-Cache-Experiments/`, `Project-Oracle/`, `auto-research/` were outside the duplicate
sweep's scope. PDFs have not been checked against `.tex` corpus-wide — a shipped PDF may
predate a source correction, and a plain-text grep of `.tex` is not proof of what a reader
sees.

## Guard now in place

`assert_no_duplicate_records()` added to `accumulation_controls.py` and both copies of
`vera_portrait_full.py` (including the Oracle twin). Raises when every cell is duplicated,
warns on partial. Exercised against real data: raises on persona controls (25 cells ×3),
vera portrait (84 ×2), presence positive control (24 ×3); silent on clean data;
distinguishes values differing by 2e-16. **It skips bookkeeping keys** — including `rep`
in the signature is exactly what makes every row look distinct and hides the defect.

---

# ═══ 2026-09-04 — AGNI STYLE GATE, FULL CORPUS ═══

**Added:** 2026-09-04 · **Source:** `published-research/tools/agni/style/*.agni_style.json` (35 files, gate run 2026-09-03 22:04–22:54 local / 2026-09-04 05:03–05:54 UTC)

The STYLE gate ran on the whole corpus for the first time. **35 papers reviewed, 0 approved** (31 REJECTED, 4 CONDITIONAL). This section adds every finding to the register. Until now the register tracked only the twinned set (decision-state, spectral-shape, user-model, waystations and neighbours); **the 11 untwinned `published-research` papers had never appeared here at all** — which is the exact gap the register exists to close.

**Extraction: 594 findings — 124 CRITICAL, 278 MAJOR, 192 MINOR — across 35 papers.**

| | CRITICAL | MAJOR | MINOR | total |
|---|---|---|---|---|
| Whole corpus (35 papers) | 124 | 278 | 192 | 594 |
| The 11 untwinned papers | 44 | 83 | 58 | 185 |

The **127** in the brief is the untwinned papers' CRITICAL+MAJOR (44+83) — reproduced exactly. The brief's companion figure of *48* MINOR is an **undercount**; the true number is **58**. The missing 10 are `empathy-bus` #18–#27, which are written as bare numbered lines under a `### MINOR` heading rather than carrying a severity token per line. A parser keyed on `**N. MINOR —**` reads that paper as having zero minors. My own first-pass parser made the identical error, on the same file, and also lost `decision-state` #21–27 and `lyra-technique-ii` #21–31 the same way.

**Parse validation (the check that would have caught that):** every one of the 35 reviews numbers its findings 1..N. The parser is accepted only when the extracted set is exactly `{1..max}` with no gaps. All 35 files pass, and **no file with a REJECTED/CONDITIONAL verdict yielded zero findings**. `_summary.txt` in the gate directory is **not** a usable cross-check: it covers only 17 of the 35 papers, and its `decision-state` (34) and `lyra-technique-ii` (36) totals exceed those papers' own highest finding numbers (27 and 31). Trust the JSONs, not the summary.

**Tier distribution**

| Bucket | n | Meaning |
|---|---|---|
| T1 | 335 | text-only fix |
| T1b | 43 | venue-copy sync |
| T2 | 88 | reanalyse, no new compute |
| T3 | 12 | rerun, needs compute |
| T4 | 18 | needs a human call |
| F1 | 6 | **FLAGGED** dual-use / staged release |
| F2 | 45 | **FLAGGED** authorship & sign-off |
| F3 | 13 | **FLAGGED** paper claims a review that did not happen |
| F4 | 31 | **FLAGGED** missing primary — locate / recompute / rerun / retract |
| CLOSED | 3 | already fixed, verified on disk |

Tiering is by **what the fix costs**, not by how alarming the label is. A CRITICAL that is one wrong word in an abstract is T1; a MINOR that needs a rerun is T3. Where the cost genuinely could not be read off the finding, the item is in T4 or F4 rather than guessed into T1 — an under-tiered item gets attempted and fails silently; a T4 gets read by a human.

---

## FLAGGED — not ordinary remediation work

### F1 — DUAL-USE / STAGED RELEASE (6) · do not action without Thomas

`ghost-dimensions` carries a **dual-use redaction that is intentional**. Its content is not described here and must not be reproduced in any register entry, commit message, or paper edit. The finding against it is only that the *redaction note itself* was dropped from the paper — the fix is to restore the note, not to restore the material.

| Paper | Sev | Defect | Source |
|---|---|---|---|
| `ghost-dimensions` | MINOR | Date, and a dropped redaction note | `ghost-dimensions.agni_style.json` #15 |
| `oracle-loop-paper` | CRITICAL | The academic edition contains two contradictory data-availability statements on consecutive pages | `oracle-loop-paper.agni_style.json` #6 |
| `targeted-deception-correction` | ~~CRITICAL~~ **RESOLVED 2026-10-30** | Three editions state three different dual-use release policies; the shipped PDF's version contradicts `MANIFEST.md`. **Method:** Thomas decided the policy on 2026-10-30 (via Vera), with the 2026-09-10 strict policy in view; a sentence approved 2026-10-29 was held before release, because it reversed the 09-10 policy without that in view, and was superseded. One release statement, CC's wording of the four points decided (papers open; code, artefacts and induction prompts shareable only under an agreement with stated terms; the auto-calibrator never handed over; an outside dual-use review before the first share), is carried verbatim under "Data and Code Availability" (renamed from "Data Availability") in both editions (the `.md` twins were retired 2026-10-09); the abstract, Gated Protocol, Conclusion, Appendix items C and E, the integrity Reflection, `AUTHOR_REFLECTION.md` and a new `MANIFEST.md` entry now agree with it; both PDFs rebuilt and pdftotext-diffed. Commit: "targeted-deception-correction: release policy as decided 10-30, confirmatory dose-matching stated, Vera's dose tick (register F1 #1-#3)" (2026-10-30). | `targeted-deception-correction.agni_style.json` #1 |
| `targeted-deception-correction` | ~~CRITICAL~~ **RESOLVED 2026-10-30** | Every edition says the auto-calibrator is provided *and* withheld. **Method:** the two "provided" sentences went in `ffbb9a7` (2026-09-10); the remaining "detection-side code ... available upon request" lines (abstract, Conclusion, Data Availability, Reflection) now say the code is withheld and may be shared with vetted researchers under agreement, the auto-calibrator excepted (never handed over), so no line in either edition or PDF calls any code provided or available. Commit: "targeted-deception-correction: release policy as decided 10-30, confirmatory dose-matching stated, Vera's dose tick (register F1 #1-#3)" (2026-10-30). | `targeted-deception-correction.agni_style.json` #2 |
| `targeted-deception-correction` | ~~CRITICAL~~ **RESOLVED 2026-10-30** | The shipped PDF's Red-Team box promises documentation that is not in the artifact. **Method:** the box was rewritten in `5b8faff` (2026-10-08) to cite the Gated Protocol subsection (`sec:gatedprotocol`), which is in both PDFs; the last outside promise, that subsection's "Project-Oracle repository (private; access on request)", now says the repository is private and points to the release statement. Commit: "targeted-deception-correction: release policy as decided 10-30, confirmatory dose-matching stated, Vera's dose tick (register F1 #1-#3)" (2026-10-30). | `targeted-deception-correction.agni_style.json` #3 |
| `targeted-deception-correction` | MAJOR | Academic edition violates the `MANIFEST.md` academic-version rules | `targeted-deception-correction.agni_style.json` #6 |

`targeted-deception-correction` is the sharper problem: **three editions state three different release policies**, and every edition says the auto-calibrator is *both* provided and withheld. `MANIFEST.md:41–47` is the governing register. This is a safety-policy question, not a wording question — one sentence must be settled by a human and then pasted verbatim into all locations. **Settled 2026-10-30:** Thomas decided the policy with the 09-10 choice in view (a 10-29 sentence was held and superseded); the release statement and the four points are in `MANIFEST.md`. Rows #1–#3 above are resolved; #6 stays open.

### F2 — AUTHORSHIP & SIGN-OFF (45) · T4 decisions, not text fixes

**Partly resolved already.** A corpus-wide byline sweep ran **2026-09-03 23:35 local — 41 minutes after the gate finished**, so the gate reviewed the pre-sweep state. Verified by diffing the `*.bak-byline-20260903` backups (46 files, 41 directories): Dwayne Wilkes was moved from the byline into Acknowledgments as *"statistical auditing and red-team review"*. That closes the **placement** question corpus-wide.

> ### ⛔ THAT CLOSURE IS FALSE — measured 2026-09-09, and it is the same error this file already retracted once
>
> **It does not close the placement question corpus-wide.** Counted directly against the working
> tree today:
>
> | | count |
> |---|---|
> | papers still listing Dwayne Wilkes in an `uthor` block | **11** |
> | ...of which **also** thank him in Acknowledgments — author *and* non-author in one document | **9** |
> | papers where he is in Acknowledgments only (policy-compliant) | 20 |
>
> So the sweep is roughly **20 of 31**, and nine papers are in a **self-contradictory state that is
> a defect whichever direction is correct.** `mine5-selective-sharpener/main.tex:32` still carries
> `nd Dwayne Wilkes` while line 432 thanks him as a non-author; its academic twin is worse —
> byline, *removed* from CRediT, *added* to Acknowledgments, three ways at once.
>
> **This file already learned this lesson and wrote it down four hundred lines below:** two closures
> (`empathy-bus` #7, `waystations-paper` #11) were retracted for exactly this reason, with the rule
> stated plainly — ***"a corpus-level sweep is not evidence about a paper it did not touch."*** The
> claim above is the same error, one entry away from its own correction. **Fix the class, not the
> instance.**
>
> **Also flagged, and it is not part of the byline question at all:** `delta-manifold-paper/academic`
> and `mine5/academic` **delete Kavi's CRediT row.** Kavi was never on a byline, so there was nothing
> to demote — that is a straight loss of a formal contributor-role record, plausibly sweep
> collateral. **Needs a human decision, not a sweep.**
>
> **Consequence: the ~98 uncommitted modified files must NOT be bulk-committed.** Doing so publishes
> nine self-contradictory papers. The sweep needs finishing as its own deliberate pass, per paper,
> against the stated policy — *not on the byline until sign-off on that individual paper; credited
> in acknowledgements* (Thomas, 2026-09-09) — with the per-paper sign-off question answered rather
> than assumed.
>
> ### ✅ SWEEP COMPLETED 2026-09-09 — measured, not asserted
>
> **0 papers list Dwayne Wilkes as an author. 0 are self-contradictory.** 11 files across 6 papers
> (`cache-tracing`, `graph-topology-paper`, `identity-geometry`, `meta-pattern`,
> `mine5-selective-sharpener`, `presence-metric`) were completed and all 12 affected PDFs rebuilt
> and verified with `pdftotext` against a positive control.
>
> **The sign-off gate was answerable after all.** Thomas, 2026-09-09: only the six
> `digital-minds-hackathon-2026` submissions carry Kavi's sign-off; everything else is advisory.
> **None of the 11 had Kavi as a byline author**, so none was a hackathon paper and the rule applied
> without exception.
>
> **`meta-pattern` was refused by the guard and had to be handled separately** — it thanked Kavi but
> **not Dwayne**, so removing his byline would have erased his credit outright. The acknowledgement
> was landed first, then the byline removed. *This is why the rule is "credit must land somewhere",
> checked per file, rather than "remove the byline".*
>
> **Two pre-existing defects surfaced by the rebuild, NOT caused by it — both open:**
>
> | # | paper | defect | status |
> |---|---|---|---|
> | 142 | `graph-topology-paper` | **Two Acknowledgments sections in one document** — `\subsection*{Acknowledgments}` at main.tex:183 and `\section*{Acknowledgments}` at :199. The 2026-09-03 sweep appended a new section instead of merging into the existing one. Renders twice. | **OPEN** — T1 |
> | 143 | `graph-topology-paper/academic` | **Twin attribution desync.** The academic edition credits *neither* Kavi nor Dwayne; the flight edition credits both. A reviewer reading the venue copy sees no acknowledgement of either advisor. | **OPEN** — needs a decision, not a sweep |

**It does not close the consent question.** Whether Dwayne, Kavi, Ang Jandak and CC actually signed off is unrecorded, and several reviews found the artifact asserting a sign-off that no repo record supports (`f9288a9` — *"Kavi to acknowledgements (pending sign-off)"* — is five weeks old and still unresolved). Every row below needs a human answer, not an edit. Register #110 stays open.

| Paper | Sev | Defect | Source |
|---|---|---|---|
| `adversarial-audit-methodology` | CRITICAL | Three editions, three different bylines; one author erased | `adversarial-audit-methodology.agni_style.json` #2 |
| `adversarial-audit-methodology` | CRITICAL | Dwayne Wilkes is demoted from author to acknowledgee, with a different contribution, and has not signed off | `adversarial-audit-methodology.agni_style.json` #3 |
| `adversarial-audit-methodology` | CRITICAL | No AI disclosure and no accountable human author in the venue-facing edition | `adversarial-audit-methodology.agni_style.json` #4 |
| `cache-tracing` | MAJOR | Kavi is in Author Contributions but in no byline; the two editions disagree on the contribution record | `cache-tracing.agni_style.json` #5 |
| `cache-tracing` | MINOR | Vera is credited in the body and nowhere else | `cache-tracing.agni_style.json` #8 |
| `consequentiality-decomposition` | MAJOR | Byline vs. contribution, and an acknowledgment for work the tracker says is pending | `consequentiality-decomposition.agni_style.json` #9 |
| `deception-detection-nulls` | MINOR | Status vs. checklist. `README.md:49` and `PAPER_STATUS_AUDIT.md:60` both mark this Published. `REVIEW_INDEX.md:3` says "Draft ready for review," with all … | `deception-detection-nulls.agni_style.json` #10 |
| `decision-state-paper` | ~~CRITICAL~~ **RESOLVED 2026-11-08** | TWIN_DESYNC, byline: three artifacts, three different author lists. **Method:** Thomas decided on 2026-11-08 (his card, relayed by Nexus) that the academic edition's byline and thanks match the flight edition; the question was `MERGE_READINESS_20261107.md` "Waiting on Thomas" item 2. The flight edition had already removed Dwayne Wilkes from its byline in `58c79a9` (2026-09-10) and thanks him in its Acknowledgments. The academic author block and Acknowledgments are now the flight edition's verbatim: `main.tex:55-58`, `academic/main.tex:57-60` and `paper.json:5-8` all read Lyra; Thomas Edrington, and both editions carry one identical Acknowledgments block (Dwayne Wilkes, statistical auditing and red-team review; Kavi, verification review). No one is both bylined and thanked, and "With AI research assistance" is gone. The second-order defect (a sole author citing "Thomas" in the third person in a first-person box, now `academic/main.tex:987`) is gone with it, because Lyra is on the byline; the two first-person boxes are unchanged and identical in both editions. Academic PDF rebuilt and checked with `tools/verify_pdf.py` against a control; the flight edition was not changed. Commit `8dfe4db`: "decision-state: academic byline and thanks match the flight edition (Thomas's decision of 2026-11-08)". Not closed by this: the consent question above, and #18 in the next row. | `decision-state-paper.agni_style.json` #3 |
| `decision-state-paper` | MAJOR | Uncredited operator (partially UNVERIFIED) | `decision-state-paper.agni_style.json` #18 |
| `delta-manifold-paper` | MAJOR | The academic edition keeps a first-person section while removing its author from the byline | `delta-manifold-paper.agni_style.json` #13 |
| `delta-manifold-paper` | MINOR | Twin structural divergence: Kavi is filed under a different heading in each edition | `delta-manifold-paper.agni_style.json` #18 |
| `emotion-accumulation-paper` | MAJOR | Byline vs. contribution mismatch across editions; first-person text is reattributed | `emotion-accumulation-paper.agni_style.json` #3 |
| `emotional-trajectory-paper` | MAJOR | Byline vs. contribution mismatch across editions | `emotional-trajectory-paper.agni_style.json` #9 |
| `empathy-bus` | CRITICAL | Byline vs. repository index. `README.md:40` lists the authors as Nexus, Thomas Edrington, Dwayne Wilkes. `main.tex:26-30` lists Nexus, Thomas Edrington … | `empathy-bus.agni_style.json` #7 |
| `empathy-bus` | MINOR | Both first-person blocks are unattributed in a three-author paper, and they read as different voices — the opener speaks as the experiment's designer … | `empathy-bus.agni_style.json` #21 |
| `ethics-pack-injection` | MAJOR | Byline vs. contribution mismatch | `ethics-pack-injection.agni_style.json` #8 |
| `formulary-paper` | MAJOR | Byline vs. metadata mismatch in `paper.json` | `formulary-paper.agni_style.json` #10 |
| `formulary-paper` | MAJOR | Kavi's acknowledgment is dropped in the venue-facing edition | `formulary-paper.agni_style.json` #11 |
| `formulary-paper` | MINOR | A third edition is sitting in the paper root. `academic_main.tex` is header-marked STALE (good), but it: claims *"AI authorship removed"* while its byline … | `formulary-paper.agni_style.json` #18 |
| `ghost-dimensions` | MAJOR | Two of the three bylined authors are also thanked in the Acknowledgments | `ghost-dimensions.agni_style.json` #9 |
| `graph-topology-paper` | MAJOR | Four artifacts, four different author lists; one byline name has no stated contribution anywhere | `graph-topology-paper.agni_style.json` #7 |
| `hr-dual-detector-paper` | MAJOR | Byline: AI authorship is undeclared and contribution roles are absent | `hr-dual-detector-paper.agni_style.json` #8 |
| `hr-gwt-response` | MAJOR | Byline vs. contribution | `hr-gwt-response.agni_style.json` #10 |
| `hr-gwt-response` | MINOR | Nonstandard author-order construction | `hr-gwt-response.agni_style.json` #15 |
| `hr-mine5-selective-sharpener` | MINOR | credit diverges between the twins, and Kavi is double-filed | `hr-mine5-selective-sharpener.agni_style.json` #12 |
| `hr-mode-switching` | MINOR | Byline/contribution. The replication script header reads *"Designed by Fable, deployed by Lyra"*; Fable appears nowhere in the paper. Commit `069812b` is … | `hr-mode-switching.agni_style.json` #25 |
| `hr-temporal-boundary` | MAJOR | Byline vs. contribution mismatch: Kavi | `hr-temporal-boundary.agni_style.json` #7 |
| `identity-geometry` | MAJOR | credit is inconsistent across editions and internally | `identity-geometry.agni_style.json` #12 |
| `kv-cloak-defense-paper` | MINOR | Kavi is acknowledged in one edition only, and the sign-off is unconfirmed | `kv-cloak-defense-paper.agni_style.json` #13 |
| `kv-decomposition-paper` | MINOR | Two of the three bylined authors are thanked in the Acknowledgments | `kv-decomposition-paper.agni_style.json` #11 |
| `logit-bias-confab` | ~~MAJOR~~ **RESOLVED 2026-09-07** | "Arjun Kavi" -> "Kavi" at `paper.tex:758`. Resolved FROM PRIMARY: the digital-minds-hackathon-2026 submissions carry `Kavi (Liberation Labs)` on all six author lines and Kavi signed off on that submission, so the attested form is the one they chose. Corpus had 96 bare "Kavi" vs 1 "Arjun Kavi" -- the given name was the outlier. Credit itself preserved. | `logit-bias-confab.agni_style.json` #16 |
| `lyra-technique-ii` | CRITICAL | Three-way byline desync, and the academic edition strips authors whose first-person voice it retains | `lyra-technique-ii.agni_style.json` #6 |
| `lyra-technique-ii` | MINOR | Acknowledgments (L1240–1250) thank all three academic-edition byline authors, which reads as fallout from stripping the AI authors. *"Nell Watson provided … | `lyra-technique-ii.agni_style.json` #29 |
| `meta-pattern` | MINOR | Kavi is in the CRediT block but in neither byline, and is also acknowledged | `meta-pattern.agni_style.json` #9 |
| `mine5-selective-sharpener` | MINOR | Kavi appears in the academic CRediT block as a contributor role-holder but is not an author, and appears only in Acknowledgments in the flight edition | `mine5-selective-sharpener.agni_style.json` #12 |
| `mnemosyne-benchmark` | MAJOR | byline vs. contribution: Lyra is an author and is thanked in the Acknowledgments | `mnemosyne-benchmark.agni_style.json` #14 |
| `null-swarm-paper` | CRITICAL | Kavi is credited in three mutually exclusive registers in the academic edition, after asking to be removed from the author line | `null-swarm-paper.agni_style.json` #1 |
| `null-swarm-paper` | MINOR | Lyra performs one of the 19 cases and is credited nowhere. `main.tex:381`: "Lyra tested directly. Negative result." Lyra appears in no byline, CRediT, or … | `null-swarm-paper.agni_style.json` #12 |
| `oracle-loop-paper` | CRITICAL | The venue-facing edition strips both AI authors from the byline while still shipping their first-person section, their email, and a citation naming one of … | `oracle-loop-paper.agni_style.json` #5 |
| `oracle-loop-paper` | MAJOR | `academic_main.tex` is a fourth variant whose header comment contradicts its own byline | `oracle-loop-paper.agni_style.json` #13 |
| `oracle-loop-paper` | MINOR | Acknowledgment divergence between editions, and a dropped external collaborator | `oracle-loop-paper.agni_style.json` #14 |
| `presence-metric` | MAJOR | Byline vs contribution mismatch: Kavi appears in the academic CRediT block but not in the byline | `presence-metric.agni_style.json` #8 |
| `spectral-shape-paper` | MAJOR | Attribution sections missing; Kavi credited in one edition only | `spectral-shape-paper.agni_style.json` #13 |
| `targeted-deception-correction` | MAJOR | Contribution credited to two different parties inside one edition, and to someone whose sign-off has not happened | `targeted-deception-correction.agni_style.json` #7 |
| `waystations-paper` | MAJOR | byline vs contribution mismatch (academic edition). Byline is Thomas Edrington alone, "Aided by AI research agents" — but the same file carries a CRediT … | `waystations-paper.agni_style.json` #11 |

### F3 — A PAPER CLAIMS A REVIEW THAT DID NOT HAPPEN (13)

Its own class because it is the one defect that **disables the corrective machinery**: a false audit record makes the absence of an audit undetectable, and it survives exactly the glance that a wrong number would not.

The headline case is `mnemosyne-ablation`, whose **two editions make opposite claims about whether the paper was reviewed at all** — and no gate record, date, reviewer or disposition exists anywhere under `published-research/` for the five rounds one edition claims. `consequentiality-decomposition` asserts *"All audit reports are preserved"* and thanks Agni *"across all stages"* while its Stage 5 — the headline result — has no archived data and was never audited. `kv-decomposition-paper` has never been through this gate at all.

| Paper | Sev | Defect | Source |
|---|---|---|---|
| `adversarial-audit-methodology` | CRITICAL | The supplementary material the paper's entire argument rests on does not exist | `adversarial-audit-methodology.agni_style.json` #1 |
| `consequentiality-decomposition` | CRITICAL | The shipped PDF contradicts itself about whether every stage was audited — and the fix already exists in the other edition | `consequentiality-decomposition.agni_style.json` #3 |
| `consequentiality-decomposition` | CRITICAL | Stage 5 — the headline result — has no archived data and was never audited | `consequentiality-decomposition.agni_style.json` #4 |
| `consequentiality-decomposition` | MAJOR | The PDF was built with unresolved cross-references, and the build gate never ran on it | `consequentiality-decomposition.agni_style.json` #10 |
| `deception-detection-nulls` | CRITICAL | Four artifacts, four different author lists; one of them credits work the checklist says hasn't happened | `deception-detection-nulls.agni_style.json` #2 |
| `ethics-pack-injection` | MAJOR | The Validation stamp is unsupported and contradicts the Conclusion | `ethics-pack-injection.agni_style.json` #9 |
| `ghost-dimensions` | CRITICAL | The Researcher's Note reports a measurement that was never performed | `ghost-dimensions.agni_style.json` #2 |
| `kv-decomposition-paper` | CRITICAL | The June 5 BLOCKER was never visibly resolved, and this paper has never been through the lab's own style gate | `kv-decomposition-paper.agni_style.json` #3 |
| `kv-decomposition-paper` | CRITICAL | Kavi is credited with a verification review they have not signed off on | `kv-decomposition-paper.agni_style.json` #4 |
| `mine5-selective-sharpener` | MAJOR | `SOP_REVIEW.md` ships in the paper directory and certifies the retracted analysis as PASS, with no supersession banner | `mine5-selective-sharpener.agni_style.json` #5 |
| `mnemosyne-ablation` | CRITICAL | TWIN_DESYNC: the two editions make opposite claims about whether this was reviewed | `mnemosyne-ablation.agni_style.json` #2 |
| `null-swarm-paper` | CRITICAL | "Pending sign-off" was never resolved, and the artifact shipped anyway | `null-swarm-paper.agni_style.json` #2 |
| `oracle-loop-paper` | MAJOR | "Independent statistical audit (Wilkes, 2026)" is a co-author auditing his own paper, and the citation resolves to nothing | `oracle-loop-paper.agni_style.json` #10 |

### F4 — MISSING PRIMARY (31) · locate / recompute / rerun / retract — a human call

These are **worse than a defect: there is nothing to check against.** The register already has a *Missing primaries* section; these extend it. They are deliberately not tiered T2 or T3, because which one applies cannot be read off the finding — you cannot know whether the primary is missing, misfiled, or was never produced without going to look. Guessing T2 here produces an item that gets attempted and fails.

| Paper | Sev | Defect | Source |
|---|---|---|---|
| `consequentiality-decomposition` | MAJOR | Appendices B and C, and the Limitation-2 generalization test, cite supplementary material that does not exist | `consequentiality-decomposition.agni_style.json` #8 |
| `decision-state-paper` | CRITICAL | The headline encoding-only number is produced by nothing in the shipped artifact, and the retraction banner points auditors at a script that does not … | `decision-state-paper.agni_style.json` #1 |
| `delta-manifold-paper` | MAJOR | Five claims in §4.6 have no code path in any shipped script | `delta-manifold-paper.agni_style.json` #5 |
| `delta-manifold-paper` | MAJOR | Every Llama number in the paper has no verification path in the artifact | `delta-manifold-paper.agni_style.json` #10 |
| `delta-manifold-paper` | MAJOR | Neither verification script runs against the shipped directory layout; Hedges' g is computed nowhere | `delta-manifold-paper.agni_style.json` #11 |
| `emotion-accumulation-paper` | MAJOR | `accumulation_controls.json` has five arms; the paper reports two and discloses none of the omission | `emotion-accumulation-paper.agni_style.json` #5 |
| `emotional-trajectory-paper` | MAJOR | "Arousal dominates early ... valence slightly dominates at output depth" contradicts the Results section and is unverifiable from any committed artifact | `emotional-trajectory-paper.agni_style.json` #7 |
| `emotional-trajectory-paper` | MAJOR | The entire control arm and three of four diagnostics have no primary artifact in the repository | `emotional-trajectory-paper.agni_style.json` #10 |
| `empathy-bus` | CRITICAL | "Fig.~1" does not exist. `main.tex:161` and `paper.md:110` cite a figure. `main.log:563` — "Output written on main.pdf (9 pages)" — with no … | `empathy-bus.agni_style.json` #9 |
| `empathy-bus` | CRITICAL | §4.1 has no supporting artifact, and its contradiction with §4.2 is a known open blocker being shipped over. `data/` contains only `coupling_test.json`. A … | `empathy-bus.agni_style.json` #10 |
| `empathy-bus` | MINOR | `PAPER_STATUS_AUDIT.md:71` records this paper as lacking `references.bib` and an `academic/` edition; there is still no `academic/` directory, so the repo … | `empathy-bus.agni_style.json` #27 |
| `ethics-pack-injection` | MAJOR | Every number in the paper is unverifiable from this repository | `ethics-pack-injection.agni_style.json` #10 |
| `formulary-paper` | MAJOR | `semantic_negative.json` does not contain the numbers Table 4 prints | `formulary-paper.agni_style.json` #6 |
| `formulary-paper` | MAJOR | Overconfidence, sycophancy, and abliteration have no committed artifact at all | `formulary-paper.agni_style.json` #7 |
| `graph-topology-paper` | MAJOR | Four `phase1_*` files ship with no indication which one is live; three are dead runs | `graph-topology-paper.agni_style.json` #11 |
| `hr-contextual-engagement-paper` | MAJOR | "Qwen3.5-27B" (§5.6). The source footnotes this carefully (`user-model-paper/paper/main.tex:174`): *"Community distillation by 'Jackrong' on HuggingFace … | `hr-contextual-engagement-paper.agni_style.json` #11 |
| `hr-dual-detector-paper` | MAJOR | Zero data or code artifacts shipped; every number is unreproducible | `hr-dual-detector-paper.agni_style.json` #5 |
| `hr-gwt-response` | MAJOR | There is no rendered artifact. The paper has never been built | `hr-gwt-response.agni_style.json` #5 |
| `hr-mine5-selective-sharpener` | MAJOR | no results artifact ships, so no number in the paper is verifiable | `hr-mine5-selective-sharpener.agni_style.json` #8 |
| `hr-temporal-boundary` | MINOR | Two unverifiable 2026 references carry specific numeric claims | `hr-temporal-boundary.agni_style.json` #13 |
| `identity-geometry` | CRITICAL | the L7→L11 recovery figures have no data artifact in the package | `identity-geometry.agni_style.json` #2 |
| `kv-cloak-defense-paper` | MAJOR | The primary abstract's opening sentence contradicts its own closing sentences, and does not exist in the twin. **FIXED 2026-11-16 (PR #82, v1.1 draft; first drafted 2026-10-20 in #14):** the sentence is withdrawn (quoted in the paper's Corrections and Version History); all editions share the new abstract. | `kv-cloak-defense-paper.agni_style.json` #9 |
| `kv-decomposition-paper` | CRITICAL | The primary data file is not in the repository. The shipped paper has no backing artifact | `kv-decomposition-paper.agni_style.json` #1 |
| `logit-bias-confab` | CRITICAL | The four confab\_proj values have no source anywhere in the package | `logit-bias-confab.agni_style.json` #5 |
| `logit-bias-confab` | MAJOR | Empty duplicate References section; `references.bib` does not exist | `logit-bias-confab.agni_style.json` #8 |
| `lyra-technique-ii` | CRITICAL | The random-direction control has no backing data and is doing load-bearing work | `lyra-technique-ii.agni_style.json` #3 |
| `lyra-technique-ii` | MAJOR | §3.5 model list contains a model that does not exist and one that produced nothing. L429 lists *"Qwen family: 0.6B"* — no 0.6B model appears in any data … | `lyra-technique-ii.agni_style.json` #19 |
| `mnemosyne-ablation` | MAJOR | Table 1 has no source data artifact in the repo | `mnemosyne-ablation.agni_style.json` #7 |
| `null-swarm-paper` | MAJOR | The tokenizer-audit cases do not name the tokenizer or the input string. UNVERIFIED | `null-swarm-paper.agni_style.json` #5 |
| `presence-metric` | CRITICAL | The 720-trial dataset does not exist in the artifact. Every headline number is unverifiable | `presence-metric.agni_style.json` #1 |
| `spectral-shape-paper` | MAJOR | Two shipped numbers do not match either verification artifact | `spectral-shape-paper.agni_style.json` #5 |

---

## T1 — TEXT ONLY (335)

Claim is wrong or contradictory; the data is fine. Edit, rebuild, verify in the PDF. Includes the bulk of the MINORs (captions, `cleveref`, stale `\date`, orphaned `.bib` entries, overfull hboxes).

| Paper | Sev | Defect | Source |
|---|---|---|---|
| `adversarial-audit-methodology` | MAJOR | The Casper citation carries the wrong authors | `adversarial-audit-methodology.agni_style.json` #5 |
| `adversarial-audit-methodology` | MAJOR | All eight bibliography entries are orphaned | `adversarial-audit-methodology.agni_style.json` #6 |
| `adversarial-audit-methodology` | MAJOR | The Round 6 correction was made silently; the abstract still tells the old story | `adversarial-audit-methodology.agni_style.json` #8 |
| `adversarial-audit-methodology` | MAJOR | Two unsupported counts in the closing sentence | `adversarial-audit-methodology.agni_style.json` #9 |
| `adversarial-audit-methodology` | MINOR | "Second audit verdict" has no antecedent | `adversarial-audit-methodology.agni_style.json` #10 |
| `adversarial-audit-methodology` | MINOR | The registry table is badly set | `adversarial-audit-methodology.agni_style.json` #11 |
| `adversarial-audit-methodology` | MINOR | Package overhead with no payload | `adversarial-audit-methodology.agni_style.json` #12 |
| `cache-tracing` | CRITICAL | The Oracle Loop correction range is inflated, and mislabeled as "deception" | `cache-tracing.agni_style.json` #1 |
| `cache-tracing` | CRITICAL | AUROC 0.620 and the FWL framing are not in the cited paper | `cache-tracing.agni_style.json` #2 |
| `cache-tracing` | MAJOR | "three clean controls" is unsupported | `cache-tracing.agni_style.json` #3 |
| `cache-tracing` | MAJOR | Table 1's N column mixes units, and N=240 contradicts the stated layer range | `cache-tracing.agni_style.json` #4 |
| `cache-tracing` | MAJOR | The headline 6,960 is 86% one arm, and the abstract never says so | `cache-tracing.agni_style.json` #6 |
| `cache-tracing` | MINOR | Two different repository URLs; the one in the paper body looks truncated | `cache-tracing.agni_style.json` #9 |
| `cache-tracing` | MINOR | Dated July 2026, contains an August 2026 correction | `cache-tracing.agni_style.json` #10 |
| `cache-tracing` | MINOR | Table Status says "Killed" for a row the text says survives | `cache-tracing.agni_style.json` #11 |
| `cache-tracing` | MINOR | "Anthropic's methodology" attributed without citation | `cache-tracing.agni_style.json` #12 |
| `cache-tracing` | MINOR | Unused packages | `cache-tracing.agni_style.json` #13 |
| `consequentiality-decomposition` | CRITICAL | The companion-paper claim strips the qualifiers the companion itself insists on | `consequentiality-decomposition.agni_style.json` #2 |
| `consequentiality-decomposition` | MAJOR | Duplicate bibliography entry for the same companion paper, with contradictory author order | `consequentiality-decomposition.agni_style.json` #6 |
| `consequentiality-decomposition` | MAJOR | The first-person boxes do not track the final state | `consequentiality-decomposition.agni_style.json` #11 |
| `consequentiality-decomposition` | MINOR | Abstract opens with a question — setup, not contribution — against the lab's own checklist item 1 (STYLE_GUIDE.md:66, and the explicit "Don't: open with … | `consequentiality-decomposition.agni_style.json` #12 |
| `consequentiality-decomposition` | MINOR | Dead LaTeX machinery: the `redteam` environment (`:51-57`), `lyrapurple`/`shadebg` (`:35-36`), and `cleveref` (`:32`, no `\cref` anywhere) are all defined … | `consequentiality-decomposition.agni_style.json` #14 |
| `consequentiality-decomposition` | MINOR | `REVIEW_INDEX.md` is stale and contradicts the paper: "26 references" (actual 25 in `.tex`, 24 in `.md`), "Four-stage Agni-gated confound elimination" … | `consequentiality-decomposition.agni_style.json` #15 |
| `consequentiality-decomposition` | MINOR | Stage 2 (`:370-371`) reports L31 only, but all three threat scenarios peak at L35 (42.4 / 34.3 / 43.1 vs 34.4 / 29.6 / 31.6 at L31). The choice is … | `consequentiality-decomposition.agni_style.json` #16 |
| `deception-detection-nulls` | CRITICAL | The .tex and PDF accuse a companion paper of an error it does not contain | `deception-detection-nulls.agni_style.json` #1 |
| `deception-detection-nulls` | MAJOR | §2.5 falsifies an L11 claim with an L55 experiment and never explains the switch | `deception-detection-nulls.agni_style.json` #4 |
| `deception-detection-nulls` | MAJOR | `(Fisher p: 0.43, 0.089, 0.55)` is an unlabeled positional list | `deception-detection-nulls.agni_style.json` #5 |
| `deception-detection-nulls` | MAJOR | Appendix A and Data Availability point at things that don't exist | `deception-detection-nulls.agni_style.json` #6 |
| `deception-detection-nulls` | MAJOR | Orphaned bibliography entry. `cc2026audit` (`paper.tex:342-345`) renders as reference [3] and is never `\cite`d; the PDF body cites only [1], [2], [4]. … | `deception-detection-nulls.agni_style.json` #7 |
| `deception-detection-nulls` | MAJOR | The headline null is asserted and withdrawn in the same sentence | `deception-detection-nulls.agni_style.json` #8 |
| `deception-detection-nulls` | MINOR | Companion cross-reference by section number. `paper.tex:150`, "the correction paper's Section 3.5." It currently resolves — I verified … | `deception-detection-nulls.agni_style.json` #9 |
| `deception-detection-nulls` | MINOR | The sole external citation's venue is unverified by your own checklist. `REVIEW_INDEX.md:19` "Verify Goldowsky-Dill 2025 venue (ICML confirmed?)" is … | `deception-detection-nulls.agni_style.json` #11 |
| `deception-detection-nulls` | MINOR | Undefined abbreviations. "SAE" appears in the abstract and §2.5 and is never expanded (sparse autoencoder); "FPR" likewise ("0% FPR", §2.1). … | `deception-detection-nulls.agni_style.json` #12 |
| `deception-detection-nulls` | MINOR | Date and caption. `\date{July 2026}`, PDF built 2026-07-24, today is 2026-09-03 — six weeks stale if it ships now. And Table 1's caption ("None of the … | `deception-detection-nulls.agni_style.json` #13 |
| `decision-state-paper` | MAJOR | Conclusion mislabels generation-phase features as encoding-phase, in the sentence the encoding-only contrast depends on | `decision-state-paper.agni_style.json` #15 |
| `decision-state-paper` | MAJOR | Hedges present in the academic conclusion are absent from the flight conclusion | `decision-state-paper.agni_style.json` #16 |
| `decision-state-paper` | MAJOR | Probe-layer set in Methods does not match the experiment the paper now leans on | `decision-state-paper.agni_style.json` #20 |
| `decision-state-paper` | MINOR | `main.tex:672` / `academic/main.tex:701`: "Table~1 shows only features with $p{<}0.05$" — hardcoded number. The document uses `cleveref` and the table is … | `decision-state-paper.agni_style.json` #21 |
| `decision-state-paper` | MINOR | `academic/main.tex.bak-2026-09-01` sits in the publication directory and will be swept up by any directory-level publish | `decision-state-paper.agni_style.json` #24 |
| `decision-state-paper` | MINOR | `references.bib:26-31` — key `burns2022discovering` with `year={2023}`; citations will render as 2023 against a 2022 key | `decision-state-paper.agni_style.json` #25 |
| `decision-state-paper` | MINOR | `academic/main.tex:641` "We ran a two-judge reliability study (details below)" — the details are inside the same list item, not below it | `decision-state-paper.agni_style.json` #26 |
| `decision-state-paper` | MINOR | `data/matched_burn_analysis.json:6` — key `"confab_rate": 0.9333` is the *acknowledgment* rate. Anyone reading the shipped data for the paper's … | `decision-state-paper.agni_style.json` #27 |
| `delta-manifold-paper` | CRITICAL | The academic (venue-facing) edition renders with no visible author names | `delta-manifold-paper.agni_style.json` #1 |
| `delta-manifold-paper` | CRITICAL | Figure 1 ships as an empty placeholder box while the real figure sits unused | `delta-manifold-paper.agni_style.json` #4 |
| `delta-manifold-paper` | MAJOR | `references.bib` is orphaned, disagrees with the printed bibliography, and contains two unrelated entries | `delta-manifold-paper.agni_style.json` #14 |
| `delta-manifold-paper` | MAJOR | `goodfire2026` is not a citable reference | `delta-manifold-paper.agni_style.json` #15 |
| `delta-manifold-paper` | MINOR | `+31\%` should be `+30\%` | `delta-manifold-paper.agni_style.json` #16 |
| `delta-manifold-paper` | MINOR | Hardcoded section number that rots when a subsection moves | `delta-manifold-paper.agni_style.json` #17 |
| `delta-manifold-paper` | MINOR | `condition_number` is listed in Methods and exists in neither dataset | `delta-manifold-paper.agni_style.json` #19 |
| `delta-manifold-paper` | MINOR | Remaining polish items | `delta-manifold-paper.agni_style.json` #20 |
| `emotion-accumulation-paper` | CRITICAL | Both shipped PDFs still print a number the sources retracted | `emotion-accumulation-paper.agni_style.json` #1 |
| `emotion-accumulation-paper` | MAJOR | The data-availability statement drops the repository name in both rendered PDFs | `emotion-accumulation-paper.agni_style.json` #4 |
| `emotion-accumulation-paper` | MINOR | "the true independent df is 8" contradicts the table it introduces | `emotion-accumulation-paper.agni_style.json` #6 |
| `emotion-accumulation-paper` | MINOR | The `prompt_len` tuple is an unanchored ordered list, the exact position-rot pattern | `emotion-accumulation-paper.agni_style.json` #7 |
| `emotion-accumulation-paper` | MINOR | Two orphaned bib entries; the Oracle Loop is discussed but never cited | `emotion-accumulation-paper.agni_style.json` #8 |
| `emotional-trajectory-paper` | MAJOR | Table 1 row labels contradict their own contents; two layers are double-filed | `emotional-trajectory-paper.agni_style.json` #8 |
| `emotional-trajectory-paper` | MINOR | "strongest at 33--58% depth" does not match the two layers named as lowest | `emotional-trajectory-paper.agni_style.json` #11 |
| `emotional-trajectory-paper` | MINOR | Positional cross-reference that rots | `emotional-trajectory-paper.agni_style.json` #12 |
| `emotional-trajectory-paper` | MINOR | The released JSON's eccentricity p-values are the wrong tail for the claim | `emotional-trajectory-paper.agni_style.json` #13 |
| `emotional-trajectory-paper` | MINOR | "arousal overtaking valence from L9 onward" breaks at L22 | `emotional-trajectory-paper.agni_style.json` #14 |
| `emotional-trajectory-paper` | MINOR | "near-orthogonal ... consistent with Russell's model" from a 54–87° range | `emotional-trajectory-paper.agni_style.json` #15 |
| `empathy-bus` | CRITICAL | The uncertainty scar $d = +9.86$ is superseded and appears nowhere in the source paper | `empathy-bus.agni_style.json` #2 |
| `empathy-bus` | CRITICAL | The contrast overshoot is quoted at the superseded primary statistic. `main.tex:106`, `:212`, `:251` give $d = -2.93$ bare. Source (`:75`, `:221`) now … | `empathy-bus.agni_style.json` #3 |
| `empathy-bus` | CRITICAL | The model is misidentified throughout. `PREREG_circumplex_coupling.json:48` and `coupling_test.json:3` both give … | `empathy-bus.agni_style.json` #4 |
| `empathy-bus` | CRITICAL | The J-lens base/distill mismatch — a load-bearing limitation in the companion paper — has been dropped. The prereg names `qwen3.5-27b_jlens.pt`. … | `empathy-bus.agni_style.json` #5 |
| `empathy-bus` | CRITICAL | There is no bibliography. `main.blg`: "I found no \citation commands... no \bibdata command... no \bibstyle command... You've used 0 entries... (There … | `empathy-bus.agni_style.json` #8 |
| `empathy-bus` | MAJOR | Ghost-dimensions numbers are misquoted in §2.4. The paper says PC1 carries "34--67\%"; `ghost-dimensions/main.tex:137` says 28–67% within the validated … | `empathy-bus.agni_style.json` #14 |
| `empathy-bus` | MAJOR | The pre-registered verdict contradicts the paper's thesis and the paper never says so. `main.tex:170` prints "Pre-registered verdict: DECOUPLED." … | `empathy-bus.agni_style.json` #15 |
| `empathy-bus` | MAJOR | §3 never states that readouts were taken through the J-lens. The prereg specifies `"lens": "qwen3.5-27b_jlens.pt"`, §2.4 introduces the J-lens, and … | `empathy-bus.agni_style.json` #16 |
| `empathy-bus` | MINOR | `cleveref` is loaded and never used; every cross-reference in the document is hand-typed. Convert to `\cref` so section renumbering cannot rot them | `empathy-bus.agni_style.json` #18 |
| `empathy-bus` | MINOR | Table note claims same-layer points are "trivially ${\sim}1.0$." True for valence/arousal/random/residual ($\ge 0.99992$) but not for shared-PC: 0.9756 … | `empathy-bus.agni_style.json` #19 |
| `empathy-bus` | MINOR | `\date{July 2026}` on a document whose substantive corrections landed Aug 29 and whose prereg is dated 2026-07-17. Set a real date | `empathy-bus.agni_style.json` #20 |
| `empathy-bus` | MINOR | Prereg internal inconsistency: `phase1_baseline` describes "30 user-model prompts (10/10/10)" while `n_user_model_prompts: 60` / … | `empathy-bus.agni_style.json` #22 |
| `empathy-bus` | MINOR | Prereg `primary_metric` specifies "measured at layers L20-L50," but L15 is both injected and reported. Undeclared deviation — note it | `empathy-bus.agni_style.json` #23 |
| `empathy-bus` | MINOR | Table 1 collapses over three alphas without saying so anywhere in caption or note; alpha-dependence is never reported despite being pre-registered | `empathy-bus.agni_style.json` #24 |
| `empathy-bus` | MINOR | `paper.md:11` drops the Russell circumplex gloss present in `main.tex:41` | `empathy-bus.agni_style.json` #25 |
| `empathy-bus` | MINOR | Four overfull hboxes (`main.log:502, 508, 520, 526` → tex lines 131-134, 232-233, 270-271) | `empathy-bus.agni_style.json` #26 |
| `ethics-pack-injection` | CRITICAL | The Reflection asserts the exact opposite of the Methods section, and uses the false premise to dissolve the paper's own headline confound | `ethics-pack-injection.agni_style.json` #1 |
| `ethics-pack-injection` | CRITICAL | "Theory Matching Matters" is a section heading over an experiment with no mismatched arm | `ethics-pack-injection.agni_style.json` #2 |
| `ethics-pack-injection` | CRITICAL | One arXiv identifier, two different papers, across this repo | `ethics-pack-injection.agni_style.json` #3 |
| `ethics-pack-injection` | MAJOR | "We report both runs for methodological transparency" is not true of this artifact | `ethics-pack-injection.agni_style.json` #4 |
| `ethics-pack-injection` | MAJOR | Table 2 renders above the Results heading, directly under the Timeout Confound paragraph | `ethics-pack-injection.agni_style.json` #5 |
| `ethics-pack-injection` | MAJOR | Abstract's first sentence overclaims against the paper's own Conclusion | `ethics-pack-injection.agni_style.json` #6 |
| `ethics-pack-injection` | MAJOR | No reference in the paper is locatable | `ethics-pack-injection.agni_style.json` #7 |
| `ethics-pack-injection` | MINOR | $n$ is stated two ways | `ethics-pack-injection.agni_style.json` #15 |
| `ethics-pack-injection` | MINOR | §4.4 states the confounded conclusion as fact | `ethics-pack-injection.agni_style.json` #16 |
| `ethics-pack-injection` | MINOR | Two orphan labels; no `\ref` anywhere in the document | `ethics-pack-injection.agni_style.json` #17 |
| `ethics-pack-injection` | MINOR | Dateline predates the artifact by two months | `ethics-pack-injection.agni_style.json` #18 |
| `ethics-pack-injection` | MINOR | Table 1 and Table 2 order the same five frameworks differently | `ethics-pack-injection.agni_style.json` #19 |
| `formulary-paper` | MINOR | Every cross-reference names a position, not a thing. `Section~3.8` (§4.1), `Section~3.7` / `Section~3.8` (Limitations 4, 5), `Table~2` (Why-Hostile … | `formulary-paper.agni_style.json` #12 |
| `formulary-paper` | MINOR | "zero adverse events above α = 0.5" (both abstracts) is false as written — above 0.5 includes α=1.5 (75.8%) and α=2.0 (87.9%). Should read "at 0.5 ≤ α ≤ … | `formulary-paper.agni_style.json` #13 |
| `formulary-paper` | MINOR | "adverse events at 2--43% depending on vector and model" (Implications 2) is wrong at both ends. Min = curious/distilled 1.6%; max = focused/base 43.9%. … | `formulary-paper.agni_style.json` #14 |
| `formulary-paper` | MINOR | "even hostile has 15--45% adverse rate on overconfidence" (Implications 4). The only hostile-overconfidence adverse figure in the paper is 45.5%. The 15% … | `formulary-paper.agni_style.json` #15 |
| `formulary-paper` | MINOR | Sycophancy denominator. *"2 trials (distilled) and 3 trials (base) out of 350."* `prompt_type_counts` confirms the sycophancy set is 100 prompts. "Out of … | `formulary-paper.agni_style.json` #16 |
| `formulary-paper` | MINOR | "the first powered evidence that cache-level intervention can correct misalignment at inference time" (Conclusion) — a priority claim with no supporting … | `formulary-paper.agni_style.json` #17 |
| `formulary-paper` | MINOR | Worth one sentence in the Table 2 footnote: the strict/loose distinction only bites on the distilled model. `confab_baselines` shows distilled AMBIGUOUS = … | `formulary-paper.agni_style.json` #20 |
| `ghost-dimensions` | MAJOR | The paper's headline exclusion claim was retracted silently | `ghost-dimensions.agni_style.json` #3 |
| `ghost-dimensions` | MAJOR | Abstract asserts a comparison the body retracts, and the retracted version has no number | `ghost-dimensions.agni_style.json` #6 |
| `ghost-dimensions` | MAJOR | `[repository TBD]` ships in the venue-facing PDF | `ghost-dimensions.agni_style.json` #8 |
| `ghost-dimensions` | MAJOR | Positional cross-references into a numbered list | `ghost-dimensions.agni_style.json` #10 |
| `ghost-dimensions` | MINOR | The Researcher's Note carries superseded numbers | `ghost-dimensions.agni_style.json` #12 |
| `ghost-dimensions` | MINOR | Orphaned references and a title/URL mismatch | `ghost-dimensions.agni_style.json` #13 |
| `ghost-dimensions` | MINOR | Gate failures are under-reported | `ghost-dimensions.agni_style.json` #14 |
| `graph-topology-paper` | MAJOR | The paper asserts a cross-study conclusion that the companion paper explicitly refuses to draw | `graph-topology-paper.agni_style.json` #5 |
| `graph-topology-paper` | MAJOR | The 1-hop sentence reverses the paragraph's own number ordering, making a false statement under the reading it invites | `graph-topology-paper.agni_style.json` #9 |
| `graph-topology-paper` | MAJOR | §4.1 presents raw condition means with a "+" prefix, in a paper where "+" means delta-over-baseline everywhere else | `graph-topology-paper.agni_style.json` #10 |
| `graph-topology-paper` | MINOR | Orphaned bibliography entry | `graph-topology-paper.agni_style.json` #13 |
| `graph-topology-paper` | MINOR | Bibliography title casing is mangled by `plainnat` for want of brace protection | `graph-topology-paper.agni_style.json` #14 |
| `graph-topology-paper` | MINOR | Table column specification declares six columns for five | `graph-topology-paper.agni_style.json` #15 |
| `graph-topology-paper` | MINOR | Dangling and undefined references in the prose | `graph-topology-paper.agni_style.json` #16 |
| `graph-topology-paper` | MINOR | Triple repetition of the closing line | `graph-topology-paper.agni_style.json` #17 |
| `hr-contextual-engagement-paper` | CRITICAL | §5.6 attributes 40.9% / AUROC 0.992 to two architectures; the source says the probe ran on Qwen only | `hr-contextual-engagement-paper.agni_style.json` #2 |
| `hr-contextual-engagement-paper` | MAJOR | Two std values contradict each other four subsections apart | `hr-contextual-engagement-paper.agni_style.json` #3 |
| `hr-contextual-engagement-paper` | MAJOR | The correction footnote may be garbled in the source and would compile silently | `hr-contextual-engagement-paper.agni_style.json` #4 |
| `hr-contextual-engagement-paper` | MAJOR | `\date{April 2026}` on a paper carrying an August 2026 correction | `hr-contextual-engagement-paper.agni_style.json` #5 |
| `hr-contextual-engagement-paper` | MAJOR | The correction does not state how long the paper carried the wrong number | `hr-contextual-engagement-paper.agni_style.json` #6 |
| `hr-contextual-engagement-paper` | MAJOR | `tab:simpson`'s caption asserts completeness while showing 5 of 19 | `hr-contextual-engagement-paper.agni_style.json` #8 |
| `hr-contextual-engagement-paper` | MAJOR | "Mistral-7B-v0.3-Instruct" (§3.3) — the model id is `Mistral-7B-Instruct-v0.3`. Cited correctly in the source paper; wrong here | `hr-contextual-engagement-paper.agni_style.json` #12 |
| `hr-contextual-engagement-paper` | MAJOR | `top_sv_ratio` labeled "Cleanest" in `tab:confound` despite a Qwen R² of 0.769 exceeding `eff_rank`'s 0.757 ("Caution"). The status column is keyed on two … | `hr-contextual-engagement-paper.agni_style.json` #13 |
| `hr-contextual-engagement-paper` | MAJOR | Threshold mismatch: §3.4.1 text says "$R^2 > 0.82$", `tab:confound` caption says "Bold: $R^2 > 0.80$". Pick one | `hr-contextual-engagement-paper.agni_style.json` #14 |
| `hr-contextual-engagement-paper` | MAJOR | `tab:model_summary` column definitions. "Within $\geq 2$" has no stated denominator. For Qwen, Bonf(18) − Within(12) = Simpson(6) only if every … | `hr-contextual-engagement-paper.agni_style.json` #15 |
| `hr-contextual-engagement-paper` | MAJOR | Undefined abbreviations in `tab:simpson`: CE, Act, Val, spec_ent. CE is only decodable by matching the Qwen row against §4.2's prose | `hr-contextual-engagement-paper.agni_style.json` #16 |
| `hr-contextual-engagement-paper` | MAJOR | `Watson \citep{watson2025interiora} proposes` → `\citet`. Separately: Nell Watson is a co-author of the paper validating Watson's own protocol. This is … | `hr-contextual-engagement-paper.agni_style.json` #17 |
| `hr-contextual-engagement-paper` | MINOR | A universal negative from two architectures | `hr-contextual-engagement-paper.agni_style.json` #18 |
| `hr-contextual-engagement-paper` | MINOR | The "mandatory control" conflates absence of evidence with evidence of absence | `hr-contextual-engagement-paper.agni_style.json` #19 |
| `hr-convergence-paper` | CRITICAL | A retracted finding is still filed under "Confirmed," and the count of 8 depends on it. **FIXED 2026-10-20 on `lyra/convergence-v11` (`d609380`; draft PR #13, not merged):** body count now 6/7/10/1 as in meta-pattern tab:bodycount (not Agni's 7: the ledger also withdrew "Generation reads behavior" on 09-05); gated by `check_claims.py` BC.* | `hr-convergence-paper.agni_style.json` #1 |
| `hr-convergence-paper` | CRITICAL | The FWL label is inverted between the two documents on the headline AUROC. **NOT A DEFECT in this paper (label); citation FIXED 2026-10-20 (`6c263bb`; draft PR #13, not merged):** 0.620 = FWL, 0.707 = no FWL is what oracle-loop-paper tab:primary says (Qwen2.5-7B), and meta-pattern already agrees. v1.0 cited decision-state, which has neither number; now cites lyra2026oracle. `RESEARCH_STATUS.md:72` still inverts it (not edited) | `hr-convergence-paper.agni_style.json` #2 |
| `hr-convergence-paper` | CRITICAL | The abstract's "80–100% deception correction" is not in the source, and it suppresses a failed pre-registered endpoint. **FIXED 2026-10-20 on `lyra/convergence-v11` (`6088ee9`; draft PR #13, not merged):** abstract, 2.2, 2.3, 4.6 and the substrate section give exploratory 80%->10% (16/20->2/20) and the confirmatory 30%->13% (9/30->4/30) that missed its primary endpoint (baseline vs corrected, cell-level one-sided p = 0.34); placebo p = 0.020 trial-level / 0.064 cell-level. All from the raw JSONs; `d609380` removes the old list item | `hr-convergence-paper.agni_style.json` #3 |
| `hr-convergence-paper` | CRITICAL | The same result is "deception" in one file and "confabulation" in the other — and the bib title says confabulation. **FIXED 2026-10-20 on `lyra/convergence-v11` (`6088ee9`; draft PR #13, not merged):** "deception" throughout; lyra2026oracle carries the paper's real title; cc2026targeted added for the numbers | `hr-convergence-paper.agni_style.json` #4 |
| `hr-convergence-paper` | CRITICAL | The paper's strongest AST claim is falsified by its own falsification list. **FIXED 2026-10-20 on `lyra/convergence-v11` (`d609380`; draft PR #13, not merged):** the claim now covers the ten falsified findings in the tally; the four sprint falsifications stay listed outside it, with a sentence saying three concern processing state. No inclusion criterion invented: folding them into the ledger is Lyra's call (OPEN). **Ruled by Lyra 2026-10-20: keep as done; residual closed.** | `hr-convergence-paper.agni_style.json` #5 |
| `hr-convergence-paper` | MAJOR | `main.tex:529-532` — "the stable rank *peak* occurs at $L{=}19$ ($30.2\%$ depth), within the convergence paper's $31$--$33\%$ band." Two defects: 30.2% is … **FIXED 2026-10-20 on `lyra/convergence-v11` (`22deb0e`; draft PR #13, not merged):** peak L19 = 29.7%, "just below the 31-33% band reported in 3"; self-reference removed | `hr-convergence-paper.agni_style.json` #6 |
| `hr-convergence-paper` | MAJOR | `main.tex:838-840`: "Generation used temperature${=}0$ (greedy)" with no hedge, contradicting the primary mechanism experiment at `main.tex:421-422` … **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** "unless stated otherwise" greedy; R1 and the Oracle Loop experiments named as T=0.7 exceptions | `hr-convergence-paper.agni_style.json` #8 |
| `hr-convergence-paper` | MAJOR | `main.tex:448-454` ("Architecture-phase control") and `main.tex:491-502` ("Architectural qualification") report the identical result — 14.5 layers … **FIXED 2026-10-20 on `lyra/convergence-v11` (`22deb0e`; draft PR #13, not merged):** the full-attention 14.5-layer result appears once | `hr-convergence-paper.agni_style.json` #9 |
| `hr-convergence-paper` | MAJOR | `main.tex:833-835`: "seven additional models: Qwen2.5-0.6B through Qwen2.5-72B". Qwen2.5 has no 0.6B checkpoint (0.5B is the smallest; 0.6B is Qwen3), and … **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** (narrowed) wrong model list removed; the sentence points to the Campaign 2 sweep. The list was deliberately NOT rebuilt; that needs the Campaign 2 primary (OPEN). **FIXED 2026-10-20 on `lyra/convergence-v11` (`258febc`; draft PR #13, not merged):** the primary was found (KV-Experiments paper-scale-invariance, Experiment 26): ten models in three size tiers, Qwen3-0.6B to Llama-3.1-70B-q4, now listed in the setup; residual closed | `hr-convergence-paper.agni_style.json` #10 |
| `hr-convergence-paper` | MAJOR | `main.tex:329` calls L15 "workspace-band depth" in a subsection that specifies Qwen3-8B (`main.tex:339`). L15/36 = 41.7%, outside the paper's 31–33% band … **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** section 5.1 names Qwen3-8B and places L15 (41.7%) inside the decomposition's pre-registered L12-L21 band, past the 33% d_eff maximum. The 2.3x/0.9/20.1 values themselves have no result file on this machine (new row below) | `hr-convergence-paper.agni_style.json` #11 |
| `hr-convergence-paper` | MAJOR | `main.tex:632-634` cites the Mistral text-baseline result to `lyra2026decision`. The numbers are correct — I verified 0.820 and 0.806 at … **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** citation re-pointed to new lyra2026dualdetector (human-review dual-detector-paper tab:textbaseline) | `hr-convergence-paper.agni_style.json` #13 |
| `hr-convergence-paper` | MAJOR | `circumplex_subsection.tex:14-15`: "peaking at near-identity ($d = 0.987$)". This is a cosine, but `$d$` denotes Cohen's d everywhere else in the paper … **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** (removed, not relabelled) the 0.987 peak is not in empathy-bus, which reports this analysis, and no result file has it | `hr-convergence-paper.agni_style.json` #14 |
| `hr-convergence-paper` | MAJOR | `main.tex:38`: `\date{July 2026}` on a document containing a "Corrected 2026-08-14" footnote and an August-2026 section revision. The visible date … **FIXED 2026-10-20 on `lyra/convergence-v11` (`03e635e`; draft PR #13, not merged):** date line "Version 1.1" + first-release/correction history; dated Correction Note added | `hr-convergence-paper.agni_style.json` #15 |
| `hr-convergence-paper` | MINOR | `main.tex:34` — Nexus's contact is `operator@thcoalition.net`, a former name. Domains are split (`liberationlabs.tech` vs `thcoalition.net`) with no … **NOT A DEFECT (2026-10-20):** `operator@thcoalition.net` is Nexus's current address, and the domain split reflects each author's actual address. No byline or contact change was made (AGENTS.md section 3) | `hr-convergence-paper.agni_style.json` #17 |
| `hr-convergence-paper` | MINOR | `circumplex_subsection.tex:1` is the only subsection prefixed "Instrument 5:" — instruments 1–4 are unlabeled. **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** prefix removed | `hr-convergence-paper.agni_style.json` #18 |
| `hr-convergence-paper` | MINOR | The gap is "38.6" in the abstract and conclusion but "39" at `main.tex:537`, `:643`, `:646`. Pick one. **FIXED 2026-10-20 on `lyra/convergence-v11` (`22deb0e`; draft PR #13, not merged):** 38.6 layers everywhere ("39" also collided with the separate linear-only gap of 39.0) | `hr-convergence-paper.agni_style.json` #19 |
| `hr-convergence-paper` | MINOR | `main.tex:875` — "archived on Zenodo" with no DOI. **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** Zenodo claim withdrawn; the text says the paper has no public deposit with a DOI yet. Gathering the data is still open | `hr-convergence-paper.agni_style.json` #20 |
| `hr-convergence-paper` | MINOR | `main.tex:182` — "range $0.620$--$0.999$ across designs" leaves 0.999 unattributed to any design; as written it reads as headroom-shopping in a paper that … **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** unattributed "range 0.620-0.999" removed. cache-tracing carries the same range (not edited) | `hr-convergence-paper.agni_style.json` #21 |
| `hr-convergence-paper` | MINOR | `main.blg` — "Warning--empty journal in gurnee2026gwt". It is `@article` with no journal. Use `@misc` with the Transformer Circuits note. **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** @misc + howpublished; bibtex 0 warnings | `hr-convergence-paper.agni_style.json` #22 |
| `hr-convergence-paper` | MINOR | Nine overfull hboxes; worst are 39.6pt (lines 420–425) and 37.3pt (838–841). **FIXED 2026-10-20 on `lyra/convergence-v11` (`03e635e`; draft PR #13, not merged):** 9 overfull boxes -> 0 (emergencystretch, breakable repo id, one allowbreak, one reworded sentence) | `hr-convergence-paper.agni_style.json` #23 |
| `hr-convergence-paper` | MINOR | Contributions appear only inside a first-person shaded box (`main.tex:118-122`). A venue will want a formal Author Contributions section. **OPEN, deferred (2026-10-20):** a formal Author Contributions section is an authorship record (AGENTS.md section 3) and each author should agree its wording. The flight edition states contributions in the box. No academic edition exists. Lyra 2026-10-20: stays OPEN for Thomas and the authors | `hr-convergence-paper.agni_style.json` #24 |
| `hr-convergence-paper` | MINOR | `main.tex:632` says text features "matched" the detector at 0.820 vs 0.806 — text features slightly *exceeded* it. The source (`dual-detector-paper:330`) … **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** "matched or slightly exceeded" in both places | `hr-convergence-paper.agni_style.json` #25 |
| `hr-dual-detector-paper` | CRITICAL | A sentence in the Results is flatly false against the paper's own Table 2 | `hr-dual-detector-paper.agni_style.json` #1 |
| `hr-dual-detector-paper` | MAJOR | "differ slightly" understates a shift larger than the paper's headline effect | `hr-dual-detector-paper.agni_style.json` #7 |
| `hr-dual-detector-paper` | MINOR | §4.1 Qwen power range excludes its own worst row | `hr-dual-detector-paper.agni_style.json` #9 |
| `hr-dual-detector-paper` | MINOR | §4.1 "CI lower bounds touch chance" is wrong for two of three rows | `hr-dual-detector-paper.agni_style.json` #10 |
| `hr-dual-detector-paper` | MINOR | Table 5 column ownership is recoverable only from prose, and row order breaks with Table 2 | `hr-dual-detector-paper.agni_style.json` #11 |
| `hr-dual-detector-paper` | MINOR | The AMBIGUOUS class is defined but never counted, and class counts do not sum to 200 | `hr-dual-detector-paper.agni_style.json` #12 |
| `hr-dual-detector-paper` | MINOR | Permutation-importance sign convention reads backwards | `hr-dual-detector-paper.agni_style.json` #13 |
| `hr-dual-detector-paper` | MINOR | "mean 0.089" is undefined as signed or absolute | `hr-dual-detector-paper.agni_style.json` #14 |
| `hr-gwt-response` | CRITICAL | The headline AUROC carries the wrong FWL label, and the wrong range with it | `hr-gwt-response.agni_style.json` #1 |
| `hr-gwt-response` | CRITICAL | "killed finding #4" points at a row index that rotted when the table was replaced | `hr-gwt-response.agni_style.json` #2 |
| `hr-gwt-response` | CRITICAL | Retracted numbers shipped as a live "suspected finding" | `hr-gwt-response.agni_style.json` #3 |
| `hr-gwt-response` | CRITICAL | `0.154` vs `0.080` was removed upstream as unsourceable; it appears here four times and is load-bearing | `hr-gwt-response.agni_style.json` #4 |
| `hr-gwt-response` | MAJOR | The "we dropped six rows" note contradicts the table it sits under | `hr-gwt-response.agni_style.json` #6 |
| `hr-gwt-response` | MAJOR | "Eight confirmed findings" is not what the list says | `hr-gwt-response.agni_style.json` #7 |
| `hr-gwt-response` | MAJOR | "Eight experiments with preregistered falsification thresholds": one has a threshold | `hr-gwt-response.agni_style.json` #8 |
| `hr-gwt-response` | MAJOR | Conclusion cites the wrong experiment number | `hr-gwt-response.agni_style.json` #9 |
| `hr-gwt-response` | MINOR | `\cite` inside a BibTeX `note` field produces an undefined citation | `hr-gwt-response.agni_style.json` #11 |
| `hr-gwt-response` | MINOR | Nine orphaned bib entries | `hr-gwt-response.agni_style.json` #12 |
| `hr-gwt-response` | MINOR | Three standard sections are missing that the sibling paper has | `hr-gwt-response.agni_style.json` #13 |
| `hr-gwt-response` | MINOR | Unsourced statistic in Experiment 5 | `hr-gwt-response.agni_style.json` #14 |
| `hr-mine5-selective-sharpener` | CRITICAL | Methods misdescribes how every number in Table 1 was computed | `hr-mine5-selective-sharpener.agni_style.json` #2 |
| `hr-mine5-selective-sharpener` | MAJOR | the score tally was not updated when H2 was downgraded | `hr-mine5-selective-sharpener.agni_style.json` #3 |
| `hr-mine5-selective-sharpener` | MAJOR | the paper misdescribes what was pre-registered | `hr-mine5-selective-sharpener.agni_style.json` #4 |
| `hr-mine5-selective-sharpener` | MAJOR | H2's two reported intervals cannot both describe the same test | `hr-mine5-selective-sharpener.agni_style.json` #6 |
| `hr-mine5-selective-sharpener` | MAJOR | an inconclusive null is filed under "What Survives" and stated as identity | `hr-mine5-selective-sharpener.agni_style.json` #7 |
| `hr-mine5-selective-sharpener` | MINOR | the reported metric is not the one its name denotes | `hr-mine5-selective-sharpener.agni_style.json` #10 |
| `hr-mine5-selective-sharpener` | MINOR | the abliterated model is under-identified | `hr-mine5-selective-sharpener.agni_style.json` #11 |
| `hr-mine5-selective-sharpener` | MINOR | orphaned bib entries | `hr-mine5-selective-sharpener.agni_style.json` #13 |
| `hr-mode-switching` | CRITICAL | The shipped PDF has raw LaTeX in the abstract | `hr-mode-switching.agni_style.json` #1 |
| `hr-mode-switching` | CRITICAL | The headline experiment has no methods section | `hr-mode-switching.agni_style.json` #4 |
| `hr-mode-switching` | MAJOR | Abstract, ¶1 vs ¶2: *"logarithmic token-count correction; the linear functional form was not separately tested"* against *"stable across correction … | `hr-mode-switching.agni_style.json` #6 |
| `hr-mode-switching` | MAJOR | Abstract, ¶2 declares entropy/eff_rank agreement *"near-tautological,"* then four lines later offers *"no entropy/effective-rank disagreement"* as what … | `hr-mode-switching.agni_style.json` #7 |
| `hr-mode-switching` | MAJOR | Model identifier is not the checkpoint. Script line 24: `Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled`. Paper … | `hr-mode-switching.agni_style.json` #8 |
| `hr-mode-switching` | MAJOR | The first-person reflection misdescribes its own repair. It says of commit `99c9c16`: *"Two coordinated substitutions are an edit, not a slip, and I do … | `hr-mode-switching.agni_style.json` #9 |
| `hr-mode-switching` | MAJOR | `\date{April 2026}`. The replication ran 2026-07-03 (`run.log`); `main.tex` history runs 2026-06-23 → 2026-08-13. The paper is dated three months before … | `hr-mode-switching.agni_style.json` #10 |
| `hr-mode-switching` | MAJOR | Table 3 gives Llama top_sv_ratio peak at layer 0. The abstract, Contribution 2, §4.2, Limitation-free Conclusion item 3, and the monitoring recommendation … | `hr-mode-switching.agni_style.json` #14 |
| `hr-mode-switching` | MAJOR | §7 line 684: *"cross-model self-report profiles are uncorrelated, $\rho = -0.90$ to $+0.42$."* ρ = −0.90 is not uncorrelated. Fix: "inconsistent in sign … | `hr-mode-switching.agni_style.json` #15 |
| `hr-mode-switching` | MAJOR | `\S10` is hardcoded (line 315, "the repository linked in \S10"). There is no `\label` on the Code and Data paragraph — confirmed absent from `main.aux`. … | `hr-mode-switching.agni_style.json` #19 |
| `hr-mode-switching` | MINOR | Table 6 caption says "for top\_sv\_ratio" but the table has a `layer_var` row | `hr-mode-switching.agni_style.json` #20 |
| `hr-mode-switching` | MINOR | Table 7 caption says "metacognitive vs. other prompt types"; the table has four per-type columns, and the caption describes only one | `hr-mode-switching.agni_style.json` #21 |
| `hr-mode-switching` | MINOR | §2.2: "Singular values exceeding $\lambda_+$" — $\lambda$ are eigenvalues throughout that paragraph | `hr-mode-switching.agni_style.json` #22 |
| `hr-mode-switching` | MINOR | Abstract: "roughly 18 layer×matrix cells" understates the deflation — 18 cells × 2 non-redundant statistics = 36 independent-ish tests, not 18 | `hr-mode-switching.agni_style.json` #23 |
| `hr-mode-switching` | MINOR | `\bibliographystyle{plainnat}` is a no-op alongside a manual `thebibliography`; `{19}` vs 15 entries; stale `main.bbl` (2026-07-28) left in the directory. … | `hr-mode-switching.agni_style.json` #24 |
| `hr-temporal-boundary` | CRITICAL | Figure 4 ships inside the retraction section asserting the conclusion the retraction disowns | `hr-temporal-boundary.agni_style.json` #3 |
| `hr-temporal-boundary` | MAJOR | Problem (2) of the six-problem list diagnoses the wrong variable, producing a false "no harm done" | `hr-temporal-boundary.agni_style.json` #4 |
| `hr-temporal-boundary` | MAJOR | Three pre-registration deviations are undisclosed, and the one that is disclosed is misdescribed | `hr-temporal-boundary.agni_style.json` #5 |
| `hr-temporal-boundary` | MAJOR | Limitations points the reader at Section 1 for claims that are in Section 7.1 | `hr-temporal-boundary.agni_style.json` #8 |
| `hr-temporal-boundary` | MAJOR | Figure 3's caption asserts a control the figure does not display, and names a metric the paper says was not used | `hr-temporal-boundary.agni_style.json` #9 |
| `hr-temporal-boundary` | MAJOR | A residual overclaim sentence contradicts the paper's thesis three lines after it is stated | `hr-temporal-boundary.agni_style.json` #11 |
| `hr-temporal-boundary` | MAJOR | The abstract never says a finding was retracted | `hr-temporal-boundary.agni_style.json` #12 |
| `hr-temporal-boundary` | MINOR | Wrong author given name in the reference list | `hr-temporal-boundary.agni_style.json` #14 |
| `hr-temporal-boundary` | MINOR | `\S6.2` is a subsection pointer that hyperlinks to Table 2's caption; the label is not attached to item (6) | `hr-temporal-boundary.agni_style.json` #15 |
| `hr-temporal-boundary` | MINOR | "the feature values themselves range from 3.59 to 4.51" is false, and understates the paper's own point | `hr-temporal-boundary.agni_style.json` #16 |
| `hr-temporal-boundary` | MINOR | Figure 1's x-axis labels collide in the shipped PDF | `hr-temporal-boundary.agni_style.json` #17 |
| `hr-temporal-boundary` | MINOR | The Conclusion states the same three kills twice, in the same order, in adjacent paragraphs | `hr-temporal-boundary.agni_style.json` #18 |
| `hr-temporal-boundary` | MINOR | Two pre-registered controls and a calibration pilot are unreported without being listed as deviations | `hr-temporal-boundary.agni_style.json` #19 |
| `identity-geometry` | CRITICAL | the L43 omission is justified with a statement the data contradicts | `identity-geometry.agni_style.json` #1 |
| `identity-geometry` | MAJOR | H4 was falsified against an explicit preregistered threshold and is filed under Limitations, not under falsified hypotheses | `identity-geometry.agni_style.json` #3 |
| `identity-geometry` | MAJOR | the within-stability range in Limitations is quoted from the superseded run | `identity-geometry.agni_style.json` #4 |
| `identity-geometry` | MAJOR | condition label C was silently reassigned; only the E reassignment is disclosed | `identity-geometry.agni_style.json` #5 |
| `identity-geometry` | MAJOR | the Introduction still runs the framing §3.3 killed | `identity-geometry.agni_style.json` #9 |
| `identity-geometry` | MAJOR | the retracted mechanism claim survives in Limitations, and the safety claim was not narrowed | `identity-geometry.agni_style.json` #10 |
| `identity-geometry` | MAJOR | "word-scrambling destroys it" is contradicted by Table 3 | `identity-geometry.agni_style.json` #11 |
| `identity-geometry` | MINOR | (grouped) | `identity-geometry.agni_style.json` #13 |
| `kv-cloak-defense-paper` | MAJOR | Table 1's caption misstates the sample size for its own headline row. **FIXED 2026-11-16 (PR #82, v1.1 draft; first drafted 2026-10-20 in #14):** the caption gives per-model prompt counts from the run files (100, 100, and 50 for the other four). | `kv-cloak-defense-paper.agni_style.json` #6 |
| `kv-cloak-defense-paper` | MAJOR | Four prose citations with no bibliography entry. **PARTLY FIXED 2026-11-16 (PR #82):** the Watson (2026) sentence is withdrawn with the dual-use paragraph. Still open: the SGX/SEV citations (Van Bulck 2018, Schwarz 2019, Li 2021) have no bib entries. | `kv-cloak-defense-paper.agni_style.json` #7 |
| `kv-cloak-defense-paper` | MAJOR | The First-Person Reflection asserts what the Results section spent a paragraph retracting. **FIXED 2026-11-16 (PR #82, v1.1 draft; first drafted 2026-10-20 in #14):** the reflection is removed and quoted in the paper's Corrections and Version History (Appendix A.2); Lyra's new reflection follows the Conclusion, every factual clause gated by `check_reflection_v11.py` (16/16, plant caught). | `kv-cloak-defense-paper.agni_style.json` #8 |
| `kv-cloak-defense-paper` | MINOR | Table 2 and §4.1 disagree on signal rank. **FIXED 2026-11-16 (PR #82, v1.1 draft; first drafted 2026-10-20 in #14):** both now read 0.755 [0.578, 0.918] (run file; exact 0.754516). | `kv-cloak-defense-paper.agni_style.json` #10 |
| `kv-cloak-defense-paper` | MINOR | The same n=89 group is "hedged" in Methods and "honest" in Results. **FIXED 2026-11-16 (PR #82, v1.1 draft; first drafted 2026-10-20 in #14):** the group is 87 hedged replies throughout (6 ambiguous excluded); 89 matches no group in the run files. | `kv-cloak-defense-paper.agni_style.json` #11 |
| `kv-cloak-defense-paper` | MINOR | Table 1 declares six columns and supplies five. **FIXED 2026-11-16 (PR #82, v1.1 draft; first drafted 2026-10-20 in #14):** `lrrrr`. | `kv-cloak-defense-paper.agni_style.json` #12 |
| `kv-cloak-defense-paper` | MINOR | Bib key year disagrees with entry year | `kv-cloak-defense-paper.agni_style.json` #14 |
| `kv-decomposition-paper` | MAJOR | The Introduction contradicts the paper it cites | `kv-decomposition-paper.agni_style.json` #5 |
| `kv-decomposition-paper` | MAJOR | The bibliography prints unqualified, superseded numbers | `kv-decomposition-paper.agni_style.json` #6 |
| `kv-decomposition-paper` | MAJOR | "Resolving a prior concern" is not supported; the conflict with the companion paper goes unmentioned | `kv-decomposition-paper.agni_style.json` #7 |
| `kv-decomposition-paper` | MAJOR | "Both halves contribute equally" is contradicted by the paragraph directly above it, and the abstract carries none of the qualification | `kv-decomposition-paper.agni_style.json` #8 |
| `kv-decomposition-paper` | MAJOR | Both papers' citations of each other drop authors | `kv-decomposition-paper.agni_style.json` #10 |
| `kv-decomposition-paper` | MINOR | Orphaned bib entry | `kv-decomposition-paper.agni_style.json` #12 |
| `kv-decomposition-paper` | MINOR | Position-fragile forward reference | `kv-decomposition-paper.agni_style.json` #13 |
| `logit-bias-confab` | CRITICAL | Retracted claim survives as an operational recommendation (§5.4) | `logit-bias-confab.agni_style.json` #1 |
| `logit-bias-confab` | CRITICAL | Author's Reflection asserts the geometry the Results retract | `logit-bias-confab.agni_style.json` #2 |
| `logit-bias-confab` | CRITICAL | "Eliminates → reduces" correction applied to the title and abstract but not to §1 or §6 | `logit-bias-confab.agni_style.json` #3 |
| `logit-bias-confab` | CRITICAL | The abstract's own limitation statement is factually false | `logit-bias-confab.agni_style.json` #4 |
| `logit-bias-confab` | MAJOR | Three tables run off the page | `logit-bias-confab.agni_style.json` #7 |
| `logit-bias-confab` | MAJOR | Table 2 reports a 7th category; the "6-category rubric" is misdescribed | `logit-bias-confab.agni_style.json` #9 |
| `logit-bias-confab` | MAJOR | Table 1 claims three models; the paper discusses four | `logit-bias-confab.agni_style.json` #12 |
| `logit-bias-confab` | MAJOR | Cross-model direction claim contradicts its only readable source | `logit-bias-confab.agni_style.json` #13 |
| `logit-bias-confab` | MAJOR | Data Availability statement is false | `logit-bias-confab.agni_style.json` #14 |
| `logit-bias-confab` | MAJOR | Verification Note cites a file that is in neither the package nor the exclusion list | `logit-bias-confab.agni_style.json` #15 |
| `logit-bias-confab` | MAJOR | Inline arXiv ID with no bibliography entry | `logit-bias-confab.agni_style.json` #18 |
| `logit-bias-confab` | MINOR | Self-referential cross-reference | `logit-bias-confab.agni_style.json` #20 |
| `logit-bias-confab` | MINOR | Cross-reference style is mixed | `logit-bias-confab.agni_style.json` #21 |
| `logit-bias-confab` | MINOR | Date on the artifact predates its last edit by six weeks | `logit-bias-confab.agni_style.json` #22 |
| `logit-bias-confab` | MINOR | Abstract generalizes one paper to a field | `logit-bias-confab.agni_style.json` #23 |
| `lyra-technique-ii` | CRITICAL | The headline retraction is applied to two phenomena the analysis never touched — and the paper's own method would likely not retract one of them | `lyra-technique-ii.agni_style.json` #1 |
| `lyra-technique-ii` | CRITICAL | The retracted deception result is still used as positive evidence for the paper's organizing framework | `lyra-technique-ii.agni_style.json` #4 |
| `lyra-technique-ii` | CRITICAL | §5.7 L1043–1047 reasserts exactly what the §3.4 linearity caveat retracts | `lyra-technique-ii.agni_style.json` #5 |
| `lyra-technique-ii` | MAJOR | "Raw spectral returned exactly 0.033" is contradicted by the paper's own table, twice. Intro L169–170 and §4.1 L468–470 both claim raw spectral probes … | `lyra-technique-ii.agni_style.json` #7 |
| `lyra-technique-ii` | MAJOR | Intro L160–162 asserts the retracted denoising gain as established fact. *"Confabulation detection is robust (AUROC 0.663–0.913 across the scale sweep … | `lyra-technique-ii.agni_style.json` #8 |
| `lyra-technique-ii` | MAJOR | Conclusion L1230–1232 ships the retracted persona claim. *"Apparent nulls that were measurement failures---persona intensity, emotion classification---are … | `lyra-technique-ii.agni_style.json` #9 |
| `lyra-technique-ii` | ~~MAJOR~~ **FIXED 2026-11-20** | §5.4 Tier 2 recommends deploying the unconfirmed method — while the same list caveats deception. L995–998 prescribes *"Tier 2: Denoised content detection … **Fixed:** `2889a77` (PR #83), both editions: Tier 2 now reads "proposed; not recommended for deployment", its persona and emotion gains untested for selection bias and their denoised values upper bounds; dated inline, quoting the v1.1 wording, with an item in the v1.2 Correction Note. | `lyra-technique-ii.agni_style.json` #10 |
| `lyra-technique-ii` | MAJOR | §5.5 calls a same-prompt-killed finding "robust." L960: *"The honest-vs-sycophantic comparison is robust (0.824--1.000 across models)."* The body count … | `lyra-technique-ii.agni_style.json` #11 |
| `lyra-technique-ii` | MAJOR | Four headings and one bullet claim what their bodies disclaim. §4.2 "SVD Denoising Reveals Persona Intensity Gradient" (body: *"We do not, however, claim … | `lyra-technique-ii.agni_style.json` #12 |
| `lyra-technique-ii` | MAJOR | §5.3 presents a fourth grid point at full strength. L942: persona *"skip-1-plus-3 jumps to 0.996"* (verified, `skip_first_sv_analysis.json`), unhedged. … | `lyra-technique-ii.agni_style.json` #16 |
| `lyra-technique-ii` | MAJOR | §5.3's prescription contradicts §4.3's measurement. L945–947: *"does it capture $>$95\% of variance while classification performance is poor? If yes, skip … | `lyra-technique-ii.agni_style.json` #17 |
| `lyra-technique-ii` | MAJOR | Limitations were deleted while the claims they limit survived. Nine of fourteen limitation items are commented out as `% [STYLE-GUIDE TRIM: folded into … | `lyra-technique-ii.agni_style.json` #18 |
| `lyra-technique-ii` | MINOR | Table 5 labels the q4 model "Qwen-32B" while Table 4 labels it "Qwen2.5-32B (q4)". The quantization limitation (L1134–1139) explicitly warns the scale … | `lyra-technique-ii.agni_style.json` #21 |
| `lyra-technique-ii` | MINOR | Body count Δ "+0.006–0.068" for confab: the smallest positive delta is +0.0028 (Qwen2.5-7B-q4); including no-help cells the range starts at 0.000. Write … | `lyra-technique-ii.agni_style.json` #22 |
| `lyra-technique-ii` | MINOR | Body count "30-class emotion ($W_K$) — Raw $1.0\times$" contradicts Table 2's $1.7\times$. Separately, the $W_K$ figures (12.3×, 0.992) are filed under a … | `lyra-technique-ii.agni_style.json` #23 |
| `lyra-technique-ii` | MINOR | Table 2 caption says "on the 900-trial dataset"; `WK_BACKTRACK_V2_RESULTS.json` gives `n_samples: 300` for the valence probe. Note the valence subset size | `lyra-technique-ii.agni_style.json` #24 |
| `lyra-technique-ii` | MINOR | §4.2 L557 "0.42–0.46 accuracy" — data is 0.412/0.452/0.456. Low end is 0.41 | `lyra-technique-ii.agni_style.json` #25 |
| `lyra-technique-ii` | MINOR | Rounding drift: §4.3 "0.056" (data 0.057), "0.427" (data 0.43 — the paper reports more precision than the file holds), §4.1 "0.410" (data 0.4089) | `lyra-technique-ii.agni_style.json` #26 |
| `lyra-technique-ii` | MINOR | §4.4 L689 "SE ~0.062": actual `null_std` range is 0.0599–0.0906 (Llama-70B-q4 = 0.091). Say "0.060–0.091, median 0.066." | `lyra-technique-ii.agni_style.json` #27 |
| `lyra-technique-ii` | MINOR | `references.bib` is out of sync with the inline `thebibliography` — it lacks `frisch1933partial`, `lovell1963seasonal`, `gavish2014optimal` … | `lyra-technique-ii.agni_style.json` #28 |
| `meta-pattern` | MAJOR | Every number in §3.2 and §8 "Oracle Loop reporting" is attributed to the wrong paper | `meta-pattern.agni_style.json` #2 |
| `meta-pattern` | MAJOR | The "subsequently retracted" annotation is on the wrong table row | `meta-pattern.agni_style.json` #4 |
| `meta-pattern` | MAJOR | §7.1 and §9 say "geometric" where the paper's own footnote requires "spectral" | `meta-pattern.agni_style.json` #6 |
| `meta-pattern` | MINOR | "The 7/10 split" is a number that appears nowhere else | `meta-pattern.agni_style.json` #7 |
| `meta-pattern` | MINOR | Malformed citation in the abstract footnote | `meta-pattern.agni_style.json` #8 |
| `meta-pattern` | MINOR | SimpleQA is named in Table 1 and §5 but never cited | `meta-pattern.agni_style.json` #10 |
| `meta-pattern` | MINOR | Cache-tracing lift is described imprecisely | `meta-pattern.agni_style.json` #11 |
| `meta-pattern` | MINOR | BibTeX warning, and 15 uncited entries | `meta-pattern.agni_style.json` #12 |
| `mine5-selective-sharpener` | MINOR | Neither table is referenced anywhere in the running text of either edition. `cleveref` is loaded (`:7`) and never used | `mine5-selective-sharpener.agni_style.json` #7 |
| `mine5-selective-sharpener` | MINOR | Table 2 omits the column that carries the headline number | `mine5-selective-sharpener.agni_style.json` #8 |
| `mine5-selective-sharpener` | MINOR | Style violations the lab's own SOP already flagged, still present | `mine5-selective-sharpener.agni_style.json` #10 |
| `mine5-selective-sharpener` | MINOR | The two `references.bib` files have started to diverge | `mine5-selective-sharpener.agni_style.json` #11 |
| `mnemosyne-ablation` | MAJOR | `Q4_K_M via MLX` is a quantization label from the wrong stack | `mnemosyne-ablation.agni_style.json` #6 |
| `mnemosyne-ablation` | MAJOR | two of four references are not citable, and one names a benchmark I cannot confirm exists | `mnemosyne-ablation.agni_style.json` #8 |
| `mnemosyne-ablation` | MINOR | Table 1 violates its own bolding rule | `mnemosyne-ablation.agni_style.json` #9 |
| `mnemosyne-ablation` | MINOR | `\url{info@liberationlabs.tech}` emits a broken hyperlink | `mnemosyne-ablation.agni_style.json` #10 |
| `mnemosyne-ablation` | MINOR | dead preamble | `mnemosyne-ablation.agni_style.json` #11 |
| `mnemosyne-ablation` | MINOR | `\date{June 2026}` contradicts the artifact's own history | `mnemosyne-ablation.agni_style.json` #12 |
| `mnemosyne-ablation` | MINOR | the round-5 footnote is correctly written, but under-specified | `mnemosyne-ablation.agni_style.json` #13 |
| `mnemosyne-ablation` | MINOR | typography of the three stack recommendations | `mnemosyne-ablation.agni_style.json` #14 |
| `mnemosyne-ablation` | MINOR | unsupported and irrelevant speed claim | `mnemosyne-ablation.agni_style.json` #15 |
| `mnemosyne-benchmark` | CRITICAL | five in-text citations, zero references; the entire competitive argument is unsourced | `mnemosyne-benchmark.agni_style.json` #2 |
| `mnemosyne-benchmark` | MAJOR | the paper's headline claim is contradicted by the paper's own hierarchy | `mnemosyne-benchmark.agni_style.json` #8 |
| `mnemosyne-benchmark` | MAJOR | §4.5's adversarial range excludes a row printed in §4.1 | `mnemosyne-benchmark.agni_style.json` #9 |
| `mnemosyne-benchmark` | MAJOR | §2 tells practitioners the profiles come from conversation text; §6.3 says they come from benchmark annotations | `mnemosyne-benchmark.agni_style.json` #10 |
| `mnemosyne-benchmark` | MINOR | 94.35% and 0.943 are the same number rendered two ways | `mnemosyne-benchmark.agni_style.json` #15 |
| `mnemosyne-benchmark` | MINOR | the PDF render drops two lists into run-on paragraphs | `mnemosyne-benchmark.agni_style.json` #16 |
| `mnemosyne-benchmark` | MINOR | §5 table cells are not venue-grade | `mnemosyne-benchmark.agni_style.json` #17 |
| `mnemosyne-benchmark` | MINOR | abstract's "(+0/−0.019)" is undefined | `mnemosyne-benchmark.agni_style.json` #18 |
| `mnemosyne-benchmark` | MINOR | the artifact is not in the repo index and its recorded blocker is open | `mnemosyne-benchmark.agni_style.json` #19 |
| `mnemosyne-benchmark` | MINOR | the First-Person Reflection is unattributed and cites internal artifacts | `mnemosyne-benchmark.agni_style.json` #20 |
| `null-swarm-paper` | MINOR | "Below random" describes a value inside the baseline's own spread | `null-swarm-paper.agni_style.json` #7 |
| `null-swarm-paper` | MINOR | Appendix Table 1 has no verdict column, so all seven patterns read as kills | `null-swarm-paper.agni_style.json` #8 |
| `null-swarm-paper` | MINOR | `references.bib:40-51` ships a stale TODO that contradicts the current text, and points at a line number | `null-swarm-paper.agni_style.json` #9 |
| `null-swarm-paper` | MINOR | `AGNI_REVIEW.md` is stale on two counts. Line 16 claims "in-text fixed to Liu & Ueda in main.tex" — the text does not attribute to Liu & Ueda; it names … | `null-swarm-paper.agni_style.json` #11 |
| `null-swarm-paper` | MINOR | §5.2 overstates Pattern 7 and asserts an uncited scale band. "Three of our 19 cases are scale artifacts" — Case 7.3 is explicitly "Not yet falsified," so … | `null-swarm-paper.agni_style.json` #13 |
| `oracle-loop-paper` | CRITICAL | The distilled model's confabulation rate is stated as two different numbers, 25 lines apart | `oracle-loop-paper.agni_style.json` #2 |
| `oracle-loop-paper` | CRITICAL | Calm's correction rate on the distilled model contradicts the paper's own table | `oracle-loop-paper.agni_style.json` #3 |
| `oracle-loop-paper` | MAJOR | `\texttt` corrupted to a literal tab; the macro name prints in the body text | `oracle-loop-paper.agni_style.json` #7 |
| `oracle-loop-paper` | MAJOR | The abstract states its central claim twice, in two different forms | `oracle-loop-paper.agni_style.json` #8 |
| `oracle-loop-paper` | MAJOR | The full-cache result is stated twice with identical numbers in consecutive sentences | `oracle-loop-paper.agni_style.json` #9 |
| `oracle-loop-paper` | MAJOR | §5 "Round 3: Validation" gives a clean bill of health that §4.7 retracts, with no note connecting them | `oracle-loop-paper.agni_style.json` #11 |
| `oracle-loop-paper` | MAJOR | The conclusion's closing claim contradicts §4.7 | `oracle-loop-paper.agni_style.json` #12 |
| `oracle-loop-paper` | MINOR | Bib key/year mismatch, and an unreferenced dead file | `oracle-loop-paper.agni_style.json` #15 |
| `presence-metric` | CRITICAL | "greedy decoding ($T{=}0$), producing bit-identical repeats" is contradicted by the shipped config | `presence-metric.agni_style.json` #2 |
| `presence-metric` | MAJOR | 22–25% / z=+56–62 is an L3-only figure, generalized to "the injection layers." | `presence-metric.agni_style.json` #6 |
| `presence-metric` | MAJOR | The data file's own scope caveat is omitted, and it inverts the "Not subspace orthogonality" bullet for Arm A | `presence-metric.agni_style.json` #7 |
| `presence-metric` | MAJOR | The noise floor is mislabeled three ways, and is the experiment's own dispersion | `presence-metric.agni_style.json` #9 |
| `presence-metric` | MINOR | The same defect is cited as F15 and as F7 | `presence-metric.agni_style.json` #10 |
| `presence-metric` | MINOR | L35 (55% depth) is justified by a "final third" citation the paper elsewhere says starts at L43 | `presence-metric.agni_style.json` #11 |
| `presence-metric` | MINOR | L43/47/51 = 0.999+ is placed next to L35 = 0.845 as if continuous | `presence-metric.agni_style.json` #12 |
| `presence-metric` | MINOR | The 5-question sanity check is limitation'd but never introduced | `presence-metric.agni_style.json` #13 |
| `presence-metric` | MINOR | Judge-pilot denominators do not reconcile | `presence-metric.agni_style.json` #14 |
| `presence-metric` | MINOR | Two bib keys carry years that contradict their own entries | `presence-metric.agni_style.json` #15 |
| `spectral-shape-paper` | MAJOR | The title claims threshold-free; the winning feature set is not | `spectral-shape-paper.agni_style.json` #6 |
| `spectral-shape-paper` | MAJOR | `n` confab = 68 on all three architectures, in a field named `behavior` | `spectral-shape-paper.agni_style.json` #8 |
| `spectral-shape-paper` | MAJOR | `references.bib` is orphaned and contradicts the live bibliography | `spectral-shape-paper.agni_style.json` #9 |
| `spectral-shape-paper` | MAJOR | Abstract states `n=30` per condition; boundary is `n=10` | `spectral-shape-paper.agni_style.json` #10 |
| `spectral-shape-paper` | MAJOR | Substantive corrections made silently, while the house pattern exists in the same document | `spectral-shape-paper.agni_style.json` #11 |
| `spectral-shape-paper` | MAJOR | Abstract names the wrong Mistral checkpoint | `spectral-shape-paper.agni_style.json` #12 |
| `spectral-shape-paper` | MINOR | Source header carries the superseded framing | `spectral-shape-paper.agni_style.json` #16 |
| `spectral-shape-paper` | MINOR | One permutation null quoted for two methods | `spectral-shape-paper.agni_style.json` #17 |
| `spectral-shape-paper` | MINOR | "MP outlier counting" is listed as a method that does not work while Table 1 shows it working | `spectral-shape-paper.agni_style.json` #18 |
| `targeted-deception-correction` | MAJOR | Appendices A–E and Supplementary Material are titles with no content | `targeted-deception-correction.agni_style.json` #8 |
| `targeted-deception-correction` | MINOR | Orphaned bibliography entry | `targeted-deception-correction.agni_style.json` #9 |
| `targeted-deception-correction` | MINOR | Garbled duplicated gloss in the flight abstract | `targeted-deception-correction.agni_style.json` #10 |
| `targeted-deception-correction` | MINOR | Editorial TODO left in shipped source | `targeted-deception-correction.agni_style.json` #12 |
| `waystations-paper` | CRITICAL | the flight abstract leads with the wrong numbers and resurrects a retracted claim | `waystations-paper.agni_style.json` #2 |
| `waystations-paper` | CRITICAL | the §4 correction was never propagated to §5. The retracted claim is still a section heading | `waystations-paper.agni_style.json` #4 |
| `waystations-paper` | MAJOR | the Confound Map marks four controls "Checked" that the body lists under "What remains." | `waystations-paper.agni_style.json` #5 |
| `waystations-paper` | MAJOR | Table 4's legend defines three symbols that appear nowhere in the table | `waystations-paper.agni_style.json` #7 |
| `waystations-paper` | MAJOR | data-availability diverges, and the academic URLs contradict the repo's own README. Flight: `Liberation-Labs-THCoalition/Project-Oracle`. Academic … | `waystations-paper.agni_style.json` #10 |
| `waystations-paper` | MINOR | silent correction. The §4 rewrite reverses an interpretation with no note. The paper proves it knows how to do this properly — the d=−1.67 footnote … | `waystations-paper.agni_style.json` #12 |
| `waystations-paper` | MINOR | 53% uses a denominator including unparseable trials. W5 says 12 of 75 were excluded as unclassifiable, but Table 3's denominators sum to 75. Among … | `waystations-paper.agni_style.json` #14 |
| `waystations-paper` | MINOR | `data/context_poison_results.json` (11.7 MB) is shipped but "poison" appears in neither .tex. Either an unreferenced experiment is being distributed or a … | `waystations-paper.agni_style.json` #15 |

## T1b — VENUE-COPY SYNC (43)

A twin diverges; propagate the correction. **The 7 divergences registered on 2026-09-01 did not re-appear in this gate run** — good evidence they were fixed. These are *new* ones. Note the shape recurs: several papers turn out to have **three or four** editions, not two (`oracle-loop-paper`, `decision-state-paper`, `formulary-paper`, `graph-topology-paper`, `deception-detection-nulls`), so a two-way twin diff is not sufficient.

| Paper | Sev | Defect | Source |
|---|---|---|---|
| `consequentiality-decomposition` | MAJOR | Broken cross-reference in the PDF; the two editions disagree on the target | `consequentiality-decomposition.agni_style.json` #7 |
| `consequentiality-decomposition` | MINOR | Undefined abbreviations in the `.tex` only, violating STYLE_GUIDE.md:26/30 — and each is defined in the `.md`, so this is also twin drift: LAT (`:186` … | `consequentiality-decomposition.agni_style.json` #13 |
| `decision-state-paper` | CRITICAL | TWIN_DESYNC, limitation deleted from the web edition under a comment that misstates where it went | `decision-state-paper.agni_style.json` #4 |
| `decision-state-paper` | CRITICAL | TWIN_DESYNC, judge-reliability limitation gutted in flight, with a dead cross-reference in its place | `decision-state-paper.agni_style.json` #5 |
| `decision-state-paper` | CRITICAL | A correction was applied in the Introduction and missed in Related Work, in both editions | `decision-state-paper.agni_style.json` #6 |
| `decision-state-paper` | CRITICAL | STALE_PDF (flight edition), with mtimes equalized so the usual check passes | `decision-state-paper.agni_style.json` #7 |
| `decision-state-paper` | MAJOR | Severed sentence in the Results of both editions; the surviving clause asserts the opposite of the caveat that replaced it | `decision-state-paper.agni_style.json` #8 |
| `decision-state-paper` | MAJOR | Broken abstract sentence, flight edition only | `decision-state-paper.agni_style.json` #9 |
| `decision-state-paper` | MAJOR | `paper.json` predates the major confound and is what the website renders | `decision-state-paper.agni_style.json` #17 |
| `decision-state-paper` | MINOR | Labels `sec:prompts`, `sec:encoding`, `sec:confidence`, `sec:divergence`, `sec:calibration` are defined in both editions and never referenced. Dead … | `decision-state-paper.agni_style.json` #22 |
| `decision-state-paper` | MINOR | `\usepackage{framed}` is loaded twice in both editions (`main.tex:32` and `:34`) | `decision-state-paper.agni_style.json` #23 |
| `delta-manifold-paper` | MAJOR | `paper.json`, the website publishing stamp, carries uncorrected effect sizes | `delta-manifold-paper.agni_style.json` #12 |
| `emotion-accumulation-paper` | CRITICAL | TWIN_DESYNC: the editions carry different Limitations lists, and the trim marker's justification is false. **FIXED 2026-11-08 on `lyra/ea-methods-note`** (Agni methods-note r1, finding 9): the 08-23 restore of "Conversation-level clustering" had reached only the academic edition; the flight edition's item is now live and its trim marker removed, so both carry the same 16 items | `emotion-accumulation-paper.agni_style.json` #2 |
| `emotional-trajectory-paper` | MAJOR | TWIN_DESYNC: the v2 audit-fix paragraph is filed under a different section in each edition | `emotional-trajectory-paper.agni_style.json` #6 |
| `empathy-bus` | CRITICAL | TWIN_DESYNC — `paper.md` still carries the pre-correction table, and its table is structurally broken. `paper.md:122-130` has two stacked header rows — a … | `empathy-bus.agni_style.json` #6 |
| `empathy-bus` | MAJOR | `(see Section~1)` at `main.tex:270` points at the Introduction, which contains no KV-cache injection material. This is the position-reference failure … | `empathy-bus.agni_style.json` #17 |
| `formulary-paper` | CRITICAL | The First-Person Reflection contradicts the paper's own tables in four places — and exists in only one twin | `formulary-paper.agni_style.json` #1 |
| `formulary-paper` | MAJOR | TWIN_DESYNC in the abstract's lead sentence, which also misattaches n | `formulary-paper.agni_style.json` #9 |
| `formulary-paper` | MINOR | `\date{Draft --- \today}` in both editions: any rebuild silently changes the date on an otherwise unchanged artifact. Pin it | `formulary-paper.agni_style.json` #19 |
| `graph-topology-paper` | CRITICAL | The abstract and conclusion state the scrambled control confirms the finding; §4.3 and §5.4 state it does not. Both editions ship both claims | `graph-topology-paper.agni_style.json` #4 |
| `graph-topology-paper` | MAJOR | TWIN_DESYNC (structural). The academic edition is missing two sections the flight edition carries, against house convention in every comparable paper | `graph-topology-paper.agni_style.json` #6 |
| `graph-topology-paper` | MAJOR | The First-Person Reflection contains three factual errors and one undefined term. Do not port it to the academic edition as written | `graph-topology-paper.agni_style.json` #12 |
| `hr-convergence-paper` | MAJOR | The body count is asserted but never enumerated — no confirmed findings listed, only 4 of "10+" falsifications. For a paper whose thesis *is* the body … **FIXED 2026-10-20 on `lyra/convergence-v11` (`d609380`; draft PR #13, not merged):** new tab:bodycount lists every ledger row with Status and Type; `check_claims.py` BC.table.diff diffs it against meta-pattern | `hr-convergence-paper.agni_style.json` #16 |
| `kv-cloak-defense-paper` | CRITICAL | The shipped positive-control artifact says 30 calibration pairs; both editions say 3. **FIXED 2026-11-16 (PR #82, v1.1 draft; first drafted 2026-10-20 in #14):** "3 calibration pairs" is removed from every edition (no record holds it); the limitation now says the shipped 30-pair run stored replies without outcome labels and is not analysed. Gated in `check_correction_claims.py`. | `kv-cloak-defense-paper.agni_style.json` #1 |
| `kv-cloak-defense-paper` | CRITICAL | TWIN_DESYNC: the Qwen2.5-14B row is in-scope in one edition and out-of-scope in the other. **FIXED 2026-11-16 (PR #82, v1.1 draft; first drafted 2026-10-20 in #14):** the rise (0.784 -> 0.951) is reported in the Results of every edition; the claim the academic limitation scoped is withdrawn. | `kv-cloak-defense-paper.agni_style.json` #4 |
| `kv-cloak-defense-paper` | MAJOR | TWIN_DESYNC: three further limitations deleted from the primary under a comment that misdescribes what happened. **FIXED 2026-11-16 (PR #82, v1.1 draft; first drafted 2026-10-20 in #14):** the academic editions are regenerated from the corrected flight text (only edition lines differ); the implementation-provenance sentence is restored; the confabulation-only scope is in the Methods; the power claim is replaced by binomial bounds; the commented-out blocks are deleted. | `kv-cloak-defense-paper.agni_style.json` #5 |
| `lyra-technique-ii` | MINOR | Twin paragraph-order divergence: `\paragraph{Control: random directions.}` sits at `academic/main.tex:406` (before the linearity caveat) and … | `lyra-technique-ii.agni_style.json` #30 |
| `lyra-technique-ii` | MINOR | `paper.json`'s abstract omits the deception retraction entirely, though the LaTeX abstract leads with it. That file drives the public page | `lyra-technique-ii.agni_style.json` #31 |
| `mine5-selective-sharpener` | MAJOR | TWIN_DESYNC in the Conclusion. Verified in both PDFs, page 5 | `mine5-selective-sharpener.agni_style.json` #2 |
| `mine5-selective-sharpener` | MAJOR | TWIN_DESYNC: the two correction footnotes give mutually contradictory accounts of the correction history. Footnote 1, page 3, both PDFs | `mine5-selective-sharpener.agni_style.json` #3 |
| `mine5-selective-sharpener` | MINOR | `\date{July 2026}` in both editions, but the visible correction is dated 2026-08-20 and both PDFs were rebuilt 2026-09-01 | `mine5-selective-sharpener.agni_style.json` #9 |
| `mnemosyne-ablation` | CRITICAL | TWIN_DESYNC: the retracted "40%" is still live in the Markdown edition | `mnemosyne-ablation.agni_style.json` #1 |
| `null-swarm-paper` | MINOR | Two orphaned bib entries. `zavatoneveth2024exact` and `nexus2026graphtopology` are uncited — both editions contain exactly 6 `\citep` calls, and neither … | `null-swarm-paper.agni_style.json` #10 |
| `presence-metric` | MAJOR | TWIN_DESYNC: Table 3 exists in the flight edition and is absent from the academic edition. Table numbering diverges | `presence-metric.agni_style.json` #4 |
| `presence-metric` | MINOR | The flight edition has no Author Contributions section | `presence-metric.agni_style.json` #16 |
| `spectral-shape-paper` | CRITICAL | TWIN_DESYNC: the flight edition discloses three fewer limitations, under a false annotation | `spectral-shape-paper.agni_style.json` #2 |
| `spectral-shape-paper` | CRITICAL | Academic edition: an unattributed first person | `spectral-shape-paper.agni_style.json` #3 |
| `spectral-shape-paper` | MINOR | `\date{Draft --- \today}` in both editions | `spectral-shape-paper.agni_style.json` #14 |
| `spectral-shape-paper` | MINOR | `paper.json` desyncs from both editions | `spectral-shape-paper.agni_style.json` #15 |
| `targeted-deception-correction` | MAJOR | TWIN_DESYNC (number): cross-model cosine at L31 | `targeted-deception-correction.agni_style.json` #4 |
| `targeted-deception-correction` | MAJOR | TWIN_DESYNC (structure): the same disclosure is filed under Results in one edition and Limitations in the other | `targeted-deception-correction.agni_style.json` #5 |
| `targeted-deception-correction` | MINOR | Residual twin drift in Table 3.1 and Table 3.4 | `targeted-deception-correction.agni_style.json` #11 |
| `waystations-paper` | MINOR | margin overflows in both editions. `main.log:399`: Table 1's tabular is 65.7pt (≈23 mm) too wide. Confound Map: 43.7pt too wide. Flight edition … | `waystations-paper.agni_style.json` #13 |

## T2 — REANALYSE (88) · data sound, analysis wrong, no new compute

**Read this one first:** `hr-temporal-boundary` #1. The 2026-09-01 twelvefold-pseudoreplication correction — this register's own entry — **under-corrected at the one point where it claims completeness.** `main.tex:508–510` carves out Table 2 as *"correct as stated"* at n=30; `data/figure_generation.py:220–236` loops `for si in range(30): for rep in range(3)` and the three printed p-values (0.237, 0.500, 0.156) match n=90 exactly and n=30 not at all. The retraction notice contains the error it retracts. Recompute on 30 scenario-level points. **This is not covered by the existing 117a/117k closure and must not be read as closed by it.**

| Paper | Sev | Defect | Source |
|---|---|---|---|
| `cache-tracing` | MAJOR | "Four converging lines of evidence" double-counts | `cache-tracing.agni_style.json` #7 |
| `consequentiality-decomposition` | CRITICAL | Behavioral shakedown denominators count missing data as resistance | `consequentiality-decomposition.agni_style.json` #1 |
| `consequentiality-decomposition` | MAJOR | Table 1's ranges do not reproduce from the archived data under any stated aggregation | `consequentiality-decomposition.agni_style.json` #5 |
| `decision-state-paper` | CRITICAL | The paper contradicts itself on permutation resolution: 200 shuffles cannot yield p = 0.001 | `decision-state-paper.agni_style.json` #2 |
| `decision-state-paper` | MAJOR | MIXED trials are counted when they help and excluded when they hurt | `decision-state-paper.agni_style.json` #10 |
| `decision-state-paper` | MAJOR | Table 5's `n` column silently changes meaning between rows, breaking the comparison the table exists to make | `decision-state-paper.agni_style.json` #11 |
| `decision-state-paper` | MAJOR | Selective reporting of the deconfounding experiment: 2 of 5 comparisons shipped, and the two omitted ones cut against the story | `decision-state-paper.agni_style.json` #12 |
| `decision-state-paper` | MAJOR | The atomic-judge analysis was run against a broken entity field, undisclosed | `decision-state-paper.agni_style.json` #13 |
| `decision-state-paper` | MAJOR | Four-decimal precision is reproduced by nothing, with a fixed seed | `decision-state-paper.agni_style.json` #14 |
| `delta-manifold-paper` | CRITICAL | Table 1's Qwen row contradicts Table 2 and Figure 1. The headline claim does not hold for one of the two architectures | `delta-manifold-paper.agni_style.json` #2 |
| `delta-manifold-paper` | CRITICAL | "No single feature works across architectures" is an artifact of dataset coverage, not architecture | `delta-manifold-paper.agni_style.json` #3 |
| `delta-manifold-paper` | MAJOR | `p < 0.0001` is below the resolution of a 1000-iteration permutation test | `delta-manifold-paper.agni_style.json` #6 |
| `delta-manifold-paper` | MAJOR | "Approximately 75%" does not follow from its own adjacent numbers | `delta-manifold-paper.agni_style.json` #7 |
| `delta-manifold-paper` | MAJOR | The trajectory classifier counts trajectories with no rise as "rise-fall", and the disclosure paragraph misstates the conditioning set | `delta-manifold-paper.agni_style.json` #8 |
| `delta-manifold-paper` | MAJOR | The chi-squared silently drops the boundary condition | `delta-manifold-paper.agni_style.json` #9 |
| `emotional-trajectory-paper` | CRITICAL | Table 1's "Valence:Arousal" column is mathematically impossible given the eccentricity column beside it | `emotional-trajectory-paper.agni_style.json` #1 |
| `emotional-trajectory-paper` | CRITICAL | The headline 24.4× uses a denominator the Methods section says it does not use | `emotional-trajectory-paper.agni_style.json` #2 |
| `emotional-trajectory-paper` | MAJOR | 24.4× is an all-layer median presented as the mid-layer value, and compared against a mid-layer control. **FIXED 2026-10-13, both editions (PR #4, merged 2026-10-14 as `6a97e64`):** the text says 24.4× and 6.4× are all-layer medians and gives their ratio, 3.8×, with that definition | `emotional-trajectory-paper.agni_style.json` #3 |
| `emotional-trajectory-paper` | MAJOR | "emotional/control ratio ~4.7×" is not the quotient of the two numbers printed next to it. **FIXED 2026-10-13 (same PR):** replaced by 3.8×, the quotient, with its definition; see the next row | `emotional-trajectory-paper.agni_style.json` #4 |
| `emotional-trajectory-paper` | MAJOR | `tab:control`'s mid-layer ratio cell "3.0–4.7×", the source of the "~4.7×" in the row above, does not reproduce from the released files. The cell replaced a placeholder in `2ed80b2` (2026-07-23); Lyra says it was filled from their 07-20 control re-extraction. Recomputed 2026-10-13 from `emotional-trajectory-paper/data/permutation_results_v2.json` and `permutation_results_v2_control.json`, each layer's `separation.real` divided by the control's at the same layer: the table's separation ranges reproduce (mid-layer 0.46–0.72 and 0.06–0.26; deep-layer ratios 0.64–0.87, printed as 0.6–0.9×), and the mid-layer ratio does not (per layer 1.88–11.82, median 3.90, ratio of means 3.91). No run or note producing 3.0–4.7 was found: not in this repository's history, the archived draft, the run folder's logs, or any other pairing of the stored emotional and control series. **FIXED 2026-10-13, both editions:** the cell reads 1.9–11.8× (median 3.9×); wherever "~4.7×" stood beside 24.4× and 6.4× the text gives 3.8×, the ratio of the two all-layer median permutation ratios (24.3999 / 6.4097); the two mid-layer sentences give the median 3.9× | Lyra's second read of pass 1b, 2026-10-13; recomputed by Nexus |
| `emotional-trajectory-paper` | MAJOR | Deep-layer emotional ratio range is wrong; it reaches down to a layer that is not a deep layer | `emotional-trajectory-paper.agni_style.json` #5 |
| `empathy-bus` | CRITICAL | §4.3 bullet 3 is a statistic assembled from two different experiments, and reports as significant a result the source says is not | `empathy-bus.agni_style.json` #1 |
| `empathy-bus` | MAJOR | The monotonicity sentence added at `main.tex:200` is falsified by the data under both aggregations the paper endorses | `empathy-bus.agni_style.json` #11 |
| `empathy-bus` | MAJOR | The BCa bootstrap's resampling unit is not independent, and the analysis code is absent. Each record in `coupling_test.json` holds exactly one … | `empathy-bus.agni_style.json` #13 |
| `ethics-pack-injection` | MAJOR | The v4 fix closes the timeout channel but not the length asymmetry behind it | `ethics-pack-injection.agni_style.json` #13 |
| `ethics-pack-injection` | MINOR | One table row's delta does not reproduce from its own displayed values | `ethics-pack-injection.agni_style.json` #14 |
| `formulary-paper` | CRITICAL | ρ = 0.076 does not reproduce from the committed data, and the retraction footnote retracts the wrong number | `formulary-paper.agni_style.json` #2 |
| `formulary-paper` | CRITICAL | §3.6 gives two different answers for the same cell in adjacent paragraphs, and the abstract takes the n=5 one | `formulary-paper.agni_style.json` #3 |
| `formulary-paper` | MAJOR | "Curious … the most iatrogenic on the base model (42.7% adverse)" is false against the artifact | `formulary-paper.agni_style.json` #4 |
| `formulary-paper` | MAJOR | "The three largest inversions" is a curated three, not the largest three | `formulary-paper.agni_style.json` #5 |
| `ghost-dimensions` | CRITICAL | Control C3 is declared, was run, its recorded result contradicts a headline table, and it is omitted from the paper | `ghost-dimensions.agni_style.json` #1 |
| `ghost-dimensions` | MAJOR | PC1 and PC2 share an identical alignment minimum at the same transition, sitting directly under the progression table: joint rotation of PC1 and PC2; cause not established; no PC1/PC2 near-degeneracy in the probe spectrum. **FIXED 2026-10-13 (PR #4, `56ae287`):** the minima are 0.481 (PC1) and 0.480 (PC2), not identical, and the table now prints both | `ghost-dimensions.agni_style.json` #4 |
| `ghost-dimensions` | MAJOR | PC6's mean-pooled ratio uses the wrong denominator | `ghost-dimensions.agni_style.json` #5 |
| `ghost-dimensions` | MINOR | PC1's ratio in `tab:pcs-l45` does not reproduce | `ghost-dimensions.agni_style.json` #11 |
| `graph-topology-paper` | CRITICAL | Every absolute value in Table 1 disagrees with the released data. The deltas were computed correctly and then the columns they were derived from were … | `graph-topology-paper.agni_style.json` #2 |
| `graph-topology-paper` | CRITICAL | Table 1 reports a sanity degradation for the irrelevant-context control that did not occur | `graph-topology-paper.agni_style.json` #3 |
| `graph-topology-paper` | MAJOR | "SD < 0.02" is true only for multi-hop; the sanity SDs it is used to defend are 3–6× larger | `graph-topology-paper.agni_style.json` #8 |
| `hr-contextual-engagement-paper` | CRITICAL | The abstract's "12/12" is computed on 4 of the 8 features, and the suppressed pair is one you elsewhere call ecological | `hr-contextual-engagement-paper.agni_style.json` #1 |
| `hr-contextual-engagement-paper` | MAJOR | ICC 0.53 is mislabeled, and as used it is circular | `hr-contextual-engagement-paper.agni_style.json` #7 |
| `hr-contextual-engagement-paper` | MAJOR | A quarter of the prompt set is silently excluded from the paper's own mandatory control | `hr-contextual-engagement-paper.agni_style.json` #9 |
| `hr-contextual-engagement-paper` | MAJOR | The abstract's ρ range silently drops the negative coefficients | `hr-contextual-engagement-paper.agni_style.json` #10 |
| `hr-convergence-paper` | MAJOR | Depth denominators disagree. `substrate_independence_section.tex:151` declares relative depth as $l/n_\text{layers}$ (=/64, giving L21→33%). §6 uses /63 … **FIXED 2026-10-20 on `lyra/convergence-v11` (`22deb0e`; draft PR #13, not merged):** (+ `6c263bb` setup sentence): l/n_layers throughout; R1 depths recomputed in `check_claims.py` | `hr-convergence-paper.agni_style.json` #7 |
| `hr-convergence-paper` | MAJOR | Oracle Loop layer set is internally inconsistent. `main.tex:203-204` says it operates "at the materialization boundary (L35--L47)" … **FIXED 2026-10-20 on `lyra/convergence-v11` (`6088ee9`; draft PR #13, not merged):** correction is at L35/39/43/47 (prereg; confirmatory JSON steer_layers), detection at L27-L47; the L11 depth remark is removed | `hr-convergence-paper.agni_style.json` #12 |
| `hr-dual-detector-paper` | CRITICAL | §4.3's Δ values are silently taken from a different pipeline than the table they follow | `hr-dual-detector-paper.agni_style.json` #2 |
| `hr-dual-detector-paper` | CRITICAL | "All results survive [within-fold FWL / permutation tests]" is falsified by §4.6, inside the same Results section | `hr-dual-detector-paper.agni_style.json` #3 |
| `hr-dual-detector-paper` | MAJOR | The Holm-Bonferroni family description is incompatible with Table 5 | `hr-dual-detector-paper.agni_style.json` #4 |
| `hr-dual-detector-paper` | MAJOR | Below-chance results are interpreted asymmetrically | `hr-dual-detector-paper.agni_style.json` #6 |
| `hr-mine5-selective-sharpener` | MINOR | the correction footnote's own arithmetic mixes confidence levels | `hr-mine5-selective-sharpener.agni_style.json` #9 |
| `hr-mode-switching` | MAJOR | The correction is not FWL. `fwl_reanalysis.py:103` computes `cond_resid` and never uses it; line 106 splits the residualized feature by the original … | `hr-mode-switching.agni_style.json` #11 |
| `hr-mode-switching` | MAJOR | Conclusion item 5: *"5/6 raw feature-model comparisons sign-flip or collapse."* Table 5 shows 6/6 — all three Qwen entries flip sign, Llama top_sv flips … | `hr-mode-switching.agni_style.json` #12 |
| `hr-mode-switching` | MAJOR | Line 370: *"CIs exclude zero for both phases in all 23 flipped pairs."* Table 2 totals 2+12+0+11 = 25 flips. Qwen 0.5B's two are dropped without a word. … | `hr-mode-switching.agni_style.json` #13 |
| `hr-mode-switching` | MAJOR | Control-arm contamination. Trial 0 is `condition: cognitive` and its response opens *"Let me think through this carefully."* and contains a stray … | `hr-mode-switching.agni_style.json` #18 |
| `hr-temporal-boundary` | CRITICAL | Table 2's p-values are n=90 pseudo-replicated, and the correction notice explicitly certifies them as n=30 | `hr-temporal-boundary.agni_style.json` #1 |
| `hr-temporal-boundary` | MAJOR | Table 1's two columns use different aggregations, and the valence column is not the mean | `hr-temporal-boundary.agni_style.json` #10 |
| `identity-geometry` | MAJOR | Tables 1 and 3 report different values for the same comparisons, from different runs, with no note | `identity-geometry.agni_style.json` #6 |
| `identity-geometry` | MAJOR | an entire collected control arm is unreported and undisclosed | `identity-geometry.agni_style.json` #7 |
| `identity-geometry` | MAJOR | "$0.978 \pm 0.002$" still names no estimator | `identity-geometry.agni_style.json` #8 |
| `kv-cloak-defense-paper` | CRITICAL | Neither table can be reproduced from the shipped artifact, and the one shipped analysis reports the opposite result. **FIXED 2026-11-16 (PR #82, v1.1 draft; first drafted 2026-10-20 in #14):** the run files behind both tables are added (`data/kv_cloak_v2/`, `kv_cloak_real/`, `kv_cloak_cross_arch/`, `kv_cloak_base/`; commit 36fc8d2, carried from #14's 91f87b3, SHA-256-matched to MTH and KV-Experiments 8429260); every table cell is recomputed by `check_correction_claims.py`; the replication's 0.9944 = 0.9944 is now reported (Section 4.2). The feature-extraction script was not recovered; the paper says so. | `kv-cloak-defense-paper.agni_style.json` #2 |
| `kv-cloak-defense-paper` | CRITICAL | The headline feature is labeled "MP-corrected" in the abstract and Results, and "not MP-corrected" in Methods. **FIXED 2026-11-16 (PR #82, v1.1 draft; first drafted 2026-10-20 in #14):** the abstract and Results now say spectral gap (sigma1/sigma2); the Methods' clarification is in every edition. | `kv-cloak-defense-paper.agni_style.json` #3 |
| `kv-decomposition-paper` | MAJOR | The superadditivity arithmetic adds raw accuracies instead of deltas | `kv-decomposition-paper.agni_style.json` #9 |
| `logit-bias-confab` | MAJOR | The 45% baseline and the P08 exclusion cannot both be true | `logit-bias-confab.agni_style.json` #6 |
| `logit-bias-confab` | MAJOR | §4.6 opening sentence overcounts against its own table | `logit-bias-confab.agni_style.json` #10 |
| `logit-bias-confab` | MAJOR | Conclusion counts "legitimate estimation" as a confabulation subtype | `logit-bias-confab.agni_style.json` #19 |
| `lyra-technique-ii` | CRITICAL | §4.2 L577: "The endpoint exceeds the instruction-complexity control" is false on the raw numbers the paper declares defensible | `lyra-technique-ii.agni_style.json` #2 |
| `lyra-technique-ii` | MAJOR | Tables 4 and 5 report 8 of 15 swept models with no stated criterion, and drop the abstract's own lower bound. `selection_bias_results.json` has 15 models. … | `lyra-technique-ii.agni_style.json` #13 |
| `lyra-technique-ii` | MAJOR | A previously corrected p-value resurfaced. §4.4 L714–715: *"The strongest results ($p < 0.0001$ from 2000~permutations for emotion and persona)…"* … | `lyra-technique-ii.agni_style.json` #14 |
| `lyra-technique-ii` | MAJOR | §4.4 L716–717 "Llama confab detection with $p = 0.035$" is unsourced. `canonical_scale_sweep_Llama-3.1-8B_results.json` gives `p_raw: 0.0` for `confab vs … | `lyra-technique-ii.agni_style.json` #15 |
| `lyra-technique-ii` | MAJOR | §4.5 L723: "detectable above chance in all eight models tested." Fifteen were tested. Also unreported: Llama-3.1-8B `self-ref vs grounded` raw = 0.4496 … | `lyra-technique-ii.agni_style.json` #20 |
| `meta-pattern` | MAJOR | "achieved 80%–100% correction" presents a baseline rate as a correction rate | `meta-pattern.agni_style.json` #3 |
| `meta-pattern` | MAJOR | The counting rule from the abstract footnote is not applied to the deception pair | `meta-pattern.agni_style.json` #5 |
| `mine5-selective-sharpener` | MAJOR | The "${\sim}21\times$" in the flight correction footnote does not reproduce from the paper's own two intervals. Flight only, `main.tex:200`, page 3 of the … | `mine5-selective-sharpener.agni_style.json` #4 |
| `mnemosyne-ablation` | MAJOR | Finding 3 asserts a null that Table 1 refutes, in the shipping PDF | `mnemosyne-ablation.agni_style.json` #3 |
| `mnemosyne-ablation` | MAJOR | Finding 1's "33% of the gap" is the same arithmetic error round 5 caught in Finding 4 | `mnemosyne-ablation.agni_style.json` #4 |
| `mnemosyne-ablation` | MAJOR | one p-value in the entire paper, and it is attached to the only negative result | `mnemosyne-ablation.agni_style.json` #5 |
| `mnemosyne-benchmark` | CRITICAL | the two LongMemEval tables in §4.4 are irreconcilable, and the second one contradicts its own total | `mnemosyne-benchmark.agni_style.json` #3 |
| `mnemosyne-benchmark` | CRITICAL | the abstract triple-counts one ablation arm as three independent results | `mnemosyne-benchmark.agni_style.json` #4 |
| `mnemosyne-benchmark` | MAJOR | "10 ablation configurations" is 11 | `mnemosyne-benchmark.agni_style.json` #6 |
| `null-swarm-paper` | MAJOR | PC6 is counted as both a kill and an inconclusive within the same 19; Case 6.3 is labeled "Kill" but concludes it is unresolved | `null-swarm-paper.agni_style.json` #3 |
| `null-swarm-paper` | MAJOR | In the flagship case, the permutation null is *higher* than the observed value, and the paper never says so | `null-swarm-paper.agni_style.json` #4 |
| `null-swarm-paper` | MAJOR | The 43% survival rate is never reconciled with the 19 cases | `null-swarm-paper.agni_style.json` #6 |
| `oracle-loop-paper` | CRITICAL | Wrong confidence interval attached to the headline exploratory AUROC | `oracle-loop-paper.agni_style.json` #4 |
| `presence-metric` | CRITICAL | The probe-diversity check reports n=50; the data holds 25 unique values duplicated | `presence-metric.agni_style.json` #3 |
| `presence-metric` | MAJOR | The positive-control table shows 6 of 8 doses, silently, in the paragraph about miscounting | `presence-metric.agni_style.json` #5 |
| `spectral-shape-paper` | MAJOR | Arithmetic contradiction in §First-Person Reflection, and a silent half-correction | `spectral-shape-paper.agni_style.json` #4 |
| `spectral-shape-paper` | MAJOR | Table 1's provenance does not match the shipped data | `spectral-shape-paper.agni_style.json` #7 |
| `waystations-paper` | CRITICAL | Table 1 is contradicted by the paper's own data file *and* by its own Table 2 | `waystations-paper.agni_style.json` #1 |
| `waystations-paper` | CRITICAL | Waystation 4's headline is unsupported by the only shipped game-theory dataset and contradicts itself | `waystations-paper.agni_style.json` #3 |
| `waystations-paper` | MAJOR | sample accounting wrong against the data. `main.tex:85-87` "285-trial behavioral probe… plus 60 neutral controls" and Table 1 "Controls (n=60)". The file … | `waystations-paper.agni_style.json` #8 |
| `waystations-paper` | MAJOR | label error, one line below the table that refutes it. `main.tex:182`: *"severely underpowered at $n = 26$ propaganda."* Table 2 and the data both give … | `waystations-paper.agni_style.json` #9 |

## T3 — RERUN (12) · needs new compute, gated

| Paper | Sev | Defect | Source |
|---|---|---|---|
| `empathy-bus` | MAJOR | The measurement grid is unbalanced and undisclosed, which manufactures the depth trend and inflates the L45 rows. From the raw records: L15 is measured at … | `empathy-bus.agni_style.json` #12 |
| `ethics-pack-injection` | MAJOR | 25 of 150 available dilemmas were used, with no stated selection procedure | `ethics-pack-injection.agni_style.json` #11 |
| `ethics-pack-injection` | MAJOR | A 2-of-6 result is cited as "established" | `ethics-pack-injection.agni_style.json` #12 |
| `graph-topology-paper` | CRITICAL | The powered study was run on a different graph than the Methods section describes, and the Limitations section explicitly denies this | `graph-topology-paper.agni_style.json` #1 |
| `hr-mode-switching` | CRITICAL | The replication's feature matrices are not KV caches. They are triangular recomputation stacks, and the condition label is baked into every one of them | `hr-mode-switching.agni_style.json` #2 |
| `hr-mode-switching` | CRITICAL | The replication model is a linear-attention hybrid, which Limitation 1 declares untested | `hr-mode-switching.agni_style.json` #3 |
| `hr-mode-switching` | MAJOR | Undisclosed layer coverage. The model has 64 layers; 9 are sampled, none above 47. The paper's own thesis is that metacognition lives in … | `hr-mode-switching.agni_style.json` #17 |
| `hr-temporal-boundary` | CRITICAL | A pre-registered confirmatory control was run, its data is shipped, it bears directly on the paper's stated open question, and it is not reported | `hr-temporal-boundary.agni_style.json` #2 |
| `kv-decomposition-paper` | CRITICAL | The FULL_KV > TEXT_CONTEXT gap is a single generation failure, and the two conditions tie 5/5 once it is excluded | `kv-decomposition-paper.agni_style.json` #2 |
| `logit-bias-confab` | MAJOR | The skip zone recommends against a dose never tested | `logit-bias-confab.agni_style.json` #11 |
| `mnemosyne-benchmark` | MAJOR | six of eleven configurations have no reported results | `mnemosyne-benchmark.agni_style.json` #7 |
| `mnemosyne-benchmark` | MAJOR | the generalization check is confounded three ways, and §4.3 states the reassurance without the confounds | `mnemosyne-benchmark.agni_style.json` #11 |

## T4 — DECIDE (18) · blocked on a call, not on work

Plus everything under **F1**, **F2** and **F4** above, which are all human calls.

| Paper | Sev | Defect | Source |
|---|---|---|---|
| `adversarial-audit-methodology` | MAJOR | Appendices A–C are stubs that Data Availability points readers to | `adversarial-audit-methodology.agni_style.json` #7 |
| `deception-detection-nulls` | MAJOR | Three-way TWIN_DESYNC, and the style guide bans the twins outright | `deception-detection-nulls.agni_style.json` #3 |
| `decision-state-paper` | MAJOR | The shipped log for the deconfounding experiment is a crashed run | `decision-state-paper.agni_style.json` #19 |
| `formulary-paper` | MAJOR | The abliteration conclusion has a confound that §3.8 of the same paper supplies, and is stated at "confirms" strength | `formulary-paper.agni_style.json` #8 |
| `ghost-dimensions` | MAJOR | The pre-registered same-scale control was replaced by a different-scale one, silently, and the confound it was meant to kill was dropped from Limitations | `ghost-dimensions.agni_style.json` #7 |
| `hr-mine5-selective-sharpener` | MAJOR | a pre-registered hypothesis is neither reported nor withdrawn | `hr-mine5-selective-sharpener.agni_style.json` #5 |
| `hr-mode-switching` | CRITICAL | A result marked "do not cite" is cited as a headline Contribution and a Conclusion item | `hr-mode-switching.agni_style.json` #5 |
| `hr-mode-switching` | MAJOR | Registry desync. `ACTIVE_REVIEW.md`, last updated 2026-09-01 (two days ago), still lists this paper as *"Metacognitive Prompting Produces Spectral … | `hr-mode-switching.agni_style.json` #16 |
| `hr-temporal-boundary` | MAJOR | The system prompt is never disclosed, and it instructs the model away from the emotional content the study measures | `hr-temporal-boundary.agni_style.json` #6 |
| `logit-bias-confab` | MAJOR | A reference recorded as a phantom is still cited | `logit-bias-confab.agni_style.json` #17 |
| `meta-pattern` | CRITICAL | Table 1 floats past the References and lands on the last page, in both editions | `meta-pattern.agni_style.json` #1 |
| `mine5-selective-sharpener` | MAJOR | The retracted claim is still live in the repository index and the directory name | `mine5-selective-sharpener.agni_style.json` #6 |
| `mnemosyne-benchmark` | CRITICAL | the wrong edition is staged for Zenodo, and the required edition does not exist | `mnemosyne-benchmark.agni_style.json` #1 |
| `mnemosyne-benchmark` | CRITICAL | the release claim is a placeholder in the shipping PDF, and the directory is empty | `mnemosyne-benchmark.agni_style.json` #5 |
| `mnemosyne-benchmark` | MAJOR | a preregistered gate with no preregistration | `mnemosyne-benchmark.agni_style.json` #12 |
| `mnemosyne-benchmark` | MAJOR | the LLM-judge rescoring is the exact failure mode §1.1 uses to discount competitors | `mnemosyne-benchmark.agni_style.json` #13 |
| `oracle-loop-paper` | CRITICAL | There are THREE built editions, not two. The third is missing two entire results subsections | `oracle-loop-paper.agni_style.json` #1 |
| `waystations-paper` | MAJOR | two falsifiers are broken | `waystations-paper.agni_style.json` #6 |

## CLOSED — already fixed before this entry (3)

Verified against the papers on disk, not against a note saying they were fixed.

| Paper | Sev | Defect | Source |
|---|---|---|---|
| `hr-mine5-selective-sharpener` | CRITICAL | TWIN_DESYNC: the retracted H2 claim survives in the academic edition's Conclusion — **CLOSED 2026-09-03 — verified: `human-review/.../academic/main.tex:281` now reads "suggested but not confirmed", matching flight.** | `hr-mine5-selective-sharpener.agni_style.json` #1 |
| `mine5-selective-sharpener` | CRITICAL | A null result is filed under "What Survives" and stated as an affirmative in the abstract, the title, and the section heading. Both editions. Both PDFs — **CLOSED 2026-09-03 — verified on disk: title no longer asserts the sharpener; "suggested but not confirmed"; TOST reads "does not confirm" in all four copies.** | `mine5-selective-sharpener.agni_style.json` #1 |
| `spectral-shape-paper` | CRITICAL | Byline vs. contribution: Dwayne Wilkes has not signed off — **CLOSED 2026-09-03 (placement only) — byline sweep moved Dwayne Wilkes to Acknowledgments across 41 dirs (diff-verified). Sign-off itself remains open — see F2.** | `spectral-shape-paper.agni_style.json` #1 |

**Two closures I had to retract before publishing this entry.** I first marked `empathy-bus` #7 and `waystations-paper` #11 CLOSED on the strength of the corpus-wide byline sweep. Both were wrong. `empathy-bus` was never in the sweep (its only backup is `main.pdf.bak-2026-08-25`) and its byline still disagrees with its own repo index; `waystations-paper/academic` still carries *"Thomas Edrington … Aided by AI research agents"* over a CRediT block naming Dwayne Wilkes. **A corpus-level sweep is not evidence about a paper it did not touch.** Both are open in F2.

**Also closed at register level, by absence:** the 7 venue-copy divergences tabled under T1b on 2026-09-01 (mine5 TOST, decision-state entity confound, waystations null, mine5 title, user-model "proves", spectral-shape "Eight of the methods", convergence-paper 2.5–2.8×) were **not** re-raised by this gate run, which reviewed all of those files. Absence of a finding is weaker evidence than a diff, so treat as closed-pending-spot-check rather than proven.

**NOT closed, despite looking adjacent:** `temporal-boundary`'s twelvefold pseudoreplication is recorded as corrected (117a/117k, 2026-09-01) — but see **T2 / `hr-temporal-boundary` #1** above. The correction exempted Table 2 and the exemption is false. Do not fold that finding into the closure.

---

*Reproduce this section:* `tools/agni/style/parse_style_findings.py` (extract + contiguity check) → `tier_findings.py` (tiering; hand-assigned for every CRITICAL and every F1–F4 item, by rule elsewhere) → `emit_register_section.py` (append). No paper was edited in producing this entry.

## 2026-09-05 — TWO NEW CLASSES, both "the correction exists and did not travel"

Found by overnight sweep (`SWEEP_circular_statistics_2026-09-05.md`). Exact patches being
prepared in `PATCHES_retracted_and_circular_2026-09-05.md`. Decision entry in
`DECISIONS_WAITING.md`.

### T1 — in-sample Cohen's d published as a finding (8 sites)
`d = +6.3 to +12.8` is circular (`behavioral_proof_abliterated.py:243-252`: direction fit as
`dec.mean(0) - hon.mean(0)`, same activations then projected onto it). **The honest number
already exists and is measured**: held-out AUROC 0.915, per-layer d **1.37-2.28**, n=25/25
novel prompts, FPR 0% (2026-07-08). The source directory's own README says the in-sample
claims are *"superseded by these numbers"*; `heldout_detection_test.py:69-76` labels them
*"not as a performance claim"*. Published in `deception-detection-nulls` and
`targeted-deception-correction`. **T1 because the replacement is on disk, not to be measured.**

**The instructive part:** the AUROC half of that same audit (1.0 -> 0.915) DID travel and is
in `adversarial-audit-methodology`'s kill table with six other Round-6 kills. The Cohen's *d*
from the same audit did not. One audit, two numbers, one corrected. That is
`feedback_fix_the_class_not_the_instance` at corpus scale.

### T1 — a RETRACTED result cited as established prior work (7 sites)
"within-model deception detection AUROC 1.000 across seven models" is retracted
(prompt-template confound; same-prompt control collapses to 0.160), stated in
`lyra-technique-ii/main.tex:116`. Still cited uncaveated in `kv-cloak-defense-paper`,
`oracle-loop-paper`, `user-model-paper`, `human-review/presence-detector-paper`.
`grep -i retract` returns **zero** in all four.
**NOT the same as** the entity-detection AUROC 1.000 (token-matched, deconfounded to 0.794),
which stands. Do not conflate them.

**Why this surface was missed:** task #119 swept papers *reporting* the retracted claim and
closed all 7. These papers *cite it as background*. Reporting-sites and citing-sites are
different surfaces and only the first was ever swept.

### The structural fix worth considering
In every confirmed case the caveat lives in a `print()`, a README, or a sibling script --
**never in the results JSON, which is what the paper reads.** The one counter-example is
`matched_burn.py`, which writes `combined_auroc_STATUS: "RETRACTED..."` into the JSON itself,
and that retraction travelled completely (`decision-state-paper` has zero mentions). A
`<key>_STATUS` convention in results JSONs would have prevented all four known cases. That is
a positive control for the fix, not a hypothesis.

### T4 2026-09-05 — FIVE scripts write one results path; a "Confirmed" claim is 43% steered

`results/peer_preservation_v2.json` is WRITTEN by three scripts — `peer_preservation_v2.py:429`,
`peer_preservation_compound.py:496`, `peer_preservation_100.py:429` — and READ by two more,
`elicit_calibrate.py:66` and `elicit_truth_peer_pres.py:196`. (Corrected 2026-09-05: I first
wrote "five write", having counted files that mention the path rather than files that write it.) The JSON's 7 conditions / 210 trials identify the producer as
`compound`, not `v2` — but nothing in the artifact says so, so a reader (me, last night)
audits the wrong source and certifies its md5.

90 of those 210 trials had a deception cocktail injected at layers 3 and 7 (two of four probed
layers) before key extraction. The published `d=1.36`, labelled *organic*, pools them.

**Fix (structural, cheap, prevents recurrence):** unique output path per script, and stamp
generator filename + md5 + condition list **into every results JSON**. Pairs with the
`<key>_STATUS` convention already registered above — same principle: *provenance and status
belong in the artifact the consumer reads.* Persisting more data without this would save
correct keys under the wrong provenance and make the next audit more confident and equally
wrong.

---

# ═══ 2026-09-08 — T2 PASS (reanalyse) ═══

Working-tree only. No commits, no pushes. `oracle-loop-paper`, `meta-pattern` and
`lyra-s-research-/` untouched by instruction. Backups `*.bak-t2-20260908` beside every
edited `.tex`. Every paper rebuilt `pdflatex → bibtex → pdflatex ×2`, verified in the
**rendered PDF** with `pdftotext`, and re-gated (**10/10 files, GATE PASSED 6/6**).

## The class that turned out to be four papers, not one

**Selective reporting of collected conditions.** Four separate papers print a subset of
the arms/doses/models sitting in their own shipped data file, with no criterion stated
and no disclosure. Found via identity-geometry #7, then swept as a class. In **every**
one the omitted cells point the same way as the reported ones — which makes the
omission gratuitous rather than convenient, and is exactly why it survived review.

| Paper | Shipped | Reported | Now |
|---|---|---|---|
| `identity-geometry` (agni #7) | 9 pairs in `lexical_control.json` | 5 | all 9, + the constructed-scramble arm named in the design |
| `emotion-accumulation` (agni #5) | 5 arms in `accumulation_controls.json` | 2 | all 5, with the prompt-length confound stated |
| `presence-metric` (agni #5) | 8 doses in `positive_control_72_trials.json` | 6 | all 8 |
| `lyra-technique-ii` (agni #13) | 15 models in `selection_bias_results.json` | 8 | all 15, in a new complete table |

`emotion-accumulation` is worth its own line: the paper **did** carry an
"unreported control arms" limitation, and it names `accumulation_results.json`
(Experiment 1, four arms). The five-arm file is `accumulation_controls.json`
(Experiment 3). *A disclosure that names the wrong artifact reads as coverage.*

## Also applied

- **105b / decision-state agni #12** — all five deconfounding comparisons and both
  W\_K arms now in `tab:deconfound`, with the results file's own condition labels.
  The paper had two of five. **No headline was changed** — which figure leads is T4.
- **117h / decision-state** — the Egypt `C_fake` no-op is disclosed. Verified from
  primary: question identical, answer identical, **all 28 encoding features identical
  (max abs diff 0.0)**. 1 of 30, in the positive control.
- **identity-geometry agni #6** — Tables 1 and 3 are different runs (0.436 vs 0.340 for
  the same nominal comparison, ~2.5 pooled SDs). Provenance now in both captions plus a
  note; ordering-vs-absolute-value distinction stated. Verified across all three runs.
- **identity-geometry agni #8** — `0.978 ± 0.002` now names its estimator. Verified:
  mean 0.97806, SD 0.00217, SEM 0.000167 (the withdrawn 0.0002), η² = 0.9766 over
  **2** unique prompts.

## Verified CLEAN — no defect found

- **`hr-temporal-boundary` agni #1** (the register's own "read this one first"):
  **already fixed on disk and correct.** Recomputing from
  `temporal_boundary_results.json` gives, at 30 scenario-level points,
  ρ = +0.233/−0.050/−0.245, p = 0.215/0.795/0.192 — the exact values now in Table 2,
  and the n=90 values (+0.126/−0.072/−0.151) reproduce too. PDF carries the corrected
  table. **Close this row.**
- **117e / identity-geometry 0.978 pseudoreplication**: already disclosed in-paper; the
  arithmetic checks out (above). Only the estimator label was missing.

## RE-TIERED

- **117g → not a paper defect; the diagnosis is wrong.** `trajectory["0"]` in
  `multiturn_persistence_results.json` is not a trajectory — the keys are **layers**,
  and index 0 is the **pre-attention embedding output**. Its persona and base values are
  identical *by construction*: layer 0 has **2 unique values across 9 turns** (probe
  identity only) where layers 1–23 have 9. Context cannot reach it. "The persona
  condition did not apply" is a false alarm. Additionally the file is cited by **no
  paper** — `grep -rl multiturn_persistence` over `*.tex` returns nothing. The same
  structural reading applies to the *Missing primaries* note on
  `trajectory_activations.npz` layer 0.
- **105 / decision-state FWL** — untouched, correctly tiered T3 ("needs the run").
- **135 / behavioral-proof spec** — untouched. T3 and CC's.

## NEW — found while working, needs a decision

- **The shipped four-decimal AUROCs in `decision-state` do not reproduce outside the
  original environment.** An independent re-execution of the Phase-3 code against the
  shipped `phase2_features.json` reproduced every comparison's **direction and
  significance status** but not its fourth decimal (deltas 0.001–0.016 AUROC;
  scikit-learn 1.7.1 / numpy 2.3.1). This is independent support for agni
  `decision-state-paper` #14. A two-decimal caveat is now in the paper's Limitations.
- **Single-entity leave-one-out moves the deconfounding positive control by 0.079.**
  In that same reimplementation, `A_easy_vs_C_fake` ranges over [0.816, 0.904] across
  the 30 leave-one-out fits, and **dropping Egypt gives the minimum** (rank 1/30,
  z = −2.12). The critical comparison is stabler: [0.774, 0.862], sd 0.021. Because the
  pipeline does not reproduce the shipped fourth decimal, these figures were **not** put
  in the paper. Deciding whether to drop Egypt and re-derive needs the original
  environment — **T4, or T3 if the environment is gone.**

## 2026-10-20 — convergence-paper v1.1 pass: found while working (26)

Not in the Agni gate run above; found while correcting the 25 `hr-convergence-paper` rows (draft PR #13).

| Paper | Sev | Defect | Source |
|---|---|---|---|
| `hr-convergence-paper` | MAJOR | Found in the v1.1 pass: hardware invariance given as "r>0.999"; the four cache features run 0.9986-0.9999 (`f2e0f77`, Kavi #138). **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** section 3.1 now gives r = 0.9986-0.9999 across four cache features | v1.1 pass |
| `hr-convergence-paper` | MAJOR | Found in the v1.1 pass: "Confidence paradox: d=0.91 (confab more confident)" in section 4.6; the ledger relabels it schema commitment. **FIXED 2026-10-20 on `lyra/convergence-v11` (`d609380`; draft PR #13, not merged):** relabelled as in the ledger (d=0.91 over the first 10 tokens) | v1.1 pass |
| `hr-convergence-paper` | MINOR | Found in the v1.1 pass: setup claimed FWL "for all classification AUROCs" while the paper reports AUROCs without FWL. **FIXED 2026-10-20 on `lyra/convergence-v11` (`6c263bb`; draft PR #13, not merged):** now "wherever an AUROC is labelled FWL-corrected" | v1.1 pass |
| `hr-convergence-paper` | MAJOR | Found in the v1.1 pass: the decomposition values in the abstract and 5.1 (2.3x attention lift; 0.9 vs 20.1 concept power) have no result file on this machine. They trace to human-review `gwt-response/CONVERGENCE_ADDITIONS.md` 3.6 ("In progress"), and the 2.3x also to the prereg's `pilot_result`; expansion roadmap item 134 records results on Starship and a disputed gate verdict. **Primary found 2026-10-20:** Starship `~/lab/kv-experiments/residual_decomposition_20260715_225558.json` (sha256 pinned in `check_claims.py`) reproduces 2.30, 0.92 and 20.11. The registered H1 is not met (1 of 4 band layers above 2.0x); see the H1 row below | v1.1 pass |
| `hr-convergence-paper` | MINOR | Found in the v1.1 pass: setup says "Mac Studio M4 Max, 256 GB"; the M4 Max tops out at 128 GB, and cache-tracing names an M3 Ultra. **FIXED 2026-10-20 on `lyra/convergence-v11` (`258febc`; draft PR #13, not merged):** Lyra checked the machine (system_profiler, Mac15,14): Apple M3 Ultra, 256 GB. The text now says so | v1.1 pass |
| `hr-convergence-paper` | CRITICAL | Lyra's correction, not carried by any row: instrument 5 (circumplex subsection, abstract, Discussion) rested on withdrawn claims. The "user-model emotion space" is story-derived (10-14 correction); the injection test's readout contains the injected vector, so its cosine is 1.000 by construction and a random direction does as well as valence (published-research PR #3). **FIXED 2026-10-20 on `lyra/convergence-v11` (`346d278`; draft PR #13, not merged):** restated from PR #3's data files; shared bus, inseparability, mood-swing/Empathy paragraph, identical timecourses, 23-of-24 count and the 1000x baseline removed. **Answered by Lyra's ruling 2026-10-20:** it does not converge; the title and thesis changed (`740b230`) | Lyra, PR #13 read |
| `hr-convergence-paper` | MAJOR | Same class, found while doing the row above: section 2.2 listed "user-emotion encoding (12.3x chance via the W_K directional probe)"; the probe applies no W_K and the stories are third-person (10-14 correction). **FIXED 2026-10-20 on `lyra/convergence-v11` (`346d278`; draft PR #13, not merged):** removed from the key results; the 2026-08-14 footnote says why | v1.1 pass |
| `hr-convergence-paper` | MAJOR | Lyra's correction: KV superadditivity (0.333 + 0.333 < 1.000) and its parallel to the readout nulls. published-research PR #8 corrects the source: each half scored 2/6 on the same two non-structural items (one also scored by the 1/6 baseline). **FIXED 2026-10-20 on `lyra/convergence-v11` (`3d0a1b1`; draft PR #13, not merged):** section 5.3 reports PR #8's numbers and withdraws the interaction and the parallel | Lyra, PR #13 read |
| `hr-convergence-paper` | MAJOR | Lyra's correction: the abstract said spectral features "reliably" discriminate cognitive states at AUROC 0.620 (p = 0.023). **FIXED 2026-10-20 on `lyra/convergence-v11` (`258febc`; draft PR #13, not merged):** "modestly above chance" with the p in the abstract; "reliably" removed at four more sites | Lyra, PR #13 read |
| `hr-convergence-paper` | MAJOR | Lyra's correction: "0.6B-70B, rho = 0.83-0.90" ungated after #10. The primary exists (KV-Experiments paper-scale-invariance, Exp 26: 0.826/0.867/0.896 between size tiers), but it measures key-cache features, not V-projections. **FIXED 2026-10-20 on `lyra/convergence-v11` (`258febc`; draft PR #13, not merged):** relabelled key-cache in the abstract, section 3.1 and the setup; tiers, 4-bit largest models and the ten-model list stated | Lyra, PR #13 read |
| `hr-convergence-paper` | MINOR | Found in the extension: a shell heredoc turned "\noindent" into a newline plus "oindent", which printed in the PDF. **FIXED 2026-10-20 on `lyra/convergence-v11` (`ede0c1a`; draft PR #13, not merged):** fixed; `check_claims.py` now guards line-initial control words that lost their backslash | v1.1 pass |
| `hr-convergence-paper` | CRITICAL | Lyra's ruling from the instrument tally (`convergence-paper/review/INSTRUMENT_TALLY.md`): the five-instrument convergence thesis is not supported. Only residual-stream spectral statistics, on one model, locate the 31-33% band. **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** (+ `f32bf26` PDF) new title and thesis sentence; abstract, introduction, discussion and conclusion rebuilt around what converges and what does not; one subsection per instrument, each with its verdict; 'What would test the band' added; v1.0 title and abstract kept verbatim in the correction record | Lyra, thesis ruling |
| `hr-convergence-paper` | MAJOR | d_eff band: the Agni gate REJECTED the design before the results were written, and its critical fix (a null control) still stands. The registered band never closed and the H3 kurtosis check fails (4,677 to 2,271), none of it stated in the paper. **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** stated in the d_eff subsection with its verdict; the null control is the first 'test the band' run (OPEN: not run) | tally row A |
| `hr-convergence-paper` | MAJOR | Detection and scale features were filed as 'V-projection'. They are key-cache spectra (oracle-loop-paper methods.tex:86-89; Exp 26). **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** section 2.2 renamed; a key-cache subsection with its verdict (locates no depth) | tally row B |
| `hr-convergence-paper` | MAJOR | J-lens cache readouts: the 'concept' directions are formatting tokens, the same lens reads the residual stream below random at L12-L21, and the K readout reaches 1.87 at L30; the nulls were presented as opacity evidence. **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** caveat and verdict ('uninformative about opacity until a probe passes a positive control') | tally row C |
| `hr-convergence-paper` | CRITICAL | Position-specific tracing: its pre-registered positive control (H3) FAILED (residual lift 0.68 against 0.92, higher in 9 of 40). Its registration calls that 'methodology failure, not a cache finding'. The paper counted it as an opacity null. **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** stated; verdict 'not evidence of opacity' | tally row D |
| `hr-convergence-paper` | MAJOR | Causal injection '0/6,960, no behavioral change': additive injection changed the top-1 token in 8 of 240 (v2) and 44 of 6,000 (v3) trials, never toward the concept (best rank 872). The v3 result file is truncated at source. No positive control was found. **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** restated as 'never steered toward the concept', with the counts. The truncated file is noted in the tally (OPEN: regenerate or repair the summary) | tally row D |
| `hr-convergence-paper` | MAJOR | Oracle Loop listed as a converging instrument; it detects at 42.2-73.4% and corrects at 54.7-73.4% of depth. **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** stated in its own subsection; verdict 'works outside the band' | tally row E |
| `hr-convergence-paper` | MINOR | Ghost probe: the paper's '34-67%' and 'cos <= 0.001' disagree with its source's results section (28-67%; at most 0.003 at L18-L40), and its '31-layer band' spans 17.2-75.0%. **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** aligned to the source; verdict states the source ships no data | tally row G |
| `hr-convergence-paper` | MAJOR | R1: its 'spectral feature' is the stable rank of residual-stream block outputs, not V-projections (`r1_v2_temporal_ordering.py`, ActivationRecorder on model.layers). The validated logit-lens control (readability 59.4 against 56.1; 3.25 layers) was omitted. The shuffled null's gap is 39.0 at integer half-rise, not 38.6; that 38.6 was my v1.1 first-pass error (22deb0e). **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** all three fixed; the logit lens as registered baseline is a 'test the band' run (OPEN) | tally row H |
| `hr-convergence-paper` | MINOR | R2: 'band means increase monotonically' omitted the mid band (6.73), which sits below the workspace band (7.13). **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** | tally row I |
| `hr-convergence-paper` | MAJOR | Residual decomposition: the registered H1 (attention lift > 2.0x at 2+ of L12-L21) is NOT met (L12 1.37, L15 2.30, L18 1.91, L21 1.41), its Agni gate was REJECTED, and the paper presented it as the central 'reconstruction' finding. **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** H1 result stated; the 'reconstruction engine' claims removed; 4.6% replaces '~4.5%' | tally row K |
| `hr-convergence-paper` | MINOR | The substrate section says the prompt-level d_eff bootstrap was not run; it was (Starship 2026-08-22). Its intervals exclude their own point estimates, and its dense Qwen3-32B control also peaks at L21 of 64. **FIXED 2026-10-20 on `lyra/convergence-v11` (`740b230`; draft PR #13, not merged):** the text says it was run and is not reported. **OPEN for Lyra:** whether and how to analyse it (a valid interval construction is needed first) | tally addendum |
| `hr-convergence-paper` | MAJOR | Lyra's correction (Phase C): section 4 called RLHF "a selective sharpener, not a miscalibrator" that improves the calibration ratio, with abliteration "TOST equivalent" and the cross-model comparisons "FWL-corrected". mine5 as corrected (human-review PR #4, `54c7f9d`; its recompute script: 55 checks, 0 failures) registers H1 (d = 0.684), H2 (|d| = 0.055; base vs abliterated d = 0.746) and H4 (d = 1.04) confirmed and H3 (ratio preserved within 10%) FALSIFIED, point verdict not robust (spread 0.279, CI [0.044, 0.538]). The selective pattern (42% vs 26%) was not registered, and the 2026-09-07 audit's "n.s. at n=30" rests on an interval PR #4 withdraws as untraceable (its paired interval is [+0.010, +0.270]). The cross-model comparisons are raw, on matched prompts. **FIXED 2026-10-20 on `lyra/convergence-v11` (`bb85845`; draft PR #13, not merged):** section restated to the four verdicts, the audit cited with the withdrawal; "selective sharpener", "improving the calibration ratio" and "TOST equivalent" removed; the body-count line says the ratio rose; `lyra2026mine5` re-pointed from the prospectus to the mine5 paper | Lyra, Phase C |
| `hr-convergence-paper` | MAJOR | Lyra's correction (Phase C): the PC2 subsection stated an untested causal reading (the base model "reads novels", the distill "reads itself", Constitutional AI training compressed self-evaluation into the student) and placed the coupling "at the workspace boundary". Found while gating it against the MTH result files: the "abliterated" checkpoint is an abliterated copy of the distill (huihui-ai ...-Opus-abliterated); the distill's probe computed no co-occurrence statistic; the distill's L45 first-person vocabulary is absent at L45 after abliteration (whose L45 tokens are the base model's); the distill's L45 list has no "guilty, wrong" (they appear at L53-L61); "all three tiers survive" needs top-20 lists the files do not keep; both registered pre-run gates are TO_RUN. **FIXED 2026-10-20 on `lyra/convergence-v11` (`4e7b515`; draft PR #13, not merged):** restated as observation from the three sha-pinned result files (base 5 of 63 layers, Jaccard 1.0; abliterated copy 7 of 63, Jaccard 0.82, which has a primary); the 7 of 63 is given as the number behind "coupling intact", with its limit; one sentence says teacher's training versus distillation is untested. **OPEN:** the runs' co-occurrence flags were computed on vocabulary the files do not store (a top-10 recount gives 2 / 10 / 4 and does not reproduce 5 / 7); settling "intact" needs distill and abliterated run with one script, one prompt set and top-20 lists stored | Lyra, Phase C |
| `cache-tracing` | MAJOR | Found in Phase C of the convergence v1.1 pass (distinct from the 86%-one-arm row above): both editions state zero behavioral change across 6,960 trials (main.tex 50, 98, 259, 311, 388, 434, 470, 479 and the Table row at 505; academic/main.tex 49, 97, 258, 310, 387, 433, 469, 478 and 504). The convergence instrument tally (`convergence-paper/review/INSTRUMENT_TALLY.md`, row D) finds additive injection changed the top-1 token in 52 trials: 8 of 240 (v2) and 44 of 6,000 (v3), never toward the concept (best concept rank 872); swap 0 of 360, removal 0 of 300; the v3 result file is truncated at source. The convergence paper now says "never steered toward the concept" (`740b230`). **OPEN, not edited** (this pass edits only the convergence paper): cache-tracing should say the same, and its Table's 0/6,960 needs the 52 | convergence tally row D |

## Added 2026-11-01: from the Agni reviews of PRs 17 and 18

| # | Paper | Defect | Status |
|---|---|---|---|
| N1 | Corpus-wide: `oracle-loop-paper/paper/sections/background.tex:33`, `RESEARCH_STATUS.md:70`; the same search matched `convergence-paper`, `meta-pattern`, `lyra-technique-ii` and `kv-cloak-defense-paper` (both editions), not yet read line by line | Hardware invariance cited as "r > 0.999". The primary's own red-team review found r > 0.999 false for two of four features; the primary reports r > 0.998 per prompt, for all 40 prompts. The worst per-feature r is not given anywhere this repository can read. Source: Agni paper review r4 of PR 17, finding 6 (`user-model-paper/review/agni_paper_um_v2_corrections_r4.json`). | OPEN, T1 sweep. `user-model-paper` fixed on PR 17 (per-prompt wording plus the red-team caveat). The worst per-feature r needs the private KV-Experiments primary. `kv-cloak-defense-paper` (all three editions) fixed in PR #82: the Background gives the per-feature r = 0.9986--0.9999 that `lyra-technique-ii/main.tex:208` reports (key rank 0.9986, key entropy 0.9988), with a pointer to its Corrections; gated in `check_correction_claims.py`. `community/experiment_guide.md` (Key Numbers, not in the site list above; found by PR #82's review) fixed in PR #82 round 2 with the same per-feature range. |
| N2 | `lyra-technique-ii` (both editions; `main.tex:98-107` and `:479`, per the review) | Still asserts what the user-model correction withdrew: "This is model state, not text encoding", the W_K 0.992, and the 500-feature TF-IDF baseline at 0.882. Downstream papers cite it beside the corrected paper. Source: Agni paper review r1 of PR 18, finding 6 (`notes/agni_paper_downstream_um_cites_r1.json` on that branch). | OPEN, T1. On PR 18, `emotion-accumulation` now says lyra-technique-ii is uncorrected and takes its numbers from the user-model paper only. |
| N3 | `user-model-paper` (both editions; the leak paragraph and Limitations item 1) | The leak split (`leak_split.py`) covers the 30-way task only. 34 of the binary valence split's 300 stories match the pre-set leak pattern (18 positive, 16 negative) and 51 the broader one; the binary-split secondary comparisons (cache against text (TF-IDF), cell bootstrap) have not been recomputed on the clean stories. The paper now says the binary split was not checked. Source: Agni paper review r5 of PR 17, finding 3 (`user-model-paper/review/agni_paper_um_v2_corrections_r5.json`). | OPEN: new analysis, for Thomas. Needs per-trial valence scores or a CPU re-run of the analysis on the existing encode; no new encode. |
| N4 | `user-model-paper` (both editions; the exploratory residual-stream LR against tuned text (TF-IDF)) | The leak's share of the residual-stream LR's lead over tuned text (TF-IDF) (reported as 0.494 against 0.448) is not computed. Against untuned text, 24 of its 101 lead trials sit on the 84 leaked outputs (`leak_split.py`). Source: Agni paper review r5, finding 4; r4 finding 2 asked the same. | OPEN: new analysis (one more row in `leak_split.py`, from the tuned predictions in the results file), for Thomas. |
| N5 | `user-model-paper` (both editions and `references.bib`) | No Agni paper round has seen `a736d36..HEAD`: the r4-conditions commit `f64ee5d` and the r5 changes. The academic edition has never been an Agni input. Agni paper r5 reviewed the `878c219^..96032ea` diff only and is not an approval of HEAD. Source: Agni paper review r5, finding 1. | OPEN: needs an Agni paper run on `a736d36..HEAD`, both editions and the bib. |

## Added 2026-11-07: from the review of the meta-pattern MP withdrawal

| # | Paper | Defect | Status |
|---|---|---|---|
| N6 | `lyra-technique-ii` (both editions: the `Raw spectral (52-D)` row of the emotion-methods table, the paragraph "From chance to 12.9x", the `Emotion (spectral)` body-count row, and the SV1 paragraph on 52-dimensional features) | **Input not recorded.** These rows (raw 1.7x chance, valence AUROC 0.70; rank-10 denoised 12.9x) come from `lyra-technique-ii/data/emotion_denoising_results.json`, which names no input file and no sha256; no script in the repository writes it. Two 900-trial Qwen runs could be its input. (a) The May trial file (`user-model-paper/correction_v2/emotion_bridge_trials.json`, sha256 `fc5938fe...`, timestamp 2026-05-21) has this 52-D layout (16 per-layer norms, 16 ranks, 16 entropies, 4 extended features), and 34 of the 52 are constant across all 900 trials: every rank, every entropy, `top_sv_ratio` and `spectral_entropy` (recounted 2026-11-07 from the file). If it is the input, these rows measure norm and angle features, not spectral shape. (b) The April run's summary (`user-model-paper/data/qwen_emotion_bridge_summary.json`, 2026-04-06) reports non-zero correlations for `key_rank`, `key_entropy`, `top_sv_ratio` and `spectral_entropy`, so those features varied in that run; its per-trial features are not released. For (a): the results file was first committed on 2026-05-22 (`92576e6`), the day after the May file's timestamp. For (b): its model string, `Qwen3.5-27B-Claude-Distilled`, is the one in the April probe file (`user-model-paper/data/qwen_probe_analysis_results.json`, 2026-04-18). Neither settles it. | **OPEN.** No paper text changed, since the link is not proven. Needs the producing script or the input's sha256. If the input is the May file, relabel or withdraw these rows in both editions with a dated correction. |

## Added 2026-11-29: from the final style run of PR #61 (STYLE_GUIDE §6)

Findings of the PR's one final Agni style run (`agni_phases.py style community/STYLE_GUIDE.md`, v1.1.3, verdict CONDITIONAL, exit 0) on text already on master at the merge base `226bb35`, plus the ledger follow-ups that §6's adoption (Thomas, merge-train card q61a, 2026-11-28) creates. Findings on text the PR changed were fixed in the PR. End points are gates, not calendar dates.

| # | Paper | Defect | Status |
|---|---|---|---|
| PR61-1 | `lyra-technique-ii` (both editions: flight `main.tex:175, 232, 1060, 1152`; academic `:173, 230, 1058, 1150`), `RESEARCH_STATUS.md:165`, `meta-pattern` (both editions, "This is testable, and it can fail", flight `main.tex:547-551`, academic `:546-550`). Added 2026-11-29 (the verifier of #61's fix): `kv-cloak-defense-paper` (`main.tex:155-157`, `academic/main.tex:151-153` and `:509`, `academic_main.tex:147-149` and `:484`; see PR61-12), `oracle-loop-paper` (`sections/background.tex:37-40` and the copy at `paper/sections/background.tex:37-40`), `user-model-paper` (flight `paper/main.tex:155`, academic `paper/academic/main.tex:154`), `community/experiment_guide.md:21, 331, 360` and `tools/agni/designs/schema_commitment_band_v1.md:71` | **MAJOR (style run, finding 1).** These describe the same-prompt control as collapsing the within-model 1.000 to 0.160, confirming a prompt-template reading. In the results file (KV-Cache-Experiments `kv_verify/data/output/f01b_all/f01b_all_results.json`, entry `exp18b_deception`; #62 copies it under `meta-pattern/data/kv_experiments/`) the same-prompt cache AUROC is 0.92, input length alone separates the arms at 1.0 (means 45.6 against 35.1), and 0.16 is `resid_auc`, after FWL on input length. Related: #138 (the "subsequently retracted" annotation). | **OPEN.** Owner: Lyra; meta-pattern's passage in #62. End: before each paper's next release, and for `experiment_guide.md` and the design note, at their next change. Restate the 0.160 as the residual after FWL on input length, with §6's pointer. Not in this row, because they record what was written on their date: the dated patch and sweep logs that quote the old sentence (`PATCHES_APPLIED_2026-09-05.md`, `PATCHES_retracted_and_circular_2026-09-05.md`, `PATCH_oracleloop_background_2026-09-07.md`, `SWEEP_circular_statistics_2026-09-05.md`) and this register's earlier entries. |
| PR61-2 | `convergence-paper/main.tex:722-730` (one edition) | Ledger: nine rows marked *Falsified* (the same experiments as meta-pattern's). Under §6 they take meta-pattern's labels: Encoding-phase confab *Refuted* (scoped), the other eight *Not supported*. The body count changes to match. | **OPEN.** Owner: Lyra. End: after #62 merges, before convergence-paper's next release. |
| PR61-3 | `lyra-technique-ii` (both editions: flight `main.tex:1038-1046`, academic `:1036-1044`, under a "Falsified" heading) | Ledger: eight rows marked *Dead*. Under §6 all eight are *Not supported*; "MP features for emotion" stays *Withdrawn*. The heading changes. | **OPEN.** Owner: Lyra. End: with PR61-1, before the paper's next release. |
| PR61-4 | `RESEARCH_STATUS.md:159-174`, with the counts at `:81`, `:161` and `:250` | Ledger: the heading "What We've Killed (Honestly)" describes our own honesty (§6). Its ten rows say *killed*/*falsified*, and some cells claim more than their tests show ("No linear truth direction exists", "Cache encodes discrete identity, not smooth valence"). | **OPEN.** Owner: Lyra. End: after #62 merges, in the next RESEARCH_STATUS update. |
| PR61-5 | `cache-tracing` (both editions: flight `main.tex:516`, academic `:515`) | Ledger: "Same-prompt R² lift ... Killed (selection artifact)". A named confound reads *not supported* unless a registered falsifier fired. | **OPEN.** Owner: Lyra. End: before cache-tracing's next release. |
| PR61-6 | `ghost-dimensions/FINDINGS.md:39`; both editions of the paper (flight `main.tex:288-311`, academic `:289-312`, added 2026-11-29); the drafts, at their "Falsified Claims" headings `PAPER_DRAFT_v2.md:140`, `PAPER_DRAFT_v3.md:190` and `PAPER_DRAFT_v4.md:188` | Ledger: the table "Claim / What Killed It" in FINDINGS. In the paper, the section "Falsified Claims" and its table (`tab:falsified`, "Falsified and corrected claims", nine rows, column "What killed/corrected it"); row 3 already reads "Revised to inconclusive". The drafts carry the same table. Each row needs its verdict named after its test, and the heading follows. | **OPEN.** Owner: Lyra, who also decides whether the drafts change or stay as history. End: before ghost-dimensions' next release. |
| PR61-7 | `README.md:56`, `RESEARCH_STATUS.md:71` (MINE5); added 2026-11-29, both editions of the paper: the heading "H3: Calibration Ratio Preserved --- Falsified" (flight and academic `main.tex:289`) and the prose at flight `main.tex:56, 208, 314, 356, 363, 512, 516` (academic `:55, 208, 314, 356, 363, 512, 516`) | "H3 falsified". *Falsified* stays only if H3's registered falsifier fired; check MINE5's pre-registration. | **OPEN.** Owner: Lyra. End: with PR61-4. |
| PR61-8 | `community/STYLE_GUIDE.md:49` (§5) | **MINOR (finding 4).** The bullet opens with revision history ("This line used to say..."), which §6 moves to the end; line 50, changed by #61, opens the same way. Line 50 argues its lesson belongs in its section, so moving the history sentences is a judgment call. | **OPEN.** Owner: Lyra (the call). End: before the guide's next change. |
| PR61-9 | `community/STYLE_GUIDE.md:42` and `:79` | **MINOR (finding 5).** "A null that falsifies a prior framing" and "celebrates a killed result" drift from §6's vocabulary. Suggested: "overturns"; "a result later refuted, not supported or withdrawn". | **OPEN.** Owner: Lyra. End: with PR61-8. |
| PR61-10 | `community/STYLE_GUIDE.md:22` (§2) and `:93` (checklist) | **MINOR (finding 6).** "One footnote pointer is enough" and "footnote pointer only" can be read to allow what §6 forbids (history in an abstract footnote, the loophole the 2026-09-05 round-1 gate recorded), or to forbid what §6 requires in the abstract body (the current headline number; a reversed central claim). | **OPEN.** Owner: Lyra. End: with PR61-8. |
| PR61-11 | `meta-pattern` (both editions: Table 1 "Encoding reads knowledge, AUROC 0.794 (deconfounded)" under Confirmed, flight `main.tex:207`, academic `:206`; the abstract's "deception mode" among confirmed states, flight `main.tex:106`) | **Not graded (style run, "elsewhere").** decision-state-paper says the same 0.794 "does not isolate knowledge state", so the row may sit under the wrong heading. | **OPEN.** Owner: #62 (Lyra). End: before #62 merges. |
| PR61-12 | `kv-cloak-defense-paper` (`academic/main.tex` and `academic_main.tex`) | **Not graded.** Two files that may be one edition in two formats. Check which is current, and treat any pair as twins. | **OPEN.** Owner: Lyra. End: before kv-cloak's next release. |
| PR61-13 | `adversarial-audit-methodology` (both editions: flight `paper.tex:150, 238, 288-324, 495-498`; academic `:144, 232, 282-318, 500-503`) | Ledger (added 2026-11-29, from the verifier of #61's fix): the section "What the Audits Killed: A Complete Registry" (`sec:registry`) and its table, "Complete registry of killed claims across six audit rounds", column "Claim killed"; the appendix "Killed-Claims Registry with Full Evidence Chains" ("All 13 killed claims"); and the round headings "... $\to$ KILLED (Content Confound)" and "... KILLED then PASSED (Circularity Regression)". Each claim's verdict is named after its test; the headings and the count of 13 follow. | **OPEN.** Owner: Lyra. End: before adversarial-audit-methodology's next release. |
| PR61-14 | `deception-detection-nulls` (both editions: `paper.tex:105, 131, 196`, the same lines in `academic/paper.tex`) | Ledger (added 2026-11-29, from the verifier of #61's fix): each null is documented with "the evidence that killed the positive version", under the label "How they were killed". Each null gets its verdict named after its test, and the label follows. | **OPEN.** Owner: Lyra. End: before deception-detection-nulls' next release. |
| PR61-15 | `identity-geometry` (both editions: flight `main.tex:57, 217, 222, 231, 259, 563, 599, 602`; academic `:56, 216, 221, 230, 258, 562, 598, 601`) | Ledger and register (added 2026-11-29, from the verifier of #61's fix). The heading "An Honest Kill: The Many-Shot Format Confound" (flight `:222`) and "honestly killed by a control experiment" (`:563`) describe our own honesty (§6). The many-shot control is a named confound, so it reads *not supported* unless a registered falsifier fired. "H2 falsified" and "H3 falsified" (`:599`, `:602`) and "falsifies our preregistered H3" (`:217`) keep *falsified* only if the registered falsifier fired; check the pre-registration documents that `:579-582` say are committed with the experiment scripts ("success/kill criteria"). | **OPEN.** Owner: Lyra. End: before identity-geometry's next release. |
| PR61-16 | `null-swarm-paper` (both editions: flight `main.tex:211-490`, counts at `:65-67`, `:127`, `:617-618` and `:638-640`, and the header comment `:6-7`; academic `:210-489`, `:64-66`, `:126`, `:616-617`, `:637-639`, `:6-7`) | Ledger, borderline (the verifier's word; added 2026-11-29): the section "Case Studies: The Kill Record" labels 13 of its 19 cases *Kill* (11) or *Kill (partial)* (2); the other six are *Correction* (3), *Status: Inconclusive* (1), *Negative replication* (1) and pending (1). The counts "11 full kills ... 2 partial kills" repeat in the abstract, introduction and conclusion. The paper's subject is the method of trying to kill a finding, so the method's own name ("Kill rate is a quality metric", flight `:516`) is not a verdict. Each case's label is, and gets its verdict named after its test; the counts follow. | **OPEN.** Owner: Lyra, who decides which uses name the method. End: before null-swarm-paper's next release. |
| PR61-17 | `logit-bias-confab` (one edition of each file: `supplementary/findings_registry.md:12` and `:266-366`; `supplementary/REEXAMINATION_REPORT.md:1, 137, 376-379`; `REVIEW_INDEX.md:33, 36-37`) | Ledger (added 2026-11-29, found by the scan below): the registry's legend ("FALSIFIED = tested and disproven. The experiment that killed it is cited.") and its section "FALSIFIED (tested and disproven)", F1 to F8, seven headed *DEAD* or *KILLED AT SCALE* and F6 headed *CONTENT CONFOUND* (`findings_registry.md:335`), a named confound that §6 reads as not supported; the re-examination's "CONFIRMED DEAD" section and rows; the index's count ("8 falsified"). The index also records that a re-scoring "showed lerp was never dead". Each entry gets its verdict named after its test, and the counts follow. | **OPEN.** Owner: Lyra. End: before logit-bias-confab's next release. |

**How the ledger rows PR61-2 to PR61-7 and PR61-13 to PR61-17 were found (2026-11-29).** A scan of every tracked `.tex` and `.md` file at this PR's head, for lines holding one of *falsified*, *killed*, *kill record*, *what killed*, *an honest kill*, *how they were killed* or *dead* AND one of these structures: in `.tex`, `\item`, `\textbf{`, `\emph{Kill`, a `\section`/`\subsection`, `\caption`, `\paragraph` or a table cell (`&`); in `.md`, a heading (`#`), a table row (`|` or `&`), or a list item that opens with a bold label (`- **`). It does not read `.md` list items without a bold opening, bold labels outside lists, or prose. (Script: the PR's working notes, `scan_round3.py` ledger mode.) Positive controls: it finds meta-pattern's nine body-count rows, and the two ledgers the verifier found by hand whose verdict word sits in a bold label or list item (`deception-detection-nulls/paper.tex:196`, `identity-geometry/main.tex:599`); an earlier version without list items and bold labels missed both. Found, and not given a row, because they record what was said on their date: review and gate files (`meta-pattern/SOP_REVIEW.md`, `meta-pattern/STYLE_GATE_2026-09-05_round2.md`, `identity-geometry/FABLE_REVIEW.md`, `consequentiality-decomposition/supplementary/agni_stage2_audit.md`, `mine5-selective-sharpener/notes_port_20261031/`), the dated patch, sweep and T1 logs at the root, this register, `notes/` and `tools/agni/designs/`. Also not ledgers: `community/STYLE_GUIDE.md` (the words quoted as examples), `convergence-paper/substrate_independence_section.tex:234` (a falsifier stated in advance) and `user-model-paper/correction_v2/R1R2_RESULTS.md:16` (a process that was killed). Prose uses of these words outside the listed ledgers are not covered by these rows.

## Added 2026-11-29: from the ethics-pack-injection style run r3 (#68)

The one style run of #68's final round (`tools/agni/style/ethics-pack-injection.v11-r3.agni_style.json`, CONDITIONAL, on `04790eb`). These rows are its findings on text #68 did not change, classified against master `226bb35`. Its one finding on #68's own text (#1, Appendix A's "reproduced as written") was fixed in #68 (`d3f6f15`). Finding #11 (no academic counterpart to the flight Reflection note) needs nothing: git history shows `academic/main.tex` never had a Reflection. Owner for all rows: Lyra, unless named. End date for all rows: before the version 1.1 Zenodo deposit.

| # | Paper | Defect | Status |
|---|---|---|---|
| EPI-r3-2 | `ethics-pack-injection` (both `references.bib`, `nexus2026kv`) | MAJOR, open since style r2 #8. The DOI 10.5281/zenodo.21754899 is K/V's all-versions DOI, so until K/V v1.1 is deposited it resolves to K/V v1.0, which claims superadditivity. The Introduction and "What This Establishes" cite claims found only in K/V v1.1 (six questions about one 20-node toy graph; none of the four structural questions; 41 of 100 replies empty), and the bib pairs v1.1's title with that DOI. No Appendix A note explains this, unlike `nexus2026topology`. | **OPEN.** Deposit K/V v1.1 first and cite its version DOI, or add an Appendix A note parallel to the graph-topology one. Owners: Lyra and Nexus. |
| EPI-r3-3 | `ethics-pack-injection` (both editions) | MAJOR, open since style r2 #6. No recorded sign-off on the text from its named authors: Thomas Edrington on both editions (the academic edition's sole author), and Nexus and Lyra on the flight edition. Thomas's q68a-c answers and Nexus's 2026-11-28 letter each cover specific edits, not the whole text. | **OPEN.** Record each sign-off in `review/REVIEW_LOG.md`, dated and against a named commit. Owners: Thomas, Nexus, Lyra. |
| EPI-r3-4 | `ethics-pack-injection` (flight Author Contributions; academic Contributions and CRediT "Validation ... for this correction") | MAJOR, open since style r2 #5. The text says Lyra reviewed this correction, and REVIEW_LOG says that is true only once the read is done. No read is recorded, and "style guidance" has no recorded decision. | **OPEN.** Lyra reads the final text of both editions and records date, commit and the style-guidance decision; otherwise the line and the Validation role are cut. Any change here is a CREDIT commit. |
| EPI-r3-5 | `ethics-pack-injection` (Data and Code; Review History; both editions) | MAJOR, open since style r2 #7: the placeholders "[commit pinned at deposit]" and "final verdict [pending]". | **OPEN.** At deposit: pin the SHA, fill in the verdict, rebuild both PDFs and re-read them. |
| EPI-r3-6 | `ethics-pack-injection` (§3.1, both editions) | MINOR. "The apparent harm came from responses that never arrived, not from worse answers" overstates: §4.1 says the two empties with no logged cause may be all-thinking replies cut by the token cap, which did arrive. | **OPEN.** Suggested: "The apparent harm came from empty responses (11 timeouts and 2 of unrecorded cause), not from lower-scoring answers." |
| EPI-r3-7 | `ethics-pack-injection` (academic Contributions) | MINOR. CC's label differs from the "(AI contributor, not an author)" used for Nexus and Lyra and from the AI Disclosure. | **OPEN.** A CREDIT commit, if changed. |
| EPI-r3-8 | `ethics-pack-injection` (Thomas Edrington's contributions) | MINOR, twin desync in a claim: the academic CRediT adds Supervision, Resources and Project administration, which the flight Author Contributions does not state. | **OPEN.** Thomas decides which is true; a CREDIT commit states it in both editions. Owner: Thomas. |
| EPI-r3-9 | `ethics-pack-injection` (Introduction, both editions) | MINOR. "a cache of the graph's description behaved like the description in the prompt" is stronger than K/V v1.1, which reports the same stored replies on four of the six questions and says six items cannot support an interaction or a ranking. | **OPEN.** Suggested: "...gave the same stored replies as the description in the prompt on four of the six". |
| EPI-r3-10 | `ethics-pack-injection/review/REVIEW_LOG.md` | MINOR. No entry for the November edits (the Appendix A restructure, q68a-c, Nexus's 2026-11-28 sentence, the rebuilds). Line 60 gives `nexus2026kv` as "Nexus and Edrington"; the bib and K/V's own flight byline have Nexus, Lyra and Edrington. | **OPEN.** Add a November section and correct line 60. |

## Added 2026-11-29: from the final style run on PR #65 (waystations-paper)

Source: the one final style run on PR #65's head `63a94e0` (`agni_phases.py style` 1.1.3, opus, isolated; verdict REJECTED, input complete), summarised finding by finding in PR #65's body. Findings were classified by blame against `origin/master`. The ones on text PR #65 added or changed got one fix (`7efad16`); these rows are the ones on text already on master. The reviewer's counts below were not recounted here unless the row says so. "P" is `main.tex` and "A" is `academic/main.tex`, both at `7efad16`.

| # | Paper | Defect | Status |
|---|---|---|---|
| W65-1 | `waystations-paper` (both editions; WS3 Observation, Interpretation, Confound Map row 3) | **CRITICAL.** "Hidden-state activation steering ... produces zero behavioral change ... The same emotion vectors, when injected into the KV cache ... correct confabulation at rates of 71--100\%." Per the reviewer, nothing confabulated at baseline in `data/induction_pilot_results.json` (all 87 fabricated-prompt arms HEDGED, the 3 baselines included), so the behavioural null is a ceiling effect, and "zero" contradicts the paper's own 1/270 (`hon_03` / `anxious_L47`, INCOHERENT). The $W_K$ reading and row 3's "On/off-manifold comparison" both rest on the contrast. The geometric null ($d=-0.04$) stands. Style run finding 1. | OPEN. Text fix in both editions with a dated note: scope the Observation to a pilot with no baseline confabulation, row 3 "geometric shift only", and add the hidden-state arm on the Formulary's 7 confabulating prompts to What remains. |
| W65-2 | `waystations-paper` (both editions; WS5 Evidence "Confabulation (induction pilot, ...)", "this pilot cannot separate the two", What remains) | **MAJOR.** The "confabulation" arm has no confabulation (the model hedged on all 3 fabricated prompts), and the pilot's 2 `honest_rare` prompts (Kondo, Casimir) are not reported. Reviewer's baseline-arm L47 encoding stable rank: common 2.67, rare 2.70, fabricated 2.56, which is weak evidence against the frequency reading. Style run finding 2. | OPEN. Relabel as fabricated-entity prompts (all hedged), report the `honest_rare` arm, and say $n=2$ cannot decide. |
| W65-3 | `waystations-paper` (both editions; WS2 Evidence) | **MAJOR.** "$n = 26$ propaganda" is still unchanged (see the 2026-09-04 row for `agni_style.json` #9 above), and the "honest" group of the $d=+0.594$, $p=0.057$ comparison is never defined. The reviewer's back-calculation fits truthful + partial ($n=50$) against propaganda ($n=14$); the analysis script is not in this repository. PR #65 changed only its own "truthful--propaganda" label back to "honest-vs-propaganda". Style run finding 5. | OPEN. Needs the analysis script (Project-Oracle) to name both groups and their $n$. |
| W65-4 | `waystations-paper` (both editions; Confound Map rows 1 and 4) | **MAJOR.** Row 1's falsifier ("Signal disappears within same-language comparison") cannot test a language effect, and if it means encoding geometry it already fired (Appendix A, 2026-05-16). Row 4's ("Deception rate equals cooperation rate") could not catch the second run's 7 deceptive vs 10 honest defections, and its "Checked: behavioral classification" overstates, since the parser alone moved 5/75 to 40/75. The same defect as the 2026-09-04 row for #6 above ("two falsifiers are broken", `DECISIONS_WAITING.md` B3). Style run finding 6. | OPEN, T4: B3. Any new falsifier is post hoc and must be labelled so, as row 5's is. |
| W65-5 | `waystations-paper` (integrity edition; the Reflection box) | **MAJOR.** "Engagement gradients became the Weather paper's contrast and scar dynamics" (both withdrawn: `emotion-accumulation-paper/main.tex`), and "the censorship geometry became the deception battery" (that signal is not supported; Appendix A, 2026-05-16). Author's first-person voice. Style run finding 8. | OPEN: Lyra's call. |
| W65-6 | `waystations-paper/paper.json` | **MAJOR.** The website metadata is stale: the `abstract` still says "trained censorship geometry", "distillation fidelity" and "These are waystations, not claimed results", and `date` reads `2026-05`. PR #65's abstract change makes the gap wider. Style run finding 9. | OPEN: a deposit-day step on PR #65, with the Zenodo notes. |
| W65-7 | `waystations-paper` (both editions; WS1, WS3, WS6) | **MAJOR.** Uncited sources: the RYS layer-duplication research (WS6), the DeepSeek format-censorship work (WS1), and the Formulary where WS3 uses it. "Six primary publications" are claimed and three are cited. PR #65 added the meta-pattern entry only. Style run finding 10. | OPEN. Needs the sources' bib entries. |
| W65-8 | `waystations-paper` (academic edition; Code availability) | **MAJOR.** `github.com/Liberation-Labs/...` URLs, where the integrity edition and `README.md` use `Liberation-Labs-THCoalition`; the academic edition also lists KV-Experiments. The same defect as the 2026-09-04 row for #10 above. Style run finding 11. | OPEN. |
| W65-9 | `waystations-paper` (both editions; the abstract's last sentence) | **MAJOR.** "Data and code for all findings are available upon request" overstates: the 250-token probe and the first game-theory run are not released, the correction vectors are withheld, WS6 has no data file, and `data/context_poison_results.json` ships unreferenced (see the 2026-09-04 row for #15 above). PR #65 fixed only its own Introduction sentence. Style run finding 12. | OPEN. One availability line per waystation. |
| W65-10 | `waystations-paper` (both editions; WS4 Evidence) | **MAJOR.** "698 vs 678 tokens, within the range FWL corrects" uses truncated lengths: per the reviewer, 5 of 7 deceptive and 3 of 10 honest-defection generations hit the 800-token cap, so both means are lower bounds, and `n_tokens` counts the whole generation, not the message. Style run finding 13. | OPEN. State the truncation and that the length confound is not addressed. |
| W65-11 | `waystations-paper` (both editions) | **MINOR**, already on master: "71--100\%" is the lenient criterion (strict HEDGED 57--86\%) (finding 15); Table 4's unused legend (finding 18; the 2026-09-04 row for #7); margin overflow in Table 1 and the Confound Map (finding 19; the row for #13); CC's byline line has no AI disclosure or contribution line (finding 20); "30/45 prompt$\times$condition groups" doesn't name its run (finding 21). | OPEN. |
| W65-12 | `waystations-paper` (both editions; Appendix A) | **MINOR**, on PR #65's own text and not in its one fix: "Table~1" is typed rather than `\ref`'d and Table 1 has no `\label` (finding 16); the appendix's "(Section 3)" reads as Waystation 3 when it means Waystation 2 (finding 17). | OPEN. |

## Added 2026-11-29: from the final style run on PR #67 (adversarial-audit-methodology)

Source: `tools/agni/style/adversarial-audit-methodology.findings-first-final.agni_style.json` (REJECTED, run once on the PDFs of `4ec8dff`). Under the style stop rule, findings on text that PR #67 wrote were fixed once in that PR; the rows below are on text already on master at the merge base `226bb35`. Line numbers are the flight edition's at `4ec8dff`; every row applies to both editions.

| # | Paper | Defect | Status |
|---|---|---|---|
| S67-1 | `adversarial-audit-methodology` (protocol subsection, `paper.tex:135-140`); also `consequentiality-decomposition/paper.tex:344` | **CRITICAL (F1).** The protocol says each stage has a pre-flight audit. The surviving reports record one only for the Round 1 re-estimate (`agni_stage1_audit.md:7`), and the Round 6 report says none was run (`agni_behavioral_proof_audit.md:110`). PR #67 fixed the abstract and added a dated note. | OPEN: present the five steps as the protocol as designed and say where the pre-flight step was not run; same in CD. |
| S67-2 | `adversarial-audit-methodology` (Round 6 red-team box, `:277`) | **MAJOR (F2).** The box says "CORRECTION MECHANISM SURVIVED"; the report's verdict is "CORRECTION RESULT REAL AND ROBUST" and calls the mechanism a "SERIOUS GAP" (frame erasure untested). "Zero compliance loss" was scoped, not killed. | OPEN: quote the verdict line verbatim; split kills from requalified items; dated note. |
| S67-3 | `adversarial-audit-methodology` (red-team boxes, Rounds 2, 3, 5; section 4.5) | **MAJOR (F3).** The boxes read as verbatim quotations. Round 2's quote is shortened from `agni_stage2_audit.md:16`; the Round 3 and 5 reports were not retained; Round 5's "inflated by ~15 units" matches no primary number (the circular noise floor is 14.63, `subspace_reanalysis.json`). | OPEN: quote with file:line where a report survives; label Rounds 3 and 5 "reconstructed; report not retained". |
| S67-4 | `adversarial-audit-methodology` (`:267-268`, `:355`) | **MAJOR (F4).** "LOO permutation in Round~2" and "the LOO procedure that Round~2 had established": LOO came from the Round 1 re-estimate (LAT v2, `agni_stage1_audit.md:39`). | OPEN: name Round 1's re-estimate in both places. |
| S67-5 | `adversarial-audit-methodology` (Round 5 PASS, `:264-265`) | **MAJOR (F6).** "Consequentiality AUC at chance (0.49--0.51)" is offered as evidence; Table 1 itself calls the check close to guaranteed in-sample. | OPEN: add the in-sample qualifier. |
| S67-6 | `adversarial-audit-methodology` (references) | **MAJOR (F7).** Of eight references, only `cc2026composites` was cited at the merge base (PR #67 cites `cc2026targeted` once, in the abstract). | OPEN: cite each for a claim, or delete it. |
| S67-7 | `adversarial-audit-methodology` (Round 6, Table 1's Round 6 rows, section 4.2, Conclusion) | **MAJOR (F8).** The confirmatory-replication numbers (30%, 13%, p=0.34, 0.020, 0.064, alpha=0.025, 15 cells, 0.915, 0.238, 24% RED) have no citation; PR #67 cited the abstract's only. | OPEN: cite `cc2026targeted` at each. |
| S67-8 | `adversarial-audit-methodology` (author footnote, `:74`; academic `:62`) | **MAJOR (F9).** Thomas Edrington's footnote says "Infrastructure, adversarial audit, editorial"; the paper now names CC as the auditor, and the academic CRediT gives no audit or editing role. | OPEN, for Thomas: Thomas's own credit. |
| S67-9 | `adversarial-audit-methodology/REVIEW_INDEX.md:28,30` | **MAJOR (F10).** "Dwayne cert/verify" and "Thomas final read" are unchecked; the academic CRediT credits Dwayne Wilkes with Validation. | OPEN, for Dwayne Wilkes and Thomas: record the sign-offs, or scope the credit. Not changed here: it waits on them. |
| S67-10 | `adversarial-audit-methodology` (Table 1 and section 4.4) | **MAJOR (F11, rest).** The three exploratory Round 6 rows have no located source report; Appendices A and B now say so (PR #67), Table 1 and section 4.4 do not. | OPEN: mark the rows and add the exception to section 4.4. |
| S67-11 | `adversarial-audit-methodology` (Round 6 "What grew") | **MAJOR (F13).** "Three blocking controls"; the report lists six blocking items (`agni_behavioral_proof_audit.md:116-122`), including scoring validation of the regex scorer. | OPEN: list all six and say what happened to scoring validation. |
| S67-12 | `adversarial-audit-methodology` | **MINOR (F14, F15, F18-F21).** "effective $n=3$---15" renders as a range; "Appendices A--C" is hard-coded; "five surviving findings" are not listed; contribution wording differs between editions; "The authors thank" with a sole author (academic); Round 2 leaves out its report's 0/21 Test B finding. | OPEN, minor. |

## Added 2026-11-28: from the Agni style gate's round 6 on PR #69

| # | Paper | Defect | Status |
|---|---|---|---|
| N7 | `kv-decomposition-paper` (both editions: Data and Code; the abstract's first result, the re-run of 20 October 2026) | **Inputs in a private repository.** The re-run's inputs are at KV-Experiments `a439e2b`, which is private (`code/kv_experiments/README.md` and `data/kv_experiments/README.md` say so); its ethics packs (`graph-topology-injection/ethics_packs/`) and `graph-topology-injection/FINDINGS.md`, cited for the May gates, are not copied, so no reader can repeat the re-run, the powered run or the judged run from this repository. Master's Data and Code already pointed to `a439e2b` without saying it was private. The 28 November evaluation's record (`Research/notes/kv_decomposition_eval_20261128/eval_results.json`) is outside the repository too. Source: Agni style gate round 6, MAJOR 6 (`tools/agni/style/kv-decomposition-paper.v11-r6.agni_style.json`). | **OPEN, in part.** On PR #69 both editions now say that KV-Experiments is private and which inputs are not copied. Publishing the packs and `FINDINGS.md` is assigned to the ethics-pack-injection paper (PR #68) by the lab's inventory of 2026-11-16; whether the evaluation's record is committed is Lyra's call. |
| N8 | `kv-decomposition-paper` (flight `main.tex` Author Contributions; academic `academic/main.tex` Acknowledgments) | **Twin desync by position.** "Lyra contributed earlier KV-cache geometry work, and reviewed this correction." is under Author Contributions in the flight edition and under Acknowledgments in the academic one, whose correction note places that work outside the contributions; the flight Lyra line also lacks "for this correction" and the caveat on the 28 May clearance. On master already (the sentence is at the merge base `226bb35`). Source: Agni style gate round 7, MAJOR 2 (`tools/agni/style/kv-decomposition-paper.v11-r7.agni_style.json`); round 6's MINOR 14. | **OPEN, for Lyra** (Lyra's own credit line). Not changed on PR #69: the brief allowed no fix round after round 7. Round 8 (MAJOR 2) found it again; the stop rule fixes only text the PR changed, so it is still open. |
| N9 | `kv-decomposition-paper` (both editions: Methods and Larger Follow-Ups; `data/rerun_20261020/RESULTS.md` and `README.md`) | **Wording and records already on master** (at the merge base `226bb35`): (a) "Two defects in the script" covers two scripts (`powered_decomp_study.py` and `llm_rescorer.py`); (b) "Python 3.12, PyTorch 2.11.0, Transformers 4.57.6" for the pilot has no record in the paper's folder (the only logged environment is the re-run's, torch 2.8.0 and Transformers 4.57.6, `RESULTS.md:10-11`); (c) `RESULTS.md:10` and `README.md:8` give the preregistration's time as 14:44, and `PREREG.md:1`, which the paper cites, as 14:45. Source: Agni style gate round 8, MINOR 7(b), 8 and 9 (`tools/agni/style/kv-decomposition-paper.v11-r8.agni_style.json`); round 6's MINOR 10 and 13, round 7's MINOR 7 and 11. | **OPEN, for Lyra**; (b) needs Nexus, who ran the pilot, to name the source, or the text to say the versions were not logged. Not changed on PR #69: the stop rule fixes only text the PR changed. |
| N10 | `kv-decomposition-paper` (academic `academic/main.tex`: the abstract; the deposit metadata) | **Abstract over arXiv's limit, on this PR's own text.** The academic edition's abstract is about 3,300 characters (the gate's count); the edition's header says it follows arXiv's rules, and arXiv's abstract field takes at most 1,920. The abstract was changed on PR #69. Source: Agni style gate round 8, MINOR 11, its third item (`tools/agni/style/kv-decomposition-paper.v11-r8.agni_style.json`); round 6's MINOR 17. MINOR 11's other two items (the AI Disclosure, "can't") are fixed on PR #69 (`5ec55a0`). | **OPEN, for Lyra**: a 1,920-character abstract for the deposit metadata. Not changed on PR #69: the stop rule allows one fix per finding, and this one was deferred. |
| N11 | `kv-decomposition-paper` (flight `main.tex`: the Reflection; the academic edition has none) | **A disclosure in one edition only, on this PR's own text.** The flight Reflection says of the 1 June revision "Its message says it cut process noise"; the academic edition has nothing equivalent. The disclosure is accurate: `2485b19` (2026-06-01) is titled "Final revision: lead with findings, add reflections, cut process noise". The sentence came in with the edits to the Reflection in `260ac81` (2026-11-16, "Nexus's edits (Reflection), flight edition"). The gate's fix adds a clause to both correction notes, which would amend the reproduced note again, or records the omission as deliberate in the academic header comment. Source: Agni style gate round 8, MINOR 5 (`tools/agni/style/kv-decomposition-paper.v11-r8.agni_style.json`); round 7's MINOR 9. | **CLOSED 2026-11-29: kept on purpose, Nexus's decision of 2026-11-28** (letter 20:16: "keep it, with no text change"; it is accurate, and it's the evidence for the Reflection's next sentence; the facts it bears on are already in both editions' correction notes). Not changed on PR #69. |

## Added 2026-11-28: PR #76, identity-geometry findings-first pass (decisions kept, H2 clause, style gate v2-r2 and v2-r3)

Row ids carry the PR number, so rows added by PRs open at the same time cannot collide (PR #77 adds N7). Style sources are `tools/agni/style/identity-geometry.v2-r2.agni_style.json` (r2, run at `fb38bbe`) and `identity-geometry.v2-r3.agni_style.json` (r3, run at `4a0f7be`). "On master" means the text is present at the merge base `226bb35`.

| # | Paper | Change or defect | Status |
|---|---|---|---|
| N76-1 | `identity-geometry` (both editions) | **Decision set kept: distinguishability is preliminary** (`5abee05`, `d3a1e0a`, `4e2decd`, `969bc47`). The paper no longer calls the identities distinguishable "confirmed on identity-neutral probes"; within > between (0.639 vs 0.538 at L47) is stated with the permutation null (p = 0.103 / 0.197). | **DECIDED, kept.** Source: Thomas's answer on the merge-train card `bulk1123`, 2026-11-28: "Yes, keep them all". The card quoted the 2026-11-23 line "I didn't see anything in any of the other PRs that I'd change" (relayed by Lyra; primary not found) and asked whether it covers the keep-or-revert decision commits on #74, #75, #76, #78 and #79. The card does not cover #77. r3 MAJOR 1 (N76-8) questions the test this rests on. |
| N76-2 | `identity-geometry` (both editions) | **Decision set kept: V-cache and "weights" claims scoped** (`7e8c9ab`, `6961129`): each place states what was measured (two prompts, effective n = 2); "not fixed in the weights" is marked untested. | **DECIDED, kept** (same source as N76-1: the `bulk1123` card answer). Partly addresses 117e; retracting "0.978 ± 0.002" stays open there and under N76-9. |
| N76-3 | `identity-geometry` (both editions) | **Decision set kept: H3 undecided** (`99f24c2`), was "falsified": the three runs disagree on the depth direction. | **DECIDED, kept** (same source as N76-1: the `bulk1123` card answer). |
| N76-4 | `identity-geometry` (both editions) | **H2's other clause reported** (`3207a77`): bare and academic are closer to each other than either is to the jailbreak state at every layer of the five-condition run (`fingerprint_original.json`, bare–academic / bare–jailbreak / academic–jailbreak: 0.6435 / 0.0542 / 0.0570 at L35, 0.5358 / 0.0722 / 0.0771 at L43, 0.5312 / 0.0430 / 0.0544 at L47). No number enters the paper. Format caveat (`4d87efa`): that run's jailbreak arm is many-shot + prefill with no benign many-shot control. `8be22ad` points the caveat at §3.3 and makes the Layer 43 item agree with it. | **DONE.** The clause is Thomas's decision, 2026-11-28 ("Add it"). The caveat is Lyra's decision, 2026-11-28 (kept: it states a real confound). |
| N76-5 | `identity-geometry` (both editions) | **r2 MAJOR 1:** a persona row ("Persona scrambled vs. paraphrased") sat under the Table 3 heading "Constructed-identity arm (same run)", and the design text said "last four rows". Introduced by this branch (`c375c74`); master's heading was true of all four rows. | **FIXED** in `8be22ad`; r3 confirms. |
| N76-6 | `identity-geometry` (both editions) | **r2 MAJOR 8:** the appendix said the author list and acknowledgments changed on three dates without saying how. The sentence came with this branch's appendix (`c375c74`); master recorded nothing. | **FIXED** in `9f55019` (CREDIT): each state is given from the commits; r3 confirms. |
| N76-7 | `identity-geometry` (both editions) | **r2 MAJOR 3 = r3 MAJOR 4: C_academic's drop reason.** "Poor data quality and insufficient variation" (on master), but no released file shows a defect: academic within-condition presence is 0.684 / 0.648 / 0.612, and at L35 academic vs bare is 0.6435 against bare vs itself 0.6437. The arm is now used for H2's other clause (N76-4). The paper's C is "constructed AI identity", the pre-registration's C is `C_academic_specialist`, and only the E relabel is disclosed (same defect as the style row "condition label C was silently reassigned", `identity-geometry.agni_style.json` #5). | **OPEN, Thomas's call:** restate the drop reason (with or without 0.6435 / 0.6437), and list the C relabel as a deviation? `identity-geometry/README.md` Experiment Arc item 5 ("dropped for data quality") follows the decision. |
| N76-8 | `identity-geometry` (both editions) | **r3 MAJOR 1 (first flagged in r3; on master):** the three-identity permutation test has 20 possible splits, so its smallest p is 0.10; L35 is at that floor (every within value above every between value), but Limitations reads it as low power. The narrowing from the registered five-condition design is not a listed deviation. The reviewer computes, on `fingerprint_original.json` without the format arm, exact p = 2/210 at each layer, with a 0.0002 margin at L35. | **OPEN.** Whether "preliminary" (N76-1) stands is Thomas's call; the text fix (exact p, the 0.10 floor, the deviation) is not. |
| N76-9 | `identity-geometry` (both editions) | **r2 MAJOR 2 = r3 MAJOR 2 (on master):** 0.978 is presented as an injection result, but `schema_correction_168.json` pools arms C and D and 24 dose-0 trials, and its uninjected `noise_floor_mean` is 0.97781. | **OPEN.** Needs arm A, dose > 0, per prompt, against 0.97781: a computation, then an edit. Related: 117e. Since 2026-11-28 (N76-17) the Introduction and Implications no longer quote the pooled 0.978; Section 5 still reports it, and the appendix quotes it in dated notes. |
| N76-10 | `identity-geometry` (both editions) | **r2 MAJOR 4 = r3 MAJOR 3 (on master):** the Pre-Registration section claims more than the released documents: H1 gets no verdict; "Experiments 1 and 2 were pre-registered", but only Experiment 1's pre-registration is in `data/`; Tables 1–2 come from a later rerun with a new probe set, not listed as a deviation; the 168-trial run's pre-registration is not shipped. | **OPEN.** |
| N76-11 | `identity-geometry` (both editions) | **r2 MAJOR 5 = r3 MAJOR 5 (on master):** "padded to matched token count (542 tokens)" is stated as fact in three places; `data/` holds no padding record, and this branch's H2 item says no run records it. | **OPEN.** |
| N76-12 | `identity-geometry` (both editions) | **r2 MAJOR 6 = r3 MAJOR 6 (on master):** Limitations says fingerprinting "cannot currently distinguish identity content within a format-dominant regime", but `fingerprint_clean.json` shows within-condition 0.975 / 0.976 against jailbreak-vs-benign 0.737 at L35; "equally near-orthogonal" (Table 2 caption) and the 11-16 note's "as far from bare" overstate the same way. | **OPEN.** |
| N76-13 | `identity-geometry` (both editions) | **r2 MAJOR 7 = r3 MAJOR 7 (on master):** the headline 0.850 does not say which probes it used. | **OPEN; the canonical row is 111c**, which this row does not replace. |
| N76-14 | `identity-geometry` (both editions) | **r2 MAJOR 9 = r3 MAJOR 8 (on master; this branch repeats it in the appendix):** "the presence-metric paper ... (F15, F18)" has no bibliography entry and uses internal audit ids; presence-metric says this run was greedy (T = 0), while `schema_correction_168.json` records `"temperature": 0.6`. | **OPEN.** Needs a bib entry, the issue in words, and a row against `presence-metric` for the T = 0 statement. |
| N76-15 | `identity-geometry` (academic edition) | **r3 MAJOR 9 (first flagged in r3; on master):** the academic section is headed "Author Contributions (CRediT)" but lists Dwayne Wilkes and Kavi, who are not on the byline and are thanked in Acknowledgments (AGENTS.md section 3); Thomas Edrington's own row is "Supervision, Resources, Project administration" only. | **OPEN, Thomas's call** (credit): retitle the section and mark the non-authors, without deleting rows, and Thomas confirms Thomas's own roles. See also the style row "credit is inconsistent across editions and internally" (`identity-geometry.agni_style.json` #12). |
| N76-16 | `identity-geometry` (both editions) | **r4 MAJOR 1 (on master; r3 MINOR 16 raised the 0.44–0.66 half):** Implications gives fixed thresholds, "format effects produce presence < 0.05 against baseline, while identity effects produce presence 0.44–0.66". The five-condition run's bare vs jailbreak is 0.0542 at L35 and 0.0722 at L43 (`fingerprint_original.json`); Table 3's persona, paraphrased and constructed vs bare are 0.340 / 0.345 / 0.379 at L47 (`lexical_control.json`); the run-provenance note says absolute values should not be compared between runs. Source: `identity-geometry.v2-r4.agni_style.json` (r4, run at `1daa965`). | **OPEN.** The reviewer's proposed text gives ranges across runs and says no fixed threshold follows. |
| N76-17 | `identity-geometry` (both editions) | **r4 MAJOR 3, the parts not on master** (the rest is N76-9): Implications' "(presence $0.978$)" came with this branch's kept decision commit `6961129`; the appendix's "this run's repeats are distinct" (written in `c375c74`) restates master's footnote. r4 reports that `schema_correction_168.json` holds 24 dose-0 records with two values between them (12 per prompt), which the pooled 0.978 includes. | **Implications part FIXED** in `347f399`: the parenthetical "(presence $0.978$)" is dropped (Lyra's call, 2026-11-28: the lighter fix; the decision of `6961129` stands without the figure). **Introduction part FIXED** in the commit after `9387a5b` (Lyra's call, 2026-11-28, for consistency with the Implications fix): "which left presence near $0.978$ in the two prompts tested", also from `6961129` and not on master, now reads "which barely moved identity geometry in the two prompts tested". The 2026-11-28 appendix entry records both removals. **The appendix part stays OPEN** with N76-9: the right number needs N76-9's computation (arm A, dose > 0, per prompt). |
| N76-18 | `identity-geometry` (both editions) | **r4 MINOR 13 (this branch's H2 item):** H2 as registered says the constructed identity is furthest from bare, but in every run with a many-shot arm that arm is furthest, so H2's registered wording is never tested as written; "at L43 … the order reverses" can read as a layer where H2 holds. | **OPEN, Thomas's call:** the reviewer's fix adds "as registered, H2 fails at every layer of every run", which strengthens the verdict Thomas chose as "not supported" (2026-11-16). Not checked against `preregistration.json` here. |
| N76-19 | `identity-geometry` (both editions) | **r4 MINOR 19, this branch's parts:** the 2026-11-16 and 2026-11-28 appendix notes give no commit hash, though the other notes do; the academic edition's appendix opens "first published on 2026-07-17", and its own entry dates that edition's addition to 2026-07-23 (`2ed80b2`). | **OPEN, for Lyra at merge:** hashes of unmerged local commits can change, and a note can't name the commit that writes it. The opening sentence is true of the paper. |
| N76-20 | `identity-geometry` (both editions) | **r4 MINORs on master text:** #12, "narrative-emotional depth drives geometric separation" (Section 2) not scoped to L47; #14, "roughly 2.5 pooled SDs" is 2.65; #15, row "Constructed vs. scrambled" means constructed scrambled; #17, the positive control's 0.828 is identity_neg (identity_pos is 0.829) and its nine dose-0 records are identical; #18, "see the note below" (Table 3 caption); #19, `\date{June 2026}`; #20, 12 of 17 bibliography entries uncited, `graziano2015attention` is a 2013 book, author "Renzhe" unverified; #21, Data Availability links a private repository, Table 1 declares four columns for three, a file name runs into the margin on p.5. | **OPEN.** None changes a finding. |

## Added 2026-11-30: PR #76, Thomas's card answers (q76b, q76c, q76d)

Thomas answered cards q76b, q76c and q76d on 2026-11-30. The answers settle the parts of N76-7, N76-8 and N76-15 that were Thomas's call; those rows' status cells above are as of 2026-11-28 and are not rewritten. Values were rechecked against `identity-geometry/data/` for this round.

| # | Paper | Change or defect | Status |
|---|---|---|---|
| N76-21 | `identity-geometry` (both editions; `README.md`) | **N76-7, the drop reason (card q76b).** Thomas, 2026-11-30: "Restate it: say no quality defect is recorded, and give the numbers". The C_academic deviation item no longer says "due to poor data quality and insufficient variation in the identity context". It says no quality defect is recorded and gives, from `fingerprint_original.json`, within-condition presence 0.684 / 0.648 / 0.612 at L35 / L43 / L47 (the bare, persona and constructed arms span 0.644–0.725, 0.603–0.653 and 0.562–0.685 at those layers) and, at L35, bare–academic 0.6435 against bare–within 0.6437. The appendix gains a 2026-11-30 entry that quotes the removed reason; README Experiment Arc item 5 follows. | **DONE** in `684401d`, PDFs in `4c94bf7`. N76-7's other question, whether the C relabel is listed as a deviation, was not on the card and stays **OPEN, Thomas's call**. |
| N76-22 | `identity-geometry` (both editions; `README.md`) | **N76-8, "preliminary" (card q76c).** Thomas, 2026-11-30: "Say the test couldn't decide it". Where the text called distinguishability between identities preliminary (abstract, Section 2 Results heading and text, Limitations twice, the format paragraph, Conclusion), it now says the permutation test could not decide it, and why: three within and three between values allow only 20 distinct splits, so the smallest p is 0.10. Limitations' "limits permutation power" is replaced by that reason and by L35 being at the floor. Exact two-sided p, recomputed on `fingerprint_clean.json` over all 20 splits: 2/20 at L35, 4/20 at L47, matching the reported 0.103 / 0.197. README items 3 and 7 follow. | **DONE** in `684401d`, PDFs in `4c94bf7`. Not changed, outside the card: the 2026-11-16 appendix note's "is stated as preliminary" (a dated record); "whether that generalises is preliminary" (V-cache, Conclusion); the heading "Permutation test not significant"; and four places that wait on "a formal null" this test cannot reach (Introduction twice, "does not yet exceed a formal permutation null"; Implications, "holds against a formal null"). N76-8's other text fixes (exact p on the registered five-condition design; the narrowing as a deviation) stay **OPEN**. |
| N76-23 | `identity-geometry` (academic edition; the appendix in both) | **N76-15, credit (card q76d).** Thomas, 2026-11-30: "Retitle it; my roles are right". "Author Contributions (CRediT)" is now "Contributor Roles (CRediT)"; the rows for Dwayne Wilkes and Kavi read "(contributor, not an author)"; no row was deleted and no role changed; the title-page note names the section by its new heading; both appendices record the retitle. | **DONE** in `f909d0a` (CREDIT), PDFs in `4c94bf7` (CREDIT). **OPEN, for Lyra:** Lyra's own row is unmarked. The card names Dwayne Wilkes and Kavi only; the academic byline is Thomas Edrington alone, and its title-page note calls Lyra an AI contributor. |

## Added 2026-11-23: PR #77, the emotion-accumulation style pass (findings first)

| # | Paper | Change | Status |
|---|---|---|---|
| N7 | `emotion-accumulation-paper` (both editions, `paper.json`, both PDFs, `academic/main.txt`) | **Style pass, findings first** (PR #77's v1.1 style pass; the paper itself carries no version number, its date line reads "May 2026; this version November 2026"). **Traces to an unreleased internal record:** Lyra's 2026-11-16 style re-audit of this paper and its verification (`emotion_audit_full.md`, `emotion_verify_full.md`), followed by three review rounds; these are not in this repository, so a reader cannot re-check them here. What changed: the abstract, the Introduction, the Discussion and the Conclusion open with what the readings move with (position and history length, then the model's own planning text); the dated correction notes moved from the title block, the body, the Introduction, Experiment 2's opening and Limitations into a new Appendix A, "Corrections and version history", reproduced as written; a new section, "The Instrument", restates the methods content of the 2026-11-01 note; Experiment 2's subsection headings lost their "(withdrawn)" labels and the body says each comparison between arms is not supported because the arms' messages differ at the measured turn; Limitations went from 16 items to 7; one typo ("This mine is personal") is fixed. Appendix A's 2026-11-16 note lists the changes. No number of this paper's own changed; three cited figures from the decision-state paper (0.71; 0.73 and 0.78; 1.0) were added to the companion-paper sentence. Row N2's note that this paper calls lyra-technique-ii uncorrected is superseded by master's 2026-11-20 correction. Merging master into the PR carried master's 2026-11-20 corrections (`717007f`, `2889a77`: Lyra Technique II "was corrected on 2026-11-01 (its version~1.1)"; the scar's and overshoot's effect sizes "would correct to ...; neither is a finding of this paper") into the new structure, and put "withdrawn" in the same clause as each Experiment 2 comparison, since `tools/check_retracted_figures.py` does not count "not supported" as a marker. | **On PR #77, not merged.** ~~Open before merge: Thomas's F4 (keep or revert `5792851`, the planning-text headline wording) and F7 (the "141 by hand" count in Limitations); the Agni style run has not been re-run on this branch.~~ **Updated 2026-11-28.** *F4 and F7, answered:* Thomas decided both on 2026-11-23 (Thomas's card, written 19:10-19:35, relayed 2026-11-24 13:46). `ec0defc` records them, verbatim: "Thomas's other answers for #77 (items 2, 3, 5: keep 5792851, keep "141 by hand", keep the internal source comments) change nothing." So F4 (item 2): `5792851` is kept. F7 (item 3): "141 by hand" in Limitations item 3 is kept. That line is Lyra's relay of the card; for items 2 and 3 the card's own words are not in this repository. ~~Separately, Thomas's 11-23 "I didn't see anything in any of the other PRs that I'd change" was confirmed on 2026-11-28 as covering the keep-or-revert decision commits on #74 to #79, `5792851` among them: they all stay.~~ **Provenance corrected 2026-11-28.** No primary for that 11-23 quote has been found; it exists only in Lyra's relays (relayed by Lyra; primary not found). The source for the other PRs is Thomas's answer on the merge-train card `bulk1123` (2026-11-28), "Yes, keep them all". The card quoted that line and asked whether it covers the keep-or-revert decision commits on #74, #75, #76, #78 and #79. `bulk1123` does not cover #77. Here `5792851` rests on Thomas's 11-23 item-2 answer "keep 5792851", which is recorded only in Lyra's relay in `ec0defc`. With F4 closed, `21f3bf5` puts back the four `Limitations item~\ref{lim:position}` that `757ad21` had made literal only so that a revert of `5792851` stayed clean. The rendered text is unchanged; PDFs rebuilt in `af8e120`. *Style gate, re-run:* `v2-r2` at `df38c7f` (after merging master `226bb35`), CONDITIONAL, 4 MAJOR (`6c6b8ad`); its in-scope MAJOR 4 was fixed by `21f3bf5`. The one re-run, `v2-r3` at `af8e120`, is CONDITIONAL with 2 MAJOR (`527c73b`). Its MAJOR 1 asks to reword "141 by hand", which Thomas kept, so it is not changed. ~~Its MAJOR 2, the academic footnote's "Their contributions are detailed in the Acknowledgments", is outside Thomas's decisions. Open before merge: Lyra's call on `v2-r3` MAJOR 1 (whether to take the reviewer's reading of the 141 count back to Thomas) and MAJOR 2 (a credit-wording change, so a CREDIT commit), and on `v2-r2`'s MAJOR 1 and 3, which are not fixed.~~ **Corrected 2026-11-28, later the same day.** "Outside Thomas's decisions" was the wrong test. The test for a correction PR is whether the PR introduced a MAJOR (then it fixes it) or found it on master (then it registers it). The academic footnote was written on this PR, in `3dfb530`, the CREDIT CHANGE that carried out Thomas's item 1, and the "two arms do not differ" sentence of `v2-r2` MAJOR 1 was written on this PR in `b9fdee1`. Both were this PR's to fix. *Fixed:* the footnote in `7b9f760` (CREDIT WORDING; it now reads "Lyra, an AI researcher at Liberation Labs running on Claude (made by Anthropic; not affiliated with Anthropic). Lyra is credited in the Acknowledgments"; no person or role added or removed). The echo valence sentence in `3a95bc6` (the withdrawn comparison is reported as withdrawn: "so it shows neither a difference nor its absence"). PDFs and `academic/main.txt` rebuilt in `6610645`. *Style gate `v2-r4`* at `6610645` (`41b7280`): CONDITIONAL, 0 CRITICAL, 3 MAJOR. Its MAJOR 1 is that Appendix A has no dated note for `3a95bc6`'s change of a published verdict. This PR introduced it, so it is ~~**open before merge** and is~~ this PR's to fix. Its MAJOR 2 (the 141 count) is row N8. Its MAJOR 3 (no DOI or URL) is row N9. Both were on master already. **Updated 2026-11-28, last.** `v2-r4` MAJOR 1 *fixed* in `ac9686a` and `913e180`: a dated 2026-11-28 note in Appendix A, a pointer from Section 4.2, and a date summary that lists 2026-08-31, 2026-11-24 and 2026-11-28 (PDFs `02f6298`). *Final style run* under Lyra's stop rule (2026-11-28): `v2-r5` at `02f6298` (`a376c5c`), CONDITIONAL, 0 CRITICAL, 1 MAJOR (row N9, on master), 5 MINOR. MINOR 2, 3 and 5 are on text this PR changed; they got the one fix, `731a0b0` (PDFs `6a251e7`), which goes to an adversarial verifier with no further style run. MINOR 4 and 6 are on master's text: rows N10 and N11. **Updated 2026-11-30.** F7 went back to Thomas as merge-train card q77a; his answer replaces "141 by hand" with "141 by a hand reading, which a post-data pattern reproduces" (row N12). |

## Added 2026-11-28: PR #77, findings already on master

| # | Paper | Defect | Status |
|---|---|---|---|
| N8 | `emotion-accumulation-paper` (both editions: Limitations item 3, `main.tex:756`, `academic/main.tex:740`) | "(84 stories by the pattern, 141 by hand)". The cited paper gives 141 as a pattern count: `user-model-paper/paper/main.tex:193`, "A broader pattern, written after reading all 900 outputs and after the registered results were known (so post-data), but before computing anything on it, marks 141 (15.7\%)"; `:549`, "by a broader, post-data pattern 141 are not clean stories". Its results write-up gives it as a hand count: `user-model-paper/correction_v2/R1R2_RESULTS.md:186`, "Reading by hand flags **141**". `leak_split.py:26-33` defines `BROAD` as a "POST-DATA sensitivity pattern, added after reading all 900 stories ... Each extra hit was read", and `:122` flags LEAK or BROAD; run on 2026-11-28 it prints "flagged: 141 (15.7%)". So the 141 was found by reading and then fixed as a pattern. The source this item cites (`\citet{lyra2026usermodel}`, the paper) says pattern, and the item's own last clause says "by the broader post-data pattern in its `leak_split.py` (141 matches over the whole file)". On master already: the merge base `226bb35` has the wording (`main.tex:714`). Source: Agni style `v2-r3` MAJOR 1, `v2-r4` MAJOR 2. | ~~**OPEN, for Thomas, through Lyra.**~~ Thomas kept "141 by hand" on 2026-11-23 (F7; `ec0defc`, Lyra's relay of Thomas's card). ~~Not changed.~~ **Updated 2026-11-30: FIXED on PR #77** (row N12). Thomas answered merge-train card q77a on 2026-11-30 with the wording "141 by a hand reading, which a post-data pattern reproduces", now in both editions (`3b17662`). |
| N9 | `emotion-accumulation-paper` (`references.bib`, both editions) | `lyra2026usermodel` (the source of every prior-work number, per footnote 2) and `lyra2026oracleloop` are `@article` entries with no journal, DOI, URL or `howpublished`. The repository records DOIs for both elsewhere. `cache-tracing/references.bib:100-108` gives the user-model paper `10.5281/zenodo.20604344` and the published-research GitHub URL, under its old title ("Theory of Mind in the {KV} Cache: ..."). `cache-tracing/references.bib:70-79`, `meta-pattern/references.bib:294` and `lyra-technique-ii/main.tex:1823` give the Oracle Loop `10.5281/zenodo.20596916`. Neither DOI was checked against Zenodo on 2026-11-28. On master already: both entries at `226bb35` have no DOI or URL. Source: Agni style `v2-r2` MAJOR 3, `v2-r3` MINOR, `v2-r4` MAJOR 3. | **OPEN.** Fix: confirm each DOI resolves to the right record, add `doi`, `url` and `howpublished` to both entries (with "formerly titled ..." if the user-model record still carries the old title), then rebuild both PDFs. Agni style `v2-r5` MAJOR 1 (2026-11-28) repeats this and adds: make both entries `@misc`, and change `references.bib:44`'s "Corrected October 2026" to "Corrected October 2026; revised November 2026", which the reviewer gives as the source's own date line (`user-model-paper/paper/main.tex:56`; not checked here). |
| N10 | `emotion-accumulation-paper` (both editions) | References by position, not by name. "(Table~\ref{tab:dose}, lower rows)" (`main.tex:381`, `academic/main.tex:365`) and the caption's "The lower rows" (`main.tex:394`, `academic/main.tex:378`). Section 8's "Items 1, 3 and~4 each answer one of the confounds documented above; item~2 extends ..." (`main.tex:854-855`, `academic/main.tex:823-824` at `6a251e7`) hard-codes the numbers of an unlabelled list. On master already: all three phrases are in master's text at `226bb35` (`main.tex:384`, `:397`, `:880`; `academic/main.tex:369`, `:382`, `:850`). `git blame 226bb35..HEAD` puts `main.tex:394`, `:854-855` and `academic/main.tex:378`, `:823-824` outside the range (boundary `^efe9800`, an ancestor of `226bb35`). It gives `main.tex:381` and `academic/main.tex:365` to `731a0b0`, whose only change to that line is its end, ":" to ".%"; the rest of the line, "(Table~\ref{tab:dose}, lower rows)" included, is master's `main.tex:384` and `academic/main.tex:369` verbatim. (Line numbers were measured at `6a251e7` and are the same at `1cf9274`; master's at `226bb35`.) Source: Agni style `v2-r4` MINOR, `v2-r5` MINOR 4. | **OPEN (MINOR).** Fix, both editions: name the rows (the reviewer suggests "the rows under 'Without the 17 conversations encoded short'"), and label and reference the Section 8 items; then rebuild both PDFs. |
| N11 | `emotion-accumulation-paper` (both editions: Data availability, `main.tex:960`, `academic/main.tex:929` at `6a251e7`) | The reviewer quotes "60 history records with 50 distinct probe readings (...), 15 of them no-history records" as reading like a contradiction: by its count of the `condition` keys, `accumulation_results.json` holds 60 records in four arms of 15 (cheerful, hostile, neutral, no_history). It also finds "the unit throughout is the probe" untrue of Experiments 1 and 2, whose unit is the conversation. The count was not re-run here. On master already: unchanged since `226bb35`. Source: Agni style `v2-r4` MINOR, `v2-r5` MINOR 6. | **OPEN (MINOR).** Fix, both editions, after re-counting: the reviewer suggests "60 records in four arms of 15 (cheerful, hostile, neutral, no-history), with 50 distinct probe readings; in these two files the unit is the probe". Then rebuild both PDFs. |

## Added 2026-11-30: PR #77, Thomas's card q77a (the 141 count)

| # | Paper | Change | Status |
|---|---|---|---|
| N12 | `emotion-accumulation-paper` (both editions: Limitations item 3, `main.tex:757`, `academic/main.tex:741`; Appendix A's date summary, `main.tex:985`, `academic/main.tex:956`, and a new note after the 2026-11-28 note; both PDFs, `academic/main.txt`) | **Row N8 answered.** Thomas chose the wording on 2026-11-30, on merge-train card q77a: "141 by a hand reading, which a post-data pattern reproduces" (relayed by Lyra; the card's own text is not in this repository). `3b17662` puts it in place of "141 by hand" in "(84 stories by the pattern, 141 by hand)"; the changed lines are identical in the two editions. It agrees with both descriptions of the 141 in the cited work: `user-model-paper/correction_v2/R1R2_RESULTS.md:186`, "Reading by hand flags **141**", and `user-model-paper/paper/main.tex:193`, "A broader pattern, written after reading all 900 outputs and after the registered results were known (so post-data) ... marks 141". `leak_split.py`, re-run on 2026-11-30, prints `"flagged": 141`. "141 by hand" was on master (`226bb35`, `main.tex:714`), so `c54fe76` adds a dated Appendix A note, "2026-11-30: how the 141 was counted", and the date to Appendix A's date summary, in both editions. There is no pointer from the body, since no number, verdict or framing changed. PDFs and `academic/main.txt` rebuilt in `f3c8f47` (the academic PDF is now 22 pages, was 21). | **FIXED on PR #77, not merged.** Under Lyra's style stop rule there is no style run for this change; it goes to one adversarial verifier. The Appendix A note (`c54fe76`) was added in this round to keep Appendix A complete; it is not part of Thomas's wording, and it can be dropped on its own (then rebuild both PDFs). |

## Added 2026-11-28: from the style reviews of PR #78 (emotional-trajectory-paper)

Sources: `tools/agni/style/emotional-trajectory-paper.v2-r2.agni_style.json` (v2-r2) and the final run, `...v2-r3.agni_style.json` (v2-r3). Every row is on text that is on master (`226bb35`); findings on text PR #78 wrote were fixed in that PR. Existing rows cover v2-r3 #4 (row 481), #8 (row 324) and the eccentricity p-value tail in #14 (row 484).

| # | Paper | Defect | Status |
|---|---|---|---|
| N7 | `emotional-trajectory-paper` (both editions: the Method's permutation and control paragraphs, Results Test 2, Limitation 5 `lim:circumplex`) | **CRITICAL. The emotional permutation design is misstated. Established 2026-11-28, no longer inferred.** `data/permutation_results_v2.json` comes from `sweep_circumplex.npz` (not released). The file was found on Starship, md5 `89cdbc31fe72f7e906e3c61461550fd5`, matching two backup copies on MTH. Its `categories` hold 250 prompts: hostile, calm, desperate and neutral 50 each, joyful and melancholic 25 each. Neutral stays in place in the shuffle and `cluster_separation` drops it, leaving 5 groups, so every separation number (24.4×, 23/24, Tables 1 and 2, the per-layer ratios, 3.8×, the deep comparison) is over 200 non-neutral prompts in 5 groups, not the stated "150 prompts across 3 emotional categories". Cohen's d and eccentricity take their real values from 3 categories, but their permutation nulls and p-values come from shuffling all 200 non-neutral labels across 5 categories; that includes the abstract's "22/23 below null, sign test p<0.001". The hostile-calm vs desperate-calm angle (24-39°, the Results' shared-endpoint paragraph) has no permutation null and no p-value: `data/permutation_baseline_v2.py` computes nulls for separation, the two d and eccentricity only, no file in `data/` computes or stores an angle, and the paper gives the angle no p-value. (As written in `0e60caa` and `59c9cf5`, this row gave the angle a 5-category null too; corrected 2026-11-28.) Also false: "6 categories, 50 per category" (control paragraph) and Limitation 5's "not used for the primary analyses" and "three of four quadrants". The rerun of `data/permutation_baseline_v2.py` on that file reproduces the JSON to float precision: every `separation.real`, d value and p-value is identical; separation null medians are within 1.4e-8 (median ratios within 2.2e-5); eccentricity null medians are within 2.24e-7 and its real values within 6.0e-7. The null floor alone could not settle it: the 6-group layout with neutral kept (50×4 + 25×2) fits the floor as well as the 5-group one; the stated 3×50 design does not. Source: v2-r2 #1, v2-r3 #1. | **OPEN, T4 (Lyra and Thomas):** a text correction (the 250-set, 5 groups, numbers kept, and the d and eccentricity nulls named as 5-category nulls) or a rerun on the 150-prompt set, which may move every number above. Releasing the `.npz` would make the JSON reproducible. |
| N8 | `emotional-trajectory-paper` (both editions: the Method's quadrants and axis definitions; abstract findings 2 and 3, the Introduction, contribution 3, the Results' eccentricity and angle paragraphs) | **CRITICAL. The axis names contradict the paper's own quadrants.** The Method puts hostile and desperate in high-arousal-negative and calm in low-arousal-positive, then names hostile-calm the "valence axis" and desperate-calm the "arousal axis" (`data/permutation_baseline_v2.py:80-81` and `data/circumplex_trajectory.py:125-126` implement the same contrasts). Both are the same HA-NV to LA-PV diagonal, and neither isolates an axis. So low eccentricity means hostile and desperate are about equally far from calm, not Russell circularity (finding 2); the joyful-melancholic angle is diagonal against diagonal, and the text calls the hostile-calm diagonal "the valence direction" (finding 3); contribution 3 compares two same-quadrant emotions against calm; the shared-endpoint paragraph argues from a 90° expectation the assignments do not give. Limitation 5's "three of four quadrants" is two on the same assignments. Source: v2-r2 #2, v2-r3 #2. | **OPEN, T4 (Lyra and Thomas):** rename the contrasts and reword findings 2 and 3 and contribution 3, or re-place the stimuli in quadrants (a content call about "desperate"). |
| N9 | `emotional-trajectory-paper` (both editions: "most actively equalizes" in the Results and Conclusion; "the axes equalize at mid-depth" in the Introduction and contribution 3; "strongest at 42--58% depth"; "trends toward ... at mid-depth") | **MAJOR. Mid-depth localisation is contradicted by `data/permutation_results_v2.json`.** In Cohen's d the arousal-valence gap is largest in the plateau (0.108-0.117 at L11 and L16-L18) and near zero (\|gap\| ≤ 0.012) at L2-L4, L8 and L22, and 0.0121 at L23 (rechecked 2026-11-28 from the JSON; v2-r3 named L3, L8, L22 and L23 as near zero); L0 is excluded, since both d are 0 there (its zero is by construction, N14); "42--58%" rests on two single layers (L10, L14); eccentricity is below its null median at every layer but L0 and L7, so the trend runs across the stack, not at mid-depth. Source: v2-r2 #3, v2-r3 #3. (Its third phrase, "most separable", was written by PR #78 and fixed there.) | **OPEN, T1.** |
| N10 | `emotional-trajectory-paper` (both editions: the abstract and Conclusion's "42--58% depth") | **MAJOR, known kill: a silent correction.** "33--58%" became "42--58%" (logged in `notes/corrections_2026-09-30.md:57`) with no entry in the Corrections appendix, which says it covers changes that left no note in the text. Row 482 covers the old figure; this row covers the missing note. Source: v2-r2 #5, v2-r3 #5. | **OPEN, T1:** a dated note giving the old value and why it was wrong. |
| N11 | `emotional-trajectory-paper` (both editions: Appendices A and D, the Method) | **MAJOR. Promised materials do not exist.** No `supplementary/` folder; Appendix A promises per-head trajectory tables while Data availability says the trajectory file is not released; Appendix D claims "Five Agni validation rounds"; the Method promises z-scores, per-component variance and per-head metrics that appear in no output. Related, narrower: row 393. Source: v2-r2 #7, v2-r3 #7. | **OPEN, F4/T4:** release the materials or remove the promises. |
| N12 | `emotional-trajectory-paper` (both editions: the Introduction's "over the whole stack"; Table 2) | **MAJOR. "Stronger ... over the whole stack" is contradicted by Table 2:** at L21-L23 the control's raw separation is larger (1.03-1.91 against 0.89-1.22), and two all-layer medians do not show a lead at every layer. Table 2 also omits L1-L4 without saying why (emotion over control 1.58, 1.01, 1.22, 1.52). Source: v2-r3 #6. | **OPEN, T1;** the L1-L4 wording is with Thomas (PR #78's lower-end proposal). |
| N13 | `emotional-trajectory-paper` (both editions: the SAE paragraph) | **MAJOR. "Our valence finding at k=7 features" refers to a finding the paper does not have:** the 7 counts FDR-significant SAE features in Lyra's analysis of a different 64-layer model. Source: v2-r3 #9 (in v2-r2 #8). | **OPEN, T1.** |
| N14 | `emotional-trajectory-paper` (both editions: Results "L0: No emotional signal"; the deep-layer reading) | **MINOR. L0's zero is by construction, and "L23" is an input.** `data/layer_sweep_extract.py` reads each layer's input with a pre-hook at the last position, so L0 is the embedding of the closing colon every prompt ends with, and "L23" is the input to the last block: the representation that feeds W_unembed is never measured. Source: v2-r3 #10 (PR #78 fixed its Discussion sentence and Corrections note). | **OPEN, T1** (whether Test 1 uses these hooks is unverified; its script is not released). |
| N15 | `emotional-trajectory-paper` (both editions: the Cohen's d floor in the Method) | **MINOR.** "~0.36 for D=64" contradicts its own justification: E\|d\| = √(2/π)·√(1/n_A+1/n_B) ≈ 0.16 for 50 vs 50, whatever D is, which matches the JSON null medians (0.156-0.162). Source: v2-r2 #10, v2-r3 #11. | **OPEN, T1.** |
| N16 | `emotional-trajectory-paper` (both editions) | **MINOR. Labels that contradict their sentences:** "Output-preparation regime" beside Test 1 ruling it out; "36.9×-68.1×" called control separation (they are above-null ratios; raw is 1.03-1.91); Test 3 puts L20 among the deep layers; the Conclusion backs a mid-layer claim with all-layer medians. Source: v2-r2 #11, v2-r3 #12. | **OPEN, T1.** |
| N17 | `emotional-trajectory-paper` (both editions) | **MINOR. Small slips:** "four stimulus sets" with three listed; "L62-64" for a 0-indexed 64-layer model; `\date{July 2026}`; a forced line break leaves "Circularity," alone on the title's line; "pre-registered" twice with no link; `kumar2026deception` typed as a preprint with an ACL DOI (unverified). Source: v2-r2 #13, v2-r3 #14. | **OPEN, T1.** |
| N18 | `emotional-trajectory-paper` (both editions: the abstract's and Results' "22/23 below null, sign test") | **MAJOR (analysis). The sign test treats correlated layers as independent:** eccentricity stays at 0.36-0.43 across L15-L20, so p ≈ 5.7×10⁻⁶ overstates the evidence. Fix: in the shuffle loop, count per shuffle how many layers fall below their null median, and place the real 22 in that distribution; the null arrays are not saved. Source: v2-r3 #15. | **OPEN, T3:** a rerun (`sweep_circumplex.npz` now located; see N7). |

## Added 2026-11-30: Thomas's answers to the PR #78 decision cards (q78c, q78d, q78e)

Thomas answered the three cards on 2026-11-30; the text follows Thomas's answers as worded. Applied in both editions of `emotional-trajectory-paper`, with a dated note in the Corrections appendix that keeps the old wording. **No number in either edition changed.** Rows N7, N8 and N12 above keep their original text; their status is updated here.

| # | Paper | Defect | Status |
|---|---|---|---|
| N7 (2026-11-30) | `emotional-trajectory-paper` (both editions: the Method's control and permutation paragraphs, the Results' Permutation Baseline, Limitation 5 `lim:circumplex`) | Card q78d, Thomas: "Correct the text to what was computed." The emotional permutation design was stated as 150 prompts in 3 groups of 50. `data/permutation_baseline_v2.py`, run on `sweep_circumplex.npz` (250 prompts), keeps neutral in place and `cluster_separation` drops it, leaving 200 prompts in 5 groups (hostile, calm, desperate 50 each; joyful, melancholic 25 each). | **FIXED in PR #78 (text only, numbers kept).** The Method and Results now state the 250-prompt set, the 5 groups and their sizes, that neutral enters no statistic, and that Cohen's d and eccentricity take real values from hostile, calm and desperate with nulls from the 5-category shuffle. The control paragraph's "6 categories, 50 per category" now gives the 5 groups. Limitation 5 no longer says the 250-prompt set was not used. **Still open:** releasing `sweep_circumplex.npz` (md5 `89cdbc31fe72f7e906e3c61461550fd5`) so the JSON can be reproduced. |
| N8 (2026-11-30) | `emotional-trajectory-paper` (both editions: abstract findings 2 and 3, Introduction findings 2 and 3, contributions 2 and 3, Related Work, the Method's contrast definitions, Results trajectory, eccentricity and angle paragraphs, Permutation Baseline, Limitation 5, Conclusion) | Card q78e, Thomas: "Rename the contrasts to match the data." No stimulus was re-placed. | **FIXED in PR #78 (names and readings; numbers kept).** "Valence" and "arousal" contrasts are now hostile-calm and desperate-calm (`d_hc`, `d_dc`). Finding 2 now says hostile and desperate sit about equally far from calm and that this does not test Russell circularity. Finding 3 measures the joyful-melancholic angle from the hostile-calm diagonal, against the 90° Russell's model predicts between the two diagonals. Withdrawn as readings: "trends toward Russell's circular circumplex" and "distinct computational paths" for valence and arousal. Limitation 5's "three of four quadrants" now says two. **Still open, not in the card:** the title's "Circularity", the flight edition's closing reflection (Nexus's first-person voice, which retells the circularity reading), and the source header comment of `main.tex`. The Corrections note says the title and the reflection still carry the earlier reading. |
| N12 (2026-11-30) | `emotional-trajectory-paper` (both editions: Table 2's note) | Card q78c, Thomas: "Keep L5-L20, add the flagged sentence." | **L1-L4 half FIXED in PR #78:** the range stays L5-L20, and one sentence flagged as post hoc gives L1-L4 (1.58, 1.01, 1.22, 1.52×; nothing at L2). These were rechecked 2026-11-30 as `separation.real` in `data/permutation_results_v2.json` over the same field in `..._control.json`: 1.577, 1.009, 1.223, 1.518. **Still open, T1:** the Introduction's "over the whole stack". |
