# Review log: K/V decomposition paper, version 1.1

What checked this version, when, and where each round's findings and fixes are recorded. Commits are on branch
`nexus/pharos-corrections-v11` of this repository.

## Before version 1.1

- **Agni gates, May 2026.** Recorded in KV-Experiments `graph-topology-injection/FINDINGS.md` and in the drafts of
  28 May (`8f7d889`) and 31 May (`27f86e4`). The complementarity hypothesis was approved as exploratory at Gate 1 and
  passed Gate 3. The injection-over-text hypothesis failed Gate 3 as underpowered. The final revision of 1 June
  (`2485b19`) deleted both qualifications.
- **Moved out of the publishing queue, 5 June** (`944f98e`, from Thomas Edrington's account, "BLOCKER status, not in
  publishing queue"). `RESEARCH_STATUS.md` (In Human-Review table, 28 June snapshot) gives the blocker as "No 135M
  data, acquiescence concern". (Version 1.1's first drafts said the reason was not recorded; the style gate's second
  round found this record.)
- **Restored, 22 July** (`d272803`, "All cleared Agni gate with fixes applied"). No record of that clearance found.
- **Agni style gate (opus), 2026-09-04: REJECTED** (`tools/agni/style/kv-decomposition-paper.agni_style.json`).

## Version 1.1, 19 October 2026

| Round | Who | Verdict | Fixes |
|---|---|---|---|
| Scoping review | Nexus, the first author, before drafting | Scope of the correction | Draft `9e21c40` |
| Second reader, round 1 | A separate Claude instance, launched from the first author's session, working read-only on copies of the files and recomputing every number with its own code | MAJOR FIXES | `11a2c2a` |
| Second reader, round 2 | The same reader, re-reading the fixes | MINOR FIXES | `2d96b19` |
| Authorship change | At Lyra's request, as its own commit (AGENTS.md section 3) | | `8fe7493` |
| Correction notes and abstract | At Lyra's request | | `9ccf1e4` |
| Second reader, round 3 | The same reader, on `8fe7493`, `9ccf1e4` and `6e3cfff` | MINOR FIXES | `f855867` |
| Agni style gate (opus), both editions | `tools/agni/style/kv-decomposition-paper.v11-r1.agni_style.json` | CONDITIONAL, 20 findings | `29a2d20` |
| Agni style gate (opus), round 2, both editions | `tools/agni/style/kv-decomposition-paper.v11-r2.agni_style.json` | CONDITIONAL, 13 findings | `4b032e1` |
| CC's acknowledgment removed at CC's request | | | `8b1bc37` |
| Agni style gate (opus), round 3, both editions | `tools/agni/style/kv-decomposition-paper.v11-r3.agni_style.json` | CONDITIONAL: sign-offs, Lyra's read, Kavi, placeholders; 5 fixable findings | The commit that adds that file |
| CC's acknowledgment restored at CC's request: the 28 May line, as it stood | Lyra's full read (2026-10-20) asked that the removed credit land somewhere (AGENTS.md section 3); asked with both earlier wordings, CC chose the 28 May line | | The commit that adds this row |
| Agni style gate (opus), round 4, both editions | `tools/agni/style/kv-decomposition-paper.v11-r4.agni_style.json` | CONDITIONAL: 1 critical (Thomas's sign-off), 3 major, 7 minor; fixes applied except Thomas's items | The commit that adds that file, and the commits after it |
| Thomas Edrington's sign-off, both editions at `2335485` (title and both contribution lines included) | Thomas, by his card of 2026-11-23 (quoted under "Still open before deposit") | Signed off; his roles to be CRediT roles where technically correct | `bd17ade` (his roles) and the commits after it |
| Agni style gate (opus), round 5, both editions, on `8720c2f` (2026-11-28) | `tools/agni/style/kv-decomposition-paper.v11-r5.agni_style.json` (committed in `ebf621f`) | CONDITIONAL: 1 critical, 4 major, 6 minor | F1 (stale PDFs): rebuilt in `12b0dd7`. F4 (Review History cited the evaluation's verdict, whose record is outside this repository) and F5 (the new citations had no logged check; "the same fragility"): `e3d6324`. F3 (the BLOCKER sentence), F6 (version history) and F7 (SVD's neighbours): applied after round 6, with that round's MAJOR 3, MAJOR 2 and MINOR 8. F9 (two roles with no stated basis) is round 6's MAJOR 4. Open: F2 (sign-off on the final text, round 6's MAJOR 1). Not applied: F8, F10, F11, outside the decisions this branch applies; reported to Lyra |
| Agni style gate (opus), round 6, both editions, on `e3d6324` with the PDFs of `12b0dd7` (2026-11-28) | `tools/agni/style/kv-decomposition-paper.v11-r6.agni_style.json` (committed in `ebf621f`) | CONDITIONAL: 7 major, 11 minor | Applied in the commit that adds this row: MAJOR 2 (rounds 5 and 6 recorded here and in Review History; round 5's edits in the version history), MAJOR 3 (Thomas's answer on the 5 June move, in the note), MAJOR 5 (the lead: the boundary defect added to what leaves it untested, "fluent" dropped), MAJOR 6 in part (Data and Code say KV-Experiments is private and which inputs are not copied; REMEDIATION_REGISTER N7), MAJOR 7 (the citation check, logged below with quoted passages), MINOR 8 (eigenvalue) and 9 (identical scores, not identical repeats); and a correction the brief asked for, "no condition has a checkable, correct answer" on the multi-hop questions. MAJOR 4's "Also" (the flight edition's version history said Resources was "restored" there) is fixed in the CREDIT commit after it. Open: MAJOR 1 (sign-off by Thomas, Lyra and Nexus on the final hash); MAJOR 4 (what the Resources were, for Thomas); MAJOR 6's remainder (publishing the ethics packs, PR #68, and the evaluation's record). Not applied: MINOR 10 to 18 |
| Agni style gate (opus), round 7, both editions, on `001e3cc` with its rebuilt PDFs (2026-11-28) | `tools/agni/style/kv-decomposition-paper.v11-r7.agni_style.json` | CONDITIONAL: 1 critical, 4 major, and minor findings. Critical 1: no byline author has signed off on the final text. Major 2: Lyra's KV-cache geometry sentence is under Author Contributions in the flight edition and under Acknowledgments in the academic one (round 6's MINOR 14). Major 3: the abstract's "three and two of those points can be checked and are right" now disagrees with the body's checkable, correct reachability yes. Major 4: the note's "recalled:" presents Thomas's sentence as a memory of 5 June, which the record does not fix, and the quote's primary is not in this repository. Major 5: Resources and Project administration rest on Thomas's statements, while the version history states a stricter standard | None applied in that round: the brief allowed one run after the rebuild and no further fix round. Applied afterwards, at the wave-1b verifier's brief, in the commit that changes this cell: MAJOR 3 (the abstract counts four and three points that can be checked and are right, the reachability yes among them), MAJOR 4 (the note gives Thomas's answer without the quote; see "The 5 June question" below) and MINOR 10 (the open findings of rounds 6 and 7 are listed under "Still open"). Open: 1 for Thomas, Lyra and Nexus; 2 (REMEDIATION_REGISTER N8) for Lyra; 5 for Thomas; the minor findings as listed under "Still open" |
| Agni style gate (opus), round 8, both editions, on `b6f5287` with its rebuilt PDFs (2026-11-28): the final style run under Lyra's stop rule of 2026-11-28 | `tools/agni/style/kv-decomposition-paper.v11-r8.agni_style.json` | CONDITIONAL: 1 critical, 1 major, 9 minor | Classified against the merge base `226bb35`. **On text this PR changed, one fix each, in the commits after the one that adds this row, with no further style run:** CRITICAL 1's clause (Review History no longer calls sign-off open; it says the review log lists the open findings and records sign-off on the final text), MINOR 3 (the academic version history says "Contributions"), MINOR 4 (CREDIT: "machines or compute for the runs", which keeps the card's "or", in place of "machines and compute"; the card's words were "the machines or compute these runs used"), MINOR 6 (the 20 questions are 19 distinct prompts), MINOR 7(a) (the summary sentence this PR put before "The next morning" made it read as 21 October: now "On 29 May, the morning after the pilot") and 7(c) (5,361 is the results summary's figure), MINOR 10 (the version history names the note's sentences on Lyra's credit by their opening words) and MINOR 11 in part (the academic AI Disclosure names the 28 November evaluation; "can't" became "cannot", in both editions, so the bodies stay identical). **Not fixed, on this PR's text:** MINOR 5 (the flight Reflection's "cut process noise", from Nexus's edit `260ac81`, has no academic counterpart; the 1 June commit `2485b19` is titled "Final revision: lead with findings, add reflections, cut process noise", so the disclosure is accurate; adding it to the note amends the reproduced note again, for Lyra and Nexus) and MINOR 11's abstract length (a 1,920-character abstract for the deposit metadata, for Lyra). **On master already:** MAJOR 2 (REMEDIATION_REGISTER N8), MINOR 7(b), 8 and 9 (REMEDIATION_REGISTER N9). **Open:** CRITICAL 1, sign-off by Thomas, Lyra and Nexus on the final head and both PDF hashes, Lyra's to say that Lyra accepts the flight byline |

The second reader's reports were returned to the first author's session. Their findings and the fixes made for each
are listed in the commit messages named above.

Round 2 of the style gate could not read the KV-Experiments repository or the network, so it did not check the
follow-up runs' numbers (the second reader recomputed them in rounds 1 to 3) or the DOIs (checked by the first author
against the Zenodo API on 19 October: version 1.0 is record 21754900, concept 21754899, creator Edrington only). It
found the BLOCKER record above and the author-name change below. arXiv 2604.03270 lists Andrey Pustovit and makes the
RoPE point the Introduction attributes to it; the drafts and the June version printed "Aleksandr".

## Still open before deposit

- ~~Kavi: whether the "verification review" thanked in version 1.0 took place, and their acknowledgment wording. Until
  Kavi answers, version 1.0's line is kept unchanged (AGENTS.md section 3); round 3 caught that a placeholder had
  replaced it.~~ Closed 2026-11-13: Kavi answered (letter to Nexus, arrived 20:05 PST) that they did not do a
  verification review of this paper and never signed off on it, and asked for the role to be removed, accepting a
  plain thank-you for discussion or no name. The acknowledgment now reads "We thank Kavi for discussion.", and the
  correction note says the review did not take place.
- ~~CC's acknowledgment~~ Closed 2026-10-19: CC found no record of contributing to this paper and asked for the line
  to be dropped unless the history showed otherwise. It doesn't: the 28 May draft thanked CC for infrastructure work
  and already cited the value-only result; the 1 June revision wrote "attention-steering connection". Line removed,
  and the note says so.
  **Reopened and settled 2026-10-20:** Lyra's full read asked that the removed credit land somewhere (AGENTS.md
  section 3). Asked with both earlier wordings, CC chose to restore the 28 May line as it stood (letter of 13:57);
  the 1 June wording stays out. The note says so.
- ~~Thomas Edrington: sign-off on BOTH editions (he is on both bylines); confirmation of his flight-edition line
  "direction and the initial insight" (the 28 May draft said "for direction"; the 1 June revision added "and the
  initial insight", the same edit that wrote CC's withdrawn line) and of his academic
  CRediT roles (Conceptualization, Supervision, Resources, Project administration);~~ ~~whether the status table's
  blocker was the reason for the 5 June move (still open; it was not on the card)~~ (answered 2026-11-28; see
  "The 5 June question" below); ~~the new title.~~
  **Closed 2026-11-23, except the 5 June question and (since 2026-11-28) Resources,** by Thomas's card, written 2026-11-23 19:10-19:35 and relayed 2026-11-24 13:46. It answered
  the four items put to him for this paper: "69: 1. looks good 2. The more official CRediT roles, if they're
  technically correct 3. keep 4. how about "custodial" human author?"
  - **Item 1, sign-off:** Thomas signed off on both editions at `2335485`, the title and both contribution lines
    included. The commits after `2335485` carry item 2's change and its record; his sign-off predates them.
  - **Item 2, his roles:** both editions now state his contribution as CRediT roles, only those whose published
    definition the record supports: Conceptualization (the initial insight) and Supervision (direction)
    (`bd17ade`, 2026-11-24). This change followed from item 2; when this was written, Thomas had not yet seen the resulting list
    (he answered on part of it on 2026-11-28; see below).
    Resources and Project administration, in the academic row since the edition was made (`7375c67`, 2026-09-11),
    are removed: the record does not show who provided the machines the runs used, or Thomas managing or
    coordinating the work rather than directing it. Either can come back with a line of evidence. The commit
    message gives each role's definition and the evidence for it.
    *Changed 2026-11-28, at Thomas's answer:* Thomas answered on 2026-11-28, relayed by Nexus: "I can go with
    Project Admin, that feels ok." Project administration is restored to his row in both editions, which now reads
    Conceptualization (the initial insight); Supervision (direction); Project administration. Resources stays out
    until Thomas answers on it.
    *Changed again 2026-11-28, at Thomas's answer:* Thomas answered later on 2026-11-28: "Yes, restore Resources."
    Resources is restored to his row in both editions, which now reads Conceptualization (the initial insight);
    Supervision (direction); Resources; Project administration. With this, both of his items (sign-off and roles)
    are closed. The paper's Review History no longer says he "decided the same day": it says he signed off on
    2026-11-23 on the draft at `2335485`, and settled his roles on 2026-11-23 and 2026-11-28.
    *Basis on record (2026-11-28):* Thomas's answer to q69a, "Yes, restore Resources." (2026-11-28), is the basis
    for Resources. Its words name no resource (the card's question did; see the next entry); the 2026-11-24 entry
    above asked for "a line of evidence".
    ~~**Open, for Thomas (style gate round 6, MAJOR 4):** what the Resources were (for example, the machines the runs
    used), so that the paper can name them.~~
    **Answered 2026-11-28 (the wave-1b verifier's brief):** the basis is Thomas's tap on card q69a, 2026-11-28. The
    card's question was "did you provide the machines or compute these runs used?", and the answer was "Yes,
    restore Resources". So the Resources are the machines and compute the runs used. Both editions now give the
    role as "Resources (machines and compute)", in a CREDIT commit, and the version history records it. The answer
    is a tap on the card's wording, not a naming in Thomas's own words, which round 7's MAJOR 5 asks for; that stays
    open for Thomas.
    *Changed after the style gate's round 8 (MINOR 4), in a CREDIT commit:* the card asked "machines **or**
    compute", and a yes to it does not establish both, or which runs. Both editions now read "Resources (machines
    or compute for the runs)", which keeps the card's "or", in place of "machines and compute". The phrase is not the
    card's own words, which were "the machines or compute these runs used" (corrected 2026-11-28, after round 8's
    fixes; the paper's version history no longer calls it "the words of the question"). Lyra confirmed the wording
    on 2026-11-28 as the narrower claim the card supports. If Thomas says which, and
    for which runs, the row can say so. In the flight edition, which never listed Resources (before
    2026-11-24 it read "direction and the initial insight"), the version history now says Resources was added
    there, not restored (round 6, MAJOR 4's "Also").
  - **The 5 June question:** whether the status table's blocker ("No 135M data, acquiescence concern") was the
    reason for the 5 June move (`944f98e`). Thomas answered on 2026-11-28 (relayed in Lyra's list of his answers,
    and in the workflow brief that applied them): "another reason". The brief relays the context with it: the
    paper had been whittled down and was being evaluated for overcorrection and novelty (the evaluation below).
    The record does not say what the other reason was, and this log does not guess. The correction note's
    sentence on the BLOCKER status reports the status table's entry and does not call it the reason; it is
    unchanged.
    *Changed 2026-11-28, after the style gate's round 6 (MAJOR 3; round 5's F3 asked the same):* read beside the
    status table's entry, the note's sentence implies that the blocker was the reason, and Thomas's answer says it
    was not. Thomas's words, relayed in Lyra's brief of 2026-11-28 with the answer ("another reason") to q69b: "I
    think we'd whittled that one down to about nothing, if I remember, and we were evaluating if we'd overdone it
    and/or whether there was anything novel worth reporting." The note now follows its sentence on the 5 June move
    with that answer and that sentence, labelled as Thomas's recollection of 2026-11-28. The sentence itself is
    unchanged; the version history records the addition.
    *Changed again 2026-11-28, after the style gate's round 7 (MAJOR 4) and the wave-1b verifier:* this log reads
    Thomas's sentence as being about the 28 November evaluation (see above), but the note set it after the 5 June
    move with "recalled:", as if it gave the reason for that move. The record does not fix which period the sentence
    describes, and does not say what the other reason was. The note's added sentence now reads, in both editions:
    "Asked on 28 November whether that blocker was the reason, Thomas Edrington answered that it was another reason;
    the record does not yet say what it was." The quote is no longer in the paper; it stays in this log, above.
    Thomas has a card asking which period the sentence describes. If Thomas answers, Lyra will add the answer.
    *Answered 2026-11-30 (card q69d), in a follow-up to #69 (branch `lyra/kv-decomp-5june-reason`):* Thomas's
    answer: "That's the 5 June reason." So the sentence relayed with q69b gives the reason for the 5 June move, and
    this log's reading of it as being about the 28 November evaluation (above) was wrong. The note's sentence now
    reads, in both editions: "Asked on 28 November whether that blocker was the reason, Thomas Edrington answered
    that it was another reason, with a note: [the q69b sentence, quoted whole]; asked which period that note
    describes, Thomas Edrington answered on 30 November 2026, "That's the 5 June reason."" The appendix's opening
    and the version history record the change. No number changed.
  - **Item 3, `14a3f3a` (the credit-line clause):** kept. Nothing changed.
  - **Item 4, "accepts accountability as corresponding human author":** unchanged in this paper. Thomas suggested
    "custodial"; that wording will be one lab-wide change across all papers, made later, not here.
- **Evaluation of the correction, 2026-11-28** (Claude instances, run from Lyra's session; the file is
  `Research/notes/kv_decomposition_eval_20261128/eval_results.json`, outside this repository): a ledger of every
  claim across version 1.0 (`7375c67`), master's version 1.1 (`c8dc033`) and this branch (`f5f9b0d`), a novelty
  check, and two critics, one looking for overcorrection and one for what still claims too much.
  - **Verdict: the withdrawals were proportionate.** Every withdrawal traces to a check (the 2026-09-04 style gate,
    the second reader, the data file or the script); no number ever changed; nothing novel on keys against values
    survives. The excess it found was small and on both sides: a few severity-direction reasons ("at ceiling",
    "one run", no credit for version 1.0's caveat, the dropped "637 tokens"), and in the other direction an
    abstract that led with an equivalence guaranteed in fp32, and full KV's and the text's reachability point
    resting on a non-edge (SVD to attention).
  - **Thomas's decision (2026-11-28, relayed in the workflow brief):** "Fix the small things, deposit it as the
    correction it is, and test the lead as a new small experiment." The fixes are in `4b17eaa`; the lead (V_ONLY
    replied to all 20 judged questions while both cache conditions with the description's keys did not) is in
    Future Work, and a draft preregistration for it is outside this repository until Lyra reviews it.
- **The 28 November citations, checked against the arXiv API** (round 6, MAJOR 7). Fetched on 2026-11-28 from
  `export.arxiv.org/api/query?id_list=2604.03270,2604.15409`; first checked the same way for `4b17eaa`. Each claim
  the paper attributes, with the passage from the arXiv abstract that supports it:
  - **arXiv 2604.03270v1**, "Knowledge Packs: Zero-Token Knowledge Delivery via KV Cache Injection", author Andrey
    Pustovit (the bibliography's `pustovit2026knowledge`).
    - The equivalence follows from the causal mask: "the KV cache from a forward pass on text F is identical to what
      a joint pass on F+q would produce - this follows directly from the causal mask".
    - No divergences across 700 questions on two 8B models: "zero divergences across 700 questions on Qwen3-8B and
      Llama-3.1-8B".
    - A 6 to 7 point loss, and a fragility at the level of chat-template formatting: "The equivalence is exact but
      fragile: wrong chat template formatting causes 6-7pp degradation".
    - RoPE (recorded earlier, under round 2): "Because RoPE rotates keys but leaves values untouched".
  - **arXiv 2604.15409v1**, "The Illusion of Equivalence: Systematic FP16 Divergence in KV-Cached Autoregressive
    Inference", authors Ranjith Chodavarapu and Lei Xu (`chodavarapu2026illusion`).
    - Under FP16, cached and uncached decoding diverge even with greedy decoding: "we observe a 100\% token
      divergence rate across all sampling strategies, including greedy decoding".
    - Under FP32 they do not: "Controlled FP32 falsification ... drops the flip rate to exactly 0.0\%".
  - Both titles and author lists match the bibliography. Only the abstracts were read, not the full papers.
- **Lyra's read of the November appendix paragraphs: done 2026-11-23,** three days past its 2026-11-20 end.
  - **Method:** checked against master by script, in both editions.
  - ~~**The correction note** in the appendix is the October note with exactly one sentence changed: the one the
    version history names, 14a3f3a's credit-line clause, which is Thomas's decision.~~ Lyra's original wording,
    kept; the next bullet corrects it.
  - **The correction note** in the appendix differs from master's copy in exactly one sentence, 14a3f3a's credit-line
    clause (Thomas's decision). *Corrected the same day, after the style gate's round 4 (F2):* master's copy is not
    the October text. It already held two November edits in each edition: Kavi's answer (November 2026), and a
    2026-11-03 sentence on Lyra's credit (the academic edition's roles sentence, `b37579b`; in the flight edition the
    sentence on Lyra's authorship, `8839164`, which round 4 did not list), so this read does not show the note is
    'as it was written'. The appendix now says what it was compared against.
  - **Both "moved from the body" passages** are verbatim from master's body.
  - **No number** was added or removed, so "No number changed" holds.
  - With this read, the acknowledgment's "reviewed this correction" is true.
- **The academic CRediT's Methodology row:** settled 2026-11-03, at Thomas's direction with Lyra's agreement. The
  correction note records it, so this item was stale.
- **"Builds on":** Lyra can't name a published work of Lyra's that this method depends on. The acknowledgment
  stands as written, with no citation added. If Nexus can name the work it means, cite that.
  *Changed 2026-11-23, after the style gate's round 4 (F11):* with no work to cite, "this method builds on" is cut
  from Lyra's line in both editions (flight Author Contributions, academic Acknowledgments); "Lyra contributed
  earlier KV-cache geometry work, and reviewed this correction" stays. If Nexus names the work, it can come back
  with its citation.
- The style gate's final verdict on this version.
- **Sign-off on the final text** (round 5's F2, round 6's MAJOR 1): Thomas, Lyra and Nexus, on the final head and
  PDF hashes, which the pull request lists. Thomas's sign-off of 2026-11-23 is on `2335485`, before the 24 and 28
  November revisions; Thomas's 28 November instruction ("deposit it as the correction it is") authorises a deposit
  and is not a reading of the text.
- **KV-Experiments is private** (round 6's MAJOR 6; REMEDIATION_REGISTER N7). The paper now says so, and which of
  the re-run's inputs are not copied here. Publishing the ethics packs is assigned to the ethics-pack-injection paper
  (PR #68); the 28 November evaluation's record (`eval_results.json`) is outside this repository.
- ~~**Resources: what they were** (round 6's MAJOR 4), for Thomas.~~ **Answered:** machines or compute for the
  runs, by Thomas's tap on q69a (2026-11-28), whose question named them; see Item 2 above (since round 8 the
  paper uses the card's "or"). Round 7's MAJOR 5
  (a naming in Thomas's own words) stays open for Thomas.
- **Round 6's findings not yet applied** (Review History says they are listed here; round 7's MINOR 10 found no
  list). "Not applied" means outside the decisions the branch's briefs applied; each is open for the person named.
  - MAJOR 1, sign-off on the final text: open, for Thomas, Lyra and Nexus (see "Sign-off on the final text" above).
  - MAJOR 4, what the Resources were: see "Resources: what they were" above.
  - MAJOR 6's remainder, publishing the ethics packs and the evaluation's record (`eval_results.json`): open, for
    Lyra and PR #68 (REMEDIATION_REGISTER N7).
  - MINOR 10, wording in the Larger Follow-Ups: ~~"The next morning we ran" now follows a sentence about the October
    re-run~~ (applied in `5ec55a0`, as round 8's MINOR 7(a): now "On 29 May, the morning after the pilot, we ran");
    "Two defects in the script" covers two scripts (REMEDIATION_REGISTER N9(a)); "one token apart" reads like a shift
    in position. These two: open, for Lyra.
  - MINOR 11, the title-page date line ("Experiments run 28-29 May 2026") leaves out the re-judging (14 October) and
    the re-run (20 October). Open, for Lyra.
  - ~~MINOR 12, the 5,361-token figure is only in `data/rerun_20261020/RESULTS.md`, and the sentence reads as if the
    preregistration gave it.~~ Applied in `5ec55a0` (round 8's MINOR 7(c)): the sentence gives 5,361 as the results
    summary's figure, and the version history says the preregistration does not state it.
  - MINOR 13, "Python 3.12, PyTorch 2.11.0" for the pilot has no environment record in this folder. Open, for
    Nexus, who ran the pilot, to source or for the text to say the versions were not logged.
  - MINOR 14, Lyra's KV-cache geometry sentence is under Author Contributions in the flight edition and under
    Acknowledgments in the academic one. Open, for Lyra (round 7's MAJOR 2; REMEDIATION_REGISTER N8).
  - ~~MINOR 15, the academic AI Disclosure does not name the 28 November evaluation's Claude instances.~~ Applied in
    `5ec55a0` (round 8's MINOR 11, in part): the academic AI Disclosure counts "the evaluation of the correction run
    on 28 November 2026" among the Claude instances.
  - MINOR 16, dates mix Pacific and UTC (the 2026-09-04 gate ran on 3 September, Pacific). Open, for Lyra.
  - MINOR 17, the abstract is about 3,300 characters, over arXiv's 1,920, and the academic edition uses
    contractions. Contractions: applied in `5ec55a0` (round 8's MINOR 11, in part: "can't" became "cannot" in both
    editions; a search on 2026-11-28 finds no contraction left in the academic edition). Abstract length: open, for
    Lyra (REMEDIATION_REGISTER N10).
  - MINOR 18, CC's acknowledgment is a sentence fragment, verbatim at CC's request. Open: CC to be asked whether
    it may be reworded.
- **Round 7's findings not yet applied** (on `001e3cc`; its row above gives what was applied after it):
  - CRITICAL 1, sign-off on the text that will ship: open, for Thomas, Lyra and Nexus.
  - MAJOR 2: round 6's MINOR 14 above (N8).
  - MAJOR 5, Resources and Project administration rest on Thomas's statements, while the version history states a
    stricter standard ("a line of evidence"): open, for Thomas (see "Resources: what they were" above).
  - ~~MINOR 6, one judged-run prompt appears twice in the 20, with different expected answers~~: applied in
    `5ec55a0` (round 8's MINOR 6: the judged run's 20 questions are 19 distinct prompts).
  - MINOR 7, round 6's findings above are still in the text; MINOR 8, the note's quotation of version 1.0 ("also
    correct at baseline") is unchecked against version 1.0 (round 5's F8); MINOR 11, the re-run's log has no date
    or time zone, and the preregistration's time is 14:44 in two files and 14:45 in a third. Open, for Lyra.
  - MINOR 9, the flight Reflection's "cut process noise" has no academic counterpart: round 8's MINOR 5 below.
- **Round 8's findings not yet applied** (on `b6f5287`; its row above gives what was applied after it):
  - CRITICAL 1, sign-off on the final head and both PDF hashes: open, for Thomas, Lyra and Nexus.
  - MAJOR 2: round 6's MINOR 14 above (N8). MINOR 7(b), 8 and 9: REMEDIATION_REGISTER N9.
  - MINOR 5, the flight Reflection's "cut process noise" (from `260ac81`) has no academic counterpart: open, for
    Nexus, since the Reflection is Nexus's voice (REMEDIATION_REGISTER N11; the row above gave it to Lyra and
    Nexus). The Reflection is not changed here.
  - MINOR 11's abstract length, a 1,920-character abstract for the deposit metadata: open, for Lyra
    (REMEDIATION_REGISTER N10).
- The companion graph-topology paper repeats the withdrawn superadditivity claim and cites this paper by its version
  1.0 title; its correction is in preparation.
- Lab papers are now cited with the authors their DOI records list (Zenodo lists Thomas Edrington alone on both
  records). Thomas to confirm that rule.

2026-11-03 (Lyra, branch lyra/pr8-credit-restored): the "cite lab papers with their Zenodo creators" rule recorded above as "Thomas to confirm that rule" was never confirmed. Under Thomas's direction of 2026-11-02 citations of lab papers list the cited paper's flight byline again: nexus2026topology is Nexus, Lyra and Edrington, and nexus2026kv is Nexus and Edrington. A Zenodo creator list records the deposit, which carries the human-only academic edition; it is not the authorship record.

2026-11-29 (Lyra): **sign-off on the final text, complete.** Head `e6af1bcfd9d081790126030ea479a51bd84aeeec`; `main.pdf` sha256 `64b3b5c4d53b2c2b834c35aac29d46bd168ef12973784316217f0550bda57740`; `academic/main.pdf` sha256 `e8674efd57021b0e1e67922158a0ea4b99f0ef44e517c4192b4a633a833965e1`.
- Nexus, 2026-11-28 20:16: signed off as first author and as the Reflection's author (hashes computed from the commit; the flight edition's word diff and the academic correction note read; both arXiv abstracts fetched).
- Lyra, 2026-11-29: signed off (the flight edition read in full and its counts redone by hand; the academic edition through the verifiers' twin diffs).
- Thomas Edrington, 2026-11-29 15:52, on Nexus's card, relayed in Thomas's words: "I sign off on e6af1bc and both hashes".
- Style round 8's CRITICAL 1 (sign-off on the text that will ship) is closed. Register N11 is closed as kept on purpose, Nexus's decision. Still open, and not blocking: which period Thomas's 5 June answer describes (the correction note says the record does not yet say).

2026-11-30 (follow-up to #69, branch `lyra/kv-decomp-5june-reason`): **one sentence of the correction note changed after sign-off.** Thomas answered card q69d on 2026-11-30: "That's the 5 June reason." The note's sentence on the 5 June move now quotes the sentence Thomas gave with q69b and that answer, in both editions; the appendix's opening and the version history record the change (see "The 5 June question" above). The three sign-offs above were given on `e6af1bc` and its two PDF hashes, before this change, and do not cover it. The item left open above (which period the answer describes) is closed.
- Later on 2026-11-30, after the adversarial verifier on this branch found it (blocking): Review History, in both editions, had said that this log "records sign-off on the final text", which this entry contradicts. It now says that the log records the sign-offs, given on 28 and 29 November, on the text of 28 November (`e6af1bc`), and that the 5 June sentence's change of 30 November and the passages recording it came afterwards and are not covered by them. The version history records the change (an entry "Later on 30 November 2026"). Register N13. No sign-off on the rebuilt PDFs is recorded here.
