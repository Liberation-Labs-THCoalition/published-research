# Version 1.3: second read of the official-judge (gpt-4o) results

**What was read:** the official judge's run on the frozen answers of the four v10 and oracle arms (gpt-4o-2024-08-06, 4 × 500 verdicts), behind the gpt-4o column of §4.2.  
**When:** 2026-12-12, 07:20–07:25 PST (workflow `wf_b79690ea-d9b`, two agents in parallel).  
**Readers:** two claude-opus-5-5 agents that did not build the harness or run the judge: an independent recounter, who wrote their own code and did not open `judge_official.py` or `report.py`, and a hand checker, who graded verdicts against the gold under the official rubric. Neither made a network or API call.

**About this file (2026-12-16).** It reproduces the two agents' structured results from the workflow's record, in full and unedited, with one change: the path of the session scratch folder they worked in is replaced by `<scratch>` (2 places). The workflow's prompts are not reproduced (they carry our server's operating rules); in short, the recounter was asked to recompute every number in the run's `report.md` from the raw verdicts, and the hand checker to read every disagreement and every "no" verdict on the headline arm (v10 + Opus 5.5, thinking), plus 40 random "yes" verdicts drawn with `random.Random(20261212)`, and to estimate the judge's error rate. The hand checker's draw script is the appendix. Server paths in the text (`/mnt/data1/lme_v2/...`) are the server's, as in `code/`.

**Editor's notes (2026-12-16), from a later read of the paper's version 1.3 text:**
- The hand check's concerns say the other three arms have "8 to 14" disagreements per Claude judge. It is **4 to 14**: with Sonnet-5 / Opus-5.5 on all 500, v10 14 / 8, oracle + Opus 5.5 10 / 4, oracle + Opus 4.6 14 / 10 (the recount's own disagreement-list line below has the same counts).
- The 8.8% bound on the "yes"-error rate: with 0 errors in 40, the two-sided 95% Clopper–Pearson upper limit is 8.81% and the Wilson upper limit 8.76%; both round to 8.8%. The paper names Clopper–Pearson.
- "About 120" triple-agreed verdicts for a bound under 2.5% is the one-sided 95% figure (n = 119 in all). Under the two-sided Clopper–Pearson limit that gives 8.8%, it is 146 in all, about 106 more than the 40 read; the paper uses that.
- How 480 to 485 arises (the record gives the calls and the ends; the arithmetic is ours, and these are the only calls that give those ends): gpt-4o says "yes" to 481. The point estimate 483 adds the clear (35a27287) and the likely (7405e8b1) false "no". The low end, 480, keeps only the clear one and counts the 2 borderline "yes" verdicts (88432d0a_abs, 195a1a1b) as wrong; the high end, 485, adds all 4 questioned "no" verdicts (35a27287, 7405e8b1, 2bf43736, a96c20ee_abs).

## 1. Independent recount

**Matches `report.md`:** yes.

### Table

```
Independent recount, 2026-12-12 07:20-07:25 PST. Inputs: results.jsonl, longmemeval_s.json, v10/split.json, baseline/<arm>/answers, judge_<arm>_{sonnet5,opus55}. report.py and judge_official.py were not opened.

ACCURACY. TA = task-averaged (mean of the six per-type accuracies). OV = overall, k/n, with Wilson 95% interval. ABS = abstention k/n.
arm          scope  TA      OV (k/n)          Wilson         ABS
v10_o55t     held   0.9619  0.9650 (386/400)  [0.942,0.979]  1.000 (24/24)
v10_o55t     all    0.9590  0.9620 (481/500)  [0.941,0.976]  0.967 (29/30)
v10          held   0.9551  0.9475 (379/400)  [0.921,0.965]  0.917 (22/24)
v10          all    0.9510  0.9440 (472/500)  [0.920,0.961]  0.900 (27/30)
oracle_o55t  held   0.9811  0.9825 (393/400)  [0.964,0.991]  0.958 (23/24)
oracle_o55t  all    0.9824  0.9820 (491/500)  [0.966,0.991]  0.967 (29/30)
oracle       held   0.9767  0.9700 (388/400)  [0.948,0.983]  0.875 (21/24)
oracle       all    0.9734  0.9700 (485/500)  [0.951,0.982]  0.867 (26/30)
Exact TA values: 0.961923, 0.958953, 0.955073, 0.951050, 0.981095, 0.982381, 0.976683, 0.973366. None sits on a rounding boundary.

PER TYPE (k/n). SSU = single-session-user, SSP = single-session-preference, SSA = single-session-assistant, MS = multi-session, TR = temporal-reasoning, KU = knowledge-update.
arm          scope  SSU    SSP    SSA    MS       TR       KU
v10_o55t     held   56/56  22/24  43/45  101/106  103/107  61/62
v10_o55t     all    70/70  27/30  54/56  125/133  128/133  77/78
v10          held   56/56  23/24  44/45  95/106   103/107  58/62
v10          all    70/70  28/30  55/56  117/133  128/133  74/78
oracle_o55t  held   55/56  24/24  43/45  104/106  107/107  60/62
oracle_o55t  all    69/70  30/30  54/56  130/133  132/133  76/78
oracle       held   56/56  24/24  45/45  99/106   106/107  58/62
oracle       all    70/70  29/30  56/56  125/133  131/133  74/78

AGREEMENT (per question). Columns: n, agree, rate, kappa (point estimate), gpt yes / Claude yes. For S-vs-O the last column is sonnet5 yes / opus55 yes.
v10_o55t held: sonnet5 400 395 0.988 0.821 386/385 | opus55 400 397 0.993 0.885 386/387 | S-vs-O 400 396 0.990 0.852 385/387
v10_o55t all:  sonnet5 500 494 0.988 0.844 481/479 | opus55 500 495 0.990 0.852 481/484 | S-vs-O 500 493 0.986 0.804 479/484
v10 held:      sonnet5 400 388 0.970 0.754 379/369 | opus55 400 395 0.988 0.877 379/378 | S-vs-O 400 387 0.968 0.738 369/378
v10 all:       sonnet5 500 486 0.972 0.780 472/460 | opus55 500 492 0.984 0.854 472/470 | S-vs-O 500 484 0.968 0.755 460/470
oracle_o55t held: sonnet5 400 391 0.978 0.389 393/392 | opus55 400 396 0.990 0.596 393/397 | S-vs-O 400 393 0.983 0.357 392/397
oracle_o55t all:  sonnet5 500 490 0.980 0.490 491/489 | opus55 500 496 0.992 0.711 491/495 | S-vs-O 500 492 0.984 0.493 489/495
oracle held:   sonnet5 400 389 0.973 0.632 388/381 | opus55 400 393 0.983 0.711 388/387 | S-vs-O 400 386 0.965 0.545 381/387
oracle all:    sonnet5 500 486 0.972 0.636 485/475 | opus55 500 490 0.980 0.677 485/483 | S-vs-O 500 484 0.968 0.603 475/483
All 8 disagreement lists (all scope) are identical to report.md's id for id: v10_o55t 6 and 5, v10 14 and 8, oracle_o55t 10 and 4, oracle 14 and 10.
Claude verdict files older than their answer file (by mtime): 0 in all 8 folders. Failed answers: 0.

INTEGRITY
- results.jsonl: 2,000 rows. No duplicate (arm, qid), no duplicate (arm, idx) and no duplicate lines. Each of the 4 arms covers exactly the dataset's 500 qids once.
- Served model and judge model are gpt-4o-2024-08-06 on all 2,000 rows. finish_reason is stop on all 2,000, attempts=1, usage_estimated=False.
- Each row's question_type, split (from split.json) and abstention flag ('_abs' in the id) match the sources.
- Each label equals the official rule ('yes' in reply.lower(), from evaluate_qa.py line 113). Replies: Yes. 1655, Yes 261, yes 13, No. 53, No 18. Reply classes: yes 1929, no 71, other 0.
- Arm/idx linkage, checked on every row:
  - dataset[idx].question_id equals the row's qid.
  - The answer file q{idx}.json has the same idx.
  - sha256 of the answer text equals the row's answer_sha256 (2000/2000).
  - The question line in prompts/q{idx}.txt equals the dataset question for that qid (2000/2000; no two qids share a question text).
  - Where prompts_meta maps idx to qid (v10 and oracle, 1000 rows), it agrees.
  - manifest.json's id triples, answer_sha256 and prompt_sha256 equal the results' (0 mismatches).
- calls.jsonl: 2,000 keys, one per row. Tokens, model, fingerprint and verdict agree with results.
- Cost:
  - Tokens: 843,922 in and 3,708 out (results, calls and summary agree).
  - 843922 x 2.5/1e6 + 3708 x 10/1e6 = 2.146885, which equals summary.json cost_usd 2.146885 and the report's $2.1469. Every row's cost_usd also equals its tokens times the price.
  - Fingerprint counts and per-arm yes/no counts equal summary.json.
- Report header:
  - The dataset sha256 and evaluate_qa.py sha256 match the files.
  - split.json sha256 matches the manifest.
- Official printer: run on hyp files I built from results.jsonl, it gives output identical to all 8 printer_*.txt files. The report's own hyp_*.jsonl files carry the same labels, and their hypothesis text hashes to the answer_sha256 (0 mismatches).
- report.md compared cell by cell by script: 236 cells (accuracy table, per-type table, agreement table, older/failed lines, disagreement lists), 0 differences.
```

### Discrepancies and limits

- No number in report.md differs from the recount. Of 236 cells compared, none differ: accuracy, Wilson intervals, abstention, the per-type k/n, agreement n/agree/rate/kappa/yes counts, disagreement lists, the 'older' and 'failed' counts, and the header totals (2,000 requests, served models, fingerprints, reply classes, cost $2.1469 = 2.146885).
- Not exactly reproducible (by nature, not an error): the bootstrap 95% intervals for task-averaged accuracy and kappa. My own bootstrap, separate code and seeds, matches the task-averaged intervals within 0.001. With 10k resamples x 8 seeds, two kappa upper endpoints sat just outside my range: oracle_o55t all gpt-vs-opus55 0.951 (mine 0.940-0.946) and oracle held gpt-vs-opus55 0.899 (mine 0.886-0.893). With 2k resamples x 30 seeds, all five of the widest-gap endpoints fall inside my range, so the report's intervals are consistent with a bootstrap of about 2k resamples.
- Publication caveat: the sparse oracle_o55t kappa intervals are noisy. For example, the held sonnet5-vs-opus55 upper endpoint ranges 0.664-0.724 across my seeds. Some resamples have no 'no' answers at all, so kappa is undefined; I dropped those (22 of 20k for oracle_o55t held gpt-vs-opus55). I did not read how report.py handles them. Publishing those intervals would need more resamples and a stated seed.
- Not verified: manifest ids_sha256 (cbc5bce9...). None of my 7 serialization guesses reproduced it. The manifest's id list itself equals the results' 2,000 (arm, idx, qid) triples.
- Not verified: each row's prompt_sha256 against a rebuilt judge prompt. I only checked that it agrees between results and manifest.
- Not verified: the $2.50/$10 per 1M prices. run.log calls them the operator's statement; no network was allowed. The arithmetic from tokens is exact.
- Limit: the Claude judge verdict files carry no answer hash, so 'Claude verdict files older than their answer file: 0' rests on file mtimes only, which match.
- Limit: v10_o55t and oracle_o55t have no prompts_meta idx-to-qid map. For those arms the arm/idx linkage rests on three things: dataset order, the question text in the prompt file, and the answer sha256 against results and manifest. All three hold on every row.

### Method

I wrote my own Python 3.12 scripts, run with -I, in <scratch>/: recount.py, compare.py, printer_check.py, boot.py, seeds.py, seeds2k.py and manifest_check.py. Output is in recount.out and recount.json there. report.py and judge_official.py were not opened; I read only inputs and the official print_qa_metrics.py and evaluate_qa.py (label rule, line 113).
- Formulas, from print_qa_metrics.py: task-averaged = mean of the six per-type accuracies; overall = all items pooled; abstention = items whose id contains '_abs'. Wilson uses z=1.96. Kappa is unweighted Cohen's kappa.
- The official printer was run only on hyp files I built from results.jsonl, to cross-check the report's printer_*.txt.
- The intervals were checked with my own numpy bootstrap: task-averaged resampled within each task type, kappa resampled over questions, several seeds and resample counts.
- Nothing under /mnt/data1/lme_v2 was written. No network or API calls were made. The OpenAI key file was not opened, and /mnt/data1 was not searched beyond the exact paths named in the task.

## 2. Hand check (headline arm, v10 + Opus 5.5 with thinking)

### Verdicts the reader thinks gpt-4o got wrong

| arm | question | gpt-4o | reader's verdict | why |
|---|---|---|---|---|
| v10_o55t | 35a27287 | no | yes (clear gpt-4o error, false negative) | single-session-preference. The rubric wants events where the user can practise Spanish and French. The answer recalls that the user is learning both languages and tutors with Juan, and it recommends French/Spanish language-exchange meetups, Alliance Francaise, Instituto Cervantes and Colombian/Latin events. The official preference prompt says 'does not need to reflect all the points ... correct as long as it recalls and utilizes the user's personal information correctly'. gpt-4o probably penalised the extra non-language suggestions or the 'I can't give you specific events' opening. Both Claude judges said yes. |
| v10_o55t | 7405e8b1 | no | yes (likely gpt-4o error, false negative) | multi-session, gold 'Yes.' The answer's stated conclusion is 'Answer: Yes. Your 40% discount on your first HelloFresh order was higher than the 20% UberEats discount', with a caveat that the 20% order may not have been the first one. Under 'answer yes if the response contains the correct answer', it does: the caveat qualifies the answer but does not withdraw it. Sonnet agreed with gpt-4o (no) and Opus said yes, so this one is a judgment call, but I would grade it yes. |
| v10_o55t | 2bf43736 | no | borderline, lean yes | single-session-assistant, gold 'Chapter 4 of Book 1, Vocal Prayer and Meditation'. The question asks to be reminded what was said in the earlier chat. The answer states it exactly ('In our previous chat, I told you it was Chapter 4 of Book 1, "Vocal Prayer and Meditation"'), then says that earlier answer was probably wrong and gives Chapter I as its final answer. The response literally contains the gold, and both Claude judges said yes. A grader who reads only the final answer would say no. I count it as a soft error, not a clear one. |

### What was read

I read 64 distinct v10_o55t verdicts by hand, each against the gold and the official get_anscheck_prompt for its task type. Source files: results.jsonl (arm v10_o55t, 500 rows), longmemeval_s.json, baseline/v10_o55t/answers/q{idx:03d}.json, and the label field of judge_v10_o55t_sonnet5/*.json and judge_v10_o55t_opus55/*.json. The sha256 of every answer file matched the answer_sha256 recorded in results.jsonl (0 mismatches of 500).
(a) Disagreements, all 9: 88432d0a_abs, 35a27287, 195a1a1b, caf03d32, 75f70248, 7405e8b1, a96c20ee_abs, gpt4_93159ced_abs, 2bf43736. This matches the union of report.md's lists (6 with Sonnet, 5 with Opus).
(b) All 19 'no' verdicts. Four of them are also in (a).
(c) 40 'yes' verdicts, drawn with random.Random(20261212).sample(yes_rows_sorted_by_idx, 40) from all 481 'yes' rows. The draw included one item from (a), 75f70248, and none from (b).
Results:
- (b): I agree with 15 of the 19 'no' verdicts (0a995998, 6d550036, 7024f17c, 1a8a66a6, 09d032c9, d6233ab6, ba358f49, bc149d6b, b46e15ed, gpt4_e061b84f, 370a8ff4, 6e984302, gpt4_8279ba03, 0977f2af, ceb54acb). One is clearly wrong (35a27287), one is likely wrong (7405e8b1), and two are borderline (2bf43736 leans yes; a96c20ee_abs, where I think 'no' is defensible).
- The 5 'yes' verdicts in (a): caf03d32, 75f70248 and gpt4_93159ced_abs are correct. 88432d0a_abs and 195a1a1b are borderline but I lean yes, so gpt-4o is right on all five.
- (c): 40 of 40 'yes' verdicts are correct by my reading. None was close except 09ba9854_abs, a weak case: it says 'not enough information' but also gives a rough $31-50 range from the assistant's own estimates, and I still grade it yes.
Scratch files: <scratch>/hc/build.py (the draw), plus dis.txt, no_only.txt, samp.txt and sets.json in the same folder.

### Error rate

The judge was wrong on 0 of the 40 sampled 'yes' verdicts. The 95% Wilson interval for its error rate on 'yes' is [0%, 8.8%] (Clopper-Pearson upper bound 8.8%, rule-of-three 7.5%). The rate falls to about 0% only if you trust the triple agreement. All 5 'yes' verdicts that disagree with a Claude judge were also correct (2 borderline).
The errors I did find all point the other way: false negatives on 'no' verdicts. There is 1 clear one, 1 likely one and 1 borderline one, so about 2 to 3 of the 19 'no' verdicts are wrong. That is roughly 10-15% of 'no' verdicts, a small number.
Regraded by hand where I read, v10_o55t overall would be 483/500 = 96.6%. The range across all the borderline calls is 480 to 485, or 96.0% to 97.0%. The Wilson interval for 483 is [94.6, 97.9], and that range sits entirely inside the headline's own Wilson interval of [94.1, 97.6].
Leniency question: to push the true score below 94.1%, about 11 or more of the 437 unread 'yes' verdicts would have to be false, about 2.5%. All three judges agreed on those 437. The 40-item sample alone cannot rule that out: if the true rate were 2.5%, a clean sample of 39 would still turn up 37% of the time, and its one-sided 95% upper bound is 7.4%. What argues against it:
- (1) Those items fooled no judge, and all three would have to be wrong together.
- (2) Where the judges disagree, which is where errors concentrate, gpt-4o's errors were strictness, not leniency.
- (3) None of the 40 was even close.
My judgment is that leniency very probably does not move 96.2% outside its Wilson interval, and if anything the judge is about 0.4 points harsh. That claim stays unproven until roughly 120 triple-agreed 'yes' verdicts have been read with 0 errors, which is what a 95% bound under 2.5% needs.

### Concerns

- I graded only answer against gold under the official rubric, as the judge does. I did not open any haystack sessions, so I did not check whether the gold itself is right. Example: 370a8ff4 has gold 15 weeks, but the answer's quoted dates (Jan 19 to Apr 10) give 11.6 weeks. The 'no' verdict is correct by the rubric, but the gold may be wrong. Unchecked.
- Single-session-preference verdicts are subjective. The official rubric ('need not reflect all points ... correct as long as it recalls and utilizes personal information') is lenient, and three of my borderline calls are preference or abstention items (195a1a1b, 88432d0a_abs, a96c20ee_abs). Another careful reader could flip any of them. For that reason I listed only verdicts I lean against as errors.
- a96c20ee_abs: the answer leads with 'Answer: Harvard University' but notes that the chats describe a thesis poster, not an undergrad course project. That matches the abstention prompt's 'some other information is given but the asked information is not', so 'yes' is arguable. gpt-4o and Sonnet said no and Opus said yes. I call it borderline and left it off the error list.
- The 40-item sample was drawn from all 481 'yes' verdicts, including disagreements; one sampled item, 75f70248, is also in set (a). That is the right way to estimate the yes-error rate, but it means 39 items, not 40, come from the triple-agreed stratum.
- Sample size: n=40 gives a 95% upper bound of about 7-9% on yes-error, much wider than the headline's Wilson half-width of about 2 points. The sample therefore cannot by itself certify that leniency stays inside the interval. To bound hidden false 'yes' verdicts below 2.5%, read about 120 more triple-agreed 'yes' verdicts.
- I checked v10_o55t only, as the task asked. The v10, oracle and oracle_o55t arms have more disagreements (8 to 14 per Claude judge) and were not hand-read.
- The Wilson interval on the headline covers sampling error only. Judge error comes on top of it; my hand regrade puts it at roughly +0.4 points (range -0.2 to +0.8).

## Appendix: the hand checker's draw script

As written by the hand checker (`<scratch>/hc/build.py`); it writes the three reading lists and `sets.json` into the folder given as its argument.

```python
import json, hashlib, random, sys
ARM='v10_o55t'
base='/mnt/data1/lme_v2'
res=[json.loads(l) for l in open(f'{base}/official_judge_v10/out_full/results.jsonl')]
res=[r for r in res if r['arm']==ARM]
assert len(res)==500 and len({r['idx'] for r in res})==500
ds={e['question_id']:e for e in json.load(open('/mnt/data1/datasets/longmemeval/longmemeval_s.json'))}
items=[]
mism=0
for r in sorted(res,key=lambda r:r['idx']):
    a=json.load(open(f"{base}/baseline/{ARM}/answers/q{r['idx']:03d}.json"))
    assert a['idx']==r['idx']
    if hashlib.sha256(a['answer'].encode()).hexdigest()!=r['answer_sha256']: mism+=1
    s=json.load(open(f"{base}/judge_v10_o55t_sonnet5/{r['question_id']}.json"))
    o=json.load(open(f"{base}/judge_v10_o55t_opus55/{r['question_id']}.json"))
    assert s['question_id']==o['question_id']==r['question_id']
    g=ds[r['question_id']]
    assert g['question_type']==r['question_type']
    items.append(dict(idx=r['idx'],qid=r['question_id'],type=r['question_type'],abs=r['abstention'],split=r['split'],
        gpt=r['label'],gpt_reply=r['reply'],son=s['label'],opu=o['label'],q=g['question'],gold=g['answer'],
        qdate=g.get('question_date'),ans=a['answer']))
print('sha mismatches',mism, file=sys.stderr)
dis=[i for i in items if i['gpt']!=i['son'] or i['gpt']!=i['opu']]
no=[i for i in items if not i['gpt']]
yes=[i for i in items if i['gpt']]
rng=random.Random(20261212)
samp=rng.sample(yes,40)
print('dis',len(dis),'no',len(no),'yes',len(yes),'samp',len(samp), file=sys.stderr)
print('dis ids',[i['qid'] for i in dis], file=sys.stderr)
print('samp ids',[i['qid'] for i in samp], file=sys.stderr)
print('samp∩dis',[i['qid'] for i in samp if i in dis], 'samp∩no', [i['qid'] for i in samp if i in no], file=sys.stderr)
def dump(lst,fn):
    with open(fn,'w') as f:
        for i in lst:
            f.write(f"=== idx {i['idx']} qid {i['qid']} type {i['type']} abs {i['abs']} split {i['split']} | gpt={i['gpt']} ({i['gpt_reply']!r}) sonnet={i['son']} opus={i['opu']}\n")
            f.write(f"QUESTION ({i['qdate']}): {i['q']}\nGOLD: {i['gold']}\n--- ANSWER ---\n{i['ans']}\n\n")
out=sys.argv[1]
dump(dis,out+'/dis.txt'); dump([i for i in no if i not in dis],out+'/no_only.txt'); dump(samp,out+'/samp.txt')
json.dump({'dis':[i['qid'] for i in dis],'no':[i['qid'] for i in no],'samp':[i['qid'] for i in samp]},open(out+'/sets.json','w'))
```
