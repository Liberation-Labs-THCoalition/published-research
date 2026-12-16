#!/usr/bin/env python3
"""Report on an official-judge run (judge_official.py): per arm, accuracy on the 400 held-out and on all 500,
task-averaged as LongMemEval's official printer computes it, with 95% intervals; and per-question agreement with our
two Claude judges (Sonnet-5, Opus-5.5) with Cohen's kappa. Makes no API call and reads no key.

    report.py                          the full run: out_full/ -> out_full/report/
    report.py --run-dir out_pilot      the pilot: counts, agreement on its 20, and pilot_review.md for the hand read

These are a THIRD set of verdicts beside the published Claude-judge numbers, labelled as such; they replace nothing.

Rules
- Accuracy is computed for a scope (held = the 400 held-out of v10/split.json, all = 500) only when every answer of
  that scope was judged. Otherwise the scope is INCOMPLETE and no accuracy is printed (a partial set would read as a
  score). A failed answer is counted as failed, never as "no".
- Task-averaged accuracy = the mean over the six task types of each type's accuracy (official/print_qa_metrics.py:
  task_acc.append(np.mean(v)); np.mean(task_acc)). Every complete scope is also run through the official printer
  itself, UNCHANGED (its model assert expects gpt-4o-2024-08-06, which these labels are), and the report refuses if
  the printer's task-averaged or overall accuracy differs from this script's at 4 decimals.
- 95% intervals: task-averaged, a bootstrap stratified by task type (each type's n fixed by design, resampled within
  the type: its correct count drawn Binomial(n_t, acc_t), which is exactly a with-replacement resample of 0/1 labels),
  BOOT_REPS reps, percentile 2.5/97.5; overall (micro) accuracy, Wilson score interval.
- Agreement: per arm, per Claude judge, per scope: questions judged by both, exact agreement, 2x2 table, unweighted
  Cohen's kappa (None with the reason when chance agreement is 1), and a bootstrap 95% interval over questions
  (multinomial resample of the 2x2 cells). The Claude-vs-Claude kappa is shown as a reference line.
- Claude verdicts: judge_<arm>_sonnet5/ and judge_<arm>_opus55/ under /mnt/data1/lme_v2 (the names compare_arms.py's
  ALL_ARMS prefixes give; one JSON per question: question_id, question_type, abstention, judge_model, judge_raw,
  label). Each folder must hold exactly the 500 questions with the expected judge_model and types. Their records
  carry no answer hash, so which answer text they judged is checked only by time: every verdict file must be newer
  than its answer file (counted; reported, not refused).
- Every result row is checked against the manifest and the files as they are now: arm/idx planned, answer sha256,
  prompt sha256 (prompt rebuilt with the official function), judge and served model gpt-4o-2024-08-06, no duplicate.
- Second read 2026-12-12: report.md names the dataset release by sha256 (judge_official.DATASET_RELEASES: the file
  is LongMemEval_S-cleaned, F1) with its cross-version caveat; lists the ids of 'other' replies (neither yes nor no,
  labelled no by the official rule) for the hand read (F2); and warns when a jsonl file ends in a torn row (F3).
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import judge_official as J  # noqa: E402

CLAUDE = {"sonnet5": "claude-sonnet-5", "opus55": "claude-opus-5-5"}
CLAUDE_ROOT = J.LME
SCOPES = {"held": 400, "all": 500}
BOOT_REPS = 10000
KAPPA_REPS = 4000
BOOT_SEED = 20261212
Z = 1.959963984540054


# ---------------------------------------------------------------- statistics
def task_average(by_type, types):
    """The official printer's task-averaged accuracy: mean over `types` of each type's mean. None if a type has no
    label (the printer would print nan)."""
    accs = []
    for t in types:
        v = by_type.get(t, [])
        if not v:
            return None
        accs.append(sum(v) / len(v))
    return sum(accs) / len(accs)


def overall(labels):
    return sum(labels) / len(labels) if labels else None


def wilson(k, n, z=Z):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def percentile(xs, q):
    """Linear interpolation between order statistics (numpy's default)."""
    xs = sorted(xs)
    if not xs:
        return None
    pos = q * (len(xs) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def boot_task_average(by_type, types, reps=BOOT_REPS, seed=BOOT_SEED):
    """Stratified bootstrap of the task-averaged accuracy: (lo, hi) percentile 95%."""
    cells = [(sum(by_type[t]), len(by_type[t])) for t in types]
    if any(n == 0 for _, n in cells):
        return None, None
    rng = random.Random(seed)
    draws = [sum(rng.binomialvariate(n, k / n) / n for k, n in cells) / len(cells) for _ in range(reps)]
    return percentile(draws, 0.025), percentile(draws, 0.975)


def kappa(pairs):
    """Unweighted Cohen's kappa for two binary raters: (kappa, reason)."""
    n = len(pairs)
    if n == 0:
        return None, "no question compared"
    po = sum(1 for a, b in pairs if a == b) / n
    pa = sum(1 for a, _ in pairs if a) / n
    pb = sum(1 for _, b in pairs if b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1 - 1e-12:
        return None, "undefined: both judges gave every question the same label (chance agreement 1)"
    return (po - pe) / (1 - pe), None


def cells_of(pairs):
    c = Counter((bool(a), bool(b)) for a, b in pairs)
    return [c[(True, True)], c[(True, False)], c[(False, True)], c[(False, False)]]


def _kappa_cells(c):
    n = sum(c)
    if n == 0:
        return None
    tt, tf, ft, ff = c
    po = (tt + ff) / n
    pa, pb = (tt + tf) / n, (tt + ft) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe >= 1 - 1e-12 else (po - pe) / (1 - pe)


def boot_kappa(pairs, reps=KAPPA_REPS, seed=BOOT_SEED):
    """Bootstrap over questions: n pairs resampled with replacement = a multinomial draw on the 2x2 cells (drawn as
    sequential binomials). Returns (lo, hi, undefined_reps)."""
    c = cells_of(pairs)
    n = sum(c)
    if n == 0:
        return None, None, 0
    rng = random.Random(seed)
    ks, undefined = [], 0
    for _ in range(reps):
        left, mass, draw = n, 1.0, []
        for x in c[:-1]:
            p = (x / n) / mass if mass > 1e-15 else 0.0
            d = rng.binomialvariate(left, min(1.0, max(0.0, p))) if left else 0
            draw.append(d)
            left -= d
            mass -= x / n
        draw.append(left)
        k = _kappa_cells(draw)
        if k is None:
            undefined += 1
        else:
            ks.append(k)
    return percentile(ks, 0.025), percentile(ks, 0.975), undefined


def _seed(*parts):
    import hashlib
    return int(hashlib.sha256("|".join(map(str, (BOOT_SEED,) + parts)).encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- the Claude verdicts
def load_claude(arm, tag, ref, root=None):
    """{question_id: label} from judge_<arm>_<tag>/, checked (see the module doc), and the count of verdicts older
    than their answer file."""
    d = os.path.join(root or CLAUDE_ROOT, f"judge_{arm}_{tag}")
    names = sorted(os.listdir(d))
    want = sorted(f"{q}.json" for q in ref.gold)
    if names != want:
        raise SystemExit(f"{d}: holds {len(names)} files, not exactly the 500 question ids: refusing")
    out, older = {}, []
    q2idx = {q: i for i, q in ref.idx2q.items()}
    for name in names:
        p = os.path.join(d, name)
        with open(p) as f:
            j = json.load(f)
        q = name[:-5]
        g = ref.gold[q]
        if j.get("question_id") != q or j.get("judge_model") != CLAUDE[tag] or not isinstance(j.get("label"), bool) \
                or j.get("question_type") != g["question_type"] or j.get("abstention") != ("_abs" in q):
            raise SystemExit(f"{d}/{name}: question_id, judge_model, label, type or abstention malformed: refusing")
        out[q] = j["label"]
        ans = os.path.join(J.BASELINE, arm, "answers", f"q{q2idx[q]:03d}.json")
        if os.stat(p).st_mtime < os.stat(ans).st_mtime:
            older.append(q)
    return out, older


# ---------------------------------------------------------------- the official printer, unchanged
def run_official_printer(hyp_path, ref_path, printer=None):
    """Runs official/print_qa_metrics.py as it is; returns (task_avg, overall, abstention, stdout)."""
    p = subprocess.run([sys.executable, "-I", "-B", printer or J.OFFICIAL_PRINTER, hyp_path, ref_path],
                       capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise SystemExit(f"the official printer failed (exit {p.returncode}): {p.stderr.strip()[-300:]}")

    def grab(label):
        m = re.search(rf"^{label}: (\S+)", p.stdout, re.M)
        return float(m.group(1)) if m else None
    return grab("Task-averaged Accuracy"), grab("Overall Accuracy"), grab("Abstention Accuracy"), p.stdout


def write_hyp(path, rows, answers):
    """The official hypothesis format (evaluate_qa.py's output rows): question_id, hypothesis, autoeval_label."""
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps({"question_id": r["question_id"], "hypothesis": answers[(r["arm"], r["idx"])],
                                "autoeval_label": {"model": r["judge_model"], "label": r["label"]}}) + "\n")


# ---------------------------------------------------------------- per scope
def scope_stats(rows, planned_q, scope_n, failed_q, types, seed_parts):
    """Accuracy block for one arm and scope. rows: this arm's results in scope."""
    judged = {r["question_id"] for r in rows}
    complete = len(planned_q) == scope_n and judged == planned_q
    st = {"planned": len(planned_q), "scope_size": scope_n, "judged": len(judged),
          "failed": len(failed_q & planned_q), "missing": len(planned_q - judged - failed_q), "complete": complete,
          "yes": sum(1 for r in rows if r["label"]), "no": sum(1 for r in rows if not r["label"])}
    if not complete:
        st["note"] = (f"INCOMPLETE: {len(judged)} of {scope_n} judged ({st['failed']} failed, "
                      f"{scope_n - len(judged) - st['failed']} not judged); no accuracy reported")
        return st
    by_type = {t: [] for t in types}
    for r in rows:
        by_type[r["question_type"]].append(1 if r["label"] else 0)
    labels = [1 if r["label"] else 0 for r in rows]
    abst = [1 if r["label"] else 0 for r in rows if "_abs" in r["question_id"]]
    ta = task_average(by_type, types)
    lo, hi = boot_task_average(by_type, types, seed=_seed(*seed_parts, "task"))
    k = sum(labels)
    wl, wh = wilson(k, len(labels))
    st.update({"task_averaged": ta, "task_averaged_ci95": [lo, hi],
               "task_averaged_ci_method": f"bootstrap stratified by task type, {BOOT_REPS} reps, percentile",
               "overall": overall(labels), "overall_correct": k, "overall_ci95_wilson": [wl, wh],
               "abstention": overall(abst), "abstention_n": len(abst),
               "per_type": {t: {"n": len(v), "correct": sum(v), "accuracy": sum(v) / len(v) if v else None,
                                "ci95_wilson": list(wilson(sum(v), len(v)))} for t, v in by_type.items()}})
    return st


def agreement(gpt, claude, qids, seed_parts):
    qs = sorted(q for q in qids if q in gpt and q in claude)
    pairs = [(gpt[q], claude[q]) for q in qs]
    k, why = kappa(pairs)
    lo, hi, und = boot_kappa(pairs, seed=_seed(*seed_parts)) if pairs else (None, None, 0)
    c = cells_of(pairs)
    return {"n": len(pairs), "agree": sum(1 for a, b in pairs if a == b),
            "rate": (sum(1 for a, b in pairs if a == b) / len(pairs)) if pairs else None,
            "kappa": k, "kappa_reason": why, "kappa_ci95": [lo, hi], "kappa_undefined_reps": und,
            "table": {"gpt_yes_claude_yes": c[0], "gpt_yes_claude_no": c[1], "gpt_no_claude_yes": c[2],
                      "gpt_no_claude_no": c[3]},
            "disagreements": [q for q in qs if gpt[q] != claude[q]]}


# ---------------------------------------------------------------- main
def _f(x, p=3):
    return "-" if x is None else f"{x:.{p}f}"


def _ci(c, p=3):
    return "-" if not c or c[0] is None else f"[{c[0]:.{p}f}, {c[1]:.{p}f}]"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", default=None, help="default out_full/")
    ap.add_argument("--out", default=None, help="default <run-dir>/report/")
    ap.add_argument("--skip-official-printer", action="store_true",
                    help="tests only: do not cross-check with the official printer")
    a = ap.parse_args(argv)
    run = a.run_dir or J.OUT_FULL
    out = a.out or os.path.join(run, "report")
    with open(os.path.join(run, "manifest.json")) as f:
        man = json.load(f)
    results = J.read_jsonl(os.path.join(run, "results.jsonl"))
    fails = J.read_jsonl(os.path.join(run, "failures.jsonl"))
    calls = J.read_jsonl(os.path.join(run, "calls.jsonl"))
    os.makedirs(out, exist_ok=True)

    off = J.Official()
    types = J.official_types()
    ref = J.load_reference()
    if off.sha256 != man["official_evaluate_qa_sha256"] or ref.sha256 != man["dataset_sha256"] \
            or off.request() != man["request"] or list(types) != man["types"]:
        raise SystemExit("the official file, dataset, request or type list differs from the manifest's: refusing")
    arms = man["arms"]
    items = J.build_items(off, ref, arms)
    planned = {(x["arm"], x["idx"]) for x in man["ids"]}
    seen = set()
    for r in results:
        key = (r["arm"], r["idx"])
        it = items.get(key)
        if key not in planned or it is None:
            raise SystemExit(f"a result row {key} is not in the manifest: refusing")
        if key in seen:
            raise SystemExit(f"{key} has two result rows: refusing")
        seen.add(key)
        k2 = f"{r['arm']}\t{r['idx']}"
        if not (r["answer_sha256"] == man["answer_sha256"][k2] == it["answer_sha256"]
                and r["prompt_sha256"] == man["prompt_sha256"][k2] == it["prompt_sha256"]):
            raise SystemExit(f"{key}: the answer or prompt differs from the one judged: refusing")
        if r["judge_model"] != J.MODEL or r["served_model"] != J.MODEL:
            raise SystemExit(f"{key}: judge {r['judge_model']}, served {r['served_model']}, not {J.MODEL}: refusing")
        if (r["question_id"], r["question_type"], r["split"], r["abstention"]) != \
                (it["question_id"], it["question_type"], it["split"], it["abstention"]):
            raise SystemExit(f"{key}: question id, type, split or abstention differs from the data: refusing")
        if not isinstance(r["label"], bool) or r["label"] != J.Official.label(r["reply"]):
            raise SystemExit(f"{key}: the label is not the official rule applied to the reply: refusing")
    answers = {}
    for arm in arms:
        ans = J.load_answers(arm)
        answers.update({(arm, i): ans[i] for i in range(J.N_QUESTIONS)})

    release, caveat = J.dataset_release(man["dataset_sha256"])
    rep = {"run_dir": run, "mode": man["mode"], "manifest_ids_sha256": man["ids_sha256"],
           "official_evaluate_qa_sha256": man["official_evaluate_qa_sha256"], "request": man["request"],
           "dataset": man["dataset"], "dataset_sha256": man["dataset_sha256"],
           "dataset_release": release, "dataset_caveat": caveat,
           "torn_tails": {n: b for n in ("results.jsonl", "failures.jsonl", "calls.jsonl")
                          if (b := J.torn_tail(os.path.join(run, n)))},
           "served_models": dict(Counter(r["served_model"] for r in results)),
           "system_fingerprints": dict(Counter(str(r.get("system_fingerprint")) for r in results)),
           "reply_classes": dict(Counter(r["reply_class"] for r in results)),
           "reply_other": [f"{r['arm']}|{r['idx']:03d}|{r['question_id']}" for r in
                           sorted(results, key=lambda r: (arms.index(r["arm"]), r["idx"]))
                           if r["reply_class"] == "other"],
           "cost_usd_from_calls": J.Guard.cost(sum(c["prompt_tokens"] for c in calls),
                                               sum(c["completion_tokens"] for c in calls)),
           "requests": len(calls), "arms": {}}
    judged_keys = {(r["arm"], r["idx"]) for r in results}
    failed_keys = {(f["arm"], f["idx"]) for f in fails if f["kind"] == "failed"} - judged_keys
    scope_q = {"held": {q for q, s in ref.split_of.items() if s == "held"}, "all": set(ref.gold)}
    printer_checks = []
    for arm in arms:
        rows = [r for r in results if r["arm"] == arm]
        gpt = {r["question_id"]: r["label"] for r in rows}
        planned_q = {ref.idx2q[i] for a2, i in planned if a2 == arm}
        failed_q = {ref.idx2q[i] for a2, i in failed_keys if a2 == arm}
        claude, older = {}, {}
        for tag in CLAUDE:
            claude[tag], older[tag] = load_claude(arm, tag, ref)
        A = {"scopes": {}, "claude_verdicts_older_than_answer": {t: len(v) for t, v in older.items()},
             "failed_question_ids": sorted(failed_q)}
        for scope, n in SCOPES.items():
            sq = scope_q[scope]
            srows = [r for r in rows if r["question_id"] in sq]
            st = scope_stats(srows, planned_q & sq, n, failed_q, types, (arm, scope))
            if st["complete"] and not a.skip_official_printer:
                hyp = os.path.join(out, f"hyp_{arm}_{scope}.jsonl")
                write_hyp(hyp, sorted(srows, key=lambda r: r["idx"]), answers)
                pta, pov, pab, txt = run_official_printer(hyp, ref.path)
                with open(os.path.join(out, f"printer_{arm}_{scope}.txt"), "w") as f:
                    f.write(txt)
                ok = pta == round(st["task_averaged"], 4) and pov == round(st["overall"], 4)
                printer_checks.append({"arm": arm, "scope": scope, "printer_task_averaged": pta,
                                       "printer_overall": pov, "printer_abstention": pab, "match": ok})
                if not ok:
                    raise SystemExit(f"{arm}/{scope}: the official printer says task-avg {pta}, overall {pov}; this "
                                     f"script {st['task_averaged']:.4f}, {st['overall']:.4f}: refusing")
                st["official_printer"] = {"task_averaged": pta, "overall": pov, "abstention": pab, "match": True}
            st["agreement"] = {tag: agreement(gpt, claude[tag], sq & planned_q, (arm, scope, tag))
                               for tag in CLAUDE}
            st["claude_vs_claude"] = agreement(claude["sonnet5"], claude["opus55"], sq & planned_q,
                                               (arm, scope, "cc"))
            st["claude_vs_claude"].pop("disagreements")
            A["scopes"][scope] = st
        q2idx = {x: i for i, x in ref.idx2q.items()}
        with open(os.path.join(out, f"agreement_{arm}.jsonl"), "w") as f:
            for q in sorted(planned_q, key=q2idx.__getitem__):
                r = next((x for x in rows if x["question_id"] == q), None)
                f.write(json.dumps({"question_id": q, "question_type": ref.gold[q]["question_type"],
                                    "split": ref.split_of[q], "abstention": "_abs" in q,
                                    "gpt": None if r is None else r["label"],
                                    "gpt_reply": None if r is None else r["reply"],
                                    "gpt_status": "judged" if r else ("failed" if q in failed_q else "not judged"),
                                    "sonnet5": claude["sonnet5"][q], "opus55": claude["opus55"][q]},
                                   sort_keys=True) + "\n")
        rep["arms"][arm] = A
    rep["official_printer_checks"] = printer_checks
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, sort_keys=True)
        f.write("\n")
    md = report_md(rep, types)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(md)
    if man["mode"] == "pilot":
        with open(os.path.join(out, "pilot_review.md"), "w") as f:
            f.write(pilot_review(man, results, fails, ref, answers, rep))
    print(md)
    return 0


def report_md(rep, types):
    L = [f"# LongMemEval, official judge ({J.MODEL}) on the frozen v10 answers: {rep['mode']} run", "",
         "**A third set of verdicts beside the published Claude-judge numbers (Sonnet-5, Opus-5.5); it replaces "
         "nothing. UNREVIEWED: a second read is required before any number here is published.**", "",
         f"**Dataset: {rep['dataset_release']}.** {rep['dataset_caveat']}", "",
         f"- run {rep['run_dir']}; manifest ids sha256 `{rep['manifest_ids_sha256']}`",
         f"- official evaluate_qa.py sha256 `{rep['official_evaluate_qa_sha256']}`; request {rep['request']}",
         f"- dataset file {rep['dataset']}, sha256 `{rep['dataset_sha256']}`",
         f"- served models {rep['served_models']}; system fingerprints {rep['system_fingerprints']}",
         f"- reply classes {rep['reply_classes']} ('other' = neither yes nor no: labelled no by the official rule; "
         f"read each by hand: {', '.join(rep['reply_other']) or 'none'})"]
    if rep["torn_tails"]:
        L.append(f"- WARNING: a torn last row (cut by a crash mid-write) is not read in {rep['torn_tails']} (bytes); "
                 f"a resume of judge_official.py repairs it (repair_torn_tails: fragment to <file>.torn, a cut "
                 f"request re-booked at its upper bound, a cut answer asked again)")
    L += [
          f"- requests {rep['requests']}; cost from calls.jsonl ${rep['cost_usd_from_calls']:.4f}",
         f"- official printer cross-checks: {sum(c['match'] for c in rep['official_printer_checks'])} of "
         f"{len(rep['official_printer_checks'])} complete scopes matched at 4 decimals", "",
         "## Accuracy", "",
         "Task-averaged = mean of the six task types' accuracies (the official printer's formula); 95% interval by a "
         "bootstrap stratified by task type. Overall = all answers pooled; Wilson 95%.", "",
         "| arm | scope | judged / scope (failed) | task-averaged [95%] | overall [Wilson 95%] | abstention |",
         "|---|---|---|---|---|---|"]
    for arm, A in rep["arms"].items():
        for scope, st in A["scopes"].items():
            if st["complete"]:
                L.append(f"| {arm} | {scope} | {st['judged']} / {st['scope_size']} ({st['failed']}) | "
                         f"{_f(st['task_averaged'], 4)} {_ci(st['task_averaged_ci95'])} | "
                         f"{_f(st['overall'], 4)} {_ci(st['overall_ci95_wilson'])} | "
                         f"{_f(st['abstention'], 3)} (n {st['abstention_n']}) |")
            else:
                L.append(f"| {arm} | {scope} | {st['judged']} / {st['scope_size']} ({st['failed']}) | "
                         f"{st['note']} | - | - |")
    L += ["", "Per task type (complete scopes):", "",
          "| arm | scope | " + " | ".join(types) + " |", "|---|---|" + "---|" * len(types)]
    for arm, A in rep["arms"].items():
        for scope, st in A["scopes"].items():
            if st["complete"]:
                L.append(f"| {arm} | {scope} | " + " | ".join(
                    f"{_f(st['per_type'][t]['accuracy'], 3)} ({st['per_type'][t]['correct']}/{st['per_type'][t]['n']})"
                    for t in types) + " |")
    L += ["", "## Agreement with the Claude judges (per question)", "",
          "Unweighted Cohen's kappa; 95% interval by bootstrap over questions. n = questions judged by both.", "",
          "| arm | scope | Claude judge | n | agree | rate | kappa [95%] | gpt yes / claude yes |",
          "|---|---|---|---|---|---|---|---|"]
    for arm, A in rep["arms"].items():
        for scope, st in A["scopes"].items():
            for tag, g in list(st["agreement"].items()) + [("sonnet5 vs opus55 (reference)", st["claude_vs_claude"])]:
                t = g["table"]
                kp = _f(g["kappa"]) if g["kappa"] is not None else f"undefined ({g['kappa_reason']})"
                L.append(f"| {arm} | {scope} | {tag} | {g['n']} | {g['agree']} | {_f(g['rate'])} | {kp} "
                         f"{_ci(g['kappa_ci95'])} | {t['gpt_yes_claude_yes'] + t['gpt_yes_claude_no']} / "
                         f"{t['gpt_yes_claude_yes'] + t['gpt_no_claude_yes']} |")
    L += [""]
    for arm, A in rep["arms"].items():
        L.append(f"- {arm}: Claude verdict files older than their answer file: {A['claude_verdicts_older_than_answer']}"
                 f"; failed answers (not counted as no): {len(A['failed_question_ids'])}"
                 + (f" {A['failed_question_ids']}" if A["failed_question_ids"] else ""))
        for tag in CLAUDE:
            dis = A["scopes"]["all"]["agreement"][tag]["disagreements"]
            L.append(f"  - disagreements with {tag} (all): {len(dis)}: {', '.join(dis[:60])}"
                     f"{' ...' if len(dis) > 60 else ''}")
    return "\n".join(L) + "\n"


def pilot_review(man, results, fails, ref, answers, rep):
    """Plan step 3: every pilot verdict beside its gold, for a hand read."""
    by = {(r["arm"], r["idx"]): r for r in results}
    failed = {(f["arm"], f["idx"]) for f in fails if f["kind"] == "failed"} - set(by)
    L = ["# Pilot: every verdict beside its gold (plan step 3: read each by hand)", "",
         "Each block: the question, the gold (or rubric / explanation), gpt-4o's raw reply and label, the two Claude "
         "judges' labels, and the answer judged.", ""]
    claude = {tag: load_claude(man["arms"][0], tag, ref)[0] for tag in CLAUDE}
    for x in man["ids"]:
        key = (x["arm"], x["idx"])
        q = x["question_id"]
        g = ref.gold[q]
        r = by.get(key)
        status = (f"reply {r['reply']!r} -> label {r['label']} ({r['reply_class']})" if r else
                  ("FAILED (not counted as no)" if key in failed else "not judged"))
        L += [f"## {x['arm']} q{x['idx']:03d} `{q}` ({g['question_type']}{', abstention' if '_abs' in q else ''}, "
              f"{ref.split_of[q]})", "",
              f"- question: {g['question']}", f"- gold: {g['answer']}", f"- gpt-4o: {status}",
              f"- Claude: sonnet5 {claude['sonnet5'][q]}, opus55 {claude['opus55'][q]}", "",
              "<details><summary>answer judged</summary>", "", "```", answers[key], "```", "", "</details>", ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
