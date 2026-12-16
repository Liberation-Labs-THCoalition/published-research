#!/usr/bin/env python3
"""LongMemEval's OFFICIAL judge (gpt-4o-2024-08-06 with LongMemEval's own answer-check prompts) on the frozen v10
answers: four arms (v10_o55t, v10, oracle_o55t, oracle), a 20-answer pilot (cap $0.10) and the full run (cap $3.00).

Built 2026-12-12 by a subagent Nexus started (credited as "harness builder, official-judge harness run"), adapted
from our earlier OpenAI pilot judge harness for BEAM (not released): its key handling (read_key), cost cap from each
response's usage (Guard), call log (calls.jsonl rows) and resume are kept as they are. It follows a run plan decided
on 2026-12-09 (not released): four arms, a 20-answer pilot capped at $0.10, the full run capped at $3.00.

    judge_official.py --pilot --dry-run      build the pilot's 20 prompts; no client, no key, no network
    judge_official.py --full --dry-run       build all 2,000 prompts (4 arms x 500); no client, no key, no network
    judge_official.py --pilot --live --prices-checked YYYY-MM-DD    the paid pilot, cap $0.10: out_pilot/
    judge_official.py --full --live --prices-checked YYYY-MM-DD     the paid full run, cap $3.00: out_full/
    report.py [--run-dir DIR]               accuracy with 95% intervals + agreement with the Claude judges (no calls)

The official script, used as itself
- get_anscheck_prompt is taken from /mnt/data1/lme_v2/official/evaluate_qa.py at run time: its `def` is extracted
  with ast and executed on its own, so the template text is never retyped and cannot drift. (The file's top-level
  imports, openai/backoff/tqdm/numpy, are not needed for the function; ../judge.py loaded it the same way for the two
  Claude judges. The tests check the prompts byte for byte against a normal import of the module.)
- The request is the official one, read from the same file: model = model_zoo['gpt-4o'][0] (gpt-4o-2024-08-06),
  messages = [{"role": "user", "content": prompt}], and n, temperature, max_tokens = the literals in the script's
  kwargs dict. Nothing else is set.
- Abstention: the script's own rule, abstention = '_abs' in question_id. Label: the script's own rule,
  'yes' in content.strip().lower().
- The harness refuses to run if the file's kwargs keys, messages shape, label rule, abstention rule or argument
  wiring differ from what this code implements (each is pinned as source text, read with ast).

Data
- Questions and gold: the dataset build_prompts.py names (its DATASET assignment, read with ast; the file is never
  run), which must also be the file v10/split.json names, with split.json's sha256.
- Its release is named by sha256 (DATASET_RELEASES) in summary.md and report.md: the file is LongMemEval_S-CLEANED
  (the 2026-09-24 correction at the top of PROTOCOL.md and REPORT_v2.md), not the original LongMemEval_S, whatever
  its name says. Second read 2026-12-12, F1.
- Answers: baseline/<arm>/answers/q000.json .. q499.json, field "answer", passed unchanged as the hypothesis (as
  ../judge.py passed it to the Claude judges). Each arm's files must name the arm's reader model.
- idx -> question_id and dev / held: v10/split.json (dev + dev_qids, held + held_qids), cross-checked against
  prompts_meta.json (the map the Claude judges used). Any difference refuses.

Modes
- Pilot: 20 answers from v10_o55t's dev 100, balanced across the six task types (3 each; the 2 extra slots go to the
  two types with the most dev questions, ties in the official printer's type order). 2 of the 6 dev abstention
  questions are drawn first and count toward their types' quotas, so the abstention template is exercised live.
  Seeded: random.Random(f"{SEED}|abstention") and random.Random(f"{SEED}|{type}").sample over sorted candidates.
- Full: the four arms x 500, arm by arm in the plan's order (v10_o55t first), idx order within an arm, so a run
  stopped by its cap leaves the headline arm complete instead of four arms partial.
- Dry run: builds every prompt of the mode, writes them to prompts.jsonl, plus manifest.json and dry_summary.json
  (token and cost estimates, and the cap simulated on them). No client is made, no key is read, no network.

Calls, caps, failures
- One call per answer. A failed request is retried at most twice (3 requests in all); then the answer is recorded in
  failures.jsonl as kind "failed", never in results.jsonl, never as "no". A resume does not re-ask an answer recorded
  as failed unless --retry-failed is given. A reply with no text content (None, not a string, empty or whitespace
  only) or with a finish_reason other than "stop" or "length" (e.g. "content_filter") counts as a failed request
  (the official code would crash on None and label "" as "no"; the BEAM harness turned None into "". Second read
  2026-12-12, F2: "" and content_filter replies were being labelled "no"). A served model other than the requested
  snapshot stops the run and that verdict is not recorded.
- Torn rows (second read 2026-12-12, F3): a run killed or out of disk mid-write can leave a jsonl file ending in a
  cut row. append_jsonl refuses to write onto one (it used to glue the next row on, leaving the file unparseable),
  and a live run repairs them before reading its files back (repair_torn_tails: the fragment goes to <file>.torn;
  a cut calls.jsonl row is re-booked at the largest prompt's upper bound; a cut answer is asked again).
- Caps (the BEAM harness's Guard): before every request, spent + a hard upper bound of the next request (prompt
  UTF-8 bytes + 16 as tokens, + max_tokens completion tokens) must stay <= the cap (pilot $0.10, full $3.00;
  --cost-cap may only lower it), spend computed from each response's own usage at PRICE_IN / PRICE_OUT; requests
  <= ceil(1.5 x answers planned). Either cap stops the run (exit 3): answers done stay done, and a later start
  resumes (spend and request count are read back from calls.jsonl). 5 consecutive failed answers stop the run; a 401
  or insufficient_quota stops it at once. A request that times out or loses its connection is booked at its upper
  bound (it may have been billed).
- Prices: $2.50 / 1M in, $10.00 / 1M out (the plan's figure for gpt-4o, "to be confirmed on the pricing page").
  --live needs --prices-checked YYYY-MM-DD, recorded in the log and summary. If the page shows other prices, change
  PRICE_IN / PRICE_OUT before the run.
- The key is read from <OPENAI_KEY_FILE> in this process only (regular file, ours, mode 600, else
  refuse), handed to the client and never written or printed. API errors are logged by class and HTTP status only
  (OpenAI's 401 text quotes part of the key).
- Live runs need the openai package (installed in the user site on 2026-12-05, so run --live without python -I).
- Written per answer: the official label, the judge's raw reply (at most max_tokens tokens), the prompt's and the
  answer's sha256, usage, served model and system fingerprint. Prompts themselves are written only by the dry run.
"""
import argparse
import ast
import datetime
import functools
import hashlib
import json
import math
import os
import random
import re
import stat
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
LME = "/mnt/data1/lme_v2"
OFFICIAL_EVAL = os.path.join(LME, "official", "evaluate_qa.py")
OFFICIAL_PRINTER = os.path.join(LME, "official", "print_qa_metrics.py")
BUILD_PROMPTS = os.path.join(LME, "build_prompts.py")
SPLIT = os.path.join(LME, "v10", "split.json")
PROMPTS_META = os.path.join(LME, "prompts_meta.json")
BASELINE = os.path.join(LME, "baseline")

ARMS = ("v10_o55t", "v10", "oracle_o55t", "oracle")        # the plan's order; the full run goes arm by arm
ARM_READER = {"v10_o55t": "claude-opus-5-5", "v10": "claude-opus-4-6",
              "oracle_o55t": "claude-opus-5-5", "oracle": "claude-opus-4-6"}
N_QUESTIONS = 500
PILOT_ARM = "v10_o55t"
PILOT_N = 20
PILOT_ABS = 2
SEED = 20261209

KEY_FILE = os.path.expanduser("<OPENAI_KEY_FILE>")
OUT_PILOT = os.path.join(HERE, "out_pilot")
OUT_FULL = os.path.join(HERE, "out_full")
OUT_DRY_PILOT = os.path.join(HERE, "out_dryrun_pilot")
OUT_DRY_FULL = os.path.join(HERE, "out_dryrun_full")

# The dataset's release, keyed by the file's FULL sha256 (second read 2026-12-12, F1). Source: the 2026-09-24
# correction at the top of /mnt/data1/lme_v2/PROTOCOL.md and REPORT_v2.md: the file is byte-identical (sha256
# d6f21ea9d60a0d56...) to longmemeval_s_cleaned.json from the authors' Sep-2025 re-release (HF
# xiaowu0162/longmemeval-cleaned), checked then against its published hash. The full hash below is split.json's
# data_sha256, which begins with that prefix. Not re-checked against upstream here (no network).
DATASET_RELEASES = {
    "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442": {
        "name": "LongMemEval_S-cleaned (the authors' Sep-2025 re-release; file named longmemeval_s.json)",
        "caveat": "Numbers on the original LongMemEval_S (the LongMemEval paper's, and most published systems') "
                  "are on another dataset version: a comparison with them crosses dataset versions as well as "
                  "readers and judges. Source: the 2026-09-24 correction in PROTOCOL.md / REPORT_v2.md."},
}


def dataset_release(sha256):
    r = DATASET_RELEASES.get(sha256)
    if r:
        return r["name"], r["caveat"]
    return ("release NOT identified (its sha256 is not in DATASET_RELEASES)",
            "Which LongMemEval release this file is has not been established: compare with no published number "
            "until it is.")


ZOO_KEY = "gpt-4o"
MODEL = "gpt-4o-2024-08-06"                     # must equal model_zoo['gpt-4o'][0] in the official file (checked)
PRICE_IN, PRICE_OUT = 2.50 / 1e6, 10.00 / 1e6   # the plan's figure; --live records --prices-checked
COST_CAP_PILOT = 0.10                           # the run plan's pilot cap (decided 2026-12-09)
COST_CAP_FULL = 3.00                            # the same decision: four arms, cap $3
CALLS_FACTOR = 1.5
VALID_FINISH = ("stop", "length")               # any other finish_reason (content_filter, ...) is a failed request
ATTEMPTS = 3                                    # one request + at most two retries
BREAKER = 5                                     # consecutive failed answers that stop a run
CLIENT_FACTORY = None                           # tests only: a fake OpenAI client maker; None = the openai package

# Source text the official file must contain for this harness to be a faithful copy of its behaviour (ast.unparse).
PIN_KWARGS = {"model": "metric_model", "messages": "[{'role': 'user', 'content': prompt}]"}
PIN_ASSIGN = {
    "eval_response": "completion.choices[0].message.content.strip()",
    "label": "'yes' in eval_response.lower()",
    "qtype": "qid2qtype[entry['question_id']]",
    "q": "qid2qdata[entry['question_id']]['question']",
    "ans": "qid2qdata[entry['question_id']]['answer']",
    "hyp": "entry['hypothesis']",
}
PIN_CALL = "get_anscheck_prompt(qtype, q, ans, hyp, abstention='_abs' in entry['question_id'])"


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha_text(t):
    return hashlib.sha256(t.encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_jsonl(path, row):
    """Appends one row. Refuses to write onto a torn last row (no final newline): gluing a row onto a fragment made
    the file unparseable (second read F3). A live run repairs torn rows first (repair_torn_tails)."""
    data = (json.dumps(row, sort_keys=True) + "\n").encode()
    with open(path, "a+b") as f:
        if f.seek(0, os.SEEK_END) > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                raise RuntimeError(f"{os.path.basename(path)} ends in a torn row: refusing to append onto it "
                                   f"(a resume of judge_official.py repairs it first)")
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def torn_tail(path):
    """Bytes after the last newline of a file (0 if it is missing, empty or ends in a newline): a cut row."""
    try:
        f = open(path, "rb")
    except FileNotFoundError:
        return 0
    with f:
        size = pos = f.seek(0, os.SEEK_END)
        while pos > 0:
            step = min(1 << 16, pos)
            f.seek(pos - step)
            k = f.read(step).rfind(b"\n")
            if k >= 0:
                return size - (pos - step + k + 1)
            pos -= step
        return size


def repair_torn_tails(out, bound_tokens, completion_tokens, log):
    """Before a live run reads calls/results/failures back: each file's cut last row (torn_tail) is appended to
    <file>.torn and removed from the file. results/failures: the answer is simply asked again. calls: the cut row
    recorded a request that ran and may have been billed, so a placeholder row (error "TornRow") books it at the
    given upper bound (the largest prompt of the run + max_tokens): the spend read back is never lower."""
    for name in ("calls.jsonl", "results.jsonl", "failures.jsonl"):
        p = os.path.join(out, name)
        n = torn_tail(p)
        if not n:
            continue
        with open(p, "r+b") as f:
            start = f.seek(-n, os.SEEK_END)
            frag = f.read()
            with open(p + ".torn", "ab") as t:          # kept first, so a crash below loses nothing
                t.write(frag + b"\n")
                t.flush()
                os.fsync(t.fileno())
            f.seek(start)
            if name == "calls.jsonl":
                f.write((json.dumps({"key": None, "i": None, "kind": "torn_row", "prompt_chars": None,
                                     "seconds": 0.0, "verdict": None, "error": "TornRow",
                                     "prompt_tokens": bound_tokens, "completion_tokens": completion_tokens,
                                     "usage_estimated": True, "booked": "upper_bound", "attempt": None,
                                     "at": now()}, sort_keys=True) + "\n").encode())
            f.truncate()
            f.flush()
            os.fsync(f.fileno())
        log(f"repaired a torn last row in {name}: {n} bytes moved to {name}.torn; " + {
            "calls.jsonl": f"that request re-booked at the upper bound ({bound_tokens} + {completion_tokens} tokens)",
            "results.jsonl": "its answer is asked again",
            "failures.jsonl": "the failure it recorded is dropped, so that answer may be asked again"}[name])


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        lines = f.read().split("\n")
    return [json.loads(l) for l in lines[:-1] if l.strip()]          # an unterminated last line is not a row


def _quiet_excepthook(etype, value, tb):
    """A traceback's message could quote an API error: print where, never the message."""
    import traceback
    where = [f"{os.path.basename(f.filename)}:{f.lineno}" for f in traceback.extract_tb(tb)]
    sys.stderr.write(f"{etype.__name__} at {' <- '.join(reversed(where))} (message withheld)\n")


def _assign_name(n):
    return n.targets[0].id if isinstance(n, ast.Assign) and len(n.targets) == 1 \
        and isinstance(n.targets[0], ast.Name) else None


# ---------------------------------------------------------------- the official script
class Official:
    """get_anscheck_prompt and the request settings, read from official/evaluate_qa.py (see the module doc)."""

    def __init__(self, path=OFFICIAL_EVAL):
        with open(path, "rb") as f:
            raw = f.read()
        self.path, self.sha256 = path, hashlib.sha256(raw).hexdigest()
        tree = ast.parse(raw.decode(), filename=path)
        fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_anscheck_prompt"]
        if len(fns) != 1:
            raise SystemExit(f"{path}: {len(fns)} top-level get_anscheck_prompt definitions, want 1: refusing")
        ns = {}
        exec(compile(ast.Module(body=fns, type_ignores=[]), path, "exec"), ns)
        self.get_anscheck_prompt = ns["get_anscheck_prompt"]

        zoo = [n for n in tree.body if _assign_name(n) == "model_zoo"]
        if len(zoo) != 1:
            raise SystemExit(f"{path}: no single model_zoo assignment: refusing")
        self.model_zoo = ast.literal_eval(zoo[0].value)
        if tuple(self.model_zoo.get(ZOO_KEY, ())) != (MODEL, "openai"):
            raise SystemExit(f"{path}: model_zoo[{ZOO_KEY!r}] is {self.model_zoo.get(ZOO_KEY)!r}, "
                             f"not ({MODEL!r}, 'openai'): refusing")
        self.model = self.model_zoo[ZOO_KEY][0]

        kws = [n for n in ast.walk(tree) if _assign_name(n) == "kwargs" and isinstance(n.value, ast.Dict)]
        if len(kws) != 1:
            raise SystemExit(f"{path}: {len(kws)} kwargs dict assignments, want 1: refusing")
        d = {}
        for k, v in zip(kws[0].value.keys, kws[0].value.values):
            if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                raise SystemExit(f"{path}: a kwargs key is not a string literal: refusing")
            d[k.value] = v
        if set(d) != {"model", "messages", "n", "temperature", "max_tokens"}:
            raise SystemExit(f"{path}: the request sets {sorted(d)}, not exactly model, messages, n, temperature, "
                             f"max_tokens: refusing")
        for k, want in PIN_KWARGS.items():
            if ast.unparse(d[k]) != want:
                raise SystemExit(f"{path}: kwargs[{k!r}] is {ast.unparse(d[k])!r}, not {want!r}: refusing")
        try:
            self.n = ast.literal_eval(d["n"])
            self.temperature = ast.literal_eval(d["temperature"])
            self.max_tokens = ast.literal_eval(d["max_tokens"])
        except ValueError:
            raise SystemExit(f"{path}: n, temperature or max_tokens is not a literal: refusing") from None
        if not (isinstance(self.max_tokens, int) and self.max_tokens > 0):
            raise SystemExit(f"{path}: max_tokens {self.max_tokens!r} is not a positive int: refusing")

        seen = {}
        for n in ast.walk(tree):
            name = _assign_name(n)
            if name in PIN_ASSIGN:
                seen.setdefault(name, set()).add(ast.unparse(n.value))
        for name, want in PIN_ASSIGN.items():
            if seen.get(name) != {want}:
                raise SystemExit(f"{path}: {name} = {sorted(seen.get(name, []))}, not [{want!r}]: refusing")
        calls = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "get_anscheck_prompt"]
        if calls != [PIN_CALL]:
            raise SystemExit(f"{path}: the prompt call is {calls}, not [{PIN_CALL!r}]: refusing")

    @staticmethod
    def is_abstention(question_id):
        return "_abs" in question_id                    # the official call: abstention='_abs' in entry['question_id']

    @staticmethod
    def label(content):
        eval_response = content.strip()                 # the official two lines, in order
        return "yes" in eval_response.lower()

    def prompt(self, question_type, question, gold, hypothesis, question_id):
        return self.get_anscheck_prompt(question_type, question, gold, hypothesis,
                                        abstention=self.is_abstention(question_id))

    def request(self):
        """The request's settings except messages: exactly what the official kwargs set."""
        return {"model": self.model, "n": self.n, "temperature": self.temperature, "max_tokens": self.max_tokens}


def official_types(path=OFFICIAL_PRINTER):
    """The six task types in the official printer's order (type2acc = {t: [] for t in [...]}), read with ast."""
    with open(path) as f:
        tree = ast.parse(f.read(), filename=path)
    found = []
    for n in ast.walk(tree):
        if _assign_name(n) == "type2acc" and isinstance(n.value, ast.DictComp) \
                and isinstance(n.value.generators[0].iter, ast.List):
            found.append(ast.literal_eval(n.value.generators[0].iter))
    if len(found) != 1:
        raise SystemExit(f"{path}: no single type2acc list: refusing")
    return tuple(found[0])


# ---------------------------------------------------------------- reference data, answers, items
def dataset_path(build_prompts=BUILD_PROMPTS):
    """The DATASET = Path("...") literal in build_prompts.py (read with ast; that file is never run: it writes)."""
    with open(build_prompts) as f:
        tree = ast.parse(f.read(), filename=build_prompts)
    vals = []
    for n in tree.body:
        if _assign_name(n) == "DATASET":
            v = n.value
            if not (isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "Path"
                    and len(v.args) == 1 and not v.keywords and isinstance(v.args[0], ast.Constant)
                    and isinstance(v.args[0].value, str)):
                raise SystemExit(f"{build_prompts}: DATASET is not Path('<literal>'): refusing")
            vals.append(v.args[0].value)
    if len(vals) != 1:
        raise SystemExit(f"{build_prompts}: {len(vals)} DATASET assignments, want 1: refusing")
    return vals[0]


class Reference:
    def __init__(self, **kw):
        self.__dict__.update(kw)


@functools.lru_cache(maxsize=4)
def load_reference(split_path=SPLIT, meta_path=PROMPTS_META, build_prompts=BUILD_PROMPTS):
    """Questions + gold from the dataset build_prompts.py names; idx -> question_id and dev/held from split.json,
    cross-checked against prompts_meta.json. Cached per arguments (the dataset is 277 MB). Treat as read-only."""
    path = dataset_path(build_prompts)
    with open(split_path, "rb") as f:
        split_raw = f.read()
    split = json.loads(split_raw)
    if split.get("data_file") != path:
        raise SystemExit(f"split.json names {split.get('data_file')!r}, build_prompts.py {path!r}: refusing")
    idx2q = {}
    for part in ("dev", "held"):
        ids, qids = split[part], split[f"{part}_qids"]
        if len(ids) != len(qids):
            raise SystemExit(f"split.json: {part} and {part}_qids differ in length: refusing")
        for i, q in zip(ids, qids):
            if i in idx2q:
                raise SystemExit(f"split.json: idx {i} is listed twice: refusing")
            idx2q[i] = q
    if sorted(idx2q) != list(range(N_QUESTIONS)) or len(set(idx2q.values())) != N_QUESTIONS:
        raise SystemExit("split.json: dev + held is not idx 0..499 with 500 distinct question ids: refusing")
    with open(meta_path) as f:
        meta = json.load(f)
    if {r["idx"]: r["question_id"] for r in meta} != idx2q or len(meta) != N_QUESTIONS:
        raise SystemExit("split.json and prompts_meta.json map idx to question_id differently: refusing")
    data_sha = file_sha256(path)
    if data_sha != split.get("data_sha256"):
        raise SystemExit("the dataset's sha256 differs from split.json's data_sha256: refusing")
    with open(path) as f:
        ds = json.load(f)
    gold = {}
    for e in ds:
        q = e["question_id"]
        if q in gold:
            raise SystemExit(f"dataset: question_id {q} twice: refusing")
        gold[q] = {"question_type": e["question_type"], "question": e["question"], "answer": e["answer"]}
    del ds
    if set(gold) != set(idx2q.values()):
        raise SystemExit("the dataset's question ids are not split.json's: refusing")
    for r in meta:
        if r["question_type"] != gold[r["question_id"]]["question_type"]:
            raise SystemExit("prompts_meta.json and the dataset disagree on a question type: refusing")
    split_of = {q: "dev" for q in split["dev_qids"]}
    split_of.update({q: "held" for q in split["held_qids"]})
    return Reference(path=path, sha256=data_sha, split_path=split_path,
                     split_sha256=hashlib.sha256(split_raw).hexdigest(), gold=gold, idx2q=idx2q, split_of=split_of)


def load_answers(arm, baseline=None):
    """{idx: answer text} for one arm: exactly q000.json .. q499.json, each naming its idx and the arm's reader."""
    d = os.path.join(baseline or BASELINE, arm, "answers")
    want = [f"q{i:03d}.json" for i in range(N_QUESTIONS)]
    names = sorted(os.listdir(d))
    if names != want:
        raise SystemExit(f"{arm}: answers/ holds {len(names)} entries, not exactly q000.json..q499.json "
                         f"(extra {sorted(set(names) - set(want))[:3]}, missing {sorted(set(want) - set(names))[:3]})"
                         f": refusing")
    out = {}
    for i, name in enumerate(want):
        with open(os.path.join(d, name)) as f:
            r = json.load(f)
        if r.get("idx") != i or not isinstance(r.get("answer"), str):
            raise SystemExit(f"{arm}/{name}: idx or answer malformed: refusing")
        if r.get("model") != ARM_READER[arm]:
            raise SystemExit(f"{arm}/{name}: reader {r.get('model')!r}, expected {ARM_READER[arm]!r}: refusing")
        out[i] = r["answer"]
    return out


def build_items(off, ref, arms, baseline=None):
    """{(arm, idx): item}: every prompt of the given arms, built with the official function."""
    items = {}
    for arm in arms:
        answers = load_answers(arm, baseline)
        for idx in range(N_QUESTIONS):
            qid = ref.idx2q[idx]
            g = ref.gold[qid]
            prompt = off.prompt(g["question_type"], g["question"], g["answer"], answers[idx], qid)
            items[(arm, idx)] = {"arm": arm, "idx": idx, "question_id": qid, "question_type": g["question_type"],
                                 "abstention": off.is_abstention(qid), "split": ref.split_of[qid],
                                 "answer_sha256": sha_text(answers[idx]), "prompt": prompt,
                                 "prompt_sha256": sha_text(prompt)}
    return items


# ---------------------------------------------------------------- what to judge, in which order
def pilot_draw(ref, types, seed=SEED, n=PILOT_N, n_abs=PILOT_ABS):
    """[idx] of PILOT_ARM's dev split, balanced across task types (see the module doc)."""
    qtype = {q: ref.gold[q]["question_type"] for q in ref.gold}
    dev = sorted(q for q, s in ref.split_of.items() if s == "dev")
    if set(qtype[q] for q in dev) != set(types):
        raise SystemExit("the dev split's task types are not the official printer's six: refusing")
    count = Counter(qtype[q] for q in dev)
    base, extra = divmod(n, len(types))
    big = sorted(types, key=lambda t: (-count[t], types.index(t)))[:extra]
    quota = {t: base + (1 if t in big else 0) for t in types}
    abs_dev = sorted(q for q in dev if Official.is_abstention(q))
    picked = random.Random(f"{seed}|abstention").sample(abs_dev, n_abs)
    chosen = list(picked)
    for t in types:
        have = sum(1 for q in picked if qtype[q] == t)
        need = quota[t] - have
        cand = sorted(q for q in dev if qtype[q] == t and not Official.is_abstention(q))
        if need < 0 or len(cand) < need:
            raise SystemExit(f"pilot draw: type {t} cannot take {quota[t]} (abstention {have}, "
                             f"candidates {len(cand)}): refusing")
        chosen += random.Random(f"{seed}|{t}").sample(cand, need)
    q2idx = {q: i for i, q in ref.idx2q.items()}
    return sorted(q2idx[q] for q in chosen)


def pilot_order(idxs, ref, types):
    """Round robin over task types, so a pilot stopped by its cap is still spread over all six."""
    by = {t: [i for i in idxs if ref.gold[ref.idx2q[i]]["question_type"] == t] for t in types}
    out = []
    for k in range(max(len(v) for v in by.values())):
        for t in types:
            if k < len(by[t]):
                out.append((PILOT_ARM, by[t][k]))
    return out


def ids_sha(chosen, items):
    return sha_text("".join(f"{a}\t{i}\t{items[(a, i)]['question_id']}\n" for a, i in sorted(chosen)))


def manifest_for(mode, chosen, items, off, ref, types):
    return {"mode": mode, "arms": sorted({a for a, _ in chosen}, key=ARMS.index),
            "seed": SEED if mode == "pilot" else None,
            "method": ("v10_o55t dev split: 2 abstention ids drawn first (random.Random(f'{seed}|abstention')), "
                       "then each task type filled to its quota (3; +1 for the two types with the most dev "
                       "questions) from its non-abstention dev ids (random.Random(f'{seed}|{type}'))"
                       if mode == "pilot" else "every answer of the four arms, arm by arm in the plan's order"),
            "n": len(chosen), "ids": [{"arm": a, "idx": i, "question_id": items[(a, i)]["question_id"]}
                                      for a, i in chosen],
            "ids_sha256": ids_sha(chosen, items), "official_evaluate_qa": off.path,
            "official_evaluate_qa_sha256": off.sha256, "request": off.request(), "types": list(types),
            "dataset": ref.path, "dataset_sha256": ref.sha256, "split": ref.split_path,
            "split_sha256": ref.split_sha256,
            "answer_sha256": {f"{a}\t{i}": items[(a, i)]["answer_sha256"] for a, i in chosen},
            "prompt_sha256": {f"{a}\t{i}": items[(a, i)]["prompt_sha256"] for a, i in chosen}}


def write_manifest(out, man):
    """Writes manifest.json, or checks the one on disk: a resume must judge the same answers with the same prompts
    (same official file, data, answers and request)."""
    path = os.path.join(out, "manifest.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != json.loads(json.dumps(man)):
            diff = sorted(k for k in set(old) | set(man) if old.get(k) != json.loads(json.dumps(man)).get(k))
            raise SystemExit(f"manifest.json on disk differs from this run in {diff}: refusing (a changed set "
                             f"needs a new folder)")
        return old
    with open(path, "x") as f:
        json.dump(man, f, indent=1, sort_keys=True)
        f.write("\n")
    return man


# ---------------------------------------------------------------- caps (the BEAM harness's Guard, unchanged)
class CapReached(RuntimeError):
    def __init__(self, which, detail):
        super().__init__(f"{which} cap: {detail}")
        self.which = which


class Guard:
    """Counts requests and spend. before() refuses a request that could take spend past the cap or the request
    count past max_calls; add() books a request's real usage. enforce=False (dry run) only records the first trip.
    min_completion: the completion-token bound of a request (here the official max_tokens)."""

    def __init__(self, cap_usd, max_calls, spent=0.0, requests=0, max_completion=0, enforce=True, min_completion=512):
        self.cap, self.max_calls, self.enforce = cap_usd, max_calls, enforce
        self.spent, self.requests = spent, requests
        self.max_completion = max_completion
        self.min_completion = min_completion
        self.prompt_tokens = self.completion_tokens = 0
        self.tripped = None

    @staticmethod
    def cost(prompt_tokens, completion_tokens):
        return prompt_tokens * PRICE_IN + completion_tokens * PRICE_OUT

    def projected(self, prompt_bytes):
        return self.spent + self.cost(prompt_bytes, max(self.max_completion, self.min_completion))

    def before(self, prompt_bytes):
        why = None
        if self.max_calls is not None and self.requests >= self.max_calls:
            why = ("max-calls", f"{self.requests} requests made, cap {self.max_calls}")
        elif self.projected(prompt_bytes) > self.cap:
            why = ("cost", f"spent ${self.spent:.4f}; the next request could reach "
                           f"${self.projected(prompt_bytes):.4f} > ${self.cap:.2f}")
        if why:
            if self.tripped is None:
                self.tripped = {"which": why[0], "detail": why[1], "at_request": self.requests}
            if self.enforce:
                raise CapReached(*why)
        self.requests += 1

    def add(self, prompt_tokens, completion_tokens):
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.max_completion = max(self.max_completion, completion_tokens)
        self.spent += self.cost(prompt_tokens, completion_tokens)


# ---------------------------------------------------------------- the judge
class ApiFatal(RuntimeError):
    pass


class ApiTransient(RuntimeError):
    pass


def reply_class(content):
    """For the record only (the label is Official.label): 'yes' if the official rule says yes, 'no' if the reply
    contains 'no', else 'other' (labelled no by the official rule, flagged for a human)."""
    low = content.strip().lower()
    return "yes" if "yes" in low else ("no" if "no" in low else "other")


def _safe(x, n=64):
    return None if x is None else re.sub(r"[^A-Za-z0-9._:-]", "?", str(x))[:n]


class OpenAIJudge:
    """gpt-4o-2024-08-06 through the openai package, with the official request settings. The client is made by
    `client_factory(key)` (tests pass a fake). Every request is booked in calls.jsonl (no text) and passes the guard
    first; the request/retry/error handling is the BEAM harness's, with the official kwargs."""
    TRANSIENT = ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError")
    BILLABLE_FAILURES = ("APITimeoutError", "APIConnectionError")   # the request may have run and been billed
    sleep = staticmethod(time.sleep)                                # tests replace it

    def __init__(self, guard, calls_log, key, request, client_factory=None, attempts=ATTEMPTS):
        self.guard, self.calls_log, self.calls = guard, calls_log, []
        self.current_key = None
        self._cur = (None, None)
        self.request = dict(request)
        self.model = self.request["model"]
        if client_factory is None:
            from openai import OpenAI

            def client_factory(k):
                return OpenAI(api_key=k, base_url="https://api.openai.com/v1", max_retries=0, timeout=120.0)
        self.client = client_factory(key)
        self.attempts = attempts

    def book_failed(self, error, prompt_tokens, completion_tokens, attempt, seconds, booked=None, estimated=None):
        """A request that failed. Booked in calls.jsonl (with whatever cost it may have run up) so a resume reads
        the spend and the request count back; verdict None."""
        kind, chars = self._cur
        row = {"key": self.current_key, "i": len(self.calls), "kind": kind, "prompt_chars": chars,
               "seconds": round(seconds, 3), "verdict": None, "error": error, "prompt_tokens": prompt_tokens,
               "completion_tokens": completion_tokens,
               "usage_estimated": bool(prompt_tokens or completion_tokens) if estimated is None else estimated,
               "booked": booked or ("upper_bound" if (prompt_tokens or completion_tokens) else "none"),
               "attempt": attempt, "at": now()}
        self.calls.append(row)
        append_jsonl(self.calls_log, row)

    @staticmethod
    def _error_code(e):
        """OpenAI's error code ('insufficient_quota', ...) if the exception carries one; never its message."""
        code = getattr(e, "code", None)
        body = getattr(e, "body", None)
        if code is None and isinstance(body, dict):
            code = body.get("code")
            if code is None and isinstance(body.get("error"), dict):
                code = body["error"].get("code")
        return code if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,64}", code) else None

    def ask(self, prompt):
        """One answer check: (reply text, meta). Raises CapReached, ApiFatal, or ApiTransient (all attempts failed)."""
        msgs = [{"role": "user", "content": prompt}]
        chars = len(prompt)
        bound = len(prompt.encode()) + 16               # prompt tokens <= bytes (+ message overhead)
        self._cur = ("anscheck", chars)
        t0 = time.time()
        text, meta = self._request(msgs, bound, chars)
        row = {"key": self.current_key, "i": len(self.calls), "kind": "anscheck", "prompt_chars": chars,
               "seconds": round(time.time() - t0, 3), "verdict": Official.label(text), **meta, "at": now()}
        self.calls.append(row)
        append_jsonl(self.calls_log, row)
        return text, meta

    def _request(self, msgs, bound, chars):
        last = None
        for k in range(1, self.attempts + 1):
            self.guard.before(bound)                # every HTTP request counts toward max-calls
            t0 = time.time()
            try:
                r = self.client.chat.completions.create(messages=msgs, **self.request)
            except Exception as e:                  # class + status only: OpenAI's error text can quote the key
                name = type(e).__name__
                mro = {c.__name__ for c in type(e).__mro__}
                status = getattr(e, "status_code", None)
                code = self._error_code(e)
                last = f"{name}:{status}" + (f":{code}" if code else "")
                if mro & set(self.BILLABLE_FAILURES):   # may have been billed: book the upper bound, never zero
                    pt, ct = bound, max(self.guard.max_completion, self.guard.min_completion)
                    self.guard.add(pt, ct)
                else:
                    pt = ct = 0
                self.book_failed(last, pt, ct, k, time.time() - t0)
                if code == "insufficient_quota" or status == 401:
                    raise ApiFatal(last) from None  # circuit breaker: never retry a quota or auth error
                if name in ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError"):
                    raise ApiFatal(last) from None
                if name not in self.TRANSIENT and not (isinstance(status, int) and status >= 500):
                    raise ApiFatal(last) from None
                self.sleep(min(60, 5 * k))
                continue
            u = getattr(r, "usage", None)
            try:
                pt, ct, est = int(u.prompt_tokens), int(u.completion_tokens), False
            except Exception:                       # billed but unreported: book the bound, never zero
                pt, ct, est = bound, max(self.guard.max_completion, self.guard.min_completion), True
            self.guard.add(pt, ct)
            try:
                text = r.choices[0].message.content
                finish = r.choices[0].finish_reason
            except Exception:
                text = finish = None
            if not (isinstance(text, str) and text.strip()) or finish not in VALID_FINISH:
                # no reply to label ("" / whitespace too), or one cut by the content filter: a failed request,
                # never a "no" (second read F2). "length" stays valid: max_tokens cuts it, as in the official run.
                last = "NoTextContent" if not (isinstance(text, str) and text.strip()) \
                    else f"FinishReason:{_safe(finish, 32)}"
                self.book_failed(last, pt, ct, k, time.time() - t0, booked="upper_bound" if est else "usage",
                                 estimated=est)
                continue
            return text, {"prompt_tokens": pt, "completion_tokens": ct, "usage_estimated": est,
                          "served_model": _safe(getattr(r, "model", None)),
                          "system_fingerprint": _safe(getattr(r, "system_fingerprint", None)),
                          "finish_reason": _safe(finish), "attempts": k}
        raise ApiTransient(last)


def read_key(path):
    """The key, from a regular file we own with mode 600. Never printed, logged or written."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SystemExit("the key file is not a regular file: refusing")
        if st.st_uid != os.getuid():
            raise SystemExit("the key file is not owned by this user: refusing")
        if stat.S_IMODE(st.st_mode) != 0o600:
            raise SystemExit(f"the key file's mode is {stat.S_IMODE(st.st_mode):o}, not 600: refusing")
        key = os.read(fd, 4096).decode().strip()
    finally:
        os.close(fd)
    if not key:
        raise SystemExit("the key file is empty: refusing")
    return key


# ---------------------------------------------------------------- judging
def judge_all(order, items, judge, out, log, breaker=BREAKER, skip_failed=True):
    """Judge each (arm, idx) not already in results.jsonl (nor, unless skip_failed is False, recorded as failed).
    Returns (n_done_now, stop_reason or None)."""
    res_path = os.path.join(out, "results.jsonl")
    fail_path = os.path.join(out, "failures.jsonl")
    done = {(r["arm"], r["idx"]) for r in read_jsonl(res_path)}
    failed = {(f["arm"], f["idx"]) for f in read_jsonl(fail_path) if f["kind"] == "failed"} - done
    skip = done | (failed if skip_failed else set())
    if failed:
        log(f"{len(failed)} answer(s) recorded as failed earlier: "
            f"{'not re-asked (--retry-failed re-asks them)' if skip_failed else 're-asked (--retry-failed)'}")
    n = consecutive = 0
    for pos, (arm, idx) in enumerate(order, 1):
        if (arm, idx) in skip:
            continue
        it = items[(arm, idx)]
        judge.current_key = f"{arm}|{idx:03d}|{it['question_id']}"
        before = len(judge.calls)
        t0 = time.time()
        try:
            text, meta = judge.ask(it["prompt"])
        except CapReached as e:
            log(f"STOP {e.which} cap reached before {arm} q{idx:03d} (position {pos} of {len(order)}): {e}")
            append_jsonl(fail_path, {"arm": arm, "idx": idx, "question_id": it["question_id"],
                                     "kind": f"cap:{e.which}", "requests": len(judge.calls) - before, "at": now()})
            return n, f"cap:{e.which}"
        except ApiFatal as e:
            log(f"STOP API error {e} (class:status) on {arm} q{idx:03d}")
            append_jsonl(fail_path, {"arm": arm, "idx": idx, "question_id": it["question_id"], "kind": f"api:{e}",
                                     "requests": len(judge.calls) - before, "at": now()})
            return n, f"api:{e}"
        except ApiTransient as e:
            append_jsonl(fail_path, {"arm": arm, "idx": idx, "question_id": it["question_id"], "kind": "failed",
                                     "why": str(e), "requests": len(judge.calls) - before, "at": now()})
            log(f"fail {arm} q{idx:03d}: {e} after {len(judge.calls) - before} request(s); recorded as failed "
                f"(not as no)")
            consecutive += 1
            if breaker and consecutive >= breaker:
                log(f"STOP circuit breaker: {consecutive} consecutive failed answers (resumable)")
                return n, f"breaker:{consecutive}-consecutive-failures"
            continue
        if meta.get("served_model") != judge.model:
            append_jsonl(fail_path, {"arm": arm, "idx": idx, "question_id": it["question_id"],
                                     "kind": "served_model_mismatch", "served_model": meta.get("served_model"),
                                     "requests": len(judge.calls) - before, "at": now()})
            log(f"STOP served model {meta.get('served_model')} is not the requested {judge.model}; that verdict is "
                f"not recorded")
            return n, "api:served-model-mismatch"
        consecutive = 0
        calls = judge.calls[before:]
        row = {"arm": arm, "idx": idx, "question_id": it["question_id"], "question_type": it["question_type"],
               "abstention": it["abstention"], "split": it["split"], "answer_sha256": it["answer_sha256"],
               "prompt_sha256": it["prompt_sha256"], "judge_model": judge.model,
               "served_model": meta.get("served_model"), "system_fingerprint": meta.get("system_fingerprint"),
               "finish_reason": meta.get("finish_reason"), "label": Official.label(text), "reply": text,
               "reply_class": reply_class(text), "requests": len(calls), "attempts": meta.get("attempts"),
               "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
               "completion_tokens": sum(c["completion_tokens"] for c in calls),
               "usage_estimated": any(c.get("usage_estimated") for c in calls),
               "seconds": round(time.time() - t0, 3), "at": now()}
        row["cost_usd"] = Guard.cost(row["prompt_tokens"], row["completion_tokens"])
        append_jsonl(res_path, row)
        n += 1
    return n, None


# ---------------------------------------------------------------- summaries
def summarize_run(out, man, info, stop):
    results = read_jsonl(os.path.join(out, "results.jsonl"))
    calls = read_jsonl(os.path.join(out, "calls.jsonl"))
    fails = read_jsonl(os.path.join(out, "failures.jsonl"))
    judged = {(r["arm"], r["idx"]) for r in results}
    failed = sorted({(f["arm"], f["idx"]) for f in fails if f["kind"] == "failed"} - judged)
    pt = sum(c["prompt_tokens"] for c in calls)
    ct = sum(c["completion_tokens"] for c in calls)
    labels = {}
    for arm in man["arms"]:
        rs = [r for r in results if r["arm"] == arm]
        labels[arm] = {"planned": sum(1 for x in man["ids"] if x["arm"] == arm), "judged": len(rs),
                       "yes": sum(1 for r in rs if r["label"]), "no": sum(1 for r in rs if not r["label"]),
                       "failed": sum(1 for a, _ in failed if a == arm),
                       "reply_classes": dict(Counter(r["reply_class"] for r in rs))}
    s = {"at": now(), "out": out, "mode": man["mode"], "judge_model_requested": MODEL, "request": man["request"],
         "served_models": dict(Counter(c.get("served_model") or "none (failed request)" for c in calls)),
         "system_fingerprints": dict(Counter(str(c.get("system_fingerprint")) for c in calls if not c.get("error"))),
         "usage_estimated": any(c.get("usage_estimated") for c in calls),
         "manifest_ids_sha256": man["ids_sha256"], "answers_planned": man["n"], "answers_judged": len(results),
         "answers_failed": [f"{a}|{i:03d}" for a, i in failed], "labels": labels,
         "requests": len(calls), "requests_failed": dict(Counter(c["error"] for c in calls if c.get("error"))),
         "requests_booked_upper_bound": sum(1 for c in calls if c.get("booked") == "upper_bound"),
         "prompt_tokens": pt, "completion_tokens": ct, "cost_usd": Guard.cost(pt, ct),
         "price_per_1M": {"in": PRICE_IN * 1e6, "out": PRICE_OUT * 1e6},
         "failures_by_kind": dict(Counter(f["kind"] for f in fails)), "stop": stop, **info}
    s["dataset"], s["dataset_sha256"] = man["dataset"], man["dataset_sha256"]
    s["dataset_release"], s["dataset_caveat"] = dataset_release(man["dataset_sha256"])
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1, sort_keys=True)
        f.write("\n")
    L = [f"# LongMemEval official judge ({MODEL}) on frozen v10 answers: {man['mode']} run", "",
         f"- dataset: **{s['dataset_release']}**; file {s['dataset']}, sha256 `{s['dataset_sha256']}`. "
         f"{s['dataset_caveat']}",
         f"- at {s['at']}; request {s['request']}; served {s['served_models']}; fingerprints "
         f"{s['system_fingerprints']}",
         f"- answers judged {s['answers_judged']} of {s['answers_planned']}; failed (not counted as no) "
         f"{len(failed)}{': ' + ', '.join(s['answers_failed'][:20]) if failed else ''}",
         f"- requests {s['requests']} (cap {info.get('max_calls_cap')}); failed requests "
         f"{s['requests_failed'] or 'none'}; booked at upper bound {s['requests_booked_upper_bound']}",
         f"- tokens in {pt}, out {ct}; cost ${s['cost_usd']:.4f} (cap ${info.get('cost_cap_usd'):.2f}; prices "
         f"${PRICE_IN * 1e6:.2f}/${PRICE_OUT * 1e6:.2f} per 1M, checked {info.get('prices_checked')})"
         f"{' (some usage ESTIMATED)' if s['usage_estimated'] else ''}",
         f"- stop: {stop or 'none (ran to the end)'}; failures by kind {s['failures_by_kind'] or 'none'}", ""]
    for arm, v in labels.items():
        L.append(f"- {arm}: judged {v['judged']} of {v['planned']}, yes {v['yes']}, no {v['no']}, failed "
                 f"{v['failed']}, reply classes {v['reply_classes']}")
    L += ["", "Accuracy, intervals and agreement with the Claude judges: report.py."]
    md = "\n".join(L) + "\n"
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(md)
    return s, md


def _median(xs):
    xs = sorted(xs)
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def dry_run_outputs(out, man, order, items, off, cap, max_calls):
    """prompts.jsonl (every prompt, in run order) and dry_summary.json: sizes, token/cost estimates and the cap
    simulated twice (on estimated usage, and on the hard upper bound)."""
    req = off.request()
    with open(os.path.join(out, "prompts.jsonl"), "w") as f:
        for arm, idx in order:
            it = items[(arm, idx)]
            row = {k: it[k] for k in ("arm", "idx", "question_id", "question_type", "abstention", "split",
                                      "answer_sha256", "prompt_sha256", "prompt")}
            row["request"] = {**req, "messages": [{"role": "user", "content": "<prompt>"}]}
            f.write(json.dumps(row, sort_keys=True) + "\n")
    est = Guard(cap, max_calls, enforce=False, min_completion=off.max_tokens)
    upper = Guard(cap, max_calls, enforce=False, min_completion=off.max_tokens)
    per_arm = {}
    for arm, idx in order:
        it = items[(arm, idx)]
        chars, bound = len(it["prompt"]), len(it["prompt"].encode()) + 16
        est.before(bound)
        est.add(math.ceil(chars / 4) + 7, 1)        # ~4 chars a token + chat overhead; a one-token yes/no reply
        upper.before(bound)
        upper.add(bound, off.max_tokens)
        a = per_arm.setdefault(arm, {"n": 0, "chars": [], "bound_tokens": 0, "types": Counter(),
                                     "splits": Counter(), "abstention": 0})
        a["n"] += 1
        a["chars"].append(chars)
        a["bound_tokens"] += bound
        a["types"][it["question_type"]] += 1
        a["splits"][it["split"]] += 1
        a["abstention"] += it["abstention"]
    arms = {}
    for arm, a in per_arm.items():
        arms[arm] = {"n": a["n"], "types": dict(a["types"]), "splits": dict(a["splits"]),
                     "abstention": a["abstention"], "prompt_chars": {"min": min(a["chars"]), "median": _median(a["chars"]),
                                                                    "max": max(a["chars"]), "total": sum(a["chars"])},
                     "est_cost_usd": Guard.cost(sum(math.ceil(c / 4) + 7 for c in a["chars"]), a["n"]),
                     "upper_bound_cost_usd": Guard.cost(a["bound_tokens"], a["n"] * off.max_tokens)}
    s = {"at": now(), "mode": man["mode"], "dry_run": True, "network": "none: no client made, no key read",
         "dataset": man["dataset"], "dataset_sha256": man["dataset_sha256"],
         "dataset_release": dataset_release(man["dataset_sha256"])[0],
         "request": req, "official_evaluate_qa_sha256": off.sha256, "manifest_ids_sha256": man["ids_sha256"],
         "prompts_written": len(order), "arms": arms, "cost_cap_usd": cap, "max_calls_cap": max_calls,
         "price_per_1M": {"in": PRICE_IN * 1e6, "out": PRICE_OUT * 1e6},
         "estimate": {"method": "prompt tokens ~ ceil(chars / 4) + 7, completion 1 token", "cost_usd": est.spent,
                      "cap_trip": est.tripped},
         "upper_bound": {"method": "prompt tokens = UTF-8 bytes + 16, completion = max_tokens (what the guard "
                                   "assumes before each request)", "cost_usd": upper.spent,
                         "cap_trip": upper.tripped}}
    with open(os.path.join(out, "dry_summary.json"), "w") as f:
        json.dump(s, f, indent=1, sort_keys=True)
        f.write("\n")
    return s


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--pilot", action="store_true", help=f"{PILOT_N} answers of {PILOT_ARM}'s dev split")
    which.add_argument("--full", action="store_true", help="all four arms x 500 answers")
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--dry-run", action="store_true", help="build and write every prompt; no client, no network")
    how.add_argument("--live", action="store_true", help="the paid run (needs --prices-checked)")
    ap.add_argument("--prices-checked", metavar="YYYY-MM-DD",
                    help="the date OpenAI's pricing page was read and matched PRICE_IN/PRICE_OUT (--live only)")
    ap.add_argument("--out", help="dry run only: the output folder (default out_dryrun_pilot/ or out_dryrun_full/)")
    ap.add_argument("--key-file", default=None, help="default <OPENAI_KEY_FILE>")
    ap.add_argument("--cost-cap", type=float, default=None,
                    help=f"may only lower the cap: pilot max {COST_CAP_PILOT}, full max {COST_CAP_FULL}")
    ap.add_argument("--retry-failed", action="store_true", help="re-ask answers recorded as failed earlier")
    a = ap.parse_args(argv)
    mode = "full" if a.full else "pilot"
    cap_max = COST_CAP_FULL if a.full else COST_CAP_PILOT
    if a.cost_cap is None:
        a.cost_cap = cap_max
    if not (math.isfinite(a.cost_cap) and 0 < a.cost_cap <= cap_max):
        ap.error(f"--cost-cap must be a finite number in (0, {cap_max}]")
    live_dirs = {os.path.realpath(OUT_PILOT), os.path.realpath(OUT_FULL)}
    if a.live:
        if not (a.prices_checked and re.fullmatch(r"\d{4}-\d{2}-\d{2}", a.prices_checked)):
            ap.error("--live needs --prices-checked YYYY-MM-DD (the date the pricing page matched "
                     f"${PRICE_IN * 1e6:.2f}/${PRICE_OUT * 1e6:.2f} per 1M)")
        out = OUT_FULL if a.full else OUT_PILOT
        if a.out and os.path.realpath(a.out) != os.path.realpath(out):
            ap.error(f"--live writes only to its default folder ({os.path.basename(out)}/)")
    else:
        out = a.out or (OUT_DRY_FULL if a.full else OUT_DRY_PILOT)
        if os.path.realpath(out) in live_dirs:
            ap.error("a dry run never writes into out_pilot/ or out_full/")
    os.makedirs(out, exist_ok=True)
    import fcntl
    _lock = open(os.path.join(out, f".{mode}.lock"), "w")
    try:
        fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        ap.error(f"another run holds {out}/.{mode}.lock")

    def log(msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(os.path.join(out, "run.log"), "a") as f:
            f.write(line + "\n")

    off = Official()
    types = official_types()
    ref = load_reference()
    if set(types) != {g["question_type"] for g in ref.gold.values()}:
        raise SystemExit("the dataset's task types are not the official printer's six: refusing")
    if a.full:
        items = build_items(off, ref, ARMS)
        chosen = [(arm, idx) for arm in ARMS for idx in range(N_QUESTIONS)]
        order = list(chosen)
    else:
        items = build_items(off, ref, (PILOT_ARM,))
        idxs = pilot_draw(ref, types)
        order = pilot_order(idxs, ref, types)
        chosen = sorted(order)
    man = write_manifest(out, manifest_for(mode, chosen, items, off, ref, types))
    max_calls = math.ceil(CALLS_FACTOR * len(chosen))
    log(f"{mode} {'DRY RUN' if a.dry_run else 'LIVE'}: {len(chosen)} answers, ids sha256 {man['ids_sha256'][:16]}, "
        f"official evaluate_qa.py sha256 {off.sha256[:16]}, request {off.request()}, cost cap ${a.cost_cap:.2f}, "
        f"max-calls cap {max_calls}")
    if a.dry_run:
        s = dry_run_outputs(out, man, order, items, off, a.cost_cap, max_calls)
        log(f"dry run: {s['prompts_written']} prompts written to {os.path.join(out, 'prompts.jsonl')}; estimated "
            f"cost ${s['estimate']['cost_usd']:.4f}, upper bound ${s['upper_bound']['cost_usd']:.4f} (cap "
            f"${a.cost_cap:.2f}); cap trip on the estimate {s['estimate']['cap_trip']}, on the upper bound "
            f"{s['upper_bound']['cap_trip']}")
        return 0

    calls_log = os.path.join(out, "calls.jsonl")
    repair_torn_tails(out, max(len(items[k]["prompt"].encode()) + 16 for k in order), off.max_tokens, log)
    prior = read_jsonl(calls_log)
    guard = Guard(a.cost_cap, max_calls, spent=Guard.cost(sum(c["prompt_tokens"] for c in prior),
                                                          sum(c["completion_tokens"] for c in prior)),
                  requests=len(prior), max_completion=max([c["completion_tokens"] for c in prior] or [0]),
                  min_completion=off.max_tokens)
    if prior:
        log(f"resuming: {len(prior)} earlier requests, ${guard.spent:.4f} spent so far (counts against the cap)")
    log(f"prices ${PRICE_IN * 1e6:.2f}/${PRICE_OUT * 1e6:.2f} per 1M, checked on the pricing page "
        f"{a.prices_checked} (operator's statement)")
    key = read_key(a.key_file or KEY_FILE)
    judge = OpenAIJudge(guard, calls_log, key, off.request(), client_factory=CLIENT_FACTORY)
    del key
    n, stop = judge_all(order, items, judge, out, log, skip_failed=not a.retry_failed)
    info = {"max_calls_cap": max_calls, "cap_tripped": guard.tripped, "cost_cap_usd": a.cost_cap,
            "prices_checked": a.prices_checked}
    s, md = summarize_run(out, man, info, stop)
    log(f"done: {n} answers judged this session; requests {s['requests']}; cost ${s['cost_usd']:.4f}"
        f"{' (estimated)' if s['usage_estimated'] else ''}; stop {stop}")
    print(md)
    return 3 if stop else 0


if __name__ == "__main__":
    sys.excepthook = _quiet_excepthook
    sys.exit(main())
