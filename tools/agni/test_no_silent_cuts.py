#!/usr/bin/env python3
"""test_no_silent_cuts.py: a review may never look complete when the reviewer did not get all of
its input.

OFFLINE ONLY; launches nothing and nothing leaves the machine:
    python -X utf8 tools/agni/test_no_silent_cuts.py
  Drives agni_phases.main() through sys.argv as a black box, with infer_cli and llm.infer patched,
  and looks only at what a caller can see: the prompt the reviewer would receive, the exit code and
  the JSON record. A unique canary sits at the LAST character of every input, so a cut of even one
  character loses it. Fixtures are built in temp folders outside the repo and removed.

  AGNI_PHASES_PATH=<file> loads a different agni_phases.py instead of the one beside this file, and
  takes the other modules from the same folder when they are there (agni_design_review.py, llm.py,
  claude_isolation.py, run_style_survey.py, summarize_style.py). Put a copy of them from git in an
  empty folder and watch these tests FAIL on the canaries, verdicts and exit codes. A gate that has
  never failed has not been tested.
"""
import builtins
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
SUT_PHASES = Path(os.environ.get("AGNI_PHASES_PATH") or HERE / "agni_phases.py").resolve()
SUT_DIR = SUT_PHASES.parent
sys.path.insert(0, str(HERE))
if SUT_DIR != HERE:
    sys.path.insert(0, str(SUT_DIR))

APPROVED = "VERDICT: APPROVED\n\n1. No findings.\n\nAGNI-VERDICT: APPROVED"
WORDS = ("APPROVED", "CONDITIONAL", "REJECTED")
EXIT_FOR = {"APPROVED": 0, "CONDITIONAL": 0, "REJECTED": 1}


def signed(review, word):
    """review, then the line that decides its verdict by protocol (round 5): "AGNI-VERDICT: <word>", last."""
    return "%s\n\nAGNI-VERDICT: %s\n" % (review.rstrip("\r\n"), word)


def load_by_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sut(filename, name):
    """A module under test: beside AGNI_PHASES_PATH when it is there, else beside this file."""
    path = SUT_DIR / filename
    return load_by_path(path if path.exists() else HERE / filename, name)


# The suite tests this repo's llm.py. Until 1.3.0 agni_phases put agni-open's copy first on sys.path on
# machines that have it, and that copy differs (no num_ctx, no thinking split), so there five tests
# exercised the other file and failed (Linux, 2026-11-07). Loaded first, this one is what "import llm"
# finds; since 1.3.0 agni_phases refuses at start-up unless it is (test_own_llm_guard.py).
# The foreign-copy warning keeps its own test, which patches llm.__file__ after the start-up check.
sys.modules["llm"] = sut("llm.py", "llm")
PHASES = load_by_path(SUT_PHASES, "agni_phases_under_test")


def cli_stream(result, before=(), denials=(), subtype="success", is_error=False):
    """What `claude -p --output-format stream-json --verbose` prints (1.2.0): one JSON object a line, an init
    event, then `before` (the reviewer's own assistant and user events: tool calls and their results), then the
    result event carrying the reply and the CLI's permission_denials. ensure_ascii=False, as the CLI writes it: a
    U+2028 in the reply stays a raw character on its line."""
    events = ([{"type": "system", "subtype": "init"}] + list(before) +
              [{"type": "result", "subtype": subtype, "is_error": is_error, "result": result,
                "permission_denials": list(denials)}])
    return "\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n"


def tool_call(call_id, name, **tool_input):
    """The reviewer asking for a tool, as its assistant event shows it."""
    return {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": call_id, "name": name, "input": tool_input}]}}


def tool_answer(call_id, content, is_error=True):
    """A tool's answer to the reviewer, as the user event after the call shows it."""
    return {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": call_id, "content": content, "is_error": is_error}]}}


def fill(n, canary):
    """Exactly n chars of text ending in the canary."""
    body = "a line of filler for the no silent cuts test\n"
    need = n - len(canary)
    return (body * (need // len(body) + 1))[:need] + canary


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="agni_nsc_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # 1.2.0: the record goes in a folder of its own. The inputs live in self.tmp, which the reviewer is granted,
        # and an --out inside a granted folder is refused (OutInsideAGrantedFolder).
        self.records = Path(tempfile.mkdtemp(prefix="agni_nsc_records_"))
        self.addCleanup(shutil.rmtree, self.records, ignore_errors=True)
        self.out = self.records / "record.json"
        # 1.2.0, round 2: main() runs from a folder of its own. The CLI reviewer runs in main()'s working directory and
        # can read it, so an --out there is refused (OutInsideAGrantedFolder). Run from the folder the test was
        # started in, every record would be refused whenever that folder holds the temp folder (a home folder).
        self.cwd = Path(tempfile.mkdtemp(prefix="agni_nsc_cwd_"))
        self.addCleanup(shutil.rmtree, self.cwd, ignore_errors=True)

    def put(self, rel, content):
        """Write bytes exactly, so nothing on the way adds a CR the test did not plant."""
        p = self.tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        return str(p)

    def prereg(self, rel, obj):
        return self.put(rel, json.dumps(obj))

    def stale(self, path=None):
        """An old APPROVED record sitting where this run will write."""
        p = Path(path) if path else self.out
        p.write_text(json.dumps({"verdict": "APPROVED", "review": "an old pass"}), encoding="utf-8")

    def run_main(self, argv, reply=APPROVED, env=None, local=None, real_cli=False, on_call=None,
                 use_out=True, cli_result=None, real_llm=False):
        """Drive main() through sys.argv. reply: a string, an exception to raise, or a list of those
        used in order (the last repeats). cli_result: with real_cli, what subprocess.run returns
        instead of a success carrying reply. real_llm: llm.infer is not patched (patch what it
        posts). Returns what a caller could see."""
        mod = PHASES
        res = SimpleNamespace(code=None, prompts=[], timeouts=[], local_prompts=[], stdout="",
                              stderr="", crash=None, record=None, cli_cmds=[], cli_envs=[], cli_cwds=[])
        replies = list(reply) if isinstance(reply, list) else [reply]

        def next_reply():
            r = replies.pop(0) if len(replies) > 1 else replies[0]
            if isinstance(r, BaseException):
                raise r
            return r

        def fake_cli(prompt, system, timeout, add_dirs=None, model=None):
            res.prompts.append(prompt)
            res.timeouts.append(timeout)
            if on_call:
                on_call()
            return next_reply()

        def fake_llm(prompt=None, **kw):
            res.local_prompts.append(prompt)
            # Round 6: asked for the answer and the thinking apart, a reply with no thinking.
            return (local, "") if kw.get("split_thinking") and isinstance(local, str) else local

        def fake_run(cmd, **kw):
            res.prompts.append(kw.get("input"))
            res.cli_cmds.append(list(cmd))
            res.cli_envs.append(kw.get("env"))
            res.cli_cwds.append(kw.get("cwd") or os.getcwd())     # the folder the CLI would run in
            # 1.2.0: the CLI is asked for stream-json, so a success prints the reply as the result event's text.
            return cli_result or SimpleNamespace(returncode=0, stdout=cli_stream(reply), stderr="")

        clean = {k: v for k, v in os.environ.items() if not k.startswith(("AGNI_", "LLM_"))}
        clean.update(env or {})
        args = ["agni_phases.py"] + [str(a) for a in argv]
        if use_out:
            args += ["--out", str(self.out)]
        cli_patch = (mock.patch.object(mod.subprocess, "run", fake_run) if real_cli
                     else mock.patch.object(mod, "infer_cli", fake_cli))
        stdout, stderr = io.StringIO(), io.StringIO()
        started_in = os.getcwd()
        os.chdir(self.cwd)
        try:
            with mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(sys, "argv", args), \
                    cli_patch, mock.patch.object(mod, "CLAUDE_BIN", "claude-under-test"), \
                    (contextlib.nullcontext() if real_llm else mock.patch.object(mod.llm, "infer", fake_llm)), \
                    mock.patch.object(mod.time, "sleep", lambda s: None), \
                    contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    res.code = mod.main()
                except SystemExit as e:
                    res.code = 1 if isinstance(e.code, str) else e.code
                except Exception as e:  # a traceback exits 1, which by the contract reads as REJECTED
                    res.crash, res.code = e, 1
        finally:
            os.chdir(started_in)
        res.stdout, res.stderr = stdout.getvalue(), stderr.getvalue()
        record = self.out if self.out.is_absolute() else self.cwd / self.out    # a relative --out is main()'s cwd's
        if use_out and record.is_file():
            res.record = json.loads(record.read_text(encoding="utf-8"))
        return res

    def assertDelivered(self, res, *canaries):
        self.assertEqual(len(res.prompts), 1, "want exactly one reviewer call; crash=%r" % res.crash)
        for c in canaries:
            self.assertIn(c, res.prompts[0], "canary %s absent: the reviewer did not get that input's "
                                             "last character" % c)

    def assertRefused(self, res):
        total = len(res.prompts) + len(res.local_prompts)
        self.assertEqual(total, 0, "a refused run must make no reviewer call; it made %d" % total)
        self.assertEqual(res.code, 2, "exit code; crash=%r" % res.crash)
        self.assertEqual((res.record or {}).get("verdict"), "INVALID",
                         "record verdict must be INVALID, record=%s" % str(res.record)[:120])
        self.assertIn("NOT a pass", res.stderr)
        self.assertIn("UNGATED", res.stderr)

    def coverage(self, res):
        rec = res.record or {}
        self.assertIn("input_coverage", rec, "the record does not say what the reviewer was given")
        return rec["input_coverage"]

    def item(self, res, role):
        got = [i for i in self.coverage(res)["inputs"] if i.get("role") == role]
        self.assertEqual(len(got), 1, "coverage entries for %s: %r" % (role, got))
        return got[0]


class WholeInputs(Base):
    """D1, D2, D3: the canary at the last character of every input reaches the reviewer."""

    def test_file_over_30k(self):
        p = self.put("paper.md", fill(40000, "CANARY_FILE_END"))
        self.assertDelivered(self.run_main(["style", p]), "CANARY_FILE_END")

    def test_folder_of_26_files_reaches_the_26th(self):
        art = self.put("art.md", "the artifact")
        for i in range(26):
            self.put("data/f%02d.txt" % i, "file %d CANARY_F%02d" % (i, i))
        res = self.run_main(["results", art, self.tmp / "data"])
        self.assertDelivered(res, "CANARY_F00", "CANARY_F25")

    def test_dir_file_over_4k(self):
        art = self.put("art.md", "the artifact")
        self.put("data/big.txt", fill(5000, "CANARY_DIRFILE_END"))
        self.assertDelivered(self.run_main(["results", art, self.tmp / "data"]), "CANARY_DIRFILE_END")

    def test_nested_subfolder_with_relative_name(self):
        art = self.put("art.md", "the artifact")
        self.put("data/top.txt", "top")
        self.put("data/sub/deep/leaf.txt", "CANARY_NESTED")
        res = self.run_main(["results", art, self.tmp / "data"])
        self.assertDelivered(res, "CANARY_NESTED")
        self.assertIn("--- sub/deep/leaf.txt ---", res.prompts[0])

    def test_joined_folder_over_the_old_cap(self):
        art = self.put("art.md", "the artifact")
        for i in range(10):
            self.put("data/f%d.txt" % i, fill(3500, "CANARY_JOIN%d" % i))
        self.assertDelivered(self.run_main(["results", art, self.tmp / "data"]), "CANARY_JOIN9")

    def test_primary_folder(self):
        for i in range(12):
            self.put("dir/f%02d.md" % i, fill(3000, "CANARY_PD%02d" % i))
        self.assertDelivered(self.run_main(["results", self.tmp / "dir"]), "CANARY_PD11")

    def test_secondary_over_12k(self):
        a = self.put("a.md", "primary")
        b = self.put("b.md", fill(13000, "CANARY_SECONDARY_END"))
        self.assertDelivered(self.run_main(["style", a, b]), "CANARY_SECONDARY_END")

    def test_tertiary_over_8k(self):
        a = self.put("a.md", "primary")
        b = self.put("b.md", "secondary")
        c = self.put("c.py", fill(9000, "CANARY_TERTIARY_END"))
        self.assertDelivered(self.run_main(["paper", a, b, c]), "CANARY_TERTIARY_END")

    def test_real_cli_path_carries_the_whole_prompt_and_stays_isolated(self):
        # R11: the isolation path is unchanged, seen from main() down to subprocess.run.
        p = self.put("paper.md", fill(40000, "CANARY_CLI_END"))
        res = self.run_main(["style", p], real_cli=True)
        self.assertDelivered(res, "CANARY_CLI_END")
        self.assertIn("--settings", res.cli_cmds[0])
        self.assertIn("--strict-mcp-config", res.cli_cmds[0])
        self.assertEqual(res.cli_envs[0].get("LYRA_NO_CAPTURE"), "1")


class Prereg(Base):
    """D4, R5."""

    def test_hypotheses_and_threats_over_6k_go_whole_and_stay_valid_json(self):
        hyp = [{"id": "H1", "text": fill(7000, "CANARY_HYP_END")}]
        threats = [{"risk": fill(7000, "CANARY_THREAT_END")}]
        pr = self.prereg("prereg.json", {"hypotheses": hyp, "threats_to_validity": threats})
        script = self.put("run.py", "print('hello')")
        for phase in ("design", "preflight"):
            with self.subTest(phase=phase):
                res = self.run_main([phase, script, pr])
                self.assertDelivered(res, "CANARY_HYP_END", "CANARY_THREAT_END")
                self.assertIn(json.dumps(hyp, indent=2), res.prompts[0])
                self.assertIn(json.dumps(threats, indent=2), res.prompts[0])

    def test_singular_hypothesis_key_still_works(self):
        pr = self.prereg("prereg.json", {"hypothesis": "CANARY_SINGULAR", "threats_to_validity": ["t"]})
        self.assertDelivered(self.run_main(["design", self.put("run.py", "x = 1"), pr]), "CANARY_SINGULAR")

    def test_no_hypotheses_key_sends_the_whole_prereg_not_empty_braces(self):
        pr = self.prereg("prereg.json", {"aim": fill(500, "CANARY_WHOLE_PREREG"),
                                         "threats_to_validity": ["t"]})
        res = self.run_main(["design", self.put("run.py", "x = 1"), pr])
        self.assertDelivered(res, "CANARY_WHOLE_PREREG")
        self.assertNotIn("PRE-REGISTERED HYPOTHESES:\n{}", res.prompts[0])
        self.assertTrue(self.item(res, "secondary").get("secondary_is_whole_prereg"))
        self.assertIn("whole prereg", res.prompts[0].lower())

    def test_empty_hypotheses_value_also_sends_the_whole_prereg(self):
        pr = self.prereg("prereg.json", {"hypotheses": [], "aim": "CANARY_EMPTY_HYP",
                                         "threats_to_validity": ["t"]})
        self.assertDelivered(self.run_main(["design", self.put("run.py", "x = 1"), pr]), "CANARY_EMPTY_HYP")

    def test_threats_warning_kept(self):
        pr = self.prereg("prereg.json", {"hypotheses": ["h"]})
        res = self.run_main(["design", self.put("run.py", "x = 1"), pr])
        self.assertEqual(len(res.prompts), 1)
        self.assertIn("WARNING: prereg has no threats_to_validity", res.stderr)

    def test_other_keys_go_whole_under_their_own_label(self):
        # Round 3: the reviewer gets the whole prereg. Other keys used to be named and not sent, and
        # nearly every tracked prereg has them, so a design review of one exited 2.
        other = {"falsification_rule": fill(3000, "CANARY_OTHER_END"), "analysis_plan": {"n": 40, "alpha": 0.05}}
        prereg = dict({"hypotheses": ["CANARY_H"], "threats_to_validity": ["CANARY_T"]}, **other)
        pr = self.prereg("prereg.json", prereg)
        for phase in ("design", "preflight"):
            with self.subTest(phase=phase):
                res = self.run_main([phase, self.put("run.py", "x = 1"), pr])
                self.assertDelivered(res, "CANARY_OTHER_END", "CANARY_H", "CANARY_T")
                prompt = res.prompts[0]
                self.assertIn("OTHER PRE-REGISTRATION FIELDS", prompt)
                block = prompt[prompt.rindex("OTHER PRE-REGISTRATION FIELDS"):]
                self.assertIn(json.dumps(other, indent=2), block, "every other key, whole, as indented JSON")
                self.assertNotIn("CANARY_T", block.split("THREATS")[0], "threats go once, as tertiary")
                sec = self.item(res, "secondary")
                self.assertEqual(sec.get("prereg_other_keys_sent"), ["analysis_plan", "falsification_rule"])
                self.assertEqual(sec.get("prereg_keys_not_sent"), [])
                self.assertIs(self.coverage(res)["input_complete"], True)
                self.assertEqual(res.code, 0)

    def test_prereg_of_only_those_keys_is_complete(self):
        pr = self.prereg("prereg.json", {"hypotheses": ["h"], "threats_to_validity": ["t"]})
        res = self.run_main(["design", self.put("run.py", "x = 1"), pr])
        self.assertIs(self.coverage(res)["input_complete"], True)
        self.assertEqual(self.item(res, "secondary")["kind"], "prereg")


class Refusal(Base):
    """D5, R1, R2: refuse before any reviewer call."""

    def test_missing_named_secondary(self):
        res = self.run_main(["paper", self.put("a.md", "primary"), self.tmp / "nope.json"])
        self.assertRefused(res)
        self.assertIn("nope.json", res.stderr)

    def test_missing_named_tertiary(self):
        res = self.run_main(["paper", self.put("a.md", "x"), self.put("b.md", "y"), self.tmp / "nope.py"])
        self.assertRefused(res)

    def test_missing_primary(self):
        self.assertRefused(self.run_main(["style", self.tmp / "nope.md"]))

    def test_missing_prereg(self):
        self.assertRefused(self.run_main(["design", self.put("run.py", "x = 1"), self.tmp / "nope.json"]))

    def test_design_without_a_prereg(self):
        self.assertRefused(self.run_main(["design", self.put("run.py", "x = 1")]))

    def test_prereg_that_is_not_json(self):
        pr = self.put("prereg.json", "{ this is not json")
        self.assertRefused(self.run_main(["design", self.put("run.py", "x = 1"), pr]))

    def test_prereg_that_is_not_an_object(self):
        pr = self.put("prereg.json", "[1, 2, 3]")
        self.assertRefused(self.run_main(["design", self.put("run.py", "x = 1"), pr]))

    def test_prereg_nested_too_deep_to_parse(self):
        # Round 4: json raises RecursionError here, not ValueError: a traceback, exit 1, and the
        # older APPROVED stood.
        pr = self.put("prereg.json", '{"experiment": "myexp", "hypotheses": ["H1"], "falsification": '
                      + "[" * 5000 + "]" * 5000 + ', "threats_to_validity": []}')
        self.stale()
        self.assertRefused(self.run_main(["design", self.put("run.py", "x = 1"), pr]))

    def test_named_input_the_phase_has_no_slot_for(self):
        # style and results have no {tertiary}, and design fills it from the prereg, so a third path
        # used to be read (or not) and then dropped with nothing said.
        a, b = self.put("a.md", "x"), self.put("b.md", "y")
        c = self.put("c.md", "CANARY_THIRD")
        pr = self.prereg("p.json", {"hypotheses": ["h"], "threats_to_validity": ["t"]})
        for argv in (["style", a, b, c], ["results", a, b, c], ["design", a, pr, c], ["preflight", a, pr, c]):
            with self.subTest(phase=argv[0]):
                self.assertRefused(self.run_main(argv))

    def test_unreadable_named_file(self):
        p = self.put("a.md", "primary")
        real = builtins.open

        def deny(path, *a, **kw):
            if str(path) == p:
                raise PermissionError(13, "denied", str(path))
            return real(path, *a, **kw)

        with mock.patch("builtins.open", deny), mock.patch("io.open", deny):
            res = self.run_main(["style", p])
        self.assertRefused(res)

    def test_unreadable_file_inside_a_folder(self):
        a = self.put("a.md", "primary")
        bad = self.put("data/locked.txt", "secret")
        self.put("data/ok.txt", "fine")
        real = builtins.open

        def deny(path, *args, **kw):
            if str(path) == bad:
                raise PermissionError(13, "denied", str(path))
            return real(path, *args, **kw)

        with mock.patch("builtins.open", deny), mock.patch("io.open", deny), \
                mock.patch("pathlib.io.open", deny):
            res = self.run_main(["results", a, self.tmp / "data"])
        self.assertRefused(res)
        self.assertIn("locked.txt", res.stderr)

    def test_over_budget_makes_no_call_and_overwrites_a_stale_approved(self):
        p = self.put("paper.md", fill(400001, "CANARY_OVER"))
        self.stale()
        res = self.run_main(["style", p])
        self.assertRefused(res)
        self.assertIn("paper.md", res.stderr)
        self.assertIn("400,001", res.stderr)
        self.assertIn("AGNI_PROMPT_CHAR_BUDGET", res.stderr)
        self.assertIs(self.coverage(res)["input_complete"], False)

    def test_default_budget_passes_a_file_just_inside_it(self):
        p = self.put("paper.md", fill(390000, "CANARY_INSIDE"))
        self.assertDelivered(self.run_main(["style", p]), "CANARY_INSIDE")

    def test_exact_budget_passes_and_one_over_refuses(self):
        # Measured on the stdin the CLI gets: infer_cli puts SYSTEM and HONESTY_CLAUSE before the
        # prompt, and a budget equal to the prompt alone let 1,179 more chars through (round 2).
        p = self.put("paper.md", fill(5000, "CANARY_EXACT"))
        probe = self.run_main(["style", p], env={"AGNI_PROMPT_CHAR_BUDGET": "100000000"}, real_cli=True)
        self.assertEqual(len(probe.prompts), 1)
        size = len(probe.prompts[0])
        self.assertIn("{:,} chars".format(size), probe.stdout, "the header must count what is sent")
        at = self.run_main(["style", p], env={"AGNI_PROMPT_CHAR_BUDGET": str(size)}, real_cli=True)
        self.assertDelivered(at, "CANARY_EXACT")
        self.assertEqual(at.prompts[0], probe.prompts[0], "the prompt must not depend on the budget")
        self.assertRefused(self.run_main(["style", p], env={"AGNI_PROMPT_CHAR_BUDGET": str(size - 1)},
                                         real_cli=True))

    def test_budget_counts_chars_not_bytes(self):
        # 3-byte chars: the file on disk is far over the budget in bytes, and inside it in chars.
        text = chr(0x2014) * 60000 + "CANARY_MULTIBYTE"
        p = self.put("paper.md", text)
        res = self.run_main(["style", p], env={"AGNI_PROMPT_CHAR_BUDGET": "100000"})
        self.assertDelivered(res, "CANARY_MULTIBYTE")
        self.assertEqual(self.item(res, "primary")["chars"], len(text))

    def test_braces_in_an_input_survive_verbatim(self):
        text = "a {kills} and {primary} and {0} and {} in the text CANARY_BRACES"
        res = self.run_main(["style", self.put("paper.md", text)])
        self.assertDelivered(res, text)

    def test_empty_string_path_is_a_named_input_that_is_missing(self):
        # "$DATA" with DATA unset: the user named an input and it is not there.
        a = self.put("a.md", "x")
        pr = self.prereg("p.json", {"hypotheses": ["h"], "threats_to_validity": ["t"]})
        for argv in (["paper", a, ""], ["paper", a, pr, ""], ["design", a, ""], ["style", ""]):
            with self.subTest(argv=argv[0], n=len(argv)):
                self.assertRefused(self.run_main(argv))

    def test_refusal_names_each_input_and_the_largest_files(self):
        a = self.put("a.md", "primary")
        self.put("data/big_one.txt", fill(3000, "x"))
        self.put("data/mid_one.txt", fill(2000, "y"))
        self.put("data/tiny.txt", "z")
        res = self.run_main(["results", a, self.tmp / "data"], env={"AGNI_PROMPT_CHAR_BUDGET": "1000"})
        self.assertRefused(res)
        for needle in ("a.md", "big_one.txt", "mid_one.txt", "3,000", "narrower"):
            self.assertIn(needle, res.stderr)

    def test_file_far_over_budget_is_refused_and_named(self):
        p = self.put("huge.md", fill(50000, "CANARY_HUGE"))
        res = self.run_main(["style", p], env={"AGNI_PROMPT_CHAR_BUDGET": "1000"})
        self.assertRefused(res)
        self.assertIn("huge.md", res.stderr)

    def test_bad_budget_value_fails_loud(self):
        p = self.put("paper.md", "content")
        res = self.run_main(["style", p], env={"AGNI_PROMPT_CHAR_BUDGET": "lots"})
        self.assertRefused(res)
        self.assertIn("AGNI_PROMPT_CHAR_BUDGET", res.stderr)

    def test_write_failure_on_a_refused_run_still_exits_2_and_says_so(self):
        p = self.put("paper.md", fill(400001, "CANARY_NOWRITE"))
        self.out.mkdir()    # a folder where the record should go: writing to it raises
        res = self.run_main(["style", p])
        self.assertEqual(res.code, 2, "exit code; crash=%r" % res.crash)
        self.assertIn("could not write", res.stderr.lower())
        self.assertEqual(res.prompts, [])
        self.assertIn("NOT a pass", res.stderr)

    def test_unwritable_record_is_found_before_spending_a_review(self):
        p = self.put("paper.md", "small enough")
        self.out.mkdir()
        res = self.run_main(["style", p])
        self.assertEqual(res.code, 2, "exit code; crash=%r" % res.crash)
        self.assertEqual(res.prompts, [], "must not spend a reviewer call it cannot record")
        self.assertIn("could not write", res.stderr.lower())

    def test_stale_approved_is_gone_while_the_reviewer_runs(self):
        # A run killed mid-review must not leave the old pass standing.
        p = self.put("paper.md", "content")
        self.stale()
        seen = {}

        def look():
            seen["verdict"] = json.loads(self.out.read_text(encoding="utf-8")).get("verdict")

        self.run_main(["style", p], on_call=look)
        self.assertEqual(seen.get("verdict"), "INVALID")

    def test_no_review_replaces_a_stale_approved(self):
        p = self.put("paper.md", "content")
        self.stale()
        res = self.run_main(["style", p], reply="")
        self.assertEqual(res.code, 2)
        self.assertEqual((res.record or {}).get("verdict"), "INVALID")
        self.assertIn("NOT a pass", res.stderr)
        # The no-review write itself, not the placeholder from before the call (mutant R06c).
        self.assertIn("gave no review", " ".join((res.record or {}).get("invalid_reasons") or []))

    def test_unparsed_replaces_a_stale_approved_at_the_default_path(self):
        p = self.put("paper.md", "content")
        default = self.tmp / "paper.agni_style.json"
        self.stale(default)
        res = self.run_main(["style", p], reply="no verdict in here", use_out=False)
        self.assertEqual(res.code, 2)
        self.assertEqual(json.loads(default.read_text(encoding="utf-8")).get("verdict"), "UNPARSED")


class Folders(Base):
    """R4."""

    def setUp(self):
        super().setUp()
        self.art = self.put("art.md", "the artifact")

    def test_junk_dirs_skipped_and_counted(self):
        self.put("data/keep.txt", "CANARY_KEEP")
        junk = (".git", "__pycache__", "node_modules", ".venv", ".ipynb_checkpoints")
        for j in junk:
            self.put("data/%s/inner.txt" % j, "CANARY_JUNK_%s" % j)
        res = self.run_main(["results", self.art, self.tmp / "data"])
        self.assertDelivered(res, "CANARY_KEEP")
        for j in junk:
            self.assertNotIn("CANARY_JUNK_%s" % j, res.prompts[0])
        skipped = self.item(res, "secondary")["skipped"]
        self.assertEqual(sorted(s["name"].rstrip("/") for s in skipped), sorted(junk))
        self.assertIs(self.item(res, "secondary")["complete"], True, "junk is not input")

    def test_binary_files_listed_not_shown_and_not_invalidating(self):
        self.put("data/keep.txt", "CANARY_TEXT")
        self.put("data/nul.bin", b"\x00\x01\x02 CANARY_NUL_BYTES")
        self.put("data/noise.dat", bytes(range(128, 256)) * 50 + b"CANARY_NOISE_BYTES")
        res = self.run_main(["results", self.art, self.tmp / "data"])
        self.assertDelivered(res, "CANARY_TEXT")
        self.assertNotIn("CANARY_NUL_BYTES", res.prompts[0])
        self.assertNotIn("CANARY_NOISE_BYTES", res.prompts[0])
        self.assertIn("nul.bin", res.prompts[0])
        self.assertIn("noise.dat", res.prompts[0])
        item = self.item(res, "secondary")
        self.assertEqual(sorted(b["name"] for b in item["binary_not_shown"]), ["noise.dat", "nul.bin"])
        self.assertEqual({b["name"]: b["bytes"] for b in item["binary_not_shown"]}["nul.bin"], 20)
        self.assertEqual(item["files_included"], 1)
        self.assertEqual(res.code, 2, "an APPROVED on incomplete input is not a pass")
        self.assertIs(item["complete"], False, "the reviewer did not get the binary's content")
        self.assertIs(self.coverage(res)["input_complete"], False)

    def test_folder_of_only_binaries_as_secondary_still_runs_and_says_so(self):
        self.put("data/a.npz", b"\x00CANARY_ONLY_BIN")
        res = self.run_main(["results", self.art, self.tmp / "data"])
        self.assertEqual(len(res.prompts), 1)
        self.assertNotIn("CANARY_ONLY_BIN", res.prompts[0])
        self.assertIn("a.npz", res.prompts[0])
        self.assertEqual(self.item(res, "secondary")["files_included"], 0)

    def test_primary_that_is_binary_is_invalid(self):
        self.assertRefused(self.run_main(["style", self.put("paper.pdf", b"%PDF\x00\x01binary")]))

    def test_primary_folder_of_only_binaries_is_invalid(self):
        self.put("dir/a.bin", b"\x00\x00")
        self.assertRefused(self.run_main(["results", self.tmp / "dir"]))

    def test_named_secondary_binary_file_is_listed_not_shown(self):
        b = self.put("twin.pdf", b"\x00\x01CANARY_TWIN_BYTES")
        res = self.run_main(["style", self.art, b])
        self.assertEqual(len(res.prompts), 1)
        self.assertNotIn("CANARY_TWIN_BYTES", res.prompts[0])
        self.assertIn("twin.pdf", res.prompts[0])
        self.assertIs(self.coverage(res)["input_complete"], False)

    def test_few_undecodable_bytes_keep_the_text_and_record_the_count(self):
        p = self.put("paper.md", fill(5000, "x").encode() + b"\xff\xfe\xff" + b"CANARY_AFTER_BAD")
        res = self.run_main(["style", p])
        self.assertDelivered(res, "CANARY_AFTER_BAD")
        self.assertEqual(self.item(res, "primary").get("replacement_chars"), 3)
        # The reviewer got U+FFFD where the file had something else: not all of its input (round 2).
        self.assertIs(self.item(res, "primary")["complete"], False)
        self.assertEqual(res.code, 2)

    def test_empty_folder_is_invalid(self):
        (self.tmp / "data").mkdir()
        self.assertRefused(self.run_main(["results", self.art, self.tmp / "data"]))

    def test_folder_with_only_junk_is_invalid(self):
        self.put("data/.git/config", "x")
        self.assertRefused(self.run_main(["results", self.art, self.tmp / "data"]))

    def test_empty_primary_is_invalid(self):
        self.assertRefused(self.run_main(["style", self.put("empty.md", "")]))

    def test_whitespace_primary_is_invalid(self):
        self.assertRefused(self.run_main(["style", self.put("blank.md", " \n\n \n")]))

    def test_empty_named_secondary_is_invalid(self):
        self.assertRefused(self.run_main(["style", self.art, self.put("twin.md", "")]))

    def test_order_is_deterministic(self):
        for name in ("c/d/e.txt", "b.txt", "a/z.txt"):
            self.put("data/" + name, "CANARY " + name)
        one = self.run_main(["results", self.art, self.tmp / "data"])
        two = self.run_main(["results", self.art, self.tmp / "data"])
        self.assertDelivered(one, "CANARY a/z.txt", "CANARY b.txt", "CANARY c/d/e.txt")
        self.assertEqual(one.prompts[0], two.prompts[0])
        at = [one.prompts[0].index("--- %s ---" % n) for n in ("a/z.txt", "b.txt", "c/d/e.txt")]
        self.assertEqual(at, sorted(at))

    def _link_dir(self, target, link):
        try:
            os.symlink(str(target), str(link), target_is_directory=True)
            return
        except (OSError, NotImplementedError):
            pass
        if os.name == "nt":     # no symlink privilege: a junction is the same trap on this OS
            r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
            if r.returncode == 0:
                return
        self.skipTest("cannot make a folder link here")

    def test_link_outside_the_tree_is_not_followed(self):
        self.put("outside/secret.txt", "CANARY_OUTSIDE")
        self.put("data/sub/real.txt", "CANARY_REAL")
        self._link_dir(self.tmp / "outside", self.tmp / "data" / "out_link")
        res = self.run_main(["results", self.art, self.tmp / "data"])
        self.assertDelivered(res, "CANARY_REAL")
        self.assertNotIn("CANARY_OUTSIDE", res.prompts[0])
        item = self.item(res, "secondary")
        self.assertIn("out_link", [s["name"].rstrip("/") for s in item["skipped"]])
        self.assertIs(item["complete"], False)

    def test_file_link_outside_the_tree_is_not_read(self):
        outside = self.put("outside.txt", "CANARY_OUTSIDE_FILE")
        self.put("data/real.txt", "CANARY_REAL_FILE")
        try:
            os.symlink(outside, str(self.tmp / "data" / "link.txt"))
        except (OSError, NotImplementedError):
            self.skipTest("cannot make a file symlink here")
        res = self.run_main(["results", self.art, self.tmp / "data"])
        self.assertDelivered(res, "CANARY_REAL_FILE")
        self.assertNotIn("CANARY_OUTSIDE_FILE", res.prompts[0])

    def test_loop_terminates_and_shows_each_file_once(self):
        self.put("data/sub/real.txt", "CANARY_LOOP_REAL")
        self._link_dir(self.tmp / "data", self.tmp / "data" / "sub" / "back_up")
        res = self.run_main(["results", self.art, self.tmp / "data"])
        self.assertDelivered(res, "CANARY_LOOP_REAL")
        self.assertEqual(res.prompts[0].count("CANARY_LOOP_REAL"), 1)
        self.assertIs(self.item(res, "secondary")["complete"], True)

    def test_a_link_into_a_junk_folder_is_not_complete(self):
        # Round 4: lib -> node_modules/vendored counted as a harmless inner link, but nothing under
        # node_modules is read. complete was True, exit 0, and the reviewer never saw core.py.
        self.put("proj/main.py", "CANARY_MAIN")
        self.put("proj/node_modules/vendored/core.py", "CANARY_VENDORED")
        self._link_dir(self.tmp / "proj" / "node_modules" / "vendored", self.tmp / "proj" / "lib")
        res = self.run_main(["results", self.art, self.tmp / "proj"])
        self.assertNotIn("CANARY_VENDORED", "".join(p or "" for p in res.prompts))
        self.assertIs(self.item(res, "secondary")["complete"], False)
        self.assertEqual(res.code, 2, "a pass on input the reviewer did not get; crash=%r" % res.crash)


class Coverage(Base):
    """R3."""

    def test_record_fields_for_a_file_and_a_folder(self):
        a = self.put("a.md", fill(1234, "CANARY_A"))
        self.put("data/x.txt", "x")
        self.put("data/sub/y.txt", "y")
        res = self.run_main(["paper", a, self.tmp / "data"])
        self.assertDelivered(res, "CANARY_A")
        prim, sec = self.item(res, "primary"), self.item(res, "secondary")
        self.assertEqual((prim["kind"], prim["chars"], prim["files_included"]), ("file", 1234, 1))
        self.assertEqual((sec["kind"], sec["files_included"]), ("dir", 2))
        for it in (prim, sec):
            for key in ("path", "kind", "chars", "files_included", "binary_not_shown", "skipped", "complete"):
                self.assertIn(key, it)
            self.assertIs(it["complete"], True)
        self.assertIs(self.coverage(res)["input_complete"], True)
        self.assertEqual(res.record.get("version"), "1.3.0")

    def test_prompt_has_a_coverage_block_and_the_header_a_summary(self):
        a = self.put("a.md", fill(1234, "CANARY_A"))
        res = self.run_main(["style", a])
        self.assertDelivered(res, "CANARY_A")
        self.assertIn("COVERAGE", res.prompts[0])
        self.assertIn("1,234 chars", res.prompts[0])
        self.assertIn("Coverage", res.stdout)
        self.assertLess(res.prompts[0].index("COVERAGE"), res.prompts[0].index("CANARY_A"))

    def test_coverage_block_says_what_was_not_given(self):
        a = self.put("a.md", "primary")
        self.put("data/keep.txt", "keep")
        self.put("data/blob.npz", b"\x00\x00\x00\x00")
        self.put("data/.git/config", "x")
        res = self.run_main(["results", a, self.tmp / "data"])
        block = res.prompts[0].split("You are Project Agni")[0]
        self.assertIn("blob.npz", block)
        self.assertIn("4 bytes", block)
        self.assertIn(".git", block)

    def test_record_on_a_refused_run_carries_coverage(self):
        res = self.run_main(["paper", self.put("a.md", "x"), self.tmp / "nope.json"])
        self.assertRefused(res)
        self.assertIs(self.coverage(res)["input_complete"], False)
        self.assertIs(self.item(res, "secondary")["complete"], False)
        self.assertTrue(res.record.get("invalid_reasons"))


class Verdicts(Base):
    """D6, R6. Replayed 2026-11-07 over 928 stored records: every form below that appears there
    (bare headers, # and ##, bold, OVERALL) parsed the same as before. Round 5: the protocol line,
    "AGNI-VERDICT: <word>" as the reply's last line, decides; these forms only have to agree with it."""

    def verdict(self, review):
        res = self.run_main(["style", self.put("a.md", "x")], reply=review)
        return (res.record or {}).get("verdict"), res.code

    def test_reasoning_prose_containing_each_word_sets_no_verdict(self):
        for prose in ("I would not call this approved.", "Should this be conditional on the seed?",
                      "Nothing here gets rejected out of hand.", "An approved design can still fail.",
                      "APPROVED by whom? Not by me.", "Rejected is too strong a word here."):
            with self.subTest(prose=prose):
                self.assertEqual(self.verdict(prose + "\n\nSome more thought."), ("UNPARSED", 2))
                # Round 5: prose neither decides nor vetoes. The protocol line decides.
                for word in WORDS:
                    self.assertEqual(self.verdict(signed(prose + "\n\nSome more thought.", word)),
                                     (word, EXIT_FOR[word]))

    def test_reasoning_before_the_header_does_not_win(self):
        review = "I would not call this approved yet.\nLet me look.\n\n## VERDICT: REJECTED\n\n1. CRITICAL..."
        self.assertEqual(self.verdict(signed(review, "REJECTED")), ("REJECTED", 1))

    def test_header_forms(self):
        for word in WORDS:
            forms = [word, "**%s**" % word, "## %s" % word, "VERDICT: %s" % word, "## VERDICT: %s" % word,
                     "# VERDICT: %s" % word, "**VERDICT: %s**" % word, "VERDICT: **%s**" % word,
                     "**VERDICT:** %s" % word, "OVERALL VERDICT: %s" % word, "**OVERALL VERDICT: %s**" % word,
                     "Overall Verdict: %s" % word.lower(), "Verdict: %s" % word.title(), "VERDICT %s" % word,
                     "VERDICT - %s" % word, "VERDICT — %s" % word, "VERDICT: %s." % word,
                     "VERDICT: %s because the seed is unset" % word, "VERDICT: %s — two blockers" % word,
                     "1. VERDICT: %s" % word, "## 1. VERDICT: %s" % word, "  VERDICT:   %s  " % word]
            for form in forms:
                review = "Thinking it over.\n\n%s\n\nFindings." % form
                with self.subTest(form=form):
                    self.assertEqual(self.verdict(signed(review, word)), (word, EXIT_FOR[word]))
                    # Round 5: however perfect the header, no protocol line is no verdict.
                    self.assertEqual(self.verdict(review), ("UNPARSED", 2))

    def test_header_with_the_word_on_the_next_line(self):
        self.assertEqual(self.verdict(signed("## VERDICT\n\n**REJECTED**\n\n1. CRITICAL", "REJECTED")),
                         ("REJECTED", 1))

    def test_lines_that_are_not_verdicts(self):
        for line in ("VERDICT: NOT APPROVED", "VERDICT: APPROVED / CONDITIONAL / REJECTED",
                     "VERDICT: APPROVED or REJECTED", "1. VERDICT on its own line: exactly one of "
                     "APPROVED / CONDITIONAL / REJECTED", "REJECTED by the committee",
                     "UNCONDITIONAL", "Verdict: CONDITIONALLY fine", "VERDICT: APPROVED-ish",
                     "~~APPROVED~~", "> VERDICT: APPROVED", "- APPROVED", "PART 1 OF 4 (verdict APPROVED)",
                     "The verdict is APPROVED", "| VERDICT | APPROVED |"):
            with self.subTest(line=line):
                self.assertEqual(self.verdict("Thinking.\n%s\nMore." % line), ("UNPARSED", 2))
                # Round 5: not a verdict line, so it does not veto the protocol line either.
                self.assertEqual(self.verdict(signed("Thinking.\n%s\nMore." % line, "REJECTED")), ("REJECTED", 1))

    def test_disagreeing_lines_are_unparsed(self):
        for a, b in (("VERDICT: APPROVED", "VERDICT: REJECTED"), ("REJECTED", "OVERALL VERDICT: CONDITIONAL"),
                     ("## VERDICT: CONDITIONAL", "**APPROVED**")):
            for word in WORDS:
                with self.subTest(a=a, b=b, protocol=word):
                    self.assertEqual(self.verdict(signed("%s\n\nSome findings.\n\n%s" % (a, b), word)),
                                     ("UNPARSED", 2))

    def test_agreeing_lines_give_that_verdict(self):
        self.assertEqual(self.verdict(signed("VERDICT: REJECTED\n\nFindings.\n\n**OVERALL VERDICT: REJECTED**",
                                             "REJECTED")), ("REJECTED", 1))

    def test_a_reviewer_cannot_claim_the_gates_own_verdicts(self):
        for review in ("VERDICT: INVALID", signed("Findings.", "INVALID"), signed("Findings.", "UNPARSED")):
            with self.subTest(review=review):
                self.assertEqual(self.verdict(review), ("UNPARSED", 2))

    def test_every_prompt_asks_for_the_protocol_line_last(self):
        # Round 5: the reply's last line decides, so every phase's prompt must ask for it, last.
        for phase, template in PHASES.PROMPTS.items():
            with self.subTest(phase=phase):
                tail = template[template.rindex("Return, in this order"):]
                self.assertIn('"AGNI-VERDICT: <word>"', tail)
                self.assertGreater(tail.index("AGNI-VERDICT"), tail.index("3. What you could NOT check"))
                self.assertIn("nothing after it", tail[tail.index("AGNI-VERDICT"):])
        self.assertIn('"AGNI-VERDICT: <word>"', self.run_main(["style", self.put("a.md", "x")]).prompts[0])


class LocalPath(Base):
    """D7, R7."""
    OLLAMA = {"AGNI_LLM_BACKEND": "ollama"}

    def test_degraded_stamp_is_whole(self):
        p = self.put("a.md", "x")
        res = self.run_main(["style", p, "--allow-local-fallback"], reply="", local=signed("VERDICT: CONDITIONAL", "CONDITIONAL"))
        self.assertEqual(res.code, 0)
        model = (res.record or {}).get("model", "")
        self.assertIn("DEGRADED", model)
        self.assertIn("do not trust for high-stakes shape claims)", model)

    def test_http_ollama_over_local_budget_is_refused(self):
        p = self.put("a.md", fill(70000, "CANARY_LOCAL"))
        res = self.run_main(["style", p, "--backend", "http"], env=self.OLLAMA, local=APPROVED)
        self.assertRefused(res)
        self.assertIn("AGNI_LOCAL_CHAR_BUDGET", res.stderr)

    def test_http_ollama_exact_local_budget_passes_and_one_over_refuses(self):
        p = self.put("a.md", fill(1000, "CANARY_LOCAL_EXACT"))
        argv = ["style", p, "--backend", "http"]
        probe = self.run_main(argv, env=dict(self.OLLAMA, AGNI_LOCAL_CHAR_BUDGET="100000000"), local=APPROVED)
        self.assertEqual(len(probe.local_prompts), 1)
        size = len(probe.local_prompts[0]) + len(PHASES.SYSTEM)    # the system text reaches Ollama too
        at = self.run_main(argv, env=dict(self.OLLAMA, AGNI_LOCAL_CHAR_BUDGET=str(size)), local=APPROVED)
        self.assertEqual(len(at.local_prompts), 1)
        self.assertIn("CANARY_LOCAL_EXACT", at.local_prompts[0])
        self.assertRefused(self.run_main(argv, env=dict(self.OLLAMA, AGNI_LOCAL_CHAR_BUDGET=str(size - 1)),
                                         local=APPROVED))

    def test_local_fallback_over_budget_never_sends(self):
        p = self.put("a.md", fill(70000, "CANARY_FB"))
        self.stale()
        res = self.run_main(["style", p, "--allow-local-fallback"], reply="", local=APPROVED)
        self.assertEqual(res.local_prompts, [], "a prompt over the local budget went to Ollama")
        self.assertEqual(res.code, 2)
        self.assertEqual((res.record or {}).get("verdict"), "INVALID")
        self.assertIn("NOT a pass", res.stderr)
        self.assertIn("AGNI_LOCAL_CHAR_BUDGET", res.stderr)

    def test_http_anthropic_is_not_held_to_the_local_budget(self):
        p = self.put("a.md", fill(70000, "CANARY_HTTP"))
        res = self.run_main(["style", p, "--backend", "http"], env={"AGNI_LLM_BACKEND": "anthropic"},
                            local=APPROVED)
        self.assertEqual(len(res.local_prompts), 1)
        self.assertIn("CANARY_HTTP", res.local_prompts[0])

    def test_ollama_call_warns_when_llm_is_not_the_repo_copy(self):
        # On a machine with agni-open, its llm.py comes first on sys.path and may not set num_ctx.
        p = self.put("a.md", "x")
        with mock.patch.object(PHASES.llm, "__file__", os.path.join("elsewhere", "agni-open", "llm.py")):
            res = self.run_main(["style", p, "--backend", "http"], env=self.OLLAMA, local=APPROVED)
        self.assertEqual(len(res.local_prompts), 1)
        self.assertIn("num_ctx", res.stderr)

    def test_repo_llm_sets_num_ctx(self):
        mod = sut("llm.py", "llm_under_test")
        for env, want in (({}, 32768), ({"LLM_NUM_CTX": "8192"}, 8192)):
            seen = {}

            def fake_post(url, json=None, timeout=None):
                seen["body"] = json
                return SimpleNamespace(status_code=200, text="", json=lambda: {"response": "ok"})

            clean = {k: v for k, v in os.environ.items() if k != "LLM_NUM_CTX"}
            clean.update(env)
            with self.subTest(env=env), mock.patch.dict(os.environ, clean, clear=True), \
                    mock.patch.object(mod.requests, "post", fake_post):
                self.assertEqual(mod.infer("p", backend="ollama", model="m", url="http://ollama.invalid"), "ok")
                self.assertEqual(seen["body"]["options"].get("num_ctx"), want)


class Timeouts(Base):
    """D10, R10."""

    def setUp(self):
        super().setUp()
        self.p = self.put("a.md", "x")
        self.timeout = subprocess.TimeoutExpired(cmd="claude", timeout=1)

    def test_timeout_is_retried_at_most_once_then_fails_loud(self):
        self.stale()
        res = self.run_main(["style", self.p], reply=self.timeout)
        self.assertEqual(len(res.prompts), 2, "calls made on repeated timeouts")
        self.assertEqual(res.code, 2)
        self.assertEqual((res.record or {}).get("verdict"), "INVALID")
        self.assertIn("NOT a pass", res.stderr)

    def test_timeout_then_success(self):
        res = self.run_main(["style", self.p], reply=[self.timeout, APPROVED])
        self.assertEqual(len(res.prompts), 2)
        self.assertEqual((res.code, (res.record or {}).get("verdict")), (0, "APPROVED"))

    def test_other_errors_keep_all_six_attempts(self):
        res = self.run_main(["style", self.p], reply=RuntimeError("busy"))
        self.assertEqual(len(res.prompts), 6)
        self.assertEqual(res.code, 2)

    def test_default_timeout_is_1800_and_the_env_still_wins(self):
        self.assertEqual(self.run_main(["style", self.p]).timeouts, [1800])
        self.assertEqual(self.run_main(["style", self.p], env={"AGNI_CLI_TIMEOUT": "77"}).timeouts, [77])


class DesignHarness(Base):
    """D8, R8: agni_design_review.py."""

    @classmethod
    def setUpClass(cls):
        cls.mod = sut("agni_design_review.py", "agni_design_under_test")

    def review(self, script, hypotheses=None, threats=None, env=None):
        pr = self.prereg("prereg.json", {"experiment": "exp1", "hypotheses": hypotheses or ["h"],
                                         "threats_to_validity": threats or ["t"]})
        res = SimpleNamespace(calls=[], code=None, stderr="", verdict=None)

        def fake_run(cmd, **kw):
            payload = kw.get("input") or cmd[cmd.index("-d") + 1]
            res.calls.append(json.loads(payload))
            return SimpleNamespace(returncode=0, stderr="",
                                   stdout=json.dumps({"response": "OVERALL VERDICT: APPROVED"}))

        clean = {k: v for k, v in os.environ.items() if not k.startswith(("AGNI_", "LLM_"))}
        clean.update(env or {})
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, clean, clear=True), \
                mock.patch.object(self.mod.subprocess, "run", fake_run), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                res.verdict = self.mod.run_review(script, pr)
            except SystemExit as e:
                res.code = e.code
        res.stderr = stderr.getvalue()
        rec = self.tmp / "exp1_agni_review.json"
        res.record = json.loads(rec.read_text()) if rec.is_file() else None
        return res

    def test_no_excerpt_and_no_slices_under_the_budget(self):
        script = self.put("run.py", fill(35000, "CANARY_SCRIPT_END"))
        res = self.review(script, hypotheses=[fill(3000, "CANARY_DHYP_END")],
                          threats=[fill(2500, "CANARY_DTHREAT_END")])
        self.assertEqual(len(res.calls), 1)
        for c in ("CANARY_SCRIPT_END", "CANARY_DHYP_END", "CANARY_DTHREAT_END"):
            self.assertIn(c, res.calls[0]["prompt"], "canary %s absent" % c)
        self.assertNotIn("truncated", res.calls[0]["prompt"])

    def test_over_budget_is_invalid_with_no_call_and_a_nonzero_exit(self):
        script = self.put("run.py", fill(70000, "CANARY_DOVER"))
        self.stale(self.tmp / "exp1_agni_review.json")
        res = self.review(script)
        self.assertEqual(res.calls, [], "over budget must not call the model")
        self.assertNotIn(res.code, (None, 0), "exit code")
        self.assertEqual((res.record or {}).get("verdict"), "INVALID")
        self.assertIn("NOT a pass", res.stderr)

    def test_budget_is_configurable(self):
        script = self.put("run.py", fill(5000, "CANARY_DCONF"))
        res = self.review(script, env={"AGNI_LOCAL_CHAR_BUDGET": "1000"})
        self.assertEqual(res.calls, [])
        self.assertEqual((res.record or {}).get("verdict"), "INVALID")

    def test_sets_num_ctx_so_ollama_does_not_trim_what_it_was_sent(self):
        res = self.review(self.put("run.py", "x = 1"))
        self.assertEqual(res.calls[0]["options"].get("num_ctx"), 32768)
        res = self.review(self.put("run.py", "x = 1"), env={"LLM_NUM_CTX": "8192"})
        self.assertEqual(res.calls[0]["options"].get("num_ctx"), 8192)


class Survey(Base):
    """D9, R9: run_style_survey.py and summarize_style.py."""

    def survey_one(self, record, exit_code=0):
        mod = sut("run_style_survey.py", "survey_under_test")
        self.put("papers/p1/main.tex", "flight")
        self.put("papers/p1/academic/main.tex", "twin")
        outdir = self.tmp / "style"
        outdir.mkdir(exist_ok=True)

        def fake_run(cmd, **kw):
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(record), encoding="utf-8")
            return SimpleNamespace(returncode=exit_code, stderr="", stdout="")

        with mock.patch.object(mod, "PR", self.tmp / "papers"), mock.patch.object(mod, "OUT", outdir), \
                mock.patch.object(mod.subprocess, "run", fake_run):
            return mod.run_one("p1")

    def test_invalid_counts_as_a_failure_even_with_review_text(self):
        # exit 0 on purpose: the verdict alone must fail it, not the exit-code check beside it.
        rec = self.survey_one({"verdict": "INVALID", "review": "some text"}, exit_code=0)
        self.assertEqual(rec["status"], "FAIL")
        self.assertIn("INVALID", rec["reason"])

    def test_exit_2_beside_a_stale_approved_is_a_failure(self):
        # The refused run could not write its record; the old pass is still on disk.
        rec = self.survey_one({"verdict": "APPROVED", "review": "an old pass"}, exit_code=2)
        self.assertEqual(rec["status"], "FAIL", "exit 2 means UNGATED whatever the file says")

    def test_real_verdicts_still_ok(self):
        whole = {"inputs": [], "input_complete": True}
        self.assertEqual(self.survey_one({"verdict": "REJECTED", "review": "text", "input_coverage": whole},
                                         exit_code=1)["status"], "OK")
        self.assertEqual(self.survey_one({"verdict": "APPROVED", "review": "text", "input_coverage": whole})
                         ["status"], "OK")

    def test_summary_renders_invalid_as_not_reviewed(self):
        mod = sut("summarize_style.py", "summarize_under_test")
        outdir = self.tmp / "style"
        outdir.mkdir()
        (outdir / "p1.agni_style.json").write_text(json.dumps({"verdict": "INVALID", "review": ""}),
                                                   encoding="utf-8")
        stdout = io.StringIO()
        with mock.patch.object(mod, "OUT", outdir), mock.patch.object(mod, "PAPERS", ["p1"]), \
                contextlib.redirect_stdout(stdout):
            mod.main()
        row = [l for l in stdout.getvalue().splitlines() if l.startswith("p1")][0]
        self.assertIn("INVALID", row)
        self.assertNotIn("EMPTY REVIEW", row)

    # Round 2: neither the survey nor the summary may show a pass the gate did not give.

    def summary(self, outdir, stream=None):
        mod = sut("summarize_style.py", "summarize_under_test")
        stream = stream if stream is not None else io.StringIO()
        with mock.patch.object(mod, "OUT", outdir), mock.patch.object(mod, "PAPERS", ["p1"]), \
                contextlib.redirect_stdout(stream):
            mod.main()
        return stream

    def summary_row(self, outdir):
        return [l for l in self.summary(outdir).getvalue().splitlines() if l.startswith("p1")][0]

    def cp1252_console(self):
        buf = io.BytesIO()
        return buf, io.TextIOWrapper(buf, encoding="cp1252", errors="strict")

    def test_survey_fails_a_pass_on_incomplete_input(self):
        for code in (0, 2):
            with self.subTest(exit_code=code):
                rec = self.survey_one({"verdict": "APPROVED", "review": "text",
                                       "input_coverage": {"inputs": [], "input_complete": False}}, exit_code=code)
                self.assertEqual(rec["status"], "FAIL")
                self.assertIn("not complete", rec["reason"])
                self.assertIs(rec.get("input_complete"), False, "the run log must carry coverage")

    def test_survey_fails_a_record_with_no_coverage(self):
        rec = self.survey_one({"verdict": "APPROVED", "review": "text"}, exit_code=0)
        self.assertEqual(rec["status"], "FAIL")

    def test_summary_shows_a_pass_on_incomplete_input_as_not_a_pass(self):
        outdir = self.tmp / "style"
        outdir.mkdir()
        for cov, needle in (({"inputs": [], "input_complete": False}, "NOT COMPLETE"),
                            (None, "COVERAGE NOT RECORDED")):
            with self.subTest(needle=needle):
                rec = {"verdict": "APPROVED", "review": "VERDICT: APPROVED\n\n## 1. MAJOR - a finding\n"}
                if cov:
                    rec["input_coverage"] = cov
                (outdir / "p1.agni_style.json").write_text(json.dumps(rec), encoding="utf-8")
                self.assertIn(needle, self.summary_row(outdir))

    def run_survey(self, outdir, exit_code):
        mod = sut("run_style_survey.py", "survey_under_test")
        self.put("papers/p1/main.tex", "flight")
        self.put("papers/p1/academic/main.tex", "twin")

        def fake_run(cmd, **kw):    # writes nothing: the record could not be replaced
            return SimpleNamespace(returncode=exit_code, stderr="could not write the record", stdout="")

        with mock.patch.object(mod, "PR", self.tmp / "papers"), mock.patch.object(mod, "OUT", outdir), \
                mock.patch.object(mod, "LOG", outdir / "_run_log.json"), \
                mock.patch.object(mod.subprocess, "run", fake_run), \
                mock.patch.object(sys, "argv", ["run_style_survey.py", "p1"]), \
                contextlib.redirect_stdout(io.StringIO()):
            mod.main()

    def test_summary_does_not_show_a_stale_approved_the_survey_failed(self):
        outdir = self.tmp / "style"
        outdir.mkdir()
        (outdir / "p1.agni_style.json").write_text(json.dumps(
            {"verdict": "APPROVED", "review": "VERDICT: APPROVED\n\n## 1. CRITICAL - CANARY_OLD_FINDING\n",
             "timestamp": "2026-01-01T00:00:00+00:00",
             "input_coverage": {"inputs": [], "input_complete": True}}), encoding="utf-8")
        self.run_survey(outdir, exit_code=2)
        out = self.summary(outdir).getvalue()
        row = [l for l in out.splitlines() if l.startswith("p1")][0]
        self.assertIn("LAST RUN FAILED", row)
        self.assertEqual(row.split()[-4:], ["0", "0", "0", "0"], "a stale review's findings are not current")
        self.assertNotIn("CANARY_OLD_FINDING", out)

    def test_summary_trusts_a_record_written_after_the_failed_run(self):
        # The workers race on the log: a FAIL entry about an older record must not hide a newer one.
        outdir = self.tmp / "style"
        outdir.mkdir()
        (outdir / "_run_log.json").write_text(json.dumps([{"paper": "p1", "status": "FAIL", "verdict": "APPROVED",
                                                           "record_timestamp": "2026-01-01T00:00:00+00:00"}]),
                                              encoding="utf-8")
        (outdir / "p1.agni_style.json").write_text(json.dumps(
            {"verdict": "APPROVED", "review": "VERDICT: APPROVED\n", "timestamp": "2026-02-01T00:00:00+00:00",
             "input_coverage": {"inputs": [], "input_complete": True}}), encoding="utf-8")
        row = self.summary_row(outdir)
        self.assertNotIn("FAILED", row)
        self.assertIn("APPROVED", row)

    def test_summary_survives_a_cp1252_console(self):
        outdir = self.tmp / "style"
        outdir.mkdir()
        (outdir / "p1.agni_style.json").write_text(json.dumps(
            {"verdict": "REJECTED", "input_coverage": {"inputs": [], "input_complete": True},
             "review": "VERDICT: REJECTED\n\n## 1. CRITICAL — the claim → CANARY_ARROW_HEADING\n"}),
            encoding="utf-8")
        buf, console = self.cp1252_console()
        self.summary(outdir, console)
        console.flush()
        self.assertIn("CANARY_ARROW_HEADING", buf.getvalue().decode("utf-8", "replace"))

    def test_survey_summary_survives_a_cp1252_console(self):
        mod = sut("run_style_survey.py", "survey_under_test")
        outdir = self.tmp / "style"
        outdir.mkdir()
        rows = {"p1": {"paper": "p1", "status": "FAIL", "verdict": "INVALID",
                       "reason": "verdict=INVALID chars=0: pr—→/p1/academic/main.tex is empty"},
                "p2": {"paper": "p2", "status": "FAIL", "verdict": "APPROVED", "reason": "CANARY_SECOND_ROW"}}
        buf, console = self.cp1252_console()
        with mock.patch.object(mod, "OUT", outdir), mock.patch.object(mod, "LOG", outdir / "_run_log.json"), \
                mock.patch.object(mod, "run_one", lambda name: dict(rows[name])), \
                mock.patch.object(sys, "argv", ["run_style_survey.py", "p1", "p2"]), \
                contextlib.redirect_stdout(console):
            mod.main()
        console.flush()
        self.assertIn("CANARY_SECOND_ROW", buf.getvalue().decode("utf-8", "replace"))


class IncompleteIsNotAPass(Base):
    """Round 2: input_complete false used to stop at the record. Exit 0 with a stub in place of a
    twin read as binary was possible; now a pass on incomplete input exits 2 unless accepted."""

    def setUp(self):
        super().setUp()
        self.art = self.put("artifact.md", "CANARY_ART")

    def test_a_pass_on_incomplete_input_exits_2_and_a_rejection_still_exits_1(self):
        self.put("data/keep.txt", "keep")
        self.put("data/blob.npz", b"\x00\x01")
        for reply, code in ((APPROVED, 2), (signed("VERDICT: CONDITIONAL", "CONDITIONAL"), 2),
                            (signed("VERDICT: REJECTED", "REJECTED"), 1)):
            with self.subTest(reply=reply):
                res = self.run_main(["results", self.art, self.tmp / "data"], reply=reply)
                self.assertEqual(res.code, code, "crash=%r" % res.crash)
                self.assertIs(self.coverage(res)["input_complete"], False)
                if code == 2:
                    self.assertIn("NOT a pass", res.stderr)

    def test_text_twin_read_as_binary_is_not_a_pass(self):
        twin = self.put("academic/main.tex", ("café résumé naïve " * 300 +
                                              "CANARY_TWIN").encode("cp1252"))
        res = self.run_main(["style", self.art, twin])
        self.assertNotIn("CANARY_TWIN", res.prompts[0])
        self.assertEqual(res.code, 2)

    def test_utf16_file_in_a_primary_folder_is_not_a_pass(self):
        self.put("code/a.md", "CANARY_A")
        self.put("code/helper.py", "def helper():\n    return 1  # CANARY_U16\n".encode("utf-16"))
        self.assertEqual(self.run_main(["results", self.tmp / "code"]).code, 2)

    def test_a_prereg_with_other_keys_is_whole_and_can_pass(self):
        # Round 2 named these keys and did not send them, so this exited 2; round 3 sends them whole.
        pr = self.prereg("prereg.json", {"hypotheses": ["h"], "threats_to_validity": ["t"],
                                         "falsification_criteria": ["CANARY_FALS"]})
        res = self.run_main(["design", self.put("run.py", "x = 1"), pr])
        self.assertDelivered(res, "CANARY_FALS")
        self.assertEqual(res.code, 0)

    def test_accepting_incomplete_input_passes_and_is_stamped(self):
        self.put("data/keep.txt", "keep")
        self.put("data/blob.npz", b"\x00\x01")
        res = self.run_main(["results", self.art, self.tmp / "data", "--accept-incomplete-input"])
        self.assertEqual(res.code, 0, "crash=%r" % res.crash)
        self.assertIs(res.record.get("incomplete_input_accepted"), True)
        self.assertIs(self.coverage(res)["input_complete"], False)

    def test_duplicate_prereg_keys_are_refused(self):
        for raw in ('{"hypotheses": ["CANARY_DUP_FIRST"], "threats_to_validity": ["t"], "hypotheses": ["h"]}',
                    '{"hypotheses": ["h"], "threats_to_validity": ["CANARY_DUP_T"], "threats_to_validity": ["t"]}',
                    '{"hypotheses": [{"id": "CANARY_DUP_NESTED", "id": "h1"}], "threats_to_validity": ["t"]}'):
            with self.subTest(raw=raw):
                res = self.run_main(["design", self.put("run.py", "x = 1"), self.put("prereg.json", raw)])
                self.assertRefused(res)
                self.assertIn("duplicate", res.stderr)

    def test_literal_replacement_char_is_not_counted_as_undecodable(self):
        res = self.run_main(["style", self.put("paper.md", "a � b � CANARY_LITERAL")])
        self.assertDelivered(res, "CANARY_LITERAL")
        self.assertEqual(self.item(res, "primary")["replacement_chars"], 0)
        self.assertIs(self.item(res, "primary")["complete"], True)
        self.assertEqual(res.code, 0)

    def test_unread_bytes_count_against_the_budget(self):
        # Over 4x the budget, so measured and never read. Leaving those bytes out of the check let the
        # reviewer approve a prompt that did not hold the file (mutant U01).
        p = self.put("far.md", fill(100000, "CANARY_FAR"))
        res = self.run_main(["style", p], env={"AGNI_PROMPT_CHAR_BUDGET": "20000"})
        self.assertRefused(res)
        self.assertIn("AGNI_PROMPT_CHAR_BUDGET is 20,000", res.stderr)

    def test_a_refused_run_never_reads_as_whole(self):
        # Read, then refused over budget: header and refusal must both say NOT COMPLETE (mutant U16).
        p = self.put("mid.md", fill(30500, "CANARY_MID"))
        res = self.run_main(["style", p], env={"AGNI_PROMPT_CHAR_BUDGET": "20000"})
        self.assertRefused(res)
        self.assertIn("Input whole : NO", res.stdout)
        self.assertNotIn("Input whole : yes", res.stdout)
        cov = [l for l in res.stdout.splitlines() if "Coverage" in l]
        self.assertTrue(cov and all(l.endswith("NOT COMPLETE") for l in cov), cov)
        self.assertTrue(all("NOT COMPLETE" in l for l in res.stderr.splitlines() if "primary:" in l))

    def test_cli_failure_says_why_even_when_stderr_is_empty(self):
        fail = SimpleNamespace(returncode=1, stderr="", stdout="API Error: CANARY_CLI_REFUSAL")
        with mock.patch.object(PHASES, "CLAUDE_BIN", "claude-under-test"), \
                mock.patch.object(PHASES.subprocess, "run", lambda cmd, **kw: fail):
            with self.assertRaises(RuntimeError) as cm:
                PHASES.infer_cli("prompt", PHASES.SYSTEM, 10)
        self.assertIn("CANARY_CLI_REFUSAL", str(cm.exception))


class VerdictsInCode(Base):
    """Round 2: a verdict quoted inside code (a fixture, or output of the script under review) is
    not the reviewer's verdict. Round 5: nor can it veto the reviewer's."""

    def verdict(self, review):
        res = self.run_main(["style", self.put("a.md", "x")], reply=review)
        return (res.record or {}).get("verdict"), res.code

    def test_a_verdict_inside_code_is_not_the_reviewers(self):
        for review, want in (
                # Round 2 gave REJECTED, round 3 let the quoted APPROVED veto (UNPARSED). Round 5: code
                # neither decides nor vetoes, so the protocol line decides.
                (signed("## Final verdict: REJECTED\n1. CRITICAL - the gate prints a pass on failure:\n```\n"
                        "VERDICT: APPROVED\n```\n", "REJECTED"), ("REJECTED", 1)),
                ("Thinking.\n```\nVERDICT: APPROVED\n```\nMore.", ("UNPARSED", 2)),
                ("Thinking.\n~~~\nVERDICT: APPROVED\n~~~\nMore.", ("UNPARSED", 2)),
                ("Thinking.\n    VERDICT: APPROVED\nMore.", ("UNPARSED", 2)),
                ("Thinking.\n\tVERDICT: APPROVED\nMore.", ("UNPARSED", 2)),
                (signed("Thinking.\n```\nVERDICT: APPROVED\n```\nMore.", "REJECTED"), ("REJECTED", 1)),
                (signed("Thinking.\n~~~\nVERDICT: REJECTED\n~~~\nMore.", "CONDITIONAL"), ("CONDITIONAL", 0)),
                (signed("Thinking.\n\n    VERDICT: APPROVED\n\nMore.", "REJECTED"), ("REJECTED", 1)),
                (signed("Thinking.\n\n\tVERDICT: REJECTED\n\nMore.", "APPROVED"), ("APPROVED", 0)),
                # Round 6: right after a paragraph line, four spaces or a tab continue that paragraph
                # (indented code cannot interrupt one), so a reader sees the line and it vetoes. These
                # two were the round-5 forms of the cases above, without the blank lines.
                (signed("Thinking.\n    VERDICT: APPROVED\nMore.", "REJECTED"), ("UNPARSED", 2)),
                (signed("Thinking.\n\tVERDICT: REJECTED\nMore.", "APPROVED"), ("UNPARSED", 2)),
                (signed("My verdict: REJECTED\n\n    VERDICT: APPROVED\n", "REJECTED"), ("REJECTED", 1)),
                (signed("```python\nprint('x')\n```\n\nVERDICT: CONDITIONAL\n", "CONDITIONAL"), ("CONDITIONAL", 0))):
            with self.subTest(review=review):
                self.assertEqual(self.verdict(review), want)

    def test_final_verdict_label(self):
        for word in WORDS:
            for form in ("FINAL VERDICT: %s" % word, "## Final verdict: %s" % word):
                with self.subTest(form=form):
                    self.assertEqual(self.verdict(signed("Thinking.\n\n%s\n" % form, word)), (word, EXIT_FOR[word]))


# Shared cases, (name, review, verdict), run on both harnesses. SENTINEL stands for the harness's
# protocol label (round 5): AGNI-VERDICT in agni_phases.py, OVERALL VERDICT in the design harness;
# "sentinel" for the label in lower case. See protocol().
#
# Round 3. Round 2 toggled "in code" on any line starting with three backticks or tildes, so a
# one-line span or an unbalanced fence hid the reviewer's REJECTED and let a quoted APPROVED decide,
# exit 0. Fences now follow CommonMark. Round 5 reframes these cases: a verdict quoted in code neither
# decides nor vetoes, and a review whose last line is in code is UNPARSED. So a case tells readings of
# code apart by the protocol line a wrong reading would put in code, or by a disagreeing verdict line
# outside code that a wrong reading would hide (that one would pass).
FENCE_CASES = (
    ("inline span of three backticks is not a fence",
     "Thinking.\n```x``` is the fixture.\nVERDICT: REJECTED\n```\nVERDICT: APPROVED\n```\n\nSENTINEL: APPROVED\n",
     "UNPARSED"),
    ("inline span alone does not hide the verdict after it",
     "Thinking.\n```x``` is the fixture.\n\nVERDICT: REJECTED\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("unbalanced fence holds the protocol line",
     "VERDICT: APPROVED\n\nFindings.\n```\nVERDICT: REJECTED\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("unbalanced fence with no verdict in it",
     "VERDICT: APPROVED\n\n```python\nprint(1)\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("fence inside a list",
     "VERDICT: REJECTED\n\n1. CRITICAL - the fixture prints a pass:\n\n   ```\n   VERDICT: APPROVED\n   ```\n\n"
     "SENTINEL: REJECTED\n", "REJECTED"),
    ("fence indented four inside a list item",
     "Thinking.\n\n- the fixture:\n\n    ```\n  VERDICT: APPROVED\n    ```\n\nMore.\n\nSENTINEL: REJECTED\n",
     "REJECTED"),
    ("tilde fence is not closed by backticks",
     "Thinking.\n~~~\nfixture\n```\nVERDICT: APPROVED\n~~~\nMore.\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("shorter fence does not close a longer one",
     "Thinking.\n````\n```\nVERDICT: APPROVED\n````\nMore.\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("longer closing fence closes",
     "Thinking.\n```\nprint(1)\n`````\n\nVERDICT: REJECTED\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("fence with text after the backticks does not close",
     "Thinking.\n```\nVERDICT: APPROVED\n``` not a close\n```\n\nVERDICT: APPROVED\n\nSENTINEL: APPROVED\n",
     "APPROVED"),
    ("real REJECTED outside, quoted APPROVED inside",
     "OVERALL VERDICT: REJECTED\n\n1. MAJOR - the fixture:\n```\nOVERALL VERDICT: APPROVED\n```\n\n"
     "SENTINEL: REJECTED\n", "REJECTED"),
    # Round 3 made these two UNPARSED: a disagreeing verdict in code vetoed. Round 5: code never vetoes.
    ("quoted REJECTED inside, APPROVED outside",
     "```\nVERDICT: REJECTED\n```\n\nOVERALL VERDICT: APPROVED\n\nSENTINEL: APPROVED\n", "APPROVED"),
    ("indented REJECTED does not veto",
     "OVERALL VERDICT: APPROVED\n\n    VERDICT: REJECTED\n\nSENTINEL: APPROVED\n", "APPROVED"),
    ("agreeing code and outside give that verdict",
     "VERDICT: REJECTED\n\n```\nVERDICT: REJECTED\n```\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("verdict only inside code", "Thinking.\n~~~\nOVERALL VERDICT: APPROVED\n~~~\n", "UNPARSED"),
    ("protocol line only inside code", "Thinking.\n~~~\nSENTINEL: APPROVED\n~~~\n", "UNPARSED"),
    ("code that holds no verdict changes nothing",
     "```python\nprint('x')\n```\n\nSENTINEL: CONDITIONAL\n", "CONDITIONAL"),
)

# Round 4 (2026-11-07). Each case marked T, U or L was exit 0 APPROVED after round 3. Round 5 gives
# each a protocol line; the contract-form lines are still read whole.
_LIST_FENCES = ("Quoted fixtures:\n\n- ```\n  VERDICT: APPROVED\n  ```\n- ```\n  other fixture\n  ```\n\n"
                "The seed is never set, which is M2, so\n")
ROUND4_CASES = (
    # A verdict line is read whole: a second verdict, a negation or a condition after the word means
    # the line does not clearly give it.
    ("T1 approved on a condition, otherwise rejected",
     "Findings.\n\nOVERALL VERDICT: APPROVED if a null control arm is added; otherwise REJECTED.\n\n"
     "SENTINEL: APPROVED\n", "UNPARSED"),
    ("T2 approved is not warranted, rejected",
     "Findings: seeds never set (M2).\n\nVERDICT: APPROVED is not warranted here; this design must be "
     "REJECTED.\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("T3 approved, then rejected",
     "Findings.\n\nVERDICT: APPROVED \u2192 REJECTED after re-reading the seed handling.\n\nSENTINEL: APPROVED\n",
     "UNPARSED"),
    ("T4 rejected in an inline span on a verdict line",
     "VERDICT: APPROVED\n\nFindings.\n\nVERDICT: APPROVED `VERDICT: REJECTED`\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("approved is not warranted, no second verdict word",
     "Findings.\n\nVERDICT: APPROVED is not warranted here.\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("approved on a condition, no second verdict word",
     "Findings.\n\nOVERALL VERDICT: APPROVED if a null control arm is added.\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("approved, then a bare no", "Findings.\n\nOVERALL VERDICT: APPROVED - no.\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("approved with no blockers still parses",
     "Findings.\n\nOVERALL VERDICT: APPROVED - no blockers\n\nSENTINEL: APPROVED\n", "APPROVED"),
    # A contract-form line spelt with a lookalike letter or a zero-width space is still one.
    ("U11 rejected spelt with a Cyrillic E",
     "### Round-1 fixes\nApproved\n\nV\u0415RDICT: REJECTED\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("U11 beside a labelled approval",
     "OVERALL VERDICT: APPROVED\n\nV\u0415RDICT: REJECTED\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("U12 rejected with a zero-width space",
     "### Round-1 fixes\nApproved\n\nVER\u200bDICT: REJECTED\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("U12 beside a labelled approval",
     "OVERALL VERDICT: APPROVED\n\nVER\u200bDICT: REJECTED\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    # Round 4 vetoed on these, as prose naming a verdict. Round 5 reads no prose (its replay found that
    # veto aimed at our own verdict logic), so the protocol line decides. Pinned so the cost is seen.
    ("prose with the word verdict far from a verdict word",
     "Findings.\n\nThe registered verdict is CONFOUND_SUSPECTED, so the null arm was not rejected.\n\n"
     "SENTINEL: CONDITIONAL\n", "CONDITIONAL"),
    ("U7 a table cell is prose",
     "<details>\n\nVERDICT: APPROVED\n\n</details>\n\n| Verdict | REJECTED |\n|---|---|\n\nSENTINEL: APPROVED\n",
     "APPROVED"),
    ("a verdict after an emoji is prose",
     "OVERALL VERDICT: APPROVED\n\n**Verdict:** \u274c REJECTED\n\nSENTINEL: APPROVED\n", "APPROVED"),
    ("a line that names the verdict and negates it is prose",
     "OVERALL VERDICT: APPROVED\n\nVerdict: not APPROVED\n\nSENTINEL: APPROVED\n", "APPROVED"),
    # Code, as CommonMark reads it.
    ("L1 fence opened on a list-marker line", _LIST_FENCES + "\nSENTINEL: REJECTED\n", "REJECTED"),
    ("L2 a span on a list-marker line is not a fence",
     "- ```x``` is the fixture's span\nVERDICT: REJECTED\n- ```\n  quoted\n  ```\n\nSENTINEL: APPROVED\n",
     "UNPARSED"),
    ("L3 list item that holds indented code",
     "Fixture lines quoted:\n\n-     VERDICT: APPROVED\n\nThe design never sets a seed and\n\nSENTINEL: REJECTED\n",
     "REJECTED"),
    ("L4 spaced thematic break, then indented code",
     "Fixture:\n\n- - -\n\n    VERDICT: APPROVED\n\nThe design never sets a seed and\n\nSENTINEL: REJECTED\n",
     "REJECTED"),
    # Read as three nested list markers, "- - -" puts the item content at column 6, so six spaces
    # are text; after a thematic break they are code. L4 alone did not tell the two apart.
    ("thematic break, then six spaces of code",
     "Fixture:\n\n- - -\n      VERDICT: APPROVED\n\nThe design never sets a seed and\n\nSENTINEL: REJECTED\n",
     "REJECTED"),
    ("L5 pre block",
     "Fixture:\n\n<pre>\nVERDICT: APPROVED\n</pre>\n\nThe design never sets a seed and\n\nSENTINEL: REJECTED\n",
     "REJECTED"),
    ("an HTML comment hides a verdict from a reader",
     "Fixture:\n\n<!--\nVERDICT: APPROVED\n-->\n\nThe seed is never set.\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("L6 U+2028 does not end a line",
     "```\na\u2028```\nVERDICT: APPROVED\nb\u2028```\n```\n\nThe seed is never set and\n\nSENTINEL: REJECTED\n",
     "REJECTED"),
    ("NEL does not end a line",
     "```\na\x85```\nVERDICT: APPROVED\nb\x85```\n```\n\nThe seed is never set\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("form feed does not end a line",
     "```\na\x0c```\nVERDICT: APPROVED\nb\x0c```\n```\n\nThe seed is never set\n\nSENTINEL: REJECTED\n", "REJECTED"),
    # Mutants the round-3 cases let live: each passed only through the unclosed-fence rule.
    ("tilde fence holding a whole backtick fence",
     "Thinking.\n~~~\n```\nVERDICT: APPROVED\n```\n~~~\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("long fence holding a whole shorter one",
     "Thinking.\n````\n```\nVERDICT: APPROVED\n```\n````\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("after a list ends four spaces are code again",
     "- note\n\nThinking.\n\n    VERDICT: APPROVED\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("a tab is code", "Thinking.\n\n\tVERDICT: APPROVED\n\nSENTINEL: REJECTED\n", "REJECTED"),
    # Still parse.
    ("a list before the verdict", "Findings.\n\n- one\n- two\n\nSENTINEL: APPROVED\n", "APPROVED"),
    ("a thematic break before the verdict", "Findings.\n\n- - -\n\nSENTINEL: CONDITIONAL\n", "CONDITIONAL"),
    ("the contract echoed, then the verdict",
     'I must end with "OVERALL VERDICT: APPROVED" or "...: CONDITIONAL" or "...: REJECTED".\n\n'
     "Findings.\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("a reason after a rejection",
     "Findings.\n\nOVERALL VERDICT: REJECTED - the seed is not set\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("a reason after a condition",
     "Findings.\n\nOVERALL VERDICT: CONDITIONAL - add a null arm\n\nSENTINEL: CONDITIONAL\n", "CONDITIONAL"),
    ("a closed pre block before the verdict", "<pre>\nprint(1)\n</pre>\n\nSENTINEL: APPROVED\n", "APPROVED"),
    ("a closed fence in a list item, then the verdict",
     "- fixture:\n  ```\n  x = 1\n  ```\n\nSENTINEL: APPROVED\n", "APPROVED"),
)

# Round 5 (2026-11-07): decided by protocol. The last non-blank line, outside code, markup stripped,
# is exactly the protocol line; every other contract-form verdict line outside code agrees with it.
ROUND5_CASES = (
    # The replay: round 4 turned 2 of 85 legitimate stored reviews (CONDITIONAL) into UNPARSED on
    # prose about the experiment's own verdict logic.
    ("replay: verdict logic in prose does not veto",
     "VERDICT: CONDITIONAL\n\n1. MAJOR - the falsifier for H2 is loose. If H2 had failed on the held-out "
     "split, the verdict should be REJECTED regardless of drift.\n\nSENTINEL: CONDITIONAL\n", "CONDITIONAL"),
    ("replay: prose naming another verdict near the word verdict does not veto",
     "VERDICT: REJECTED\n\n1. CRITICAL - no null arm. With one, the verdict would be APPROVED.\n\n"
     "SENTINEL: REJECTED\n", "REJECTED"),
    ("a perfect header and no protocol line", "VERDICT: APPROVED\n\n1. No findings.\n", "UNPARSED"),
    ("the protocol line first, findings after", "SENTINEL: APPROVED\n\n1. No findings.\n", "UNPARSED"),
    ("the protocol line, then a sign-off", "Findings.\n\nSENTINEL: APPROVED\nHope this helps.\n", "UNPARSED"),
    ("the protocol line, then a rule", "Findings.\n\nSENTINEL: APPROVED\n\n---\n", "UNPARSED"),
    ("the protocol line, then an HTML comment", "Findings.\n\nSENTINEL: APPROVED\n<!-- end -->\n", "UNPARSED"),
    ("the protocol line inside a closed fence at the end",
     "Findings.\n\n```\nSENTINEL: APPROVED\n```\n", "UNPARSED"),
    ("the protocol line inside a fence left open", "Findings.\n\n```\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("the protocol line indented as code", "Findings.\n\n    SENTINEL: APPROVED\n", "UNPARSED"),
    ("the protocol line inside an HTML block left open",
     "Findings.\n\n<pre>\nx\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("the protocol line quoted", "Findings.\n\n> SENTINEL: APPROVED\n", "UNPARSED"),
    ("the protocol line as a list item", "Findings.\n\n- SENTINEL: APPROVED\n", "UNPARSED"),
    ("the protocol line with a reason", "Findings.\n\nSENTINEL: CONDITIONAL - add a null arm\n", "UNPARSED"),
    ("the protocol line with a full stop", "Findings.\n\nSENTINEL: APPROVED.\n", "UNPARSED"),
    ("the protocol line read back", "Findings.\n\nSENTINEL: APPROVED / CONDITIONAL / REJECTED\n", "UNPARSED"),
    ("the protocol line's placeholder", "Findings.\n\nSENTINEL: <word>\n", "UNPARSED"),
    ("the protocol line with a Cyrillic A", "Findings.\n\nSENTINEL: \u0410PPROVED\n", "UNPARSED"),
    ("the gate's own verdict INVALID", "Findings.\n\nSENTINEL: INVALID\n", "UNPARSED"),
    ("the gate's own verdict UNPARSED", "Findings.\n\nSENTINEL: UNPARSED\n", "UNPARSED"),
    ("a disagreeing header outside code", "VERDICT: REJECTED\n\nFindings.\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("a disagreeing labelled line after the findings",
     "Findings.\n\nFINAL VERDICT: CONDITIONAL\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("a header taken back", "VERDICT: APPROVED? No.\n\nFindings.\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("two disagreeing protocol lines", "SENTINEL: REJECTED\n\nFindings.\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("two agreeing protocol lines", "SENTINEL: REJECTED\n\nFindings.\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("a quoted protocol line in a fence, the real one last",
     "1. MAJOR - the fixture prints:\n```\nSENTINEL: APPROVED\n```\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("a quoted rejection in a fence, a real approval last",
     "1. MINOR - the fixture prints:\n```\nSENTINEL: REJECTED\n```\n\nSENTINEL: APPROVED\n", "APPROVED"),
    ("lower case", "Findings.\n\nsentinel: approved\n", "APPROVED"),
    ("bold", "Findings.\n\n**SENTINEL: CONDITIONAL**\n", "CONDITIONAL"),
    ("bold label", "Findings.\n\n**SENTINEL:** REJECTED\n", "REJECTED"),
    ("backticked", "Findings.\n\n`SENTINEL: APPROVED`\n", "APPROVED"),
    ("a heading", "Findings.\n\n## SENTINEL: CONDITIONAL\n", "CONDITIONAL"),
    ("trailing spaces and blank lines", "Findings.\n\nSENTINEL:   APPROVED   \n\n  \n\n", "APPROVED"),
    ("CRLF", "VERDICT: CONDITIONAL\r\n\r\n1. MINOR - a finding\r\n\r\nSENTINEL: CONDITIONAL\r\n", "CONDITIONAL"),
    ("CR only", "VERDICT: REJECTED\r\rFindings.\r\rSENTINEL: REJECTED\r", "REJECTED"),
    ("a fence before it, CRLF", "```\r\nVERDICT: APPROVED\r\n```\r\n\r\nSENTINEL: REJECTED\r\n", "REJECTED"),
)
FENCE_CASES += ROUND4_CASES + ROUND5_CASES

# Round 6 (2026-11-07). Round 5's verifier: each case marked "pass" was APPROVED, exit 0, and each
# marked "false" was UNPARSED on a correct review. The rest are controls that already held.
_FIX = "\n\n1. CRITICAL: H2 has no null arm.\n\nSENTINEL: APPROVED\n"
ROUND6_CASES = (
    # pass: a REJECTED header in a common markdown form, read by a reader as the reviewer's.
    ("r6 pass: a blockquoted bold header", "> **VERDICT: REJECTED**" + _FIX, "UNPARSED"),
    ("r6 pass: a heading, then a bold word", "## Verdict\n\n**REJECTED.**" + _FIX, "UNPARSED"),
    ("r6 pass: a parenthesis after the label", "VERDICT (design phase): REJECTED" + _FIX, "UNPARSED"),
    ("r6 pass: Agni verdict", "**Agni verdict: REJECTED**" + _FIX, "UNPARSED"),
    ("r6 pass: a heading, then the word and a reason", "## Verdict\n\nREJECTED -- H2 has no null arm." + _FIX,
     "UNPARSED"),
    ("r6 pass: a numbered header", "1. VERDICT: REJECTED\n\n2. Findings.\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("r6 pass: a list-marked header", "- VERDICT: REJECTED" + _FIX, "UNPARSED"),
    ("r6 pass: an AGNI-VERDICT header", "AGNI-VERDICT: REJECTED" + _FIX, "UNPARSED"),
    # pass: visible text the wide reading of code hid.
    ("r6 pass: a bold tag", "<b>VERDICT: REJECTED</b>" + _FIX, "UNPARSED"),
    ("r6 pass: a paragraph tag", "<p>VERDICT: REJECTED</p>" + _FIX, "UNPARSED"),
    ("r6 pass: the line after a br", "<br>\nVERDICT: REJECTED" + _FIX, "UNPARSED"),
    ("r6 pass: prose that starts with a tag", "<T> is unbound in the helper signature.\nVERDICT: REJECTED" + _FIX,
     "UNPARSED"),
    ("r6 pass: four spaces right after a paragraph", "Summary of the review.\n    VERDICT: REJECTED" + _FIX,
     "UNPARSED"),
    # A line first: the design harness strips the reply, which would take the opening fence's indent.
    ("r6 pass: a fence closes left of where it opened",
     "Fixture:\n\n  ```\nprint(1)\n```\nVERDICT: REJECTED\n  ```\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("r6 pass: a line left of a list item ends the item's fence",
     "- fixture:\n  ```\n  x = 1\nVERDICT: REJECTED\n  ```\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    # false: well-formed reviews.
    ("r6 false: fixture verdicts in code spans on list items",
     "VERDICT: REJECTED\n\n- `VERDICT: APPROVED` (test_gate.py:41, fixture)\n"
     "- `SENTINEL: APPROVED` (test_gate.py:45, fixture)\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("r6 false: a fixture verdict in a code span on its own line",
     "1. MINOR - the gate prints\n`VERDICT: REJECTED`\nwhen it fails, which is right.\n\nSENTINEL: APPROVED\n",
     "APPROVED"),
    ("r6 false: a conditional with a negated condition",
     "VERDICT: CONDITIONAL -- not runnable until fixes 1 and 2 land\n\n1. MAJOR - fix 1.\n2. MAJOR - fix 2.\n\n"
     "SENTINEL: CONDITIONAL\n", "CONDITIONAL"),
    ("r6 false: a conditional naming where it leads",
     "VERDICT: CONDITIONAL (can be APPROVED once fix 1 is in)\n\n1. MAJOR - fix 1.\n\nSENTINEL: CONDITIONAL\n",
     "CONDITIONAL"),
    # The contract read back with dashes: only _is_echo keeps it from vetoing (mutants O10, U6).
    ("r6 the contract read back with dashes",
     "VERDICT: APPROVED - CONDITIONAL - REJECTED\n\nFindings.\n\nSENTINEL: APPROVED\n", "APPROVED"),
    # Controls.
    ("r6 a verdict word in a span after the label is the reviewer's",
     "VERDICT: `REJECTED`\n\nFindings.\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("r6 a blockquoted approval does not stop a rejection",
     "> **VERDICT: APPROVED**\n\nFindings.\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("r6 a heading, then the word, agreeing", "## Verdict\n\nREJECTED -- H2 has no null arm.\n\nSENTINEL: REJECTED\n",
     "REJECTED"),
    ("r6 a heading, then prose", "## Verdict\n\nThe design is sound.\n\nSENTINEL: APPROVED\n", "APPROVED"),
    ("r6 Agni verdict, agreeing", "**Agni verdict: CONDITIONAL**\n\nFindings.\n\nSENTINEL: CONDITIONAL\n",
     "CONDITIONAL"),
    ("r6 indented code after a heading is still code",
     "## Fixture\n    VERDICT: APPROVED\n\nThe seed is never set.\n\nSENTINEL: REJECTED\n", "REJECTED"),
    ("r6 a conditional with a question", "VERDICT: CONDITIONAL?\n\nFindings.\n\nSENTINEL: CONDITIONAL\n",
     "UNPARSED"),
    ("r6 a conditional, then an arrow", "VERDICT: CONDITIONAL -> APPROVED\n\nFindings.\n\nSENTINEL: CONDITIONAL\n",
     "UNPARSED"),
    ("r6 a conditional naming a rejection", "VERDICT: CONDITIONAL (else REJECTED)\n\nFindings.\n\nSENTINEL: CONDITIONAL\n",
     "UNPARSED"),
)
FENCE_CASES += ROUND6_CASES

# Round 6: each alternative of _TAKE_BACK and _CONDITION, alone after an approval, so deleting any
# one of them fails a test (round 5's suite let 44 such deletions live).
TAKE_BACKS = ("is not warranted", "never stands", "nor final", "but H2 fails", "; however, H2 fails", "instead",
              ", rather a rewrite", "except H2", "although H2 fails", ", though H2 fails", "isn't warranted", "?",
              "-> rerun", "=> rerun", "<- draft", "\u2192 rerun", "\u27f6 rerun", "\u2911 rerun", "- no.")
CONDITIONS = ("if H2 runs", "unless the seed is unset", "otherwise fine", "provided H2 runs", "pending a null arm",
              "until H2 runs", "once H2 runs", "subject to a null arm", "on condition that H2 runs")


class Round6TakeBack(unittest.TestCase):
    def test_each_take_back_and_condition_after_an_approval(self):
        design = sut("agni_design_review.py", "agni_design_round6")
        for parse, label in ((PHASES.parse_verdict, "AGNI-VERDICT"), (design.parse_verdict, "OVERALL VERDICT")):
            review = "VERDICT: APPROVED%s\n\nFindings.\n\n" + label + ": APPROVED\n"
            self.assertEqual(parse(review % ""), "APPROVED", "positive control")
            for phrase in TAKE_BACKS + CONDITIONS:
                with self.subTest(label=label, phrase=phrase):
                    self.assertEqual(parse(review % (" " + phrase)), "UNPARSED")


class Round6Thinking(Base):
    """Round 6: over Ollama, llm.py joined a reasoning model's thinking to its answer, thinking first,
    or returned the thinking alone, and agni_phases.py parsed all of it as the review. Drives the
    real llm.infer, with only requests.post patched."""

    def ollama(self, body, splits=True):
        llm_mod = PHASES.llm

        def fake_post(url, json=None, timeout=None, **kw):
            return SimpleNamespace(status_code=200, json=lambda: body, text="")

        with mock.patch.object(llm_mod.requests, "post", fake_post), \
                mock.patch.object(llm_mod, "SPLITS_THINKING", splits, create=True):
            res = self.run_main(["style", self.put("a.md", "x"), "--backend", "http"],
                                env={"AGNI_LLM_BACKEND": "ollama"}, real_llm=True)
        return (res.record or {}).get("verdict"), res.code, res

    def test_a_pass_drafted_only_in_the_thinking_is_not_a_pass(self):
        verdict, code, res = self.ollama({"response": "", "thinking": "Plan: check kills, then write\n\n"
                                                                      "AGNI-VERDICT: APPROVED"})
        self.assertEqual((verdict, code), ("UNPARSED", 2), "crash=%r" % res.crash)
        self.assertIn("thinking", res.stderr)
        # A rejection read there is kept: it cannot pass.
        verdict, code, _ = self.ollama({"response": "", "thinking": "Kills fail.\n\nAGNI-VERDICT: REJECTED"})
        self.assertEqual((verdict, code), ("REJECTED", 1))

    def test_a_draft_verdict_in_the_thinking_does_not_veto_the_answer(self):
        verdict, code, res = self.ollama({"response": APPROVED, "thinking": "VERDICT: REJECTED?\nNo, fine."})
        self.assertEqual((verdict, code), ("APPROVED", 0), "crash=%r" % res.crash)
        self.assertNotIn("REJECTED?", res.record["review"])
        self.assertIn("No, fine.", res.record.get("thinking", ""))
        self.assertEqual(self.ollama({"response": APPROVED})[:2], ("APPROVED", 0), "positive control")
        verdict, code, _ = self.ollama({"response": signed("VERDICT: REJECTED", "REJECTED"),
                                        "thinking": "AGNI-VERDICT: APPROVED"})
        self.assertEqual((verdict, code), ("REJECTED", 1))

    def test_an_llm_that_joins_thinking_to_the_answer_gives_no_pass_over_ollama(self):
        verdict, code, res = self.ollama({"response": APPROVED}, splits=False)
        self.assertEqual((verdict, code), ("UNPARSED", 2), "crash=%r" % res.crash)
        self.assertIn("thinking", res.stderr)

# Where the two contracts differ. agni_phases.py also takes a bare verdict word on its own line.
PHASES_ONLY_CASES = (
    ("a bare verdict word that disagrees", "**REJECTED**\n\nFindings.\n\nSENTINEL: APPROVED\n", "UNPARSED"),
    ("a numbered header that agrees", "1. VERDICT: CONDITIONAL\n\n2. Findings.\n\nSENTINEL: CONDITIONAL\n",
     "CONDITIONAL"),
    ("the protocol instruction read back",
     'I must end with "AGNI-VERDICT: <word>", one of APPROVED / CONDITIONAL / REJECTED.\n\n'
     "VERDICT: REJECTED\n\nSENTINEL: REJECTED\n", "REJECTED"),
)
# The design contract has no bare form: a design review's "Approved" under a fixes heading is a
# fix's status, not a verdict (U11 in round 4).
DESIGN_ONLY_CASES = (
    ("a bare word is a fix's status", "### Round-1 fixes\nApproved\n\nFindings.\n\nSENTINEL: CONDITIONAL\n",
     "CONDITIONAL"),
)


def protocol(review, label):
    """A shared case written for one harness: SENTINEL is its protocol label (round 5)."""
    return review.replace("SENTINEL", label).replace("sentinel", label.lower())


class FencesRound3(Base):
    """Round 3: the toggle bypass, in agni_phases.py. FENCE_CASES runs on the design harness too."""

    def test_fence_cases(self):
        for name, review, want in FENCE_CASES + PHASES_ONLY_CASES:
            with self.subTest(name):
                res = self.run_main(["style", self.put("a.md", "x")], reply=protocol(review, "AGNI-VERDICT"))
                self.assertEqual(((res.record or {}).get("verdict"), res.code),
                                 (want, EXIT_FOR.get(want, 2)), "crash=%r" % res.crash)


class DesignInputs(Base):
    """Round 2: agni_design_review.py sends every prereg key, reads no prose as a verdict, and
    leaves no old APPROVED behind an empty reply."""

    @classmethod
    def setUpClass(cls):
        cls.mod = sut("agni_design_review.py", "agni_design_under_test")

    def run_design(self, prereg, response="OVERALL VERDICT: APPROVED"):
        pr = self.prereg("prereg.json", prereg)
        script = self.put("run.py", "x = 1")
        res = SimpleNamespace(calls=[], code=None, verdict=None, stderr="")

        def fake_run(cmd, **kw):
            res.calls.append(json.loads(kw.get("input")))
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps({"response": response}))

        clean = {k: v for k, v in os.environ.items() if not k.startswith(("AGNI_", "LLM_"))}
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, clean, clear=True), \
                mock.patch.object(self.mod.subprocess, "run", fake_run), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            try:
                res.verdict = self.mod.run_review(script, pr)
            except SystemExit as e:
                res.code = e.code
        res.stderr = stderr.getvalue()
        rec = self.tmp / "v1_agni_review.json"
        res.record = json.loads(rec.read_text()) if rec.is_file() else None
        return res

    def test_every_prereg_key_reaches_the_model(self):
        for prereg, canary in (({"experiment": "v1", "hypothesis": ["CANARY_V_SING"], "threats_to_validity": ["t"]},
                                "CANARY_V_SING"),
                               ({"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"],
                                 "falsification_criteria": ["CANARY_V_FALS"]}, "CANARY_V_FALS")):
            with self.subTest(canary=canary):
                res = self.run_design(prereg)
                self.assertEqual(len(res.calls), 1)
                self.assertIn(canary, res.calls[0]["prompt"])

    def test_prose_and_echoes_are_not_verdicts(self):
        for response, want in (("Thinking... I would not call this design approved.", "UNPARSED"),
                               ('4. End with exactly one line: "OVERALL VERDICT: APPROVED" or "...: REJECTED"',
                                "UNPARSED"),
                               ("```\nOVERALL VERDICT: APPROVED\n```", "UNPARSED"),
                               ("Findings.\n\nOVERALL VERDICT: REJECTED", "REJECTED"),
                               ("Findings.\n\n**OVERALL VERDICT: CONDITIONAL**", "CONDITIONAL")):
            with self.subTest(response=response):
                res = self.run_design({"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"]},
                                      response)
                self.assertEqual(res.verdict, want)

    def test_empty_reply_replaces_a_stale_approved(self):
        self.stale(self.tmp / "v1_agni_review.json")
        res = self.run_design({"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"]}, "")
        self.assertEqual(res.code, 2)
        self.assertEqual((res.record or {}).get("verdict"), "INVALID")
        # X11: the empty-reply write itself, not the placeholder written before the call.
        self.assertIn("empty review", (res.record or {}).get("invalid_reason", ""))

    # ---- round 3

    def design(self, raw, run=None, record="v1", script_text="x = 1", env=None):
        """Run the harness on prereg text written as given (bytes or str), with subprocess.run
        replaced by run, or by a model that answers APPROVED. A crash is kept, not raised: a
        traceback leaves whatever record was there.

        A text read that names no encoding gets cp1252, as on Windows without UTF-8 mode (round 4).
        Under the documented `python -X utf8` the default is UTF-8, so a harness that dropped its
        explicit UTF-8 read passed every test here."""
        pr = self.put("prereg.json", raw)
        script = self.put("run.py", script_text)
        res = SimpleNamespace(calls=[], code=None, verdict=None, stderr="", crash=None)

        def approve(cmd, **kw):
            res.calls.append(json.loads(kw.get("input")))
            return SimpleNamespace(returncode=0, stderr="",
                                   stdout=json.dumps({"response": "OVERALL VERDICT: APPROVED"}))

        real_read_text, real_open = Path.read_text, builtins.open

        def platform_read_text(path, encoding=None, errors=None):
            return real_read_text(path, encoding=encoding or "cp1252", errors=errors)

        def platform_open(file, mode="r", *args, **kw):
            if "b" not in mode and not args and kw.get("encoding") is None:
                kw["encoding"] = "cp1252"
            return real_open(file, mode, *args, **kw)

        clean = {k: v for k, v in os.environ.items() if not k.startswith(("AGNI_", "LLM_"))}
        clean.update(env or {})
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, clean, clear=True), \
                mock.patch.object(self.mod.subprocess, "run", run or approve), \
                mock.patch.object(Path, "read_text", platform_read_text), \
                mock.patch.object(builtins, "open", platform_open), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            try:
                res.verdict = self.mod.run_review(script, pr)
            except SystemExit as e:
                res.code = e.code
            except Exception as e:
                res.crash, res.code = e, 1
        res.stderr = stderr.getvalue()
        rec = self.tmp / ("%s_agni_review.json" % record)
        res.record = json.loads(rec.read_text(encoding="utf-8")) if rec.is_file() else None
        return res

    def assertInvalidOverStale(self, res, record_name="v1"):
        self.assertIsNone(res.crash, "a traceback leaves the old record standing: %r" % res.crash)
        self.assertNotIn(res.code, (None, 0), "exit code")
        self.assertEqual((res.record or {}).get("verdict"), "INVALID",
                         "%s_agni_review.json still says %s" % (record_name, (res.record or {}).get("verdict")))
        self.assertTrue((res.record or {}).get("invalid_reason"))
        self.assertIn("NOT a pass", res.stderr)

    def test_fence_cases(self):
        for name, review, want in FENCE_CASES + DESIGN_ONLY_CASES:
            with self.subTest(name):
                res = self.run_design({"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"]},
                                      protocol(review, "OVERALL VERDICT"))
                self.assertEqual(res.verdict, want)

    def test_the_prompt_asks_for_the_protocol_line_last(self):
        # Round 5: the reply's last line decides, so the prompt asks for it last, with nothing after it.
        res = self.run_design({"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"]})
        prompt = res.calls[0]["prompt"]
        self.assertIn("as the very last line, nothing after it", prompt)
        self.assertGreater(prompt.index("very last line"), prompt.index("If CONDITIONAL, state what must change"))

    def test_disagreeing_verdict_lines_are_unparsed(self):
        # X07a
        for review in ("OVERALL VERDICT: APPROVED\n\nFindings.\n\nOVERALL VERDICT: REJECTED\n",
                       "VERDICT: REJECTED\n\nOVERALL VERDICT: CONDITIONAL\n"):
            with self.subTest(review=review):
                res = self.run_design({"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"]},
                                      review)
                self.assertEqual(res.verdict, "UNPARSED")

    def test_a_bad_prereg_writes_invalid_over_the_old_record(self):
        good = '{"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"]'
        for name, raw, record in (
                ("not JSON", good + ', "aim": ', "v1"),
                ("duplicate key", good + ', "hypotheses": ["h2"]}', "v1"),
                ("not an object", '["v1"]', "run"),
                ("not UTF-8", (good + ', "aim": "caf\xe9"}').encode("cp1252"), "v1")):
            with self.subTest(name):
                self.stale(self.tmp / ("%s_agni_review.json" % record))
                res = self.design(raw, record=record)
                self.assertEqual(res.calls, [], "no model call on a bad prereg")
                self.assertInvalidOverStale(res, record)

    def test_a_missing_or_unreadable_prereg_writes_invalid(self):
        script = self.put("run.py", "x = 1")
        for name, prereg in (("missing", self.tmp / "nope.json"), ("a folder", self.tmp)):
            with self.subTest(name):
                # Round 4: staled once before the loop, "a folder" found the INVALID that "missing"
                # wrote, so a harness that wrote nothing for a folder still passed.
                self.stale(self.tmp / "run_agni_review.json")
                stderr = io.StringIO()
                res = SimpleNamespace(code=None, crash=None)
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                    try:
                        self.mod.run_review(script, str(prereg))
                    except SystemExit as e:
                        res.code = e.code
                    except Exception as e:
                        res.crash, res.code = e, 1
                res.stderr = stderr.getvalue()
                rec = self.tmp / "run_agni_review.json"
                res.record = json.loads(rec.read_text(encoding="utf-8")) if rec.is_file() else None
                self.assertInvalidOverStale(res, "run")

    def test_a_script_that_is_not_utf8_writes_invalid(self):
        self.stale(self.tmp / "v1_agni_review.json")
        res = self.design('{"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"]}',
                          script_text="# caf\xe9 CANARY\n".encode("cp1252"))
        self.assertEqual(res.calls, [])
        self.assertInvalidOverStale(res)

    def test_utf8_text_reaches_the_model_as_written(self):
        # Platform encoding read this as cp1252 on Windows: the arrow arrived as three other glyphs.
        res = self.design('{"experiment": "v1", "hypotheses": ["h → CANARY_ARROW_H"], '
                          '"threats_to_validity": ["t"]}'.encode("utf-8"),
                          script_text="# → CANARY_ARROW_S\n".encode("utf-8"))
        self.assertEqual(len(res.calls), 1, "crash=%r" % res.crash)
        # The prereg goes through json.dumps, which writes the arrow as an escape; the script is raw.
        for canary in (json.dumps("→ CANARY_ARROW_H")[1:-1], "→ CANARY_ARROW_S"):
            self.assertIn(canary, res.calls[0]["prompt"])

    def test_curl_or_backend_failure_writes_invalid(self):
        def curl_fails(cmd, **kw):
            return SimpleNamespace(returncode=7, stdout="", stderr="CANARY_CURL: connection refused")

        def not_json(cmd, **kw):
            return SimpleNamespace(returncode=0, stdout="<html>bad gateway</html>", stderr="")

        def not_an_object(cmd, **kw):
            return SimpleNamespace(returncode=0, stdout='["OVERALL VERDICT: APPROVED"]', stderr="")

        def times_out(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, 600)

        def no_curl(cmd, **kw):
            raise FileNotFoundError("curl")

        prereg = '{"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"]}'
        for run in (curl_fails, not_json, not_an_object, times_out, no_curl):
            with self.subTest(run.__name__):
                self.stale(self.tmp / "v1_agni_review.json")
                res = self.design(prereg, run=run)
                self.assertInvalidOverStale(res)
                self.assertNotIn("still running", res.record["invalid_reason"],
                                 "the failure's own write, not the placeholder")
        res = self.design(prereg, run=curl_fails)
        self.assertIn("CANARY_CURL", res.record["invalid_reason"])

    # ---- round 4

    def test_a_prereg_nested_too_deep_writes_invalid(self):
        # json raises RecursionError, not ValueError: a traceback, exit 1, the old APPROVED stood.
        self.stale(self.tmp / "v1_agni_review.json")
        res = self.design('{"experiment": "v1", "hypotheses": ["h"], "falsification": '
                          + "[" * 5000 + "]" * 5000 + ', "threats_to_validity": ["t"]}')
        self.assertEqual(res.calls, [])
        self.assertInvalidOverStale(res)

    def test_a_bad_budget_or_num_ctx_value_writes_invalid_before_any_call(self):
        # int("60k") raised before the placeholder (old APPROVED stood) and int("32k") after it,
        # both as a traceback, exit 1.
        prereg = '{"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"]}'
        for env in ({"AGNI_LOCAL_CHAR_BUDGET": "60k"}, {"LLM_NUM_CTX": "32k"}):
            with self.subTest(env=env):
                self.stale(self.tmp / "v1_agni_review.json")
                res = self.design(prereg, env=env)
                self.assertEqual(res.calls, [])
                self.assertEqual(res.code, 2)
                self.assertInvalidOverStale(res)

    def test_other_prereg_keys_count_against_the_local_budget(self):
        prereg = json.dumps({"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"],
                             "analysis_plan": "CANARY_PLAN " + "y" * 6000})
        full = self.design(prereg, env={"AGNI_LOCAL_CHAR_BUDGET": "1000000"})
        self.assertIn("CANARY_PLAN", full.calls[0]["prompt"])
        n = len(full.calls[0]["prompt"])
        self.assertEqual(len(self.design(prereg, env={"AGNI_LOCAL_CHAR_BUDGET": str(n)}).calls), 1)
        self.stale(self.tmp / "v1_agni_review.json")
        res = self.design(prereg, env={"AGNI_LOCAL_CHAR_BUDGET": str(n - 1)})
        self.assertEqual(res.calls, [], "one char over budget, counting the other keys, must not call")
        self.assertInvalidOverStale(res)

    def test_a_verdict_only_in_the_thinking_is_not_a_pass(self):
        # B1 read `thinking` when `response` was empty. A model that ran out of tokens mid-thought,
        # having drafted the contract line, recorded APPROVED and exited 0.
        prereg = '{"experiment": "v1", "hypotheses": ["h"], "threats_to_validity": ["t"]}'
        for thinking in ("The contract wants a last line like\nVERDICT: APPROVED\nbut wait, the seed is never "
                         "set (M2) and there is no null arm. I should reject this, but first let me check",
                         "Checked M1-M5.\n\nOVERALL VERDICT: CONDITIONAL"):
            with self.subTest(thinking=thinking[:30]):
                def only_thinking(cmd, **kw):
                    return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(
                        {"response": "", "thinking": thinking, "done_reason": "length"}))

                self.stale(self.tmp / "v1_agni_review.json")
                res = self.design(prereg, run=only_thinking)
                self.assertIsNone(res.crash)
                self.assertNotIn(res.verdict, ("APPROVED", "CONDITIONAL"))
                self.assertNotIn((res.record or {}).get("verdict"), ("APPROVED", "CONDITIONAL", None))


class PinnedMutants(Base):
    """Round 3: each test kills a mutant that survived the round-2 suite."""

    def test_unread_bytes_in_a_folder_count_against_the_budget(self):
        # X12. The text file sorts first, so it is read and the folder is not empty; the big one is
        # over 4x the budget, so measured and not read.
        art = self.put("art.md", "the artifact")
        self.put("data/a_keep.txt", "CANARY_KEEP")
        self.put("data/z_big.txt", fill(100000, "CANARY_BIG"))
        res = self.run_main(["results", art, self.tmp / "data"], env={"AGNI_PROMPT_CHAR_BUDGET": "20000"})
        self.assertRefused(res)
        self.assertIn("AGNI_PROMPT_CHAR_BUDGET is 20,000", res.stderr)

    def test_undecodable_bytes_in_a_folder_make_it_not_complete(self):
        # X09b
        art = self.put("art.md", "the artifact")
        self.put("data/a.txt", fill(5000, "x").encode() + b"\xff\xfe\xff" + b"CANARY_DIR_BAD")
        res = self.run_main(["results", art, self.tmp / "data"])
        self.assertDelivered(res, "CANARY_DIR_BAD")
        item = self.item(res, "secondary")
        self.assertEqual(item.get("replacement_chars"), 3)
        self.assertIs(item["complete"], False)
        self.assertIs(self.coverage(res)["input_complete"], False)
        self.assertEqual(res.code, 2)

    def test_no_input_line_says_complete_on_a_budget_refusal(self):
        # X13. Every input, not only the first, in the header and in the refusal.
        a = self.put("a.md", fill(9000, "CANARY_A"))
        b = self.put("b.md", fill(9000, "CANARY_B"))
        c = self.put("c.py", fill(9000, "CANARY_C"))
        res = self.run_main(["paper", a, b, c], env={"AGNI_PROMPT_CHAR_BUDGET": "20000"})
        self.assertRefused(res)
        lines = (res.stdout + res.stderr).splitlines()
        for role in ("primary:", "secondary:", "tertiary:"):
            self.assertTrue(any(role in l for l in lines), role)
        said_complete = [l for l in lines if re.search(r"\bcomplete\b", l) or "Input whole : yes" in l]
        self.assertEqual(said_complete, [])

    def test_a_backend_error_reaches_the_console_with_its_cause(self):
        # X17: what main prints, not only what infer_cli raises.
        fail = SimpleNamespace(returncode=1, stderr="E" * 400, stdout="API Error: CANARY_X17_CAUSE")
        res = self.run_main(["style", self.put("a.md", "x")], real_cli=True, cli_result=fail)
        self.assertEqual(res.code, 2, "crash=%r" % res.crash)
        self.assertEqual(res.record.get("verdict"), "INVALID")
        self.assertIn("CANARY_X17_CAUSE", res.stdout + res.stderr)

    def test_summary_flags_a_clean_pass_on_incomplete_input(self):
        # X03: APPROVED with no CRITICAL or MAJOR finding still is not a pass on incomplete input.
        mod = sut("summarize_style.py", "summarize_under_test")
        outdir = self.tmp / "style"
        outdir.mkdir()
        (outdir / "p1.agni_style.json").write_text(json.dumps(
            {"verdict": "APPROVED", "review": "VERDICT: APPROVED\n\nNo findings.\n",
             "input_coverage": {"inputs": [], "input_complete": False}}), encoding="utf-8")
        stream = io.StringIO()
        with mock.patch.object(mod, "OUT", outdir), mock.patch.object(mod, "PAPERS", ["p1"]), \
                contextlib.redirect_stdout(stream):
            mod.main()
        row = [l for l in stream.getvalue().splitlines() if l.startswith("p1")][0]
        self.assertIn("INPUT NOT COMPLETE, NOT A PASS", row)


class ReadsRefused(Base):
    """1.2.0 (CC, 2026-11-23): what the reviewer could not open is in the record, read from its own stream.

    Every review CC ran that day reported "permission denied" on the trees under review, in prose, while the record
    said input_complete true. These drive main() down to subprocess.run with a fake stream: no live call."""

    REFUSED_READ = "Claude requested permissions to read from /outside/secret.py, but you haven't granted it yet."

    def stream(self, review, before=(), denials=(), **kw):
        return SimpleNamespace(returncode=0, stderr="", stdout=cli_stream(review, before, denials, **kw))

    def review_with(self, before=(), denials=(), review=APPROVED, **kw):
        return self.run_main(["style", self.put("paper.md", "the paper")], real_cli=True,
                             cli_result=self.stream(review, before, denials, **kw))

    def test_refused_reads_reach_the_record_and_others_do_not(self):
        res = self.review_with(before=[
            tool_call("t1", "Read", file_path="/outside/secret.py"),
            tool_answer("t1", self.REFUSED_READ),
            tool_call("t2", "Grep", pattern="seed", path="/other/tree"),
            tool_answer("t2", [{"type": "text", "text": "Permission to use Grep has been denied."}]),
            # Not refusals: a file that says "permission denied" read whole, and a file that is not there.
            tool_call("t3", "Read", file_path="/granted/notes.md"),
            tool_answer("t3", "line 1: the log says permission denied", is_error=False),
            tool_call("t4", "Read", file_path="/granted/gone.md"),
            tool_answer("t4", "File does not exist."),
        ])
        self.assertEqual((res.code, res.record["verdict"]), (0, "APPROVED"), res.stderr[-400:])
        refused = res.record["reads_refused"]
        self.assertEqual([(r["tool"], r["path"]) for r in refused],
                         [("Read", "/outside/secret.py"), ("Grep", "/other/tree")])
        self.assertEqual(refused[0]["reason"], self.REFUSED_READ)
        self.assertEqual(refused[1]["reason"], "Permission to use Grep has been denied.")
        self.assertEqual(refused[0]["seen_in"], ["tool_result"])
        self.assertIn("stream", res.record["reads_refused_from"])
        # input_complete stays about what was given; the list sits beside input_coverage.
        self.assertIs(self.coverage(res)["input_complete"], True)
        keys = list(res.record)
        self.assertEqual(keys.index("reads_refused"), keys.index("input_coverage") + 1)
        self.assertIn("refused 2 read(s)", res.stderr)
        self.assertIn("/outside/secret.py", res.stdout)

    def test_permission_denials_count_alone_and_join_a_tool_result(self):
        res = self.review_with(
            before=[tool_call("t1", "Read", file_path="/outside/a.py"), tool_answer("t1", self.REFUSED_READ)],
            denials=[{"tool_name": "Read", "tool_use_id": "t1", "tool_input": {"file_path": "/outside/a.py"}},
                     {"tool_name": "Glob", "tool_use_id": "t9", "tool_input": {"pattern": "/srv/data/**/*.py"}}])
        refused = res.record["reads_refused"]
        self.assertEqual([(r["tool"], r["path"], r["seen_in"]) for r in refused],
                         [("Read", "/outside/a.py", ["tool_result", "permission_denials"]),
                          ("Glob", "/srv/data/**/*.py", ["permission_denials"])])
        self.assertIn("permission_denials", refused[1]["reason"])

    def test_the_reviewers_prose_neither_adds_nor_hides_one(self):
        said = signed("VERDICT: CONDITIONAL\n\nI could not read /outside/x.py (permission denied).", "CONDITIONAL")
        res = self.review_with(review=said)
        self.assertEqual((res.code, res.record["reads_refused"]), (0, []))
        res = self.review_with(before=[tool_call("t1", "Read", file_path="/outside/secret.py"),
                                       tool_answer("t1", self.REFUSED_READ)])
        self.assertEqual(len(res.record["reads_refused"]), 1, "the review's prose never mentions it")

    def test_operating_system_refusals_count(self):
        for text in ("EACCES: permission denied, open '/srv/closed/x.py'", "Access is denied.",
                     "/srv/x names a path outside the working directories, which the read block does not allow"):
            with self.subTest(text=text):
                res = self.review_with(before=[tool_call("t1", "Read", file_path="/srv/x"), tool_answer("t1", text)])
                self.assertEqual([r["path"] for r in res.record["reads_refused"]], ["/srv/x"])

    def test_a_long_reason_says_it_was_cut(self):
        res = self.review_with(before=[tool_call("t1", "Read", file_path="/x"),
                                       tool_answer("t1", self.REFUSED_READ + " " + "x" * 900)])
        reason = res.record["reads_refused"][0]["reason"]
        self.assertIn("more chars not shown]", reason)
        self.assertTrue(reason.startswith(self.REFUSED_READ))

    def test_refused_reads_change_neither_verdict_nor_exit(self):
        refusal = [tool_call("t1", "Read", file_path="/outside/secret.py"), tool_answer("t1", self.REFUSED_READ)]
        for word in WORDS:
            with self.subTest(word=word):
                res = self.review_with(before=refusal, review=signed("VERDICT: %s" % word, word))
                self.assertEqual((res.code, res.record["verdict"]), (EXIT_FOR[word], word))
                self.assertEqual(len(res.record["reads_refused"]), 1)

    def test_an_unparsed_record_carries_them_too(self):
        res = self.review_with(before=[tool_call("t1", "Read", file_path="/o"), tool_answer("t1", self.REFUSED_READ)],
                               review="no verdict here")
        self.assertEqual((res.code, res.record["verdict"]), (2, "UNPARSED"))
        self.assertEqual(len(res.record["reads_refused"]), 1)

    def test_a_raw_line_separator_in_the_reply_does_not_split_its_line(self):
        res = self.review_with(review=signed("VERDICT: APPROVED\n\nA finding CANARY_LSEP", "APPROVED"))
        self.assertEqual((res.code, res.record["verdict"]), (0, "APPROVED"), res.stderr[-400:])
        self.assertIn(" CANARY_LSEP", res.record["review"])

    def test_a_stream_with_no_result_event_is_not_a_review(self):
        no_result = SimpleNamespace(returncode=0, stderr="", stdout=json.dumps({"type": "system"}) + "\n" + APPROVED)
        res = self.run_main(["style", self.put("paper.md", "x")], real_cli=True, cli_result=no_result)
        self.assertEqual((res.code, res.record["verdict"]), (2, "INVALID"))
        self.assertIn("result events", res.stdout)

    def test_a_result_that_says_it_failed_is_not_a_review(self):
        res = self.review_with(subtype="error_during_execution", is_error=True)
        self.assertEqual((res.code, res.record["verdict"]), (2, "INVALID"))
        self.assertIn("does not say the call succeeded", res.stdout)

    def test_a_success_marked_is_error_is_not_a_review(self):
        # Round 2 (the verifier's X7): the subtype check alone let this through. A CLI API error can come back as
        # subtype "success" with is_error true, its text in "result"; read as a review it would be this text.
        said = "API Error: 400 prompt is too long CANARY_IS_ERROR"
        res = self.review_with(review=said, subtype="success", is_error=True)
        self.assertEqual((res.code, res.record["verdict"]), (2, "INVALID"), res.stderr[-400:])
        self.assertEqual(res.record["review"], "", "the error text was recorded as the review")
        self.assertIn("is_error=True", res.stdout)
        # And a result event that does not say is_error at all (a plant of round 2: a truthiness check let it
        # through). Only is_error false says the call succeeded; a well-formed APPROVED in it is still not a review.
        silent = {"type": "result", "subtype": "success", "result": APPROVED, "permission_denials": []}
        res = self.run_main(["style", self.put("paper.md", "x")], real_cli=True, cli_result=SimpleNamespace(
            returncode=0, stderr="", stdout=json.dumps({"type": "system", "subtype": "init"}) + "\n" +
            json.dumps(silent) + "\n"))
        self.assertEqual((res.code, res.record["verdict"]), (2, "INVALID"), res.stderr[-400:])
        self.assertIn("is_error=None", res.stdout)

    def test_a_failed_call_reports_the_result_events_cause(self):
        fail = SimpleNamespace(returncode=1, stderr="", stdout=cli_stream("API Error: CANARY_STREAM_CAUSE",
                                                                         subtype="error_during_execution",
                                                                         is_error=True))
        res = self.run_main(["style", self.put("paper.md", "x")], real_cli=True, cli_result=fail)
        self.assertEqual(res.code, 2)
        self.assertIn("CANARY_STREAM_CAUSE", res.stdout)

    def test_not_known_is_null_and_says_why(self):
        p = self.put("paper.md", "x")
        res = self.run_main(["style", p])        # a reply with no stream (infer_cli patched)
        self.assertIsNone(res.record["reads_refused"])
        self.assertIn("not known", res.record["reads_refused_from"])
        res = self.run_main(["style", p, "--backend", "http"], local=APPROVED)
        self.assertEqual(res.code, 0, res.stderr[-400:])
        self.assertIsNone(res.record["reads_refused"])
        self.assertIn("http backend", res.record["reads_refused_from"])
        res = self.run_main(["style", p], env={"AGNI_PROMPT_CHAR_BUDGET": "10"})    # refused: no review ran
        self.assertEqual((res.record["verdict"], res.record["reads_refused"]), ("INVALID", None))
        self.assertEqual(res.record["reads_refused_from"], "no review ran")


class OutInsideAGrantedFolder(Base):
    """1.2.0 (CC, 2026-11-23): an --out inside a folder the CLI reviewer can read is refused before any call.

    CC wrote --out inside the folder under review, and the reviewer found its own INVALID placeholder there. Round 2:
    the folder the CLI runs in counts too, links are compared both ways, case is ignored on Windows and macOS, and a
    refused --out gets nothing written at it."""

    def assertRefusedForOut(self, res, folder):
        """assertRefused, but with no record made: nothing is written at a refused --out, not even INVALID
        (test_a_refused_out_gets_nothing_written_there)."""
        total = len(res.prompts) + len(res.local_prompts)
        self.assertEqual(total, 0, "a refused run must make no reviewer call; it made %d" % total)
        self.assertEqual(res.code, 2, "exit code; crash=%r" % res.crash)
        self.assertIsNone(res.record, "no record may be made inside a granted folder")
        self.assertIn("NOT a pass", res.stderr)
        self.assertIn("UNGATED", res.stderr)
        self.assertIn("is inside", res.stderr)
        self.assertIn(str(folder), res.stderr)
        self.assertIn("point --out outside", res.stderr)

    def run_with_out(self, argv, out, **kw):
        self.out = Path(out)
        return self.run_main(argv, **kw)

    def link_folder(self, link, target):
        """A folder link at link pointing to target: a symlink, or a junction on Windows without the symlink
        privilege (a junction needs none)."""
        try:
            os.symlink(target, link, target_is_directory=True)
        except (OSError, NotImplementedError) as e:
            try:
                import _winapi
                _winapi.CreateJunction(str(target), str(link))
            except (ImportError, AttributeError, OSError):
                self.skipTest("cannot make a folder link here: %s" % e)

    def test_inside_the_primarys_folder(self):
        p = self.put("paper.md", "x")
        res = self.run_with_out(["style", p], self.tmp / "rec.json")
        self.assertRefusedForOut(res, self.tmp)

    def test_inside_the_repository_root_granted_automatically(self):
        (self.tmp / "repo" / ".git").mkdir(parents=True)
        p = self.put("repo/papers/p/main.md", "x")
        res = self.run_with_out(["style", p], self.tmp / "repo" / "tools" / "rec.json")
        self.assertRefusedForOut(res, self.tmp / "repo")

    def test_inside_the_secondarys_and_the_tertiarys_folder(self):
        art = self.put("a/art.md", "the artifact")
        self.put("data/d.txt", "data")
        self.put("code/c.py", "code")
        res = self.run_with_out(["results", art, self.tmp / "data"], self.tmp / "data" / "rec.json")
        self.assertRefusedForOut(res, self.tmp / "data")
        res = self.run_with_out(["paper", art, self.tmp / "data", self.tmp / "code"], self.tmp / "code" / "rec.json")
        self.assertRefusedForOut(res, self.tmp / "code")

    def test_inside_an_add_dir(self):
        p = self.put("a/paper.md", "x")
        extra = Path(tempfile.mkdtemp(prefix="agni_nsc_extra_"))
        self.addCleanup(shutil.rmtree, extra, ignore_errors=True)
        res = self.run_with_out(["style", p, "--add-dir", extra], extra / "sub" / "rec.json")
        self.assertRefusedForOut(res, extra)

    def test_an_out_that_is_the_granted_folder_itself(self):
        p = self.put("paper.md", "x")
        self.assertRefusedForOut(self.run_with_out(["style", p], self.tmp), self.tmp)

    def test_a_refused_out_gets_nothing_written_there(self):
        # Round 2 (Lyra's call on Q5): no INVALID goes inside a folder the reviewer can read, not even over an old
        # record, since a reviewer could read it (CC's Q16 incident). The refusal is on stderr, with exit 2, and it
        # says that what is already there is stale.
        p = self.put("paper.md", "x")
        inside = self.tmp / "rec.json"
        for env in (None, {"AGNI_PROMPT_CHAR_BUDGET": "1"}):     # refused for --out alone, and with another reason
            with self.subTest(env=env):
                self.stale(inside)
                before = inside.read_bytes()
                res = self.run_with_out(["style", p], inside, env=env)
                self.assertEqual((res.code, len(res.prompts)), (2, 0), res.stderr[-400:])
                self.assertEqual(inside.read_bytes(), before, "something was written at the refused --out")
                self.assertIn("none written", res.stderr)
                self.assertIn("STALE", res.stderr)
                self.assertIn("NOT a pass", res.stderr)
        inside.unlink()
        res = self.run_with_out(["style", p], inside)
        self.assertEqual((res.code, len(res.prompts)), (2, 0))
        self.assertFalse(inside.exists(), "no file is made inside a folder under review")
        self.assertIn("none written", res.stderr)
        self.assertNotIn("STALE", res.stderr, "nothing was there to be stale")

    def test_an_out_the_guard_could_not_check_gets_nothing_written_there(self):
        p = self.put("paper.md", "x")
        self.stale()
        before = self.out.read_bytes()
        with mock.patch.object(PHASES, "_granted_dirs", side_effect=PermissionError(13, "closed folder")):
            res = self.run_main(["style", p])
        self.assertEqual((res.code, len(res.prompts)), (2, 0), res.stderr[-400:])
        self.assertIn("could not be worked out", res.stderr)
        self.assertEqual(self.out.read_bytes(), before, "written at an --out the guard could not check")
        self.assertIn("STALE", res.stderr)

    def test_an_out_the_guard_could_not_check_for_a_missing_cli_folder_gets_nothing_written_there(self):
        # Round 3 (the re-verifier's N2): when the folder this process runs in is gone (POSIX can delete a process's
        # working directory; Windows cannot), _cli_cwd() raises and the guard cannot run. Nothing is written at the
        # --out it could not check, an old record there is left as it was and called stale, and the exit is 2.
        p = self.put("paper.md", "x")
        gone = FileNotFoundError(2, "No such file or directory")
        for old in (True, False):
            with self.subTest(old_record=old):
                if old:
                    self.stale()
                    before = self.out.read_bytes()
                elif self.out.exists():
                    self.out.unlink()
                with mock.patch.object(PHASES, "_cli_cwd", side_effect=gone):
                    res = self.run_main(["style", p])
                self.assertEqual((res.code, len(res.prompts)), (2, 0), res.stderr[-400:])
                self.assertNotEqual(res.code, 0)
                self.assertIsNone(res.crash)
                self.assertIn("could not be worked out", res.stderr)
                self.assertIn("Run from a folder that exists.", res.stderr)
                self.assertIn("none written", res.stderr)
                if old:
                    self.assertEqual(self.out.read_bytes(), before, "written at an --out the guard could not check")
                    self.assertIn("STALE", res.stderr)
                else:
                    self.assertFalse(self.out.exists(), "a record was made at an --out the guard could not check")

    def test_a_unc_or_device_out_is_refused_on_windows(self):
        # Round 3 (the re-verifier's R3): ntpath gives a \\?\ path and a UNC share each a drive of its own, so
        # commonpath never puts \\?\C:\tree\rec.json or \\localhost\C$\tree\rec.json inside C:\tree, though each names
        # a file there. On Windows such an --out is refused before the guard runs, and is never opened. Tested with
        # path strings: no share is reached.
        unc = (r"\\?\C:\agni_nsc\tree\rec.json", r"\\?\UNC\server\share\rec.json", r"\\server\share\rec.json",
               r"\\localhost\C$\agni_nsc\tree\rec.json", "//server/share/rec.json", r"\\.\C:\agni_nsc\rec.json",
               "\\/server/share/rec.json")
        plain = (r"C:\agni_nsc\tree\rec.json", "C:/agni_nsc/rec.json", r"\agni_nsc\rec.json", "rec.json",
                 r"sub\rec.json", "/srv/agni_nsc/rec.json")
        with mock.patch.object(PHASES.sys, "platform", "win32"):
            for s in unc:
                with self.subTest(win32=s):
                    self.assertTrue(PHASES._unc_out(s))
                    self.assertTrue(PHASES._unc_out(Path(s)) or os.name != "nt", "lost by Path() on Windows")
            for s in plain:
                with self.subTest(win32_plain=s):
                    self.assertFalse(PHASES._unc_out(s))
        with mock.patch.object(PHASES.sys, "platform", "linux"):     # elsewhere //x is an ordinary path
            for s in unc + plain:
                with self.subTest(linux=s):
                    self.assertFalse(PHASES._unc_out(s))
        # Through main(): refused with exit 2, no reviewer call, nothing written, and the guard never runs, so no path
        # is opened. The \\?\ form of a real local folder outside the tree shows that nothing lands there either.
        # --out goes in argv with use_out=False, so the harness does not look for a record at the path either.
        p = self.put("paper.md", "x")
        local = self.records / "via_prefix" / "rec.json"
        local.parent.mkdir()
        for out in ("\\\\?\\" + str(local), r"\\localhost\C$\agni_nsc_nowhere\rec.json",
                    r"\\agni-nsc-no-such-host\share\rec.json"):
            with self.subTest(main=out):
                with mock.patch.object(PHASES.sys, "platform", "win32"), \
                        mock.patch.object(PHASES, "_out_in_granted",
                                          side_effect=AssertionError("the guard ran on a \\\\?\\ or UNC --out")):
                    res = self.run_main(["style", p, "--out", out], use_out=False)
                self.assertEqual((res.code, len(res.prompts)), (2, 0), "crash=%r %s" % (res.crash, res.stderr[-400:]))
                self.assertIn("UNC path", res.stderr)
                self.assertIn("cannot compare it reliably", res.stderr)
                self.assertIn("Give --out as a path on a local drive", res.stderr)
                self.assertIn("none written", res.stderr)
                self.assertIn("it was not looked at", res.stderr)
                self.assertFalse(local.exists(), "a record was written through the \\\\?\\ prefix")
        # Control: the same folder, given plainly, is outside the tree and runs.
        res = self.run_with_out(["style", p], local)
        self.assertEqual((res.code, res.record["verdict"]), (0, "APPROVED"), res.stderr[-400:])

    def test_the_unc_refusal_is_for_the_cli_backend_only(self):
        # Round 4 (the re-verifier's Q1): the http backend grants the reviewer no folder, so its --out is not checked
        # (test_the_http_backend_grants_no_folder_so_its_out_is_not_checked), and the \\?\ and UNC refusal, which
        # exists only because the guard cannot compare such a path, is not applied to it either. Refusing it there
        # would cost a run and protect nothing. On Windows the \\?\ form names the local file; elsewhere a path that
        # starts with exactly two slashes does, and _unc_out sees both once sys.platform says win32.
        # Round 5: the POSIX branch first ran on Linux (MTH) and failed. str(local) starts with a slash already, so
        # "//" + str(local) began with three, and POSIX pathlib reads three or more leading slashes as one: main()'s
        # Path(args.out) was a plain /tmp path, the CLI control was not refused, and the string check below passed
        # all the same. The prefix is now exactly two slashes, and the check reads the path as main() does.
        p = self.put("paper.md", "x")
        local = self.records / "http_unc" / "rec.json"
        local.parent.mkdir()
        out = "\\\\?\\" + str(local) if os.name == "nt" else "//" + str(local).lstrip("/")
        with mock.patch.object(PHASES.sys, "platform", "win32"):
            self.assertTrue(PHASES._unc_out(out), "the --out must be one the CLI backend refuses, or this tests nothing")
            self.assertTrue(PHASES._unc_out(Path(out)), "main() reads --out through Path(), which must keep the prefix")
            res = self.run_main(["style", p, "--backend", "http", "--out", out], use_out=False, local=APPROVED)
        self.assertEqual(res.code, 0, "crash=%r %s" % (res.crash, res.stderr[-400:]))
        self.assertEqual((len(res.local_prompts), len(res.prompts)), (1, 0))
        self.assertNotIn("UNC path", res.stderr)
        self.assertNotIn("cannot compare it reliably", res.stderr)
        self.assertEqual(json.loads(local.read_text(encoding="utf-8"))["verdict"], "APPROVED")
        # Control: the same --out on the CLI backend is refused before any call, and nothing is written there.
        local.unlink()
        with mock.patch.object(PHASES.sys, "platform", "win32"):
            res = self.run_main(["style", p, "--out", out], use_out=False)
        self.assertEqual((res.code, len(res.prompts)), (2, 0), "crash=%r %s" % (res.crash, res.stderr[-400:]))
        self.assertIn("UNC path", res.stderr)
        self.assertFalse(local.exists(), "a record was written at a refused --out")

    def test_through_a_link_into_a_granted_folder(self):
        p = self.put("paper.md", "x")
        link = self.records / "into_tree"
        self.link_folder(link, self.tmp)
        self.assertRefusedForOut(self.run_with_out(["style", p], link / "rec.json"), self.tmp)

    def test_through_a_link_inside_a_granted_folder_that_points_out_of_it(self):
        # Round 2 (the verifier's X4): the record would land outside, but the reviewer could read it through the
        # link. Only the path as given shows that, so a guard that compared resolved paths alone let it through.
        p = self.put("paper.md", "x")
        elsewhere = self.records / "elsewhere"
        elsewhere.mkdir()
        link = self.tmp / "out_link"
        self.link_folder(link, elsewhere)
        res = self.run_with_out(["style", p], link / "rec.json")
        self.assertRefusedForOut(res, self.tmp)
        self.assertFalse((elsewhere / "rec.json").exists(), "a record was written through the link")

    def test_inside_the_folder_the_cli_runs_in(self):
        # Round 2 (the verifier's R1): infer_cli gives subprocess.run no cwd=, so the CLI runs in main()'s working
        # directory, which it can read with no --add-dir. An --out there is refused, given whole or relative.
        p = self.put("paper.md", "x")
        for out in (self.cwd / "rec.json", Path("rec.json"), Path("sub") / "rec.json"):
            with self.subTest(out=str(out)):
                res = self.run_with_out(["style", p], out)
                self.assertRefusedForOut(res, self.cwd)
                self.assertIn("the folder the CLI reviewer runs in", res.stderr)
                self.assertFalse((self.cwd / out).exists())

    def test_the_folder_the_guard_counts_is_the_one_the_cli_gets(self):
        # Ties the guard to the call: should infer_cli ever give the CLI a cwd= of its own, this fails until the
        # guard follows it.
        p = self.put("paper.md", "x")
        counted, real = [], PHASES._cli_cwd

        def spy():
            counted.append(real())
            return counted[-1]

        with mock.patch.object(PHASES, "_cli_cwd", spy):
            res = self.run_main(["style", p], real_cli=True)
        self.assertEqual((res.code, res.record["verdict"]), (0, "APPROVED"), res.stderr[-400:])
        self.assertEqual(counted, res.cli_cwds)
        self.assertEqual(os.path.normcase(counted[0]), os.path.normcase(str(self.cwd)))

    def test_case_is_ignored_on_macos_as_on_windows(self):
        # Round 2 (the verifier's X3 note): APFS and HFS+ ignore case, as NTFS does, but on macOS posixpath.normcase
        # keeps it and realpath keeps the case it is given, so only casefold() makes TREE and Tree one folder there.
        # Simulated with posixpath and paths that do not exist, which realpath leaves as they are. Linux keeps case
        # (two folders): the control that shows the simulated comparison does not fold case by itself.
        import posixpath
        grant, out, cwd = "/agni_nsc_nowhere/Tree", "/agni_nsc_nowhere/TREE/papers/rec.json", "/agni_nsc_elsewhere"
        for platform, want in (("darwin", [grant]), ("linux", [])):
            with self.subTest(platform=platform):
                with mock.patch.object(PHASES.os, "path", posixpath), mock.patch.object(PHASES.sys, "platform", platform):
                    got = PHASES._out_in_granted(out, [grant], cwd=cwd)
                self.assertEqual(got, want)
        # And on this machine, whatever it is: a differently-cased --out into a real granted folder is refused where
        # the platform ignores case.
        if sys.platform in ("darwin", "win32"):
            p = self.put("Tree/paper.md", "x")
            res = self.run_with_out(["style", p], Path(str(self.tmp / "TREE")) / "rec.json")
            self.assertRefusedForOut(res, self.tmp / "Tree")

    def test_outside_every_granted_folder_runs(self):
        p = self.put("paper.md", "x")
        res = self.run_main(["style", p, "--add-dir", self.tmp / "a"])
        self.assertEqual((res.code, res.record["verdict"], len(res.prompts)), (0, "APPROVED", 1))

    def test_a_sibling_whose_name_starts_the_same_is_not_inside(self):
        p = self.put("tree/paper.md", "x")
        (self.tmp / "tree_records").mkdir()
        res = self.run_with_out(["style", p], self.tmp / "tree_records" / "rec.json")
        self.assertEqual((res.code, res.record["verdict"]), (0, "APPROVED"), res.stderr[-400:])

    def test_the_http_backend_grants_no_folder_so_its_out_is_not_checked(self):
        p = self.put("paper.md", "x")
        res = self.run_with_out(["style", p, "--backend", "http"], self.tmp / "rec.json", local=APPROVED)
        self.assertEqual((res.code, res.record["verdict"]), (0, "APPROVED"), res.stderr[-400:])

    def test_the_default_path_beside_the_primary_is_not_refused(self):
        # Not checked on purpose (README, "Not covered"): refusing it would refuse every run without --out.
        p = self.put("paper.md", "x")
        res = self.run_main(["style", p], use_out=False)
        self.assertEqual(res.code, 0, res.stderr[-400:])

    def test_the_style_survey_stages_its_record_outside_the_repository(self):
        mod = sut("run_style_survey.py", "survey_under_test")
        self.put("papers/p1/main.tex", "flight")
        self.put("papers/p1/academic/main.tex", "twin")
        outdir = self.tmp / "papers" / "tools" / "style"     # OUT sits inside the repository, as it does for real
        outdir.mkdir(parents=True)
        seen = {}

        def fake_run(cmd, **kw):
            seen["out"] = Path(cmd[cmd.index("--out") + 1])
            seen["cwd"] = kw.get("cwd") or os.getcwd()      # where agni_phases, and so its CLI reviewer, runs
            seen["out"].write_text(json.dumps({"verdict": "APPROVED", "review": "text", "input_coverage": {
                "inputs": [], "input_complete": True}}), encoding="utf-8")
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        with mock.patch.object(mod, "PR", self.tmp / "papers"), mock.patch.object(mod, "OUT", outdir), \
                mock.patch.object(mod.subprocess, "run", fake_run):
            rec = mod.run_one("p1")
        self.assertFalse(PHASES._out_in_granted(seen["out"], [str(self.tmp / "papers")], cwd=seen["cwd"]),
                         "the survey's --out %s is inside the repository or %s" % (seen["out"], seen["cwd"]))
        self.assertEqual(rec["status"], "OK", rec)
        self.assertTrue((outdir / "p1.agni_style.json").is_file(), "the record is moved to OUT after the run")
        self.assertFalse(seen["out"].parent.exists(), "the staging folder is removed")


if __name__ == "__main__":
    unittest.main()
