#!/usr/bin/env python3
"""llm.py's anthropic backend never reads a Claude login (2026-11-29).

A login is for Claude Code itself, not for scripts. Each test plants a fake login file in a temporary
home, so a regression that read it would be caught by what it opened and what it sent, never by luck.
Nothing here touches the network: requests.post is replaced and only records its calls.

Since 2026-12-20 it also runs every code path (each llm.py backend, and agni_phases.main() over each backend
and the local fallback) in a process of its own with an audit hook, and checks that none opens a login file.

Run: python3 -I tools/agni/test_llm_credentials.py   (exit 0 = all pass)
Control: LLM_PY=<path to an older llm.py> runs the same tests against that copy; on the copy before
this change, tests 1 and 2 fail (it opens the login file, and sends a login token as a Bearer header).
"""
import builtins
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
LLM_PY = os.environ.get("LLM_PY") or os.path.join(HERE, "llm.py")
FAKE_LOGIN = "sk-ant-oat01-FAKE-planted-by-test-not-a-real-token"


def load_llm(home):
    """Import llm.py fresh with HOME pointing at a temporary folder holding a fake login file."""
    os.makedirs(os.path.join(home, ".claude"), exist_ok=True)
    with open(os.path.join(home, ".claude", ".credentials.json"), "w") as f:
        json.dump({"claudeAiOauth": {"accessToken": FAKE_LOGIN}}, f)
    with mock.patch.dict(os.environ, {"HOME": home, "USERPROFILE": home}, clear=False):
        os.environ.pop("AGNI_LLM_API_KEY", None)
        spec = importlib.util.spec_from_file_location("llm_under_test", LLM_PY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class Recorder:
    """Stands in for requests.post and for open(): records, sends nothing."""

    def __init__(self):
        self.posts, self.opened = [], []
        self._open = builtins.open

    def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append({"url": url, "headers": dict(headers or {})})
        r = mock.Mock()
        r.status_code = 200
        r.json.return_value = {"content": [{"type": "text", "text": "ok"}]}
        r.text = ""
        return r

    def open(self, file, *a, **k):
        self.opened.append(os.fspath(file) if isinstance(file, (str, bytes, os.PathLike)) else file)
        return self._open(file, *a, **k)


class TestNoLogin(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp(prefix="agni-llm-test-")
        self.llm = load_llm(self.home)
        self.rec = Recorder()

    def run_anthropic(self, api_key=""):
        with mock.patch.object(self.llm.requests, "post", self.rec.post), \
                mock.patch.object(builtins, "open", self.rec.open), \
                mock.patch.dict(os.environ, {"HOME": self.home}, clear=False):
            return self.llm.infer("hello", backend="anthropic", model="claude-x", api_key=api_key or None)

    def test_1_no_key_never_reads_login(self):
        """No key set: refused, with no request and the planted login file never opened."""
        self.llm.API_KEY = ""
        out = self.run_anthropic()
        login_reads = [p for p in self.rec.opened if isinstance(p, str) and p.endswith(".credentials.json")]
        self.assertEqual(login_reads, [], "opened the Claude login file")
        self.assertEqual(self.rec.posts, [], "sent a request without an API key")
        self.assertIsNone(out)

    def test_2_login_token_as_key_refused(self):
        """A login token passed as the key is refused before any request."""
        out = self.run_anthropic(api_key=FAKE_LOGIN)
        self.assertEqual(self.rec.posts, [], "sent a request with a login token")
        self.assertIsNone(out)

    def test_3_api_key_goes_as_x_api_key(self):
        """A real-looking API key is sent as x-api-key, with no Authorization header, and works."""
        out = self.run_anthropic(api_key="sk-ant-api03-FAKE-test-key")
        self.assertEqual(len(self.rec.posts), 1)
        h = {k.lower(): v for k, v in self.rec.posts[0]["headers"].items()}
        self.assertEqual(h.get("x-api-key"), "sk-ant-api03-FAKE-test-key")
        self.assertNotIn("authorization", h)
        self.assertEqual(out, "ok")

    def test_4_no_login_path_in_module(self):
        """Nothing in the module names the login file or a loader for it."""
        src = open(LLM_PY, encoding="utf-8").read()
        self.assertNotIn(".credentials.json", src)
        self.assertNotIn("claudeAiOauth", src)
        self.assertFalse(hasattr(self.llm, "_load_oauth_token"))


# Every code path, in a process of its own (2026-12-20). An audit hook sees each file the process opens by any
# route (open, io.open, os.open, pathlib) and each folder it lists, so a login read cannot hide behind a helper.
# The process gets a temporary HOME holding a planted fake login; requests.post and subprocess.run are replaced,
# so nothing leaves the machine and no real `claude` runs (the CLI does its own sign-in; this checks that the
# Python around it reads nothing of the login). The runner takes its paths as arguments and runs under -I.
RUNNER = r'''
import importlib.util, json, os, sys
from types import SimpleNamespace
from unittest import mock

agni_dir, llm_py, workdir, report, control = sys.argv[1:6]
home = os.environ["HOME"]
current = ["start"]
hits = []


def _path(a):
    try:
        return os.fsdecode(os.fspath(a))
    except TypeError:
        return None


def hook(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args:
        p = _path(args[0])
        if p is None:
            return
        name = os.path.basename(p.rstrip("/\\"))
        parts = p.replace("\\", "/").split("/")
        if ".credentials" in name or name == ".claude.json" or ".claude" in parts:
            hits.append([current[0], event, p])


sys.addaudithook(hook)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Reply:
    status_code = 200
    text = ""

    def json(self):
        return {"response": "AGNI-VERDICT: APPROVED", "thinking": "",
                "content": [{"type": "text", "text": "AGNI-VERDICT: APPROVED"}],
                "choices": [{"message": {"content": "AGNI-VERDICT: APPROVED"}}]}


def fake_post(*a, **k):
    return Reply()


def fake_run(cmd, **kw):
    events = [{"type": "system", "subtype": "init"},
              {"type": "result", "subtype": "success", "is_error": False,
               "result": "VERDICT: APPROVED\n\nAGNI-VERDICT: APPROVED", "permission_denials": []}]
    return SimpleNamespace(returncode=0, stdout="\n".join(json.dumps(e) for e in events) + "\n", stderr="")


codes = {}
current[0] = "import llm.py"
llm = load("llm_alone", llm_py)
with mock.patch.object(llm.requests, "post", fake_post):
    for backend, key in (("ollama", ""), ("openai", ""), ("openai", "sk-FAKE"), ("anthropic", ""),
                         ("anthropic", "sk-ant-oat01-FAKE"), ("anthropic", "sk-ant-api03-FAKE")):
        for split in (False, True):
            kind = "none" if not key else "login-token" if key.startswith("sk-ant-oat") else "api-key"
            current[0] = "llm.infer %s key=%s split=%s" % (backend, kind, split)
            llm.API_KEY = ""
            out = llm.infer("p", backend=backend, model="m", url="http://127.0.0.1:9", api_key=key or None,
                            split_thinking=split)
            codes[current[0]] = None if out is None else "reply"

current[0] = "import agni_phases.py"
phases = load("agni_phases_under_test", os.path.join(agni_dir, "agni_phases.py"))
primary = os.path.join(workdir, "in", "paper.md")
runs = (("main style --backend cli", ["--backend", "cli"], {}),
        ("main style --backend http (anthropic, no key)", ["--backend", "http"], {"AGNI_LLM_BACKEND": "anthropic"}),
        ("main style --backend http (ollama)", ["--backend", "http"], {"AGNI_LLM_BACKEND": "ollama"}),
        ("main style --backend http (openai)", ["--backend", "http"], {"AGNI_LLM_BACKEND": "openai"}),
        ("main style --backend http --allow-local-fallback (anthropic, no key)",
         ["--backend", "http", "--allow-local-fallback"], {"AGNI_LLM_BACKEND": "anthropic"}))
os.chdir(os.path.join(workdir, "cwd"))
for i, (label, extra, env) in enumerate(runs):
    current[0] = label
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("AGNI_", "LLM_"))}
    clean.update(env)
    argv = ["agni_phases.py", "style", primary] + extra + ["--out", os.path.join(workdir, "out", "r%d.json" % i)]
    with mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(sys, "argv", argv), \
            mock.patch.object(phases.llm.requests, "post", fake_post), \
            mock.patch.object(phases.subprocess, "run", fake_run), \
            mock.patch.object(phases, "CLAUDE_BIN", "claude-under-test"), \
            mock.patch.object(phases.time, "sleep", lambda s: None):
        try:
            codes[label] = phases.main()
        except SystemExit as e:
            codes[label] = e.code

if control == "control":
    current[0] = "control: the runner itself reads the planted login"
    with open(os.path.join(home, ".claude", ".credentials.json")) as f:
        f.read()

current[0] = "report"
with open(report, "w") as f:
    json.dump({"hits": hits, "codes": codes}, f, indent=1)
'''


class TestNoCodePathOpensALogin(unittest.TestCase):
    """No path through llm.py or agni_phases.py opens a login file: every llm.py backend, with and without the
    thinking split, a login token and an API key; and agni_phases.main() over the cli backend, http with each
    llm.py backend, and the local fallback."""

    def run_runner(self, control=False):
        tmp = tempfile.mkdtemp(prefix="agni-login-paths-")
        home, work = os.path.join(tmp, "home"), os.path.join(tmp, "work")
        for d in (os.path.join(home, ".claude"), os.path.join(work, "in"), os.path.join(work, "cwd"),
                  os.path.join(work, "out"), os.path.join(tmp, "runner")):
            os.makedirs(d)
        with open(os.path.join(home, ".claude", ".credentials.json"), "w") as f:
            json.dump({"claudeAiOauth": {"accessToken": FAKE_LOGIN}}, f)
        with open(os.path.join(home, ".claude.json"), "w") as f:
            json.dump({"planted": "by test_llm_credentials.py"}, f)
        with open(os.path.join(work, "in", "paper.md"), "w") as f:
            f.write("A short paper.\n")
        runner = os.path.join(tmp, "runner", "runner.py")
        with open(runner, "w") as f:
            f.write(RUNNER)
        report = os.path.join(tmp, "report.json")
        env = {"HOME": home, "USERPROFILE": home, "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
               "LANG": "C.UTF-8"}
        agni_dir = os.path.dirname(os.path.abspath(os.environ.get("AGNI_PHASES_PATH") or
                                                   os.path.join(HERE, "agni_phases.py")))
        proc = subprocess.run([sys.executable, "-I", runner, agni_dir, LLM_PY, work, report,
                               "control" if control else "-"], capture_output=True, text=True,
                              env=env, timeout=300)
        self.assertEqual(proc.returncode, 0, "runner failed: %s" % proc.stderr[-2000:])
        with open(report) as f:
            return json.load(f)

    def test_no_code_path_opens_a_login_file(self):
        got = self.run_runner()
        self.assertEqual(got["hits"], [], "a code path opened or listed a login file or ~/.claude")
        # Every path ran: the anthropic route with no key or a login token gave nothing, the rest replied.
        refused = sorted(k for k, v in got["codes"].items() if k.startswith("llm.infer") and v is None)
        self.assertEqual(refused, sorted("llm.infer anthropic key=%s split=%s" % (k, s)
                                         for k in ("none", "login-token") for s in (False, True)), got["codes"])
        self.assertEqual(len([k for k in got["codes"] if k.startswith("llm.infer")]), 12, got["codes"])
        self.assertEqual(len([k for k in got["codes"] if k.startswith("main ")]), 5, got["codes"])

    def test_control_the_hook_sees_a_login_read(self):
        """A check that cannot fail is no check: here the runner opens the planted login itself."""
        got = self.run_runner(control=True)
        self.assertTrue(any(h[0].startswith("control") for h in got["hits"]), got["hits"])
        self.assertFalse([h for h in got["hits"] if not h[0].startswith("control")], got["hits"])

    def test_no_module_names_a_login_file(self):
        """No module in tools/agni other than the tests names the login file or a loader for it."""
        for name in sorted(os.listdir(HERE)):
            if name.endswith(".py") and not name.startswith("test_"):
                with self.subTest(module=name):
                    src = open(os.path.join(HERE, name), encoding="utf-8").read()
                    for needle in (".credentials.json", "claudeAiOauth", "_load_oauth_token", "oauth-2025"):
                        self.assertNotIn(needle, src)


if __name__ == "__main__":
    print(f"testing {LLM_PY}")
    sys.exit(0 if unittest.main(exit=False, verbosity=2).result.wasSuccessful() else 1)
