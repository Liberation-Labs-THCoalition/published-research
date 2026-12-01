#!/usr/bin/env python3
"""llm.py's anthropic backend never reads a Claude login (2026-11-29).

A login is for Claude Code itself, not for scripts. Each test plants a fake login file in a temporary
home, so a regression that read it would be caught by what it opened and what it sent, never by luck.
Nothing here touches the network: requests.post is replaced and only records its calls.

Run: python3 -I tools/agni/test_llm_credentials.py   (exit 0 = all pass)
Control: LLM_PY=<path to an older llm.py> runs the same tests against that copy; on the copy before
this change, tests 1 and 2 fail (it opens the login file, and sends a login token as a Bearer header).
"""
import builtins
import importlib.util
import json
import os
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


if __name__ == "__main__":
    print(f"testing {LLM_PY}")
    sys.exit(0 if unittest.main(exit=False, verbosity=2).result.wasSuccessful() else 1)
