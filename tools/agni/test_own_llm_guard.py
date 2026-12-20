#!/usr/bin/env python3
"""test_own_llm_guard.py: agni_phases.py runs only with its own llm.py (1.3.0, Lyra's ruling of 2026-12-20).

Until 1.3.0 agni_phases.py put ~/lab/projects/agni-open first on sys.path. On the lab server that loaded a stale
llm.py: no num_ctx (Ollama cut long prompts with no signal), no SPLITS_THINKING (every pass over Ollama came back
UNPARSED), and a reader for the Claude login. Lyra's ruling: drop that sys.path entry, add a start-up guard that
refuses unless the expected llm.py loaded, and give the guard a plant that must fail. These are the plants.

OFFLINE ONLY. Each case runs agni_phases.py in a new Python process, from copies in a temporary folder, with a
temporary HOME. Nothing reaches a model or the network: every refusal happens at import, before main() reads an
argument, and the passing cases run only --help. A planted llm.py writes a marker when imported; the guard
locates llm.py before importing it, so a refused plant never runs (the marker stays absent).

Run: python3 -I tools/agni/test_own_llm_guard.py   (exit 0 = all pass)
Control: AGNI_PHASES_PATH=<an older agni_phases.py> runs the same plants against that copy (its claude_isolation.py
and llm.py are taken from beside it when there). On agni_phases.py 1.2.0 the plants are not refused and the stale
agni-open llm.py is imported, so the plant tests FAIL there, as they must.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUT_PHASES = Path(os.environ.get("AGNI_PHASES_PATH") or HERE / "agni_phases.py").resolve()
SUT_DIR = SUT_PHASES.parent
REFUSED_EXIT = 2


def sibling(name):
    """A module the SUT needs: beside AGNI_PHASES_PATH when it is there, else beside this file."""
    p = SUT_DIR / name
    return p if p.exists() else HERE / name


# A stale llm.py of the shape found on the lab server: no num_ctx, no SPLITS_THINKING. It is inert: on import it
# only writes a marker file named by PLANT_MARKER, so a test can see that it was imported. It reads nothing.
STALE_LLM = '''"""PLANTED by test_own_llm_guard.py: a stale llm.py. It must never be imported by agni_phases.py."""
import os
_m = os.environ.get("PLANT_MARKER")
if _m:
    with open(_m, "w") as _f:
        _f.write(__file__)
def infer(prompt, **kw):
    raise RuntimeError("planted llm.py was called")
'''


def normalized_sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="agni-own-llm-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.marker = self.tmp / "planted_llm_was_imported"

    def sut_copy(self, llm_bytes=None, folder="sut"):
        """agni_phases.py and claude_isolation.py copied into a fresh folder, with llm.py beside them when
        llm_bytes is given. Returns the copied agni_phases.py."""
        d = self.tmp / folder
        d.mkdir()
        shutil.copy2(SUT_PHASES, d / "agni_phases.py")
        shutil.copy2(sibling("claude_isolation.py"), d / "claude_isolation.py")
        if llm_bytes is not None:
            (d / "llm.py").write_bytes(llm_bytes)
        return d / "agni_phases.py"

    def run_phases(self, script, args=("--help",), pythonpath=None, isolated=True, extra_env=None):
        """Run agni_phases.py as a script. isolated: python -I (no PYTHONPATH, no user site). Returns the
        completed process."""
        env = {"HOME": str(self.home), "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
               "PLANT_MARKER": str(self.marker), "LANG": "C.UTF-8"}
        env.update(extra_env or {})
        if pythonpath:
            env["PYTHONPATH"] = str(pythonpath)
        cmd = [sys.executable] + (["-I"] if isolated else []) + [str(script)] + list(args)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env, cwd=str(self.tmp))

    def assertRefused(self, proc, why):
        self.assertEqual(proc.returncode, REFUSED_EXIT, "not refused (%s): rc=%s\nstdout=%s\nstderr=%s"
                         % (why, proc.returncode, proc.stdout[-800:], proc.stderr[-1500:]))
        self.assertIn("REFUSED", proc.stderr)
        self.assertIn("NOT a pass", proc.stderr)
        self.assertNotIn("Agni Lifecycle Review v", proc.stdout, "main() ran after a refusal")

    def assertRan(self, proc):
        self.assertEqual(proc.returncode, 0, "rc=%s\nstderr=%s" % (proc.returncode, proc.stderr[-1500:]))
        self.assertNotIn("REFUSED", proc.stderr)


class OwnLlmPasses(Base):
    """Positive controls: without these, a guard that refuses everything would pass the plants."""

    def test_own_llm_beside_the_script_runs(self):
        self.assertRan(self.run_phases(SUT_PHASES))

    def test_own_llm_with_crlf_line_ends_runs(self):
        # A Windows checkout may turn LF into CRLF; the pin reads CRLF as LF, so the same text still matches.
        crlf = sibling("llm.py").read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        self.assertRan(self.run_phases(self.sut_copy(crlf)))

    def test_the_pin_matches_the_llm_py_beside_it(self):
        src = SUT_PHASES.read_text(encoding="utf-8")
        m = re.search(r'^EXPECTED_LLM_SHA256 = "([0-9a-f]{64})"$', src, re.M)
        self.assertIsNotNone(m, "agni_phases.py has no EXPECTED_LLM_SHA256 pin")
        self.assertEqual(m.group(1), normalized_sha256(sibling("llm.py")),
                         "llm.py changed without its pin in agni_phases.py")


class Plants(Base):
    """Each plant must make the guard refuse, before main() runs and before anything is written."""

    def test_plant_1_identical_copy_elsewhere_on_sys_path_is_refused(self):
        # The same bytes in another folder: the path check alone must refuse it.
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()
        shutil.copy2(sibling("llm.py"), elsewhere / "llm.py")
        script = self.sut_copy(llm_bytes=None)      # no llm.py beside the script
        proc = self.run_phases(script, pythonpath=elsewhere, isolated=False)
        self.assertRefused(proc, "a byte-identical llm.py from another folder")
        self.assertIn(str((elsewhere / "llm.py").resolve()), proc.stderr)

    def test_plant_2_stale_copy_elsewhere_on_sys_path_is_refused(self):
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "llm.py").write_text(STALE_LLM, encoding="utf-8")
        out = self.tmp / "record.json"
        primary = self.tmp / "paper.md"
        primary.write_text("x\n", encoding="utf-8")
        proc = self.run_phases(self.sut_copy(llm_bytes=None), pythonpath=elsewhere, isolated=False,
                               args=("style", str(primary), "--backend", "http", "--out", str(out)))
        self.assertRefused(proc, "a stale llm.py from another folder")
        self.assertFalse(out.exists(), "a record was written although the guard refused")
        self.assertFalse(self.marker.exists(), "the planted llm.py ran before the guard refused it")

    def test_plant_3_edited_llm_py_in_place_is_refused(self):
        # The right path, the wrong bytes: one comment line appended. The sha256 check must refuse it.
        edited = sibling("llm.py").read_bytes() + b"\n# planted edit by test_own_llm_guard.py\n"
        proc = self.run_phases(self.sut_copy(edited))
        self.assertRefused(proc, "an edited llm.py at the right path")
        self.assertIn("sha256", proc.stderr)

    def test_plant_4_stale_llm_in_place_is_refused(self):
        proc = self.run_phases(self.sut_copy(STALE_LLM.encode("utf-8")))
        self.assertRefused(proc, "a stale llm.py at the right path")
        self.assertFalse(self.marker.exists(), "the planted llm.py ran before the guard refused it")

    def test_plant_marker_is_seen_when_imported(self):
        # Control for the marker assertions above: imported, the planted file does write its marker.
        d = self.tmp / "control"
        d.mkdir()
        (d / "llm.py").write_text(STALE_LLM, encoding="utf-8")
        env = dict(os.environ, PLANT_MARKER=str(self.marker))
        subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]); import llm",
                        str(d)], env=env, check=True, timeout=60)
        self.assertTrue(self.marker.exists())

    def test_plant_5_stale_agni_open_in_home_is_never_imported(self):
        # The old route itself: a stale llm.py at ~/lab/projects/agni-open. With the sys.path line gone it is
        # never imported, and the script's own llm.py passes the guard.
        agni_open = self.home / "lab" / "projects" / "agni-open"
        agni_open.mkdir(parents=True)
        (agni_open / "llm.py").write_text(STALE_LLM, encoding="utf-8")
        proc = self.run_phases(SUT_PHASES)
        self.assertFalse(self.marker.exists(), "agni_phases.py imported ~/lab/projects/agni-open/llm.py")
        self.assertRan(proc)

    def test_plant_7_llm_already_imported_from_elsewhere_is_refused(self):
        # A caller that imported another llm first (in-process, as a wrapper might): sys.modules wins over
        # sys.path, so the guard must check the module that is already loaded. Byte-identical, other folder.
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()
        shutil.copy2(sibling("llm.py"), elsewhere / "llm.py")
        script = self.sut_copy(sibling("llm.py").read_bytes())
        code = ("import sys, runpy; sys.path.insert(0, sys.argv[1]); import llm; "
                "sys.argv = [sys.argv[2], '--help']; runpy.run_path(sys.argv[0], run_name='__main__')")
        env = {"HOME": str(self.home), "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"}
        proc = subprocess.run([sys.executable, "-I", "-c", code, str(elsewhere), str(script)],
                              capture_output=True, text=True, timeout=120, env=env, cwd=str(self.tmp))
        self.assertRefused(proc, "an llm module already imported from another folder")
        self.assertIn(str((elsewhere / "llm.py").resolve()), proc.stderr)

    def test_plant_6_no_switch_turns_the_guard_off(self):
        # Environment a caller might try. The guard reads none of it.
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "llm.py").write_text(STALE_LLM, encoding="utf-8")
        env_tries = ("AGNI_ALLOW_FOREIGN_LLM=1", "AGNI_SKIP_LLM_CHECK=1")
        for kv in env_tries:
            k, v = kv.split("=")
            with self.subTest(env=kv):
                proc = self.run_phases(self.sut_copy(llm_bytes=None, folder="sut_" + k),
                                       pythonpath=elsewhere, isolated=False, extra_env={k: v})
                self.assertRefused(proc, kv)
                self.assertFalse(self.marker.exists(), "the planted llm.py ran under %s" % kv)


if __name__ == "__main__":
    print("testing %s" % SUT_PHASES)
    sys.exit(0 if unittest.main(exit=False, verbosity=2).result.wasSuccessful() else 1)
