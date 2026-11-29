#!/usr/bin/env python3
"""check_line_endings.py: refuse a CR byte in a text file a change adds or modifies.

WHY THIS EXISTS. On 2026-11-28 a verifier committed a text file with CRLF line endings and every
gate in the repo passed it. CR bytes reach this repo by ordinary means: tools/agni/agni_phases.py
writes its review records with Path.write_text, which on Windows turns every newline into CRLF;
a Windows editor, or a git with core.autocrlf, does the same. The repo's rule is that a committed
text file holds 0 CR bytes (a CRLF file hashes differently from its LF twin, and its diffs are
line-ending churn that buries the real change).

WHAT IT CHECKS. Every file the change adds or modifies (git diff --numstat, renames off, deletions
ignored) is read from git itself, not from the worktree: the HEAD blob in --base mode, the index
blob in --staged mode. Any CR byte (0x0D) in that blob fails the check, whether it ends a line
(CRLF) or stands alone. The whole file is checked, not only the added lines, so editing one line
of a CRLF file fails until the file is converted. Files the change does not touch are never read,
so the check cannot fail on what is already on the base branch.

WHAT IT SKIPS.
  - Binary files: git's numstat prints "-" for them.
  - Files with a binary extension (BINARY_EXT below), whatever numstat says. git calls a file
    binary only when a NUL byte sits in its first 8000 bytes, and many of this repo's PDFs have
    none there: convergence-paper/main.pdf shows in numstat as 979 lines added, 938 deleted, and
    holds 1300 CR bytes. Without this list every rebuilt PDF would fail.
  - The agent_skip paths of tools/check_retracted_figures.py, which agents must not open. Only
    --no-agent-skip (CI) checks them, and it says so loudly.
Not covered: a CR byte in a file this list calls binary, and a file whose content git stores
through a filter (none are configured in this repo; there is no .gitattributes).

USAGE
    python tools/check_line_endings.py --staged              # pre-commit: the index
    python tools/check_line_endings.py --base origin/master  # CI: merge-base(REF, HEAD)..HEAD
    python tools/check_line_endings.py --base REF --head REF2 # a branch without checking it out
    python tools/check_line_endings.py --self-test           # planted cases; must print PASS

To fix a file:  python -c "import sys;p=sys.argv[1];d=open(p,'rb').read();open(p,'wb').write(d.replace(b'\\r\\n',b'\\n'))" FILE
then check that no lone CR is left. Exit 0 = clean, 1 = CR found, 2 = could not get a diff.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from check_retracted_figures import AGENT_SKIP, NO_SKIP_WARNING  # noqa: E402

BINARY_EXT = (
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".ico", ".svgz",
    ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".tar", ".whl",
    ".pt", ".pth", ".bin", ".npy", ".npz", ".pkl", ".pickle", ".safetensors", ".h5", ".hdf5",
    ".parquet", ".feather", ".arrow", ".db", ".sqlite",
    ".woff", ".woff2", ".ttf", ".otf", ".mp3", ".wav", ".ogg", ".opus", ".mp4", ".webm",
    ".docx", ".xlsx", ".pptx", ".odt",
)


def git(args, data=None):
    r = subprocess.run(["git", "-C", ROOT] + args, input=data, capture_output=True)
    return r.returncode, r.stdout, r.stderr.decode("utf-8", "replace")


def parse_numstat_z(raw):
    """Yield (path, binary) from `git diff --numstat -z --no-renames` output."""
    for rec in raw.split(b"\0"):
        if not rec:
            continue
        parts = rec.split(b"\t", 2)
        if len(parts) != 3:
            continue
        yield parts[2].decode("utf-8", "surrogateescape"), parts[0] == b"-"


def read_blobs(specs):
    """Read many blobs ('REV:path' or ':path') with one git cat-file --batch. None if missing."""
    if not specs:
        return []
    req = "".join(s + "\n" for s in specs).encode("utf-8", "surrogateescape")
    rc, out, err = git(["cat-file", "--batch"], req)
    blobs, pos = [], 0
    for _ in specs:
        nl = out.index(b"\n", pos)
        header = out[pos:nl].split()
        pos = nl + 1
        if len(header) < 3 or header[1] != b"blob":
            blobs.append(None)
            continue
        size = int(header[2])
        blobs.append(out[pos:pos + size])
        pos += size + 1
    return blobs


def cr_report(data):
    """(number of CR bytes, line number of the first, how many are lone CRs) for one blob."""
    n = data.count(b"\r")
    if not n:
        return 0, 0, 0
    first = data[:data.index(b"\r")].count(b"\n") + 1
    lone = n - data.count(b"\r\n")
    return n, first, lone


def check(records, skips, counter=cr_report):
    """records: (path, numstat_binary, blob bytes or None). Returns (bad, n_checked, skipped dict)."""
    bad, n = [], 0
    skipped = {"binary": 0, "agent_skip": 0}
    for path, numstat_binary, data in records:
        if any(rx.search(path) for rx in skips):
            skipped["agent_skip"] += 1
            continue
        if numstat_binary or path.lower().endswith(BINARY_EXT) or data is None:
            skipped["binary"] += 1
            continue
        n += 1
        count, first, lone = counter(data)
        if count:
            bad.append((path, count, first, lone))
    return bad, n, skipped


def self_test():
    lf = b"line one\nline two\n"
    crlf = b"line one\r\nline two\r\n"
    cases = [
        ("CRLF markdown", [("notes/a.md", False, crlf)], 1),
        ("CRLF agni record (json)", [("p/review/agni_r1.json", False, b'{\r\n  "a": 1\r\n}\r\n')], 1),
        ("one CRLF line in an LF file", [("p/main.tex", False, b"a\nb\r\nc\n")], 1),
        ("lone CR (old Mac ending)", [("s.py", False, b"a\rb\n")], 1),
        ("LF only", [("notes/a.md", False, lf)], 0),
        ("empty file", [("notes/empty.md", False, b"")], 0),
        ("PDF with CR bytes that numstat calls text", [("p/main.pdf", False, b"%PDF-1.5\r\n" + crlf)], 0),
        ("binary per numstat", [("p/data.dat", True, b"\0\r\n")], 0),
        ("deleted or missing blob", [("gone.md", False, None)], 0),
        ("two files, one bad", [("a.md", False, lf), ("b.md", False, crlf)], 1),
    ]
    agent = [("user-model-paper/x.md", False, crlf)]
    fails = 0
    for name, recs, want in cases:
        bad, _, _ = check(recs, list(AGENT_SKIP))
        ok = len(bad) == want
        fails += not ok
        print("  %s  %s (bad=%d, want %d)" % ("ok  " if ok else "FAIL", name, len(bad), want))
    bad, _, sk = check(agent, list(AGENT_SKIP))
    ok = not bad and sk["agent_skip"] == 1
    fails += not ok
    print("  %s  agent_skip path is not read without --no-agent-skip" % ("ok  " if ok else "FAIL"))
    bad, _, _ = check(agent, [])
    ok = len(bad) == 1
    fails += not ok
    print("  %s  agent_skip path IS checked with --no-agent-skip" % ("ok  " if ok else "FAIL"))
    first = cr_report(b"a\nb\nc\r\n")
    ok = first == (1, 3, 0)
    fails += not ok
    print("  %s  first CR reported on the right line %r" % ("ok  " if ok else "FAIL", first))
    parsed = list(parse_numstat_z(b"3\t1\tnotes/a b.md\0-\t-\tp/fig.png\0"))
    ok = parsed == [("notes/a b.md", False), ("p/fig.png", True)]
    fails += not ok
    print("  %s  numstat -z parse %r" % ("ok  " if ok else "FAIL", parsed))
    # The self-test must be able to fail: with a detector that sees nothing, the CR cases must break.
    broken = sum(len(check(recs, [], counter=lambda d: (0, 0, 0))[0]) != want for _, recs, want in cases)
    ok = broken >= 5
    fails += not ok
    print("  %s  a blind detector fails %d of the planted cases" % ("ok  " if ok else "FAIL", broken))
    print("self-test: %s" % ("PASS" if not fails else "FAIL (%d)" % fails))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--staged", action="store_true", help="check the index (pre-commit)")
    g.add_argument("--base", metavar="REF", help="check merge-base(REF, HEAD)..HEAD (CI)")
    g.add_argument("--self-test", action="store_true", help="run the planted cases")
    ap.add_argument("--head", metavar="REF", default="HEAD", help="with --base: the tip to check (default HEAD)")
    ap.add_argument("--no-agent-skip", action="store_true", help="CI only: also check the agent_skip paths")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.staged:
        rc, raw, err = git(["-c", "core.quotepath=off", "diff", "--cached", "--numstat", "-z", "--no-renames",
                            "--diff-filter=ACMRT"])
        prefix = ":"
    else:
        rc, mb, err = git(["merge-base", a.base, a.head])
        if rc != 0:
            sys.stderr.write("line-endings: no merge-base for %s and %s: %s" % (a.base, a.head, err))
            return 2
        rc, raw, err = git(["-c", "core.quotepath=off", "diff", "--numstat", "-z", "--no-renames",
                            "--diff-filter=ACMRT", mb.decode().strip(), a.head])
        prefix = a.head + ":"
    if rc != 0:
        sys.stderr.write("line-endings: git diff failed: " + err)
        return 2
    files = list(parse_numstat_z(raw))
    skips = list(AGENT_SKIP)
    if a.no_agent_skip:
        n = sum(1 for p, _ in files if any(rx.search(p) for rx in skips))
        msg = NO_SKIP_WARNING.format(n=n)
        print(msg, file=sys.stderr)
        print(msg)
        skips = []
    # Filter BEFORE reading: no blob under an agent_skip path is opened (the first version read every
    # changed file and filtered afterwards). Binary-extension files are not read either.
    want = [i for i, (p, b) in enumerate(files)
            if not b and not p.lower().endswith(BINARY_EXT) and not any(rx.search(p) for rx in skips)]
    got = dict(zip(want, read_blobs([prefix + files[i][0] for i in want]))) if want else {}
    bad, n, skipped = check([(p, b, got.get(i)) for i, (p, b) in enumerate(files)], skips)
    note = "%d binary skipped, %d agent_skip path(s) not read" % (skipped["binary"], skipped["agent_skip"])
    if bad:
        print("line-endings: %d changed text file(s) hold CR bytes:" % len(bad))
        for path, count, first, lone in bad:
            print("  %s: %d CR byte(s), first on line %d%s" % (path, count, first,
                                                              ", %d lone CR" % lone if lone else ""))
        print("Convert to LF (see the top of tools/check_line_endings.py) and stage again.")
        print("(%d text file(s) checked; %s)" % (n, note))
        return 1
    print("line-endings: ok (%d changed text file(s) checked, 0 CR bytes; %s)" % (n, note))
    return 0


if __name__ == "__main__":
    sys.exit(main())
