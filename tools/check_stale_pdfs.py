#!/usr/bin/env python3
"""check_stale_pdfs.py: refuse a paper edition whose sources changed after its committed PDF was built.

WHY THIS EXISTS. On 2026-11-28 a verifier planted two defects that every gate passed:
  1. a .tex change with the old PDF left beside it. tools/agni/build_integrity_gate.py rebuilds
     the PDF in place and checks the fresh build, so it never looks at the PDF that was committed;
     scripts/build_and_verify.sh compares commit TIMES, which no CI job runs and which a rebase or a
     same-second commit can fool.
  2. an undefined \\ref. latexmk -halt-on-error does not halt on one: the build succeeds and the PDF
     prints "??" where the number should be.

WHAT IT CHECKS, only for what changed since merge-base(--base, --head):
  STALE  An edition is a tracked .tex file with an uncommented \\documentclass (main.tex,
         academic/main.tex, academic_main.tex, paper/main.tex, paper.tex, ...). Its sources are the
         .tex itself, the files it names in \\input, \\include or \\subfile, the .bib files it names in
         \\bibliography or \\addbibresource (resolved against its folder, so an academic edition's
         ../references.bib counts), every .bib in its own folder, and the files it names in
         \\includegraphics. For each edition with a changed source, the commit that last touched its
         PDF (same stem, .pdf) must have, as an ancestor or itself, the commit that last touched any
         of its sources. Ancestry, not time, so a rebase cannot fool it.
  UNRESOLVED  Each changed edition PDF is run through pdftotext; "??" (an undefined \\ref) or a
         bracket holding only question marks, "[?]", "[? ]", "[? ? ]" or "[?, ?]" (an undefined
         \\cite or \\citep), fails it. natbib's bold "?" comes out of pdftotext with a space after
         it: a real pdflatex build of mnemosyne-ablation/main.tex with \\citep{nobody2020} gave
         "[? ]", and \\citep{nobody2020,nobody2021} gave "[? ? ]" (2026-11-28; the first version of
         this check matched only "[?]" and passed both). A "?" in prose never sits alone in brackets.

WHAT IT DOES NOT CHECK.
  - That the PDF was built from the sources as committed. A PDF built before the last edit and
    committed after it passes. Rebuild from a tracked-only `git -c core.autocrlf=false archive`
    (AGENTS.md) and compare text, as scripts/build_and_verify.sh --deep does.
  - Editions with no tracked PDF (reported, not failed), and PDFs that are not an edition's
    (figures).
  - Sources reached through macros, \\graphicspath, or a .bib named only by a .bst/biber config.
  - "??" in a PDF nobody changed on this branch: whole-tree checks belong to build_and_verify.sh.
  - Undefined references rendered some other way (a bold "?" alone, "(?)").
  - The agent_skip paths of tools/check_retracted_figures.py, unless --no-agent-skip (CI).
  - tools/fixtures/, which holds the self-test's two PDFs (one prints "??" on purpose).

USAGE
    python tools/check_stale_pdfs.py --base origin/master [--head REF] [--require-pdftotext]
    python tools/check_stale_pdfs.py --self-test [--require-pdftotext]

Without pdftotext on PATH the UNRESOLVED check is reported as NOT RUN; --require-pdftotext (CI)
makes that exit 2. The self-test also runs this machine's pdftotext on the two fixture PDFs and
requires an undefined \\ref ("??") AND an undefined \\citep ("[? ]") in tools/fixtures/unresolved.pdf
and neither in tools/fixtures/clean.pdf; without pdftotext that part is skipped, or fails under
--require-pdftotext (CI). Exit 0 = clean, 1 = stale or unresolved, 2 = could not run.
"""
import argparse
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from check_retracted_figures import AGENT_SKIP, warn_no_skip  # noqa: E402

# Two real PDFs the self-test reads with this machine's pdftotext (Nexus's read of #93: in CI the
# detector had only ever seen fixed strings, so a poppler that renders natbib's "[? ]" some other way
# would have passed quietly). Built with pdflatex from the .tex beside each. Their folder is never an
# edition: unresolved.pdf prints "??" on purpose.
FIXTURES = os.path.join(HERE, "fixtures")
FIXTURE_DIR = "tools/fixtures/"

COMMENT = re.compile(r"(?<!\\)%.*$", re.M)
DOCCLASS = re.compile(r"\\documentclass\b")
INPUTS = re.compile(r"\\(?:input|include|subfile)\s*\{([^}]+)\}")
BIBS = re.compile(r"\\(?:bibliography|addbibresource)\s*(?:\[[^\]]*\])?\{([^}]+)\}")
GRAPHICS = re.compile(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")
GRAPHIC_EXT = ("", ".pdf", ".png", ".jpg", ".jpeg", ".eps")
UNRESOLVED = re.compile(r"\?\?|\[\s*\?(?:[\s,;]*\?)*\s*\]")
LIGATURES = {"\x1b": "ff", "\x1c": "fi", "\x1d": "fl", "\x1e": "ffi", "\x1f": "ffl"}


def sources_of(tex_path, text, tracked):
    """The tracked files an edition is built from (see the module docstring)."""
    d = posixpath.dirname(tex_path)
    body = COMMENT.sub("", text)
    out = {tex_path}

    def add(rel, exts):
        for ext in exts:
            p = posixpath.normpath(posixpath.join(d, rel.strip() + ext))
            if p in tracked:
                out.add(p)
                return

    for m in INPUTS.finditer(body):
        add(m.group(1), ("", ".tex"))
    for m in BIBS.finditer(body):
        for b in m.group(1).split(","):
            b = b.strip()
            add(b[:-4] if b.endswith(".bib") else b, (".bib",))
    for m in GRAPHICS.finditer(body):
        add(m.group(1), GRAPHIC_EXT)
    for p in tracked:
        if posixpath.dirname(p) == d and p.endswith(".bib"):
            out.add(p)
    return out


def find_editions(tracked, skips, read):
    """(path, text) for each tracked .tex outside the skip list with an uncommented \\documentclass.
    read(paths) returns their texts. The agent_skip paths are dropped BEFORE anything is read, so no
    blob under them is opened (the first version read every .tex and filtered afterwards)."""
    names = sorted(p for p in tracked if p.lower().endswith(".tex") and not p.startswith(FIXTURE_DIR)
                   and not any(rx.search(p) for rx in skips))
    for p, text in zip(names, read(names)):
        if text and DOCCLASS.search(COMMENT.sub("", text)):
            yield p, text


class Git:
    def __init__(self, root=ROOT):
        self.root = root

    def run(self, args, data=None):
        r = subprocess.run(["git", "-C", self.root, "-c", "core.quotepath=off"] + args, input=data,
                           capture_output=True)
        return r.returncode, r.stdout, r.stderr.decode("utf-8", "replace")

    def merge_base(self, a, b):
        rc, out, err = self.run(["merge-base", a, b])
        return out.decode().strip() if rc == 0 else None

    def tracked(self, rev):
        rc, out, _ = self.run(["ls-tree", "-r", "-z", "--name-only", rev])
        return {p.decode("utf-8", "surrogateescape") for p in out.split(b"\0") if p}

    def changed(self, a, b):
        rc, out, _ = self.run(["diff", "--name-only", "-z", "--no-renames", a, b])
        return {p.decode("utf-8", "surrogateescape") for p in out.split(b"\0") if p}

    def editions(self, rev, tracked, skips):
        return find_editions(tracked, skips, lambda ns: [b.decode("utf-8", "replace") for b in self.blobs(rev, ns)])

    def blobs(self, rev, paths):
        """Many blobs through one `git cat-file --batch`; b"" for a missing one."""
        if not paths:
            return []
        rc, out, _ = self.run(["cat-file", "--batch"], "".join("%s:%s\n" % (rev, p) for p in paths).encode("utf-8"))
        res, pos = [], 0
        for _ in paths:
            nl = out.find(b"\n", pos)
            if nl < 0:
                res.append(b"")
                continue
            header, pos = out[pos:nl].split(), nl + 1
            if len(header) < 3 or header[1] != b"blob":
                res.append(b"")
                continue
            size = int(header[2])
            res.append(out[pos:pos + size])
            pos += size + 1
        return res

    def blob(self, rev, path):
        rc, out, _ = self.run(["cat-file", "blob", rev + ":" + path])
        return out if rc == 0 else b""

    def last_commit(self, rev, paths):
        rc, out, _ = self.run(["log", "-1", "--format=%H", rev, "--"] + sorted(paths))
        return out.decode().strip()

    def is_ancestor(self, a, b):
        return self.run(["merge-base", "--is-ancestor", a, b])[0] == 0

    def describe(self, sha):
        rc, out, _ = self.run(["log", "-1", "--format=%h %s", sha])
        return out.decode("utf-8", "replace").strip()


def stale_check(repo, mb, head, skips):
    """Returns (stale, checked, notes, edition_pdfs); stale rows are (tex, pdf, src_commit, pdf_commit, srcs)."""
    tracked = repo.tracked(head)
    changed = repo.changed(mb, head)
    stale, notes, checked, edition_pdfs = [], [], 0, set()
    for tex, text in repo.editions(head, tracked, skips):
        pdf = tex[:-4] + ".pdf"
        edition_pdfs.add(pdf)
        srcs = sources_of(tex, text, tracked)
        touched = sorted(srcs & changed)
        if not touched:
            continue
        checked += 1
        if pdf not in tracked:
            notes.append("NO_PDF  %s: sources changed (%s); no tracked %s, so nothing can be stale"
                         % (tex, ", ".join(touched), pdf))
            continue
        src_c = repo.last_commit(head, srcs)
        pdf_c = repo.last_commit(head, [pdf])
        if not (src_c and pdf_c and repo.is_ancestor(src_c, pdf_c)):
            stale.append((tex, pdf, src_c, pdf_c, touched))
    return stale, checked, notes, edition_pdfs


def unresolved_in(text, limit=5):
    """(count, [context lines]) of "??" and "[?]"-style citations ("[? ]", "[? ? ]") in pdftotext output."""
    for k, v in LIGATURES.items():
        text = text.replace(k, v)
    hits = list(UNRESOLVED.finditer(text))
    ctx = []
    for m in hits[:limit]:
        before = " ".join(text[max(0, m.start() - 160):m.start()].split())[-80:]
        after = " ".join(text[m.end():m.end() + 80].split())[:40]
        ctx.append(before + " " + m.group(0) + " " + after)
    return len(hits), ctx


def pdf_text(data):
    fd, path = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        r = subprocess.run(["pdftotext", "-enc", "UTF-8", path, "-"], capture_output=True)
        if r.returncode != 0:
            return None
        return r.stdout.decode("utf-8", "replace")
    finally:
        os.unlink(path)


class FakeRepo:
    """Self-test stand-in: commits c0 (base) .. cN on one line, plus what changed and who touched what."""

    def __init__(self, files, touched_by, order, changed):
        self.files, self.touched_by, self.order, self._changed = files, touched_by, order, changed
        self.read = []

    def tracked(self, rev):
        return set(self.files)

    def changed(self, a, b):
        return set(self._changed)

    def editions(self, rev, tracked, skips):
        def read(names):
            self.read.extend(names)
            return [self.files[n] for n in names]
        return find_editions(tracked, skips, read)

    def last_commit(self, rev, paths):
        cs = [self.touched_by[p] for p in paths if p in self.touched_by]
        return max(cs, key=self.order.index) if cs else ""

    def is_ancestor(self, a, b):
        return self.order.index(a) <= self.order.index(b)


def self_test(force_blind=False, require_pdftotext=False):
    doc = "\\documentclass{article}\n\\begin{document}\nx\n\\end{document}\n"
    acad = "\\documentclass{article}\n\\begin{document}\n\\input{sec/intro}\n\\bibliography{../references}\n\\end{document}\n"
    order = ["c0", "c1", "c2", "c3", "c4"]

    def run(files, touched, changed, skips=(), seen=None):
        repo = FakeRepo(files, touched, order, changed)
        st, checked, notes, _ = stale_check(repo, "c0", "c4", list(skips))
        if seen is not None:
            seen.extend(repo.read)
        return len(st), notes

    base = {"p/main.tex": doc, "p/main.pdf": "", "p/academic/main.tex": acad, "p/academic/main.pdf": "",
            "p/academic/sec/intro.tex": "", "p/references.bib": ""}
    t0 = {k: "c0" for k in base}
    cases = [
        ("tex changed, PDF left from base", dict(t0, **{"p/main.tex": "c2"}), ["p/main.tex"], 1),
        ("tex changed, PDF rebuilt after", dict(t0, **{"p/main.tex": "c2", "p/main.pdf": "c3"}), ["p/main.tex", "p/main.pdf"], 0),
        ("tex and PDF in one commit", dict(t0, **{"p/main.tex": "c2", "p/main.pdf": "c2"}), ["p/main.tex", "p/main.pdf"], 0),
        ("tex re-edited after the rebuild", dict(t0, **{"p/main.tex": "c4", "p/main.pdf": "c3"}), ["p/main.tex", "p/main.pdf"], 1),
        ("shared ../references.bib changed, academic PDF old, flight rebuilt",
         dict(t0, **{"p/references.bib": "c2", "p/main.pdf": "c3"}), ["p/references.bib", "p/main.pdf"], 1),
        ("\\input file changed, academic PDF old", dict(t0, **{"p/academic/sec/intro.tex": "c2"}), ["p/academic/sec/intro.tex"], 1),
        ("edition untouched on this branch (old PDF is master's business)", dict(t0), [], 0),
        ("only a PDF changed", dict(t0, **{"p/main.pdf": "c2"}), ["p/main.pdf"], 0),
    ]
    fails = 0
    for name, touched, changed, want in cases:
        n, _ = run(base, touched, changed)
        ok = (n == want) != force_blind
        fails += not ok
        print("  %s  %s (stale=%d, want %d)" % ("ok  " if ok else "FAIL", name, n, want))
    nopdf = {k: v for k, v in base.items() if k != "p/main.pdf"}
    n, notes = run(nopdf, dict(t0, **{"p/main.tex": "c2"}), ["p/main.tex"])
    ok = n == 0 and any(x.startswith("NO_PDF") for x in notes)
    fails += not ok
    print("  %s  edition with no tracked PDF is reported, not failed" % ("ok  " if ok else "FAIL"))
    skipfiles = {"user-model-paper/main.tex": doc, "user-model-paper/main.pdf": "", "p/main.tex": doc}
    seen = []
    n, _ = run(skipfiles, {"user-model-paper/main.tex": "c2", "user-model-paper/main.pdf": "c0"},
               ["user-model-paper/main.tex"], AGENT_SKIP, seen)
    ok = n == 0 and "user-model-paper/main.tex" not in seen and "p/main.tex" in seen
    fails += not ok
    print("  %s  agent_skip edition's blob is never read without --no-agent-skip (read: %s)"
          % ("ok  " if ok else "FAIL", ", ".join(seen)))
    commented = {"p/notes.tex": "% \\documentclass{article}\ntext\n", "p/notes.pdf": ""}
    n, _ = run(commented, {"p/notes.tex": "c2", "p/notes.pdf": "c0"}, ["p/notes.tex"])
    ok = n == 0
    fails += not ok
    print("  %s  a commented-out \\documentclass is not an edition" % ("ok  " if ok else "FAIL"))
    srcs = sources_of("p/academic/main.tex", acad + "\\includegraphics[width=0.5\\linewidth]{../fig/a}\n",
                      {"p/academic/main.tex", "p/academic/sec/intro.tex", "p/references.bib", "p/fig/a.pdf"})
    ok = srcs == {"p/academic/main.tex", "p/academic/sec/intro.tex", "p/references.bib", "p/fig/a.pdf"}
    fails += not ok
    print("  %s  sources resolved: %s" % ("ok  " if ok else "FAIL", ", ".join(sorted(srcs))))
    texts = [
        ("undefined \\ref", "as shown in Section ??, the gap", 1),
        ("undefined \\cite", "following [?], we", 1),
        # The next two are pdftotext's output, verbatim, for a real pdflatex build (natbib, numbers)
        # of mnemosyne-ablation/main.tex with the plant line added (2026-11-28).
        ("undefined \\citep, as pdftotext renders it", "Planted citation one [? ] here.", 1),
        ("two undefined keys in one \\citep, as rendered", "Planted citation two [? ? ] here.", 1),
        ("two undefined keys, comma form", "as in [?, ?] and", 1),
        ("two undefined refs on one line", "Tables ?? and ??", 2),
        ("ordinary question marks", "Is it real? Yes? (n = 3)", 0),
        # pdftotext's output, verbatim, for the same build with this prose line instead.
        ("prose question marks from a real build",
         "Planted question: is the effect real? It held in 3 of 3 seeds (is it robust? yes).", 0),
        ("a question mark inside brackets with words", "the label [why? see below] and [n = 3]", 0),
        ("ligature byte next to the text", "the e\x1bect in Figure 3", 0),
    ]
    for name, t, want in texts:
        n, ctx = unresolved_in(t)
        ok = (n == want) != force_blind
        fails += not ok
        print("  %s  %s (found %d, want %d)" % ("ok  " if ok else "FAIL", name, n, want))
    fx_tex, fx_pdf = FIXTURE_DIR + "unresolved.tex", FIXTURE_DIR + "unresolved.pdf"
    repo = FakeRepo({fx_tex: doc, fx_pdf: ""}, {fx_tex: "c2", fx_pdf: "c0"}, order, [fx_tex, fx_pdf])
    st, checked, _, eps = stale_check(repo, "c0", "c4", [])
    ok = (not st and not checked and not eps and fx_tex not in repo.read) != force_blind
    fails += not ok
    print("  %s  tools/fixtures/ is never an edition (stale=%d, editions=%d)" % ("ok  " if ok else "FAIL", len(st), len(eps)))
    fails += fixture_test(force_blind, require_pdftotext)
    print("self-test: %s" % ("PASS" if not fails else "FAIL (%d)" % fails))
    return 1 if fails else 0


def fixture_test(force_blind=False, require_pdftotext=False):
    """Run this machine's pdftotext on the two fixture PDFs: unresolved.pdf must show an undefined \\ref
    ("??") AND an undefined \\citep (a bracket of question marks), clean.pdf neither, while its resolved
    "Section 1" and "[1]" and its prose "?" come through. Returns the number of failures."""
    if not shutil.which("pdftotext"):
        ok = not require_pdftotext
        print("  %s  fixture PDFs NOT READ: pdftotext not found%s"
              % ("ok  " if ok else "FAIL", " (--require-pdftotext)" if require_pdftotext else "; CI requires it"))
        return int(not ok)
    fails = 0
    for name, want_hits, must_show in (("unresolved.pdf", True, ()), ("clean.pdf", False, ("Section 1", "[1]", "real?"))):
        path = os.path.join(FIXTURES, name)
        text = None
        if os.path.exists(path):
            with open(path, "rb") as fh:
                text = pdf_text(fh.read())
        text = text or ""
        for k, v in LIGATURES.items():
            text = text.replace(k, v)
        found = [m.group(0) for m in UNRESOLVED.finditer(text)]
        refs = found.count("??")
        cites = len(found) - refs
        if want_hits:
            good = refs > 0 and cites > 0
        else:
            good = bool(text.strip()) and refs == 0 and cites == 0 and all(s in text for s in must_show)
        ok = good != force_blind
        fails += not ok
        print("  %s  pdftotext on tools/fixtures/%s: %d \"??\", %d citation bracket(s) %r (want %s)"
              % ("ok  " if ok else "FAIL", name, refs, cites, sorted(set(found)),
                 ">0 of each" if want_hits else "0 and 0, with %s shown" % ", ".join(must_show)))
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--base", metavar="REF", help="check merge-base(REF, HEAD)..HEAD (CI)")
    g.add_argument("--self-test", action="store_true", help="run the planted cases")
    ap.add_argument("--self-test-blind", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--head", metavar="REF", default="HEAD", help="the tip to check (default HEAD)")
    ap.add_argument("--require-pdftotext", action="store_true", help="exit 2 if pdftotext is missing (CI)")
    ap.add_argument("--no-agent-skip", action="store_true", help="CI only: also check the agent_skip paths")
    a = ap.parse_args()
    if a.self_test:
        return self_test(force_blind=a.self_test_blind, require_pdftotext=a.require_pdftotext)
    repo = Git()
    mb = repo.merge_base(a.base, a.head)
    if not mb:
        sys.stderr.write("stale-pdfs: no merge-base for %s and %s\n" % (a.base, a.head))
        return 2
    skips = list(AGENT_SKIP)
    if a.no_agent_skip:
        # What this run may read: every tracked .tex under the agent_skip paths (find_editions reads
        # each to look for \documentclass), and then their PDFs if changed.
        warn_no_skip(sum(1 for p in repo.tracked(a.head)
                         if p.lower().endswith(".tex") and any(rx.search(p) for rx in skips)))
        skips = []
    stale, checked, notes, edition_pdfs = stale_check(repo, mb, a.head, skips)
    bad = len(stale)
    for tex, pdf, src_c, pdf_c, touched in stale:
        print("STALE  %s" % pdf)
        print("       sources changed on this branch: %s" % ", ".join(touched))
        print("       last source commit: %s" % (repo.describe(src_c) if src_c else "(none)"))
        print("       last PDF commit:    %s  (does not contain the source commit)"
              % (repo.describe(pdf_c) if pdf_c else "(none)"))
    for n in notes:
        print(n)
    changed = repo.changed(mb, a.head)
    tracked = repo.tracked(a.head)
    pdfs = sorted(p for p in changed & edition_pdfs & tracked if not any(rx.search(p) for rx in skips))
    have = shutil.which("pdftotext")
    unres_note = "%d changed edition PDF(s) scanned for ?? and [?]-style citations" % len(pdfs)
    if pdfs and not have:
        unres_note = "UNRESOLVED check NOT RUN: pdftotext not found (%d PDF(s) unscanned)" % len(pdfs)
        print(unres_note)
        if a.require_pdftotext:
            return 2
    elif pdfs:
        for p in pdfs:
            text = pdf_text(repo.blob(a.head, p))
            if text is None or not text.strip():
                print("UNREADABLE  %s: pdftotext gave no text, so the ?? check cannot pass" % p)
                bad += 1
                continue
            n, ctx = unresolved_in(text)
            if n:
                bad += 1
                print("UNRESOLVED  %s: %d undefined reference(s) or citation(s) (\"??\", \"[?]\" or \"[? ]\"):" % (p, n))
                for c in ctx:
                    print("       ... %s" % c)
    summary = "%d edition(s) with changed sources checked; %s" % (checked, unres_note)
    if bad:
        print("stale-pdfs: FAIL (%d problem(s); %s)" % (bad, summary))
        print("Rebuild from a tracked-only `git -c core.autocrlf=false archive` and commit the PDF after the source (AGENTS.md).")
        return 1
    print("stale-pdfs: ok (%s)" % summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
