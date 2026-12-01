#!/usr/bin/env python3
"""check_twin_numbers.py: refuse a number changed in one edition of a paper but not in its twin.

WHY THIS EXISTS. On 2026-11-28 a verifier changed a number in ONE edition of a paper and every gate
passed it, including check_retracted_figures.py --twins --twins-strict, which fails only on
MARKER_DESYNC (a retraction marker present in one edition and missing in the other). AGENTS.md
section 2: "A fix applied to one edition is not applied."

WHAT IT CHECKS. Twin pairs are found by check_retracted_figures.twin_pairs (imported, not copied):
<paper>/academic/<file> and <paper>/academic_<file> against <paper>/<file>, for .tex, .md and .html.
For each pair where either edition changed since merge-base(--base, --head), it counts every
numeric token in each edition at the base and at the head. For each token, the GAP is its count in
the flight edition minus its count in the academic one. The pair fails when the change WIDENS a
gap (|gap at head| > |gap at base|), and the report names the token, the gap before and after,
and the first added (or removed) line that carries it. A number changed in one edition only
widens two gaps, the old number's and the new one's.

HOW IT WAS TUNED (calibrated 2026-11-28 on the heads of PRs #69 and #75 to #78; the counts are
in the PR that added this file). The first design compared the tokens on each edition's ADDED
lines (--mode added). Two legitimate patterns tripped it:
  1. REWRAP. The editions wrap paragraphs differently, so one word changed in a long paragraph
     re-adds a whole long line in one edition and one short line in the other, and the added lines
     carry different numbers although no number changed. --mode net (added minus removed, per
     edition) cancels this.
  2. A DESYNC BEING CLOSED. When a PR makes the editions agree where the base had them differ
     (one edition's \\date or version line brought into line with the other's), the two editions'
     diffs differ by construction. Net mode flags it; drift mode, the default, passes it, because
     the gap shrinks.
What each mode cannot see (each is a self-test case, so a change in behaviour shows):
  - two numbers swapped within one edition ("0.31 ... 0.47" becoming "0.47 ... 0.31"). Drift and
    net both miss it: the counts are unchanged and the added tokens net out against the removed
    ones. Only --mode added flags it, because the swapped line's tokens are added in one edition
    only; that mode also trips on every rewrap (pattern 1).
  - a number added to one edition when the other already carried extra copies of it elsewhere.
    Drift misses it (the gap shrinks); net and added flag it, at the cost of patterns 2 and 1.
The "where" column names the first added (or removed) line carrying the token whose text the other
edition does not carry, so a sentence both editions gained is not offered as the cause.

WHAT COUNTS AS A NUMBER. Digits with optional decimal parts (12.3, 0.840, .05, 2026-11-28 gives
2026, 11 and 28), with a minus or plus sign at the start of the line or after a space, "$", "(",
"=", "<", ">", "[", "{", ",", ";", ":", "~", "&" or "|". A sign written as $-$, $+$, \\textminus,
\\text{-}, &minus;, &#8722; or &#x2212; is read as the bare sign first, so $-$0.236, $+$0.236 and
0.236 are three different tokens. (CC's read of #93, 2026-11-28: 77 lines in 11 files write signed
effects as $-$0.236, the first version read all three as 0.236, and a sign flip in one edition of
ethics-pack-injection's own table row passed.) 1,459 and 1{,}459 and 1\\,459 are all 1459. Not
counted, because the editions lay out the same
content differently: TeX comments; the arguments of \\label, \\ref and its kin, \\cite and its kin,
\\url, \\input, \\include, \\includegraphics, \\usepackage, \\documentclass, \\vspace, \\hspace,
\\setlength and other layout commands (LAYOUT_CMDS below); the leading layout arguments of
\\multicolumn, \\multirow, \\resizebox, \\scalebox, \\textcolor, \\href and tabular column specs (their
content IS counted); TeX dimensions (2mm, 0.8\\linewidth); and http(s) URLs.

ACCEPTED DIFFERENCES live in tools/twin_numbers_allow.txt, one per line:
    <academic edition path> | <token> | <reason>
An entry covers that token for the WHOLE pair, in both directions (added or removed, either
edition), with no expiry. So an entry for a common token ("2026", "1", "0.5") also hides every
later one-edition change of that number in that paper. Prefer fixing the editions; prune an entry
once the PR that needed it is merged.

ONE EDITION GONE. When both editions of a pair existed at the merge-base and exactly one is left at
the tip (deleted or renamed), that is itself a desync (CC, 2026-11-28: renaming one edition while
changing a number in the other passed): it is reported as EDITION_GONE and fails. If the pair
really is meant to split, add '<academic path> | EDITION_GONE | <reason>' to the allow file.

NOT COVERED: a number changed in a file that has no twin; words changed in one edition (only
numbers are compared); a pair where an edition is new on the branch, or both editions were deleted
together (reported as NOT_COMPARED, exit 0); and the agent_skip paths of check_retracted_figures.py
unless --no-agent-skip (CI).

USAGE
    python tools/check_twin_numbers.py --base origin/master [--head REF] [--mode net|added]
    python tools/check_twin_numbers.py --self-test
Exit 0 = every changed pair agrees, 1 = a pair disagrees or lost one edition, 2 = could not run.
"""
import argparse
import difflib
import os
import re
import subprocess
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from check_retracted_figures import AGENT_SKIP, TEXT_EXT, twin_pairs, warn_no_skip  # noqa: E402

ALLOW_FILE = os.path.join(HERE, "twin_numbers_allow.txt")

# Commands whose every argument is layout or a key, never prose.
LAYOUT_CMDS = (
    "label", "ref", "eqref", "autoref", "Autoref", "cref", "Cref", "pageref", "nameref", "hyperref",
    "cite", "citep", "citet", "citealp", "citealt", "citeauthor", "citeyear", "parencite", "textcite",
    "autocite", "nocite", "url", "input", "include", "subfile", "bibliography", "bibliographystyle",
    "addbibresource", "includegraphics", "graphicspath", "usepackage", "RequirePackage", "documentclass",
    "hypersetup", "definecolor", "colorlet", "setcounter", "addtocounter", "setlength", "addtolength",
    "vspace", "hspace", "vskip", "hskip", "fontsize", "linespread", "cmidrule", "cline", "rule",
    "geometry", "setcitestyle", "captionsetup", "titlespacing", "enlargethispage", "raisebox",
)
# How many mandatory {...} arguments a LAYOUT_CMDS command takes, where it is not 1. \vskip and
# \hskip take a bare dimension (DIMEN below), and \raisebox's last argument is content.
LAYOUT_ARITY = {"setlength": 2, "addtolength": 2, "setcounter": 2, "addtocounter": 2, "colorlet": 2,
                "fontsize": 2, "rule": 2, "definecolor": 3, "titlespacing": 4, "vskip": 0, "hskip": 0}
# Commands whose first N arguments are layout and whose later arguments are content.
LEAD_ARGS = {"multicolumn": 2, "multirow": 2, "resizebox": 2, "scalebox": 1, "textcolor": 1,
             "colorbox": 1, "href": 1, "makebox": 0, "parbox": 1, "rotatebox": 1, "adjustbox": 1}
TABULAR = re.compile(r"\\begin\{(?:tabular\*?|tabularx|tabulary|longtable|array|xltabular)\}")
CMD = re.compile(r"\\([A-Za-z]+)\*?")
COMMENT = re.compile(r"(?<!\\)%.*$")
DIMEN = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)(?:pt|mm|cm|in|em|ex|bp|pc|sp|mu)(?![A-Za-z])"
                   r"|-?(?:\d+(?:\.\d+)?|\.\d+)?\s*\\(?:text|line|column|paper)(?:width|height)\b")
URL = re.compile(r"https?://\S+")
NUM = re.compile(r"(?:(?:^|(?<=[\s$(=<>\[{,;:~&|]))[-+])?(?:\d+(?:\.\d+)*|(?<![\w.])\.\d+)")
THOUSANDS = re.compile(r"(\d),(?=\d{3}(?!\d))")
# Sign forms rewritten to a bare "-" or "+" before NUM reads a line (with the spaces after them, as
# TeX drops the space after \textminus): see WHAT COUNTS AS A NUMBER.
SIGNS = re.compile(r"(?:\$-\$|\$\+\$|\\textminus(?![A-Za-z])(?:\{\})?|\\text\{-\}|&minus;|&#8722;|&#x2212;)[ \t]*",
                   re.I)
EDITION_GONE = "EDITION_GONE"


def signs(line):
    """Each sign form in SIGNS as the bare sign: "$-$0.236" -> "-0.236", "$+$0.074" -> "+0.074"."""
    return SIGNS.sub(lambda m: "+" if "+" in m.group(0) else "-", line)


_CLOSE = {"{": "}", "[": "]", "(": ")"}


def _skip_group(s, i, openers="{[", space=True):
    """Index just past one TeX group ({...} or [...], balanced; (...) only if openers has "(") that
    starts at s[i], after spaces when space is True. Returns i itself when no such group starts there."""
    j = i
    while space and j < len(s) and s[j] in " \t":
        j += 1
    if j >= len(s) or s[j] not in openers:
        return i
    open_, close, depth = s[j], _CLOSE[s[j]], 0
    while j < len(s):
        if s[j] == "\\":
            j += 2                               # an escaped character never opens or closes
            continue
        if s[j] == open_:
            depth += 1
        elif s[j] == close:
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return len(s)


def _layout_end(s, j, name):
    """Index just past a LAYOUT_CMDS command's OWN arguments, which start at s[j]: its mandatory
    {...} arguments (LAYOUT_ARITY, default 1), each with the [...] options before it (and, for
    \\cmidrule, its (lr) trim). Nothing after them is taken, so in "\\ref{x} (AUROC 0.84)" and
    "\\cite{a} [12 runs]" the bracketed text is still counted."""
    openers = "[(" if name == "cmidrule" else "["
    for _ in range(LAYOUT_ARITY.get(name, 1)):
        while True:
            k = _skip_group(s, j, openers)
            if k == j:
                break
            j = k
        k = _skip_group(s, j, "{")
        if k == j:
            break
        j = k
    return j


def strip_tex(line):
    """Drop the parts of one TeX line that are layout or keys (see the module docstring)."""
    line = COMMENT.sub("", line)
    out, i = [], 0
    while i < len(line):
        m = TABULAR.match(line, i)
        if m:
            j = _skip_group(line, m.end())     # optional [pos] or {width}
            if line[m.end():j].lstrip().startswith("["):
                j = _skip_group(line, j)
            if "tabular*" in m.group(0) or "tabularx" in m.group(0) or "xltabular" in m.group(0):
                j = _skip_group(line, j)       # the width, then the column spec
            out.append(" ")
            i = j
            continue
        m = CMD.match(line, i)
        if not m:
            out.append(line[i])
            i += 1
            continue
        name = m.group(1)
        j = m.end()
        if name in LAYOUT_CMDS:
            out.append(" ")
            i = _layout_end(line, j, name)
            continue
        if name in LEAD_ARGS:
            for _ in range(LEAD_ARGS[name]):
                while True:                      # optional [..] arguments do not count
                    k = _skip_group(line, j, "[")
                    if k == j:
                        break
                    j = k
                j = _skip_group(line, j, "{")
            out.append(" ")
            i = j
            continue
        if name == "renewcommand" and line.startswith("{\\arraystretch}", j):
            i = _skip_group(line, _skip_group(line, j))
            continue
        out.append(line[i:j])
        i = j
    return "".join(out)


def tokens(line, tex=True):
    line = signs(line)
    if tex:
        line = strip_tex(line)
        line = line.replace("{,}", ",").replace("\\,", "").replace("\\!", "")
    line = URL.sub(" ", line).replace("\u2212", "-")
    line = DIMEN.sub(" ", line)
    line = THOUSANDS.sub(r"\1", THOUSANDS.sub(r"\1", line))
    return NUM.findall(line)


def diff_sides(diff_text, tex=True, tok=tokens):
    """Counter of tokens on '+' and on '-' lines of a unified diff, with each token's first new line."""
    plus, minus, where = Counter(), Counter(), {}
    new_ln = old_ln = 0
    in_hunk = False
    for raw in diff_text.splitlines():
        if raw.startswith("@@"):
            m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)", raw)
            old_ln, new_ln = int(m.group(1)), int(m.group(2))
            in_hunk = True
            continue
        if not in_hunk or raw.startswith("\\"):
            continue
        if raw.startswith("+"):
            ts = tok(raw[1:], tex)
            plus.update(ts)
            for t in dict.fromkeys(ts):
                where.setdefault(("+", t), []).append((new_ln, _norm(raw[1:])))
            new_ln += 1
        elif raw.startswith("-"):
            ts = tok(raw[1:], tex)
            minus.update(ts)
            for t in dict.fromkeys(ts):
                where.setdefault(("-", t), []).append((old_ln, _norm(raw[1:])))
            old_ln += 1
        else:
            in_hunk = not raw.startswith("diff ")
            new_ln += 1
            old_ln += 1
    return plus, minus, where


def counts(text, tex=True, tok=tokens):
    c = Counter()
    for line in text.splitlines():
        c.update(tok(line, tex))
    return c


def _norm(line):
    return " ".join(line.split())


def _lines(text):
    return {_norm(x) for x in text.splitlines()}


def _at(w, sign, t, path, other=frozenset()):
    """Where token t was added (sign '+') or removed ('-'): the first such line whose text the other
    edition does not carry (other: its normalised lines on the same side), else the first such line."""
    hits = w.get((sign, t))
    if not hits:
        return None
    ln = next((n for n, text in hits if text not in other), hits[0][0])
    return ("%s:%d" % (path, ln)) if sign == "+" else ("%s, base line %d" % (path, ln))


def compare(f_old, f_new, a_old, a_new, tex=True, mode="drift", allowed=(), tok=tokens,
            names=("flight", "academic")):
    """[] if the two editions' numeric changes agree, else rows (token, what, where).

    drift (default): for each token, gap = count in flight - count in academic, over the whole
        file. Fail when the change WIDENS a gap (|gap at head| > |gap at base|). A change that
        brings the editions closer passes; a gap the base already had never fails.
    net: each edition's tokens on added lines minus those on removed lines must match.
    added: the tokens on added lines must match (the literal first design; rewraps trip it)."""
    fn, an = names
    fp, fm, fw = diff_sides(udiff(f_old, f_new), tex, tok)
    ap_, am, aw = diff_sides(udiff(a_old, a_new), tex, tok)
    rows = []
    l_fb, l_fh, l_ab, l_ah = (_lines(t) for t in (f_old, f_new, a_old, a_new))
    if mode == "drift":
        fb, fh, ab, ah = (counts(t, tex, tok) for t in (f_old, f_new, a_old, a_new))
        for t in sorted(set(fb) | set(fh) | set(ab) | set(ah)):
            gb, gh = fb[t] - ab[t], fh[t] - ah[t]
            if t in allowed or abs(gh) <= abs(gb):
                continue
            if gh > gb:   # flight gained on academic: flight added it, or academic removed it
                where = _at(fw, "+", t, fn, l_ah) or _at(aw, "-", t, an, l_fb)
            else:
                where = _at(aw, "+", t, an, l_fh) or _at(fw, "-", t, fn, l_ab)
            more = "flight" if gh > 0 else "academic"
            rows.append((t, "%s now has %d more (gap %+d -> %+d)" % (more, abs(gh), gb, gh), where or "?"))
        return rows
    if mode == "net":
        fp, fm = fp - fm, fm - fp
        ap_, am = ap_ - am, am - ap_
    else:
        fm, am = Counter(), Counter()
    for side, a, b, edition, w, path, other in (
            ("added", fp, ap_, "flight", fw, fn, l_ah), ("added", ap_, fp, "academic", aw, an, l_fh),
            ("removed", fm, am, "flight", fw, fn, l_ab), ("removed", am, fm, "academic", aw, an, l_fb)):
        for t, n in sorted((a - b).items()):
            if t in allowed:
                continue
            where = _at(w, "+" if side == "added" else "-", t, path, other) or "?"
            rows.append((t, "%s only in %s x%d" % (side, edition, n), where))
    return rows


def pair_state(flight, acad, head_set, base_set, allowed=()):
    """What to do with a changed pair: "compare" (both editions at the merge-base and at the tip);
    "gone" (both at the merge-base, exactly one left at the tip: a desync, exit 1); "gone-allowed"
    (the same, with an EDITION_GONE allow-list entry); else "new" (an edition added on this branch,
    or both deleted together: NOT_COMPARED, exit 0)."""
    at_base = (flight in base_set) + (acad in base_set)
    at_head = (flight in head_set) + (acad in head_set)
    if at_base == 2 and at_head == 2:
        return "compare"
    if at_base == 2 and at_head == 1:
        return "gone-allowed" if EDITION_GONE in allowed else "gone"
    return "new"


def load_allow(path):
    allow = {}
    if not os.path.exists(path):
        return allow
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 3 or not all(parts[:3]):
                sys.stderr.write("twin-numbers: %s:%d: want '<academic path> | <token> | <reason>'\n" % (path, n))
                return None
            allow.setdefault(parts[0], set()).add(parts[1])
    return allow


def git(args):
    r = subprocess.run(["git", "-C", ROOT, "-c", "core.quotepath=off"] + args, capture_output=True)
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


def udiff(old, new):
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "a", "b", n=0))


def self_test(blind=False):
    tok = (lambda line, tex=True: []) if blind else tokens
    para = "We found AUROC 0.84 at layer 35 across 12 runs, and the effect held in 9 of 12 seeds.\n"
    wrapped = "We found AUROC 0.84 at layer 35 across 12 runs,\nand the effect held in 9 of 12 seeds.\n"
    p2 = para.replace("0.84", "0.85")
    old_v, new_v = "Version 1.0 (May 2026)\n", "Version 1.1 (November 2026)\n"
    row = "Aristotelian Virtue Ethics & 0.572 & 0.646 & $+$0.074 & $-$0.236 \\\\\n"
    row_m2p, row_p2m = row.replace("$-$0.236", "$+$0.236"), row.replace("$+$0.074", "$-$0.074")
    # (name, flight old, flight new, academic old, academic new, want a failure in drift mode)
    cases = [
        ("number changed in flight only", para, p2, para, para, 1),
        ("same number change in both", para, p2, wrapped, wrapped.replace("0.84", "0.85"), 0),
        ("one word changed, editions wrapped differently", para, para.replace("held", "persisted"),
         wrapped, wrapped.replace("held", "persisted"), 0),
        ("sign flipped in academic only", "rho $0.872$ at L35\n", "rho $0.872$ at L35\n",
         "rho $0.872$ at L35\n", "rho $-0.872$ at L35\n", 1),
        ("sentence with a number deleted in academic only", para + "n = 300.\n", para + "n = 300.\n",
         para + "n = 300.\n", para, 1),
        ("1,459 vs 1{,}459", "a\n", "of 1,459 messages\n", "a\n", "of 1{,}459 messages\n", 0),
        ("thin-space thousands", "a\n", "of 1,459 messages\n", "a\n", "of 1\\,459 messages\n", 0),
        ("labels, refs, cites and widths differ", "a\n", "\\label{sec:3} see \\ref{fig:2} \\cite{x2024} "
         "\\includegraphics[width=0.8\\textwidth]{f1} \\vspace{2mm} 0.84\n",
         "a\n", "\\label{sec:three} see \\cref{fig:9} \\citep{y2025} \\includegraphics[width=0.95\\linewidth]{f2} 0.84\n", 0),
        ("number only in a comment of one edition", "a\n", "x 0.84 % was 0.91\n", "a\n", "x 0.84\n", 0),
        ("multicolumn span differs, content counted", "a\n", "\\multicolumn{3}{c}{AUROC 0.84} \\\\\n",
         "a\n", "\\multicolumn{2}{l}{AUROC 0.84} \\\\\n", 0),
        ("multicolumn content differs", "a\n", "\\multicolumn{3}{c}{AUROC 0.84} \\\\\n",
         "a\n", "\\multicolumn{3}{c}{AUROC 0.85} \\\\\n", 1),
        ("tabular column spec differs", "a\n", "\\begin{tabular}{lp{3cm}r}\n", "a\n", "\\begin{tabular}{@{}lrr@{}}\n", 0),
        ("a dimension is not a number of the paper", "a\n", "\\\\[2pt] x\n", "a\n", "\\\\ x\n", 0),
        ("'3 in 10 runs' is a number, not a length", "a\n", "3 in 10 runs\n", "a\n", "10 runs\n", 1),
        ("flight catches up with academic (a desync closed)", old_v, new_v, new_v, new_v, 0),
        ("one edition gains a number the other already lacked", "x\n", "x 0.5\n", "x\n", "x\n", 1),
        # The first version swallowed a "(...)" or "[...]" after a layout command's argument.
        ("number in a parenthesis after \\ref changed in flight only", "see Table~\\ref{tab:x} (AUROC 0.84)\n",
         "see Table~\\ref{tab:x} (AUROC 0.85)\n", "see Table~\\ref{tab:x} (AUROC 0.84)\n",
         "see Table~\\ref{tab:x} (AUROC 0.84)\n", 1),
        ("number in brackets after \\cite changed in academic only", "as in \\cite{a} [12 runs]\n",
         "as in \\cite{a} [12 runs]\n", "as in \\cite{a} [12 runs]\n", "as in \\cite{a} [14 runs]\n", 1),
        # Signs as the corpus writes them (CC's read of #93). The row is ethics-pack-injection's own,
        # verbatim: academic/main.tex:108 and main.tex:98 at e0f7eed.
        ("real row: $-$0.236 -> $+$0.236 in academic only (CC's plant)", row, row, row, row_m2p, 1),
        ("real row: $+$0.074 -> $-$0.074 in academic only", row, row, row, row_p2m, 1),
        ("real row: $+$0.074 -> $-$0.074 in flight only", row, row_p2m, row, row, 1),
        ("real row: $-$0.236 -> $+$0.236 in flight only", row, row_m2p, row, row, 1),
        ("real row: the same flip in both editions (control)", row, row_p2m, row, row_p2m, 0),
        ("real row: 0.236 -> 0.263 in academic only (CC's control)", row, row, row,
         row.replace("0.236", "0.263"), 1),
        ("~-0.872 in academic only", "rho~0.872 at L43\n", "rho~0.872 at L43\n", "rho~0.872 at L43\n",
         "rho~-0.872 at L43\n", 1),
        ("\\textminus in academic only", "rho 0.872 at L43\n", "rho 0.872 at L43\n", "rho 0.872 at L43\n",
         "rho \\textminus 0.872 at L43\n", 1),
        ("&minus; in one edition of a Markdown pair", "d = 0.31\n", "d = 0.31\n", "d = 0.31\n",
         "d = &minus;0.31\n", 1, False),
    ]
    # Layout commands drop their own arguments and nothing after them.
    tok_cases = [
        ("see Table~\\ref{tab:x} (AUROC 0.84)", ["0.84"]),
        ("\\ref{x}(AUROC 0.84)", ["0.84"]),
        ("as in \\cite{a} [12 runs]", ["12"]),
        ("\\cite[p.~3]{x} 0.84", ["0.84"]),
        ("\\cmidrule(lr){2-3} 0.84", ["0.84"]),
        ("\\setlength{\\tabcolsep}{4pt} 0.84", ["0.84"]),
        ("\\vspace{2mm}{\\bf 0.84}", ["0.84"]),
        ("\\label {sec:3} 0.84", ["0.84"]),
        # Sign forms: each is read as the bare sign, and + is kept as - is.
        ("& $+$0.074 & $-$0.236 & 0.236", ["+0.074", "-0.236", "0.236"]),
        ("$-$ 0.2 and $-$\\,0.3", ["-0.2", "-0.3"]),
        ("rho~-0.872", ["-0.872"]),
        ("\\textminus 0.872 and \\textminus{}0.5", ["-0.872", "-0.5"]),
        ("$\\text{-}0.872$", ["-0.872"]),
        ("&minus;0.31 &#8722;0.872 &#X2212;0.5", ["-0.31", "-0.872", "-0.5"]),
        ("&-0.2 & |+3|", ["-0.2", "+3"]),
        ("2026-11-28, 24--37, 1.2e-05", ["2026", "11", "28", "24", "37", "1.2", "05"]),
    ]
    fails = 0
    for case in cases:
        name, fo, fn_, ao, an_, want = case[:6]
        rows = compare(fo, fn_, ao, an_, tex=case[6] if len(case) > 6 else True, tok=tok)
        ok = (len(rows) > 0) == bool(want)
        fails += not ok
        print("  %s  %s (%d differing token(s))" % ("ok  " if ok else "FAIL", name, len(rows)))
    ok = compare(para, p2, para, para, allowed={"0.84", "0.85"}, tok=tok) == []
    fails += not ok
    print("  %s  an allow-listed token is tolerated" % ("ok  " if ok else "FAIL"))
    rows = compare(para, para.replace("held", "persisted"), wrapped, wrapped.replace("held", "persisted"),
                   mode="added", tok=tok)
    ok = len(rows) > 0
    fails += not ok
    print("  %s  --mode added flags the rewrap case (why it is not the default; %d token(s))" % ("ok  " if ok else "FAIL", len(rows)))
    rows = compare(old_v, new_v, new_v, new_v, mode="net", tok=tok)
    ok = len(rows) > 0
    fails += not ok
    print("  %s  --mode net flags a closed desync (why drift is the default; %d token(s))" % ("ok  " if ok else "FAIL", len(rows)))
    for line, want in tok_cases:
        got = tok(line)
        ok = got == want
        fails += not ok
        print("  %s  tokens(%r) = %r" % ("ok  " if ok else "FAIL", line, got))
    # Documented limits: these assert what each mode MISSES, so the docstring stays true.
    swap_o, swap_n = "AUROC 0.31 at L35 and 0.47 at L43\n", "AUROC 0.47 at L35 and 0.31 at L43\n"
    got = {m: len(compare(swap_o, swap_n, swap_o, swap_o, mode=m, tok=tok)) for m in ("drift", "net", "added")}
    ok = got["drift"] == 0 and got["net"] == 0 and got["added"] > 0
    fails += not ok
    print("  %s  LIMIT: a swap within one edition passes drift and net; only added flags it %r"
          % ("ok  " if ok else "FAIL", got))
    mo, mn, ma = "x\n", "x\nand 0.5\n", "0.5 here\n0.5 there\n"
    got = {m: len(compare(mo, mn, ma, ma, mode=m, tok=tok)) for m in ("drift", "net", "added")}
    ok = got["drift"] == 0 and got["net"] > 0 and got["added"] > 0
    fails += not ok
    print("  %s  LIMIT: one edition adds a number the other has extra copies of: drift passes, net and added flag it %r"
          % ("ok  " if ok else "FAIL", got))
    rows = compare("a\n", "a\nsigned on 24 November\nversion history: 24 November\n",
                   "a\n", "a\nsigned on 24 November\n", tok=tok)
    ok = len(rows) == 1 and rows[0][2] == "flight:3"
    fails += not ok
    print("  %s  'where' skips a line both editions gained %r" % ("ok  " if ok else "FAIL", rows))
    pairs = list(twin_pairs(["p/main.tex", "p/academic/main.tex", "q/main.tex", "q/academic_main.tex", "r/main.tex"]))
    ok = pairs == [("p/main.tex", "p/academic/main.tex"), ("q/main.tex", "q/academic_main.tex")]
    fails += not ok
    print("  %s  twin_pairs (imported) %r" % ("ok  " if ok else "FAIL", pairs))
    # One edition gone (CC's read of #93): fails only when both editions were at the merge-base.
    f, ac, both = "p/main.tex", "p/academic/main.tex", {"p/main.tex", "p/academic/main.tex"}
    state_cases = [
        ("both editions at base and tip", both, both, (), "compare"),
        ("academic deleted or renamed, flight kept", both, {f}, (), "gone"),
        ("flight deleted or renamed, academic kept", both, {ac}, (), "gone"),
        ("academic gone, with an EDITION_GONE entry", both, {f}, {EDITION_GONE}, "gone-allowed"),
        ("academic gone, with an entry for some other token", both, {f}, {"0.5"}, "gone"),
        ("a pair new on both sides (kept as NOT_COMPARED)", set(), both, (), "new"),
        ("an academic edition added beside an old flight", {f}, both, (), "new"),
        ("both editions deleted together", both, set(), (), "new"),
    ]
    for name, base_s, head_s, allowed, want in state_cases:
        got = "gone" if blind else pair_state(f, ac, head_s, base_s, allowed)
        ok = got == want
        fails += not ok
        print("  %s  pair_state: %s = %s (want %s)" % ("ok  " if ok else "FAIL", name, got, want))
    print("self-test: %s" % ("PASS" if not fails else "FAIL (%d)" % fails))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--base", metavar="REF", help="check merge-base(REF, HEAD)..HEAD (CI)")
    g.add_argument("--self-test", action="store_true", help="run the planted cases")
    ap.add_argument("--self-test-blind", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--head", metavar="REF", default="HEAD", help="the tip to check (default HEAD)")
    ap.add_argument("--mode", choices=["drift", "net", "added"], default="drift",
                    help="drift (default): fail when a change widens a token's count gap between the editions; "
                         "net: added minus removed per edition must match; added: added lines only")
    ap.add_argument("--allow", default=ALLOW_FILE, help="accepted differences (default tools/twin_numbers_allow.txt)")
    ap.add_argument("--no-agent-skip", action="store_true", help="CI only: also check the agent_skip paths")
    a = ap.parse_args()
    if a.self_test:
        return self_test(blind=a.self_test_blind)
    rc, mb, err = git(["merge-base", a.base, a.head])
    if rc != 0:
        sys.stderr.write("twin-numbers: no merge-base for %s and %s: %s" % (a.base, a.head, err))
        return 2
    mb = mb.strip()
    rc1, head_files, _ = git(["ls-tree", "-r", "--name-only", a.head])
    rc2, base_files, _ = git(["ls-tree", "-r", "--name-only", mb])
    rc3, changed, _ = git(["diff", "--name-only", "--no-renames", mb, a.head])
    if rc1 or rc2 or rc3:
        sys.stderr.write("twin-numbers: git ls-tree or diff failed\n")
        return 2
    head_set, base_set, changed = set(head_files.split("\n")), set(base_files.split("\n")), set(changed.split("\n"))
    texts = [p for p in head_set | base_set if p.lower().endswith(TEXT_EXT)]
    skips = list(AGENT_SKIP)
    if a.no_agent_skip:
        # What this run may read: the changed text files under the agent_skip paths.
        warn_no_skip(sum(1 for p in changed if p.lower().endswith(TEXT_EXT) and any(rx.search(p) for rx in skips)))
        skips = []
    allow = load_allow(a.allow)
    if allow is None:
        return 2
    bad = checked = 0
    for flight, acad in twin_pairs(texts):
        if flight not in changed and acad not in changed:
            continue
        if any(rx.search(p) for rx in skips for p in (flight, acad)):
            continue
        state = pair_state(flight, acad, head_set, base_set, allow.get(acad, set()))
        missing = [p for p in (flight, acad) if p not in head_set or p not in base_set]
        if state == "gone":
            bad += 1
            print("EDITION_GONE  %s :: %s (both existed at the merge-base; deleted or renamed on this branch: %s)"
                  % (flight, acad, ", ".join(missing)))
            print("    Delete or rename both editions together, or add '%s | %s | <reason>' to the allow file."
                  % (acad, EDITION_GONE))
            continue
        if state != "compare":
            why = "one edition gone, allow-listed" if state == "gone-allowed" else "new or deleted on this branch"
            print("NOT_COMPARED  %s :: %s (%s: %s)" % (flight, acad, why, ", ".join(missing)))
            continue
        checked += 1
        texts4 = []
        for rev in (mb, a.head):
            for p in (flight, acad):
                rc, d, err = git(["show", "%s:%s" % (rev, p)])
                if rc != 0:
                    sys.stderr.write("twin-numbers: git show %s:%s failed: %s" % (rev, p, err))
                    return 2
                texts4.append(d.replace("\r\n", "\n"))
        f_old, a_old, f_new, a_new = texts4
        rows = compare(f_old, f_new, a_old, a_new, tex=flight.lower().endswith(".tex"), mode=a.mode,
                       allowed=allow.get(acad, set()), names=(flight, acad))
        if rows:
            bad += 1
            print("TWIN_NUMBER_DESYNC  %s :: %s" % (flight, acad))
            for t, what, where in rows:
                print("    %-12s %s  (%s)" % (t, what, where))
    note = "%d changed twin pair(s) compared, mode %s, %d allow-list entr(ies)" % (
        checked, a.mode, sum(len(v) for v in allow.values()))
    if bad:
        print("twin-numbers: FAIL (%d pair(s) disagree or lost an edition; %s)" % (bad, note))
        print("Apply the change to both editions, or add '<academic path> | <token> | <reason>' to %s."
              % os.path.relpath(a.allow, ROOT).replace("\\", "/"))
        return 1
    print("twin-numbers: ok (%s)" % note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
