#!/bin/bash
# test_build_and_verify.sh — tests of build_and_verify.sh's asset rule (Lyra's ruling G3,
# 2026-12-27). Each test builds a small git repository in a temporary folder, copies the script
# under test into it and runs it there. Nothing here reads or writes this repository's tree.
#
#   assets          included figure PDFs are ASSETs and the gate passes: with and without the
#                   .pdf extension, through \graphicspath, from an academic/ edition one folder
#                   down, and with a comment after the command on its line.
#   orphan          MUST FAIL: an orphan PDF in a figures folder, beside an included one, stays
#                   UNVERIFIABLE and fails the gate.
#   commented       MUST FAIL: a figure whose only includes are commented out stays UNVERIFIABLE
#                   and fails the gate.
#   commented-path  MUST FAIL: a figure reachable only through a commented-out \graphicspath
#                   stays UNVERIFIABLE and fails the gate.
#   no-realpath-m   MUST FAIL: with a realpath that rejects -m first on PATH (as BSD's does, on
#                   stock macOS), no figure can be matched, so the orphan AND the included figure
#                   stay UNVERIFIABLE, the gate says why, and it fails. (Added after the round 2
#                   check: before, both sides of the match were empty and every orphan passed.)
#
# Each tree's tools/check_retracted_figures.py is a stub that passes, so a test's verdict comes
# from the PDF checks alone.
#
# Usage: bash scripts/test_build_and_verify.sh [SCRIPT]
#   SCRIPT defaults to build_and_verify.sh beside this file. Pass another copy (an older version,
#   a deliberately broken one) to see which tests it fails. Needs git, and a Python 3 on PATH for
#   the gate's probe. Temporary folders go under $TMPDIR. Exit 0 = every test passed.

set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="${1:-$HERE/build_and_verify.sh}"
[ -f "$SCRIPT" ] || { echo "no such script: $SCRIPT"; exit 2; }

PASS=0; FAIL=0
TMPROOT="$(mktemp -d)" || exit 2
trap 'rm -rf "$TMPROOT"' EXIT

# new_tree NAME: a fresh folder holding the script under test and a passing retracted-figure stub.
new_tree() {
    local t="$TMPROOT/$1"
    mkdir -p "$t/scripts" "$t/tools"
    cp "$SCRIPT" "$t/scripts/build_and_verify.sh"
    printf 'print("stub retracted-figure check: pass")\n' > "$t/tools/check_retracted_figures.py"
    echo "$t"
}

# stub_pdfs DIR FILE...: placeholder PDFs (the gate's default mode never parses them).
stub_pdfs() {
    local d="$1"; shift
    local f
    for f in "$@"; do mkdir -p "$(dirname "$d/$f")"; echo "%PDF-stub" > "$d/$f"; done
}

# run_gate DIR: commit the whole temporary tree in one commit (so no PDF is older than its
# source), run the gate there, keep its output in DIR.out and its exit code in DIR.rc.
run_gate() {
    local t="$1"
    git -C "$t" init -q
    git -C "$t" add .
    git -C "$t" -c user.name=gate-test -c user.email=gate-test@example.invalid commit -q -m tree
    bash "$t/scripts/build_and_verify.sh" > "$t.out" 2>&1
    echo $? > "$t.rc"
}

has()        { grep -qF -- "$2" "$1.out"; }
gate_passes() { grep -qx 'GATE: PASS' "$1.out" && [ "$(cat "$1.rc")" = 0 ]; }
gate_fails()  { grep -qx 'GATE: FAIL' "$1.out" && [ "$(cat "$1.rc")" = 1 ]; }

# expect DIR WHAT CMD...: count one result; on a failure, show the gate's own lines.
expect() {
    local t="$1" what="$2"; shift 2
    if "$@"; then
        PASS=$((PASS + 1)); echo "  ok    $(basename "$t"): $what"
    else
        FAIL=$((FAIL + 1)); echo "  FAIL  $(basename "$t"): $what"
        grep -E 'ASSET|UNVERIFIABLE|Assets:|Unverifiable:|GATE:' "$t.out" | sed 's/^/          | /'
    fi
}

# --- assets: every include form the rule names --------------------------------------------
t="$(new_tree assets)"
mkdir -p "$t/paper-a/academic"
cat > "$t/paper-a/main.tex" << 'EOF'
\documentclass{article}
\usepackage{graphicx}
\begin{document}
\includegraphics[width=\linewidth]{figures/fig1.pdf} % a comment after the command
\includegraphics{figures/fig2}
\end{document}
EOF
cat > "$t/paper-a/academic/main.tex" << 'EOF'
\documentclass{article}
\usepackage{graphicx}
\graphicspath{{../figures/}}
\begin{document}
\includegraphics[width=0.5\textwidth]{fig3}
\includegraphics*{fig4.pdf}
\end{document}
EOF
stub_pdfs "$t/paper-a" main.pdf academic/main.pdf figures/fig1.pdf figures/fig2.pdf \
    figures/fig3.pdf figures/fig4.pdf
run_gate "$t"
expect "$t" "figures/fig1.pdf (path, with extension) is an ASSET" has "$t" "ASSET  paper-a/figures/fig1.pdf"
expect "$t" "figures/fig2.pdf (path, no extension) is an ASSET" has "$t" "ASSET  paper-a/figures/fig2.pdf"
expect "$t" "figures/fig3.pdf (graphicspath, no extension) is an ASSET" has "$t" "ASSET  paper-a/figures/fig3.pdf"
expect "$t" "figures/fig4.pdf (graphicspath, with extension) is an ASSET" has "$t" "ASSET  paper-a/figures/fig4.pdf"
expect "$t" "the count line reads 'Assets: 4 (...)'" has "$t" "Assets: 4 (figure PDFs a .tex includes; not rebuilt)"
expect "$t" "Unverifiable: 0" has "$t" "Unverifiable: 0"
expect "$t" "the gate passes (GATE: PASS, exit 0)" gate_passes "$t"

# --- orphan: must fail ----------------------------------------------------------------------
t="$(new_tree orphan)"
mkdir -p "$t/paper-b"
cat > "$t/paper-b/main.tex" << 'EOF'
\documentclass{article}
\usepackage{graphicx}
\graphicspath{{figures/}}
\begin{document}
\includegraphics{used}
\end{document}
EOF
stub_pdfs "$t/paper-b" main.pdf figures/used.pdf figures/orphan.pdf
run_gate "$t"
expect "$t" "figures/orphan.pdf stays UNVERIFIABLE" has "$t" "UNVERIFIABLE  paper-b/figures/orphan.pdf"
expect "$t" "the gate fails (GATE: FAIL, exit 1)" gate_fails "$t"

# --- commented: must fail -------------------------------------------------------------------
t="$(new_tree commented)"
mkdir -p "$t/paper-c"
cat > "$t/paper-c/main.tex" << 'EOF'
\documentclass{article}
\usepackage{graphicx}
\begin{document}
%\includegraphics{figures/dropped}
Text before a comment % \includegraphics[width=1in]{figures/dropped.pdf}
\end{document}
EOF
stub_pdfs "$t/paper-c" main.pdf figures/dropped.pdf
run_gate "$t"
expect "$t" "figures/dropped.pdf stays UNVERIFIABLE" has "$t" "UNVERIFIABLE  paper-c/figures/dropped.pdf"
expect "$t" "the gate fails (GATE: FAIL, exit 1)" gate_fails "$t"

# --- commented-path: must fail --------------------------------------------------------------
t="$(new_tree commented-path)"
mkdir -p "$t/paper-d"
cat > "$t/paper-d/main.tex" << 'EOF'
\documentclass{article}
\usepackage{graphicx}
% \graphicspath{{figures/}}
\begin{document}
\includegraphics{hidden}
\end{document}
EOF
stub_pdfs "$t/paper-d" main.pdf figures/hidden.pdf
run_gate "$t"
expect "$t" "figures/hidden.pdf stays UNVERIFIABLE" has "$t" "UNVERIFIABLE  paper-d/figures/hidden.pdf"
expect "$t" "the gate fails (GATE: FAIL, exit 1)" gate_fails "$t"

# --- no-realpath-m: must fail -----------------------------------------------------------------
# A stand-in realpath that refuses -m, as BSD's does, and passes every other call to the real one
# (the gate's --relative-to call elsewhere still works).
FAKEBIN="$TMPROOT/fakebin"
mkdir -p "$FAKEBIN"
REAL_REALPATH="$(command -v realpath || true)"
{
    printf '%s\n' '#!/bin/sh'
    printf '%s\n' 'for a in "$@"; do'
    printf '%s\n' '    case "$a" in -m) echo "realpath: illegal option -- m" >&2; exit 1 ;; esac'
    printf '%s\n' 'done'
    if [ -n "$REAL_REALPATH" ]; then
        printf 'exec "%s" "$@"\n' "$REAL_REALPATH"
    else
        printf '%s\n' 'exit 1'
    fi
} > "$FAKEBIN/realpath"
chmod +x "$FAKEBIN/realpath"

t="$(new_tree no-realpath-m)"
mkdir -p "$t/paper-e"
cat > "$t/paper-e/main.tex" << 'EOF'
\documentclass{article}
\usepackage{graphicx}
\begin{document}
\includegraphics{figures/used}
\end{document}
EOF
stub_pdfs "$t/paper-e" main.pdf figures/used.pdf figures/orphan.pdf
git -C "$t" init -q
git -C "$t" add .
git -C "$t" -c user.name=gate-test -c user.email=gate-test@example.invalid commit -q -m tree
PATH="$FAKEBIN:$PATH" bash "$t/scripts/build_and_verify.sh" > "$t.out" 2>&1
echo $? > "$t.rc"
expect "$t" "the stand-in realpath is the one the gate sees" \
    sh -c '! PATH="$1:$PATH" realpath -m / >/dev/null 2>&1' _ "$FAKEBIN"
expect "$t" "figures/orphan.pdf stays UNVERIFIABLE" has "$t" "UNVERIFIABLE  paper-e/figures/orphan.pdf"
expect "$t" "figures/used.pdf stays UNVERIFIABLE (no match is possible)" has "$t" "UNVERIFIABLE  paper-e/figures/used.pdf"
expect "$t" "the gate says why" has "$t" "NOTE  realpath -m is not available here"
expect "$t" "the gate fails (GATE: FAIL, exit 1)" gate_fails "$t"

echo ""
echo "$PASS passed, $FAIL failed (script under test: $SCRIPT)"
[ "$FAIL" -eq 0 ]
