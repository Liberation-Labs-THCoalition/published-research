#!/bin/bash
# build_and_verify.sh — Detect stale PDFs and unverifiable artifacts.
#
# REWRITTEN 2026-08-12 (Lyra) after round-6 audit found six defects, all
# unchanged since the script's only prior commit (5e0e09f, 2026-07-23), and
# found that the two large rebuild sweeps (9c8bbd3, 1e91c79) never went through
# this gate at all. The convergence-paper round-6 BLOCKER (main.pdf byte-identical
# to a pre-fix build, missing two commits' worth of content) is exactly what this
# script exists to catch and did not.
#
# What was wrong, and what changed:
#
#   1. Non-recursive discovery (`for dir in "$REPO_ROOT"/*/`) never descended
#      into academic/ or nested paper/ trees.
#      -> now: recursive discovery of every .tex containing \documentclass.
#
#   2. check_paper() only looked for $dir/main.tex or $dir/paper.tex.
#      -> now: any depth, any filename.
#
#   3. SKIPPED was declared and printed but never incremented.
#      -> now: incremented, and skips are itemised.
#
#   4. FATAL, and the reason nobody ran this: sha256 over raw PDF bytes.
#      pdflatex embeds /CreationDate, /ModDate and /ID, so rebuilding identical
#      source yields a different hash. The gate reported STALE for every paper on
#      every run and always exited 1 — a false-positive machine.
#      -> now: primary check is git-commit-time staleness (no toolchain needed);
#         optional deep check compares pdftotext OUTPUT, not bytes.
#
#   5. STYLE_GUIDE claimed three kill conditions; only STALE_PDF was implemented,
#      partially.
#      -> now: STALE_PDF and UNVERIFIABLE_PDF implemented. TWIN_DESYNC and
#         FABRICATED_AUTHOR_NAMES are explicitly reported as NOT IMPLEMENTED
#         rather than silently claimed.
#
#   6. `latexmk -pdf` with no -outdir rebuilt in place, leaving a mutated,
#      unstaged PDF in the working tree.
#      -> now: deep check builds into a temp dir; the tree is never mutated.
#
# CHANGED 2026-12-27 (Lyra's ruling G3; branch lyra/gate-registry-fix-20261227):
#
#   7. Every PDF with no .tex in its own folder was UNVERIFIABLE, so the four figure PDFs in
#      consequentiality-decomposition/figures/ failed the gate, though they are inputs to a
#      paper, not editions of one.
#      -> now: such a PDF is an ASSET if a .tex in its paper's folder tree includes it (the rule
#         is spelled out above check_orphan_pdfs). Assets are listed and counted on their own
#         line, "Assets: N (figure PDFs a .tex includes; not rebuilt)", and do not fail the gate.
#         A PDF that no .tex includes, or whose only include is commented out, stays
#         UNVERIFIABLE and fails it. Tests: scripts/test_build_and_verify.sh, which builds its
#         trees in temporary folders.
#      -> and: without GNU `realpath -m` (stock macOS has BSD realpath), no figure can be
#         matched, so every such PDF stays UNVERIFIABLE, a NOTE says why, and the gate fails.
#         Before this, both sides of the match were empty there and every orphan passed
#         (round 2's check, finding 1).
#
#   8. (Same branch, its first commit.) The Python probe took the first python3 on PATH; on
#      Windows that can be the Store alias, so the retracted-figure check never ran, and no
#      Python at all printed SKIP and passed.
#      -> now: a candidate counts only if it runs Python 3; if none does, the gate fails.
#
# Usage:
#   ./scripts/build_and_verify.sh                 # staleness check, all papers
#   ./scripts/build_and_verify.sh --deep          # also rebuild + compare text
#   ./scripts/build_and_verify.sh convergence-paper
#   bash scripts/test_build_and_verify.sh         # tests of the asset rule
#
# Exit 0 = PASS. Exit 1 = at least one stale or unverifiable artifact, a failed deep-check
# build, a retracted-figure failure, or no working Python 3. Assets do not fail it.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

DEEP=0
TARGETS=()
for arg in "$@"; do
    case "$arg" in
        --deep) DEEP=1 ;;
        *)      TARGETS+=("$arg") ;;
    esac
done

STALE=0; FAILED=0; CHECKED=0; SKIPPED=0; UNVERIFIABLE=0; ASSETS=0
declare -a STALE_LIST=() SKIP_LIST=() UNVERIFIABLE_LIST=() FAIL_LIST=() ASSET_LIST=()

have() { command -v "$1" >/dev/null 2>&1; }

# Last commit time for a path (0 if untracked/never committed).
commit_time() { git log -1 --format=%ct -- "$1" 2>/dev/null || echo 0; }

# Sources a paper depends on: its own .tex, every \input/\include target, and
# any .bib in the same directory.
sources_for() {
    local tex="$1" dir; dir="$(dirname "$tex")"
    echo "$tex"
    grep -ohE '\\(input|include)\{[^}]+\}' "$tex" 2>/dev/null \
        | sed -E 's/.*\{([^}]+)\}/\1/' \
        | while read -r inc; do
            [ -f "$dir/$inc" ] && echo "$dir/$inc"
            [ -f "$dir/$inc.tex" ] && echo "$dir/$inc.tex"
          done
    find "$dir" -maxdepth 1 -name '*.bib' 2>/dev/null
    # Follow \bibliography{} / \addbibresource{}, which may point OUTSIDE $dir.
    # Academic editions use \bibliography{../references}; globbing $dir alone
    # missed them and the gate reported OK while the shared .bib had changed.
    grep -ohE '\\(bibliography|addbibresource)\{[^}]+\}' "$tex" 2>/dev/null \
        | sed -E 's/.*\{([^}]+)\}/\1/' \
        | tr ',' '\n' \
        | while read -r bib; do
            bib="${bib%.bib}"
            cand="$dir/$bib.bib"
            [ -f "$cand" ] && (cd "$REPO_ROOT" && realpath --relative-to="$REPO_ROOT" "$cand" 2>/dev/null || echo "$cand")
          done
}

check_tex() {
    local tex="$1"
    local dir; dir="$(dirname "$tex")"
    local rel; rel="${tex#"$REPO_ROOT"/}"
    local pdf="${tex%.tex}.pdf"

    CHECKED=$((CHECKED + 1))

    if [ ! -f "$pdf" ]; then
        echo "  SKIP  $rel — no PDF built yet"
        SKIPPED=$((SKIPPED + 1)); SKIP_LIST+=("$rel (no PDF)")
        return
    fi

    # --- Primary check: is the PDF's last commit older than any source's? ---
    local pdf_t; pdf_t="$(commit_time "$pdf")"
    local newest=0 newest_src="" s_t
    while read -r src; do
        [ -z "$src" ] && continue
        s_t="$(commit_time "$src")"
        if [ "$s_t" -gt "$newest" ]; then newest="$s_t"; newest_src="${src#"$REPO_ROOT"/}"; fi
    done < <(sources_for "$tex" | sort -u)

    if [ "$pdf_t" -eq 0 ] || [ "$newest" -eq 0 ]; then
        echo "  SKIP  $rel — untracked (cannot compare commit times)"
        SKIPPED=$((SKIPPED + 1)); SKIP_LIST+=("$rel (untracked)")
        return
    fi

    if [ "$newest" -gt "$pdf_t" ]; then
        echo "  STALE $rel"
        echo "        PDF committed $(date -d @"$pdf_t" '+%Y-%m-%d %H:%M' 2>/dev/null || echo "$pdf_t")"
        echo "        but $newest_src is newer ($(date -d @"$newest" '+%Y-%m-%d %H:%M' 2>/dev/null || echo "$newest"))"
        STALE=$((STALE + 1)); STALE_LIST+=("$rel — source $newest_src is newer")
        return
    fi

    # --- Optional deep check: rebuild to temp, compare TEXT not bytes ---
    if [ "$DEEP" -eq 1 ]; then
        if ! have latexmk || ! have pdftotext; then
            echo "  OK    $rel (deep check skipped — latexmk/pdftotext unavailable)"
            return
        fi
        local tmp; tmp="$(mktemp -d)"
        if ( cd "$dir" && latexmk -pdf -interaction=nonstopmode -halt-on-error \
                -outdir="$tmp" "$(basename "$tex")" >"$tmp/build.log" 2>&1 ); then
            local fresh="$tmp/$(basename "${tex%.tex}").pdf"
            if [ -f "$fresh" ]; then
                if diff -q <(pdftotext -layout "$pdf" - 2>/dev/null) \
                          <(pdftotext -layout "$fresh" - 2>/dev/null) >/dev/null; then
                    echo "  OK    $rel (text matches rebuild)"
                else
                    echo "  STALE $rel — rebuilt text differs from committed PDF"
                    STALE=$((STALE + 1)); STALE_LIST+=("$rel — rebuilt text differs")
                fi
            fi
        else
            echo "  FAIL  $rel — build failed ($tmp/build.log)"
            FAILED=$((FAILED + 1)); FAIL_LIST+=("$rel")
            rm -rf "$tmp"; return
        fi
        rm -rf "$tmp"
    else
        echo "  OK    $rel"
    fi
}

# A PDF with no .tex anywhere in its directory cannot be rebuilt, so it cannot be verified.
# Round 6 found a live instance: mnemosyne-benchmark ships main.pdf + paper.md
# and no tex, and the old gate returned silently and reported "Skipped: 0".
#
# Unless it is an ASSET: a figure that a paper includes (Lyra's ruling G3, 2026-12-27). The rule:
#   - Its paper's folder tree is the PDF's top-level folder under the repo root, searched at
#     every depth. A PDF directly in the repo root has no paper folder and stays UNVERIFIABLE.
#   - A .tex in that tree includes the PDF if an \includegraphics in it names the PDF, with or
#     without the .pdf extension, resolved against that .tex's own folder or against any folder
#     its \graphicspath sets. The command and its {argument} must be on one line.
#   - A commented-out include does not count: everything after a % on a line is dropped first,
#     for \includegraphics and \graphicspath alike. (An escaped \% is dropped the same way, so a
#     command after one can only leave a PDF UNVERIFIABLE, never make it an asset.)
#   - Assets are listed and counted, and do not fail the gate. They are not rebuilt.
# Tests: scripts/test_build_and_verify.sh.

# included_by PDF: print the first .tex (repo-relative) in the PDF's paper folder tree that
# includes it, and return 0; return 1 if none does.
included_by() {
    local pdf="$1" rel top target tex texdir body arg g base cand
    rel="${pdf#"$REPO_ROOT"/}"
    top="${rel%%/*}"
    [ "$top" = "$rel" ] && return 1
    # Fail closed without GNU `realpath -m` (stock macOS ships BSD realpath, which rejects -m):
    # both sides of the comparison below would be empty, and every orphan would match.
    target="$(realpath -m "$pdf" 2>/dev/null)"
    [ -n "$target" ] || return 1
    while read -r tex; do
        texdir="$(dirname "$tex")"
        body="$(sed 's/%.*//' "$tex")"
        local -a prefixes=("")
        while read -r g; do
            [ -n "$g" ] && prefixes+=("$g")
        done < <(printf '%s\n' "$body" \
                   | grep -oE '\\graphicspath[[:space:]]*\{(\{[^{}]*\})+\}' \
                   | grep -oE '\{[^{}]*\}' | sed -E 's/^\{//; s/\}$//')
        while read -r arg; do
            [ -z "$arg" ] && continue
            for g in "${prefixes[@]}"; do
                base="$texdir/${g:+${g%/}/}$arg"
                local -a cands=("$base")
                case "${arg##*/}" in *.*) ;; *) cands+=("$base.pdf") ;; esac
                for cand in "${cands[@]}"; do
                    local resolved; resolved="$(realpath -m "$cand" 2>/dev/null)"
                    if [ -n "$resolved" ] && [ "$resolved" = "$target" ]; then
                        echo "${tex#"$REPO_ROOT"/}"; return 0
                    fi
                done
            done
        done < <(printf '%s\n' "$body" \
                   | grep -oE '\\includegraphics\*?[[:space:]]*(\[[^]]*\])?[[:space:]]*\{[^}]+\}' \
                   | sed -E 's/.*\{([^}]+)\}$/\1/')
    done < <(find "$REPO_ROOT/$top" -name '*.tex' -not -path '*/.git/*' 2>/dev/null | sort)
    return 1
}

check_orphan_pdfs() {
    if ! realpath -m / >/dev/null 2>&1; then
        echo "  NOTE  realpath -m is not available here, so no figure PDF can be matched to an include; each stays UNVERIFIABLE"
    fi
    while read -r pdf; do
        local dir; dir="$(dirname "$pdf")"
        if ! find "$dir" -maxdepth 1 -name '*.tex' | grep -q .; then
            local rel; rel="${pdf#"$REPO_ROOT"/}"
            local by
            if by="$(included_by "$pdf")"; then
                echo "  ASSET  $rel — figure included by $by"
                ASSETS=$((ASSETS + 1)); ASSET_LIST+=("$rel (included by $by)")
            else
                echo "  UNVERIFIABLE  $rel — PDF with no .tex in its directory, and no .tex in its paper's folder includes it"
                UNVERIFIABLE=$((UNVERIFIABLE + 1)); UNVERIFIABLE_LIST+=("$rel")
            fi
        fi
    done < <(find "$REPO_ROOT" -name '*.pdf' -not -path '*/.git/*' 2>/dev/null)
}

echo "Build & Verify — stale-PDF and unverifiable-artifact gate"
echo "=========================================================="
[ "$DEEP" -eq 1 ] && echo "(deep mode: rebuilding to temp dir, comparing extracted text)"
echo ""

if [ "${#TARGETS[@]}" -gt 0 ]; then
    for t in "${TARGETS[@]}"; do
        if [ -d "$REPO_ROOT/$t" ]; then
            while read -r tex; do check_tex "$tex"; done \
                < <(grep -rl '\\documentclass' "$REPO_ROOT/$t" --include='*.tex' 2>/dev/null | sort)
        else
            echo "  $t: directory not found"
        fi
    done
else
    # Recursive: every .tex that declares a documentclass is a paper root,
    # at any depth — academic/, paper/, paper/academic/, anywhere.
    while read -r tex; do check_tex "$tex"; done \
        < <(grep -rl '\\documentclass' "$REPO_ROOT" --include='*.tex' \
              --exclude-dir=.git --exclude-dir=scripts 2>/dev/null | sort)
    echo ""
    check_orphan_pdfs
fi

echo ""
echo "=========================================================="
echo "Checked: $CHECKED  Stale: $STALE  Unverifiable: $UNVERIFIABLE  Failed: $FAILED  Skipped: $SKIPPED"
echo "Assets: $ASSETS (figure PDFs a .tex includes; not rebuilt)"

if [ "$STALE" -gt 0 ]; then
    echo ""; echo "STALE:"; printf '  - %s\n' "${STALE_LIST[@]}"
fi
if [ "$UNVERIFIABLE" -gt 0 ]; then
    echo ""; echo "UNVERIFIABLE (no tex to rebuild from):"; printf '  - %s\n' "${UNVERIFIABLE_LIST[@]}"
fi
if [ "$ASSETS" -gt 0 ]; then
    echo ""; echo "ASSETS (do not fail the gate):"; printf '  - %s\n' "${ASSET_LIST[@]}"
fi
if [ "$FAILED" -gt 0 ]; then
    echo ""; echo "BUILD FAILED:"; printf '  - %s\n' "${FAIL_LIST[@]}"
fi
if [ "$SKIPPED" -gt 0 ]; then
    echo ""; echo "SKIPPED:"; printf '  - %s\n' "${SKIP_LIST[@]}"
fi

# --- Retracted figures (added 2026-11-20): a figure listed in RETRACTED_FIGURES.yml that appears
# with no retraction marker near it fails the gate. PR #83's verifier changed "RETRACTED" to
# "(confirmed)" and every check above passed. Same paths as above when targets are given.
# TWIN_DESYNC for those figures is reported, not failed. See tools/check_retracted_figures.py.
RETRACTED=0
# Python probe (2026-12-27). Finding python3 on PATH is not enough: on Windows, `command -v python3`
# can find the Microsoft Store alias, which prints "Python was not found" and exits non-zero, so the
# check below failed for the wrong reason (it never ran). A candidate counts only if it runs Python 3.
# python3 is tried first, then python. If neither runs, the gate fails, with one line naming the problem.
# Same test as scripts/pre-commit.sh's probe.
PY=""
for cand in python3 python; do
    p="$(command -v "$cand" 2>/dev/null)" || continue
    if "$p" -c 'import sys; sys.exit(sys.version_info[0] != 3)' >/dev/null 2>&1; then PY="$p"; break; fi
done
echo ""
echo "Retracted figures (RETRACTED_FIGURES.yml)"
echo "----------------------------------------------------------"
if [ -z "$PY" ]; then
    echo "  FAIL  no working Python 3: neither python3 nor python on PATH runs (a Windows Store alias does not); retracted-figure check NOT RUN"
    RETRACTED=1
else
    if ! "$PY" tools/check_retracted_figures.py ${TARGETS[@]+"${TARGETS[@]}"}; then RETRACTED=1; fi
    echo ""
    "$PY" tools/check_retracted_figures.py --twins ${TARGETS[@]+"${TARGETS[@]}"}
fi

echo ""
echo "NOT IMPLEMENTED by this gate (do not rely on it for these):"
echo "  - TWIN_DESYNC beyond registry figures (general flight vs academic prose divergence;"
echo "    sentences carrying RETRACTED_FIGURES.yml figures ARE compared, above)"
echo "  - FABRICATED_AUTHOR_NAMES"
echo "  - architecture claims vs config.json  [see verify-paper Phase 0.5]"

if [ "$FAILED" -gt 0 ] || [ "$STALE" -gt 0 ] || [ "$UNVERIFIABLE" -gt 0 ] || [ "$RETRACTED" -gt 0 ]; then
    echo ""; echo "GATE: FAIL"; exit 1
else
    echo ""; echo "GATE: PASS"; exit 0
fi
