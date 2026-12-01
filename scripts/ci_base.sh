#!/bin/sh
# ci_base.sh: print the --base ref for a gate job in GitHub Actions, or nothing when there is none.
#
#   pull_request  origin/$BASE           BASE   = ${{ github.base_ref }}  (the PR's target branch)
#   push          $BEFORE                BEFORE = ${{ github.event.before }}  (master before the push)
#
# Both values reach the shell through env:, never pasted into the script text, so a branch name
# holding "$(" is only ever a string (Nexus's read of #93).
#
# A push whose "before" is all zeros (the branch was just created) or is not in the clone (a force
# push replaced it) has no base to diff against. It is checked against HEAD~1, so only the push's last
# commit is checked, and the log says so. With no HEAD~1 either (a root commit), nothing is printed,
# the log says the check is skipped, and the job exits 0.
#
# Usage in a workflow step (see .github/workflows/*.yml):
#     REF=$(sh scripts/ci_base.sh)
#     if [ -z "$REF" ]; then exit 0; fi
#     python tools/check_x.py --base "$REF" ...
# Exit 0 = printed a ref or a skip notice, 2 = an event this script does not know, or a PR with no base.
set -eu
ZERO=0000000000000000000000000000000000000000
case "${GITHUB_EVENT_NAME:-}" in
  pull_request)
    if [ -z "${BASE:-}" ]; then
      echo "ci_base: pull_request event with no base_ref" >&2
      exit 2
    fi
    printf 'origin/%s\n' "$BASE"
    ;;
  push)
    B="${BEFORE:-}"
    if [ -n "$B" ] && [ "$B" != "$ZERO" ] && git cat-file -e "$B^{commit}" 2>/dev/null; then
      printf '%s\n' "$B"
    elif git rev-parse -q --verify 'HEAD~1^{commit}' >/dev/null 2>&1; then
      echo "::warning::ci_base: this push has no usable 'before' (${B:-empty}; a new branch or a force push), so only its last commit is checked (HEAD~1..HEAD)." >&2
      printf '%s\n' "HEAD~1"
    else
      echo "::notice::ci_base: this push has no usable 'before' (${B:-empty}) and HEAD has no parent, so there is nothing to compare: the check is SKIPPED." >&2
    fi
    ;;
  *)
    echo "ci_base: unexpected event '${GITHUB_EVENT_NAME:-}' (want pull_request or push)" >&2
    exit 2
    ;;
esac
