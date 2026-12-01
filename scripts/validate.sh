#!/usr/bin/env bash
# Full validation on a machine with Docker and Internet access (for maintainers):
# unit tests, sandbox tests in every supported language, MultiPL-E assembly against the
# real tests, and the catalog's code tasks checked with their reference solutions.
#   scripts/validate.sh            (from a clone with duelbench installed, or inside the image)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here"
echo "== environment"; duel doctor
echo "== unit tests"; pytest -q
echo "== sandbox: every language, no network"; pytest -q -m docker -k "not real_multiple_e"
echo "== MultiPL-E: hand-written answers against the real tests"; pytest -q -m "docker and network"
echo "== reference solutions must all pass"
failed=()
check() { echo "-- $1"; duel check "$@" || failed+=("$1"); }   # go on, so that every task is checked
check humaneval_plus --limit 1000
check mbpp_plus --limit 1000
for t in gsm8k mmlu_pro arc_challenge aime:2026 math500 tool_math arc_agi_2 stsb imagenette tictactoe; do
  check "$t" --limit 100
done
if [ ${#failed[@]} -gt 0 ]; then echo "== checks failed: ${failed[*]}"; exit 1; fi
echo "== all good"
