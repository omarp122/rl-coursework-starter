#!/bin/bash
# Send finished (or in-progress) results to GitHub. Run on the login node from the project folder:
#   bash scripts/hpc/push_results.sh
# Commits only the results/ folder (large data files are git-ignored), so it never touches the code.
set -e
git pull --quiet --rebase --autostash
git add results/
# never commit a file over 50 MB (GitHub refuses files over 100 MB); list any that were left out
( cd "$(git rev-parse --show-toplevel)"
  git diff --cached --name-only -z | xargs -0 -r du -m 2>/dev/null | awk '$1 > 50 {print $2}' | while read -r f; do
    git reset -q -- "$f"; echo "Left out (too large for GitHub): $f"; done )
if git diff --cached --quiet; then echo "Nothing new to push."; exit 0; fi
git -c user.name="op122 (CX3)" -c user.email="op122@cx3.invalid" commit --quiet -m "Results from CX3 ($(date '+%d %b %Y %H:%M'))"
git push --quiet && echo "Pushed: $(git log -1 --format='%h %s')"
