#!/usr/bin/env bash
# Re-copy football model code from its sources, commit and push to GitHub.
# Usage: GITHUB_TOKEN=... ./sync.sh ["commit message"]
# The token is used only inline for the push; never stored in git config or files.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
SYS=/workspace/football-system
DS=/cursor/stores/store-32caf9da-4f9f-443b-8ee5-990ebcbe7855/data-scientist/model
REMOTE_PATH=github.com/CiaranMcKeown21/football-model.git
MSG="${1:-Sync model/system code $(date '+%Y-%m-%d %H:%M %Z')}"
cd "$REPO_DIR"

copy_code() { # src_dir dest_dir  (code/doc files only, recursive, no data)
  local src="$1" dst="$2"
  [ -d "$src" ] || { echo "skip: $src not found"; return 0; }
  mkdir -p "$dst"
  (cd "$src" && find . \( -name __pycache__ -o -name data -o -name results -o -name reports -o -name 'sheets-export*' \) -prune -o \
      -type f \( -name '*.py' -o -name '*.md' -o -name '*.sh' -o -name '*.sql' \) -print) |
  while IFS= read -r f; do mkdir -p "$dst/$(dirname "$f")"; cp "$src/$f" "$dst/$f"; done
}

# system/
mkdir -p system/tests
for f in fsys.py ahline.py daily_lines.py schema.sql loaders_round1.py README.md; do
  [ -f "$SYS/$f" ] && cp "$SYS/$f" system/ || echo "skip: $SYS/$f"
done
cp "$SYS"/*.sh system/ 2>/dev/null || true
copy_code "$SYS/tests" system/tests
# model/
mkdir -p model
for f in dc_model.py backtest.py predict.py README.md; do
  [ -f "$DS/$f" ] && cp "$DS/$f" model/ || echo "skip: $DS/$f"
done
# backtest/
copy_code "$SYS/backtest" backtest

git add -A
if [ "${SYNC_DRY:-0}" = 1 ]; then git status --short; echo "SYNC_DRY=1: staged only, not committed/pushed"; exit 0; fi
# Secret scan of staged content
if git diff --cached -U0 -- . ':!sync.sh' | grep -nEi '(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|x-access-token:[^$]|api[_-]?key\s*[=:]\s*["'"'"'][A-Za-z0-9]|secret\s*[=:]\s*["'"'"'][A-Za-z0-9]|BEGIN [A-Z ]*PRIVATE KEY|AKIA[0-9A-Z]{16})' ; then
  echo "ABORT: possible secret in staged changes" >&2; exit 1
fi
if [ -n "${GITHUB_TOKEN:-}" ] && git diff --cached | grep -qF -- "$GITHUB_TOKEN"; then
  echo "ABORT: GITHUB_TOKEN value found in staged changes" >&2; exit 1
fi
if git diff --cached --quiet; then echo "Nothing to commit."; else
  git -c user.name=Stanley -c user.email=stanley@noreply commit -q -m "$MSG"
fi
: "${GITHUB_TOKEN:?GITHUB_TOKEN not set}"
git push "https://x-access-token:${GITHUB_TOKEN}@${REMOTE_PATH}" HEAD:main 2>&1 | sed -E 's#x-access-token:[^@]*@#x-access-token:***@#g'
git fetch -q origin 2>/dev/null || true
git log -1 --format='Pushed %H'
