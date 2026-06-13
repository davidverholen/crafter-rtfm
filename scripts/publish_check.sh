#!/usr/bin/env bash
# Depersonalization / public-readiness gate for crafter-rtfm.
#
# Tracked files must carry no personal identity (except the LICENSE copyright line),
# no machine/home-path references — the repo is built to be public-ready (see CLAUDE.md
# "public-ready" rule and knowledge/_schema/PROCESS.md milestone-verify step).
#
# Exit 0 = clean. Exit 1 = a forbidden reference is present (printed with file:line).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

fail=0
report() { echo "publish_check: FAIL — $1"; fail=1; }

# This script necessarily contains the patterns it searches for; exclude it from all greps.
self=':!scripts/publish_check.sh'

# Patterns that must never appear in ANY tracked file: personal email, absolute home path.
if hits=$(git grep -nI -E 'david\.verholen@proton\.me' -- . "$self" 2>/dev/null); then
  report "personal email in tracked files:"; echo "$hits"
fi
if hits=$(git grep -nI -E '/home/[a-z][a-z0-9_-]*' -- . "$self" 2>/dev/null); then
  report "absolute home path in tracked files:"; echo "$hits"
fi

# Personal name is allowed ONLY in LICENSE (MIT copyright line); flag it anywhere else.
if hits=$(git grep -nI -E 'David Verholen' -- . ':!LICENSE' "$self" 2>/dev/null); then
  report "personal name outside LICENSE:"; echo "$hits"
fi

# Current machine hostname must not leak into tracked files.
host=$(hostname 2>/dev/null || true)
if [ -n "$host" ] && [ "$host" != "localhost" ]; then
  if hits=$(git grep -nIF "$host" -- . ':!scripts/publish_check.sh' 2>/dev/null); then
    report "machine hostname '$host' in tracked files:"; echo "$hits"
  fi
fi

if [ "$fail" -eq 0 ]; then
  echo "publish_check: OK — no personal/internal references in tracked files"
fi
exit "$fail"
