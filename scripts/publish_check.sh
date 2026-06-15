#!/usr/bin/env bash
# Public-readiness gate for crafter-rtfm. Scans tracked files for personal/internal
# references. Generic patterns are inline; personal strings (real name, custom hostnames)
# live in the gitignored .publish-check.local — one extended-regex per line — so this
# committed script never contains them. Run at milestone-verify. Exit 1 = findings.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
self=':!scripts/publish_check.sh'

fail=0
scan() { # $1=pattern  $2=extra pathspec (optional)
  local hits
  if hits=$(git grep -nIE "$1" -- . "$self" ':!uv.lock' ${2:+"$2"} 2>/dev/null); then
    echo "publish_check: FAIL — pattern '$1':"; echo "$hits"; fail=1
  fi
}

# Generic patterns that must never appear in ANY tracked file.
scan '/home/[a-z][a-z0-9_-]*'                                   # absolute home path
scan '[a-z0-9._%+-]+@(proton\.me|gmail\.com|googlemail\.com)'   # personal email providers
scan '192\.168\.[0-9]+\.[0-9]+'                                 # LAN IP
scan '100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+'  # tailscale CGNAT
scan 'ssh-(rsa|ed25519|ecdsa) AAAA'                            # SSH public key

# Current machine hostname must not leak.
host=$(hostname 2>/dev/null || true)
[ -n "$host" ] && [ "$host" != localhost ] && scan "$(printf '%s' "$host")"

# Personal strings from the gitignored local file. The real name is allowed ONLY in
# LICENSE, so these patterns exclude it.
if [ -f .publish-check.local ]; then
  while IFS= read -r p; do
    [ -n "$p" ] && [ "${p:0:1}" != '#' ] && scan "$p" ':!LICENSE'
  done < .publish-check.local
fi

[ "$fail" -eq 0 ] && echo "publish_check: OK — no personal/internal references in tracked files"
exit "$fail"
