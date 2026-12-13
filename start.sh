#!/usr/bin/env bash
# Convenience launcher: build if needed, then open ArkForge.
set -eu
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [ ! -x bin/arkforge-core ]; then
  make -s
fi
exec python3 server/app.py "$@"
