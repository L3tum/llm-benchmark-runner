#!/usr/bin/env bash
# Install the exact host-side little-coder checkout used by Pier's adapter.
set -euo pipefail

REVISION="7b271d6c6cb83dac6bf221260f966364c0ced04f"
REPOSITORY="https://github.com/l3tum/little-coder.git"
ROOT="${1:-${LITTLE_CODER_ROOT:-$HOME/.cache/llm-benchmark-runner/little-coder/$REVISION}}"

if ! command -v node >/dev/null 2>&1; then
  echo "Node.js $(node --version 2>/dev/null || echo missing) is required (>=22.19.0)" >&2
  exit 1
fi
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'; then
  echo "little-coder requires Python >=3.12; found $(python3 --version 2>&1)" >&2
  exit 1
fi
NODE_VERSION="$(node --version)"
if ! python3 - "$NODE_VERSION" <<'PY'
import re
import sys
match = re.search(r"(\d+)\.(\d+)\.(\d+)", sys.argv[1])
raise SystemExit(0 if match and tuple(map(int, match.groups())) >= (22, 19, 0) else 1)
PY
then
  echo "little-coder requires Node >=22.19.0; found $NODE_VERSION" >&2
  exit 1
fi

if [ ! -e "$ROOT/.git" ]; then
  if [ -e "$ROOT" ]; then
    echo "Refusing to replace non-Git path $ROOT" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$ROOT")"
  git clone --quiet "$REPOSITORY" "$ROOT"
fi

git -C "$ROOT" fetch --quiet --depth 1 origin "$REVISION"
git -C "$ROOT" checkout --quiet --detach "$REVISION"
ACTUAL="$(git -C "$ROOT" rev-parse HEAD)"
if [ "$ACTUAL" != "$REVISION" ]; then
  echo "little-coder resolved $ACTUAL, expected $REVISION" >&2
  exit 1
fi
npm --prefix "$ROOT" ci
printf 'Installed little-coder %s at %s\n' "$REVISION" "$ROOT"
