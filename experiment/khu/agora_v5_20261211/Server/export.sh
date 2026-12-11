#!/usr/bin/env bash
set -euo pipefail
package="$(cd "$(dirname "$0")/.." && pwd)"
exec python3 "$package/tools/run_bundle.py" Server --export "$@"
