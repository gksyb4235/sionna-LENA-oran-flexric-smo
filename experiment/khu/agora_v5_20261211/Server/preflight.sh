#!/usr/bin/env bash
set -euo pipefail
package="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$package/server_docker.sh" --preflight "$@"
