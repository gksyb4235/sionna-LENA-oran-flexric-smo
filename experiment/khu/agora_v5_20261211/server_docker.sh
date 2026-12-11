#!/usr/bin/env bash
set -euo pipefail
package="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$package/../../.." && pwd)"
mode="${1:---launch}"
shift || true
case "$mode" in --launch|--preflight) ;; *) echo 'Use --launch or --preflight' >&2; exit 2;; esac
cache="$(realpath "${RQ3_CACHE_SOURCE:-$HOME/xapp_conflict_experiments/inputs/scenarios/khu-real/ret_caches}")"
output="${AGORA_OUTPUT:-$HOME/xapp_conflict_experiments/agora_v5_20261211/Server}"
mkdir -p "$output"
output="$(realpath "$output")"
args=(run --init --network none --read-only --cap-drop ALL --security-opt no-new-privileges
 --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,nosuid,nodev,size=256m
 --mount "type=bind,src=$repo,dst=/bundle,readonly"
 --mount "type=bind,src=$cache,dst=/cache_source,readonly"
 --mount "type=bind,src=$output,dst=/results"
 -e AGORA_DOCKER=1 -e AGORA_NS3_ROOT=/opt/agora -e AGORA_OUTPUT=/results
 --cpus "${AGORA_CPUS:-28}" --entrypoint python3)
if [[ -n "${AGORA_MEMORY:-}" ]]; then args+=(--memory "$AGORA_MEMORY" --memory-swap "$AGORA_MEMORY"); fi
if [[ -n "${AGORA_CPUSET:-}" ]]; then args+=(--cpuset-cpus "$AGORA_CPUSET"); fi
if [[ "$mode" == --launch ]]; then
 args+=(-d --name "${AGORA_NAME:-agora-v5-server}")
 mode=--execute
else
 args+=(--rm)
fi
exec docker "${args[@]}" "${RQ3_IMAGE:-agora-rq3:cpu-v1}" \
 /bundle/experiment/khu/agora_v5_20261211/tools/run_bundle.py Server "$mode" "$@"
