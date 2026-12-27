#!/usr/bin/env bash
# Launch NemoChonk-Flash-422B-A24B-Preview FITQ 2.0 (3.5 bpw) at TP=4 on spark5..spark8.
# Weights (~170 GiB total, ~46 GiB/rank) are exported read-only over ConnectX-7 NFSv4.2
# from spark5 (:2053) to spark6, spark7, and spark8.
# Defaults: FP8 KV+Idx cache, 1M context, 5M pooled KV tokens (20480 pages), 8 concurrent slots.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
export FITQ="${FITQ:-1}"
export TP="${TP:-4}"
export MEM_NEED_GIB="${MEM_NEED_GIB:-92}"
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-1048576}"
export MAX_SLOTS="${MAX_SLOTS:-8}"
export HTTP_WORKERS="${HTTP_WORKERS:-8}"
export MAX_BATCH="${MAX_BATCH:-10240}"
export NC_KV_POOL_PAGES="${NC_KV_POOL_PAGES:-20480}"
exec "${ROOT}/start-flash-tp4.sh" "$@"
