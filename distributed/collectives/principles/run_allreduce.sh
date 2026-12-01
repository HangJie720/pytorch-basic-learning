#!/usr/bin/env bash
# Flexible AllReduce smoke (default 2 GPUs).
#   ./run_allreduce.sh
#   NPROC_PER_NODE=4 ./run_allreduce.sh --N 4096 --dtype float16

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29600}"

torchrun \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  case_allreduce.py \
  "$@"
