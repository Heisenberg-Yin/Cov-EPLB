#!/usr/bin/env bash
set -uo pipefail
BU="/dev/shm/ziqi-megaflux-20261122/dsa_topk/bench_unified"
PD_MANIFEST="/var/tmp/ziqi_pd_datasets/manifest_pd_large.json"
PD_ROOT="/dev/shm/ziqi-megaflux-20261122/dsa_topk/vllm_runs_pd_large"
TC_PD="/var/tmp/ziqi_pd_datasets/tok_cache"
mkdir -p "$PD_ROOT" "$TC_PD"

# P-Node Batched Prefill ONLY (4 large suites = 167.8M tokens)
SUITES_PD_PREFILL="PD_P1_CodeRepo_32M:1 PD_P2_MathCoT_32M:1 PD_P3_PG19_32M:1 PD_P4_MultiDomShift_64M:1"

ts(){ date -u +%Y-%m-%dT%H:%M:%SZ; }

run_arm() {
  local out_root=$1 manifest=$2 suites=$3 tag=$4 model=$5 bl=$6 extra=${7:-} tok_cache=${8:-}
  local attempt=0
  while true; do
    attempt=$((attempt + 1))
    echo "================================================================"
    echo "[$(ts)] START $tag attempt=$attempt (model=$model bl=$bl manifest=$(basename "$manifest") extra=$extra)"
    local d="$out_root/$tag"
    if [ -d "$d" ]; then
      local bak="${d}_prev_$(date -u +%H%M%S)"
      echo "[$(ts)] Archiving $d -> $bak"
      mv "$d" "$bak"
    fi
    local rc=0
    env MODEL="$model" BASELINE="$bl" EP=8 GPUS="0,1,2,3,4,5,6,7" PORT=30150 \
      TAG="$tag" OUT_ROOT="$out_root" MANIFEST="$manifest" SUITES="$suites" \
      BENCH_TOK_CACHE_ROOT="${tok_cache:-$TC_PD}" \
      EXTRA_ENV="$extra" bash "$BU/run_vllm_arm_v2.sh" || rc=$?
    echo "[$(ts)] END $tag rc=$rc attempt=$attempt"
    if [ "$rc" = 78 ] || [ "$rc" = 77 ]; then
      if [ "$attempt" -lt 4 ]; then
        echo "[$(ts)] RETRY $tag after non-exclusive GPU interference (rc=$rc); waiting 15s ..."
        sleep 15
        continue
      fi
    fi
    break
  done
}

echo "[$(ts)] === EXCLUSIVE 8-GPU LARGE PD P-NODE PREFILL + EPLB {256,512,1024,2048,4096} ASYNC SWEEP ==="

# Phase 1: DeepSeek-V4.1-Flash -> IMMEDIATELY run clean zero-logging EPLB {256,512,1024,2048,4096} (PCLB already done!), then Static/LPLB/Oracle
for S in 512 1024 2048 4096 256; do
  run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" "pd_dsv41_ep8_eplb_s${S}" dsv41 eplb "EPLB_WINDOW=${S} EPLB_INTERVAL=${S} EPLB_LOG_BALANCEDNESS=false" "$TC_PD"
done
run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" pd_dsv41_ep8_static     dsv41 static "" "$TC_PD"
run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" pd_dsv41_ep8_lplb       dsv41 lplb   "" "$TC_PD"
run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" pd_dsv41_ep8_oracle     dsv41 oracle "" "$TC_PD"

# Phase 2: Inkling-FP8 -> PCLB + full EPLB async sweep {256,512,1024,2048,4096} + Static/LPLB/Oracle
run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" pd_inkling_ep8_pclb     inkling pclb   "VLLM_MAX_NUM_SEQS_OVERRIDE=128 VLLM_PCLB_LOG_EVERY=500" "$TC_PD"
for S in 256 512 1024 2048 4096; do
  run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" "pd_inkling_ep8_eplb_s${S}" inkling eplb "VLLM_MAX_NUM_SEQS_OVERRIDE=128 EPLB_WINDOW=${S} EPLB_INTERVAL=${S} EPLB_LOG_BALANCEDNESS=false" "$TC_PD"
done
run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" pd_inkling_ep8_static   inkling static "VLLM_MAX_NUM_SEQS_OVERRIDE=128" "$TC_PD"
run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" pd_inkling_ep8_lplb     inkling lplb   "VLLM_MAX_NUM_SEQS_OVERRIDE=128" "$TC_PD"
run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" pd_inkling_ep8_oracle   inkling oracle "VLLM_MAX_NUM_SEQS_OVERRIDE=128" "$TC_PD"

# Phase 3: HY-4 -> PCLB + full EPLB async sweep {256,512,1024,2048,4096} + Static/LPLB/Oracle
run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" pd_hy4_ep8_pclb         hy4 pclb   "VLLM_PCLB_LOG_EVERY=200" "$TC_PD"
for S in 256 512 1024 2048 4096; do
  run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" "pd_hy4_ep8_eplb_s${S}" hy4 eplb "EPLB_WINDOW=${S} EPLB_INTERVAL=${S} EPLB_LOG_BALANCEDNESS=false" "$TC_PD"
done
run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" pd_hy4_ep8_static       hy4 static "" "$TC_PD"
run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" pd_hy4_ep8_lplb         hy4 lplb   "" "$TC_PD"
run_arm "$PD_ROOT" "$PD_MANIFEST" "$SUITES_PD_PREFILL" pd_hy4_ep8_oracle       hy4 oracle "" "$TC_PD"

echo "[$(ts)] === EXCLUSIVE 8-GPU LARGE PD P-NODE PREFILL + EPLB SWEEP COMPLETE ==="
