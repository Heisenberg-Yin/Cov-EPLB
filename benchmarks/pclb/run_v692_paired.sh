#!/usr/bin/env bash
# PCLB v6.9.2 critical-path removal: same-window paired benchmark on exclusive 8x B200 (Inkling-FP8 16M C1/C2/C3).
#   D3e control (first & last, brackets host drift) vs
#   v692_acd_s6   : candidate 1 + (A) GPU-direct flags/range jobs + (C) lock-free commit + (D) async calib (MID_LOCAL=0, 6 CTA)
#   v692_abcd_s6  : candidate 1 + (B) TP-local 128-row GEMM (24 CTA) + A + C + D (isolates B vs SM wave spill)
#   v692_acd_s20  : candidate 2 (3 coarse ckpts) + A + C + D (MID_LOCAL=0)
# All arms run the GPU-event step-span probe (identical methodology; lock-free C has 0 per-layer wait events).
set -uo pipefail

BU="/dev/shm/ziqi-vllm-pclb/dsa_topk/bench_unified"
MANIFEST="/var/tmp/ziqi_pd_datasets/manifest_pd_natural_v3.json"
OUT_ROOT="/dev/shm/ziqi-vllm-pclb/dsa_topk/vllm_runs_v692"
TC_PD="/var/tmp/ziqi_pd_datasets/tok_cache"
mkdir -p "$OUT_ROOT/probe" "$TC_PD"

SUITES_16M="C1_PG19_Long64K_16M:1 C2_LongBench_NaturalMix_16M:1 C3_ProdGateway_Shift_16M:1"
ts(){ date -u +%Y-%m-%dT%H:%M:%SZ; }

BASE_D3E="VLLM_MAX_NUM_SEQS_OVERRIDE=128 VLLM_PCLB_LA_POS=exact_async VLLM_PCLB_BATCH_END=1 VLLM_PCLB_O1_PLAN=1 VLLM_PCLB_O1_MAX_SWAPS=4 VLLM_PCLB_BATCH_PULL_BLOCKS=128 VLLM_PCLB_BATCH_COPY_PRIO=0 VLLM_PCLB_SPLIT_MODE=true VLLM_PCLB_EXACT_ROUTE=1 VLLM_PCLB_WHOLE_BF=1 VLLM_PCLB_HYBRID_MTILES=1 VLLM_PCLB_V5_SKIP_NONPACED_EMA=1 VLLM_PCLB_PULL_MODE=sm VLLM_PCLB_CE_END_DRAIN=0 VLLM_PCLB_CE_TAIL_SKIP=0 VLLM_PCLB_MTILE_MODE=1 VLLM_PCLB_EA_BLOCK_M=128 VLLM_PCLB_LATE_BLOCK_M=128 VLLM_PCLB_MIN_QUOTA=128 VLLM_PCLB_PRUNE_COST=320 VLLM_PCLB_PRUNE_FLOOR=128 VLLM_PCLB_TRUE_EMA_DECAY=0.88 VLLM_PCLB_PACE_STRIDE=1 VLLM_PCLB_PACE_SKIP=0 VLLM_PCLB_PACE_L0=1 VLLM_PCLB_MAX_FANOUT=2 VLLM_PCLB_MAX_NEW_RK=4 VLLM_PCLB_DECODE_INTERVAL=0 VLLM_PCLB_ROOF_MIN_TOKENS=2048 VLLM_PCLB_ROOF_STATIC_BYPASS=1 VLLM_PCLB_V5_WEYL_ITERS=6 VLLM_PCLB_LOG_EVERY=200 VLLM_PCLB_STALL_PROBE=1"
MID="VLLM_PCLB_MID_LA=1 VLLM_PCLB_MID_CALIB=1 VLLM_PCLB_MID_POST_MOE=1 VLLM_PCLB_MID_TURNOVER_THR=0.25 VLLM_PCLB_MID_SH_THR=0.85 VLLM_PCLB_MID_DET_LAYERS=2 VLLM_PCLB_MID_START_LAYER=2 VLLM_PCLB_MID_SWAPS=2 VLLM_PCLB_MID_PULL_MODE=ce VLLM_PCLB_MID_CE_SAFE=0 VLLM_PCLB_MID_GAIN=384 VLLM_PCLB_MID_GPU_FLAGS=1 VLLM_PCLB_MID_CAL_ASYNC=1 VLLM_PCLB_MID_COMMIT=lockfree"

run_one() {
  local tag="$1" extra="$2"
  echo "================================================================"
  echo "[$(ts)] START $tag"
  mkdir -p "$OUT_ROOT/$tag"
  local rc=0
  env MODEL=inkling BASELINE=pclb EP=8 GPUS="0,1,2,3,4,5,6,7" PORT=30150 \
    TAG="$tag" OUT_ROOT="$OUT_ROOT" MANIFEST="$MANIFEST" SUITES="$SUITES_16M" \
    BENCH_TOK_CACHE_ROOT="$TC_PD" \
    EXTRA_ENV="$extra VLLM_PCLB_PROBE_DIR=$OUT_ROOT/probe/$tag" bash "$BU/run_vllm_arm_v2.sh" || rc=$?
  echo "[$(ts)] END $tag rc=$rc"
}

echo "[$(ts)] === PCLB v6.9.2 PAIRED BENCHMARK START ==="
run_one v692_d3e_a     "$BASE_D3E VLLM_PCLB_MID_LA=0 VLLM_PCLB_MID_TURNOVER_THR=0.25"
run_one v692_acd_s6    "$BASE_D3E $MID VLLM_PCLB_MID_LOCAL=0 VLLM_PCLB_MID_STRIDE=6"
run_one v692_abcd_s6   "$BASE_D3E $MID VLLM_PCLB_MID_LOCAL=1 VLLM_PCLB_MID_STRIDE=6"
run_one v692_acd_s20   "$BASE_D3E $MID VLLM_PCLB_MID_LOCAL=0 VLLM_PCLB_MID_STRIDE=20"
run_one v692_d3e_b     "$BASE_D3E VLLM_PCLB_MID_LA=0 VLLM_PCLB_MID_TURNOVER_THR=0.25"
echo "[$(ts)] === PCLB v6.9.2 PAIRED BENCHMARK COMPLETE ==="
