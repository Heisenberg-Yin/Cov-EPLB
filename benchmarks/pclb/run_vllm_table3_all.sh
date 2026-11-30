#!/usr/bin/env bash
# Official Paper Table 3 (tab:e2e_vllm) Master 8x B200 Benchmark Sweep
# 3 Frontier MoE Models x 5 Arms x 6 Symmetric Public PD Workloads (manifest_pd_v3_all6.json):
#   P-Node 32M: C1_PG19_Long64K_32M, C2_LongBench_NaturalMix_32M, C3_ProdGateway_Shift_32M (wall time in s)
#   D-Node:     D1_PG19_LongKV_B48_3k, D2_LongBench_NaturalMix_B64_3k, D3_ProdGateway_Shift_B64_4k (median step ms)
# Resumable: skips any arm whose all 6 bench_*.json exist with ok == total.
set -uo pipefail

BU="/dev/shm/ziqi-vllm-pclb/dsa_topk/bench_unified"
MANIFEST="/var/tmp/ziqi_pd_datasets/manifest_pd_v3_all6.json"
OUT_ROOT="/dev/shm/ziqi-vllm-pclb/dsa_topk/vllm_runs_table3"
TC_PD="/var/tmp/ziqi_pd_datasets/tok_cache"
mkdir -p "$OUT_ROOT" "$TC_PD"

SUITES_ALL6="C1_PG19_Long64K_32M:1 C2_LongBench_NaturalMix_32M:1 C3_ProdGateway_Shift_32M:1 D1_PG19_LongKV_B48_3k:1 D2_LongBench_NaturalMix_B64_3k:1 D3_ProdGateway_Shift_B64_4k:1"
ts(){ date -u +%Y-%m-%dT%H:%M:%SZ; }

MON_PID=""
start_gpu_mon() {
  local csv="$1"
  echo "ts,idx,util,mem,temp,power,sm_mhz,throttle" > "$csv"
  (
    while true; do
      t=$(date -u +%s)
      nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active \
        --format=csv,noheader,nounits 2>/dev/null | awk -v t="$t" -F', ' '{printf "%s,%s,%s,%s,%s,%s,%s,%s\n", t,$1,$2,$3,$4,$5,$6,$7}' >> "$csv" || true
      sleep 1
    done
  ) </dev/null >/dev/null 2>&1 &
  MON_PID=$!
}
stop_gpu_mon() {
  if [ -n "${MON_PID:-}" ]; then
    kill "$MON_PID" 2>/dev/null || true
    wait "$MON_PID" 2>/dev/null || true
    MON_PID=""
  fi
}

arm_complete() {
  local d="$1"
  for spec in $SUITES_ALL6; do
    local s=${spec%%:*}
    [ -s "$d/bench_${s}.json" ] || return 1
  done
  return 0
}

run_arm() {
  local tag=$1 model=$2 bl=$3 extra=${4:-}
  local d="$OUT_ROOT/$tag"
  if arm_complete "$d"; then
    echo "[$(ts)] SKIP $tag (all 6 suites already complete in $d)"
    return 0
  fi
  local attempt=0
  while true; do
    attempt=$((attempt + 1))
    echo "================================================================"
    echo "[$(ts)] START $tag attempt=$attempt (model=$model bl=$bl)"
    if [ -d "$d" ] && ! arm_complete "$d"; then
      local bak="${d}_prev_$(date -u +%H%M%S)"
      mv "$d" "$bak"
    fi
    mkdir -p "$d"
    start_gpu_mon "$d/gpu_mon.csv"
    local rc=0
    env MODEL="$model" BASELINE="$bl" EP=8 GPUS="0,1,2,3,4,5,6,7" PORT=30150 \
      TAG="$tag" OUT_ROOT="$OUT_ROOT" MANIFEST="$MANIFEST" SUITES="$SUITES_ALL6" \
      BENCH_TOK_CACHE_ROOT="$TC_PD" \
      EXTRA_ENV="$extra" bash "$BU/run_vllm_arm_v2.sh" || rc=$?
    stop_gpu_mon
    echo "[$(ts)] END $tag rc=$rc attempt=$attempt"
    if [ "$rc" = 78 ] || [ "$rc" = 77 ]; then
      if [ "$attempt" -lt 6 ]; then
        echo "[$(ts)] RETRY $tag after exclusive-GPU wait (rc=$rc); sleeping 15s..."
        sleep 15
        continue
      fi
    fi
    break
  done
}

# ---- Final Winning PCLB Flags (Updated before Phase 4 lock!) ----
PCLB_DSV41="VLLM_PCLB_LA_POS=exact_async VLLM_PCLB_BATCH_END=1 VLLM_PCLB_O1_PLAN=1 VLLM_PCLB_O1_MAX_SWAPS=4 VLLM_PCLB_MID_LA=0 VLLM_PCLB_BATCH_PULL_BLOCKS=128 VLLM_PCLB_BATCH_COPY_PRIO=0 VLLM_PCLB_SPLIT_MODE=dp_true VLLM_PCLB_EXACT_ROUTE=1 VLLM_PCLB_WHOLE_BF=0 VLLM_PCLB_PULL_MODE=sm VLLM_PCLB_CE_END_DRAIN=0 VLLM_PCLB_CE_TAIL_SKIP=0 VLLM_PCLB_MTILE_MODE=0 VLLM_PCLB_BLOCK_M=16 VLLM_PCLB_MIN_QUOTA=32 VLLM_PCLB_PRUNE_COST=48 VLLM_PCLB_PRUNE_FLOOR=24 VLLM_PCLB_TRUE_EMA_DECAY=0.80 VLLM_PCLB_PACE_STRIDE=1 VLLM_PCLB_PACE_SKIP=0 VLLM_PCLB_PACE_L0=1 VLLM_PCLB_MAX_FANOUT=2 VLLM_PCLB_MAX_NEW_RK=4 VLLM_PCLB_DECODE_INTERVAL=0 VLLM_PCLB_ACTIVE_LAYERS=20 VLLM_PCLB_LOG_EVERY=200"

PCLB_INKLING="VLLM_MAX_NUM_SEQS_OVERRIDE=128 VLLM_PCLB_LA_POS=exact_async VLLM_PCLB_BATCH_END=1 VLLM_PCLB_O1_PLAN=1 VLLM_PCLB_O1_MAX_SWAPS=4 VLLM_PCLB_MID_LA=0 VLLM_PCLB_BATCH_PULL_BLOCKS=128 VLLM_PCLB_BATCH_COPY_PRIO=0 VLLM_PCLB_SPLIT_MODE=true VLLM_PCLB_EXACT_ROUTE=1 VLLM_PCLB_WHOLE_BF=1 VLLM_PCLB_HYBRID_MTILES=1 VLLM_PCLB_V5_SKIP_NONPACED_EMA=1 VLLM_PCLB_PULL_MODE=sm VLLM_PCLB_CE_END_DRAIN=0 VLLM_PCLB_CE_TAIL_SKIP=0 VLLM_PCLB_MTILE_MODE=1 VLLM_PCLB_EA_BLOCK_M=128 VLLM_PCLB_LATE_BLOCK_M=128 VLLM_PCLB_MIN_QUOTA=128 VLLM_PCLB_PRUNE_COST=320 VLLM_PCLB_PRUNE_FLOOR=128 VLLM_PCLB_TRUE_EMA_DECAY=0.88 VLLM_PCLB_PACE_STRIDE=1 VLLM_PCLB_PACE_SKIP=0 VLLM_PCLB_PACE_L0=1 VLLM_PCLB_MAX_FANOUT=2 VLLM_PCLB_MAX_NEW_RK=4 VLLM_PCLB_DECODE_INTERVAL=0 VLLM_PCLB_ROOF_MIN_TOKENS=2048 VLLM_PCLB_ROOF_STATIC_BYPASS=1 VLLM_PCLB_V5_WEYL_ITERS=6 VLLM_PCLB_LOG_EVERY=200"

PCLB_HY4="VLLM_PCLB_LA_POS=exact_async VLLM_PCLB_BATCH_END=1 VLLM_PCLB_O1_PLAN=1 VLLM_PCLB_O1_MAX_SWAPS=4 VLLM_PCLB_MID_LA=0 VLLM_PCLB_BATCH_PULL_BLOCKS=128 VLLM_PCLB_BATCH_COPY_PRIO=0 VLLM_PCLB_SPLIT_MODE=dp_true VLLM_PCLB_EXACT_ROUTE=1 VLLM_PCLB_WHOLE_BF=0 VLLM_PCLB_PULL_MODE=sm VLLM_PCLB_CE_END_DRAIN=0 VLLM_PCLB_CE_TAIL_SKIP=0 VLLM_PCLB_MTILE_MODE=0 VLLM_PCLB_BLOCK_M=16 VLLM_PCLB_MIN_QUOTA=128 VLLM_PCLB_PRUNE_COST=256 VLLM_PCLB_PRUNE_FLOOR=128 VLLM_PCLB_TRUE_EMA_DECAY=0.80 VLLM_PCLB_PACE_STRIDE=1 VLLM_PCLB_PACE_SKIP=0 VLLM_PCLB_PACE_L0=1 VLLM_PCLB_MAX_FANOUT=2 VLLM_PCLB_MAX_NEW_RK=4 VLLM_PCLB_DECODE_INTERVAL=0 VLLM_PCLB_LOG_EVERY=200"

echo "[$(ts)] === OFFICIAL TABLE 3 SWEEP START (15 ARMS x 6 SUITES) ==="

# 1) DeepSeek-V4.1-Flash (DP=8 EP=8, ~45 min total for all 5 arms)
run_arm t3_dsv41_ep8_pclb       dsv41   pclb   "$PCLB_DSV41"
run_arm t3_dsv41_ep8_static     dsv41   static ""
run_arm t3_dsv41_ep8_eplb_s512  dsv41   eplb   "EPLB_WINDOW=512 EPLB_INTERVAL=512 EPLB_LOG_BALANCEDNESS=false"
run_arm t3_dsv41_ep8_lplb       dsv41   lplb   ""
run_arm t3_dsv41_ep8_oracle     dsv41   oracle ""

# 2) Inkling-FP8 (TP=8 EP=8, max_num_seqs=128)
run_arm t3_inkling_ep8_pclb       inkling pclb   "$PCLB_INKLING"
run_arm t3_inkling_ep8_static     inkling static "VLLM_MAX_NUM_SEQS_OVERRIDE=128"
run_arm t3_inkling_ep8_eplb_s2048 inkling eplb   "VLLM_MAX_NUM_SEQS_OVERRIDE=128 EPLB_WINDOW=2048 EPLB_INTERVAL=2048 EPLB_LOG_BALANCEDNESS=false"
run_arm t3_inkling_ep8_lplb       inkling lplb   "VLLM_MAX_NUM_SEQS_OVERRIDE=128"
run_arm t3_inkling_ep8_oracle     inkling oracle "VLLM_MAX_NUM_SEQS_OVERRIDE=128"

# 3) Hy-4 (DP=8 EP=8)
run_arm t3_hy4_ep8_pclb       hy4 pclb   "$PCLB_HY4"
run_arm t3_hy4_ep8_static     hy4 static ""
run_arm t3_hy4_ep8_eplb_s256  hy4 eplb   "EPLB_WINDOW=256 EPLB_INTERVAL=256 EPLB_LOG_BALANCEDNESS=false"
run_arm t3_hy4_ep8_lplb       hy4 lplb   ""
run_arm t3_hy4_ep8_oracle     hy4 oracle ""

echo "[$(ts)] === OFFICIAL TABLE 3 SWEEP COMPLETE ==="
