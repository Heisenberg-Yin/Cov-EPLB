#!/usr/bin/env bash
# CPU placement A/B for the default PCLB configuration on Inkling-FP8 (TP=8),
# wall clock only (no probes, no profiler). Arm kinds:
#   pinned   BENCH_WORKER_CPUS / BENCH_FRONTEND_CPUS passed to run_vllm_arm_v2.sh
#            (which also turns off vLLM's automatic NUMA binding)
#   default  both unset: vLLM's default placement from an unrestricted launcher
#            (automatic NUMA binding of each worker to its GPU's node, if available)
#   unbound  both unset plus --no-numa-bind: workers float over all CPUs
# The runner resets its own CPU affinity to all online CPUs first, so default
# and unbound arms do not inherit the affinity of the shell that started it.
# The default order is a palindrome, so a linear drift over the run affects
# every arm kind equally.
#
#   BENCH_WORKER_CPUS="..." BENCH_FRONTEND_CPUS="..." RUN_TAG=<new name> \
#     [SUITES="C1_PG19_Long64K_16M:1 ..."] [ARMS="pinned default default pinned"] \
#     [OUT_ROOT=...] run_cpu_pinning_ab.sh
set -uo pipefail

: "${BENCH_WORKER_CPUS:?set BENCH_WORKER_CPUS (README: CPU/NUMA pinning)}"
: "${BENCH_FRONTEND_CPUS:?set BENCH_FRONTEND_CPUS (README: CPU/NUMA pinning)}"
: "${RUN_TAG:?set RUN_TAG to a new name; arm directories are RUN_TAG_<n>_<kind>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARM="$HERE/run_vllm_arm_v2.sh"
MANIFEST=$(realpath -m "${MANIFEST:-/var/tmp/ziqi_pd_datasets/manifest_pd_natural_v3.json}")
OUT_ROOT=$(realpath -m "${OUT_ROOT:-/dev/shm/ziqi-vllm-pclb/dsa_topk/vllm_runs_cpupin}")
TC_PD=$(realpath -m "${TC_PD:-/var/tmp/ziqi_pd_datasets/tok_cache}")
SUITES=${SUITES:-C1_PG19_Long64K_16M:1}
ARMS=${ARMS:-"pinned default default pinned"}
PORT=30150
ts() { date -u +%FT%TZ; }

# Default PCLB configuration (wall-clock runs: no probe, no profiler).
BASE_PCLB_ENV="VLLM_MAX_NUM_SEQS_OVERRIDE=128 VLLM_HTTP_TIMEOUT_KEEP_ALIVE=600 VLLM_PCLB_LA_POS=exact_async VLLM_PCLB_BATCH_END=1 VLLM_PCLB_O1_PLAN=1 VLLM_PCLB_O1_MAX_SWAPS=4 VLLM_PCLB_BATCH_PULL_BLOCKS=128 VLLM_PCLB_BATCH_COPY_PRIO=0 VLLM_PCLB_SPLIT_MODE=true VLLM_PCLB_EXACT_ROUTE=1 VLLM_PCLB_WHOLE_BF=1 VLLM_PCLB_HYBRID_MTILES=1 VLLM_PCLB_V5_SKIP_NONPACED_EMA=1 VLLM_PCLB_PULL_MODE=sm VLLM_PCLB_CE_END_DRAIN=0 VLLM_PCLB_CE_TAIL_SKIP=0 VLLM_PCLB_MTILE_MODE=1 VLLM_PCLB_EA_BLOCK_M=128 VLLM_PCLB_LATE_BLOCK_M=128 VLLM_PCLB_MIN_QUOTA=128 VLLM_PCLB_PRUNE_COST=320 VLLM_PCLB_PRUNE_FLOOR=128 VLLM_PCLB_TRUE_EMA_DECAY=0.88 VLLM_PCLB_PACE_STRIDE=1 VLLM_PCLB_PACE_SKIP=0 VLLM_PCLB_PACE_L0=1 VLLM_PCLB_MAX_FANOUT=2 VLLM_PCLB_MAX_NEW_RK=4 VLLM_PCLB_DECODE_INTERVAL=0 VLLM_PCLB_ROOF_MIN_TOKENS=2048 VLLM_PCLB_ROOF_STATIC_BYPASS=1 VLLM_PCLB_V5_WEYL_ITERS=6 VLLM_PCLB_LOG_EVERY=200 VLLM_PCLB_MID_LA=0"

fail() { echo "[$(ts)] $*" >&2; exit 2; }
for kind in $ARMS; do
  case "$kind" in
    pinned | default | unbound) ;;
    *) fail "ARMS entries must be pinned, default or unbound; got '$kind'" ;;
  esac
done
grep -q "cpu_pinning.sh" "$ARM" || fail "$ARM does not support BENCH_* pinning"
# shellcheck source=cpu_pinning.sh
source "$HERE/cpu_pinning.sh"
bench_pin_validate 8 1 || exit 2
i=0
for kind in $ARMS; do
  i=$((i + 1))
  [ -e "$OUT_ROOT/${RUN_TAG}_${i}_${kind}" ] && fail "$OUT_ROOT/${RUN_TAG}_${i}_${kind} exists; pick a new RUN_TAG"
done

online=$(cat /sys/devices/system/cpu/online)
taskset -cp "$online" $$ >/dev/null || fail "cannot reset CPU affinity to $online"
mkdir -p "$OUT_ROOT" "$TC_PD"
cd "$OUT_ROOT" || exit 1 # neutral cwd: "python -m vllm" must not import a ./vllm tree

run_arm() { # <tag> <kind>
  local tag=$1 kind=$2 extra_args=""
  local -a pin_env=(-u BENCH_WORKER_CPUS -u BENCH_FRONTEND_CPUS -u PCLB_BENCH_PIN_CPUS)
  case "$kind" in
    pinned) pin_env=(-u PCLB_BENCH_PIN_CPUS BENCH_WORKER_CPUS="$BENCH_WORKER_CPUS"
      BENCH_FRONTEND_CPUS="$BENCH_FRONTEND_CPUS") ;;
    unbound) extra_args="--no-numa-bind" ;;
  esac
  echo "================================================================"
  echo "[$(ts)] START $tag ($kind)"
  env "${pin_env[@]}" MODEL=inkling BASELINE=pclb EP=8 GPUS=0,1,2,3,4,5,6,7 PORT=$PORT \
    TAG="$tag" OUT_ROOT="$OUT_ROOT" MANIFEST="$MANIFEST" SUITES="$SUITES" \
    BENCH_TOK_CACHE_ROOT="$TC_PD" EXTRA_ENV="$BASE_PCLB_ENV" EXTRA_ARGS="$extra_args" \
    bash "$ARM"
  local rc=$?
  echo "[$(ts)] END $tag rc=$rc"
  return "$rc"
}

policy=$(numactl --show 2>/dev/null | awk '/^policy:/ {print $2}')
if [ -n "$policy" ] && [ "$policy" != default ]; then
  echo "[$(ts)] WARNING: inherited memory policy '$policy' applies to every arm; start the runner from a shell without numactl" >&2
fi
while pgrep -u "$USER" -f "^bash [^ ]*/run_vllm_arm_v2\.sh|vllm\.entrypoints\.openai\.api_server.*--port $PORT" >/dev/null; do
  sleep 10
done
echo "[$(ts)] === CPU placement A/B ($ARMS; $SUITES) START:" \
  "runner_cpus=$(taskset -cp $$ | sed 's/.*: //') nice=$(nice)" \
  "mempolicy=${policy:-unknown}" \
  "workers=$BENCH_WORKER_CPUS frontend=$BENCH_FRONTEND_CPUS ==="
i=0
for kind in $ARMS; do
  i=$((i + 1))
  run_arm "${RUN_TAG}_${i}_${kind}" "$kind" || {
    rc=$?
    echo "[$(ts)] === CPU placement A/B STOPPED: arm $i ($kind) failed with rc=$rc ==="
    exit "$rc"
  }
done
echo "[$(ts)] === CPU placement A/B COMPLETE ==="
