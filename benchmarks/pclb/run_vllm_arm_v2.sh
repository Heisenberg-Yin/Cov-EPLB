#!/bin/bash
# Bulletproof v2 Universal vLLM 0.33 Multi-Model EP8 / EP4 Arm Runner (host venv: vllm-pr65920-20261105).
# Enforces STRICT exclusive 8-GPU ownership before and throughout every single benchmark suite!
# If a transient foreign GPU job appears, waits cleanly and retries ONLY the affected suite without reloading 475GB weights.
# Optional CPU pinning via BENCH_WORKER_CPUS / BENCH_FRONTEND_CPUS (unset by default); see cpu_pinning.sh.
set -uo pipefail

MODEL=${MODEL:?MODEL required}
BASELINE=${BASELINE:?BASELINE required}
EP=${EP:-8}
GPUS=${GPUS:-"0,1,2,3,4,5,6,7"}
PORT=${PORT:-30150}
TAG=${TAG:-"vllm_${MODEL}_ep${EP}_${BASELINE}"}
SUITES=${SUITES:-"WL1a_mrcr_128k:2 WL1b_code_128k:2 WL3a_waves_2dom:2 WL3b_waves_8dom:2 WL4_short_mix_8dom:2 WL5b_decode_64k:2 WL5c_batch_decode_b128:2"}
MEM_FRAC=${MEM_FRAC:-0.86}
EXTRA_ENV=${EXTRA_ENV:-""}
EXTRA_ARGS=${EXTRA_ARGS:-""}
EXCLUSIVE_WAIT_S=${EXCLUSIVE_WAIT_S:-7200}
MAX_SUITE_RETRIES=${MAX_SUITE_RETRIES:-5}
for _kv in $EXTRA_ENV; do export "$_kv"; done

PY="/data01/home/ziqi.yin/vllm-pr65920-20261105/venv/bin/python"
BU="/dev/shm/ziqi-vllm-pclb/dsa_topk/bench_unified"
OUT_ROOT=${OUT_ROOT:-"/dev/shm/ziqi-vllm-pclb/dsa_topk/vllm_runs"}
MANIFEST=${MANIFEST:-"$BU/manifest.json"}
OUT="$OUT_ROOT/$TAG"
LOGDIR="$OUT/logs"
mkdir -p "$LOGDIR"
ts() { date -u +%FT%TZ; }

find_foreign_gpu_pids() {
  local allow_sid="${1:-}"
  local line pid mem pname uid sid cmd
  while IFS=, read -r pid pname mem; do
    pid=$(echo "$pid" | tr -d '[:space:]')
    [ -z "$pid" ] && continue
    [ -d "/proc/$pid" ] || continue
    uid=$(ps -o user= -p "$pid" 2>/dev/null | tr -d '[:space:]')
    sid=$(ps -o sid= -p "$pid" 2>/dev/null | tr -d '[:space:]')
    [ -z "$uid" ] && continue
    if [ -n "$allow_sid" ] && [ "$uid" = "$USER" ] && [ "$sid" = "$allow_sid" ]; then
      continue
    fi
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | head -c 120)
    echo "pid=$pid user=$uid sid=$sid mem=$(echo "$mem" | xargs) cmd=$cmd"
  done < <(nvidia-smi -i "$GPUS" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
}

wait_for_exclusive_gpus() {
  local allow_sid="${1:-}" label="${2:-$TAG}"
  local wt0=$(date +%s) clean_streak=0 had_wait=0 f el
  while true; do
    f=$(find_foreign_gpu_pids "$allow_sid")
    if [ -z "$f" ]; then
      if [ "$had_wait" -eq 0 ]; then
        return 0
      fi
      clean_streak=$((clean_streak + 1))
      if [ "$clean_streak" -ge 2 ]; then
        echo "[$(ts)] EXCLUSIVE_RESTORED $label after $(( $(date +%s) - wt0 ))s"
        return 0
      fi
      sleep 5
      continue
    fi
    had_wait=1
    clean_streak=0
    el=$(( $(date +%s) - wt0 ))
    if [ "$el" -ge "$EXCLUSIVE_WAIT_S" ]; then
      echo "[$(ts)] ABORT $label: target GPUs ($GPUS) not exclusive after ${el}s: $f"
      return 77
    fi
    echo "[$(ts)] WAIT_EXCLUSIVE $label (${el}s/${EXCLUSIVE_WAIT_S}s): $f"
    sleep 15
  done
}

RED=$(( EP * 2 ))
DP_SIZE="$EP"
TP_SIZE=1
MAX_MODEL_LEN=262144
MAX_NUM_SEQS=128
MODEL_EXTRA_ARGS=""
FORCE_FP8_DG=0

case "$MODEL" in
  dsv41)      MODEL_PATH="/data01/home/ziqi.yin/models/DeepSeek-V4.1-Flash"; TP_SIZE="${VLLM_TP_OVERRIDE:-1}"; DP_SIZE="${VLLM_DP_OVERRIDE:-$EP}"; MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS_OVERRIDE:-256}"; MODEL_EXTRA_ARGS="--moe-backend ${VLLM_MOE_BACKEND_OVERRIDE:-deep_gemm_mega_moe}" ;;
  glm53flash) MODEL_PATH="/data03/phil.shen/glm53_flash/hf_fp8"; MODEL_EXTRA_ARGS="--moe-backend deep_gemm"; FORCE_FP8_DG=1 ;;
  hy4)
    MODEL_PATH="/dev/shm/ziqi-vllm-pclb/hy4_text"
    TP_SIZE="${VLLM_TP_OVERRIDE:-1}"
    DP_SIZE="${VLLM_DP_OVERRIDE:-$EP}"
    MAX_MODEL_LEN=135168
    MAX_NUM_SEQS=128
    MEM_FRAC=${MEM_FRAC_OVERRIDE:-0.92}
    MODEL_EXTRA_ARGS="--dtype bfloat16 --attention-backend FLASHMLA_SPARSE --moe-backend deep_gemm --disable-flashinfer-autotune"
    FORCE_FP8_DG=1
    ;;
  glm52)      MODEL_PATH="/data07/glm5-fp8-official"; MODEL_EXTRA_ARGS="--moe-backend deep_gemm"; FORCE_FP8_DG=1 ;;
  inkling)
    MODEL_PATH="/var/tmp/ziqi_models/Inkling-FP8-block"
    TP_SIZE="$EP"
    DP_SIZE=1
    MEM_FRAC=${MEM_FRAC_OVERRIDE:-0.92}
    MAX_MODEL_LEN=135168
    MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS_OVERRIDE:-64}"
    MODEL_EXTRA_ARGS="--language-model-only"
    FORCE_FP8_DG=1
    ;;
  mistral3)   MODEL_PATH="${MISTRAL3_PATH:-/var/tmp/ziqi_models/Mistral-Large-3-675B}"; MODEL_EXTRA_ARGS="--moe-backend deep_gemm"; FORCE_FP8_DG=1 ;;
  *) echo "Unknown MODEL=$MODEL" >&2; exit 2 ;;
esac

# shellcheck source=cpu_pinning.sh
source "$(dirname "${BASH_SOURCE[0]}")/cpu_pinning.sh"
bench_pin_validate "$TP_SIZE" "$DP_SIZE" || exit 2
bench_pin_frontend || exit 2

wait_for_exclusive_gpus "" "$TAG:prelaunch" || exit 77

VLLM_ARGS=(
  --model "$MODEL_PATH"
  --trust-remote-code
  --host 127.0.0.1 --port "$PORT"
  --data-parallel-size "$DP_SIZE"
  --tensor-parallel-size "$TP_SIZE"
  --enable-expert-parallel
  --gpu-memory-utilization "$MEM_FRAC"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --no-enable-prefix-caching
  --max-num-batched-tokens 8192
  --all2all-backend "${VLLM_A2A:-allgather_reducescatter}"
  --disable-custom-all-reduce
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
)
if [ -n "$MODEL_EXTRA_ARGS" ]; then
  # shellcheck disable=SC2206
  VLLM_ARGS+=($MODEL_EXTRA_ARGS)
fi

BL_ENV=""
case "$BASELINE" in
  static) ;;
  oracle)
    BL_ENV="VLLM_MOE_ROUTING_SIMULATION_STRATEGY=${VLLM_ORACLE_STRATEGY:-round_robin}"
    ;;
  eplb)
    VLLM_ARGS+=(
      --enable-eplb
      --eplb-config "{\"window_size\":${EPLB_WINDOW:-1000},\"step_interval\":${EPLB_INTERVAL:-3000},\"num_redundant_experts\":${RED},\"log_balancedness\":${EPLB_LOG_BALANCEDNESS:-false},\"use_async\":true}"
    )
    ;;
  lplb)
    VLLM_ARGS+=(
      --enable-eplb
      --eplb-config "{\"window_size\":1000,\"step_interval\":99999999,\"num_redundant_experts\":${RED},\"log_balancedness\":false,\"use_async\":false}"
    )
    BL_ENV="VLLM_LPLB=1"
    ;;
  pclb)
    VLLM_ARGS+=(
      --enable-eplb
      --eplb-config "{\"window_size\":1000,\"step_interval\":99999999,\"num_redundant_experts\":${RED},\"log_balancedness\":false,\"use_async\":false}"
    )
    if [ "$MODEL" = "inkling" ]; then
      BL_ENV="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLLM_PCLB=1 SGLANG_JITREP_LA_GEMM_BACKEND=cutlass VLLM_PCLB_KEEP=0.94 VLLM_PCLB_MIN_QUOTA=128 VLLM_PCLB_SWAP_MIN_GAIN=288 VLLM_PCLB_PACE_STRIDE=4 VLLM_PCLB_PACE_SKIP=1 VLLM_PCLB_LATE_BLOCK_M=128 VLLM_PCLB_PULL_BLOCKS=16 VLLM_PCLB_COPY_PRIO=-1 VLLM_PCLB_LA_MODE=inline VLLM_PCLB_EARLY_PULL=0 VLLM_PCLB_PULL_MODE=ce VLLM_PCLB_CE_MODE=async VLLM_PCLB_CE_END_DRAIN=1 VLLM_PCLB_CE_TAIL_SKIP=3 VLLM_PCLB_CE_STREAMS=2 VLLM_PCLB_CE_WARM_STEPS=2 VLLM_PCLB_PULL_GATE=late VLLM_PCLB_LA_SPIN_US=50 VLLM_PCLB_LA_SUB=8 VLLM_PCLB_LA_SMS=2 VLLM_PCLB_DONOR=dual VLLM_PCLB_CONF_DECAY=0.60 VLLM_PCLB_CONF_DECAY_HI=0.85 VLLM_PCLB_CONF_SHRINK=15.0 VLLM_PCLB_CONF_INTERVAL=8 VLLM_PCLB_DECODE_INTERVAL=16 VLLM_PCLB_DECODE_SNAP=snap"
    elif [ "$MODEL" = "hy4" ]; then
      BL_ENV="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLLM_PCLB=1 SGLANG_JITREP_LA_GEMM_BACKEND=cutlass VLLM_PCLB_KEEP=0.93 VLLM_PCLB_MIN_QUOTA=128 VLLM_PCLB_SWAP_MIN_GAIN=160 VLLM_PCLB_PACE_STRIDE=2 VLLM_PCLB_PACE_SKIP=1 VLLM_PCLB_LATE_BLOCK_M=128 VLLM_PCLB_PULL_BLOCKS=16 VLLM_PCLB_COPY_PRIO=-1 VLLM_PCLB_LA_MODE=inline VLLM_PCLB_EARLY_PULL=0 VLLM_PCLB_PULL_MODE=ce VLLM_PCLB_CE_MODE=async VLLM_PCLB_CE_END_DRAIN=1 VLLM_PCLB_CE_TAIL_SKIP=3 VLLM_PCLB_CE_STREAMS=2 VLLM_PCLB_CE_WARM_STEPS=2 VLLM_PCLB_PULL_GATE=late VLLM_PCLB_LA_SPIN_US=50 VLLM_PCLB_LA_SUB=16 VLLM_PCLB_LA_SMS=2 VLLM_PCLB_DONOR=dual VLLM_PCLB_CONF_DECAY=0.60 VLLM_PCLB_CONF_DECAY_HI=0.85 VLLM_PCLB_CONF_SHRINK=15.0 VLLM_PCLB_CONF_INTERVAL=4 VLLM_PCLB_DECODE_INTERVAL=32 VLLM_PCLB_DECODE_SNAP=snap"
    else
      BL_ENV="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLLM_PCLB=1 SGLANG_JITREP_LA_GEMM_BACKEND=cutlass VLLM_PCLB_KEEP=0.92 VLLM_PCLB_MIN_QUOTA=64 VLLM_PCLB_SWAP_MIN_GAIN=128 VLLM_PCLB_PACE_STRIDE=4 VLLM_PCLB_PACE_SKIP=1 VLLM_PCLB_LATE_BLOCK_M=128 VLLM_PCLB_PULL_BLOCKS=16 VLLM_PCLB_COPY_PRIO=-1 VLLM_PCLB_LA_MODE=inline VLLM_PCLB_EARLY_PULL=0 VLLM_PCLB_PULL_MODE=sm VLLM_PCLB_CE_END_DRAIN=0 VLLM_PCLB_CE_TAIL_SKIP=0 VLLM_PCLB_PULL_GATE=late VLLM_PCLB_LA_SPIN_US=50 VLLM_PCLB_LA_SUB=16 VLLM_PCLB_LA_SMS=2 VLLM_PCLB_DONOR=dual VLLM_PCLB_CONF_DECAY=0.60 VLLM_PCLB_CONF_DECAY_HI=0.85 VLLM_PCLB_CONF_SHRINK=15.0 VLLM_PCLB_CONF_INTERVAL=4 VLLM_PCLB_DECODE_INTERVAL=32 VLLM_PCLB_DECODE_SNAP=snap"
    fi
    ;;
  *) echo "Unknown BASELINE=$BASELINE" >&2; exit 2 ;;
esac

if [ -n "$EXTRA_ARGS" ]; then
  # shellcheck disable=SC2206
  VLLM_ARGS+=($EXTRA_ARGS)
fi
# shellcheck disable=SC2207
VLLM_ARGS+=($(bench_pin_vllm_args))

SL="$LOGDIR/$TAG.server.log"
SPID=""
WPID=""
cleanup() {
  bench_pin_workers_stop
  if [ -n "$WPID" ]; then
    kill "$WPID" 2>/dev/null || true
    wait "$WPID" 2>/dev/null || true
    WPID=""
  fi
  echo "[$(ts)] Stopping vLLM $TAG ..."
  if [ -n "$SPID" ]; then
    kill -TERM -- -"$SPID" 2>/dev/null || kill -TERM "$SPID" 2>/dev/null || true
    sleep 3
    kill -9 -- -"$SPID" 2>/dev/null || true
  fi
  pkill -9 -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port $PORT" 2>/dev/null || true
  for i in $(seq 1 30); do
    own_left=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r p; do
      p=$(echo "$p" | tr -d '[:space:]')
      [ -z "$p" ] && continue
      u=$(ps -o user= -p "$p" 2>/dev/null | tr -d '[:space:]')
      [ "$u" = "$USER" ] && echo "$p"
    done | wc -l)
    [ "$own_left" = 0 ] && break
    sleep 2
  done
}
trap cleanup EXIT

export CUDA_VISIBLE_DEVICES="$GPUS"
export CUDA_DEVICE_MAX_CONNECTIONS=32
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_TRITON_COMPAT=1
export VLLM_FORCE_FP8_DEEPGEMM="$FORCE_FP8_DG"
export TMPDIR="/dev/shm/ziqi-vllm-pclb/dsa_topk/sgl_tmp"
export DG_JIT_CACHE_DIR="$TMPDIR/deep_gemm_cache"
export XDG_CACHE_HOME="$TMPDIR/cache"
export TRITON_CACHE_DIR="$TMPDIR/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor_cache"
export VLLM_CACHE_ROOT="$TMPDIR/vllm_cache"
export FLASHINFER_WORKSPACE_BASE="$TMPDIR/flashinfer"
export TORCH_EXTENSIONS_DIR="$TMPDIR/torch_ext"
export CUDA_CACHE_PATH="$TMPDIR/cuda_cache"
export HF_HOME="$TMPDIR/hf_home"
export PYTHONPATH="/dev/shm/ziqi-vllm-pclb/vllm-pclb:/dev/shm/ziqi-vllm-pclb/dsa_topk/sglang-jit/python:${PYTHONPATH:-}"
mkdir -p "$TMPDIR" "$DG_JIT_CACHE_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$FLASHINFER_WORKSPACE_BASE" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$HF_HOME"
for kv in $BL_ENV $EXTRA_ENV; do export "$kv"; done

echo "[$(ts)] Launching vLLM $TAG (MODEL=$MODEL BASELINE=$BASELINE EP=$EP TP=$TP_SIZE DP=$DP_SIZE GPUS=$GPUS PORT=$PORT) ..."
T0=$(date +%s)
setsid "$PY" -m vllm.entrypoints.openai.api_server "${VLLM_ARGS[@]}" > "$SL" 2>&1 &
SPID=$!
bench_pin_workers_start "$SPID"

ready=0
while true; do
  el=$(( $(date +%s) - T0 ))
  if curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q 200; then
    ready=1; break
  fi
  if ! kill -0 "$SPID" 2>/dev/null; then
    echo "[$(ts)] FAIL $TAG: vLLM exited during startup (${el}s)"; tail -n 45 "$SL" 2>/dev/null || true; exit 3
  fi
  [ "$el" -gt 1200 ] && { echo "[$(ts)] FAIL $TAG: startup timeout (${el}s)"; tail -n 30 "$SL" 2>/dev/null || true; exit 3; }
  sleep 5
done
echo "[$(ts)] READY vLLM $TAG in $(( $(date +%s) - T0 ))s! Active GPU compute apps:"
nvidia-smi -i "$GPUS" --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv,noheader
bench_pin_workers_verify "$SPID" || exit 4

# Wait for 100% exclusive 8 GPUs before running sanity / suites (never waste 9-min reload for a 20s transient pytest!)
wait_for_exclusive_gpus "$SPID" "$TAG:ready" || exit 78

# 1-line English coherence sanity check
"$PY" - << PY
import urllib.request, json
try:
    req = urllib.request.Request(
        "http://127.0.0.1:$PORT/v1/completions",
        data=json.dumps({"model": "$MODEL_PATH", "prompt": "The capital of France is", "max_tokens": 8, "temperature": 0.0}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read().decode())
    txt = out["choices"][0]["text"]
    print(f"Sanity('The capital of France is') -> {txt!r}", flush=True)
except Exception as e:
    print(f"Sanity check note: {e}", flush=True)
PY

RC=0
for spec in $SUITES; do
  suite=${spec%%:*}; reps=${spec##*:}
  s_try=0
  while true; do
    s_try=$((s_try + 1))
    wait_for_exclusive_gpus "$SPID" "$TAG:$suite" || { RC=78; break 2; }
    WATCH_FLAG="$LOGDIR/contaminated_${suite}.flag"
    rm -f "$WATCH_FLAG"

    (
      while true; do
        f=$(find_foreign_gpu_pids "$SPID")
        if [ -n "$f" ]; then
          echo "[$(ts)] CONTAMINATED_DURING_SUITE $TAG $suite try=$s_try: $f" >> "$WATCH_FLAG"
          break
        fi
        sleep 2
      done
    ) &
    WPID=$!

    "$PY" "$BU/bench_multimodel.py" \
      --manifest "$MANIFEST" \
      --base-url "http://127.0.0.1:$PORT" \
      --engine vllm \
      --model-path "$MODEL_PATH" \
      --model-tag "$MODEL" \
      --dp-size "$EP" \
      --suite "$suite" \
      --reps "$reps" \
      --tag "$TAG" \
      --out "$OUT/bench_${suite}.json" 2>&1 | tee "$LOGDIR/bench_${suite}.log" | grep -E "^\[|^AGG"
    BRC=${PIPESTATUS[0]}

    kill "$WPID" 2>/dev/null || true
    wait "$WPID" 2>/dev/null || true
    WPID=""

    if [ -s "$WATCH_FLAG" ]; then
      echo "[$(ts)] REJECTING $TAG $suite (try=$s_try/$MAX_SUITE_RETRIES) DUE TO NON-EXCLUSIVE GPU CONTAMINATION:"
      cat "$WATCH_FLAG"
      [ -f "$OUT/bench_${suite}.json" ] && mv "$OUT/bench_${suite}.json" "$OUT/bench_${suite}.json.CONTAMINATED_${s_try}"
      if [ "$s_try" -lt "$MAX_SUITE_RETRIES" ]; then
        echo "[$(ts)] Waiting for exclusive 8 GPUs before retrying ONLY suite $suite ..."
        continue
      fi
      RC=78; break 2
    fi
    [ "$BRC" = 0 ] || { RC=5; break 2; }
    break
  done
done

echo "[$(ts)] DONE vLLM $TAG rc=$RC"
grep -E "VLLM_PCLB|VLLM_LPLB|Using .* MoE" "$SL" 2>/dev/null | tail -n 12 || true
exit "$RC"
