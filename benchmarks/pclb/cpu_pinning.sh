# shellcheck shell=bash
# Optional CPU pinning for benchmark arms, sourced by the arm launchers.
#
#   BENCH_FRONTEND_CPUS  CPU list for the launcher and everything it starts: the
#                        API server, the EngineCore, the GPU workers until they
#                        are pinned, and the warm-up and benchmark clients.
#   BENCH_WORKER_CPUS    One CPU list per GPU worker, ';'-separated in TP-rank
#                        order. All threads of worker r are pinned to entry r as
#                        soon as the worker has set up its GPU (before the model
#                        load) and pinned again once the server is ready.
#
# Both are unset by default: no pinning. CPU lists use taskset syntax, e.g.
# "18,126" or "0-17,26-53". Worker pinning needs a single engine (DP=1) with
# multiprocess TP workers (TP >= 2), and turns off vLLM's automatic NUMA binding
# (--no-numa-bind) so that its GPU-local memory preference cannot fight the
# pins. Pick worker CPUs on the NUMA node that holds the workers' memory;
# `numactl -H` shows the free memory per node.

_bench_pin_log() { echo "[$(date -u +%FT%TZ)] $*"; }

# Prints the CPU ids of a CPU list, sorted and unique, one per line.
_bench_cpu_ids() {
  local part c
  local IFS=,
  for part in $1; do
    if [[ $part == *-* ]]; then
      for ((c = ${part%-*}; c <= ${part#*-}; c++)); do echo "$c"; done
    else
      echo "$part"
    fi
  done | sort -n -u
}

# Prints a CPU list in the kernel's canonical form (as in Cpus_allowed_list).
_bench_cpu_canon() {
  _bench_cpu_ids "$1" | awk '
    function flush() { out = out (out == "" ? "" : ",") (lo == hi ? lo : lo "-" hi) }
    NR == 1 { lo = hi = $1; next }
    $1 == hi + 1 { hi = $1; next }
    { flush(); lo = hi = $1 }
    END { if (NR) flush(); print out }'
}

# Prints the NUMA node(s) of a CPU list, comma-separated.
_bench_cpu_nodes() {
  local c n
  for c in $(_bench_cpu_ids "$1"); do
    for n in /sys/devices/system/cpu/cpu"$c"/node[0-9]*; do
      [ -e "$n" ] && echo "${n##*node}"
    done
  done | sort -n -u | paste -sd, -
}

# Whether $1 is a CPU list taskset accepts here (no zero-padded ids: bash
# arithmetic would read them as octal).
_bench_valid_cpu_list() {
  local id='(0|[1-9][0-9]*)'
  [[ $1 =~ ^$id(-$id)?(,$id(-$id)?)*$ ]] && taskset -c "$1" true 2>/dev/null
}

# Prints the extra server arguments that worker pinning needs.
bench_pin_vllm_args() {
  [ -n "${BENCH_WORKER_CPUS:-}" ] && echo "--no-numa-bind"
  return 0
}

# Checks the BENCH_* values against the arm layout.
#   bench_pin_validate <local GPU workers> <DP size>
bench_pin_validate() {
  local n_workers=$1 dp_size=$2 s r c
  local -a sets=()
  local -A owner=()
  if [ -n "${BENCH_FRONTEND_CPUS:-}" ] &&
    ! _bench_valid_cpu_list "$BENCH_FRONTEND_CPUS"; then
    _bench_pin_log "CPU_PIN_FAIL invalid BENCH_FRONTEND_CPUS='$BENCH_FRONTEND_CPUS'"
    return 2
  fi
  [ -n "${BENCH_WORKER_CPUS:-}" ] || return 0
  if [ "$dp_size" != 1 ] || [ "$n_workers" -lt 2 ]; then
    _bench_pin_log "CPU_PIN_FAIL BENCH_WORKER_CPUS needs one engine with TP>=2" \
      "workers (DP=1); this arm has DP=$dp_size and $n_workers workers"
    return 2
  fi
  IFS=';' read -r -a sets <<<"$BENCH_WORKER_CPUS"
  if [ "${#sets[@]}" -ne "$n_workers" ]; then
    _bench_pin_log "CPU_PIN_FAIL BENCH_WORKER_CPUS has ${#sets[@]} entries; this arm has $n_workers GPU workers"
    return 2
  fi
  for r in "${!sets[@]}"; do
    s=${sets[$r]}
    if ! _bench_valid_cpu_list "$s"; then
      _bench_pin_log "CPU_PIN_FAIL invalid CPU list '$s' for worker $r in BENCH_WORKER_CPUS"
      return 2
    fi
    for c in $(_bench_cpu_ids "$s"); do
      [ -n "${owner[$c]:-}" ] &&
        _bench_pin_log "CPU_PIN_WARN CPU $c is shared by workers ${owner[$c]} and $r"
      owner[$c]=$r
    done
  done
  if [ -n "${BENCH_FRONTEND_CPUS:-}" ]; then
    for c in $(_bench_cpu_ids "$BENCH_FRONTEND_CPUS"); do
      [ -n "${owner[$c]:-}" ] &&
        _bench_pin_log "CPU_PIN_WARN CPU $c is in BENCH_FRONTEND_CPUS and in worker ${owner[$c]}'s list"
    done
  fi
  return 0
}

# Pins the calling shell to BENCH_FRONTEND_CPUS, so that everything it starts
# afterwards inherits the set, then logs the launcher's effective CPU affinity
# and memory policy.
bench_pin_frontend() {
  if [ -n "${BENCH_FRONTEND_CPUS:-}" ] &&
    ! taskset -cp "$BENCH_FRONTEND_CPUS" $$ >/dev/null; then
    _bench_pin_log "CPU_PIN_FAIL cannot pin the launcher to BENCH_FRONTEND_CPUS='$BENCH_FRONTEND_CPUS'"
    return 2
  fi
  _bench_pin_log "CPU_PIN launcher_cpus=$(taskset -cp $$ | sed 's/.*: //')" \
    "mempolicy=$(numactl --show 2>/dev/null | awk '/^policy:/ {print $2}')" \
    "frontend=${BENCH_FRONTEND_CPUS:-unset} workers=${BENCH_WORKER_CPUS:-unset}"
}

# Prints all descendants of <pid> by walking /proc/<pid>/task/*/children, which
# is much cheaper than a pgrep scan of every process on a busy host.
_bench_descendants() {
  local c
  for c in $(cat /proc/"$1"/task/*/children 2>/dev/null); do
    echo "$c"
    _bench_descendants "$c"
  done
}

# Prints "<pid> <tp rank>" for each TP worker process under server <pid>.
_bench_workers() {
  local pid title
  for pid in $(_bench_descendants "$1"); do
    title=$(tr '\0' ' ' 2>/dev/null <"/proc/$pid/cmdline") || continue
    [[ $title =~ ::Worker_TP([0-9]+)(_|[[:space:]]|$) ]] &&
      echo "$pid ${BASH_REMATCH[1]}"
  done
}

# Whether <pid> is running; unlike `kill -0`, a zombie counts as gone.
_bench_alive() {
  local state
  state=$(awk '/^State:/ {print $2}' "/proc/$1/status" 2>/dev/null) &&
    [ -n "$state" ] && [ "$state" != Z ] && [ "$state" != X ]
}

# Starts a background loop that pins each worker under server <pid> once its
# process title carries its TP rank; sets BENCH_PIN_PID. The loop ends when
# every rank has been pinned or the server is gone.
bench_pin_workers_start() {
  local server=$1
  BENCH_PIN_PID=""
  [ -n "${BENCH_WORKER_CPUS:-}" ] || return 0
  (
    local -a sets=()
    local -A pinned_pid=() pinned_rank=()
    local pid r
    IFS=';' read -r -a sets <<<"$BENCH_WORKER_CPUS"
    while _bench_alive "$server" && [ "${#pinned_rank[@]}" -lt "${#sets[@]}" ]; do
      while read -r pid r; do
        [ -n "${pinned_pid[$pid]:-}" ] && continue
        [ "$r" -lt "${#sets[@]}" ] || continue
        if taskset -a -cp "${sets[$r]}" "$pid" >/dev/null 2>&1; then
          pinned_pid[$pid]=$r
          pinned_rank[$r]=$pid
          _bench_pin_log "CPU_PIN worker TP$r pid=$pid cpus=${sets[$r]}"
        fi
      done < <(_bench_workers "$server")
      sleep 0.5
    done
  ) &
  BENCH_PIN_PID=$!
}

# Stops the background pinner if it is still running.
bench_pin_workers_stop() {
  if [ -n "${BENCH_PIN_PID:-}" ]; then
    kill "$BENCH_PIN_PID" 2>/dev/null || true
    wait "$BENCH_PIN_PID" 2>/dev/null || true
    BENCH_PIN_PID=""
  fi
}

# Prints "<threads on cpu list> <threads>" for process <pid>.
_bench_threads_on() {
  local pid=$1 want=$2 tid got n=0 ok=0
  for tid in /proc/"$pid"/task/*; do
    got=$(awk '/^Cpus_allowed_list/ {print $2}' "$tid/status" 2>/dev/null)
    [ -n "$got" ] || continue
    n=$((n + 1))
    [ "$got" = "$want" ] && ok=$((ok + 1))
  done
  echo "$ok $n"
}

# Checks every worker once the server is ready: counts the threads still on its
# CPU list (threads created later inherit the pin, but a library may restore an
# affinity it saved before the pin), pins all threads again, and logs the
# list's NUMA node and the resident pages per node. Warns about drift and about
# memory that sits mostly on a node outside the list; fails if a worker is
# missing or its main thread cannot be pinned.
#   bench_pin_workers_verify <server pid>
bench_pin_workers_verify() {
  local server=$1 pid r want before n_before after n_after cpu_nodes pages major rc=0
  local -a sets=()
  local -A found=()
  [ -n "${BENCH_WORKER_CPUS:-}" ] || return 0
  bench_pin_workers_stop
  IFS=';' read -r -a sets <<<"$BENCH_WORKER_CPUS"
  while read -r pid r; do
    [ "$r" -lt "${#sets[@]}" ] || continue
    found[$r]=$pid
    want=$(_bench_cpu_canon "${sets[$r]}")
    read -r before n_before < <(_bench_threads_on "$pid" "$want")
    taskset -a -cp "${sets[$r]}" "$pid" >/dev/null 2>&1
    read -r after n_after < <(_bench_threads_on "$pid" "$want")
    cpu_nodes=$(_bench_cpu_nodes "${sets[$r]}")
    read -r pages major < <(awk '
      { for (i = 2; i <= NF; i++) if ($i ~ /^N[0-9]+=[0-9]+$/) {
          split(substr($i, 2), kv, "="); n[kv[1]] += kv[2]; tot += kv[2] } }
      END {
        s = ""; best = -1
        for (k in n) { s = s (s == "" ? "" : ",") "N" k "=" n[k]
                       if (n[k] > best) { best = n[k]; bk = k } }
        printf "%s %s\n", (s == "" ? "none" : s),
          (tot > 0 && best * 2 > tot ? bk : "-") }' "/proc/$pid/numa_maps" 2>/dev/null)
    _bench_pin_log "CPU_PIN_CHECK worker TP$r pid=$pid cpus=$want node=$cpu_nodes" \
      "threads_on_list=$before/$n_before repinned=$after/$n_after pages=${pages:-none}"
    if [ "$before" -ne "$n_before" ]; then
      _bench_pin_log "CPU_PIN_WARN worker TP$r: $((n_before - before)) of $n_before" \
        "threads had left cpus=$want before the ready-time pin"
    fi
    if [ "$(awk '/^Cpus_allowed_list/ {print $2}' "/proc/$pid/status" 2>/dev/null)" != "$want" ]; then
      _bench_pin_log "CPU_PIN_FAIL worker TP$r pid=$pid: main thread is not on cpus=$want"
      rc=4
    fi
    if [ -n "${major:-}" ] && [ "$major" != "-" ] && [ "$cpu_nodes" != "$major" ]; then
      _bench_pin_log "CPU_PIN_WARN worker TP$r: most resident pages are on node $major" \
        "but its CPUs are on node $cpu_nodes; pin it to CPUs of the node that holds" \
        "its memory (numactl -H)"
    fi
  done < <(_bench_workers "$server")
  for r in "${!sets[@]}"; do
    if [ -z "${found[$r]:-}" ]; then
      _bench_pin_log "CPU_PIN_FAIL no TP$r worker found under server pid $server"
      rc=4
    fi
  done
  return "$rc"
}
