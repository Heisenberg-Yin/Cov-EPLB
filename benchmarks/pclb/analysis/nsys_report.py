#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PCLB tier-2 timeline report and A/B regression diff from nsys SQLite exports.

Usage
  nsys export --type sqlite -o RUN.sqlite RUN.nsys-rep
  A) single capture:
     nice -n 19 python nsys_report.py RUN.sqlite [--ranks 0,4] [--steps 405:425]
         [--json out.json] [--verbose]
  B) diff (root-cause a per-step regression of B vs A):
     nice -n 19 python nsys_report.py --diff A.sqlite B.sqlite [--focus-rank R]
         [--steps-a X:Y] [--steps-b X:Y] [--json out.json] [--verbose]
  Self-checks: '--diff X X' must print zero for every delta; '--diff X X
  --steps-a 401:430 --steps-b 430:459' exercises every diff path on one capture.

CPU only; needs numpy and the stdlib sqlite3. SQLite files are opened read-only
(immutable URI) and never modified. BLAS/OpenMP thread pools are pinned to one
thread so the tool stays a single busy process next to a running benchmark.

MODE A answers, per rank and per steady step:
  (a) host-launch-bound vs GPU-bound: GPU busy union, idle bubbles classified by
      whether the next kernel's launch call had returned before the GPU went idle
      (kernel <-> launch call matched by correlationId), launch lead (kernel start
      - launch-call start), main-thread host period split into API time, time
      blocked on a full command buffer, and non-API (Python) time; a per-step
      verdict per rank (one letter per rank, not just the worst rank);
  (b) straggler imbalance cost at every post-MoE collective (skew of arrivals
      across ranks on the shared host clock, wait excess, clock self-checks);
  (c) PCLB kernel latency (late router per layer, batch-end planner and pull,
      mid-LA kernels), batch-end pull end -> next step's layer-0 router slack,
      mid-LA trigger/gate classes, main-thread API mix, other-thread (CE
      helper) API activity, and a hidden-wait screen (API-free main-thread gaps);
  (d) peer-to-peer MEMCPY (NVLink DMA) vs collective overlap.

MODE B (--diff A B) explains B - A per step, per rank, on steady steps of each
capture:
  0. comparability: one step-NVTX family is used for both captures (the first
     family present in both; if none, both are labelled by --step-anchor), the
     step boundary actually observed (first/last kernel of a step, position of
     the forward anchor) is printed for A and B with a WARNING if it differs, and
     a rank whose host step start would come from its own NVTX in one capture but
     from its first launch call in the other uses the launch call in both;
  1. host step period on the worker's main Python thread between step-boundary
     markers, split into CUDA runtime/driver API time by API name (count, total,
     mean per step), time blocked inside API calls on a full command buffer, and
     non-API time (Python = period - API union);
  2. API activity of the process's other threads (mid-LA CE helper pthread:
     cuMemcpyDtoDAsync, cuStreamWriteValue32, cuStreamWaitEvent, cuEventRecord;
     async-output thread), per step, plus a contention test: main-thread
     API-call durations (blocked time removed) when they overlap another
     thread's driver call vs when they do not (CUcontext lock contention); the
     test is flagged vacuous when the helper made no CUDA call; plus the
     hidden-wait screen for A, B-trig, B-post and B-quiet steps;
  3. GPU per step: main-stream exclusive kernel time by group (attention, MoE,
     dense GEMM, collective, PCLB router, PCLB plan/pull, mid-LA, other),
     side-stream-only busy time, idle bubbles (host-caused / dependency /
     micro), and kernels present only in B (or only in A);
  4. B steps classified trig (mid-LA kernels, --trig-kernel, launched in that
     step) vs non-trig, with gate=1 if CE/peer copies were issued in the step;
     deltas are reported separately for B-trig, B-nontrig, B-post and B-quiet.
     Their A baseline (--baseline auto): the A steps PAIRED with those B steps
     (same batch positions) when A and B ran the same batch sequence, else
     A-trig/A-nontrig if A has trig steps, else all A steps. Pairing matters:
     mid-LA triggers fire at request boundaries, whose input prep (request
     admission) costs ~0.5 ms more in every variant; B-all is always compared
     with all A steps;
  5. pre0 analogue: host (step start -> layer-0 router launch call, split at the
     forward anchor into prep and fwd pre0) and GPU (previous step's MoE end ->
     layer-0 router start = the telemetry pre0 definition; step's first kernel
     and forward-anchor kernel -> layer-0 router start);
  6. a regression budget: the measured GPU step-period delta, the host
     components (API groups, blocked time, Python split into prep / fwd pre0 /
     per-layer uniform / per-layer excess / tail) whose sum is the host-period
     delta, the unexplained remainder, and the GPU-side decomposition.
  Plus: [1b] paired steps (when A and B ran the same batch sequence),
  [2b] host-speed check and attribution (the B/A speed of identical API calls
  per rank; a speed-adjusted always-on delta; DiD cost of trig and post-trig
  steps), and a per-layer DiD of the trig-step host time.

Output sections (diff): header + comparability, [1] step period per rank
(+ critical-path row), [1b] paired steps, [2] host main thread (focus rank; API
by name; all ranks), [2b] host speed + attribution, [3] other threads +
contention + hidden-wait screen, [4] GPU groups, B-only kernels, mid-LA kernels
and trig-step table, [5] pre0, [6] per-layer host time (+ trig DiD per layer),
[7] regression budget (host and GPU views).

Method
------
Ranks
  Each process maps to the device it launched most kernels on. Ranks come from
  the captured stdout (ProcessStreams: vLLM's "rank N in world size W is
  assigned as ... EP rank E" and "world_size=W rank=R" lines), else device
  order. globalPid / globalTid decode as pid = (x >> 24) & 0xFFFFFF,
  tid = x & 0xFFFFFF.
Correlation
  Kernels, memsets and memcpys are matched to their launching runtime/driver
  API call by (pid, correlationId); correlationIds repeat across processes, so
  the pid is part of the key. CUDA runtime and driver API calls are both in
  CUPTI_ACTIVITY_KIND_RUNTIME (nsys does not record driver calls nested in
  runtime calls; nesting on the main thread is detected and reported).
  Memsets and non-peer memcpys join the kernel timeline as 'memop'
  pseudo-kernels; peer copies (PtoP, or DtoD across devices) are DMA and are
  only used in (c)/(d) and as the CE gate signal.
  The main stream is the stream with most kernels; the main thread is the one
  that launched most main-stream kernels. Other threads get a role from their
  CUDA calls only ('ce': DMA / stream-write driver calls; 'sync': mostly
  synchronize time): thread names are all 'VLLM::Worker_TP'.
Steps
  1. Step NVTX ranges. Families: vLLM's ProfilerConfig annotation
     "execute_context_N(T)_generation_M(G)", its detailed form
     "execute_T_context_...", and the research prototype's "pclb_stepN_tokT".
     Single mode: the first family present wins. Diff mode: the first family
     present in BOTH captures; with none in common both captures are labelled by
     --step-anchor (or each keeps its own with --allow-family-mismatch, which
     prints a WARNING). --step-nvtx REGEX overrides; --step-nvtx none forces
     anchor labelling. A kernel belongs to the last step range that started (on
     its process) at or before its launch call, so work launched outside the
     range (V2 sample_tokens) joins the preceding step.
  2. Other ranks inherit the reference rank's labels by aligning main-stream
     kernel-name sequences (TP ranks launch identical sequences); the match
     must reach --min-align-match. A rank with its own step NVTX reports the
     share of its kernels labelled alike when its own ranges are mapped to the
     reference labels on the GPU timeline, and its own ranges still supply its
     host step-start markers.
  3. If alignment fails, a rank with own step ranges maps each range to the
     reference label on the GPU timeline (modal reference step window of the
     main-stream kernels it launched inside the range; TP collectives keep GPU
     timelines within ~1 ms, host clocks can differ by a whole launch lead). The
     ranges' own numbers are never used as labels: vLLM's are ordinal and ranks
     start capturing at different points. Unmappable ranks are skipped.
  4. Without step NVTX, --step-anchor (V2 runner's _prepare_pos_seq_lens_kernel)
     starts a step on the reference rank.
  Steady steps = labels present on all ranks, minus the first/last labelled
  step (capture edges), minus steps short of main-stream kernels (< 90% of the
  median on some rank; reported with the short ranks), minus (diff mode default
  --tokens mode) steps whose token count differs from the modal count.
Step boundaries (conventions differ; the analyzer reports the one it observed)
  vllm family : range opens before input prep (wraps execute_model): a step
                opens with _apply_write_kernel; sampling joins the step.
  pclb family : range opens at PCLB begin_step, after input prep: a step opens
                with the embedding kernel; the next step's input prep, the last
                MoE layer's tail, lm_head and sampling are launched after the
                range closes and join the step by the last-range-start rule.
  anchor      : step starts at the --step-anchor kernel (GPU order).
  host: own step-NVTX range start on the main thread if the rank has one, else
        the launch call of the step's first main-stream kernel; host period =
        next step's start - this step's start.
  GPU:  first main-stream kernel of the step -> first main-stream kernel of the
        next step.
  Landmarks: F0 = launch call (start) of the forward anchor (first main-stream
  kernel matching --fwd-anchor, default the embedding kernel, launched before
  the layer-0 router); L0 = launch call (start) of the step's first layer-0
  router (pclb_route class; else moe_route; else moe); BE = end of the last
  batch-end planner/pull launch call. Batch-end kernels are pclb_plan/pclb_pull
  class kernels (or --be-kernel matches) launched AFTER the step's last router
  launch: batch-end work is launched from the last MoE layer's post_moe, so a
  per-layer *plan*/*pull* kernel can never move BE, slack or the budget.
  Host segments: pre0 [start, L0) = prep [start, F0) + fwd pre0 [F0, L0),
  layers [L0, BE), tail [BE, next start). prep and tail depend on the family;
  fwd pre0, layers, 'forward' [F0, BE) and 'inter' [BE, next F0) do not.
  Layer l spans router(l) -> router(l+1) (last: -> BE).
  Telemetry (rank 0, research runtime) for comparison: cpu_ms = begin_step ->
  batch-end launch ~ forward [F0, BE); drain_ms + gap.cpu ~ inter; pre0 = GPU
  events last-layer post_moe -> next layer-0 pre_moe = 'GPU: prev-step MoE end
  -> L0 router' minus any batch_done stall (NOT the host pre0); py_ms = PCLB
  Python only, which has no trace analogue without PCLB host NVTX ranges.
Host time
  API time = union of main-thread API call intervals inside the window.
  Blocked = CUPTI "Command buffer full" overhead records on the main thread
  (nested inside launch calls): the host waits for the GPU there, so it is not
  host overhead. Python (non-API) = window - API time.
  Host work = period - blocked - synchronize-call time - NVTX-marked host waits
  (main-thread ranges matching --wait-nvtx, minus API time inside them; none in
  captures without such ranges). Untraced CPU spin-waits (nogil C polling a GPU
  flag or the CE helper: wait_issued_fast in _wait_mid_ce, wait_all_issued) stay
  in Python and host work.
  Hidden-wait screen: API-free main-thread gaps per step, by host segment (a gap
  belongs to the segment it starts in): largest gap in pre0 / layers / tail,
  modal layer of the largest layer gap, gaps >= --hidden-gap-us in the layers.
  Normal Python gaps reach ~300 us (p99.9); one long spin-wait on trig steps
  would stand out, many short ones would not (see the per-layer Python DiD).
GPU time
  busy = union of all kernels, memsets and non-peer memcpys of the rank's
  process on its device (peer DMA excluded); busy%k = kernels only. Main-stream
  time is attributed to groups by each entry's exclusive (not-yet-covered) time,
  so groups sum to the main-stream busy union; side-only = busy - main-stream
  busy. Idle gaps (nothing of the above on any stream): micro if shorter than
  --micro-gap-us; host if the launch call of the entry that ends the gap
  returned after the GPU went idle; dependency otherwise.
Kernel classes (ordered regex on the CUPTI shortName, first match wins; see
KERNEL_RULES): pclb_mid, pclb_route, pclb_pull, pclb_plan, pclb_other,
coll_pub, coll_wait, coll, moe_route, moe, attn, gemm, memop, other.
Collective groups / imbalance (b)
  A group is a maximal run of consecutive collective kernels on the main
  stream; kind 'attn' if an attention kernel ran since the previous group,
  else 'moe' if a moe_route/pclb_route kernel ran, else 'other'.
  arrival = max(first kernel start, end of the preceding main-stream kernel)
  (undoes PDL early starts); wait_k = end - max(start, previous kernel end in
  the group). skew = max-min arrival over ranks; cost = max - mean arrival;
  excess_r = wait1_r - min wait1; clock check: max(arrival) - min(release) <= 0.
PCLB (c)
  slack = layer-0 router(s+1).start - batch-end pull(s).end; stall = time the
  main stream waited for the pull; budget = ready time at router0 - plan start.
Diff statistics
  Means over steps; unpaired deltas carry a standard error
  sqrt(varA/nA + varB/nB). Critical rank of a step = the rank whose GPU idled
  longest waiting for its own host (host-caused idle > 0.2% of the step), else
  the smallest launch lead; the 'crit' pseudo-rank takes each step's metrics
  from that step's critical rank (it favours that rank's slow steps, so it
  slightly overstates the host period). The focus rank (--focus-rank, default:
  the rank most often critical in B) gets the detailed tables; all-rank means
  are shown alongside.
  Pairing: B's steady steps are paired with A's at the ordinal offset (|off|
  <= 6) that maximises the correlation of per-step attention time, a
  fingerprint of the batch mix; pairs are used when it is >= --pair-min-corr.
  The class baselines use the offset most ranks agree on; [1b]/[2b] pair per
  rank.
  Host speed: speed B/A = ratio of B to A mean unblocked duration of the API
  calls issued equally often in both (the ~2300 kernel launches per step do
  identical driver work), A-count weighted. Between two server launches the
  per-rank host speed can change by a few percent (core placement, machine
  load), which moves a rank's Python time too; a cross-rank least-squares fit
  dWork_base = a + b*(speed-1)*Work_A gives a, the always-on delta at equal
  host speed. Baseline steps = B's non-trig steps not directly after a trig
  step ('quiet'). DiD for trig (post-trig) steps = median paired B-A over trig
  (post-trig) steps minus median paired B-A over baseline steps, per rank; the
  per-rank host-speed shift cancels. Medians over steps and ranks keep one
  rank's transient host hiccup from dominating.
Caveats
  - nsys tracing adds ~1-2 us per traced API call, so absolute API times are
    inflated; A and B carry the same per-call cost, so deltas are comparable,
    but extra calls in B also add their tracing cost.
  - Under --trace=cuda,nvtx a thread is visible only through its CUDA calls.
    CPU spin-waits (CE wait_issued polling) are Python time, and a native helper
    thread that makes no CUDA call (CE jobs that copy nothing) is invisible: then
    'no CE calls' rules out CUcontext-lock contention only. Separating such
    waits needs NVTX ranges around them (--wait-nvtx) or CPU sampling
    (--sample=process-tree --cpuctxsw=process-tree).
  - Over a short window the host and GPU mean periods differ by the change of
    launch lead between the first and last step divided by the step count;
    this shows up in the budget's unexplained row.
  - Collective waits include the post-straggler transfer and reduce time.
  - TP is assumed for label alignment (identical launch sequences per rank).
  - Trig classification counts any --trig-kernel kernel in the step, so under a
    different boundary convention a mid-LA kernel launched in the tail can move
    to the neighbouring step.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sqlite3  # noqa: E402
import sys  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402

import numpy as np  # noqa: E402

UNK = -1  # unknown step label
I64_MAX = np.iinfo(np.int64).max

# Ordered kernel classification rules (CUPTI shortName; first match wins).
KERNEL_RULES = (
    ("pclb_mid", r"^pclb_mid_"),
    ("pclb_route", r"^pclb_(?:late_route|table_route|route_|late_dp|late_v\d)"),
    ("pclb_pull", r"^pclb_\w*pull"),
    ("pclb_plan", r"^pclb_\w*plan"),
    ("pclb_other", r"^pclb_"),
    ("coll_pub", r"^_publish_input_kernel$|^_sconv_publish_kernel$"),
    ("coll_wait", r"^_reduce_insert_kernel$|^_gather_norm_kernel$"),
    (
        "coll",
        r"(?i)nccl|all_?reduce|all_?gather|reduce_?scatter|cross_device_reduce"
        r"|multimem|one_?shot|two_?shot|lamport|symm_?mem",
    ),
    ("moe_route", r"(?i)gate_select|topk|top_k|gating|noaux"),
    (
        "moe",
        r"(?i)moe|expert|ep_scatter|ep_gather|fp8_fp4_gemm_1d1d|m_grouped"
        r"|grouped_gemm|silu_mul_quant|expandInputRows|doActivation"
        r"|computeStridesTma|sink_epilogue|per_token_group_quant|ue8m0",
    ),
    (
        "attn",
        r"(?i)flash|attention|attn|fmha|^_kv_kernel$|^_q_kernel$|rel_proj"
        r"|ShearingBias|CuSeqlensToBlocks|CuBlocksToBatch|paged|reshape_and_cache",
    ),
    ("gemm", r"(?i)nvjet|gemm|cutlass|cublas|xmma|splitK"),
)
CATS = tuple(r[0] for r in KERNEL_RULES) + ("memop", "other")
C = {c: i for i, c in enumerate(CATS)}
COLL_IDS = frozenset((C["coll_pub"], C["coll_wait"], C["coll"]))
PCLB_IDS = frozenset(C[c] for c in CATS if c.startswith("pclb_"))

# Kernel groups for the diff (requested categories).
GPU_GROUPS = (
    ("attention", ("attn",)),
    ("moe", ("moe", "moe_route")),
    ("dense_gemm", ("gemm",)),
    ("collective", ("coll_pub", "coll_wait", "coll")),
    ("pclb_router", ("pclb_route",)),
    ("pclb_plan_pull", ("pclb_plan", "pclb_pull")),
    ("mid_la", ("pclb_mid",)),
    ("pclb_other", ("pclb_other",)),
    ("memop", ("memop",)),
    ("other", ("other",)),
)
GROUPS = tuple(g for g, _ in GPU_GROUPS)
NG = len(GROUPS)
GROUP_OF_CAT = np.zeros(len(CATS), np.int64)
for _gi, (_g, _cs) in enumerate(GPU_GROUPS):
    for _c in _cs:
        GROUP_OF_CAT[C[_c]] = _gi

STEP_NVTX_FAMILIES = (
    ("vllm", r"^execute_context_\d+\(\d+\)_generation_\d+\(\d+\)"),
    ("vllm-detailed", r"^execute_\d+_context_"),
    ("pclb", r"^pclb_step\d+"),
)
# Where each family's step range opens on the host (see 'Step boundaries'):
FAMILY_BOUNDARY = {
    "vllm": "range opens before input prep (wraps execute_model)",
    "vllm-detailed": "range opens before input prep (wraps execute_model)",
    "pclb": "range opens at PCLB begin_step, after input prep",
    "anchor": "step starts at the --step-anchor kernel (GPU order)",
    "user": "user --step-nvtx ranges",
}
HSH_NVTX = re.compile(r"^pclb_step\d+_tok\d+_hsh(\d+)")
STEP_ANCHOR_DEFAULT = r"^_prepare_pos_seq_lens_kernel$"
FWD_ANCHOR_DEFAULT = r"(?i)^_?embed"
HOST_NVTX_DEFAULT = r"(?i)^(?:pclb|eplb)"
WAIT_NVTX_DEFAULT = r"(?i)wait|drain|spin"
TRIG_KERNEL_DEFAULT = r"^pclb_mid_"
CPU_SIDE_TABLES = ("COMPOSITE_EVENTS", "SAMPLING_CALLCHAINS", "SCHED_EVENTS", "OSRT_API",
                   "OSRT_CALLCHAINS")

API_LAUNCH, API_SYNC, API_WAIT_EVENT, API_WAIT_VALUE, API_OTHER = range(5)
API_GROUPS = ("launch", "event", "stream_memop", "memcpy", "sync", "other")


def api_kind(name: str) -> int:
    if "aunch" in name:
        return API_LAUNCH
    if "WaitEvent" in name:
        return API_WAIT_EVENT
    if "WaitValue" in name:
        return API_WAIT_VALUE
    if "Synchronize" in name:
        return API_SYNC
    if re.match(r"cu(?:da)?Memcpy(?!.*Async)", name):
        return API_SYNC
    return API_OTHER


def api_group(name: str) -> str:
    if "aunch" in name:
        return "launch"
    if "WaitValue" in name or "WriteValue" in name or "BatchMemOp" in name:
        return "stream_memop"
    if "Synchronize" in name or re.match(r"cu(?:da)?Memcpy(?!.*Async)", name):
        return "sync"
    if "Event" in name:
        return "event"
    if "Memcpy" in name or "Memset" in name:
        return "memcpy"
    return "other"


def short_api(name: str) -> str:
    """Drop the CUPTI version suffix: cudaLaunchKernel_v7000 -> cudaLaunchKernel."""
    return re.sub(r"_v\d+$", "", name)


# --------------------------------------------------------------------- helpers
def fetch(con, sql, ncols, params=()):
    cur = con.execute(sql, params)
    flat = np.fromiter(itertools.chain.from_iterable(cur), dtype=np.int64)
    return flat.reshape(-1, ncols)


def union_first(st, en):
    """Union of intervals sorted by start. Returns (S, E, first) where first[i]
    indexes the interval that opens segment i."""
    if len(st) == 0:
        z = np.zeros(0, np.int64)
        return z, z, z
    cm = np.maximum.accumulate(en)
    brk = np.ones(len(st), bool)
    brk[1:] = st[1:] > cm[:-1]
    first = np.flatnonzero(brk)
    return st[first], np.maximum.reduceat(en, first), first


def union(st, en):
    st = np.asarray(st, np.int64)
    en = np.asarray(en, np.int64)
    if len(st) == 0:
        z = np.zeros(0, np.int64)
        return z, z
    o = np.argsort(st, kind="stable")
    S, E, _ = union_first(st[o], en[o])
    return S, E


def covered(S, E, a, b):
    """Length of [a, b) covered by the disjoint sorted union (S, E). a, b arrays."""
    a = np.asarray(a, np.int64)
    b = np.asarray(b, np.int64)
    if len(S) == 0:
        return np.zeros(np.broadcast(a, b).shape, np.int64)
    L = np.concatenate([[0], np.cumsum(E - S)])

    def upto(t):
        i = np.searchsorted(S, t, side="right")
        last = np.maximum(i - 1, 0)
        extra = np.where(i > 0, np.maximum(0, E[last] - t), 0)
        return L[i] - extra

    return np.maximum(0, upto(b) - upto(a))


def exclusive_time(st, en):
    """Per-interval time not covered by earlier intervals (st sorted). Sums to the
    union length."""
    if len(st) == 0:
        return np.zeros(0, np.int64)
    cm = np.maximum.accumulate(en)
    prev = np.concatenate([[np.iinfo(np.int64).min], cm[:-1]])
    return np.maximum(0, en - np.maximum(st, prev))


def group_positions(lab):
    """label array -> {label: positions}, skipping UNK."""
    lab = np.asarray(lab)
    if len(lab) == 0:
        return {}
    o = np.argsort(lab, kind="stable")
    sl = lab[o]
    u, first = np.unique(sl, return_index=True)
    bounds = np.append(first, len(sl))
    return {int(x): o[bounds[i]:bounds[i + 1]] for i, x in enumerate(u) if x != UNK}


def agg_by(keys, *weights):
    """-> {key: [sum(w) for w in weights]} with int keys."""
    keys = np.asarray(keys)
    if len(keys) == 0:
        return {}
    u, inv = np.unique(keys, return_inverse=True)
    cols = [np.bincount(inv, weights=np.asarray(w, float), minlength=len(u)) for w in weights]
    return {int(k): [float(c[i]) for c in cols] for i, k in enumerate(u)}


def pct(x, q):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.percentile(x, q)) if len(x) else float("nan")


def med(x):
    return pct(x, 50)


def mean(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else float("nan")


def sd(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(x.std(ddof=1)) if len(x) > 1 else float("nan")


def nanmin(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(x.min()) if len(x) else float("nan")


def nanmax(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(x.max()) if len(x) else float("nan")


def isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def fmt(x, nd=1):
    if isnan(x):
        return "-"
    return f"{x:.{nd}f}"


def fmtd(x, nd=0):
    if isnan(x):
        return "-"
    return f"{x:+.{nd}f}"


def table(headers, rows, indent="  "):
    rows = [[str(c) for c in r] for r in rows]
    w = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            w[i] = max(w[i], len(c))
    out = [indent + "  ".join(h.rjust(w[i]) for i, h in enumerate(headers))]
    for r in rows:
        out.append(indent + "  ".join(c.rjust(w[i]) for i, c in enumerate(r)))
    return "\n".join(out)


def parse_ranges(spec):
    """'0,4' / '0-3,6' -> sorted list of ints."""
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def parse_steps(spec):
    """'405:425' (half-open), '405:', ':425', '401,402' -> predicate."""
    if spec is None:
        return lambda s: True
    if ":" in spec:
        a, b = spec.split(":", 1)
        lo = int(a) if a.strip() else -(1 << 62)
        hi = int(b) if b.strip() else 1 << 62
        return lambda s: lo <= s < hi
    allowed = set(parse_ranges(spec))
    return lambda s: s in allowed


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else round(f, 3)
    return o


# ----------------------------------------------------------------------- trace
class Trace:
    def __init__(self, path):
        self.path = path
        self.con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
        con = self.con
        self.tables = {
            r[0]
            for r in con.execute(
                "select name from sqlite_master where type in ('table','view')"
            )
        }
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in self.tables:
            sys.exit(f"{path}: no CUPTI_ACTIVITY_KIND_KERNEL table: was CUDA trace enabled?")
        # CPU-side tables (absent under --trace=cuda,nvtx --sample=none): without them a
        # thread's non-CUDA activity (Python, nogil C spin-waits, a native helper
        # pthread's polling) is invisible.
        self.cpu_tables = sorted(t for t in CPU_SIDE_TABLES if t in self.tables)
        self.strings = dict(con.execute("select id, value from StringIds"))

        # ---- memcpy (peer copies are DMA; the rest become memop pseudo-kernels)
        mk = {}
        if "ENUM_CUDA_MEMCPY_OPER" in self.tables:
            mk = {i: n for i, n in con.execute("select id, name from ENUM_CUDA_MEMCPY_OPER")}
        inv_mk = {n: i for i, n in mk.items()}
        ptop = inv_mk.get("CUDA_MEMCPY_KIND_PTOP", 10)
        dtod = inv_mk.get("CUDA_MEMCPY_KIND_DTOD", 8)
        self.ptop_kind, self.dtod_kind = ptop, dtod
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in self.tables:
            m = fetch(
                con,
                "select start, end, deviceId, coalesce(streamId,-1), "
                "coalesce(correlationId,0), coalesce(globalPid,0), coalesce(bytes,0), "
                "coalesce(copyKind,-1), coalesce(srcDeviceId,-1), "
                "coalesce(dstDeviceId,-1) from CUPTI_ACTIVITY_KIND_MEMCPY order by start",
                10,
            )
        else:
            m = np.zeros((0, 10), np.int64)
        self.mc = m
        self.mc_pid = (m[:, 5] >> 24) & 0xFFFFFF
        self.mc_peer = (m[:, 7] == ptop) | (
            (m[:, 7] == dtod) & (m[:, 8] >= 0) & (m[:, 9] >= 0) & (m[:, 8] != m[:, 9])
        )
        if "CUPTI_ACTIVITY_KIND_MEMSET" in self.tables:
            ms = fetch(
                con,
                "select start, end, deviceId, coalesce(streamId,-1), "
                "coalesce(correlationId,0), coalesce(globalPid,0) "
                "from CUPTI_ACTIVITY_KIND_MEMSET",
                6,
            )
        else:
            ms = np.zeros((0, 6), np.int64)

        # ---- kernels (+ memop pseudo-kernels)
        k = fetch(
            con,
            "select start, end, deviceId, streamId, correlationId, globalPid, "
            "shortName from CUPTI_ACTIVITY_KIND_KERNEL",
            7,
        )
        nid = max(self.strings) + 1 if self.strings else 1
        memset_id = nid
        self.strings[memset_id] = "[memset]"
        nid += 1
        cp_ids = {}
        nonpeer = np.flatnonzero(~self.mc_peer)
        for kind in np.unique(m[nonpeer, 7]) if len(nonpeer) else []:
            label = mk.get(int(kind), str(int(kind))).replace("CUDA_MEMCPY_KIND_", "")
            cp_ids[int(kind)] = nid
            self.strings[nid] = f"[memcpy {label}]"
            nid += 1
        parts = [k]
        if len(ms):
            parts.append(np.column_stack([ms[:, :6], np.full(len(ms), memset_id, np.int64)]))
        if len(nonpeer):
            mp = m[nonpeer]
            names = np.array([cp_ids[int(x)] for x in mp[:, 7]], np.int64)
            parts.append(np.column_stack([mp[:, :6], names]))
        k = np.concatenate(parts) if len(parts) > 1 else k
        k = k[np.argsort(k[:, 0], kind="stable")]
        self.k_start, self.k_end = k[:, 0], k[:, 1]
        self.k_dev, self.k_stream, self.k_corr = k[:, 2], k[:, 3], k[:, 4]
        self.k_pid = (k[:, 5] >> 24) & 0xFFFFFF
        self.k_name = k[:, 6]
        names = np.unique(self.k_name)
        rules = [(c, re.compile(p)) for c, p in KERNEL_RULES]
        lut = np.full(int(names.max()) + 1 if len(names) else 1, C["other"], np.int16)
        for n_ in names:
            s = self.strings.get(int(n_), "")
            if s.startswith("[memset]") or s.startswith("[memcpy"):
                lut[n_] = C["memop"]
                continue
            for cat, rx in rules:
                if rx.search(s):
                    lut[n_] = C[cat]
                    break
        self.k_cat = lut[self.k_name]

        # ---- runtime/driver API calls, sorted by (pid, correlationId)
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in self.tables:
            r = fetch(
                con,
                "select start, end, coalesce(correlationId, 0), globalTid, nameId "
                "from CUPTI_ACTIVITY_KIND_RUNTIME",
                5,
            )
        else:
            r = np.zeros((0, 5), np.int64)
        pid = (r[:, 3] >> 24) & 0xFFFFFF
        key = (pid << 32) | (r[:, 2] & 0xFFFFFFFF)
        o = np.argsort(key, kind="stable")
        self.rt_key = key[o]
        self.rt_start, self.rt_end = r[o, 0], r[o, 1]
        self.rt_pid, self.rt_tid = pid[o], r[o, 3] & 0xFFFFFF
        self.rt_gtid = r[o, 3]
        nm = r[o, 4]
        if len(nm):
            u, inv = np.unique(nm, return_inverse=True)
            shorts = [short_api(self.strings.get(int(x), str(int(x)))) for x in u]
        else:
            u, inv, shorts = nm, nm, []
        self.api_names = sorted(set(shorts))
        sid = {s: i for i, s in enumerate(self.api_names)}
        self.rt_name = (np.array([sid[s] for s in shorts], np.int64)[inv]
                        if len(nm) else np.zeros(0, np.int64))
        self.api_kind_lut = np.array([api_kind(s) for s in self.api_names] or [0], np.int8)
        self.api_group_lut = np.array(
            [API_GROUPS.index(api_group(s)) for s in self.api_names] or [0], np.int8)
        self.rt_kind = self.api_kind_lut[self.rt_name] if len(nm) else np.zeros(0, np.int8)

        # ---- CUPTI overhead: command buffer full (host blocked in a launch)
        self.cbf = np.zeros((0, 3), np.int64)
        if "CUPTI_ACTIVITY_KIND_OVERHEAD" in self.tables:
            cbf_id = 8
            if "ENUM_CUPTI_OVERHEAD_TYPE" in self.tables:
                ot = {n: i for i, n in con.execute("select id, name from ENUM_CUPTI_OVERHEAD_TYPE")}
                cbf_id = ot.get("OVERHEAD_COMMAND_BUFFER_FULL", cbf_id)
            self.cbf = fetch(
                con,
                "select start, end, coalesce(globalTid,0) from CUPTI_ACTIVITY_KIND_OVERHEAD "
                "where overheadType = ? and end is not null",
                3, (int(cbf_id),),
            )

        # ---- NVTX ranges: (start, end, text, pid, tid)
        self.nvtx = []
        if "NVTX_EVENTS" in self.tables:
            ids = [59, 60]
            if "ENUM_NSYS_EVENT_TYPE" in self.tables:
                et = {n: i for i, n in con.execute("select id, name from ENUM_NSYS_EVENT_TYPE")}
                ids = [et.get("NvtxPushPopRange", 59), et.get("NvtxStartEndRange", 60)]
            q = (
                "select n.start, n.end, coalesce(n.text, s.value, ''), coalesce(n.globalTid,0) "
                "from NVTX_EVENTS n left join StringIds s on s.id = n.textId "
                f"where n.eventType in ({int(ids[0])}, {int(ids[1])}) and n.end is not null "
                "and n.end >= n.start"
            )
            for s, e, t, g in con.execute(q):
                self.nvtx.append((s, e, t, (g >> 24) & 0xFFFFFF, g & 0xFFFFFF))

        # ---- stream-wait-event records (host call times, with the waiting stream)
        self.sync = np.zeros((0, 4), np.int64)
        if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" in self.tables:
            wait_type = 2
            if "ENUM_CUPTI_SYNC_TYPE" in self.tables:
                st = {n: i for i, n in con.execute("select id, name from ENUM_CUPTI_SYNC_TYPE")}
                wait_type = st.get("CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_WAIT_EVENT", 2)
            self.sync = fetch(
                con,
                "select start, coalesce(streamId,-1), coalesce(globalPid,0), "
                "coalesce(syncType,-1) from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION "
                f"where syncType = {int(wait_type)}",
                4,
            )

        self.gpus = {}
        if "TARGET_INFO_GPU" in self.tables:
            for gid, name, bus in con.execute("select id, name, busLocation from TARGET_INFO_GPU"):
                self.gpus[gid] = (name, bus)
        self.thread_names = {}
        if "ThreadNames" in self.tables:
            for nid_, g in con.execute("select nameId, globalTid from ThreadNames"):
                self.thread_names[g & 0xFFFFFFFFFFFF] = self.strings.get(nid_, "")
        self.stdout = ""
        if "ProcessStreams" in self.tables:
            parts = [self.strings.get(cid, "")
                     for (cid,) in con.execute("select contentId from ProcessStreams")]
            self.stdout = "\n".join(parts)

    def name(self, nid):
        return self.strings.get(int(nid), str(nid))


def identify_ranks(tr):
    """-> list of (rank, pid, dev), source string."""
    dev_of = {}
    for pid in np.unique(tr.k_pid):
        d, c = np.unique(tr.k_dev[tr.k_pid == pid], return_counts=True)
        dev_of[int(pid)] = int(d[np.argmax(c)])
    info = defaultdict(dict)
    txt = tr.stdout
    for m in re.finditer(
        r"pid=(\d+)\)[^\n]*?\brank (\d+) in world size (\d+) is assigned as ([^\n]*)", txt
    ):
        p = int(m.group(1))
        info[p]["world_rank"] = int(m.group(2))
        mm = re.search(r"\bEP rank (\d+)", m.group(4))
        if mm:
            info[p]["ep_rank"] = int(mm.group(1))
    for m in re.finditer(r"pid=(\d+)\)[^\n]*?\bworld_size=\d+ rank=(\d+)", txt):
        info[int(m.group(1))].setdefault("rank", int(m.group(2)))
    pids = sorted(dev_of)
    for src in ("ep_rank", "world_rank", "rank"):
        vals = [info.get(p, {}).get(src) for p in pids]
        if all(v is not None for v in vals) and len(set(vals)) == len(vals):
            out = sorted((info[p][src], p, dev_of[p]) for p in pids)
            return out, f"{src} (stdout)"
    out = [(i, p, dev_of[p]) for i, p in enumerate(sorted(pids, key=lambda p: dev_of[p]))]
    return out, "device order (no rank lines in stdout)"


# ------------------------------------------------------------------- rank view
class RankView:
    def __init__(self, tr, rank, pid, dev):
        self.tr = tr
        self.rank, self.pid, self.dev = rank, pid, dev
        idx = np.flatnonzero((tr.k_pid == pid) & (tr.k_dev == dev))
        self.ks, self.ke = tr.k_start[idx], tr.k_end[idx]
        self.kst, self.kname, self.kcat = tr.k_stream[idx], tr.k_name[idx], tr.k_cat[idx]
        kcorr = tr.k_corr[idx]
        self.kas, self.kae, self.ktid = self._api(tr, pid, kcorr)
        st, cnt = np.unique(self.kst, return_counts=True)
        self.main_stream = int(st[np.argmax(cnt)])
        self.main = np.flatnonzero(self.kst == self.main_stream)
        self.main_kpos = np.flatnonzero(self.kcat[self.main] != C["memop"])
        t = self.ktid[self.main]
        tids, c = np.unique(t[t >= 0], return_counts=True)
        self.main_tid = int(tids[np.argmax(c)]) if len(tids) else -1
        self.streams = {int(s): int(n) for s, n in zip(st, cnt)}
        # main-thread API calls sorted by start
        psel = tr.rt_pid == pid
        sel = np.flatnonzero(psel & (tr.rt_tid == self.main_tid))
        sel = sel[np.argsort(tr.rt_start[sel], kind="stable")]
        self.h_start, self.h_end = tr.rt_start[sel], tr.rt_end[sel]
        self.h_name = tr.rt_name[sel]
        self.h_kind = tr.rt_kind[sel] if len(sel) else np.zeros(0, np.int8)
        gtid = int(tr.rt_gtid[sel[0]]) if len(sel) else -1
        self.main_tname = tr.thread_names.get(gtid & 0xFFFFFFFFFFFF, "") if gtid >= 0 else ""
        self.apiS, self.apiE = union(self.h_start, self.h_end)
        self.api_nested = int((self.h_end - self.h_start).sum() - (self.apiE - self.apiS).sum())
        # command-buffer-full intervals of the main thread
        cb = tr.cbf
        csel = (((cb[:, 2] >> 24) & 0xFFFFFF) == pid) & ((cb[:, 2] & 0xFFFFFF) == self.main_tid)
        self.blkS, self.blkE = union(cb[csel, 0], cb[csel, 1])
        self.h_blk = covered(self.blkS, self.blkE, self.h_start, self.h_end)
        self.wait_value_t = self.h_start[self.h_kind == API_WAIT_VALUE]
        ws = tr.sync
        wsel = (((ws[:, 2] >> 24) & 0xFFFFFF) == pid) & (ws[:, 1] == self.main_stream)
        self.wait_event_t = np.sort(ws[wsel, 0])
        # other threads of the process
        osel = np.flatnonzero(psel & (tr.rt_tid != self.main_tid))
        osel = osel[np.argsort(tr.rt_start[osel], kind="stable")]
        self.o_start, self.o_end = tr.rt_start[osel], tr.rt_end[osel]
        self.o_name, self.o_tid = tr.rt_name[osel], tr.rt_tid[osel]
        self.o_gtid = tr.rt_gtid[osel]
        self.o_kind = tr.rt_kind[osel] if len(osel) else np.zeros(0, np.int8)
        self.thread_role = self._roles(tr)
        # memcpys executed on this device by this process (all, incl. peer)
        mm = (tr.mc_pid == pid) & (tr.mc[:, 2] == dev)
        self.mc_idx = np.flatnonzero(mm)
        self.mc_start = tr.mc[self.mc_idx, 0]
        self.mas, _, self.mtid = self._api(tr, pid, tr.mc[self.mc_idx, 4])
        self.klab = np.full(len(self.ks), UNK, np.int64)
        self.mlab = np.full(len(self.mc_idx), UNK, np.int64)
        self.label_src = None
        self.step_start = {}
        self.step_text = {}
        self.hsh = {}

    def _roles(self, tr):
        """tid -> role: 'ce' (issues DMA/stream-write driver calls), 'sync'
        (mostly blocking synchronize calls), else 'other'."""
        roles = {}
        if not len(self.o_tid):
            return roles
        names = tr.api_names
        for tid in np.unique(self.o_tid):
            m = self.o_tid == tid
            ns = {names[i] for i in np.unique(self.o_name[m])}
            dur = (self.o_end[m] - self.o_start[m]).astype(float)
            sync_t = dur[self.o_kind[m] == API_SYNC].sum()
            if any(n.startswith("cuMemcpy") or "WriteValue" in n for n in ns):
                roles[int(tid)] = "ce"
            elif sync_t > 0.5 * max(dur.sum(), 1.0):
                roles[int(tid)] = "sync"
            else:
                roles[int(tid)] = "other"
        return roles

    def classify_gaps(self, micro_ns):
        """Device idle gaps (no kernel, memset or non-peer memcpy of this process on
        any stream of its device; peer copies are DMA and do not count), classified
        by whether the next entry's launch call had returned before the GPU went
        idle. Also the kernels-only busy union (kS, kE)."""
        S, E, first = union_first(self.ks, self.ke)
        self.dS, self.dE = S, E
        kk = self.kcat != C["memop"]
        self.kS, self.kE, _ = union_first(self.ks[kk], self.ke[kk])
        self.gs, self.ge, self.gnext = E[:-1], S[1:], first[1:]
        glen = self.ge - self.gs
        ae = self.kae[self.gnext]
        cls = np.full(len(glen), 2, np.int8)  # 0 micro, 1 host, 2 dependency, 3 unknown
        cls[ae > self.gs] = 1
        cls[ae < 0] = 3
        cls[glen < micro_ns] = 0
        self.gcls = cls
        h = cls == 1
        self.hS, self.hE = self.gs[h], self.ge[h]
        mks, mke = self.ks[self.main], self.ke[self.main]
        self.mS, self.mE, _ = union_first(mks, mke)
        self.mexcl = exclusive_time(mks, mke)

    @staticmethod
    def _api(tr, pid, corr):
        if len(tr.rt_key) == 0 or len(corr) == 0:
            z = np.full(len(corr), -1, np.int64)
            return z, z.copy(), z.copy()
        key = (np.int64(pid) << 32) | (corr & 0xFFFFFFFF)
        pos = np.clip(np.searchsorted(tr.rt_key, key), 0, len(tr.rt_key) - 1)
        ok = (tr.rt_key[pos] == key) & (corr != 0)
        return (
            np.where(ok, tr.rt_start[pos], -1),
            np.where(ok, tr.rt_end[pos], -1),
            np.where(ok, tr.rt_tid[pos], -1),
        )

    # labels -------------------------------------------------------------
    def set_main_labels(self, lab_main, src):
        self.klab[:] = UNK
        self.klab[self.main] = lab_main
        self.label_src = src
        # other streams / memcpys: last main-stream kernel launched before them
        mk = self.kas[self.main]
        ok = mk >= 0
        order = np.argsort(mk[ok], kind="stable")
        hk, hl = mk[ok][order], lab_main[ok][order]
        gk = self.ks[self.main]

        def by_host(t, gpu_t):
            out = np.full(len(t), UNK, np.int64)
            if len(hk):
                j = np.searchsorted(hk, t, side="right") - 1
                good = (t >= 0) & (j >= 0)
                out[good] = hl[j[good]]
            miss = t < 0
            if miss.any() and len(gk):
                j = np.searchsorted(gk, gpu_t[miss], side="right") - 1
                out[np.flatnonzero(miss)[j >= 0]] = lab_main[j[j >= 0]]
            return out

        other = np.flatnonzero(self.kst != self.main_stream)
        self.klab[other] = by_host(self.kas[other], self.ks[other])
        if len(self.mc_idx):
            self.mlab = by_host(self.mas, self.mc_start)

    def fill_main_by_host(self, lab):
        """Give unlabelled main-stream entries (memops) the label of the last
        labelled main-stream entry launched before them."""
        t = self.kas[self.main]
        good = (lab != UNK) & (t >= 0)
        if not good.any():
            return lab
        o = np.argsort(t[good], kind="stable")
        tk, tl = t[good][o], lab[good][o]
        miss = np.flatnonzero((lab == UNK) & (t >= 0))
        j = np.searchsorted(tk, t[miss], side="right") - 1
        lab = lab.copy()
        lab[miss[j >= 0]] = tl[j[j >= 0]]
        return lab

    def nvtx_labels(self, ranges, nums):
        starts = np.array([r[0] for r in ranges], np.int64)
        nums = np.asarray(nums, np.int64)
        t = self.kas[self.main]
        if len(starts) == 0:
            return np.full(len(t), UNK, np.int64)
        j = np.searchsorted(starts, t, side="right") - 1
        return np.where((t >= 0) & (j >= 0), nums[np.clip(j, 0, None)], UNK)

    def anchor_labels(self, anchor_ids):
        is_a = np.isin(self.kname[self.main], anchor_ids)
        c = np.cumsum(is_a) - 1
        return np.where(c >= 0, c, UNK).astype(np.int64)

    def map_ranges(self, ranges):
        """Label of each host range = modal label of the main-stream kernels
        launched inside it (UNK if none)."""
        mk, ml = self.kas[self.main], self.klab[self.main]
        ok = (mk >= 0) & (ml != UNK)
        t, lab = mk[ok], ml[ok]
        o = np.argsort(t, kind="stable")
        t, lab = t[o], lab[o]
        starts = [r[0] for r in ranges] + [I64_MAX]
        out = []
        for i in range(len(ranges)):
            a = np.searchsorted(t, starts[i], "left")
            b = np.searchsorted(t, starts[i + 1], "left")
            if b > a:
                vals, cnt = np.unique(lab[a:b], return_counts=True)
                out.append(int(vals[np.argmax(cnt)]))
            else:
                out.append(UNK)
        return out


def present_families(tr):
    """Step-NVTX families present in the trace, in STEP_NVTX_FAMILIES order."""
    texts = {t for (_, _, t, _, _) in tr.nvtx}
    return [fam for fam, pat in STEP_NVTX_FAMILIES
            if any(re.search(pat, t) for t in texts)]


def choose_step_rx(tr, user_rx, family=None):
    """-> (regex or None, family). user_rx 'none' forces anchor labelling;
    family forces one STEP_NVTX_FAMILIES entry (diff mode picks one common to A
    and B); else the first family present wins."""
    if user_rx:
        if user_rx.lower() == "none":
            return None, "anchor"
        return re.compile(user_rx), "user"
    if family == "anchor":
        return None, "anchor"
    fams = present_families(tr)
    if family is not None:
        if family not in fams:
            return None, "anchor"
        fams = [family]
    for fam, pat in STEP_NVTX_FAMILIES:
        if fam in fams:
            return re.compile(pat), fam
    return None, "anchor"


def map_ranges_by_gpu(ref, v, ranges, min_share=0.5):
    """Reference label of each of v's own host step ranges, found on the GPU
    timeline: the main-stream kernels v launched inside the range are placed in
    the reference rank's GPU step windows (TP collectives keep the ranks' GPU
    timelines within ~1 ms of each other, steps last ~100+ ms; host clocks can
    differ by a whole launch lead, up to the command-buffer depth). Modal label,
    UNK below min_share; duplicates and non-increasing labels are set to UNK."""
    labels = list(ref.labels)
    if not labels or not ranges:
        return [UNK] * len(ranges)
    wst = np.array([ref.win[s][0] for s in labels], np.int64)
    wen = np.array([ref.win[s][1] for s in labels], np.int64)
    lab_arr = np.array(labels, np.int64)
    mk, mg = v.kas[v.main], v.ks[v.main]
    ok = mk >= 0
    o = np.argsort(mk[ok], kind="stable")
    hk, gk = mk[ok][o], mg[ok][o]
    starts = [r[0] for r in ranges] + [I64_MAX]
    out = []
    for i in range(len(ranges)):
        a = np.searchsorted(hk, starts[i], "left")
        b = np.searchsorted(hk, starts[i + 1], "left")
        t = gk[a:b]
        j = np.searchsorted(wst, t, side="right") - 1
        good = (j >= 0) & (t < wen[np.clip(j, 0, None)])
        if not good.any():
            out.append(UNK)
            continue
        vals, cnt = np.unique(lab_arr[j[good]], return_counts=True)
        k = int(np.argmax(cnt))
        out.append(int(vals[k]) if cnt[k] >= min_share * len(t) else UNK)
    seen = Counter(x for x in out if x != UNK)
    out = [x if x == UNK or seen[x] == 1 else UNK for x in out]
    last = None
    for i, x in enumerate(out):
        if x == UNK:
            continue
        if last is not None and x <= last:
            out[i] = UNK
            continue
        last = x
    return out


def step_ranges(tr, v, rx):
    if rx is None:
        return []
    rr = [(s, e, t, tid) for (s, e, t, p, tid) in tr.nvtx if p == v.pid and rx.search(t)]
    on_main = [r for r in rr if r[3] == v.main_tid]
    rr = on_main or rr
    return sorted((s, e, t) for (s, e, t, _) in rr)


def step_numbering(ranges):
    nums = []
    for _, _, t in ranges:
        m = re.search(r"pclb_step(\d+)", t)
        nums.append(int(m.group(1)) if m else None)
    if nums and all(n is not None for n in nums) and len(set(nums)) == len(nums):
        return nums, "number in name"
    return list(range(len(ranges))), "ordinal"


def step_tokens(text):
    m = re.search(r"_tok(\d+)", text)
    if m:
        return int(m.group(1))
    m = re.match(r"execute_context_\d+\((\d+)\)_generation_\d+\((\d+)\)", text)
    if m:
        return int(m.group(1)) + int(m.group(2))
    m = re.match(r"execute_(\d+)_context_", text)
    if m:
        return int(m.group(1))
    return None


def align(ref, v, min_match):
    """Offset off with v.main[vk[i+off]] ~ ref.main[rk[i]] over the real kernels
    (rk, vk = main-stream positions that are not memops); returns
    (off, match, dt_us)."""
    if ref.tr is not v.tr:
        return None
    rk, vk = ref.main_kpos, v.main_kpos
    rn, re_ = ref.kname[ref.main][rk], ref.ke[ref.main][rk]
    vn, ve = v.kname[v.main][vk], v.ke[v.main][vk]
    n, m = len(rn), len(vn)
    if n < 50 or m < 50:
        return None
    cands = set()
    for frac in (0.2, 0.4, 0.6, 0.8):
        i = int(n * frac)
        j = int(np.searchsorted(ve, re_[i]))
        for jj in (j - 1, j):
            cands.update(jj + d - i for d in range(-48, 49))
    res = []
    for off in cands:
        lo, hi = max(0, -off), min(n, m - off)
        if hi - lo < 0.2 * min(n, m):
            continue
        step = max(1, (hi - lo) // 20000)
        a = rn[lo:hi:step]
        b = vn[lo + off: hi + off: step]
        match = float(np.mean(a == b))
        dt = float(np.median(np.abs(re_[lo:hi:step] - ve[lo + off: hi + off: step])))
        res.append((match, dt, off))
    if not res:
        return None
    best = max(r[0] for r in res)
    match, dt, off = min((r for r in res if r[0] >= best - 0.005), key=lambda r: r[1])
    lo, hi = max(0, -off), min(n, m - off)
    match = float(np.mean(rn[lo:hi] == vn[lo + off: hi + off]))
    dt = float(np.median(np.abs(re_[lo:hi] - ve[lo + off: hi + off])))
    if match < min_match:
        return None
    return off, match, dt / 1e3


def step_windows(v):
    lab = v.klab[v.main]
    ks, ke = v.ks[v.main], v.ke[v.main]
    kas, kae = v.kas[v.main], v.kae[v.main]
    win, host, count = {}, {}, {}
    pos = group_positions(lab)
    labels = sorted(pos)
    for s in labels:
        p = pos[s]
        a = kas[p]
        win[s] = [int(ks[p].min()), int(ke[p].max())]
        host[s] = [int(a[a >= 0].min()) if (a >= 0).any() else -1, -1]
        count[s] = len(p)
    for a, b in zip(labels, labels[1:]):
        win[a][1] = win[b][0]
        host[a][1] = host[b][0]
    for s in labels:
        if host[s][1] < 0 and host[s][0] >= 0:
            host[s][1] = int(kae[pos[s]].max())
    return labels, win, host, count


# -------------------------------------------------------------------- capture
def mark_batch_end(tr, v, be_rx=None):
    """Batch-end planner/pull kernels of rank view v -> v.is_be (bool per kernel).

    A kernel is batch-end when it is in the pclb_plan/pclb_pull class (or matches
    --be-kernel) AND its launch call started after the step's last router launch
    (v.route_cat on the main stream). Batch-end work is launched from the last MoE
    layer's post_moe, after every router of the step; a per-layer *plan*/*pull*
    kernel (e.g. a mid-step or CE-path planner) is launched before the last
    router, so a name change can never move the BE landmark into the layers."""
    if be_rx is not None:
        ids = [n for n in np.unique(v.kname) if be_rx.search(tr.name(n))]
        cand = np.isin(v.kname, ids)
    else:
        cand = np.isin(v.kcat, [C["pclb_plan"], C["pclb_pull"]])
    mcat, mlab, mkas = v.kcat[v.main], v.klab[v.main], v.kas[v.main]
    sel = (mcat == v.route_cat) & (mkas >= 0) & (mlab != UNK)
    last = {}
    if sel.any():
        u, inv = np.unique(mlab[sel], return_inverse=True)
        mx = np.full(len(u), np.iinfo(np.int64).min, np.int64)
        np.maximum.at(mx, inv, mkas[sel])
        last = dict(zip(u.tolist(), mx.tolist()))
    is_be = np.zeros(len(v.ks), bool)
    ci = np.flatnonzero(cand & (v.klab != UNK) & (v.kas >= 0))
    if len(ci):
        thr = np.array([last.get(int(x), I64_MAX) for x in v.klab[ci]], np.int64)
        is_be[ci[v.kas[ci] > thr]] = True
    v.is_be = is_be
    v.is_planpull_layer = cand & ~is_be


def step_boundary_info(tr, v, steps, fwd_ids):
    """How the step boundary falls on rank v: modal first / last main-stream
    kernel of a steady step (launch order) and the position of the forward-anchor
    kernel (number of the step's main-stream kernels launched before it)."""
    lab, kas, names = v.klab[v.main], v.kas[v.main], v.kname[v.main]
    pos = group_positions(lab)
    firsts, lasts, fpos = Counter(), Counter(), []
    n = 0
    for s in steps:
        p = pos.get(s)
        if p is None:
            continue
        p = p[kas[p] >= 0]
        if not len(p):
            continue
        p = p[np.argsort(kas[p], kind="stable")]
        n += 1
        firsts[tr.name(names[p[0]])] += 1
        lasts[tr.name(names[p[-1]])] += 1
        hit = np.flatnonzero(np.isin(names[p], fwd_ids)) if len(fwd_ids) else []
        if len(hit):
            fpos.append(int(hit[0]))
    if not n:
        return {}
    (f0, c0), (l0, c1) = firsts.most_common(1)[0], lasts.most_common(1)[0]
    return {"first": f0, "first_share": c0 / n, "last": l0, "last_share": c1 / n,
            "fwd_found_share": len(fpos) / n,
            "fwd_pos_med": float(np.median(fpos)) if fpos else float("nan")}


class Capture:
    """One loaded, step-labelled nsys capture."""

    def __init__(self, path, args, steps_spec=None, tokens="all", tag="", trace=None,
                 family=None):
        self.path, self.tag = path, tag
        tr = self.tr = trace if trace is not None else Trace(path)
        rmap, self.rank_source = identify_ranks(tr)
        views = [RankView(tr, r, p, d) for r, p, d in rmap]
        by_rank = {v.rank: v for v in views}
        self.families_present = present_families(tr)
        rx, fam = choose_step_rx(tr, args.step_nvtx, family)
        nv = {v.rank: step_ranges(tr, v, rx) for v in views}
        with_nvtx = [r for r in nv if nv[r]]
        if args.ref_rank is not None and args.ref_rank in by_rank:
            ref = by_rank[args.ref_rank]
        elif with_nvtx:
            ref = by_rank[max(with_nvtx, key=lambda r: (len(nv[r]), -r))]
        else:
            ref = views[0]
        self.notes = []
        self.step_meta = {}
        if nv[ref.rank]:
            nums, how = step_numbering(nv[ref.rank])
            ref_lab = ref.nvtx_labels(nv[ref.rank], nums)
            self.step_source = (f"NVTX [{fam}] '{nv[ref.rank][0][2][:40]}' ({how}) "
                                f"on rank {ref.rank}")
            for (_s, _e, t), n in zip(nv[ref.rank], nums):
                self.step_meta[n] = {"tokens": step_tokens(t), "nvtx": t}
        else:
            if fam != "anchor":
                self.notes.append(f"no [{fam}] step ranges on rank {ref.rank}'s process:"
                                  " anchor-kernel labelling")
            fam, rx = "anchor", None
            nv = {r: [] for r in nv}
            arx = re.compile(args.step_anchor)
            ids = [i for i in np.unique(ref.kname) if arx.search(tr.name(i))]
            if not ids:
                sys.exit(f"{path}: no step NVTX ranges and no --step-anchor kernel found")
            ref_lab = ref.anchor_labels(ids)
            self.step_source = f"anchor kernel /{args.step_anchor}/ on rank {ref.rank} (no step NVTX)"
        self.step_family, self.step_rx = fam, rx
        ref.set_main_labels(ref_lab, "reference")
        ref.labels, ref.win, ref.host, ref.count = step_windows(ref)
        self.align_info = {}
        for v in views:
            if v is ref:
                continue
            al = align(ref, v, args.min_align_match)
            if al is not None:
                off, match, dt = al
                lab = np.full(len(v.main), UNK, np.int64)
                i = np.arange(len(v.main_kpos)) - off
                ok = (i >= 0) & (i < len(ref.main_kpos))
                lab[v.main_kpos[ok]] = ref_lab[ref.main_kpos[i[ok]]]
                lab = v.fill_main_by_host(lab)
                info = {"offset": off, "match": match, "dt_med_us": dt}
                if nv[v.rank]:
                    # own ranges -> reference labels on the GPU timeline, then the
                    # same last-range-start rule: share of kernels labelled alike
                    own = v.nvtx_labels(nv[v.rank], map_ranges_by_gpu(ref, v, nv[v.rank]))
                    both = (own != UNK) & (lab != UNK)
                    if both.any():
                        info["own_nvtx_agree"] = float(np.mean(own[both] == lab[both]))
                v.set_main_labels(lab, "aligned")
            elif nv[v.rank]:
                # Own ranges carry ordinal numbers (vLLM family) that are not offset to
                # the reference (ranks start capturing at different points), so they
                # are mapped to reference labels by GPU time, never used as is.
                nums = map_ranges_by_gpu(ref, v, nv[v.rank])
                n_ok = sum(1 for x in nums if x != UNK)
                if n_ok and n_ok >= 0.5 * len(nums):
                    v.set_main_labels(v.nvtx_labels(nv[v.rank], nums), "own NVTX (GPU-time mapped)")
                    info = {"fallback": f"own NVTX mapped to r{ref.rank} labels by GPU time"
                                        f" ({n_ok}/{len(nums)} ranges)"}
                    self.notes.append(f"rank {v.rank}: alignment failed; own step ranges mapped to"
                                      f" r{ref.rank}'s labels on the GPU timeline ({n_ok}/{len(nums)})")
                else:
                    info = {"fallback": "alignment failed, own NVTX not mappable; rank skipped"}
                    self.notes.append(f"rank {v.rank}: alignment failed and only {n_ok}/{len(nums)}"
                                      " own step ranges map to reference steps -> skipped")
            else:
                info = {"fallback": "unlabelled (alignment failed); rank skipped"}
                self.notes.append(f"rank {v.rank}: alignment failed, no NVTX -> skipped")
            self.align_info[v.rank] = info
        views = [v for v in views if v.label_src is not None]
        self.views, self.ref = views, ref
        self.by_rank = {v.rank: v for v in views}
        fwd_rx = re.compile(args.fwd_anchor) if args.fwd_anchor else None
        self.fwd_ids = ([n_ for n_ in np.unique(tr.k_name) if fwd_rx.search(tr.name(n_))]
                        if fwd_rx is not None else [])
        be_rx = re.compile(args.be_kernel) if args.be_kernel else None
        wait_rx = re.compile(args.wait_nvtx) if args.wait_nvtx else None

        # ---- per-rank windows, host step markers, hsh flags, landmarks' kernel sets
        for v in views:
            v.classify_gaps(args.micro_gap_us * 1e3)
            v.labels, v.win, v.host, v.count = step_windows(v)
            rr = nv[v.rank]
            v.step_start_src = "first launch call"
            if rr:
                for (s, _e, t), lab in zip(rr, v.map_ranges(rr)):
                    if lab != UNK and lab not in v.step_start:
                        v.step_start[lab] = int(s)
                        v.step_text[lab] = t
                if v.step_start:
                    v.step_start_src = f"own [{fam}] NVTX range start"
            hr = sorted((s, e, t) for (s, e, t, p, _) in tr.nvtx if p == v.pid and HSH_NVTX.search(t))
            if hr:
                for (_s, _e, t), lab in zip(hr, v.map_ranges(hr)):
                    if lab != UNK:
                        v.hsh[lab] = int(HSH_NVTX.search(t).group(1))
            mcat = v.kcat[v.main]
            v.route_cat = next((C[c] for c in ("pclb_route", "moe_route", "moe")
                                if (mcat == C[c]).any()), C["moe"])
            mark_batch_end(tr, v, be_rx)
            v.is_fwd = np.isin(v.kname, self.fwd_ids) if self.fwd_ids else np.zeros(len(v.ks), bool)
            # main-thread host wait ranges (NVTX), e.g. around CE / GPU spin-waits
            ws = [(s, e) for (s, e, t, p, tid) in tr.nvtx
                  if wait_rx is not None and p == v.pid and tid == v.main_tid
                  and wait_rx.search(t) and not (rx is not None and rx.search(t))]
            v.waitS, v.waitE = union([w[0] for w in ws], [w[1] for w in ws])

        # ---- steady steps
        common = set(views[0].labels)
        for v in views[1:]:
            common &= set(v.labels)
        common = sorted(common)
        pred = parse_steps(steps_spec)
        ref_labels = ref.labels
        self.edges = (set() if args.keep_edges
                      else ({ref_labels[0], ref_labels[-1]} if ref_labels else set()))
        partial = defaultdict(list)
        for v in views:
            if not v.count or not common:
                continue
            mc = np.median([v.count[s] for s in common])
            for s in common:
                if v.count[s] < 0.9 * mc:
                    partial[s].append(v.rank)
        self.partial = set(partial)
        self.partial_ranks = dict(partial)
        steps = [s for s in common if pred(s) and s not in self.edges and s not in partial]
        self.tok_dropped = []
        toks = {s: self.step_meta.get(s, {}).get("tokens") for s in steps}
        known = [t for t in toks.values() if t is not None]
        self.tok_mode = Counter(known).most_common(1)[0][0] if known else None
        if tokens != "all" and known:
            want = self.tok_mode if tokens == "mode" else int(tokens)
            self.tok_dropped = [s for s in steps if toks[s] is not None and toks[s] != want]
            steps = [s for s in steps if s not in self.tok_dropped]
        if not steps:
            sys.exit(f"{path}: no complete steps to analyse (check --steps / --keep-edges)")
        self.steps = steps
        self.common = common
        self.boundary = step_boundary_info(tr, ref, steps, self.fwd_ids)

    def describe_partial(self):
        out = []
        for s in sorted(self.partial):
            rr = self.partial_ranks.get(s, [])
            out.append(f"{s} (short on " + ",".join(f"r{r}" for r in rr) + ")")
        return "[" + "; ".join(out) + "]"

    def describe_boundary(self):
        b = self.boundary
        if not b:
            return "-"
        return (f"{FAMILY_BOUNDARY.get(self.step_family, self.step_family)}; steady steps open"
                f" with {b['first']} ({100 * b['first_share']:.0f}%), close with {b['last']}"
                f" ({100 * b['last_share']:.0f}%); forward anchor found in"
                f" {100 * b['fwd_found_share']:.0f}% of steps after {fmt(b['fwd_pos_med'], 0)}"
                " main-stream kernels")


# ------------------------------------------------------------------ groups (b)
def build_groups(v, moe_trigger):
    main = v.main
    cats = v.kcat[main]
    ks, ke, lab = v.ks[main], v.ke[main], v.klab[main]
    is_coll = np.isin(cats, list(COLL_IDS))
    groups = []
    run_end = -1
    last_end = None
    seen_moe = seen_attn = False
    route_k = -1
    n = len(main)
    i = 0
    pub, attn, route = C["coll_pub"], C["attn"], C["pclb_route"]
    while i < n:
        if is_coll[i]:
            j = i
            while j + 1 < n and is_coll[j + 1]:
                j += 1
            prev_end = run_end
            arrival = max(int(ks[i]), prev_end) if prev_end >= 0 else int(ks[i])
            waits = []
            first_pub = -1
            cursor = prev_end
            for p in range(i, j + 1):
                eff = max(int(ks[p]), cursor) if cursor >= 0 else int(ks[p])
                if cats[p] == pub:
                    if first_pub < 0:
                        first_pub = p
                else:
                    waits.append((int(main[p]), eff, int(ke[p])))
                cursor = max(cursor, int(ke[p]))
            kind = "attn" if seen_attn else ("moe" if seen_moe else "other")
            groups.append({
                "step": int(lab[i]), "kind": kind, "first": int(main[i]), "n": j - i + 1,
                "arrival": arrival, "prev_group_end": last_end, "end": cursor,
                "route": route_k, "pub": int(main[first_pub]) if first_pub >= 0 else -1,
                "w1": waits[0] if waits else None,
                "w2": waits[1] if len(waits) > 1 else None,
            })
            run_end = max(run_end, cursor)
            last_end = cursor
            seen_moe = seen_attn = False
            route_k = -1
            i = j + 1
            continue
        c = cats[i]
        if c in moe_trigger:
            seen_moe = True
        if c == route:
            route_k = int(main[i])
        if c == attn:
            seen_attn = True
        run_end = max(run_end, int(ke[i]))
        i += 1
    cnt = Counter()
    pcnt = Counter()
    for g in groups:
        k = (g["step"], g["kind"])
        g["idx"] = cnt[k]
        cnt[k] += 1
        g["pclb_idx"] = None
        if g["kind"] == "moe" and g["route"] >= 0:
            g["pclb_idx"] = pcnt[g["step"]]
            pcnt[g["step"]] += 1
    if groups:
        a = np.array([g["prev_group_end"] if g["prev_group_end"] is not None else g["arrival"]
                      for g in groups], np.int64)
        b = np.array([g["arrival"] for g in groups], np.int64)
        hid = covered(v.hS, v.hE, a, np.maximum(a, b))
        for g, h in zip(groups, hid):
            g["hidle"] = int(h)
    return groups


# ------------------------------------------------------------- step metrics
SCALARS = (
    "h_period", "h_api", "h_blocked", "h_py", "h_nested", "n_api", "n_launch",
    "h_pre0", "h_pre0_api", "h_pre0_blk", "h_pre0_py",
    "h_prep", "h_prep_api", "h_prep_blk", "h_prep_py",
    "h_fwd0", "h_fwd0_api", "h_fwd0_blk", "h_fwd0_py",
    "h_layers", "h_layers_api", "h_layers_blk", "h_layers_py",
    "h_tail", "h_tail_api", "h_tail_blk", "h_tail_py",
    "h_fwd", "h_fwd_py", "h_inter", "h_inter_py",
    "g_period", "g_busy", "g_busy_k", "g_main_busy", "g_side_only",
    "g_idle_host", "g_idle_dep", "g_idle_micro", "g_idle_unk",
    "g_pre0", "g_pre0_in", "g_fwd_in", "lead_min", "lead_med", "n_kernels",
    "n_mid", "t_mid", "n_peer", "peer_mb", "n_ce_calls", "n_ce_copy", "n_route",
    "n_be", "n_planpull_layer",
    "h_work", "h_wait_nvtx", "gap_max", "gap_max_pre0", "gap_max_layers", "gap_max_tail",
    "gap_long_n", "gap_long_excess", "gap_long_n_layers", "gap_long_excess_layers",
) + tuple(f"hu_{g}" for g in API_GROUPS)


def step_metrics(tr, v, steps, args):
    """Per-step host/GPU metrics of rank view v. Times in ns (floats)."""
    labset = set(v.labels)
    main = v.main
    mlab, mks, mke = v.klab[main], v.ks[main], v.ke[main]
    mkas, mcat = v.kas[main], v.kcat[main]
    mfwd = v.is_fwd[main]
    pos_main = group_positions(mlab)
    pos_all = group_positions(v.klab)
    route_cat = v.route_cat
    be_mask = v.is_be
    trig_rx = re.compile(args.trig_kernel)
    trig_ids = [n_ for n_ in np.unique(v.kname) if trig_rx.search(tr.name(n_))]
    is_trig_k = np.isin(v.kname, trig_ids)
    kdur = (v.ke - v.ks).astype(float)
    peer = tr.mc_peer[v.mc_idx] if len(v.mc_idx) else np.zeros(0, bool)
    ce_tids = [t for t, r in v.thread_role.items() if r == "ce"]
    o_is_ce = np.isin(v.o_tid, ce_tids)
    o_is_copy = np.array([tr.api_names[i].startswith("cuMemcpy") for i in range(len(tr.api_names))]
                         or [False])[v.o_name] if len(v.o_name) else np.zeros(0, bool)
    o_role = np.array([v.thread_role.get(int(t), "other") for t in v.o_tid]) if len(v.o_tid) \
        else np.zeros(0, "<U5")
    gap_thr = args.hidden_gap_us * 1e3

    def h0(s):
        if s in v.step_start:
            return v.step_start[s]
        return v.host[s][0] if s in v.host and v.host[s][0] >= 0 else None

    def api_in(x, y):
        return float(covered(v.apiS, v.apiE, [x], [y])[0])

    cache = {}

    def landmarks(s):
        """(router0 pos, BE launch start, BE launch end, MoE end, router positions,
        forward-anchor pos) of step s; positions index the main-stream arrays."""
        if s in cache:
            return cache[s]
        r0 = be0 = be1 = moe_end = f0 = None
        rp = np.zeros(0, np.int64)
        if s in pos_main:
            pm = pos_main[s]
            rp = pm[(mcat[pm] == route_cat) & (mkas[pm] >= 0)]
            rp = rp[np.argsort(mkas[rp], kind="stable")]
            if len(rp):
                r0 = int(rp[0])
            fp = pm[mfwd[pm] & (mkas[pm] >= 0)]
            if r0 is not None:
                fp = fp[mkas[fp] <= mkas[r0]]
            if len(fp):
                f0 = int(fp[np.argmin(mkas[fp])])
        if s in pos_all:
            pa = pos_all[s]
            bi = pa[be_mask[pa] & (v.kas[pa] >= 0)]
            if len(bi):
                be0, be1 = int(v.kas[bi].min()), int(v.kae[bi].max())
            if be0 is not None and s in pos_main:
                pm = pos_main[s]
                before = pm[(mkas[pm] >= 0) & (mkas[pm] < be0) & (mcat[pm] != C["memop"])]
                if len(before):
                    moe_end = int(mke[before[np.argmax(mkas[before])]])
        cache[s] = (r0, be0, be1, moe_end, rp, f0)
        return cache[s]

    out = {}
    for s in steps:
        if s not in labset or (s + 1) not in labset:
            continue
        a, b = h0(s), h0(s + 1)
        if a is None or b is None or b <= a:
            continue
        d = {k: float("nan") for k in SCALARS}
        # ---- host totals
        L = float(b - a)
        api_u = api_in(a, b)
        blk_u = float(covered(v.blkS, v.blkE, [a], [b])[0])
        d.update(h_period=L, h_api=api_u, h_blocked=blk_u, h_py=L - api_u)
        i0 = int(np.searchsorted(v.h_start, a))
        i1 = int(np.searchsorted(v.h_start, b))
        lo = i0 - 1 if (i0 > 0 and v.h_end[i0 - 1] > a) else i0
        st = np.maximum(v.h_start[lo:i1], a)
        en = np.minimum(v.h_end[lo:i1], b)
        du = np.maximum(en - st, 0)
        bl = np.minimum(covered(v.blkS, v.blkE, st, en), du)
        cnt = (v.h_start[lo:i1] >= a).astype(float)
        nm = v.h_name[lo:i1]
        d["api"] = {tr.api_names[k_]: x for k_, x in agg_by(nm, cnt, du, bl).items()}
        gidx = tr.api_group_lut[nm] if len(nm) else np.zeros(0, np.int8)
        for gi_, g_ in enumerate(API_GROUPS):
            m_ = gidx == gi_
            d[f"hu_{g_}"] = float((du[m_] - bl[m_]).sum())
        # known host waits: main-thread NVTX ranges matching --wait-nvtx, minus the
        # API time inside them (zero when the capture has no such ranges)
        wt = 0.0
        if len(v.waitS):
            j0 = int(np.searchsorted(v.waitE, a, side="right"))
            j1 = int(np.searchsorted(v.waitS, b, side="left"))
            ws_ = np.clip(v.waitS[j0:j1], a, b)
            we_ = np.clip(v.waitE[j0:j1], a, b)
            wt = float((we_ - ws_).sum() - covered(v.apiS, v.apiE, ws_, we_).sum())
        d["h_wait_nvtx"] = wt
        # host work = period minus time spent waiting for the GPU (blocked launches,
        # synchronize calls) and NVTX-marked host waits. Untraced CPU spin-waits
        # (nogil C polling a GPU flag or the CE helper) are NOT removed: without
        # NVTX around them or CPU sampling they look like Python.
        d["h_work"] = L - blk_u - d["hu_sync"] - wt
        d["n_api"] = float(cnt.sum())
        d["n_launch"] = float(cnt[v.h_kind[lo:i1] == API_LAUNCH].sum())
        d["h_nested"] = float(du.sum() - api_u)
        # ---- landmarks and host segments
        r0, be0, be1, moe_end, rp, f0 = landmarks(s)
        L0 = int(mkas[r0]) if r0 is not None else None
        F0 = int(mkas[f0]) if f0 is not None else None
        if L0 is not None and be1 is not None and a <= L0 <= be1 <= b:
            segs = [("pre0", a, L0), ("layers", L0, be1), ("tail", be1, b)]
            if F0 is not None and a <= F0 <= L0:
                segs += [("prep", a, F0), ("fwd0", F0, L0)]
            for seg, x, y in segs:
                ln = float(y - x)
                ap = api_in(x, y)
                bk = float(covered(v.blkS, v.blkE, [x], [y])[0])
                d[f"h_{seg}"], d[f"h_{seg}_api"], d[f"h_{seg}_blk"] = ln, ap, bk
                d[f"h_{seg}_py"] = ln - ap
            if F0 is not None and a <= F0 <= L0:
                d["h_fwd"] = float(be1 - F0)
                d["h_fwd_py"] = d["h_fwd"] - api_in(F0, be1)
            nx = landmarks(s + 1)
            if nx[5] is not None:
                F1 = int(mkas[nx[5]])
                if F1 >= be1:
                    d["h_inter"] = float(F1 - be1)
                    d["h_inter_py"] = d["h_inter"] - api_in(be1, F1)
            R = mkas[rp].astype(np.int64)
            ends = np.append(R[1:], be1)
            ok = ends >= R
            if ok.all():
                lens = (ends - R).astype(float)
                d["layers"] = {
                    "len": lens,
                    "api": covered(v.apiS, v.apiE, R, ends).astype(float),
                    "blk": covered(v.blkS, v.blkE, R, ends).astype(float),
                }
        elif L0 is not None and a <= L0 <= b:
            ln = float(L0 - a)
            ap = api_in(a, L0)
            d["h_pre0"], d["h_pre0_api"], d["h_pre0_py"] = ln, ap, ln - ap
        d["n_route"] = float(len(rp))
        # ---- API-free main-thread gaps (hidden-wait screen); a gap belongs to the
        # segment it starts in
        k0 = int(np.searchsorted(v.apiE, a, side="right"))
        k1 = int(np.searchsorted(v.apiS, b, side="left"))
        gst = np.concatenate([[a], np.clip(v.apiE[k0:k1], a, b)])
        gen = np.concatenate([np.clip(v.apiS[k0:k1], a, b), [b]])
        gl = np.maximum(gen - gst, 0).astype(float)
        d["gap_max"] = float(gl.max())
        lg = gl >= gap_thr
        d["gap_long_n"] = float(lg.sum())
        d["gap_long_excess"] = float((gl[lg] - gap_thr).sum())
        if L0 is not None and be1 is not None and a <= L0 <= be1 <= b:
            for seg, x, y in (("pre0", a, L0), ("layers", L0, be1), ("tail", be1, b)):
                m = (gst >= x) & (gst < y)
                d[f"gap_max_{seg}"] = float(gl[m].max()) if m.any() else 0.0
            inl = (gst >= L0) & (gst < be1)
            lgl = inl & lg
            d["gap_long_n_layers"] = float(lgl.sum())
            d["gap_long_excess_layers"] = float((gl[lgl] - gap_thr).sum())
            if inl.any() and len(rp):
                k = int(np.argmax(np.where(inl, gl, -1.0)))
                d["gap_max_layer_at"] = int(np.searchsorted(mkas[rp], gst[k], side="right") - 1)
        # ---- GPU window
        g0, g1 = v.win[s][0], v.win[s + 1][0]
        d["g_period"] = float(g1 - g0)
        busy = float(covered(v.dS, v.dE, [g0], [g1])[0])
        mbusy = float(covered(v.mS, v.mE, [g0], [g1])[0])
        d.update(g_busy=busy, g_main_busy=mbusy, g_side_only=busy - mbusy,
                 g_busy_k=float(covered(v.kS, v.kE, [g0], [g1])[0]))
        j0 = max(0, int(np.searchsorted(v.ge, g0)) - 1)
        j1 = int(np.searchsorted(v.gs, g1))
        gl = np.maximum(0, np.minimum(v.ge[j0:j1], g1) - np.maximum(v.gs[j0:j1], g0)).astype(float)
        gc = v.gcls[j0:j1]
        d["g_idle_micro"] = float(gl[gc == 0].sum())
        d["g_idle_host"] = float(gl[gc == 1].sum())
        d["g_idle_dep"] = float(gl[gc == 2].sum())
        d["g_idle_unk"] = float(gl[gc == 3].sum())
        pm = pos_main.get(s, np.zeros(0, np.int64))
        pa = pos_all.get(s, np.zeros(0, np.int64))
        d["g_excl"] = np.bincount(GROUP_OF_CAT[mcat[pm]], weights=v.mexcl[pm].astype(float),
                                  minlength=NG)
        d["g_raw"] = np.bincount(GROUP_OF_CAT[v.kcat[pa]], weights=kdur[pa], minlength=NG)
        d["kn"] = {tr.name(k_): x for k_, x in
                   agg_by(v.kname[pa], np.ones(len(pa)), kdur[pa]).items()}
        d["n_kernels"] = float(len(pa))
        d["n_be"] = float(be_mask[pa].sum())
        d["n_planpull_layer"] = float(v.is_planpull_layer[pa].sum())
        lead = (mks[pm] - mkas[pm])[mkas[pm] >= 0].astype(float)
        if len(lead):
            d["lead_min"], d["lead_med"] = float(lead.min()), float(np.median(lead))
        if r0 is not None:
            d["g_pre0_in"] = float(mks[r0] - g0)
            if f0 is not None:
                d["g_fwd_in"] = float(mks[r0] - mks[f0])
            prev = landmarks(s - 1)[3] if (s - 1) in labset else None
            if prev is not None:
                d["g_pre0"] = float(mks[r0] - prev)
        # ---- trig / gate / CE
        tm = pa[is_trig_k[pa]]
        d["n_mid"], d["t_mid"] = float(len(tm)), float(kdur[tm].sum())
        d["mid"] = {tr.name(k_): x for k_, x in
                    agg_by(v.kname[tm], np.ones(len(tm)), kdur[tm]).items()}
        if len(v.mc_idx):
            pc = np.flatnonzero(peer & (v.mlab == s))
            d["n_peer"] = float(len(pc))
            d["peer_mb"] = float(tr.mc[v.mc_idx[pc], 6].sum()) / 1e6
        else:
            d["n_peer"], d["peer_mb"] = 0.0, 0.0
        k0 = int(np.searchsorted(v.o_start, a))
        k1 = int(np.searchsorted(v.o_start, b))
        osl = slice(k0, k1)
        d["n_ce_calls"] = float(o_is_ce[osl].sum())
        d["n_ce_copy"] = float((o_is_ce[osl] & o_is_copy[osl]).sum())
        keys = [f"{rl}:{tr.api_names[n_]}" for rl, n_ in zip(o_role[osl], v.o_name[osl])]
        od = defaultdict(lambda: [0.0, 0.0])
        for kk, du_ in zip(keys, (v.o_end[osl] - v.o_start[osl]).astype(float)):
            od[kk][0] += 1
            od[kk][1] += du_
        d["oth"] = dict(od)
        d["trig"] = bool(len(tm) > 0)
        d["copies"] = bool(d["n_peer"] > 0 or d["n_ce_copy"] > 0)
        d["hsh"] = v.hsh.get(s)
        out[s] = d
    # gate: a trig step's CE job issued copies, in the step itself or spilling
    # into the next step when that step is not a trig step itself
    for s, d in out.items():
        nx = out.get(s + 1)
        spill = nx is not None and not nx["trig"] and nx["copies"]
        d["gate"] = bool(d["trig"] and (d["copies"] or spill))
        d["spill"] = bool(d["trig"] and not d["copies"] and spill)
    return out


def contention(tr, v, windows, near_us=20.0):
    """Main-thread API call durations (blocked time removed) when overlapping
    another thread's driver call vs not. windows = sorted [(a, b)] host windows."""
    if not len(windows) or not len(v.o_start) or not len(v.h_start):
        return None
    wa = np.array([w[0] for w in windows], np.int64)
    wb = np.array([w[1] for w in windows], np.int64)
    j = np.searchsorted(wa, v.h_start, side="right") - 1
    inwin = (j >= 0) & (v.h_start < wb[np.maximum(j, 0)])
    oj = np.searchsorted(wa, v.o_start, side="right") - 1
    o_inwin = (oj >= 0) & (v.o_start < wb[np.maximum(oj, 0)])
    nonblocking = v.o_kind != API_SYNC
    res = {"n_steps": len(windows), "roles": {}}
    dur = (v.h_end - v.h_start - v.h_blk).astype(float)
    for role in sorted(set(v.thread_role.values())) + ["any"]:
        tids = [t for t, r in v.thread_role.items() if role in ("any", r)]
        osel = np.isin(v.o_tid, tids) & nonblocking
        if not osel.any():
            continue
        oS, oE = union(v.o_start[osel], v.o_end[osel])
        ov = (covered(oS, oE, v.h_start, v.h_end) > 0) & inwin
        no = (~ov) & inwin
        # distance from a call to the nearest other-thread interval
        i = np.searchsorted(oS, v.h_end, side="left")
        nxt = np.where(i < len(oS), oS[np.minimum(i, len(oS) - 1)] - v.h_end, I64_MAX)
        ip = np.searchsorted(oE, v.h_start, side="right") - 1
        prv = np.where(ip >= 0, v.h_start - oE[np.maximum(ip, 0)], I64_MAX)
        near = no & (np.minimum(nxt, prv) < near_us * 1e3)
        per = {}
        tot_excess = 0.0
        for nid in np.unique(v.h_name[ov]):
            m_ov = ov & (v.h_name == nid)
            m_no = no & (v.h_name == nid)
            m_nr = near & (v.h_name == nid)
            if m_no.sum() < 5:
                continue
            mno = float(np.median(dur[m_no]))
            ex = float((dur[m_ov] - mno).sum())
            tot_excess += ex
            per[tr.api_names[nid]] = {
                "n_ov": int(m_ov.sum()), "n_no": int(m_no.sum()), "n_near": int(m_nr.sum()),
                "med_ov_us": float(np.median(dur[m_ov])) / 1e3, "med_no_us": mno / 1e3,
                "med_near_us": float(np.median(dur[m_nr])) / 1e3 if m_nr.any() else float("nan"),
                "mean_ov_us": float(dur[m_ov].mean()) / 1e3, "mean_no_us": float(dur[m_no].mean()) / 1e3,
                "excess_us_per_step": ex / 1e3 / len(windows),
                "ex_sum_ns": ex, "ex_sq_ns2": float(((dur[m_ov] - mno) ** 2).sum()),
            }
        # how much of the other threads' call time overlaps main-thread API time
        o_in = osel & o_inwin
        o_tot = float((v.o_end[o_in] - v.o_start[o_in]).sum())
        o_cov = float(covered(v.apiS, v.apiE, v.o_start[o_in], v.o_end[o_in]).sum())
        res["roles"][role] = {
            "n_other_calls_per_step": float(o_in.sum()) / len(windows),
            "other_call_us_per_step": o_tot / 1e3 / len(windows),
            "other_call_overlap_main_api_pct": 100.0 * o_cov / o_tot if o_tot > 0 else float("nan"),
            "n_main_calls_overlapping_per_step": float(ov.sum()) / len(windows),
            "excess_us_per_step": tot_excess / 1e3 / len(windows),
            "per_api": per,
        }
    return res


# ------------------------------------------------------------ analyses (A)
def analyze_a(v, steps, args, sm):
    thr = args.micro_gap_us * 1e3
    gs, ge, gcls = v.gs, v.ge, v.gcls
    mks, mke = v.ks[v.main], v.ke[v.main]
    mgs, mge = v.mE[:-1], v.mS[1:]
    _, _, mfirst = union_first(mks, mke)
    mnext = mfirst[1:]
    mkas, mkae = v.kas[v.main], v.kae[v.main]
    mlab = v.klab[v.main]
    mcat = v.kcat[v.main]
    mdur = (mke - mks).astype(float)
    out = {}
    for s in steps:
        ws, we = v.win[s]
        W = we - ws
        busy = float(covered(v.dS, v.dE, [ws], [we])[0])
        sel = (gs >= ws) & (ge <= we)
        glen = (ge[sel] - gs[sel]).astype(float)
        cl = gcls[sel]
        micro, host, dep, unk = cl == 0, cl == 1, cl == 2, cl == 3
        msel = (mgs >= ws) & (mge <= we)
        mlen = (mge[msel] - mgs[msel]).astype(float)
        q = mnext[msel]
        qa_e = mkae[q]
        lo = mkas[np.maximum(q - 1, 0)]
        hi = mkas[q]
        mmicro = mlen < thr
        mhost = (~mmicro) & (qa_e > mgs[msel])
        n_ev = (np.searchsorted(v.wait_event_t, hi)
                - np.searchsorted(v.wait_event_t, lo, side="right"))
        n_va = (np.searchsorted(v.wait_value_t, hi)
                - np.searchsorted(v.wait_value_t, lo, side="right"))
        mev = (~mmicro) & ~mhost & (n_ev > 0)
        mva = (~mmicro) & ~mhost & ~mev & (n_va > 0)
        mdep = (~mmicro) & ~mhost & ~mev & ~mva
        pos = np.flatnonzero(mlab == s)
        a = mkas[pos]
        okp = pos[a >= 0]
        lead = (mks[okp] - mkas[okp]).astype(float)
        qdel = (mks[okp] - mkae[okp]).astype(float)
        cls = {}
        for name in ("coll_pub", "coll_wait", "coll", "pclb", "moe", "attn", "gemm"):
            m = np.isin(mcat[pos], list(PCLB_IDS)) if name == "pclb" else mcat[pos] == C[name]
            cls[name] = float(mdur[pos][m].sum()) / 1e6
        host_frac = float(glen[host].sum()) / W if W > 0 else float("nan")
        lead_min = float(lead.min()) / 1e3 if len(lead) else float("nan")
        if host_frac >= args.host_bound_frac:
            verdict = "HOST"
        elif not math.isnan(lead_min) and lead_min < args.lead_floor_us:
            verdict = "MARGINAL"
        else:
            verdict = "GPU"
        h = sm.get(s, {})
        nan = float("nan")
        busy_k = float(covered(v.kS, v.kE, [ws], [we])[0])
        out[s] = {
            "window_ms": W / 1e6,
            "busy_pct": 100.0 * busy / W if W > 0 else nan,
            "busy_kernels_pct": 100.0 * busy_k / W if W > 0 else nan,
            "idle_host_ms": float(glen[host].sum()) / 1e6,
            "idle_dep_ms": float(glen[dep].sum()) / 1e6,
            "idle_micro_ms": float(glen[micro].sum()) / 1e6,
            "idle_unknown_ms": float(glen[unk].sum()) / 1e6,
            "n_host_gaps": int(host.sum()),
            "max_host_gap_us": float(glen[host].max()) / 1e3 if host.any() else 0.0,
            "main_gap_host_ms": float(mlen[mhost].sum()) / 1e6,
            "main_gap_event_ms": float(mlen[mev].sum()) / 1e6,
            "main_gap_value_ms": float(mlen[mva].sum()) / 1e6,
            "main_gap_dep_ms": float(mlen[mdep].sum()) / 1e6,
            "main_gap_micro_ms": float(mlen[mmicro].sum()) / 1e6,
            "lead_min_us": lead_min,
            "lead_p10_us": pct(lead, 10) / 1e3,
            "lead_med_ms": med(lead) / 1e6,
            "queue_delay_med_us": med(qdel) / 1e3,
            "host_period_ms": h.get("h_period", nan) / 1e6,
            "host_api_ms": h.get("h_api", nan) / 1e6,
            "host_blocked_ms": h.get("h_blocked", nan) / 1e6,
            "host_py_ms": h.get("h_py", nan) / 1e6,
            "busy_ms": busy / 1e6,
            "n_launch": h.get("n_launch", nan),
            "main_class_ms": cls,
            "verdict": verdict,
        }
    return out


def analyze_b(views, steps, keep_kind=("moe", "attn", "other")):
    stepset = set(steps)
    ranks = [v.rank for v in views]
    keyed = []
    for v in views:
        d = {}
        for g in v.groups:
            if g["step"] in stepset and g["kind"] in keep_kind and g["w1"] is not None:
                d[(g["step"], g["kind"], g["idx"])] = g
        keyed.append(d)
    keys = set(keyed[0])
    for d in keyed[1:]:
        keys &= set(d)
    rows = []
    for key in sorted(keys):
        gs = [d[key] for d in keyed]
        A = np.array([g["arrival"] for g in gs], float)
        W = np.array([g["w1"][2] - g["w1"][1] for g in gs], float)
        E1 = np.array([g["w1"][2] for g in gs], float)
        SP = np.array([g["arrival"] - g["prev_group_end"] if g["prev_group_end"] is not None
                       else np.nan for g in gs], float)
        W2 = np.array([g["w2"][2] - g["w2"][1] if g["w2"] is not None else np.nan for g in gs],
                      float)
        HI = np.array([g["hidle"] for g in gs], float)
        CSP = SP - HI
        ex = W - W.min()
        ex2 = W2 - np.nanmin(W2) if not np.isnan(W2).all() else np.zeros(len(gs))
        valid = not np.isnan(SP).any()
        rows.append({
            "step": key[0], "kind": key[1], "idx": key[2], "pclb_idx": gs[0]["pclb_idx"],
            "skew_us": (A.max() - A.min()) / 1e3,
            "cost_us": (A.max() - A.mean()) / 1e3,
            "cost_wait_us": ex.mean() / 1e3,
            "skew_wait_us": ex.max() / 1e3,
            "cost_span_us": (SP.max() - SP.mean()) / 1e3 if valid else float("nan"),
            "cost_compute_us": (CSP.max() - CSP.mean()) / 1e3 if valid else float("nan"),
            "skew_compute_us": (CSP.max() - CSP.min()) / 1e3 if valid else float("nan"),
            "host_idle_us": list(HI / 1e3),
            "compute_span_us": list(CSP / 1e3) if valid else None,
            "straggler": ranks[int(np.argmax(A))],
            "compute_straggler": ranks[int(np.argmax(CSP))] if valid else None,
            "fastest": ranks[int(np.argmin(A))],
            "excess_us": list(ex / 1e3),
            "excess2_us": list(np.nan_to_num(ex2) / 1e3),
            "wait1_min_us": W.min() / 1e3,
            "wait2_skew_us": ((np.nanmax(W2) - np.nanmin(W2)) / 1e3
                              if not np.isnan(W2).all() else float("nan")),
            "release_spread_us": (E1.max() - E1.min()) / 1e3,
            "causality_us": (A.max() - E1.min()) / 1e3,
            "_w1_k": [g["w1"][0] for g in gs],
        })
    return ranks, rows


def analyze_c(v, steps):
    main = v.main
    mcat = v.kcat[main]
    mks, mke = v.ks[main], v.ke[main]
    prev_end = np.concatenate([[-1], np.maximum.accumulate(mke)[:-1]])
    mlab = v.klab[main]
    rpos = np.flatnonzero(mcat == C["pclb_route"])
    rlab = mlab[rpos]
    nxt = {a: b for a, b in zip(v.labels, v.labels[1:])}
    # batch-end only (see mark_batch_end): a per-layer *plan*/*pull* kernel never
    # enters plan/pull/slack/budget
    plan = np.flatnonzero(v.is_be & (v.kcat == C["pclb_plan"]))
    pull = np.flatnonzero(v.is_be & (v.kcat != C["pclb_plan"]))
    layer_pp = np.flatnonzero(v.is_planpull_layer)
    mid = np.flatnonzero(v.kcat == C["pclb_mid"])
    out = {}
    for s in steps:
        rp = rpos[rlab == s]
        rd = (mke[rp] - mks[rp]).astype(float) / 1e3
        names = Counter(v.kname[main[rp]])
        d = {
            "n_route": int(len(rp)),
            "route_sum_us": float(rd.sum()),
            "route_mean_us": mean(rd),
            "route_max_us": float(rd.max()) if len(rd) else float("nan"),
            "route_us_by_layer": [float(x) for x in rd],
            "route_names": {int(k): int(c) for k, c in names.items()},
        }
        pl = plan[v.klab[plan] == s]
        pu = pull[v.klab[pull] == s]
        if len(pl):
            d["plan_us"] = float((v.ke[pl] - v.ks[pl]).sum()) / 1e3
            d["n_plan"] = int(len(pl))
        if len(pu):
            d["pull_us"] = float((v.ke[pu] - v.ks[pu]).sum()) / 1e3
            d["n_pull"] = int(len(pu))
        lp = layer_pp[v.klab[layer_pp] == s]
        if len(lp):
            d["n_planpull_layer"] = int(len(lp))
            d["planpull_layer_us"] = float((v.ke[lp] - v.ks[lp]).sum()) / 1e3
        s2 = nxt.get(s)
        r0 = rpos[rlab == s2] if s2 is not None else np.zeros(0, np.int64)
        if len(pu) and len(r0):
            p0 = int(r0[0])
            pull_end = int(v.ke[pu].max())
            r0s = int(mks[p0])
            ready = int(prev_end[p0])
            d["slack_us"] = (r0s - pull_end) / 1e3
            d["stall_us"] = (max(0, min(pull_end, r0s) - ready) / 1e3
                             if pull_end > ready else 0.0)
            d["router0_gap_us"] = (r0s - ready) / 1e3
            if len(pl):
                plan_start = int(v.ks[pl].min())
                d["budget_us"] = (ready - plan_start) / 1e3
                d["plan_to_pull_end_us"] = (pull_end - plan_start) / 1e3
            ps, pe = int(v.ks[pu].min()), pull_end
            if pe > ps:
                d["pull_main_overlap_pct"] = (100.0 * float(covered(v.mS, v.mE, [ps], [pe])[0])
                                              / (pe - ps))
        mi = mid[v.klab[mid] == s]
        if len(mi):
            agg = defaultdict(lambda: [0, 0.0, 0.0])
            for k in mi:
                du = (v.ke[k] - v.ks[k]) / 1e3
                a = agg[int(v.kname[k])]
                a[0] += 1
                a[1] += du
                a[2] = max(a[2], du)
            d["mid"] = {k: {"n": a[0], "sum_us": a[1], "max_us": a[2]} for k, a in agg.items()}
        out[s] = d
    return out


def ce_per_step(tr, v, steps):
    out = {}
    if not len(v.mc_idx):
        return out
    m = tr.mc[v.mc_idx]
    peer = tr.mc_peer[v.mc_idx]
    for s in steps:
        sel = peer & (v.mlab == s)
        if sel.any():
            dur = (m[sel, 1] - m[sel, 0]).astype(float)
            out[s] = {
                "n": int(sel.sum()),
                "mb": float(m[sel, 6].sum()) / 1e6,
                "sum_us": float(dur.sum()) / 1e3,
                "gbps_med": med(m[sel, 6] / np.maximum(dur, 1)),
            }
    return out


def analyze_d(tr, views, steps, b_rows, b_ranks):
    stepset = list(set(steps))
    m = tr.mc
    peer = tr.mc_peer
    res = {"per_name": {}, "intrinsic": {}, "bw": {}, "per_rank": {}}
    pooled = defaultdict(lambda: {"dma": [], "nodma": [], "pull": [], "nopull": []})
    ov_dma_k = {}
    bw_all = {"coll": [], "nocoll": []}
    for v in views:
        inv = peer & ((m[:, 2] == v.dev) | (m[:, 8] == v.dev) | (m[:, 9] == v.dev))
        DS, DE = union(m[inv, 0], m[inv, 1])
        pk = np.flatnonzero(v.kcat == C["pclb_pull"])
        PS, PE = union(v.ks[pk], v.ke[pk])
        sel = v.main[np.isin(v.kcat[v.main], list(COLL_IDS))]
        sel = sel[np.isin(v.klab[sel], stepset)]
        a, b = v.ks[sel], v.ke[sel]
        odma = covered(DS, DE, a, b) > 0
        opull = covered(PS, PE, a, b) > 0
        dur = (b - a).astype(float) / 1e3
        per = defaultdict(lambda: {"dma": [], "nodma": [], "pull": [], "nopull": []})
        for nm, du, od, op in zip(v.kname[sel], dur, odma, opull):
            key = tr.name(nm)
            for dct in (per[key], pooled[key]):
                dct["dma" if od else "nodma"].append(du)
                dct["pull" if op else "nopull"].append(du)
        ov_dma_k[v.rank] = dict(zip(sel.tolist(), odma.tolist()))
        res["per_rank"][v.rank] = {
            k: {"n_dma": len(x["dma"]), "med_dma_us": med(x["dma"]),
                "n_nodma": len(x["nodma"]), "med_nodma_us": med(x["nodma"]),
                "n_pull": len(x["pull"]), "med_pull_us": med(x["pull"]),
                "med_nopull_us": med(x["nopull"])}
            for k, x in per.items()
        }
        own = peer & (m[:, 2] == v.dev) & (tr.mc_pid == v.pid)
        if own.any():
            CS, CE = union(v.ks[sel], v.ke[sel])
            cs, ce = m[own, 0], m[own, 1]
            ov = covered(CS, CE, cs, ce) > 0
            bw = m[own, 6] / np.maximum(ce - cs, 1)  # bytes/ns == GB/s
            bw_all["coll"].extend(bw[ov].tolist())
            bw_all["nocoll"].extend(bw[~ov].tolist())
    for k, x in pooled.items():
        res["per_name"][k] = {
            "n_dma": len(x["dma"]), "med_dma_us": med(x["dma"]), "p90_dma_us": pct(x["dma"], 90),
            "n_nodma": len(x["nodma"]), "med_nodma_us": med(x["nodma"]),
            "p90_nodma_us": pct(x["nodma"], 90),
            "n_pull": len(x["pull"]), "med_pull_us": med(x["pull"]),
            "med_nopull_us": med(x["nopull"]),
        }
    for kind in ("moe", "attn"):
        dma, nodma = [], []
        for row in b_rows:
            if row["kind"] != kind:
                continue
            anyov = any(ov_dma_k.get(r, {}).get(k, False) for r, k in zip(b_ranks, row["_w1_k"]))
            (dma if anyov else nodma).append(row["wait1_min_us"])
        res["intrinsic"][kind] = {"n_dma": len(dma), "med_dma_us": med(dma),
                                  "n_nodma": len(nodma), "med_nodma_us": med(nodma)}
    if bw_all["coll"] or bw_all["nocoll"]:
        res["bw"] = {"n_coll": len(bw_all["coll"]), "gbps_med_coll": med(bw_all["coll"]),
                     "n_nocoll": len(bw_all["nocoll"]), "gbps_med_nocoll": med(bw_all["nocoll"])}
    n_peer = int(peer.sum())
    res["n_peer_copies"] = n_peer
    res["peer_bytes_gb"] = float(m[peer, 6].sum()) / 1e9 if n_peer else 0.0
    return res


def host_nvtx(tr, v, steps, step_rx, host_rx):
    out = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    mk = v.kas[v.main]
    ml = v.klab[v.main]
    ok = mk >= 0
    o = np.argsort(mk[ok], kind="stable")
    hk, hl = mk[ok][o], ml[ok][o]
    stepset = set(steps)
    for s, e, t, p, _ in tr.nvtx:
        if p != v.pid or (step_rx is not None and step_rx.search(t)) or not host_rx.search(t):
            continue
        j = np.searchsorted(hk, s, side="right") - 1
        lab = int(hl[j]) if j >= 0 else UNK
        if lab in stepset:
            a = out[lab][t]
            a[0] += 1
            a[1] += (e - s) / 1e3
    return out


# ------------------------------------------------------------ summaries (B)
def classify_steps(Ms, steps):
    """Global trig/gate class per step: majority over ranks."""
    trig, gate = {}, {}
    for s in steps:
        t = [M[s]["trig"] for M in Ms.values() if s in M]
        g = [M[s]["gate"] for M in Ms.values() if s in M]
        if t:
            trig[s] = sum(t) * 2 > len(t)
            gate[s] = sum(g) * 2 > len(g)
    return trig, gate


def summarize(M, steps):
    """Means over steps (ns) of every metric of one rank."""
    steps = [s for s in steps if s in M]
    n = len(steps)
    res = {"n": n, "steps": steps, "scal": {}, "sd": {}, "cnt": {}, "api": {}, "oth": {},
           "kn": {}, "g_excl": np.full(NG, np.nan), "g_raw": np.full(NG, np.nan),
           "layers": None, "mid": {}}
    if not n:
        return res
    for k in SCALARS:
        x = [M[s][k] for s in steps]
        res["scal"][k] = mean(x)
        res["sd"][k] = sd(x)
        res["cnt"][k] = int(np.sum(~np.isnan(np.asarray(x, float))))
    res["g_excl"] = np.mean([M[s]["g_excl"] for s in steps], axis=0)
    res["g_raw"] = np.mean([M[s]["g_raw"] for s in steps], axis=0)
    for fld in ("api", "oth", "kn", "mid"):
        acc = defaultdict(lambda: None)
        for s in steps:
            for kk, vals in M[s][fld].items():
                cur = acc[kk]
                acc[kk] = list(vals) if cur is None else [c + x for c, x in zip(cur, vals)]
        res[fld] = {kk: [x / n for x in vals] for kk, vals in acc.items()}
    lay = [M[s]["layers"] for s in steps if "layers" in M[s]]
    if lay:
        nl = Counter(len(x["len"]) for x in lay).most_common(1)[0][0]
        lay = [x for x in lay if len(x["len"]) == nl]
        res["layers"] = {k: np.mean([x[k] for x in lay], axis=0) for k in ("len", "api", "blk")}
        res["layers_n"] = len(lay)
    return res


def dval(sb, sa, k):
    return sb["scal"].get(k, float("nan")) - sa["scal"].get(k, float("nan"))


def dse(sb, sa, k):
    va, vb = sa["sd"].get(k, float("nan")), sb["sd"].get(k, float("nan"))
    if sa["n"] < 2 or sb["n"] < 2 or isnan(va) or isnan(vb):
        return float("nan")
    return math.sqrt(va * va / sa["n"] + vb * vb / sb["n"])


def pairing(MA_r, MB_r, max_off=6, min_n=8):
    """Best ordinal offset pairing B's steady steps with A's, judged by the
    correlation of per-step attention time (a fingerprint of the batch mix).
    Returns (corr, off, n, pairs[(a_step, b_step)]) or None."""
    gi = GROUPS.index("attention")
    a_steps, b_steps = sorted(MA_r), sorted(MB_r)
    xa = np.array([MA_r[s]["g_excl"][gi] for s in a_steps], float)
    xb = np.array([MB_r[s]["g_excl"][gi] for s in b_steps], float)
    best = None
    for off in range(-max_off, max_off + 1):
        ia = np.arange(len(xb)) + off
        ok = (ia >= 0) & (ia < len(xa))
        if ok.sum() < min_n:
            continue
        x, y = xa[ia[ok]], xb[ok]
        if x.std() == 0 or y.std() == 0:
            c = 1.0 if np.allclose(x, y) else 0.0
        else:
            c = float(np.corrcoef(x, y)[0, 1])
        if best is None or c > best[0]:
            pairs = [(a_steps[i], b_steps[j]) for j, i in enumerate(ia) if ok[j]]
            best = (c, off, int(ok.sum()), pairs)
    return best


def budget(sa, sb):
    """Regression budget rows (ns/step) for B summary sb vs A summary sa."""
    if not sa["n"] or not sb["n"]:
        return {}, {}
    host = {}
    nan = float("nan")
    for g in API_GROUPS:
        # count effect uses A's mean duration per call of the group's names
        ce = 0.0
        for name in set(sa["api"]) | set(sb["api"]):
            if api_group(name) != g:
                continue
            ca, ta, ba = sa["api"].get(name, [0.0, 0.0, 0.0])
            cb, tb, bb = sb["api"].get(name, [0.0, 0.0, 0.0])
            ma = (ta - ba) / ca if ca > 0 else ((tb - bb) / cb if cb > 0 else 0.0)
            ce += (cb - ca) * ma
        host[f"api_{g}"] = (dval(sb, sa, f"hu_{g}"), ce, dse(sb, sa, f"hu_{g}"))
    host["blocked"] = (dval(sb, sa, "h_blocked"), nan, dse(sb, sa, "h_blocked"))
    host["nesting_corr"] = (-dval(sb, sa, "h_nested"), nan, nan)
    py_pre0 = dval(sb, sa, "h_pre0_py")
    py_tail = dval(sb, sa, "h_tail_py")
    py_lay = dval(sb, sa, "h_layers_py")
    uni = exc = float("nan")
    la, lb = sa.get("layers"), sb.get("layers")
    if la is not None and lb is not None and len(la["len"]) == len(lb["len"]):
        dpy = (lb["len"] - lb["api"]) - (la["len"] - la["api"])
        uni = float(np.median(dpy)) * len(dpy)
        exc = py_lay - uni
    # pre0 = prep [step start, forward anchor) + fwd pre0 [anchor, L0 router) when
    # the anchor was found on exactly the steps that have a pre0 (keeps the rows
    # summing to the host period delta)
    split = all(su["cnt"].get("h_prep_py", 0) == su["cnt"].get("h_pre0_py", -1) > 0
                for su in (sa, sb))
    if split:
        host["py_prep"] = (dval(sb, sa, "h_prep_py"), nan, dse(sb, sa, "h_prep_py"))
        host["py_fwd_pre0"] = (dval(sb, sa, "h_fwd0_py"), nan, dse(sb, sa, "h_fwd0_py"))
    else:
        host["py_pre0"] = (py_pre0, nan, dse(sb, sa, "h_pre0_py"))
    host["py_layers_uniform"] = (uni, nan, nan)
    host["py_layers_excess"] = (exc, nan, dse(sb, sa, "h_layers_py"))
    host["py_tail"] = (py_tail, nan, dse(sb, sa, "h_tail_py"))
    seg_ok = not (isnan(py_pre0) or isnan(py_tail) or isnan(py_lay))
    if not seg_ok:
        host["py_total"] = (dval(sb, sa, "h_py"), nan, dse(sb, sa, "h_py"))
    return host, {"seg_ok": seg_ok}


def speed_ratio(sa, sb, min_calls=50.0, tol=0.005):
    """Host-speed proxy: A-count-weighted ratio of B/A mean unblocked duration of
    the API calls issued equally often in A and B (identical driver work, e.g.
    the ~2300 kernel launches per step)."""
    num = den = 0.0
    for name, (ca, ta, ba) in sa["api"].items():
        if ca < min_calls or name not in sb["api"]:
            continue
        cb, tb, bb = sb["api"][name]
        if cb <= 0 or abs(cb - ca) > tol * ca or api_group(name) == "sync":
            continue
        num += ca * (tb - bb) / cb
        den += ca * (ta - ba) / ca
    return num / den if den > 0 else float("nan")


def linfit(x, y):
    """Least squares y = a + b x -> (a, se_a, b, resid_sd, n)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3 or np.ptp(x) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), n
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    s2 = float((res ** 2).sum() / (n - 2))
    se_a = math.sqrt(s2 * (1.0 / n + x.mean() ** 2 / ((x - x.mean()) ** 2).sum()))
    return float(a), se_a, float(b), math.sqrt(s2), n


def paired_deltas(MA_r, MB_r, pairs, fn, keep):
    """Per-pair B-A deltas of fn over pairs whose B step satisfies keep(s)."""
    out = []
    for a_, b_ in pairs:
        if keep(b_):
            x = fn(MB_r[b_]) - fn(MA_r[a_])
            if not isnan(x):
                out.append(x)
    return out


# --------------------------------------------------------------------- report
GAP_SCREEN_HDR = ["rank:steps", "n", "pre0_max med/max", "layers_max med/max", "worst_layer",
                  "tail_max med/max", "long_layers/step", "excess_layers/step", "long_all/step",
                  "nvtx_wait/step"]


def gap_screen_rows(M, groups, prefix=""):
    """Hidden-wait screen: per step the largest API-free main-thread gap in each
    host segment (pre0, layers [L0, BE), tail), the modal layer of the largest
    layer gap, gaps >= --hidden-gap-us inside the layers (count, time above the
    threshold) and in the whole step; medians/maxima over the steps of each group.
    A long CPU spin-wait (mid-step CE wait in the layers, end-of-step drain in the
    tail) would stand out against the quiet / baseline rows; many short waits show
    only in the per-layer Python DiD."""
    rows = []

    def mm(ds, k):
        return f"{fmt(med([d[k] for d in ds]) / 1e3, 0)}/{fmt(nanmax([d[k] for d in ds]) / 1e3, 0)}"

    for lab, ss in groups:
        ds = [M[s] for s in ss if s in M]
        if not ds:
            continue
        at = Counter(d["gap_max_layer_at"] for d in ds if "gap_max_layer_at" in d)
        rows.append([
            f"{prefix}{lab}", len(ds), mm(ds, "gap_max_pre0"), mm(ds, "gap_max_layers"),
            (f"L{at.most_common(1)[0][0]} ({at.most_common(1)[0][1]}/{len(ds)})" if at else "-"),
            mm(ds, "gap_max_tail"),
            fmt(mean([d["gap_long_n_layers"] for d in ds]), 2),
            fmt(mean([d["gap_long_excess_layers"] for d in ds]) / 1e3, 1),
            fmt(mean([d["gap_long_n"] for d in ds]), 2),
            fmt(mean([d["h_wait_nvtx"] for d in ds]) / 1e3, 1),
        ])
    return rows


def print_label_header(cap, p, ind, compact=False):
    """Step-label provenance: family, boundary convention, alignment, host step
    markers, CPU-side visibility and notes."""
    tr = cap.tr
    p(f"{ind}step labels: {cap.step_source}; step-NVTX families present:"
      f" {', '.join(cap.families_present) or 'none'}")
    p(f"{ind}step boundary [{cap.step_family}]: {cap.describe_boundary()}")
    if compact:
        al = [f"r{r}:{100 * i['match']:.1f}%" + (f"(own {100 * i['own_nvtx_agree']:.0f}%)"
                                                if i.get("own_nvtx_agree") is not None else "")
              if "match" in i else f"r{r}:{i['fallback']}"
              for r, i in sorted(cap.align_info.items())]
        p(f"{ind}label alignment to r{cap.ref.rank}: " + " ".join(al))
    else:
        for r, info in sorted(cap.align_info.items()):
            if "offset" in info:
                extra = (f", own NVTX agrees {100 * info['own_nvtx_agree']:.1f}%"
                         if info.get("own_nvtx_agree") is not None else "")
                p(f"{ind}  r{r}: aligned to r{cap.ref.rank} (match {100 * info['match']:.2f}%, "
                  f"|dt| med {info['dt_med_us']:.1f} us{extra})")
            else:
                p(f"{ind}  r{r}: {info['fallback']}")
    src = defaultdict(list)
    for v in cap.views:
        src[v.step_start_src].append(f"r{v.rank}")
    p(f"{ind}host step start: " + "; ".join(f"{k} ({','.join(rr)})" for k, rr in src.items()))
    if tr.cpu_tables:
        p(f"{ind}CPU-side tables present (not analysed): {', '.join(tr.cpu_tables)}")
    else:
        p(f"{ind}CPU side: no sampling / scheduling / OS-runtime tables -> host time outside CUDA"
          " calls (Python, nogil C spin-waits, a native helper thread's polling) is invisible and"
          " counts as Python")
    for n_ in cap.notes:
        p(f"{ind}NOTE {n_}")


def report_single(cap, args):
    tr = cap.tr
    views = cap.views
    steps = cap.steps
    ref = cap.ref
    p = print
    sel_ranks = parse_ranges(args.ranks) if args.ranks else [v.rank for v in views]
    sviews = [v for v in views if v.rank in sel_ranks]
    any_route = any((v.kcat == C["pclb_route"]).any() or (v.kcat == C["moe_route"]).any()
                    for v in views)
    trig = {C["pclb_route"], C["moe_route"]} if any_route else {C["moe"]}
    for v in views:
        v.groups = build_groups(v, trig)
    SM = {v.rank: step_metrics(tr, v, steps, args) for v in views}
    A = {v.rank: analyze_a(v, steps, args, SM[v.rank]) for v in views}
    b_ranks, b_rows = analyze_b(views, steps)
    Cres = {v.rank: analyze_c(v, steps) for v in views}
    CE = {v.rank: ce_per_step(tr, v, steps) for v in views}
    D = analyze_d(tr, views, steps, b_rows, b_ranks)
    H = {v.rank: host_nvtx(tr, v, steps, cap.step_rx, re.compile(args.host_nvtx)) for v in views}
    CT = {}
    for v in sviews:
        wins = sorted((v.step_start.get(s, v.host[s][0]), v.step_start.get(s + 1, v.host[s + 1][0]))
                      for s in SM[v.rank])
        CT[v.rank] = contention(tr, v, wins)

    dur = (tr.k_end.max() - tr.k_start.min()) / 1e9
    gnames = Counter(n for n, _ in tr.gpus.values())
    p(f"== nsys_report  {cap.path}")
    p(f"capture {dur:.2f} s of kernels; GPUs: " + ", ".join(f"{c}x {n}" for n, c in gnames.items()))
    p(f"ranks ({cap.rank_source}): " + "  ".join(f"r{v.rank}=pid{v.pid}/dev{v.dev}" for v in views))
    print_label_header(cap, p, "")
    p(f"steps analysed: {len(steps)} ({steps[0]}..{steps[-1]}); dropped edges "
      f"{sorted(cap.edges & set(cap.common))}, partial {cap.describe_partial()}, "
      f"token-mismatch {cap.tok_dropped}; per-rank detail for ranks {sel_ranks}")
    g_by = Counter((g["step"], g["kind"]) for g in ref.groups if g["step"] in set(steps))
    per = {k: med([g_by[(s, k)] for s in steps]) for k in ("moe", "attn", "other")}
    rk = ref.kcat[ref.main]
    inwin = np.isin(ref.klab[ref.main], steps)
    cnt = Counter(CATS[c] for c in rk[inwin])
    p(f"per step (r{ref.rank}, median): {per['moe']:.0f} post-MoE / {per['attn']:.0f} post-attn / "
      f"{per['other']:.0f} other collective groups; main-stream kernels/step "
      f"{len(rk[inwin]) / len(steps):.0f}: "
      + ", ".join(f"{k} {c / len(steps):.1f}" for k, c in cnt.most_common()))
    p(f"main stream {ref.main_stream} {dict(sorted(ref.streams.items()))}; main thread tid "
      f"{ref.main_tid} ({ref.main_tname}); main-thread API nesting {ref.api_nested / 1e3:.1f} us")

    # ---- (a)
    p("\n(a) HOST-LAUNCH vs GPU-COMPUTE BOUND  [GPU idle = no kernel, memset or non-peer memcpy"
      " on any stream; peer DMA excluded]")
    rows = []
    for v in sviews:
        vals = [A[v.rank][s] for s in steps]
        vc = Counter(x["verdict"] for x in vals)
        rows.append([
            f"r{v.rank}", fmt(med([x["window_ms"] for x in vals]), 2),
            fmt(med([x["busy_pct"] for x in vals]), 2),
            fmt(med([x["busy_kernels_pct"] for x in vals]), 2),
            fmt(mean([x["idle_host_ms"] for x in vals]), 3),
            fmt(mean([x["idle_dep_ms"] for x in vals]), 3),
            fmt(mean([x["idle_micro_ms"] for x in vals]), 2),
            fmt(nanmin([x["lead_min_us"] for x in vals]), 1),
            fmt(med([x["lead_med_ms"] for x in vals]), 2),
            fmt(mean([x["host_period_ms"] for x in vals]), 2),
            fmt(mean([x["host_api_ms"] for x in vals]), 2),
            fmt(mean([x["host_blocked_ms"] for x in vals]), 2),
            fmt(mean([x["host_py_ms"] for x in vals]), 2),
            f"{vc.get('HOST', 0)}/{vc.get('MARGINAL', 0)}/{vc.get('GPU', 0)}",
        ])
    p(table(["rank", "win_ms(med)", "busy%(med)", "busy%k", "idle_host", "idle_dep", "idle_micro",
             "lead_min_us", "lead_med_ms", "host_ms(mean)", "api_ms", "blocked_ms", "py_ms",
             "H/M/G"], rows))
    p("  (idle_* = mean ms/step; busy%k = kernels only; host_ms = main-thread step period between"
      " step markers; host_ms/api_ms/blocked_ms/py_ms are MEANS so host = api + py holds"
      " (per-column medians do not add up); api_ms includes blocked_ms = time blocked on a"
      " full command buffer; py_ms = non-API time; H/M/G = steps per verdict)")
    rows = []
    for s in steps:
        xs = [A[v.rank][s] for v in sviews]
        iw = int(np.argmax([x["idle_host_ms"] for x in xs]))
        mc = xs[0]["main_class_ms"]
        rows.append([
            s, cap.step_meta.get(s, {}).get("tokens") or "-",
            fmt(max(x["window_ms"] for x in xs), 2), fmt(min(x["busy_pct"] for x in xs), 2),
            fmt(xs[iw]["idle_host_ms"], 3) + (f" r{sviews[iw].rank}" if xs[iw]["idle_host_ms"] > 0
                                               else ""),
            fmt(max(x["max_host_gap_us"] for x in xs), 0),
            fmt(nanmin([x["lead_min_us"] for x in xs]), 0),
            fmt(nanmin([x["lead_med_ms"] for x in xs]), 2),
            fmt(nanmax([x["host_py_ms"] for x in xs]), 1),
            fmt(nanmax([x["host_blocked_ms"] for x in xs]), 1),
            fmt(mc["coll_pub"] + mc["coll_wait"] + mc["coll"], 1),
            "".join(x["verdict"][0] for x in xs),
        ])
    p(table(["step", "tok", "win_ms", "busy%min", "idle_host_max", "max_gap_us",
             "lead_min_us", "lead_med_ms", "py_ms_max", "blocked_max", "coll_ms",
             "verdict " + ",".join(f"r{v.rank}" for v in sviews)], rows))
    p(f"  (per step over ranks {sel_ranks}: max / min / worst value with the rank that has the"
      " largest host-caused idle; verdict = one letter per rank in the order shown, H host-bound"
      f" (host-caused idle >= {100 * args.host_bound_frac:g}% of the step), M marginal (min launch"
      f" lead < {args.lead_floor_us:g} us), G GPU-bound; coll_ms = main-stream collective kernel"
      f" time on r{sviews[0].rank})")
    if args.verbose:
        for v in sviews:
            p(f"  -- r{v.rank} per step")
            rows = [[s] + [fmt(A[v.rank][s][k], 3) for k in (
                "window_ms", "busy_pct", "idle_host_ms", "idle_dep_ms", "idle_micro_ms",
                "main_gap_host_ms", "main_gap_event_ms", "main_gap_value_ms", "lead_min_us",
                "lead_med_ms", "queue_delay_med_us", "host_api_ms", "host_py_ms",
                "host_blocked_ms")] + [A[v.rank][s]["verdict"]] for s in steps]
            p(table(["step", "win", "busy%", "i_host", "i_dep", "i_micro", "m_host", "m_event",
                     "m_value", "lead_min", "lead_med", "qdel_med", "api", "py", "blocked",
                     "verdict"], rows, indent="    "))

    # ---- (b)
    p(f"\n(b) STRAGGLER IMBALANCE at the post-MoE collective  [all ranks: {b_ranks}]")
    moe = [r for r in b_rows if r["kind"] == "moe"]
    att = [r for r in b_rows if r["kind"] == "attn"]
    if not moe:
        p("  no post-MoE collective groups found on all ranks")
    else:
        rows = []
        for s in steps:
            ms = [r for r in moe if r["step"] == s]
            at = [r for r in att if r["step"] == s]
            if not ms:
                continue
            win = med([A[v.rank][s]["window_ms"] for v in views])
            sc = sum(r["cost_us"] for r in ms) / 1e3
            st = Counter(r["straggler"] for r in ms).most_common(1)[0]
            rows.append([
                s, len(ms), fmt(sum(r["skew_us"] for r in ms) / 1e3, 2), fmt(sc, 2),
                fmt(100 * sc / win, 1), fmt(sum(r["cost_wait_us"] for r in ms) / 1e3, 2),
                fmt(sum(r["cost_span_us"] for r in ms) / 1e3, 2),
                fmt(sum(r["cost_us"] for r in at) / 1e3, 2),
                f"r{st[0]}x{st[1]}", fmt(max(r["causality_us"] for r in ms), 1),
            ])
        p(table(["step", "layers", "skew_ms", "cost_ms", "cost%", "cost_wait_ms",
                 "cost_span_ms", "attn_ctrl_ms", "top_straggler", "caus_max_us"], rows))
        p("  skew = sum over layers of max-min arrival; cost = sum of max-mean arrival"
          " (critical-path loss vs perfect balance); cost_wait / cost_span = clock-free"
          " estimates; attn_ctrl = same cost at post-attention collectives (control);"
          " caus_max_us = max(arrival) - min(release) (<= 0 when clocks align)")
        sk = np.array([r["skew_us"] for r in moe])
        co = np.array([r["cost_us"] for r in moe])
        cw = np.array([r["cost_wait_us"] for r in moe])
        ca = np.array([r["cost_us"] for r in att]) if att else np.zeros(0)
        rs = np.array([r["release_spread_us"] for r in moe])
        cz = np.array([r["causality_us"] for r in moe])
        p(f"  per layer (n={len(moe)}): skew p50/p90/max {pct(sk, 50):.1f}/{pct(sk, 90):.1f}/"
          f"{sk.max():.1f} us; cost mean {co.mean():.1f} us (wait-based {cw.mean():.1f} us);"
          f" attn control cost mean {mean(ca):.1f} us")
        p(f"  clock check: release spread p50/p99 {pct(rs, 50):.1f}/{pct(rs, 99):.1f} us; "
          f"causality violations {int((cz > 0).sum())}/{len(cz)} (max {cz.max():.1f} us)")
        per_step_cost = defaultdict(float)
        for r in moe:
            per_step_cost[r["step"]] += r["cost_us"] / 1e3
        win_med = med([A[v.rank][s]["window_ms"] for v in views for s in steps])
        pc = np.array(list(per_step_cost.values()))
        p(f"  imbalance cost per step: mean {pc.mean():.2f} ms, p90 {pct(pc, 90):.2f} ms "
          f"({100 * pc.mean() / win_med:.1f}% of the {win_med:.1f} ms median step)")
        excess = defaultdict(list)
        for s in steps:
            ms = [r for r in moe if r["step"] == s]
            for i, rr in enumerate(b_ranks):
                excess[rr].append(sum(r["excess_us"][i] for r in ms) / 1e3)
        sc = Counter(r["straggler"] for r in moe)
        rows = [[f"r{rr}", fmt(mean(excess[rr]), 2), sc.get(rr, 0),
                 fmt(100 * sc.get(rr, 0) / len(moe), 1)] for rr in b_ranks if rr in sel_ranks]
        p(table(["rank", "wait_for_others_ms/step", "straggler_layers", "straggler%"], rows))
        bylayer = defaultdict(list)
        for r in moe:
            bylayer[r["idx"]].append(r)
        top = sorted(bylayer.items(), key=lambda kv: -mean([x["cost_us"] for x in kv[1]]))[:6]
        p("  worst MoE layers (mean cost us, modal straggler): " + "; ".join(
            f"L{k}{'' if v_[0]['pclb_idx'] is not None else '(no PCLB)'} "
            f"{mean([x['cost_us'] for x in v_]):.0f} "
            f"r{Counter(x['straggler'] for x in v_).most_common(1)[0][0]}"
            for k, v_ in top))

    # ---- (c)
    p("\n(c) PCLB KERNELS  [route = per-layer late router on main stream; plan/pull = batch-end]")
    rows = []
    for v in sviews:
        cs = [Cres[v.rank][s] for s in steps]
        rd = (np.concatenate([np.array(c["route_us_by_layer"]) for c in cs])
              if cs else np.zeros(0))
        pl = [c["plan_us"] for c in cs if "plan_us" in c]
        pu = [c["pull_us"] for c in cs if "pull_us" in c]
        sl = [c["slack_us"] for c in cs if "slack_us" in c]
        stl = [c["stall_us"] for c in cs if "stall_us" in c]
        ovl = [c["pull_main_overlap_pct"] for c in cs if "pull_main_overlap_pct" in c]
        rows.append([
            f"r{v.rank}", fmt(med([c["n_route"] for c in cs]), 0), fmt(med(rd), 1),
            fmt(pct(rd, 90), 1), fmt(rd.max() if len(rd) else float("nan"), 1),
            fmt(med([c["route_sum_us"] for c in cs]) / 1e3, 3), fmt(med(pl), 0),
            fmt(max(pl) if pl else float("nan"), 0), fmt(med(pu), 0),
            fmt(max(pu) if pu else float("nan"), 0), fmt(min(sl) if sl else float("nan"), 0),
            fmt(med(sl), 0), f"{sum(1 for x in stl if x > 1)}/{len(stl)}",
            fmt(sum(stl), 0), fmt(med(ovl), 0),
        ])
    p(table(["rank", "routes", "route_med_us", "p90", "max", "route_ms/step", "plan_med_us",
             "plan_max", "pull_med_us", "pull_max", "slack_min_us", "slack_med_us",
             "stalled", "stall_sum_us", "pull_ovl_main%"], rows))
    rows = []
    for s in steps:
        cs = [Cres[v.rank][s] for v in sviews]
        sl = [c["slack_us"] for c in cs if "slack_us" in c]
        sm0 = SM[sviews[0].rank].get(s, {})
        rows.append([
            s, fmt(mean([c["route_sum_us"] for c in cs]), 0),
            fmt(nanmax([c.get("plan_us", float("nan")) for c in cs]), 0),
            fmt(nanmax([c.get("pull_us", float("nan")) for c in cs]), 0),
            fmt(nanmax([c.get("plan_to_pull_end_us", float("nan")) for c in cs]), 0),
            fmt(nanmin([c.get("budget_us", float("nan")) for c in cs]), 0),
            fmt(min(sl) if sl else float("nan"), 0),
            fmt(max([c.get("stall_us", 0.0) for c in cs]), 1),
            fmt(nanmin([c.get("router0_gap_us", float("nan")) for c in cs]), 1),
            fmt(sum(CE[v.rank].get(s, {}).get("n", 0) for v in sviews) / len(sviews), 1),
            fmt(max([CE[v.rank].get(s, {}).get("sum_us", 0.0) for v in sviews]), 0),
            fmt(max([A[v.rank][s]["main_gap_value_ms"] * 1e3 for v in sviews]), 0),
            f"{int(sm0.get('n_mid', 0))}/{'-' if sm0.get('hsh') is None else sm0.get('hsh')}"
            f"/{int(sm0.get('gate', False))}",
        ])
    p(table(["step", "route_sum_us", "plan_us", "pull_us", "plan->pull_end", "budget_us",
             "slack_us", "stall_us", "r0_gap_us", "peer_copies", "copy_us", "value_wait_us",
             f"mid/hsh/gate(r{sviews[0].rank})"], rows))
    p(f"  (per step over ranks {sel_ranks}: plan/pull/plan->pull_end max, budget/slack min,"
      " stall max; slack = next-step layer-0 router start - this step's pull end;"
      " budget = main-stream ready time at router0 - planner start; r0_gap = router0 start -"
      " preceding main-stream kernel end; value_wait = main-stream gaps after"
      " cuStreamWaitValue32; mid = mid-LA kernels in the step, hsh = host-shift flag from"
      " pclb_step NVTX, gate = CE/peer copies issued)")
    mids = defaultdict(lambda: [0, 0.0, 0.0])
    for v in sviews:
        for s in steps:
            for k, a in Cres[v.rank][s].get("mid", {}).items():
                m_ = mids[tr.name(k)]
                m_[0] += a["n"]
                m_[1] += a["sum_us"]
                m_[2] = max(m_[2], a["max_us"])
    if mids:
        ns = len(sviews) * len(steps)
        p("  mid-LA kernels (per rank-step): " + "; ".join(
            f"{k} n {a[0] / ns:.2f} mean {a[1] / max(a[0], 1):.0f}us max {a[2]:.0f}us"
            for k, a in sorted(mids.items())))
    # trig / gate classes and hsh agreement
    for v in sviews:
        sm = SM[v.rank]
        tr_ = [s for s in sm if sm[s]["trig"]]
        ga_ = [s for s in tr_ if sm[s]["gate"]]
        hs_ = [s for s in sm if sm[s]["hsh"] is not None]
        agree = sum(1 for s in hs_ if bool(sm[s]["hsh"]) == sm[s]["trig"])
        p(f"  r{v.rank}: trig steps (mid-LA kernels) {len(tr_)}/{len(sm)}"
          f" ({100 * len(tr_) / max(len(sm), 1):.1f}%), gate=1 (CE/peer copies) {len(ga_)},"
          f" gate=0 {len(tr_) - len(ga_)}; "
          + (f"hsh NVTX agrees on {agree}/{len(hs_)} steps" if hs_ else "no hsh NVTX"))
    ns = len(sviews) * len(steps)
    be_n, lp_n = Counter(), Counter()
    for v in sviews:
        ins = np.isin(v.klab, steps)
        be_n.update(tr.name(n_) for n_ in v.kname[v.is_be & ins])
        lp_n.update(tr.name(n_) for n_ in v.kname[v.is_planpull_layer & ins])
    p("  batch-end kernels (plan/pull class, launched after the step's last router; per"
      " rank-step): " + ("; ".join(f"{k} {c / ns:.2f}" for k, c in sorted(be_n.items())) or "none"))
    if lp_n:
        p("  plan/pull-class kernels launched before the step's last router (per-layer, NOT"
          " batch-end; excluded from plan/pull/slack/budget): "
          + "; ".join(f"{k} {c / ns:.2f}" for k, c in sorted(lp_n.items())))
    p(f"  hidden-wait screen (main-thread API-free gaps, us; long = >= {args.hidden_gap_us:g} us;"
      " a CPU spin-wait outside CUDA calls shows up only here and as Python):")
    rows = []
    for v in sviews:
        sm = SM[v.rank]
        trs = [s for s in sm if sm[s]["trig"]]
        grp = ([("trig", trs), ("non-trig", [s for s in sm if not sm[s]["trig"]])] if trs
               else [("all", list(sm))])
        rows += gap_screen_rows(sm, grp, f"r{v.rank}:")
    p(table(GAP_SCREEN_HDR, rows, indent="    "))
    ce_less = [v.rank for v in views if "ce" not in v.thread_role.values()]
    if any(SM[v.rank][s]["trig"] for v in sviews for s in SM[v.rank]) and ce_less:
        p(f"  NOTE mid-LA kernels ran but ranks {ce_less} show no CE-helper CUDA calls: the helper"
          " pthread made no driver call in the window (no-op jobs), so the contention test has"
          " nothing to test and its CPU polling, and any main-thread spin-wait on it, are"
          " invisible here. Zero CE calls rule out CUcontext-lock contention only.")
    rn = Counter()
    for v in sviews:
        for s in steps:
            rn.update({tr.name(k): c for k, c in Cres[v.rank][s]["route_names"].items()})
    p("  route kernels: " + ", ".join(f"{k} x{c}" for k, c in rn.items()) if rn else
      "  no PCLB route kernels in the analysed steps")
    hn = defaultdict(lambda: [0, 0.0])
    for v in sviews:
        for s in steps:
            for t, (n_, us) in H[v.rank].get(s, {}).items():
                hn[t][0] += n_
                hn[t][1] += us
    if hn:
        ns = len(sviews) * len(steps)
        p("  host NVTX (per rank-step): " + "; ".join(
            f"{t} n {a[0] / ns:.1f} sum {a[1] / ns:.0f}us" for t, a in sorted(hn.items())))
    # main-thread API mix and other threads
    for v in sviews[:2] if not args.verbose else sviews:
        su = summarize(SM[v.rank], list(SM[v.rank]))
        top = sorted(su["api"].items(), key=lambda kv: -kv[1][1])[:args.top]
        p(f"  r{v.rank} main-thread API per step (top {args.top} by time; blocked = cmd buffer"
          f" full): " + "; ".join(
              f"{k} n{c:.0f} {t / 1e3:.0f}us" + (f" (blk {b / 1e3:.0f})" if b > 0 else "")
              for k, (c, t, b) in top))
        if su["oth"]:
            p(f"  r{v.rank} other threads per step: " + "; ".join(
                f"{k} n{c:.1f} {t / 1e3:.1f}us"
                for k, (c, t) in sorted(su["oth"].items(), key=lambda kv: -kv[1][0])[:8]))
        ct = CT.get(v.rank)
        if ct:
            for role, x in ct["roles"].items():
                if role == "any":
                    continue
                p(f"  r{v.rank} contention vs {role} thread(s): {x['n_main_calls_overlapping_per_step']:.1f}"
                  f" main-thread calls/step overlap; excess {x['excess_us_per_step']:.2f} us/step; "
                  + "; ".join(f"{k} ov {y['med_ov_us']:.1f} vs {y['med_no_us']:.1f} us (n {y['n_ov']})"
                              for k, y in sorted(x["per_api"].items(),
                                                 key=lambda kv: -kv[1]["n_ov"])[:4]))

    # ---- (d)
    p("\n(d) NVLINK DMA (peer MEMCPY) vs COLLECTIVES  [overlap with copies touching the device]")
    p(f"  peer copies in trace: {D['n_peer_copies']} ({D['peer_bytes_gb']:.2f} GB)")
    rows = []
    for k, x in sorted(D["per_name"].items()):
        dlt = (100 * (x["med_dma_us"] / x["med_nodma_us"] - 1)
               if x["n_dma"] and x["n_nodma"] else float("nan"))
        dlp = (100 * (x["med_pull_us"] / x["med_nopull_us"] - 1)
               if x["n_pull"] and not isnan(x["med_nopull_us"]) else float("nan"))
        rows.append([k[:28], x["n_nodma"], fmt(x["med_nodma_us"], 1), fmt(x["p90_nodma_us"], 1),
                     x["n_dma"], fmt(x["med_dma_us"], 1), fmt(x["p90_dma_us"], 1), fmt(dlt, 1),
                     x["n_pull"], fmt(x["med_pull_us"], 1), fmt(dlp, 1)])
    p(table(["collective kernel", "n_noDMA", "med_us", "p90", "n_DMA", "med_us", "p90",
             "dDMA%", "n_SMpull", "med_us", "dPull%"], rows))
    for kind, x in D["intrinsic"].items():
        p(f"  intrinsic wait1 (min over ranks) at post-{kind} collectives: no DMA "
          f"{fmt(x['med_nodma_us'])} us (n={x['n_nodma']}), DMA on any rank "
          f"{fmt(x['med_dma_us'])} us (n={x['n_dma']})")
    if D["bw"]:
        p(f"  peer-copy bandwidth (bytes/duration): overlapping collectives "
          f"{fmt(D['bw']['gbps_med_coll'])} GB/s (n={D['bw']['n_coll']}), not "
          f"{fmt(D['bw']['gbps_med_nocoll'])} GB/s (n={D['bw']['n_nocoll']})")
    if args.verbose:
        for v in sviews:
            p(f"  -- r{v.rank}: " + "; ".join(
                f"{k[:22]} {fmt(x['med_nodma_us'])}/{fmt(x['med_dma_us'])}us "
                f"(n {x['n_nodma']}/{x['n_dma']})"
                for k, x in sorted(D["per_rank"][v.rank].items())))

    if args.json:
        out = {
            "mode": "single",
            "file": cap.path,
            "ranks": [{"rank": v.rank, "pid": v.pid, "device": v.dev,
                       "main_stream": v.main_stream, "main_tid": v.main_tid,
                       "labels": v.label_src, "thread_roles": v.thread_role} for v in views],
            "rank_source": cap.rank_source,
            "step_source": cap.step_source,
            "step_family": cap.step_family,
            "families_present": cap.families_present,
            "step_boundary": cap.boundary,
            "host_step_start": {v.rank: v.step_start_src for v in views},
            "cpu_side_tables": cap.tr.cpu_tables,
            "alignment": cap.align_info,
            "steps": steps,
            "partial_steps": cap.partial_ranks,
            "step_meta": {s: cap.step_meta.get(s, {}) for s in steps},
            "params": params_json(args),
            "a_host_vs_gpu": A,
            "b_imbalance": [{k: v_ for k, v_ in r.items() if not k.startswith("_")}
                            for r in b_rows],
            "b_ranks": b_ranks,
            "c_pclb": {r: {s: {k: (v_ if k != "mid" else {tr.name(n): a for n, a in v_.items()})
                               for k, v_ in d.items() if k != "route_names"}
                           for s, d in x.items()} for r, x in Cres.items()},
            "c_peer_copies": CE,
            "c_host_nvtx": {r: {s: dict(d) for s, d in x.items()} for r, x in H.items()},
            "c_contention": CT,
            "step_metrics": {r: {s: _metrics_json(d) for s, d in x.items()}
                             for r, x in SM.items() if r in sel_ranks},
            "d_dma": D,
        }
        with open(args.json, "w") as f:
            json.dump(jsonable(out), f)
        p(f"\njson: {args.json}")


def params_json(args):
    return {k: getattr(args, k, None) for k in (
        "micro_gap_us", "lead_floor_us", "host_bound_frac", "min_align_match", "step_nvtx",
        "step_anchor", "fwd_anchor", "be_kernel", "wait_nvtx", "hidden_gap_us", "trig_kernel",
        "allow_family_mismatch", "baseline", "pair_min_corr")}


def _metrics_json(d):
    o = {}
    for k, v in d.items():
        if k in ("g_excl", "g_raw"):
            o[k] = dict(zip(GROUPS, (float(x) for x in v)))
        elif k == "layers":
            o[k] = {kk: list(vv) for kk, vv in v.items()}
        else:
            o[k] = v
    return o


def _summ_json(su):
    o = {k: su[k] for k in ("n", "steps", "scal", "sd", "api", "oth", "kn", "mid")}
    o["g_excl"] = dict(zip(GROUPS, su["g_excl"].tolist()))
    o["g_raw"] = dict(zip(GROUPS, su["g_raw"].tolist()))
    if su.get("layers") is not None:
        o["layers"] = {k: v.tolist() for k, v in su["layers"].items()}
    return o


def report_diff(capA, capB, args):
    p = print
    us = 1e3
    ranks = sorted(set(capA.by_rank) & set(capB.by_rank))
    if not ranks:
        sys.exit("no common ranks between A and B")
    # Comparability of the step boundaries. Family / anchor conventions place the
    # step start before or after input prep (see 'Step boundaries'); a rank whose
    # host step start is its own NVTX range start in one capture and its first
    # launch call in the other would move host time between pre0 and the tail.
    cmp_notes, cmp_warn = [], []
    if capA.step_family != capB.step_family:
        cmp_warn.append(f"step families differ (A [{capA.step_family}], B [{capB.step_family}]):"
                        " prep/tail/pre0 host rows are NOT comparable; forward-anchored rows"
                        " (fwd pre0, layers, forward, inter-step) are")
    ba, bb = capA.boundary, capB.boundary
    if ba and bb and (ba["first"] != bb["first"]
                      or abs(nanmax([ba["fwd_pos_med"]]) - nanmax([bb["fwd_pos_med"]])) > 3):
        cmp_warn.append(f"step boundaries differ: A opens with {ba['first']} (forward anchor after"
                        f" {fmt(ba['fwd_pos_med'], 0)} kernels), B with {bb['first']} (after"
                        f" {fmt(bb['fwd_pos_med'], 0)}): use the forward-anchored rows")
    for r in ranks:
        vA, vB = capA.by_rank[r], capB.by_rank[r]
        if bool(vA.step_start) != bool(vB.step_start):
            vA.step_start, vB.step_start = {}, {}
            vA.step_start_src = vB.step_start_src = "first launch call (harmonised)"
            cmp_notes.append(f"r{r}: own step NVTX in one capture only -> host step start ="
                             " first launch call in both")
    MA = {r: step_metrics(capA.tr, capA.by_rank[r], capA.steps, args) for r in ranks}
    MB = {r: step_metrics(capB.tr, capB.by_rank[r], capB.steps, args) for r in ranks}
    trigA, gateA = classify_steps(MA, capA.steps)
    trigB, gateB = classify_steps(MB, capB.steps)
    A_trig = [s for s in trigA if trigA[s]]
    A_non = [s for s in trigA if not trigA[s]]
    B_all = sorted(trigB)
    B_trig = [s for s in B_all if trigB[s]]
    B_non = [s for s in B_all if not trigB[s]]
    B_post = [s for s in B_non if trigB.get(s - 1)]
    B_quiet = [s for s in B_non if not trigB.get(s - 1)]
    A_all = sorted(trigA)
    A_post = [s for s in A_non if trigA.get(s - 1)]
    A_quiet = [s for s in A_non if not trigA.get(s - 1)]
    like = bool(A_trig)
    base = {"all": A_all, "trig": A_trig if like else A_all, "non": A_non if like else A_all,
            "post": A_post if like else A_all, "quiet": A_quiet if like else A_all}
    subsets = {"all": B_all, "trig": B_trig, "non": B_non, "post": B_post, "quiet": B_quiet}
    base_desc = ("A-trig/A-nontrig (like for like by class)" if like
                 else "all A steps (A has no trig steps)")
    # Class baselines: when A and B ran the same batch sequence, each B class is
    # compared with the A steps at the same batch positions (paired), so a cost of
    # the position (e.g. request admission in input prep, where mid-LA triggers
    # also fire) is not booked to the class. 'all' stays all-B vs all-A.
    PR = {r: pairing(MA[r], MB[r]) for r in ranks}
    offs = Counter(PR[r][1] for r in ranks
                   if PR[r] is not None and PR[r][0] >= args.pair_min_corr)
    if args.baseline in ("auto", "paired") and offs:
        off_g, n_off = offs.most_common(1)[0]
        pa = {B_all[j]: A_all[j + off_g] for j in range(len(B_all)) if 0 <= j + off_g < len(A_all)}
        for k_, ss in (("trig", B_trig), ("non", B_non), ("post", B_post), ("quiet", B_quiet)):
            subsets[k_] = [b for b in ss if b in pa]
            base[k_] = [pa[b] for b in subsets[k_]]
        base_desc = (f"PAIRED A steps (B step i <-> A step i{off_g:+d}, offset agreed by"
                     f" {n_off}/{len(ranks)} ranks; {len(pa)} of {len(B_all)} B steps paired)")
    elif args.baseline == "paired":
        base_desc += " [--baseline paired: no pairing reached --pair-min-corr]"
    elif args.baseline == "all":
        base = {k_: A_all for k_ in base}
        base_desc = "all A steps (--baseline all)"
    # critical rank per step: the rank whose GPU idled longest waiting for its own
    # host (host-caused idle > 0.2% of the step), else the smallest launch lead
    def crit_of(M):
        who = {}
        for s in sorted(set().union(*[set(M[r]) for r in ranks])):
            cand = []
            for r in ranks:
                d = M[r].get(s)
                if d is None or isnan(d["g_period"]):
                    continue
                ih = d["g_idle_host"] if d["g_idle_host"] > 0.002 * d["g_period"] else 0.0
                cand.append((-ih, d["lead_min"] if not isnan(d["lead_min"]) else 1e18, r))
            if cand:
                who[s] = min(cand)[2]
        return {s: M[r][s] for s, r in who.items()}, who

    MA["crit"], whoA = crit_of(MA)
    MB["crit"], whoB = crit_of(MB)
    SA = {r: {k: summarize(MA[r], base[k]) for k in base} for r in ranks + ["crit"]}
    SB = {r: {k: summarize(MB[r], subsets[k]) for k in subsets} for r in ranks + ["crit"]}
    cntA, cntB = Counter(whoA.values()), Counter(whoB.values())
    if args.focus_rank is not None and args.focus_rank in ranks:
        focus = args.focus_rank
    else:
        # the rank that is most often on the host critical path in B (then in A)
        focus = max(ranks, key=lambda r: (cntB.get(r, 0), cntA.get(r, 0), -r))

    p("== nsys_report --diff")
    for tag, cap in (("A", capA), ("B", capB)):
        dur = (cap.tr.k_end.max() - cap.tr.k_start.min()) / 1e9
        p(f"{tag}: {cap.path}")
        p(f"   {dur:.2f} s of kernels; ranks ({cap.rank_source}) {sorted(cap.by_rank)};"
          f" steady {len(cap.steps)} ({cap.steps[0]}..{cap.steps[-1]}), tokens mode {cap.tok_mode},"
          f" dropped edges {sorted(cap.edges & set(cap.common))} partial {cap.describe_partial()}"
          f" token-mismatch {cap.tok_dropped}")
        print_label_header(cap, p, "   ", compact=True)
    for w in cmp_warn:
        p("WARNING " + w)
    for n_ in cmp_notes:
        p("NOTE " + n_)
    if not cmp_warn:
        p(f"step boundaries comparable: both [{capA.step_family}], both open with"
          f" {ba.get('first', '-')}")
    p(f"B step classes (trig = /{args.trig_kernel}/ kernels in the step, majority over ranks;"
      f" gate = CE/peer copies issued in the step):")
    p(f"   B: {len(B_all)} steps, trig {len(B_trig)} ({100 * len(B_trig) / max(len(B_all), 1):.1f}%)"
      f" = gate1 {sum(1 for s in B_trig if gateB[s])} + gate0 "
      f"{sum(1 for s in B_trig if not gateB[s])} (false triggers: host-shift fired, no copy);"
      f" non-trig {len(B_non)} (post-trig {len(B_post)}, quiet {len(B_quiet)});"
      f" trig steps {B_trig}")
    p(f"   A: {len(A_all)} steps, trig {len(A_trig)}; baseline for the B-trig/non/post/quiet"
      f" columns = {base_desc}; B-all vs all A steps")
    dis = []
    for r in ranks:
        n_bad = sum(1 for s in B_all if s in MB[r] and MB[r][s]["trig"] != trigB[s])
        if n_bad:
            dis.append(f"r{r}:{n_bad}")
        hs = [s for s in B_all if s in MB[r] and MB[r][s]["hsh"] is not None]
        if hs:
            ag = sum(1 for s in hs if bool(MB[r][s]["hsh"]) == trigB[s])
            dis.append(f"r{r} hsh-NVTX agrees {ag}/{len(hs)}")
    if dis:
        p("   per-rank trig disagreements / hsh checks: " + ", ".join(dis))

    cols = ("all", "trig", "non")

    def drow(sa_, sb_, k, scale=us, nd=0):
        return [fmtd(dval(sb_[c], sa_[c], k) / scale, nd) if sb_[c]["n"] and sa_[c]["n"]
                else "-" for c in cols]

    # [1] step time per rank
    p("\n[1] STEP PERIOD per rank  (A/B = mean ms per step; deltas in us per step, +- = 1 SE)")
    rows = []
    for r in ranks + ["crit"]:
        a, b = SA[r]["all"], SB[r]["all"]
        rows.append([
            f"r{r}" if r != "crit" else "crit", fmt(a["scal"]["h_period"] / 1e6, 2),
            fmt(b["scal"]["h_period"] / 1e6, 2),
            f"{fmtd(dval(b, a, 'h_period') / us)}+-{fmt(dse(b, a, 'h_period') / us, 0)}",
            *drow(SA[r], SB[r], "h_period")[1:],
            fmtd(dval(SB[r]["post"], SA[r]["post"], "h_period") / us) if SB[r]["post"]["n"] else "-",
            fmtd(dval(SB[r]["quiet"], SA[r]["quiet"], "h_period") / us) if SB[r]["quiet"]["n"] else "-",
            fmt(a["scal"]["g_period"] / 1e6, 2), fmt(b["scal"]["g_period"] / 1e6, 2),
            f"{fmtd(dval(b, a, 'g_period') / us)}+-{fmt(dse(b, a, 'g_period') / us, 0)}",
            fmt(a["scal"]["h_blocked"] / us, 0), fmt(b["scal"]["h_blocked"] / us, 0),
            fmt(a["scal"]["g_idle_host"] / us, 0), fmt(b["scal"]["g_idle_host"] / us, 0),
            fmt(a["scal"]["lead_min"] / us, 0), fmt(b["scal"]["lead_min"] / us, 0),
            fmt(100.0 * cntA.get(r, 0) / max(len(whoA), 1), 0) if r != "crit" else "",
            fmt(100.0 * cntB.get(r, 0) / max(len(whoB), 1), 0) if r != "crit" else "",
        ])
    p(table(["rank", "host_A", "host_B", "dHost_all", "dB-trig", "dB-non", "dB-post", "dB-quiet",
             "gpu_A", "gpu_B", "dGPU_all", "blkA_us", "blkB_us", "idleHostA", "idleHostB",
             "leadMinA", "leadMinB", "crit%A", "crit%B"], rows))
    p("  (host = main-thread period between step markers; gpu = first main-stream kernel to the"
      " next step's; blk = time blocked on a full command buffer; idleHost = GPU idle caused by"
      " late launches; leadMin = min launch-call -> kernel-start lead, us; post/quiet = B"
      " non-trig steps right after / not after a trig step; crit% = share of steps in which"
      " the rank is on the host critical path (largest host-caused GPU idle, else smallest"
      " lead); crit row = per step, the metrics of that step's critical rank)"
      f"  focus rank: r{focus}")

    # [1b] paired steps (only when A and B ran the same batch sequence)
    pr = pairing(MA[focus], MB[focus])
    if pr is None:
        p("  pairing: too few steps")
    elif pr[0] < args.pair_min_corr:
        p(f"  pairing: steps not paired (best attention-time correlation {pr[0]:.2f} at ordinal"
          f" offset {pr[1]:+d} < --pair-min-corr {args.pair_min_corr}); deltas are unpaired means")
    else:
        corr, off, n_, pairs = pr
        p(f"\n[1b] PAIRED STEPS, rank r{focus}: B step i <-> A step i{off:+d} (attention-time"
          f" correlation {corr:.3f}, {n_} pairs); paired mean delta +- SE, us per step")
        gi_att = GROUPS.index("attention")
        rows = []
        for lab_, fn in (
                ("GPU step period", lambda d: d["g_period"]),
                ("host step period", lambda d: d["h_period"]),
                ("host work (period-blocked-sync-NVTX waits)", lambda d: d["h_work"]),
                ("host Python", lambda d: d["h_py"]),
                ("host API unblocked", lambda d: d["h_api"] - d["h_blocked"]),
                ("host blocked", lambda d: d["h_blocked"]),
                ("host pre0", lambda d: d["h_pre0"]),
                ("GPU pre0 (prev MoE end->L0)", lambda d: d["g_pre0"]),
                ("GPU attention (excl)", lambda d: d["g_excl"][gi_att]),
                ("GPU idle host-caused", lambda d: d["g_idle_host"])):
            cells = []
            for sel in ("all", "trig", "non"):
                dl = [fn(MB[focus][b_]) - fn(MA[focus][a_]) for a_, b_ in pairs
                      if sel == "all" or (sel == "trig") == bool(trigB.get(b_))]
                dl = [x for x in dl if not isnan(x)]
                if not dl:
                    cells.append("-")
                    continue
                se_ = (np.std(dl, ddof=1) / math.sqrt(len(dl))) if len(dl) > 1 else float("nan")
                cells.append(f"{fmtd(mean(dl) / us)}+-{fmt(se_ / us, 0)} (n{len(dl)})")
            rows.append([lab_, *cells])
        p(table(["paired metric", "B-all", "B-trig", "B-nontrig"], rows))

    # [2] host decomposition
    def host_table(rr):
        sa_, sb_ = SA[rr], SB[rr]
        rows_ = []
        for lab_, k in (("period", "h_period"), ("API time (union)", "h_api"),
                        ("  blocked (cmd buffer full)", "h_blocked"),
                        ("non-API (Python)", "h_py"),
                        ("  NVTX-marked host waits", "h_wait_nvtx"),
                        ("pre0: start->L0 router launch", "h_pre0"),
                        ("  pre0 API", "h_pre0_api"), ("  pre0 Python", "h_pre0_py"),
                        ("  prep: start->fwd anchor", "h_prep"), ("    prep Python", "h_prep_py"),
                        ("  fwd pre0: anchor->L0", "h_fwd0"), ("    fwd pre0 Python", "h_fwd0_py"),
                        ("layers: L0 router->batch-end", "h_layers"),
                        ("  layers API", "h_layers_api"), ("  layers blocked", "h_layers_blk"),
                        ("  layers Python", "h_layers_py"),
                        ("tail: batch-end->next start", "h_tail"),
                        ("  tail API", "h_tail_api"), ("  tail Python", "h_tail_py"),
                        ("forward: anchor->batch-end", "h_fwd"), ("  forward Python", "h_fwd_py"),
                        ("inter: batch-end->next anchor", "h_inter"),
                        ("  inter Python", "h_inter_py"),
                        ("# API calls", "n_api"), ("# launch calls", "n_launch"),
                        ("# routers (MoE layers)", "n_route")):
            sc = 1.0 if k.startswith("n_") else us
            nd = 1 if k.startswith("n_") else 0
            rows_.append([lab_, fmt(sa_["all"]["scal"][k] / sc, nd), fmt(sb_["all"]["scal"][k] / sc, nd),
                          *drow(sa_, sb_, k, sc, 1 if k.startswith("n_") else 0)])
        return rows_

    p(f"\n[2] HOST MAIN THREAD, rank r{focus}  (A/B mean us per step; deltas B-A us per step for"
      " B-all / B-trig / B-nontrig)")
    p(table(["component", "A", "B", "dAll", "dTrig", "dNon"], host_table(focus)))
    p("  (period = pre0 + layers + tail; pre0 = prep + fwd pre0. prep and tail depend on where the"
      " step family puts the boundary; the forward anchor (first /" + str(args.fwd_anchor)
      + "/ kernel launch before layer 0) does not: forward = fwd pre0 + layers ~ telemetry cpu_ms"
      " (begin_step -> batch-end launch), inter = tail + next prep ~ telemetry drain_ms + gap.cpu)")
    # API by name
    sa, sb = SA[focus], SB[focus]
    names = set(sa["all"]["api"]) | set(sb["all"]["api"])

    def g3(su, name, i):
        return su["api"].get(name, [0.0, 0.0, 0.0])[i]

    rows = []
    for name in names:
        ca, cb = g3(sa["all"], name, 0), g3(sb["all"], name, 0)
        ta, tb = g3(sa["all"], name, 1), g3(sb["all"], name, 1)
        dt = {c: (g3(sb[c], name, 1) - g3(sa[c], name, 1)) if sb[c]["n"] and sa[c]["n"] else float("nan")
              for c in cols}
        dn = {c: (g3(sb[c], name, 0) - g3(sa[c], name, 0)) if sb[c]["n"] and sa[c]["n"] else float("nan")
              for c in cols}
        ba, bb = g3(sa["all"], name, 2), g3(sb["all"], name, 2)
        rows.append((abs(dt["all"]) if not isnan(dt["all"]) else 0.0, [
            name[:34], fmt(ca, 1), fmt(cb, 1), fmtd(dn["all"], 1), fmtd(dn["trig"], 1),
            fmtd(dn["non"], 1), fmt(ta / us, 0), fmt(tb / us, 0), fmtd(dt["all"] / us, 1),
            fmtd(dt["trig"] / us, 1), fmtd(dt["non"] / us, 1),
            fmt((ta - ba) / ca / us if ca else float("nan"), 2),
            fmt((tb - bb) / cb / us if cb else float("nan"), 2),
            fmt(ba / us, 0), fmt(bb / us, 0)]))
    rows.sort(key=lambda x: -x[0])
    p(f"  main-thread API by name, r{focus} (per step; time incl. blocked; mean = unblocked us/call;"
      f" top {args.top} by |dTime|):")
    p(table(["api", "nA", "nB", "dN", "dN_trig", "dN_non", "tA_us", "tB_us", "dT", "dT_trig",
             "dT_non", "meanA", "meanB", "blkA", "blkB"], [x[1] for x in rows[:args.top]],
            indent="    "))
    rows = []
    keys_ = ("h_period", "h_work", "h_api", "h_blocked", "h_py", "h_pre0_py", "h_layers_py",
             "h_tail_py", "n_launch", "n_api")
    acc = defaultdict(list)
    for r in ranks:
        a, b = SA[r]["all"], SB[r]["all"]
        vals = {k: dval(b, a, k) for k in keys_}
        vals["h_api"] = vals["h_api"] - vals["h_blocked"]
        for k in keys_:
            acc[k].append(vals[k])
        rows.append([f"r{r}", f"{fmtd(vals['h_period'] / us)}+-{fmt(dse(b, a, 'h_period') / us, 0)}",
                     f"{fmtd(vals['h_work'] / us)}+-{fmt(dse(b, a, 'h_work') / us, 0)}",
                     *[fmtd(vals[k] / us) for k in keys_[2:8]],
                     fmtd(vals["n_launch"], 1), fmtd(vals["n_api"], 1)])
    rows.append(["mean", fmtd(mean(acc["h_period"]) / us), fmtd(mean(acc["h_work"]) / us),
                 *[fmtd(mean(acc[k]) / us) for k in keys_[2:8]],
                 fmtd(mean(acc["n_launch"]), 1), fmtd(mean(acc["n_api"]), 1)])
    p("  all ranks, B-all minus A (us/step): host work = period - blocked - synchronize calls"
      " - NVTX-marked waits = API(unblocked, non-sync) + Python (incl. untraced spin-waits)")
    p(table(["rank", "dPeriod", "dWork", "dAPI_unblk", "dBlocked", "dPython", "dPy_pre0",
             "dPy_layers", "dPy_tail", "dLaunches", "dAPIcalls"], rows, indent="    "))

    # [2b] host speed and attribution of the host delta
    base_cls = "quiet" if B_quiet else "non"
    base_set = set(B_quiet) if B_quiet else set(B_non)
    post_set = set(B_post)
    p(f"\n[2b] HOST SPEED CHECK and ATTRIBUTION (all ranks; us per step; baseline = B {base_cls}"
      " steps)")
    paired_ok = {r: PR[r] is not None and PR[r][0] >= args.pair_min_corr for r in ranks}
    fns = {"gpu": lambda d: d["g_period"], "work": lambda d: d["h_work"],
           "py": lambda d: d["h_py"],
           "api": lambda d: d["h_api"] - d["h_blocked"] - d["hu_sync"]}
    att = {}
    rows = []
    for r in ranks:
        sa_b, sb_b = SA[r][base_cls], SB[r][base_cls]
        rho = speed_ratio(sa_b, sb_b)
        x = {}
        for k, fn in fns.items():
            if paired_ok[r]:
                pairs = PR[r][3]
                # medians over steps: robust to single-step host hiccups of one rank
                db = med(paired_deltas(MA[r], MB[r], pairs, fn, lambda b_: b_ in base_set))
                dt = paired_deltas(MA[r], MB[r], pairs, fn, lambda b_: bool(trigB.get(b_)))
                dp = paired_deltas(MA[r], MB[r], pairs, fn, lambda b_: b_ in post_set)
            else:
                db = med([fn(MB[r][s_]) for s_ in base_set if s_ in MB[r]]) - med(
                    [fn(d_) for d_ in MA[r].values()])
                dt, dp = [], []
            x[k] = (db, med(dt) - db if dt else float("nan"), med(dp) - db if dp else float("nan"))
        att[r] = {"rho": rho, "py_A": sa_b["scal"]["h_py"], "work_A": sa_b["scal"]["h_work"],
                  **{f"d_{k}_base": v[0] for k, v in x.items()},
                  **{f"did_{k}_trig": v[1] for k, v in x.items()},
                  **{f"did_{k}_post": v[2] for k, v in x.items()}}
        rows.append([f"r{r}", fmt(rho, 4), fmt(sa_b["scal"]["h_py"] / 1e6, 2),
                     fmtd(x["gpu"][0] / us), fmtd(x["work"][0] / us), fmtd(x["py"][0] / us),
                     fmtd(x["api"][0] / us),
                     fmtd((rho - 1) * sa_b["scal"]["h_work"] / us) if not isnan(rho) else "-",
                     fmtd(x["gpu"][1] / us), fmtd(x["work"][1] / us), fmtd(x["py"][1] / us),
                     fmtd(x["api"][1] / us), fmtd(x["gpu"][2] / us), fmtd(x["work"][2] / us),
                     f"{100 * cntA.get(r, 0) / max(len(whoA), 1):.0f}/"
                     f"{100 * cntB.get(r, 0) / max(len(whoB), 1):.0f}"])
    p(table(["rank", "speed B/A", "PyA_ms", "dGPU_base", "dWork_base", "dPy_base", "dAPI_base",
             "speed-only dWork", "DiDtrig gpu", "work", "py", "api", "DiDpost gpu", "work",
             "crit% A/B"], rows))
    p("  speed B/A = B/A duration ratio of identical API calls (same count per step, A-count"
      " weighted, ~2300 launches/step) = host CPU speed change of that rank between the runs;"
      f" d*_base = median over B's {base_cls} steps of B-A (" + ("paired" if all(paired_ok.values())
                                                                else "unpaired where pairing failed")
      + ");"
      " speed-only dWork = (speed-1) x A host work; DiDtrig/DiDpost = median paired B-A on trig /"
      " post-trig steps minus median on baseline steps = extra cost of such a step, free of"
      " per-rank host-speed shifts")
    rhos = [att[r]["rho"] for r in ranks]
    fit_w = linfit([(att[r]["rho"] - 1) * att[r]["work_A"] for r in ranks],
                   [att[r]["d_work_base"] for r in ranks])
    fit_p = linfit([(att[r]["rho"] - 1) * att[r]["py_A"] for r in ranks],
                   [att[r]["d_py_base"] for r in ranks])
    okr = [r for r in ranks if not isnan(att[r]["rho"]) and not isnan(att[r]["d_work_base"])]
    corr = (float(np.corrcoef([att[r]["rho"] for r in okr], [att[r]["d_work_base"] for r in okr])[0, 1])
            if len(okr) > 2 and np.ptp([att[r]["rho"] for r in okr]) > 0 else float("nan"))
    p(f"  host speed spread across ranks: B/A min {nanmin(rhos):.4f} max {nanmax(rhos):.4f} mean"
      f" {mean(rhos):.4f}; corr(speed, dWork_base) = {fmt(corr, 2)}")
    p(f"  always-on delta at equal host speed (cross-rank fit dX_base = a + b*(speed-1)*X_A):"
      f" host work a = {fmtd(fit_w[0] / us)} +- {fmt(fit_w[1] / us, 0)}, Python a ="
      f" {fmtd(fit_p[0] / us)} +- {fmt(fit_p[1] / us, 0)} us/step (b = {fmt(fit_w[2], 2)}, resid sd"
      f" {fmt(fit_w[3] / us, 0)}, n={fit_w[4]}); plain mean over ranks: work"
      f" {fmtd(mean([att[r]['d_work_base'] for r in ranks]) / us)}, median"
      f" {fmtd(med([att[r]['d_work_base'] for r in ranks]) / us)}")
    attr = {}
    if B_trig and any(paired_ok.values()):
        frac_t = len(B_trig) / max(len(B_all), 1)
        frac_p = len(B_post) / max(len(B_all), 1)
        for cls_, frac in (("trig", frac_t), ("post", frac_p)):
            vals = {k: [att[r][f"did_{k}_{cls_}"] for r in ranks] for k in fns}
            attr[cls_] = {k: (mean(v), med(v)) for k, v in vals.items()}
            attr[cls_]["frac"] = frac
            p(f"  {cls_}-step extra cost (DiD, mean | median over ranks): GPU step"
              f" {fmtd(attr[cls_]['gpu'][0] / us)} | {fmtd(attr[cls_]['gpu'][1] / us)} us; host work"
              f" {fmtd(attr[cls_]['work'][0] / us)} | {fmtd(attr[cls_]['work'][1] / us)} (Python"
              f" {fmtd(attr[cls_]['py'][0] / us)} | {fmtd(attr[cls_]['py'][1] / us)}, API"
              f" {fmtd(attr[cls_]['api'][0] / us)} | {fmtd(attr[cls_]['api'][1] / us)}) per {cls_}"
              f" step x {100 * frac:.1f}% of steps = {fmtd(attr[cls_]['gpu'][1] * frac / us)} us/step"
              " on the GPU period (median)")
        # raw per-step evidence (paired): system GPU-period delta and median host-work delta
        for cls_, ss in (("trig", B_trig), ("post", B_post)):
            items = []
            for b_ in ss:
                gd_ = [fns["gpu"](MB[r][b_]) - fns["gpu"](MA[r][a_]) for r in ranks if paired_ok[r]
                       for a_, bb in PR[r][3] if bb == b_]
                wd_ = [fns["work"](MB[r][b_]) - fns["work"](MA[r][a_]) for r in ranks if paired_ok[r]
                       for a_, bb in PR[r][3] if bb == b_]
                if gd_:
                    items.append(f"s{b_}: gpu {fmtd(med(gd_) / us)} work med {fmtd(med(wd_) / us)}"
                                 f" [{fmtd(nanmin(wd_) / us)}..{fmtd(nanmax(wd_) / us)}]")
            if items:
                p(f"    {cls_} steps, paired B-A us (work = host work over ranks, median [min..max]): "
                  + "; ".join(items))
        base_g = med([att[r]["d_gpu_base"] for r in ranks])
        p(f"    baseline ({base_cls}) steps: gpu {fmtd(base_g / us)}, host work median over ranks"
          f" {fmtd(med([att[r]['d_work_base'] for r in ranks]) / us)}")
        tot_code = (attr["trig"]["gpu"][1] * frac_t
                    + (attr["post"]["gpu"][1] * frac_p if not isnan(attr["post"]["gpu"][1]) else 0.0))
        p(f"  => mid-LA trig + post-trig steps explain {fmtd(tot_code / us)} us/step of the"
          f" measured {fmtd(dval(SB[focus]['all'], SA[focus]['all'], 'g_period') / us)} us/step;"
          f" always-on at equal host speed {fmtd(fit_w[0] / us)} +- {fmt(fit_w[1] / us, 0)};"
          " the rest is host-speed / critical-rank change between the runs")
    if not (capA.tr.cpu_tables or capB.tr.cpu_tables):
        p("  (host work and Python include CPU spin-waits outside CUDA calls, e.g. a main-thread"
          " wait on the CE helper or a GPU flag: untraced under --trace=cuda,nvtx unless NVTX"
          " ranges match --wait-nvtx; see the hidden-wait screen in [3])")
    att_summary = {"per_rank": att, "fit_work": fit_w, "fit_py": fit_p,
                   "corr_speed_dwork": corr, "baseline": base_cls, "did": attr}

    # [3] other threads + contention
    p("\n[3] OTHER THREADS of the worker process  (API calls per step, all ranks mean; "
      "role ce = issues DMA / stream-write driver calls)")
    keys = set()
    for r in ranks:
        for c in ("all",):
            keys |= set(SA[r][c]["oth"]) | set(SB[r][c]["oth"])
    rows = []
    def avg(S, c, i, kk):
        vals = [S[r][c]["oth"].get(kk, [0.0, 0.0])[i] for r in ranks if S[r][c]["n"]]
        return mean(vals) if vals else float("nan")

    for kk in sorted(keys):
        rows.append([kk[:40], fmt(avg(SA, "all", 0, kk), 2), fmt(avg(SB, "all", 0, kk), 2),
                     fmt(avg(SB, "trig", 0, kk), 2), fmt(avg(SB, "non", 0, kk), 2),
                     fmt(avg(SA, "all", 1, kk) / us, 1), fmt(avg(SB, "all", 1, kk) / us, 1),
                     fmt(avg(SB, "trig", 1, kk) / us, 1), fmt(avg(SB, "non", 1, kk) / us, 1)])
    if rows:
        p(table(["role:api", "nA", "nB", "nB_trig", "nB_non", "usA", "usB", "usB_trig",
                 "usB_non"], rows))
    else:
        p("  no API calls on other threads")
    CT = {}
    for tag, cap, MM in (("A", capA, MA), ("B", capB, MB)):
        CT[tag] = {}
        for r in ranks:
            v = cap.by_rank[r]
            wins = sorted((v.step_start.get(s_, v.host[s_][0]),
                           v.step_start.get(s_ + 1, v.host[s_ + 1][0])) for s_ in MM[r])
            CT[tag][r] = contention(cap.tr, v, wins)
        roles = sorted({ro for r in ranks if CT[tag][r] for ro in CT[tag][r]["roles"]} - {"any"})
        MMt = [s_ for r in ranks for s_ in MM[r] if MM[r][s_]["trig"]]
        ce_less = [r for r in ranks if "ce" not in cap.by_rank[r].thread_role.values()]
        if MMt and ce_less:
            p(f"  {tag}: NOTE mid-LA kernels ran but ranks {ce_less} show no CE-helper CUDA calls:"
              " the helper pthread made no driver call in the window (no-op jobs), so the CE"
              " contention test is vacuous there; its CPU polling and any main-thread spin-wait"
              " on it are invisible under --trace=cuda,nvtx (they count as Python / host work)."
              " Zero CE calls rule out CUcontext-lock contention only.")
        if not roles:
            p(f"  {tag}: no other-thread API activity -> contention test vacuous (nothing to"
              " overlap with)")
            continue
        for role in roles:
            xs = [CT[tag][r]["roles"][role] for r in ranks
                  if CT[tag][r] and role in CT[tag][r]["roles"]]
            pooled = defaultdict(lambda: [0, 0.0, 0.0])
            for x in xs:
                for k, y in x["per_api"].items():
                    a_ = pooled[k]
                    a_[0] += y["n_ov"]
                    a_[1] += y["ex_sum_ns"]
                    a_[2] += y["ex_sq_ns2"]
            n_ov = sum(a_[0] for a_ in pooled.values())
            tot = sum(a_[1] for a_ in pooled.values())
            sq = sum(a_[2] for a_ in pooled.values())
            m_ex = tot / n_ov if n_ov else float("nan")
            se_ex = (math.sqrt(max(sq / n_ov - m_ex * m_ex, 0.0) / max(n_ov - 1, 1))
                     if n_ov > 1 else float("nan"))
            ex_step = mean([x["excess_us_per_step"] for x in xs])
            verdict = ("negligible" if abs(ex_step) < 5 else "SIGNIFICANT")
            p(f"  {tag} contention vs {role} thread(s), {len(xs)} ranks pooled:"
              f" {mean([x['n_other_calls_per_step'] for x in xs]):.1f} {role} calls/step"
              f" ({mean([x['other_call_us_per_step'] for x in xs]):.1f} us);"
              f" main-thread calls overlapping them"
              f" {mean([x['n_main_calls_overlapping_per_step'] for x in xs]):.2f}/step;"
              f" excess per overlapping call {fmt(m_ex / us, 2)} +- {fmt(se_ex / us, 2)} us"
              f" (n={n_ov}); contention cost {ex_step:.2f} us/step -> {verdict}")
            top = sorted(pooled.items(), key=lambda kv: -kv[1][0])[:5]
            if top:
                p("    by main-thread API (n overlapping, mean excess us): " + "; ".join(
                    f"{k} n{a_[0]} {a_[1] / a_[0] / us:+.2f}" for k, a_ in top if a_[0]))
        if args.verbose and CT[tag].get(focus):
            for role, x in CT[tag][focus]["roles"].items():
                per = sorted(x["per_api"].items(), key=lambda kv: -kv[1]["n_ov"])[:6]
                if per:
                    p(f"    {tag} r{focus} vs {role}:")
                    p(table(["main-thread api", "n_ov", "med_ov_us", "n_near", "med_near_us",
                             "n_no", "med_no_us", "mean_ov", "mean_no", "excess_us/step"],
                            [[k[:30], y["n_ov"], fmt(y["med_ov_us"], 2), y["n_near"],
                              fmt(y["med_near_us"], 2), y["n_no"], fmt(y["med_no_us"], 2),
                              fmt(y["mean_ov_us"], 2), fmt(y["mean_no_us"], 2),
                              fmt(y["excess_us_per_step"], 2)] for k, y in per], indent="      "))
    p("  (excess = duration minus the rank's median duration of the same API when no other-thread"
      " driver call overlaps; blocked time removed; synchronize calls of other threads ignored)")
    # hidden-wait screen: API-free main-thread gaps (CPU spin-waits outside CUDA calls)
    p(f"  hidden-wait screen (main-thread API-free gaps, us; long = >= {args.hidden_gap_us:g} us;"
      " focus rank, then all ranks pooled over rank-steps):")
    grpA = [("A-all", base["all"])]
    grpB = [("B-trig", B_trig), ("B-post", B_post), ("B-quiet", B_quiet)] if B_trig \
        else [("B-all", B_all)]
    rows = (gap_screen_rows(MA[focus], grpA, f"r{focus}:")
            + gap_screen_rows(MB[focus], grpB, f"r{focus}:"))
    PA = {(r, s_): d for r in ranks for s_, d in MA[r].items()}
    PB = {(r, s_): d for r in ranks for s_, d in MB[r].items()}
    rows += gap_screen_rows(PA, [(g, [(r, s_) for r in ranks for s_ in ss]) for g, ss in grpA],
                            "all:")
    rows += gap_screen_rows(PB, [(g, [(r, s_) for r in ranks for s_ in ss]) for g, ss in grpB],
                            "all:")
    p(table(GAP_SCREEN_HDR, rows, indent="    "))
    p("  (a long wait that only trig steps have would raise max_gap / long_excess on B-trig vs"
      " B-quiet and A; equal rows exclude a single long hidden wait, not many short ones: those"
      " show only as per-layer Python in [6]. h_work/'host work' below includes such waits"
      " unless NVTX ranges matching --wait-nvtx mark them)")

    # [4] GPU per step
    p(f"\n[4] GPU per step, rank r{focus}  (main-stream exclusive kernel time by group; deltas us"
      " per step)  [all-rank mean deltas in brackets]")
    rows = []

    def gdel(r, c, gi, fld="g_excl"):
        if not (SB[r][c]["n"] and SA[r][c]["n"]):
            return float("nan")
        return (SB[r][c][fld][gi] - SA[r][c][fld][gi]) / us

    for gi, g in enumerate(GROUPS):
        rows.append([g, fmt(sa["all"]["g_excl"][gi] / us, 0), fmt(sb["all"]["g_excl"][gi] / us, 0),
                     fmtd(gdel(focus, "all", gi), 1), fmtd(gdel(focus, "trig", gi), 1),
                     fmtd(gdel(focus, "non", gi), 1),
                     f"[{fmtd(mean([gdel(r, 'all', gi) for r in ranks]), 1)}]",
                     fmt(sa["all"]["g_raw"][gi] / us, 0), fmt(sb["all"]["g_raw"][gi] / us, 0),
                     fmtd(gdel(focus, "all", gi, "g_raw"), 1)])
    for lab_, k in (("side-stream-only busy", "g_side_only"), ("idle: host-caused", "g_idle_host"),
                    ("idle: dependency", "g_idle_dep"), ("idle: micro", "g_idle_micro"),
                    ("idle: unknown", "g_idle_unk"), ("= GPU step period", "g_period")):
        rows.append([lab_, fmt(sa["all"]["scal"][k] / us, 0), fmt(sb["all"]["scal"][k] / us, 0),
                     *[fmtd(x, 1) if x != "-" else "-" for x in
                       [dval(sb[c], sa[c], k) / us if sb[c]["n"] and sa[c]["n"] else float("nan")
                        for c in cols]],
                     f"[{fmtd(mean([dval(SB[r]['all'], SA[r]['all'], k) / us for r in ranks]), 1)}]",
                     "", "", ""])
    p(table(["component", "A", "B", "dAll", "dTrig", "dNon", "[dAll ranks]", "rawA", "rawB",
             "dRaw"], rows))
    p("  (exclusive = time not already covered by earlier main-stream kernels; raw = summed"
      " kernel durations on all streams)")
    # B-only / A-only / changed kernels (focus rank)
    kA, kB = sa["all"]["kn"], sb["all"]["kn"]
    onlyB = [k for k in kB if k not in kA]
    onlyA = [k for k in kA if k not in kB]
    rows = []
    for k in sorted(onlyB, key=lambda k: -kB[k][1]):
        rows.append([k[:48], fmt(kB[k][0], 2), fmt(kB[k][1] / us, 1),
                     fmt(sb["trig"]["kn"].get(k, [0, 0])[0], 2) if sb["trig"]["n"] else "-",
                     fmt(sb["trig"]["kn"].get(k, [0, 0])[1] / us, 1) if sb["trig"]["n"] else "-",
                     fmt(sb["non"]["kn"].get(k, [0, 0])[0], 2) if sb["non"]["n"] else "-"])
    p(f"  kernels only in B (r{focus}; per step):")
    p(table(["kernel", "n/step", "us/step", "n/trig-step", "us/trig-step", "n/non-trig-step"], rows,
            indent="    ") if rows else "    none")
    if onlyA:
        p("  kernels only in A: " + "; ".join(f"{k[:40]} n{kA[k][0]:.2f} {kA[k][1] / us:.1f}us"
                                              for k in sorted(onlyA, key=lambda k: -kA[k][1])[:8]))
    ch = []
    for k in set(kA) & set(kB):
        dn = kB[k][0] - kA[k][0]
        dtm = (kB[k][1] - kA[k][1]) / us
        if abs(dn) >= 0.5 or abs(dtm) >= 20:
            ch.append((abs(dtm), [k[:48], fmt(kA[k][0], 1), fmt(kB[k][0], 1), fmtd(dn, 2),
                                  fmt(kA[k][1] / us, 0), fmt(kB[k][1] / us, 0), fmtd(dtm, 1)]))
    if ch:
        ch.sort(key=lambda x: -x[0])
        p("  kernels in both with changed count (>=0.5/step) or time (>=20 us/step):")
        p(table(["kernel", "nA", "nB", "dN", "usA", "usB", "dUs"], [x[1] for x in ch[:args.top]],
                indent="    "))
    # mid-LA detail on B trig steps
    if B_trig:
        mm = sb["trig"]["mid"]
        p("  mid-LA kernels on B trig steps (r%d, per trig step): " % focus + "; ".join(
            f"{k} n{c:.1f} {t / us:.0f}us" for k, (c, t) in sorted(mm.items())))
        vB = capB.by_rank[focus]
        trg = re.compile(args.trig_kernel)
        ids = [n_ for n_ in np.unique(vB.kname) if trg.search(capB.tr.name(n_))]
        sel = np.isin(vB.kname, ids) & np.isin(vB.klab, B_trig)
        if sel.any():
            byn = defaultdict(list)
            for n_, du in zip(vB.kname[sel], (vB.ke[sel] - vB.ks[sel]) / 1e3):
                byn[capB.tr.name(n_)].append(du)
            p("  mid-LA kernel durations (us) min/med/max, n<10us = gated-off: " + "; ".join(
                f"{k} {min(x):.1f}/{med(x):.1f}/{max(x):.1f} n<10us {sum(1 for y in x if y < 10)}/{len(x)}"
                for k, x in sorted(byn.items())))
        rowsT = []
        for s in B_trig:
            d_ = MB[focus].get(s)
            if d_ is None:
                continue
            rowsT.append([s, int(d_["n_mid"]), fmt(d_["t_mid"] / us, 0), int(d_["n_peer"]),
                          fmt(d_["peer_mb"], 1), int(d_["n_ce_copy"]), int(d_["n_ce_calls"]),
                          int(d_["gate"]), "-" if d_["hsh"] is None else d_["hsh"],
                          fmt(d_["h_period"] / 1e6, 2), fmt(d_["g_period"] / 1e6, 2)])
        p(table(["trig step", "n_mid", "mid_us", "peer_copies", "peer_MB", "ce_memcpy_calls",
                 "ce_calls", "gate", "hsh", "host_ms", "gpu_ms"], rowsT, indent="    "))

    # [5] pre0
    p(f"\n[5] PRE0 analogue (us per step; A, B, deltas B-all / B-trig / B-nontrig), rank r{focus}"
      " [all-rank mean dAll]")
    rows = []
    for lab_, k in (("host: step start -> L0 router launch", "h_pre0"),
                    ("  of which API", "h_pre0_api"), ("  of which Python", "h_pre0_py"),
                    ("  prep: step start -> fwd anchor", "h_prep"),
                    ("  fwd: fwd anchor -> L0 router launch", "h_fwd0"),
                    ("    of which Python", "h_fwd0_py"),
                    ("GPU: prev-step MoE end -> L0 router", "g_pre0"),
                    ("GPU: step first kernel -> L0 router", "g_pre0_in"),
                    ("GPU: fwd anchor kernel -> L0 router", "g_fwd_in")):
        rows.append([lab_, fmt(sa["all"]["scal"][k] / us, 0), fmt(sb["all"]["scal"][k] / us, 0),
                     *drow(sa, sb, k),
                     f"[{fmtd(mean([dval(SB[r]['all'], SA[r]['all'], k) / us for r in ranks]), 1)}]"])
    p(table(["pre0", "A", "B", "dAll", "dTrig", "dNon", "[dAll ranks]"], rows))
    p("  (the telemetry pre0 (rank 0, sampled) is a GPU interval: last layer's post_moe event ->"
      " next step's layer-0 pre_moe event = 'GPU: prev-step MoE end -> L0 router' minus any"
      " batch_done stall; it is NOT the host pre0, whose start depends on the step family:"
      f" A [{capA.step_family}] / B [{capB.step_family}]. The host rows from the forward anchor"
      " on are family-independent.)")

    # [6] per-layer host
    p(f"\n[6] PER-LAYER HOST TIME, rank r{focus}  (router(l) launch -> router(l+1) launch; us per"
      " layer, B-A)")
    for c in cols:
        la, lb = sa[c].get("layers"), sb[c].get("layers")
        if la is None or lb is None or len(la["len"]) != len(lb["len"]):
            if sb[c]["n"]:
                p(f"  {c}: per-layer arrays unavailable or layer counts differ")
            continue
        dlen = lb["len"] - la["len"]
        dpy = (lb["len"] - lb["api"]) - (la["len"] - la["api"])
        dapi = (lb["api"] - lb["blk"]) - (la["api"] - la["blk"])
        dblk = lb["blk"] - la["blk"]
        nl = len(dlen)
        top = np.argsort(-dlen)[:8]
        p(f"  B-{c} (n_B={sb[c].get('layers_n', 0)}, n_A={sa[c].get('layers_n', 0)}, {nl} layers):"
          f" sum dLayer {dlen.sum() / us:+.0f} = Python {dpy.sum() / us:+.0f} + API(unblk)"
          f" {dapi.sum() / us:+.0f} + blocked {dblk.sum() / us:+.0f}; median per layer"
          f" {np.median(dlen) / us:+.1f} (Python {np.median(dpy) / us:+.1f}, API"
          f" {np.median(dapi) / us:+.1f}) -> uniform part {np.median(dlen) * nl / us:+.0f}")
        p("    top layers by dLayer: " + "; ".join(
            f"L{i} {dlen[i] / us:+.0f} (py {dpy[i] / us:+.0f}, api {dapi[i] / us:+.0f},"
            f" blk {dblk[i] / us:+.0f})" for i in top))

    # per-layer trig-step cost: paired DiD (trig - quiet), median over ranks
    if B_trig and (B_quiet or B_non) and all(paired_ok.values()):
        def lay_arr(d):
            L = d.get("layers")
            if L is None:
                return None
            return np.vstack([L["len"], L["len"] - L["api"], L["api"] - L["blk"]])

        per_rank = []
        for r in ranks:
            dts, dbs = [], []
            for a_, b_ in PR[r][3]:
                la_, lb_ = lay_arr(MA[r][a_]), lay_arr(MB[r][b_])
                if la_ is None or lb_ is None or la_.shape != lb_.shape:
                    continue
                if trigB.get(b_):
                    dts.append(lb_ - la_)
                elif b_ in base_set:
                    dbs.append(lb_ - la_)
            if dts and dbs:
                per_rank.append(np.median(dts, axis=0) - np.median(dbs, axis=0))
        shapes = Counter(x.shape for x in per_rank)
        if shapes:
            shp = shapes.most_common(1)[0][0]
            dd_ = np.median([x for x in per_rank if x.shape == shp], axis=0)
            dlen, dpy, dapi = dd_[0], dd_[1], dd_[2]
            top = np.argsort(-dlen)[:12]
            p(f"  trig-step extra host time per layer (paired DiD vs {base_cls} steps, median over"
              f" {len(per_rank)} ranks): sum {dlen.sum() / us:+.0f} = Python {dpy.sum() / us:+.0f}"
              f" + API {dapi.sum() / us:+.0f}; median per layer {np.median(dlen) / us:+.1f} ->"
              f" uniform part {np.median(dlen) * len(dlen) / us:+.0f}, layer-specific"
              f" {(dlen.sum() - np.median(dlen) * len(dlen)) / us:+.0f}")
            p("    top layers: " + "; ".join(
                f"L{i} {dlen[i] / us:+.0f} (py {dpy[i] / us:+.0f}, api {dapi[i] / us:+.0f})"
                for i in sorted(top)))
            layer_did = {"len": dlen, "py": dpy, "api": dapi}
        else:
            layer_did = None
    else:
        layer_did = None

    # [7] regression budget
    p(f"\n[7] REGRESSION BUDGET  B - A, us per step: focus rank r{focus} | critical path"
      " (per step, the critical rank's metrics) | [all-rank mean, B-all]")
    labels = (
        ("api_launch", "launch API calls (unblocked)"),
        ("api_event", "event API (record/wait/query/create/destroy)"),
        ("api_stream_memop", "stream mem-ops (wait/write value)"),
        ("api_memcpy", "memcpy/memset API"),
        ("api_sync", "synchronize API"),
        ("api_other", "other API"),
        ("blocked", "blocked in API (command buffer full)"),
        ("nesting_corr", "API nesting correction"),
        ("py_pre0", "Python: pre0 (step start -> L0 router)"),
        ("py_prep", "Python: prep (step start -> fwd anchor)"),
        ("py_fwd_pre0", "Python: fwd pre0 (fwd anchor -> L0 router)"),
        ("py_layers_uniform", "Python: per-layer, uniform (median x layers)"),
        ("py_layers_excess", "Python: per-layer, excess at specific layers"),
        ("py_tail", "Python: tail (batch-end -> next step)"),
        ("py_total", "Python: total (segments unavailable)"),
    )
    keys3 = (focus, "crit")
    hb = {(r, c): budget(SA[r][c], SB[r][c]) for r in keys3 for c in cols}
    hr = {r: budget(SA[r]["all"], SB[r]["all"]) for r in ranks}

    def cell(bd, k, i=0):
        if not bd or k not in bd[0]:
            return float("nan")
        return bd[0][k][i]

    def dd(r, c, k):
        return (dval(SB[r][c], SA[r][c], k) if SB[r][c]["n"] and SA[r][c]["n"]
                else float("nan"))

    allr = lambda k: mean([dval(SB[r]["all"], SA[r]["all"], k) for r in ranks])  # noqa: E731
    combos = [(r, c) for r in keys3 for c in cols]
    meas = {rc: dd(rc[0], rc[1], "g_period") for rc in combos}
    hostp = {rc: dd(rc[0], rc[1], "h_period") for rc in combos}
    rows = [["MEASURED step period (GPU windows)", *[fmtd(meas[rc] / us) for rc in combos],
             f"[{fmtd(allr('g_period') / us)}]"],
            ["  +-1 SE", *[fmt(dse(SB[r][c], SA[r][c], "g_period") / us, 0) for r, c in combos], ""]]
    sums = {rc: 0.0 for rc in combos}
    for k, lab_ in labels:
        vals = {rc: cell(hb[rc], k) for rc in combos}
        if k in ("py_total", "nesting_corr") and all(isnan(x) or abs(x) < 500 for x in vals.values()):
            continue
        if all(isnan(x) for x in vals.values()) and all(isnan(cell(hr[r], k)) for r in ranks):
            continue  # e.g. py_pre0 when it is split into prep + fwd pre0
        rv = mean([cell(hr[r], k) for r in ranks])
        extra = ""
        if k.startswith("api_"):
            extra = " (calls " + "/".join(fmtd(cell(hb[(focus, c)], k, 1) / us) for c in cols) + ")"
        ses = {rc: cell(hb[rc], k, 2) for rc in combos}
        rows.append([("  " + lab_)[:52] + extra,
                     *[fmtd(vals[rc] / us) + (f"+-{ses[rc] / us:.0f}" if rc == (focus, "all")
                                               and not isnan(ses[rc]) else "") for rc in combos],
                     f"[{fmtd(rv / us)}]"])
        for rc, x in vals.items():
            if not isnan(x):
                sums[rc] += x
    rows.append(["= host period delta (sum of the above)", *[fmtd(sums[rc] / us) for rc in combos],
                 f"[{fmtd(allr('h_period') / us)}]"])
    rows.append(["  check: measured host period delta", *[fmtd(hostp[rc] / us) for rc in combos], ""])
    rows.append(["UNEXPLAINED = GPU period - host sum",
                 *[fmtd((meas[rc] - sums[rc]) / us) for rc in combos],
                 f"[{fmtd((allr('g_period') - allr('h_period')) / us)}]"])
    hdr = ["component"] + [f"{'r%d' % r if r != 'crit' else 'crit'}:{c}" for r, c in combos] + ["[ranks]"]
    p(table(hdr, rows))
    p("  (API rows: delta of unblocked API time; 'calls' = focus-rank part due to the change in"
      " call count at A's mean duration, the rest is slower/faster calls; blocked = host waiting"
      " for the GPU queue; Python = non-API main-thread time; UNEXPLAINED = the GPU period moved"
      " without this host moving: the host was off the critical path for part of the window"
      " (its launch lead changed) or GPU-side work set the pace)")
    rows = []
    gsum = {rc: 0.0 for rc in combos}

    def gd(r, c, gi):
        if not (SB[r][c]["n"] and SA[r][c]["n"]):
            return float("nan")
        return SB[r][c]["g_excl"][gi] - SA[r][c]["g_excl"][gi]

    for gi, g in enumerate(GROUPS):
        vals = {rc: gd(rc[0], rc[1], gi) for rc in combos}
        if all(isnan(x) or abs(x) < 50 for x in vals.values()):
            continue
        rows.append([f"  GPU {g} (main-stream exclusive)", *[fmtd(vals[rc] / us) for rc in combos],
                     f"[{fmtd(mean([gdel(r, 'all', gi) for r in ranks]))}]"])
        for rc, x in vals.items():
            if not isnan(x):
                gsum[rc] += x
    for k, lab_ in (("g_side_only", "side-stream-only busy"), ("g_idle_host", "idle: host-caused"),
                    ("g_idle_dep", "idle: dependency"), ("g_idle_micro", "idle: micro"),
                    ("g_idle_unk", "idle: unknown")):
        vals = {rc: dd(rc[0], rc[1], k) for rc in combos}
        rows.append([f"  GPU {lab_}", *[fmtd(vals[rc] / us) for rc in combos],
                     f"[{fmtd(allr(k) / us)}]"])
        for rc, x in vals.items():
            if not isnan(x):
                gsum[rc] += x
    rows.append(["= GPU components sum", *[fmtd(gsum[rc] / us) for rc in combos], ""])
    rows.append(["  remainder (GPU period - components)",
                 *[fmtd((meas[rc] - gsum[rc]) / us) for rc in combos], ""])
    p("  GPU-side view of the same delta:")
    p(table(hdr, rows))
    hb_focus = {c: hb[(focus, c)] for c in cols}
    hb_crit = {c: hb[("crit", c)] for c in cols}

    if args.json:
        out = {
            "mode": "diff",
            "A": {"file": capA.path, "steps": capA.steps, "step_source": capA.step_source,
                  "step_family": capA.step_family, "step_boundary": capA.boundary,
                  "trig_steps": A_trig},
            "B": {"file": capB.path, "steps": capB.steps, "step_source": capB.step_source,
                  "step_family": capB.step_family, "step_boundary": capB.boundary,
                  "trig_steps": B_trig, "gate1_steps": [s for s in B_trig if gateB[s]],
                  "post_trig_steps": B_post},
            "comparability": {"warnings": cmp_warn, "notes": cmp_notes,
                              "host_step_start": {r: [capA.by_rank[r].step_start_src,
                                                      capB.by_rank[r].step_start_src]
                                                  for r in ranks}},
            "params": params_json(args),
            "focus_rank": focus,
            "baseline": base_desc,
            "baseline_steps_A": {k_: base[k_] for k_ in base},
            "class_steps_B": {k_: subsets[k_] for k_ in subsets},
            "groups": GROUPS,
            "summary_A": {r: {c: _summ_json(SA[r][c]) for c in SA[r]} for r in ranks + ["crit"]},
            "summary_B": {r: {c: _summ_json(SB[r][c]) for c in SB[r]} for r in ranks + ["crit"]},
            "budget_focus": {c: hb_focus[c][0] for c in cols},
            "budget_crit": {c: hb_crit[c][0] for c in cols},
            "critical_rank_A": whoA, "critical_rank_B": whoB,
            "budget_ranks": {r: hr[r][0] for r in ranks},
            "contention": CT,
            "attribution": att_summary,
            "layer_did_trig": layer_did,
            "step_metrics_A": {r: {s: _metrics_json(d) for s, d in MA[r].items()} for r in ranks},
            "step_metrics_B": {r: {s: _metrics_json(d) for s, d in MB[r].items()} for r in ranks},
        }
        with open(args.json, "w") as f:
            json.dump(jsonable(out), f)
        p(f"\njson: {args.json}")


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="See the module docstring for the full method notes.",
    )
    ap.add_argument("sqlite", nargs="?", help="single-capture mode: the nsys SQLite export")
    ap.add_argument("--diff", nargs=2, metavar=("A", "B"),
                    help="diff mode: explain B's per-step regression vs A")
    ap.add_argument("--ranks", help="ranks to report per rank in single mode, e.g. 0,4 or 0-3 "
                    "(default: all). Cross-rank imbalance (b) always uses every rank.")
    ap.add_argument("--steps", help="single mode: step labels A:B (half-open), A:, :B or a list")
    ap.add_argument("--steps-a", help="diff mode: step labels of capture A")
    ap.add_argument("--steps-b", help="diff mode: step labels of capture B")
    ap.add_argument("--tokens", default=None,
                    help="keep steps by token count: all | mode | N (default: all in single mode,"
                    " mode in diff mode)")
    ap.add_argument("--focus-rank", type=int, help="diff mode: rank for the detailed tables")
    ap.add_argument("--json", help="write full per-rank/per-step results here")
    ap.add_argument("--verbose", action="store_true", help="print more per-rank tables")
    ap.add_argument("--keep-edges", action="store_true", help="keep first/last captured step")
    ap.add_argument("--ref-rank", type=int, help="reference rank for step labels")
    ap.add_argument("--step-nvtx", default=None,
                    help="regex for step NVTX ranges, or 'none' for anchor-kernel labelling"
                    " (default: auto-detect the family; in diff mode one family common to A and B)")
    ap.add_argument("--allow-family-mismatch", action="store_true",
                    help="diff mode: when A and B share no step-NVTX family, label each with its"
                    " own family instead of anchor-labelling both (prep/tail rows then differ in"
                    " meaning; a WARNING is printed)")
    ap.add_argument("--step-anchor", default=STEP_ANCHOR_DEFAULT,
                    help="kernel regex that starts a step when no step NVTX is used")
    ap.add_argument("--fwd-anchor", default=FWD_ANCHOR_DEFAULT,
                    help="kernel regex of the model-forward start (first match launched before"
                    " the layer-0 router); splits host pre0 into family-dependent prep and"
                    " family-independent fwd pre0 ('' disables)")
    ap.add_argument("--be-kernel", default=None,
                    help="kernel regex of batch-end work (default: pclb_plan/pclb_pull class);"
                    " only kernels launched after the step's last router count")
    ap.add_argument("--host-nvtx", default=HOST_NVTX_DEFAULT,
                    help="regex for host NVTX ranges summarised per step")
    ap.add_argument("--wait-nvtx", default=WAIT_NVTX_DEFAULT,
                    help="regex of main-thread NVTX ranges that mark host waits (removed from"
                    " host work; '' disables)")
    ap.add_argument("--hidden-gap-us", type=float, default=400.0,
                    help="hidden-wait screen threshold for API-free main-thread gaps (normal"
                    " Python gaps reach ~300 us at p99.9)")
    ap.add_argument("--trig-kernel", default=TRIG_KERNEL_DEFAULT,
                    help="kernel regex marking a mid-LA (trig) step")
    ap.add_argument("--top", type=int, default=14, help="rows in the per-name tables")
    ap.add_argument("--pair-min-corr", type=float, default=0.8,
                    help="diff mode: min per-step attention-time correlation to pair A/B steps")
    ap.add_argument("--baseline", choices=("auto", "paired", "class", "all"), default="auto",
                    help="diff mode: A steps compared with each B class (trig/non/post/quiet):"
                    " paired = A steps at the same batch positions; class = A steps of the same"
                    " class if A has any, else all A steps; all = all A steps; auto = paired when"
                    " pairing reaches --pair-min-corr, else class")
    ap.add_argument("--min-align-match", type=float, default=0.98)
    ap.add_argument("--micro-gap-us", type=float, default=5.0)
    ap.add_argument("--lead-floor-us", type=float, default=200.0)
    ap.add_argument("--host-bound-frac", type=float, default=0.01)
    args = ap.parse_args()
    if bool(args.diff) == bool(args.sqlite):
        ap.error("give either one SQLite file (single mode) or --diff A B")
    if args.diff:
        tok = args.tokens or "mode"
        trA, trB = Trace(args.diff[0]), Trace(args.diff[1])
        fam, note = None, ""
        if not args.step_nvtx:
            fa, fb = present_families(trA), present_families(trB)
            common = [f for f in fa if f in fb]
            if common:
                fam = common[0]
            elif (fa or fb) and not args.allow_family_mismatch:
                fam = "anchor"
                note = (f"no step-NVTX family common to A {fa or '[none]'} and B {fb or '[none]'}:"
                        f" both labelled by the anchor kernel /{args.step_anchor}/ so the step"
                        " boundaries match (--allow-family-mismatch keeps each capture's own"
                        " family)")
        capA = Capture(args.diff[0], args, args.steps_a, tok, "A", trace=trA, family=fam)
        capB = Capture(args.diff[1], args, args.steps_b, tok, "B", trace=trB, family=fam)
        if fam == "anchor" and not args.step_nvtx:
            for c_ in (capA, capB):
                c_.notes.insert(0, note)
        report_diff(capA, capB, args)
    else:
        cap = Capture(args.sqlite, args, args.steps, args.tokens or "all")
        report_single(cap, args)


if __name__ == "__main__":
    main()
