# vLLM-PCLB: Predict-and-Correct Dynamic MoE Load Balancing

**PCLB** (`--enable-eplb --eplb-config '{"mode":"pclb"}'`) is an online Expert-Parallel (EP) load balancer for Mixture-of-Experts (MoE) serving in vLLM on NVIDIA Blackwell (`SM100`).

Periodic EPLB rearranges experts every few thousand steps from coarse historical counts, so it cannot track request-mix shifts from one batch to the next. PCLB instead reserves **two redundant expert slots per EP rank** (`LP = E / R + 2`) and dynamically adapts expert placement and token routing on every prefill step with zero Python/NCCL synchronization on the hot path:

- **Predict (End-of-Step Batched Planner + Async SM Pull):** After the last MoE layer of a prefill step, a single batched CUDA planner on a side stream updates per-layer cosine-gated EMA load forecasts, selects straggler-relieving replica moves, and pulls new replica weights directly from their owners over NVLink using vectorized streaming SM loads/stores while the step finishes.
- **Correct (Per-Layer Live Exact-Batch Router):** Before each balanced MoE layer on the next prefill step, a fused routing kernel inspects the layer's *actual* token histogram and splits each replicated expert's tokens between its home slot and replica—so the forecast only decides *where* replicas live, never *how many* tokens they receive.
- **Roofline Decode Preservation:** Decode steps stay 100% CUDA-graph capturable (`FULL_DECODE_ONLY`), routing home on sparse low-batch tensor-parallel FP8 decode (preventing HBM weight-bandwidth amplification) and reusing whole-expert-snapped splits on data-parallel decode.

---

## 1. Architecture & Technical Details

### Physical Layout & Symmetric Peer Memory

With $R$ EP ranks and $E$ routed experts ($E_H = E / R$ home experts per rank), each rank owns $L_P = E_H + 2$ physical expert slots ($P = R \cdot L_P$ total):

- **Home slot** of logical expert $e$: $\lfloor e / E_H \rfloor \cdot L_P + (e \bmod E_H)$ (immutable after startup; periodic rearrangement is disabled).
- **Replica slot** $q = 2r + k$ ($k \in \{0, 1\}$): $r \cdot L_P + E_H + k$. A replica holding an expert homed on its own rank is treated as **idle** (no router targets it). At startup, each rank initializes its two replica slots to its own first two home experts, so PCLB starts identical to static EP and loads only local experts from checkpoint.

At initialization, `migrate_expert_weights` (`vllm/distributed/eplb/pclb/peer_memory.py`) migrates each layer's expert weight tensors in place via `Tensor.set_` into a single NVLink-addressable symmetric memory allocation per layer and builds compact device pointer tables (`mirror_ptrs`, `dst_ptrs`). Each rank also allocates a double-buffered `SymmetricBoard` storing epoch-tagged replica directories (`int64`, `(epoch << 32) | expert`) and data-parallel routing histograms (`int32`).

### Step Protocol

Before each forward pass, `EplbState.prepare_forward` invokes `PclbRuntime.begin_step`. A step is classified as a balanced prefill step iff the stream is not capturing/replaying a full CUDA graph and the maximum token count across DP ranks meets the prefill threshold (`2048` tokens for tensor-parallel EP, `256` tokens for data-parallel EP). Because the threshold check uses DP-synchronized host counts, all ranks agree without device synchronization.

```text
Main Stream (Step t):
  [wait plan_done(t-1)] -> Layer 0: Correct Router -> MoE Experts -> ... -> Layer L-1: Correct Router -> MoE Experts -> [record post_event] -> Step Tail / Next Step Prelude

Copy Stream (Overlapped):
                                                                                                           [wait post_event] -> pclb_plan_replicas -> pclb_pull_replica_weights -> [record plan_done(t)]
```

#### 1) Correct: Per-Layer Live Exact-Batch Routing

Each balanced MoE layer calls `PclbLayer.map_ids` after routed-expert capture (preserving logical expert IDs for capture) to rewrite `topk_ids` in place into physical slot IDs and accumulate exact histograms into `cnt`:

- **Tensor-Parallel EP (`pclb_route_tp_kernel`):** Every rank observes the same batch, requiring zero inter-rank communication. The kernel counts the layer's exact expert histogram; the final CTA runs iterative water-filling over the active replicas in `block_m = 128` grouped-GEMM tile granularity and emits a per-replica threshold. Each token-expert assignment redirects to the replica iff a deterministic Weyl hash of `(row, expert)` falls below its threshold, guaranteeing identical routing across all TP ranks.
- **Data-Parallel EP (`pclb_assign_dp_quotas_kernel` + `pclb_route_exact_kernel`):** Each rank publishes its local histogram to its `SymmetricBoard`, reads peers' histograms over NVLink (falling back to home routing if a peer misses the 200 ms timeout), and runs identical global water-filling (`block_m = 16`). For a replicated expert with global count $H$ and replica quota $m$, rank $r$ with prefix totals $p_b, p_a$ moves exactly $\lfloor p_a m / H \rfloor - \lfloor p_b m / H \rfloor$ of its local tokens, ensuring the ranks collectively transfer exactly $m$ tokens. It also writes a per-layer split table reused during decode.

#### 2) Predict: End-of-Step Batched Planning & Vectorized NVLink SM Pull

After the last MoE layer enqueues its experts, the main stream records `post_event`, the side `copy_stream` waits on it, and `pclb_plan_and_pull` executes two fused kernels across all `active_layers` in a single launch pair:

1. **Cosine-Gated Adaptive Forecast (`pclb_plan_replicas_kernel`, 1 CTA/layer):**
   Computes cosine similarity $c_t = \cos(\hat{h}_{t-1}, h_t)$ between the previous forecast and the step's exact histogram, then updates and rescales the forecast:
   $$\hat{h}_t = (\gamma \cdot c_t^6)\,\hat{h}_{t-1} + h_t$$
   Strong regime shifts ($c_t \ll 1$) rapidly damp stale history while steady workloads preserve smooth EMA estimates ($\gamma = 0.88$ for TP-EP, $0.80$ for DP-EP).

2. **Direct Straggler-Relief Placement with Idle-Slot Priority & Adaptive Swap Cost:**
   Starting from the current replica directory, the planner iteratively selects the most loaded rank, picks the coldest replica slot on another rank (**prioritizing idle slots before evicting active replicas**), and tests the overloaded rank's best-fitting candidate expert (evaluated with fractional water-filling, plus a whole-expert model under TP-EP). Across up to 4 candidate moves per layer (at most 2 off any single rank), it commits only the prefix maximizing peak-load reduction net of an adaptive per-move migration cost:
   $$\text{cost}_{\text{move}} = \max\!\left(c_{\text{floor}},\; c_{\text{swap}} \cdot c_t^2\right)$$
   This suppresses churn during steady state while lowering the barrier to migrate when the distribution shifts.

3. **Vectorized Idle-SM NVLink Pull (`pclb_pull_replica_weights_kernel`):**
   Streams newly assigned expert weights directly from owners' immutable home rows into local replica slots using `ld/st.global.cs.v4.u32` (cache-streaming 128-bit vector transactions) over NVLink without helper threads or copy-engine contention. The copy stream records `plan_done`, which the main stream waits on before the first balanced layer of the next prefill step (or on transition into decode).

#### 3) Decode Steps & CUDA Graph Safety

Decode passes never launch dynamic planning or peer-board kernels and remain fully capturable in `FULL_DECODE_ONLY` CUDA graphs:

- **Tensor-Parallel EP (`pclb_route_home_kernel`):** Routes all tokens to home slots. On memory-bound low-batch FP8 decode (e.g., 57 MB/expert), splitting experts across ranks duplicates HBM weight reads and degrades latency; routing home preserves sparse weight locality.
- **Data-Parallel EP (`pclb_route_split_kernel`):** Reuses the last prefill step's split table snapped to whole-expert moves at the `prefill -> decode` boundary (keeping a replica iff prefill moved at least half of that expert's tokens there and the replica still holds it).

---

## 2. Codebase Map & Compiled Kernel Footprint (`SM100`)

### Key Files

| Path | Role |
| :--- | :--- |
| `csrc/moe/pclb/common.cuh` | Shared constants, fast-division helpers, NVLink acquire/release atomics, PDL macros |
| `csrc/moe/pclb/planner.cuh`, `planner.cu` | Batched cosine-gated EMA planner & vectorized SM weight pull (`pclb_plan_and_pull`) |
| `csrc/moe/pclb/router_tp.cuh`, `router_tp.cu` | Zero-comm TP live Weyl router (`pclb_route_tp`) & static home router (`pclb_route_home`) |
| `csrc/moe/pclb/router_dp.cuh`, `router_dp.cu` | NVLink symmetric-board DP quota router (`pclb_route_dp`) & graph-safe decode split router (`pclb_route_split`) |
| `vllm/distributed/eplb/pclb/runtime.py` | `PclbRuntime` & `PclbLayer`: step state machine, stream/event ordering, quiescing |
| `vllm/distributed/eplb/pclb/peer_memory.py` | Symmetric peer-memory expert weight migration (`Tensor.set_`) & `SymmetricBoard` |
| `vllm/distributed/eplb/pclb/layout.py`, `settings.py`, `ops.py` | Physical/replica topology, resolved TP/DP defaults, `torch.ops._moe_C` bindings |
| `docs/design/pclb.md`, `docs/serving/expert_parallel_deployment.md` | Full design specification, memory layout, and deployment guide |
| `tests/kernels/moe/pclb_reference.py`, `test_pclb_ops.py`, `tests/distributed/test_eplb_pclb.py` | CPU reference models, kernel unit tests, and distributed integration tests |
| `benchmarks/pclb/` | Multi-model PD benchmark harness, CPU/NUMA pinning helper, and Nsight report scripts |

### Compiled Blackwell (`sm_100f`, CUDA 12.9+) Kernel Resources

Verified via `cuobjdump -res-usage` on the compiled `_moe_C` objects (**zero stack frame / zero local-memory spill across all 7 kernels**, zero undefined `c10::`/`at::`/`torch::` symbols under Torch Stable ABI):

| CUDA Kernel (`vllm::pclb::*`) | Variant | Regs | SMEM (B) | Stack / Local | Role |
| :--- | :---: | ---: | ---: | :---: | :--- |
| `pclb_plan_replicas_kernel` | `R=8, E=256 / 384` | `126 / 120` | `12,496 / 17,616` | `0 / 0` | Batched cosine-EMA straggler-relief planner |
| `pclb_pull_replica_weights_kernel` | `R=8` | `32` | `5,124` | `0 / 0` | Vectorized streaming NVLink SM weight pull |
| `pclb_route_tp_kernel` | `R=8, E=256 (i32/i64)` | `48 / 40` | `5,328` | `0 / 0` | Live exact-batch tile water-fill Weyl router (TP-EP) |
| `pclb_assign_dp_quotas_kernel` | `R=8, E=256 / 384` | `40 / 38` | `14,272 / 20,432` | `0 / 0` | NVLink board exchange & global water-fill (DP-EP) |
| `pclb_route_exact_kernel` | `i32 / i64` | `32` | `3,524` | `0 / 0` | Exact prefix-quota token routing (DP-EP prefill) |
| `pclb_route_split_kernel` | `i32 / i64` | `27 / 28` | `9,216` | `0 / 0` | Graph-safe split routing (DP-EP decode) |
| `pclb_route_home_kernel` | `E=256 / 384 (i32/i64)` | `32 / 29` | `2,048 / 2,560` | `0 / 0` | Graph-safe static home bypass (TP-EP decode) |

---

## 3. Usage & Configuration

### Requirements

- Single NVLink-connected node with **8 NVIDIA SM100-family GPUs** (e.g., `8× B200`) and vLLM built with **CUDA 12.9+**.
- `--enable-expert-parallel --enable-eplb --eplb-config '{"mode":"pclb"}'` with EP over either `TP=8` (`E=256`) or `DP=8` (`E=256` or `384`).
- Two redundant experts per EP rank (`num_redundant_experts` defaults to `2 * ep_size = 16`).
- Modular MoE kernel dispatching tokens post-routing (e.g. `deep_gemm` or `deep_gemm_mega_moe`, no sequence-parallel MoE); `cudagraph_mode` set to `FULL_DECODE_ONLY` or `NONE`.

### Launch Examples

```bash
# Recommended runtime environment for overlapping copy_stream pulls
export CUDA_DEVICE_MAX_CONNECTIONS=32
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Inkling-FP8 (TP=8, DP=1, EP=8, E=256, k=6, L=63)
VLLM_MOE_USE_DEEP_GEMM=1 vllm serve thinkingmachines/Inkling \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --enable-eplb --eplb-config '{"mode":"pclb"}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'

# Hy-4 (DP=8, TP=1, EP=8, E=256, k=8, L=77)
vllm serve tencent/Hy4-preview \
    --data-parallel-size 8 --enable-expert-parallel \
    --all2all-backend allgather_reducescatter --moe-backend deep_gemm \
    --enable-eplb --eplb-config '{"mode":"pclb"}'

# DeepSeek-V4.1-Flash (DP=8, TP=1, EP=8, E=384, k=6, L=40, first 20 MoE layers balanced)
vllm serve deepseek-ai/DeepSeek-V4.1-Flash \
    --data-parallel-size 8 --enable-expert-parallel \
    --moe-backend deep_gemm_mega_moe \
    --enable-eplb \
    --eplb-config '{"mode":"pclb","pclb":{"min_move_tokens":32,"swap_cost":48,"swap_cost_floor":24,"max_balanced_layers":20}}'
```

### Configuration Keys (`--eplb-config '{"mode":"pclb","pclb":{...}}'`)

| Key | Default (`TP` / `DP`) | Description |
| :--- | :---: | :--- |
| `min_move_tokens` | `128` | Minimum token count moved to a replica by planner (and DP router) |
| `swap_cost` | `320` / `256` | Token-equivalent weight-pull cost before $\cos^2\theta$ scaling |
| `swap_cost_floor` | `128` | Lower bound on effective migration cost |
| `forecast_decay` | `0.88` / `0.80` | Base EMA decay $\gamma$ before $\cos^6\theta$ shift damping |
| `max_balanced_layers` | `null` (all) | Balance only the first $N$ MoE layers; remaining layers route home |

Fixed per-mode constants: prefill threshold (`2048` TP / `256` DP tokens on largest DP rank), load granularity `block_m` (`128` TP tile-counted / `16` DP token-counted), whole-expert planner modeling (`true` TP / `false` DP), DP peer timeout (`200 ms`). Set `"log_balancedness": true` to log periodic PCLB counters on rank 0, or `VLLM_NVTX_SCOPES_FOR_PROFILING=1` for `pclb.*` NVTX ranges.

---

## 4. End-to-End Evaluation (`8× NVIDIA B200`, Exclusive)

### Disaggregated Prefill / Decode Benchmark Suite

All suites use unbroken public documents across 9 domains (DeepMind `PG-19`, `LongBench-v2`, `OpenR1-Math-220k`, `WildChat-1M`):
- **P-Node Prefill (33.6M input tokens each):** `PG-19` (`64K` steady books), `NaturalMix` (`32K–128K` 6-domain mix), `ProdGateway` (`2K–128K` multi-tenant hotspot drift). Metric: total wall time in seconds (**↓**).
- **D-Node Decode (`1K` gen tokens/req, `3K–4K` steps):** `PG-19 KV` (`16K` KV, `B=48`), `NaturalMix` (`8K–16K` KV, `B=64`), `ProdGateway` (`2K–24K` KV, `B=64`). Metric: median per-step latency in ms (**↓**).

| Model / Method | P: PG-19 (s) | P: NaturalMix (s) | P: ProdGateway (s) | D: PG-19 KV (ms) | D: NaturalMix (ms) | D: ProdGateway (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Inkling-FP8`** (`TP=8, EP=8, E=256, k=6, L=63`, `57.0 MB`/slot) | | | | | | |
| Static EP | `655.60` | `677.67` | `662.04` | **`32.37`** | **`37.60`** | **`36.51`** |
| EPLB (2048) | `642.96` | `675.76` | `659.55` | `34.10` | `39.95` | `39.08` |
| LPLB | `769.75` | `773.72` | `771.73` | `48.26` | `52.38` | `51.66` |
| **PCLB (Ours)** | **`616.10`** | **`645.21`** | **`635.03`** | `32.55` | `38.11` | `36.97` |
| Oracle (Round-Robin) | `610.40` | `629.56` | `622.51` | `42.44` | `42.51` | `42.48` |
| **`DeepSeek-V4.1-Flash`** (`DP=8, EP=8, E=384, k=6, L=40`, `18.8 MB`/slot) | | | | | | |
| Static EP | `59.63` | `71.66` | `128.96` | **`10.04`** | `13.11` | **`12.00`** |
| EPLB (512) | `83.60` | `75.95` | `161.16` | `11.98` | `13.46` | `14.74` |
| LPLB | `64.54` | `75.78` | `138.04` | `18.66` | `20.40` | `20.24` |
| **PCLB (Ours)** | **`56.49`** | **`69.30`** | **`126.31`** | `10.29` | **`11.48`** | `12.10` |
| Oracle (Round-Robin) | `55.19` | `74.86` | `129.96` | `9.26` | `9.63` | `9.87` |

**Summary:**
- **`Inkling-FP8`:** PCLB wins 3/3 P-Node suites (`1,896.34 s` vs Static `1,995.30 s` [`-98.96 s`], EPLB `1,978.27 s`, LPLB `2,315.20 s` [`-18.1%`]), closing **87.4%** of the Oracle gap on PG-19 and **74.5%** overall (**5.8×** EPLB's `12.8%`). On memory-bound FP8 decode, Round-Robin Oracle degrades to `42.44–42.51 ms` by breaking sparse weight locality, whereas PCLB's roofline bypass stays within `0.5%–1.4%` of Static EP while beating EPLB by `4.5%–5.4%` and LPLB by `1.37×–1.48×`.
- **`DeepSeek-V4.1-Flash`:** PCLB wins 3/3 P-Node suites (`252.10 s` vs Static `260.24 s`, LPLB `278.36 s` [`-9.4%`], EPLB `320.71 s` [`-21.4%`]), closes **70.6%** of the PG-19 Oracle gap, outperforms Static EP by **-12.4%** on NaturalMix decode (`11.48` vs `13.11 ms`), beats EPLB on 6/6, and runs `1.67×–1.81×` faster than LPLB on decode.

### Component Ablation (`Inkling-FP8`, 16M-Token P-Node Suites, Exclusive `8× B200`)

| Configuration | PG-19 (s) | NaturalMix (s) | ProdGateway (s) | Total (s ↓) | Oracle Gap Closed (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Static EP | `327.87` | `339.33` | `331.82` | `999.02` | `0.0%` |
| + Per-layer Copy-Engine Pull | `313.35` | `327.05` | `323.42` | `963.82` | `54.0%` |
| + Batched Idle-SM Pull & Iterative Greedy Planner | `307.71` | `324.18` | `320.01` | `951.91` | `72.2%` |
| + Direct Straggler-Relief Planner (Coldest Rank) | `310.20` | `323.23` | `319.12` | `952.54` | `71.3%` |
| **+ Idle-Slot Victim Priority & $\cos^2\theta$ Adaptive Cost (Full PCLB)** | **`307.91`** | **`322.79`** | **`318.61`** | **`949.32`** | **`76.2%`** |
| Oracle (Round-Robin) | `305.51` | `315.30` | `312.98` | `933.79` | `100.0%` |

---

## 5. Benchmarks & Optional CPU/NUMA Pinning

`benchmarks/pclb/` includes the reproducible multi-model serving harness (`bench_multimodel.py`, `run_vllm_table3_all.sh`, `run_vllm_arm_v2.sh`) and an optional, topology-agnostic CPU pinning library (`cpu_pinning.sh`, `run_cpu_pinning_ab.sh`).

Both pinning controls are **unset (disabled) by default** and contain no hardcoded core IDs:

- `BENCH_WORKER_CPUS`: semicolon-separated `taskset` CPU lists, one per local GPU worker in TP-rank order (requires `DP=1, TP>=2`). Automatically passes `--no-numa-bind` to vLLM so automatic GPU-local NUMA binding does not conflict with explicit pins.
- `BENCH_FRONTEND_CPUS`: CPU list for the launcher, API server, EngineCore, and benchmark client.

> **NUMA Memory Placement Note:** Check `numactl -H` before pinning. On hosts where one NUMA node's RAM is heavily consumed by tmpfs/shm, placing GPU workers on CPUs belonging to the node that holds their resident RAM avoids cross-NUMA page latency. Never launch unpinned benchmarks from a shell whose `Cpus_allowed_list` is accidentally restricted to a single NUMA node.

---

## 6. Applying the Incremental Release Bundle

The incremental release archive (`vllm-pclb-release-clean.zip`) contains:
1. `README.md` (this document).
2. `vllm-pclb-upstream.patch`: unified diff against vLLM commit `90108b0` covering all 33 modified files.
3. Full copies of all 51 modified and newly added files (`csrc/moe/pclb/*`, `vllm/distributed/eplb/pclb/*`, vLLM integration files, docs, and unit tests) preserving repository-relative paths.
4. `benchmarks/pclb/`: parameterized serving benchmarks, CPU/NUMA pinning helper, and Nsight analysis tooling.

To apply on top of a clean vLLM checkout at `90108b0`:

```bash
unzip vllm-pclb-release-clean.zip -d /tmp/vllm-pclb-release
cd /path/to/vllm && git checkout 90108b0
git apply --check /tmp/vllm-pclb-release/vllm-pclb-upstream.patch
git apply /tmp/vllm-pclb-release/vllm-pclb-upstream.patch
cp -r /tmp/vllm-pclb-release/csrc/moe/pclb csrc/moe/
cp -r /tmp/vllm-pclb-release/vllm/distributed/eplb/pclb vllm/distributed/eplb/
cp /tmp/vllm-pclb-release/docs/design/pclb.md docs/design/
cp -r /tmp/vllm-pclb-release/tests/* tests/
cp -r /tmp/vllm-pclb-release/benchmarks/pclb benchmarks/
```
