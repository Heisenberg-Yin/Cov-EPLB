<div align="center">

# vLLM-PCLB

### Predict-and-Correct Dynamic Expert-Parallel Load Balancing for MoE Serving

[![Platform](https://img.shields.io/badge/Platform-NVIDIA%20Blackwell%20(SM100)-76B900?style=flat-square&logo=nvidia)](https://developer.nvidia.com/)
[![CUDA](https://img.shields.io/badge/CUDA-12.9%2B-0071C5?style=flat-square)](https://developer.nvidia.com/cuda-toolkit)
[![Engine](https://img.shields.io/badge/Engine-vLLM%20V1-blueviolet?style=flat-square)](https://github.com/vllm-project/vllm)
[![CUDA Graphs](https://img.shields.io/badge/Decode-Full%20CUDA%20Graph%20Safe-brightgreen?style=flat-square)](#33-decode-step-roofline-aware-whole-expert-rebalancing)

**Zero host sync · Zero NCCL on the hot path · `STACK: 0 / LOCAL: 0` SM100 kernels · 100% Full CUDA Graph Decode**

</div>

---

**PCLB** (`--enable-eplb --eplb-config '{"mode":"pclb"}'`) is an online Expert-Parallel (EP) load balancer for Mixture-of-Experts (MoE) inference in vLLM.

In EP serving, every MoE layer runs at the speed of its most loaded GPU. **Periodic EPLB** rearranges experts every few hundred to few thousand steps from coarse historical averages—too slow to track per-batch domain shifts and prone to heavy migration stalls—while **static replication** wastes memory and breaks sparse weight locality on low-batch decode.

PCLB reserves just **two dynamic replica slots per EP rank** (`LP = E / R + 2`) and separates *where replicas live* (**Predict**) from *how tokens are routed* (**Correct**), with a dedicated **Roofline-aware whole-expert path** for sustained low-batch decode.

| Workload (`8× B200`, Exclusive) | Headline Result |
| :--- | :--- |
| **Prefill (`Inkling-FP8`, 32M × 3)** | **-99.0 s** vs Static EP (`1,896.3 s` vs `1,995.3 s`), closing **87.4%** of the PG-19 Oracle gap (**5.8×** more than EPLB) and **-18.1%** vs LPLB |
| **Prefill (`DeepSeek-V4.1-Flash`, 32M × 3)** | Wins **3/3** suites (`252.1 s` vs Static `260.2 s`, LPLB `278.4 s`, EPLB `320.7 s`), outperforming Round-Robin Oracle on `NaturalMix` & `ProdGateway` |
| **Decode (`Inkling-FP8`, `Hy-4`, `DS-V4.1`)** | Beats Static EP & old PCLB across all 3 models—including **-7.16 s** (`31.73 ms` D1) on `Inkling-FP8` where Round-Robin Oracle regresses **+31%** (`42.48 ms`) |

---

## 1. Why PCLB?

| Dimension | Static EP | Periodic EPLB | LPLB | **PCLB (Ours)** |
| :--- | :---: | :---: | :---: | :---: |
| **Adaptation latency** | Never | 256–2,048 steps | Per-step (linear solver) | **1 step** (Prefill) / **32–64 steps** (Decode) |
| **Hot-path synchronization** | None | All-to-all weight shuffle | Host / solver overhead | **Pure GPU, 0 host sync, 0 NCCL** |
| **Forecast-error sensitivity** | N/A | High (stale placement) | N/A | **Bounded** (live exact-batch *Correct*) |
| **Low-batch Decode Roofline** | Optimal locality | Degrades (+5%–23%) | Heavy regression (+40%–69%) | **Whole-expert Roofline + Full CUDA Graph** |
| **Extra weight memory** | `0` | Configurable | Extra LP slots | **Fixed `2` slots/rank** (`+4%–6%` MoE weights) |

---

## 2. Architecture Overview

```mermaid
flowchart LR
    subgraph P["Prefill Step (Every Step)"]
        direction LR
        P1["Layer l Router (Correct)<br/>Exact histogram water-fill<br/>TP: local Weyl · DP: NVLink board"] --> P2["MoE Grouped GEMM<br/>(DeepGEMM / MegaMoE)"]
        P2 --> P3["Post-Last-Layer (copy_stream)<br/>Predict: O(1) straggler planner<br/>+ batched idle-SM NVLink pull"]
        P3 -. "Wait at Layer 0<br/>of next step" .-> P1
    end

    subgraph D["Decode Step (FULL_DECODE_ONLY CUDA Graph)"]
        direction LR
        D1["Inside CUDA Graph<br/>TP: 1-CTA local dynamic Roofline<br/>DP: 1.5us LUT + home-slot count"] --> D2["MoE Decode<br/>(Whole-expert, 0 weight dup)"]
        D2 --> D3["Every K Steps (Between Replays)<br/>pclb_plan_and_pull_decode<br/>Poisson Roofline cost + in-place update"]
        D3 -. "Zero graph<br/>recapture" .-> D1
    end
```

---

## 3. Technical Deep Dive

### 3.1 Physical Slot Layout & Zero-Copy Symmetric Memory

With $R$ EP ranks ($R = 8$) and $E$ logical routed experts ($E_H = E / R$ home experts per rank), each rank owns $L_P = E_H + 2$ physical slots ($P = R \cdot L_P$ total):

- **Home slot** of logical expert $e$: $\lfloor e / E_H \rfloor \cdot L_P + (e \bmod E_H)$ — **immutable** after startup (periodic rearrangement is disabled).
- **Replica slot** $q = 2r + k$ ($k \in \{0, 1\}$): $r \cdot L_P + E_H + k$.

A replica slot holding an expert homed on its own rank is treated as **idle** (no router targets it). At startup, every rank initializes its two replica slots with copies of its own first two home experts, so PCLB loads strictly local weights from checkpoints and starts behaviorally identical to Static EP.

During initialization, `migrate_expert_weights` (`vllm/distributed/eplb/pclb/peer_memory.py`) migrates each MoE layer's expert weight tensors **in place** into one symmetric NVLink-mapped allocation per layer, re-pointing all model tensor aliases via `Tensor.set_` and freeing the old storage layer by layer (**zero extra peak HBM overhead**).

---

### 3.2 Prefill Path: Live Exact-Batch *Correct* + End-of-Step *Predict*

A forward pass is classified as a balanced prefill step when the stream is not capturing a CUDA Graph, not replaying a full graph, and the DP-synchronized maximum token count across ranks meets the threshold (`2048` for TP-EP, `256` for DP-EP).

#### Step 1 — Per-Layer Live *Correct* (Before Each Balanced MoE Layer)
Instead of blindly trusting the previous step's forecast to decide token routing, PCLB reads the **actual** `topk_ids` histogram of the current layer and splits each replicated expert's tokens between its home slot and replica slot:

- **Tensor-Parallel EP (`pclb_route_tp`):** Every rank sees the identical token batch. A multi-CTA cooperative kernel counts the exact layer histogram in shared memory, water-fills the $\le 2R$ active replicas over `block_m`-tiled GEMM loads (`block_m = 128`), and dispatches tokens deterministically via a Weyl hash—producing **bit-identical routing across all 8 ranks with zero cross-rank communication**.
- **Data-Parallel EP (`pclb_route_dp`):** Each rank publishes its local histogram onto its NVLink symmetric board, gathers all 8 peers' histograms and epoch-tagged replica directories, water-fills global loads, and assigns each rank an **exact prefix-conserved local quota**:
  $$m_r(e) = \left\lfloor \frac{p_r^{\text{after}}(e) \cdot M(e)}{H(e)} \right\rfloor - \left\lfloor \frac{p_r^{\text{before}}(e) \cdot M(e)}{H(e)} \right\rfloor$$
  where $p_r^{\text{before}}, p_r^{\text{after}}$ are the exclusive/inclusive prefix sums of expert $e$'s tokens across ranks $0 \dots r$, guaranteeing $\sum_r m_r(e) = M(e)$ with zero rounding drift.

#### Step 2 — End-of-Step Batched *Predict* + Idle-SM Pull (Side `copy_stream`)
Immediately after the last MoE layer enqueues its experts, `pclb_plan_and_pull` launches on `copy_stream` (ordered by a CUDA event so weights are never overwritten while in use):

1. **Cosine-Gated Shift-Adaptive EMA:** One CTA per balanced layer computes the cosine similarity $\cos\theta$ between the previous forecast and the current step's exact histogram, updating:
   $$\text{ema}_t = \gamma \cos^6\theta \cdot \text{ema}_{t-1} + h_t$$
   Steady workloads keep smooth history ($\cos^6\theta \approx 1$), while sudden domain/request switches collapse $\cos^6\theta \to 0$ for immediate 1-step adaptation.
2. **$O(1)$ Idle-Slot-Aware Direct Straggler Relief:** Starting from the live resident directory (`cur_all`), the planner performs up to $M_{\text{sw}} = 4$ incremental relief steps (capped at fanout $F_{\max} = 2$ per owner rank). Each step selects the most loaded rank $r_{\max}$ and chooses the lowest-cost eviction slot $q^*$ globally via the **idle-slot-aware victim score** $L_{\text{rank}(q)} + 2 f_q$ (strongly preferring unused slots on cold ranks). Only the cumulative prefix $k^* \in \{0, \dots, M_{\text{sw}}\}$ maximizing net peak-load reduction after the **stability-adaptive migration cost**
   $$c(\cos\theta) = \max\left(c_{\text{floor}}, \; c_{\text{swap}} \cdot \cos^2\theta\right)$$
   is committed.
3. **Batched Vectorized SM Weight Pull:** `pclb_pull_replica_weights_kernel` pulls all newly placed experts across all layers in a single kernel launch over NVLink peer pointers using streaming `int4` loads/stores (`ld/st.global.cs.v4.u32`). Total pull time is **`0.44–0.88 ms`** (`DS-V4.1` / `Inkling-FP8`) and **`0.96–2.14 ms`** (`Hy-4`), completely hidden inside vLLM's inter-step scheduling gap before Layer 0 of the next step waits on the completion event.

---

### 3.3 Decode Path: Roofline-Aware Whole-Expert Rebalancing

Sustained decode runs at small per-rank batch sizes (`B_global = 48–64`, i.e., `6–8` tokens/rank on DP=8) inside **Full CUDA Graphs** (`FULL_DECODE_ONLY`). Applying Prefill-style fractional splitting here *hurts* latency: splitting a warm expert across two GPUs forces **both** GPUs to stream the full `18.8–57.0 MB` expert weights from HBM, amplifying memory bandwidth (the exact reason Round-Robin Oracle regresses by **+31%** on `Inkling-FP8`).

When `decode_rebalance_interval > 0` (off by default; backward-compatible), PCLB activates a three-part decode engine:

1. **Whole-Expert Conservation + Poisson-Exact Roofline Cost:**
   Every relocated expert routes **100%** of its tokens to its replica slot—strictly conserving total active experts (zero HBM weight duplication, zero hash variance). Over a $K$-step decode window, an expert receiving $g_e$ tokens is scored by its expected token compute plus HBM weight-read cost:
   $$\text{cost}_K(e) = g_e + K \cdot w_{\text{act}} \cdot \left(1 - e^{-g_e / K}\right)$$
   where $1 - e^{-g_e / K}$ is the exact Poisson probability that expert $e$ is active in a step and $w_{\text{act}}$ (`decode_active_weight`) captures the model's weight-size Roofline regime:
   - **Token-bound FP4 (`18.8 MB/slot`, `DeepSeek-V4.1-Flash`):** $w_{\text{act}} = 0$
   - **Hybrid FP8 (`36.3 MB/slot`, `Hy-4`):** $w_{\text{act}} = 25\text{–}35$
   - **Weight-BW-bound FP8 (`57.0 MB/slot`, `Inkling-FP8`):** $w_{\text{act}} = 80\text{–}100$

2. **Topology-Split CUDA-Graph-Safe Routing:**
   - **TP=8 (`pclb_route_tp_decode`):** Every TP rank sees the full global batch locally. A **1-CTA local kernel** (`REG: 32, STACK: 0`, `4.17 µs/layer`, **zero NVLink sync**) counts the exact active experts of *the current step* in shared memory and runs greedy whole-expert straggler relief minimizing $\max_r(\text{tok}_r + w_{\text{act}} \cdot \text{act}_r)$ directly over `cur_all[layer]`.
   - **DP=8 (`pclb_route_home_count`):** Real 8× B200 measurements showed per-layer NVLink barriers cost `+0.80 ms/step` (`~20 µs/layer`), exceeding dynamic per-step gains on `10 ms` decode. DP decode therefore keeps **zero per-step NVLink synchronization**, using a `1.54–1.59 µs/layer` LUT kernel (`decode_lut[layer][e]`) that maps physical slots and accumulates counts into `cnt_row`.

3. **Graph-Boundary Replan & `P→D` Domain-Shift Guard:**
   - Every $K$ decode steps, `_begin_decode()` runs `pclb_plan_and_pull_decode` on `main_stream` *between* graph replays (all MoE layers, `max_swaps = 8`, `max_fanout = 4`, zero host sync) and updates `cur_all` / `decode_lut` **in place**, so captured CUDA Graphs require zero recapture.
   - On `Prefill → Decode` transitions, a pure-device eviction check preserves surviving decode replicas across isolated arriving-request prefills, while snapping a layer to the new prefill split whenever prefill evicted $\ge 2$ of its decode replicas (handling sudden domain shifts cleanly without host sync).

---

### 3.4 SM100 Kernel Footprint & Safety Summary

All kernels compile with **`STACK: 0`**, **`LOCAL: 0`**, and PyTorch's stable C++ ABI (`csrc/moe/pclb/`):

| Kernel | Role | Topology | CUDA-Graph Safe | SM100 Resource / Latency |
| :--- | :--- | :---: | :---: | :--- |
| `pclb_plan_replicas_kernel` | Batched EMA + $O(1)$ straggler planner + Roofline decode cost | TP & DP | Boundary only | `REG: 116–126`, `STACK: 0` |
| `pclb_pull_replica_weights_kernel` | Batched streaming `int4` NVLink SM weight pull | TP & DP | Boundary only | `0.44–2.14 ms` all layers (hidden) |
| `pclb_route_tp_kernel` | Prefill live exact-batch M-tile water-fill + Weyl dispatch | TP=8 | Prefill eager | Zero comm, bit-identical across ranks |
| `pclb_assign_dp_quotas` + `route_exact` | Prefill NVLink board exchange + exact prefix-conserved quotas | DP=8 | Prefill eager | 200 ms peer-timeout safe fallback |
| `pclb_route_tp_decode_kernel` | Decode 1-CTA local per-step dynamic whole-expert Roofline router | TP=8 | **Yes** | `REG: 32`, `STACK: 0`, **`4.17 µs/L`** |
| `pclb_route_home_count_kernel` | Decode vectorized LUT lookup + home-slot histogram accumulation | DP & TP | **Yes** | `STACK: 0`, **`1.54–1.59 µs/L`** |
| `pclb_route_split_kernel` | Decode rank-decorrelated Weyl split router (default fallback) | DP=8 | **Yes** | `STACK: 0`, `1.69–2.10 µs/L` |

---

## 4. End-to-End Evaluation (`8× NVIDIA B200`, Exclusive)

### 4.1 Disaggregated 6-Workload Serving Benchmark (90/90 Verified)

Evaluated on unbroken public documents across 9 domains (`PG-19`, `LongBench-v2`, `OpenR1-Math-220k`, `WildChat-1M`):
- **P-Node Batched Prefill (`33.6M` input tokens each):** `PG-19` (`64K`), `NaturalMix` (`32K–128K`), `ProdGateway` (`2K–128K` multi-tenant drift). Metric: **total wall time in seconds (↓)**.
- **D-Node Sustained Decode (`1K` gen tokens/req, `3K–4K` steps):** `PG-19 KV` (`B=48, 16K KV`), `NaturalMix` (`B=64, 8K–16K KV`), `ProdGateway` (`B=64, 2K–24K KV`). Metric: **median per-step latency in ms (↓)**.

| Model / Method | P: PG-19 (s ↓) | P: NaturalMix (s ↓) | P: ProdGateway (s ↓) | D: PG-19 KV (ms ↓) | D: NaturalMix (ms ↓) | D: ProdGateway (ms ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Inkling-FP8`** · `TP=8, EP=8, E=256, k=6, L=63` (`57.0 MB`/slot) | | | | | | |
| Static EP | `655.60` | `677.67` | `662.04` | `32.37` | `37.60` | **`36.51`** |
| EPLB (2048) | `642.96` | `675.76` | `659.55` | `34.10` | `39.95` | `39.08` |
| LPLB | `769.75` | `773.72` | `771.73` | `48.26` | `52.38` | `51.66` |
| **PCLB (Default)** | **`616.10`** | **`645.21`** | **`635.03`** | `32.55` | `38.11` | `36.97` |
| **PCLB + Decode Opt** (`w_act=100`, 1-CTA TP dyn) | — | — | — | **`31.73`** | **`37.51`** | `36.60` *(faster wall)* |
| *Oracle (Round-Robin)* | *`610.40`* | *`629.56`* | *`622.51`* | *`42.44`* | *`42.51`* | *`42.48`* |
| **`Hy-4`** · `DP=8, EP=8, E=256, k=8, L=77` (`36.3 MB`/slot) | | | | | | |
| Static EP | `650.49` | **`692.99`** | `728.34` | **`55.81`** | `58.91` | `61.76` |
| EPLB (256) | `644.33` | `713.92` | `735.30` | `58.87` | `62.34` | `64.49` |
| LPLB | `656.46` | `720.42` | `743.15` | `73.23` | `75.55` | `80.04` |
| **PCLB (Default)** | **`630.52`** | `711.06` | **`727.93`** | `56.73` | `59.30` | `61.10` |
| **PCLB + Decode Opt** (`w_act=25, K=32`) | — | — | — | `56.45` | **`58.72`** | **`61.05`** |
| *Oracle (Round-Robin)* | *`624.50`* | *`686.26`* | *`722.98`* | *`50.63`* | *`53.07`* | *`54.19`* |
| **`DeepSeek-V4.1-Flash`** · `DP=8, EP=8, E=384, k=6, L=40` (`18.8 MB`/slot) | | | | | | |
| Static EP | `59.63` | `71.66` | `128.96` | **`10.04`** | `13.11` | `12.00` |
| EPLB (512) | `83.60` | `75.95` | `161.16` | `11.98` | `13.46` | `14.74` |
| LPLB | `64.54` | `75.78` | `138.04` | `18.66` | `20.40` | `20.24` |
| **PCLB (Default)** | **`56.49`** | **`69.30`** | **`126.31`** | `10.29` | **`11.48`** | `12.10` |
| **PCLB + Decode Opt** (`w_act=0, K=32, whole`) | `56.75` *(full-6)* | `61.10` *(full-6)* | `85.20` *(full-6)* | `10.21` | `11.55` *(full-6: `11.50`)* | **`11.92`** |
| *Oracle (Round-Robin)* | *`55.19`* | *`74.86`* | *`129.96`* | *`9.26`* | *`9.63`* | *`9.87`* |

> **Decode wall-time highlights:** On `Inkling-FP8`, PCLB + Decode Opt achieves **`377.24 s`** summed decode wall time vs Old PCLB `384.40 s` (**`-7.16 s`**) and Static EP `380.06 s` (**`-2.82 s`**, winning all 3 suites). On `DeepSeek-V4.1-Flash`, summed decode wall drops to **`123.29 s`** vs Static EP `129.35 s` (**`-6.06 s` / `-4.7%`**). On `Hy-4`, Roofline `w_act=25` beats Old PCLB `3/3` and Static EP on `D2/D3`, while `w_act=35` with `decode_lut` reaches `56.36 / 58.51 ms` on `D1/D2`.

### 4.2 Prefill Component Ablation (`Inkling-FP8`, 16M-Token Suites, Exclusive `8× B200`)

| Configuration | PG-19 (s) | NaturalMix (s) | ProdGateway (s) | Total (s ↓) | Oracle Gap Closed (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Static EP | `327.87` | `339.33` | `331.82` | `999.02` | `0.0%` |
| + Per-layer Copy-Engine Pull | `313.35` | `327.05` | `323.42` | `963.82` | `54.0%` |
| + Batched Idle-SM Pull & Iterative Greedy Planner | `307.71` | `324.18` | `320.01` | `951.91` | `72.2%` |
| + Direct Straggler-Relief Planner (Coldest Rank) | `310.20` | `323.23` | `319.12` | `952.54` | `71.3%` |
| **+ Idle-Slot Victim & $\cos^2\theta$ Adaptive Cost (Full PCLB)** | **`307.91`** | **`322.79`** | **`318.61`** | **`949.32`** | **`76.2%`** |
| *Oracle (Round-Robin)* | *`305.51`* | *`315.30`* | *`312.98`* | *`933.79`* | *`100.0%`* |

---

## 5. Quick Start & Configuration

### Serving Examples

```bash
# 1. Inkling-FP8 (TP=8, EP=8) — Prefill + 1-CTA Local Dynamic Roofline Decode
vllm serve <Inkling-FP8-path> \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --enable-eplb --eplb-config '{
    "mode": "pclb",
    "pclb": {
      "decode_rebalance_interval": 64,
      "decode_active_weight": 100.0,
      "decode_forecast_decay": 0.65,
      "decode_swap_cost": 4096,
      "decode_min_move_tokens": 4
    }
  }'

# 2. Hy-4 (DP=8, EP=8) — Prefill + Whole-Expert Roofline Decode
vllm serve <Hy-4-path> \
  --data-parallel-size 8 --enable-expert-parallel \
  --moe-backend deep_gemm --all2all-backend allgather_reducescatter \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --enable-eplb --eplb-config '{
    "mode": "pclb",
    "pclb": {
      "decode_rebalance_interval": 32,
      "decode_active_weight": 25.0,
      "decode_forecast_decay": 0.35,
      "decode_swap_cost": 128,
      "decode_min_move_tokens": 4
    }
  }'

# 3. DeepSeek-V4.1-Flash (DP=8, EP=8, DeepGemmMegaMoE) — Prefill (20L) + Decode (40L)
vllm serve <DeepSeek-V4.1-Flash-path> \
  --data-parallel-size 8 --enable-expert-parallel \
  --moe-backend deep_gemm_mega_moe --all2all-backend allgather_reducescatter \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --enable-eplb --eplb-config '{
    "mode": "pclb",
    "pclb": {
      "min_move_tokens": 32, "swap_cost": 48, "swap_cost_floor": 24,
      "max_balanced_layers": 20,
      "decode_rebalance_interval": 32,
      "decode_max_balanced_layers": 40,
      "decode_active_weight": 0.0,
      "decode_forecast_decay": 0.20,
      "decode_swap_cost": 16,
      "decode_min_move_tokens": 4
    }
  }'
```

> Pass `--eplb-config '{"mode":"pclb"}'` alone to run Prefill-only PCLB with decode rebalancing disabled (`decode_rebalance_interval = 0`).

### Configuration Reference (`EPLBConfig.pclb`)

| Key | Default (`TP` / `DP`) | Purpose |
| :--- | :---: | :--- |
| `min_move_tokens` | `128` | Smallest token move on prefill steps |
| `swap_cost` | `320` / `256` | Base token-equivalent pull cost before $\cos^2\theta$ scaling |
| `swap_cost_floor` | `128` | Lower bound on effective migration cost |
| `forecast_decay` | `0.88` / `0.80` | Base EMA decay $\gamma$ before $\cos^6\theta$ shift damping |
| `max_balanced_layers` | `null` (all) | Number of leading MoE layers balanced on prefill |
| `decode_rebalance_interval` | `0` (off) | Re-plan decode replicas every $K$ decode steps between CUDA graph replays |
| `decode_max_balanced_layers` | `null` (all) | Number of leading MoE layers balanced during decode |
| `decode_active_weight` | `0.0` | Roofline HBM read weight $w_{\text{act}}$ per active expert (`0` FP4, `25` 36MB FP8, `100` 57MB FP8) |
| `decode_forecast_decay` | `0.35` | Cross-window EMA decay across decode replans |
| `decode_swap_cost` | `null` (auto) | Migration cost per decode swap (auto-scales with $K$ and $w_{\text{act}}$) |
| `decode_min_move_tokens` | `null` (`K`) | Minimum accumulated tokens moved in a decode window |

Set `"log_balancedness": true` for rank-0 counter logging (`plans / kept / copies / skipped`) and `VLLM_NVTX_SCOPES_FOR_PROFILING=1` for `pclb.*` NVTX scopes.

---

## 6. Codebase Layout & Verification

```text
csrc/moe/pclb/
├── common.cuh                 # Shared SM100 atomics, warp reductions, PDL helpers
├── planner.cuh / planner.cu   # End-of-step & decode batched planner + SM pull kernel
├── router_tp.cuh / .cu        # pclb_route_tp, pclb_route_home[_count], pclb_route_tp_decode
└── router_dp.cuh / .cu        # pclb_route_dp (prefix quotas) & pclb_route_split

vllm/distributed/eplb/pclb/
├── layout.py                  # Physical slot topology & symmetric board layout
├── peer_memory.py             # In-place symmetric NVLink weight migration (Tensor.set_)
├── settings.py                # Per-topology setting resolution
├── ops.py                     # torch.ops._moe_C wrappers
└── runtime.py                 # PclbRuntime & PclbLayer step/graph lifecycle

docs/design/pclb.md            # Detailed design & stream/race invariants
tests/kernels/moe/test_pclb_ops.py
tests/distributed/test_eplb_pclb.py
tests/distributed/test_eplb_utils.py
```

### Requirements & Tests
- **Requirements:** Single-node `EP = 8`, `E ∈ {256, 384}`, fully connected NVLink peer access (`SM100`, CUDA 12.9+), `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`.
- **Unit & Op Tests:**
  ```bash
  pytest tests/kernels/moe/test_pclb_ops.py \
         tests/distributed/test_eplb_pclb.py \
         tests/distributed/test_eplb_utils.py
  ```
