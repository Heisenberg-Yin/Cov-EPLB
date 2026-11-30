# vLLM-PCLB: Predict and Correct — Lightweight Dynamic MoE Load Balancing

This repository extends vLLM with **PCLB** (dynamic MoE expert load balancing), **LPLB**, **Round-Robin Oracle**, **Inkling-FP8 / Hy-4 EPLB integration**, and an upstream **0-MiB `APIServer` CUDA context leak fix**, together with reproducible PD-disaggregated benchmark suites and harness scripts.

- **Production Default (`v6.6-D3e`, `VLLM_PCLB_MID_LA=0`)**: Verified end-to-end serving gains on `8× NVIDIA B200`.
- **Experimental (`v6.9 / v6.9.2`, `VLLM_PCLB_MID_LA=1`)**: Mid-chunk hidden-state lookahead targeting the remaining ~25% domain-shift Oracle gap (still under critical-path optimization; not yet outperforming `v6.6-D3e` end-to-end).

---

## 1. Benchmark Dataset

All evaluation workloads use **100% real unbroken open-source documents** (zero synthetic filler) from 4 public HuggingFace corpora, pre-tokenized into contiguous `uint32` little-endian streams (`.u32le`) and indexed by a deterministic JSON manifest:

| Corpus | HuggingFace Source | Domain Coverage |
| :--- | :--- | :--- |
| **PG-19** | `emozilla/pg19` | Long Project Gutenberg books |
| **LongBench-v2** | `THUDM/LongBench-v2` | 6 long-context domains (Code Repo, QA, Academic, Dialogue, etc.) |
| **OpenR1-Math-220k** | `open-r1/OpenR1-Math-220k` | Olympiad math + CoT reasoning |
| **WildChat-1M** | `allenai/WildChat-1M` | Multi-turn production user conversations |

### How to Build

```bash
# 1. Download raw parquet/json files from the 4 public HuggingFace corpora into:
#    /var/tmp/ziqi_pd_datasets/raw/  (pg19, openr1_math, wildchat) + longbench_v2.json
# 2. Build tokenized streams & deterministic manifests:
python3 benchmarks/pclb/build_pd_large.py          # manifest_pd_large.json
# For the symmetric 6-workload v3 manifest (manifest_pd_v3_all6.json):
#   C1/C2/C3 prefill (16M & 32M) + D1/D2/D3 decode (3k–4k steps)
```

> **Cross-Model Tokenizer Alignment (`tok_cache`)**: `benchmarks/pclb/bench_multimodel.py` decodes the base stream back to real text once per model (`Inkling-FP8`, `Hy-4`, `DeepSeek-V4.1-Flash`), re-tokenizes with the target HuggingFace tokenizer to exact target lengths, and caches integer token IDs under `BENCH_TOK_CACHE_ROOT/<model_tag>/` so timed runs incur zero tokenizer overhead.

### Symmetric 6-Workload PD Suite (`manifest_pd_v3_all6.json`)

| Suite | Role | Reqs | Input Len | Total Input / Steps | Corpora |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `C1_PG19_Long64K_32M` | P-Node Steady | 512 | `64K` | `33.6M` tok (`1` gen) | PG-19 (512 books) |
| `C2_LongBench_NaturalMix_32M` | P-Node Natural Mix | 328 | `32K–128K` | `33.6M` tok (`1` gen) | LongBench-v2 (6 dom) + PG-19 |
| `C3_ProdGateway_Shift_32M` | P-Node Multi-Tenant | 1,582 | `2K–128K` | `33.6M` tok (`1` gen) | All 4 corpora / 9 domains |
| `D1_PG19_LongKV_B48_3k` | D-Node Long-KV (`B=48`) | 144 | `16K` | `3,000` decode steps | Disjoint PG-19 (3 waves) |
| `D2_LongBench_NaturalMix_B64_3k` | D-Node Natural Mix (`B=64`) | 192 | `8K–16K` | `3,000` decode steps | LongBench-v2 + PG-19 (3 waves) |
| `D3_ProdGateway_Shift_B64_4k` | D-Node Multi-Tenant (`B=64`) | 256 | `2K–24K` | `4,000` decode steps | All 4 corpora / 9 domains (4 waves) |

*(16M prefill variants `C1/C2/C3_*_16M` in `manifest_pd_natural_v3.json` halve request count for fast ablations.)*

---

## 2. Experimental Setup

- **Hardware**: Exclusive **8× NVIDIA B200** (`183 GB HBM3e`, NVLink 5).
- **Redundancy Budget**: `EP=8`, `num_redundant_experts = 16` (`2` redundant slots/rank) shared identically across `EPLB`, `LPLB`, and `PCLB`.

### Models & Parallelism

| Model | `TP / DP / EP` | $E$ | $k$ | $L$ | MoE Backend | Slot Size | `max_model_len` | `max_num_seqs` |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **`Inkling-FP8`** | `8 / 1 / 8` | 256 | 6 | 63 | DeepGEMM (FP8) | `57.0 MB` | `135168` | `128` |
| **`DeepSeek-V4.1-Flash`** | `1 / 8 / 8` | 384 | 6 | 40 | DeepGemmMegaMoE (FP4) | `18.8 MB` | `262144` | `256` |
| **`Hy-4`** | `1 / 8 / 8` | 256 | 8 | 77 | DeepGEMM (FP8) | `36.3 MB` | `135168` | `128` |

### Common vLLM Flags & Baselines

All models and baselines share:
```bash
--trust-remote-code --enable-expert-parallel --no-enable-prefix-caching \
--max-num-batched-tokens 8192 --all2all-backend allgather_reducescatter \
--disable-custom-all-reduce --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

- **`Static EP`**: Standard `--enable-expert-parallel` (no dynamic placement).
- **`EPLB`**: Async EPLB (`use_async=true, log_balancedness=false`), sweeping `step_interval ∈ {256, 512, 1024, 2048, 4096}` and reporting the best interval.
- **`LPLB`**: Linear-programming online load balancer (`VLLM_LPLB=1`, `num_redundant_experts=16`).
- **`PCLB` (Ours)**: Same 16-slot allocation with `VLLM_PCLB=1` (stable default: `v6.6-D3e`).
- **`Oracle (RR)`**: `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=round_robin` (perfect synthetic balance lower bound).

### Patch & Run Commands

```bash
# Apply latest patch on origin/main (3e72bc7):
git apply vllm-pclb-latest.patch

# Full Table 1 benchmark (3 models × 5 baselines × 6 suites):
bash benchmarks/pclb/run_vllm_table3_all.sh

# Same-window paired v6.9.2 mid-chunk evaluation (Inkling-FP8 16M C1/C2/C3):
bash benchmarks/pclb/run_v692_paired.sh
```

---

## 3. Method

### 3.1 Verified Stable Gains (`PCLB v6.6-D3e`, Production Default)

All components below are enabled by default (`VLLM_PCLB_MID_LA=0`), compile with **`STACK:0 LOCAL:0`** across all Blackwell `sm_100a` kernels, and deliver reproducible end-to-end speedups:

1. **Idle-Slot-Aware $O(1)$ Direct Straggler Relief (`pclb_exact_async.cuh`)**:
   - Replaces expensive from-scratch greedy placement + steepest-descent pruning with a bounded ($M_{\text{sw}} \le 4$) incremental direct straggler-relief planner over the resident replica table.
   - Scores victim slots via idle-slot-aware cost ($L_{\text{rank}(q)} + 2 f_q$), caps per-owner NVLink fanout ($F_{\max}=2$), uses $\cos^2$-adaptive migration cost ($c(\cos) = \max(128, 256\cos^2)$), and commits the best cumulative prefix.
2. **Inter-Chunk Batched CUDA VMM Idle-SM Pull (`pclb_exact_async_pull_batch_kernel`)**:
   - Runs a single batched plan (`grid = L_act`) + vectorized streaming SM pull (`ld/st.global.cs.v4.u32`) on an auxiliary stream right after the final MoE layer.
   - Finishes all layers in **`0.44–0.59 ms`** (`DS-V4.1`), **`0.72–0.88 ms`** (`Inkling-FP8`), and **`0.96–2.14 ms`** (`Hy-4`), hidden **10×–32×** inside vLLM's inter-step scheduling gap with zero extra HBM weight memory via CUDA VMM peer mapping.
3. **Live Exact-Batch Centered-Slack Weyl Routing & Roofline Decode Bypass (`pclb_late_route_single_v5.cuh`, `pclb_late_dp_v4.cuh`)**:
   - Solves exact M-tile-aware water-filling quotas from each layer's ground-truth `topk_ids` in shared memory and dispatches tokens lock-free via a centered-slack Weyl sequence.
   - Bypasses replication below the compute-bound roofline threshold (`VLLM_PCLB_ROOF_STATIC_BYPASS=1`) to preserve sparse HBM weight locality during decode.
4. **System Hygiene Fixes**:
   - `APIServer` 0-MiB GPU-0 CUDA context leak fix (`vllm/platforms/cuda.py`, `vllm/utils/deep_gemm.py`).
   - `unseen_tok` tail guard fix eliminating 100% of `C3` tail 30 s CE watchdog timeouts (`7/8 → 0`).

### 3.2 Currently Under Optimization (`v6.9` → `v6.9.2` + `E/F`, Experimental `MID_LA=1`)

To recover the **remaining ~25% Oracle gap** on abrupt domain-shift chunks (`C2/C3`), we built a scheduler-gated **Mid-Chunk Cross-Layer Top-$2k$ Calibrated Lookahead** (`pclb_mid_la.cuh`, `pclb_ce_pull.py`):

- **Sub-component gains already verified**:
  - Online prequential Top-$2k$ calibration lifts prediction accuracy from `raw_cos = 0.81–0.83` → **`cal_cos = 0.905`**.
  - Zero-SM Copy-Engine DMA beats low-SM pull by `-3.74 s` on `C2`.
  - When swaps actually execute (`gate=1`), mid-chunk migration already saves **`~1.54 ms`** of MoE tail latency (OLS `-0.0295 ms/copy`; on `C2`, `gate=1` beats `gate=0` by **`-3.28 ms/step`**).
- **Why E2E over `v6.6-D3e` is NOT realized yet** (proven by 6,150-step GPU-event probe + 8-GPU `nsys` trace):
  1. **#1 Host CPU launch-bound tax (`+3.1 ~ +4.0 ms / triggered step`, even when `gate == 0`!)**: Short-KV chunks (`8K–40K`) on `Inkling-FP8` are host-CPU-launch-bound (`~148 ms` floor). `v6.9`'s 59× `cuStreamWaitValue32` + 59× `submit_fast` + 8 CE worker threads making 472 `cuStreamWriteValue32` `CUcontext`-locked calls/step completely ate the MoE gain (especially since `81%` of `C1` and `41%` of `C3` triggers are `gate==0`).
  2. **#2 GPU contention (`+0.82 ms / gate=1 step` + `0.40 ms` wait)**: `LA_o1` (`grid=6, reg=120, 495 µs`) causes a 148-SM wave spill on QKV GEMM (`+0.31 ms`), and CE P2P DMA collides with Post-Attn NVLink all-reduce (`+0.40 ms`).
- **Active roadmap**:
  - **`v6.9.2` (implemented, 18/18 GPU-0 unit tests PASS, running 8× B200 paired eval)**: **(C)** lock-free commit-if-landed router (`0` `cuStreamWaitValue32` waits), **(A)** GPU-direct landed flags + 1 CE range job/ckpt (59→10 submits), **(D)** async calibration stream, and **(B)** `MID_LOCAL=0` vs `1` ablation.
  - **Next (`E + F`)**: **(E)** single `submit_step` per step (`0` driver calls on `gate==0`) + `gather_x` fusion to cut `gate==0` CPU tax to `<0.3 ms`; **(F)** phase-align CE DMA into the NVLink-idle MoE compute window + 6-CTA zero-barrier **B′**.
  - *Rejected direction*: Pure router-only transition prediction (without hidden-state GEMM) failed on real `Inkling` domain switches (`cos = 0.26–0.28`, online-adapted `0.71` vs GEMM `0.94`).

---

## 4. Results

### 4.1 Verified Stable E2E Serving (`PCLB v6.6-D3e`, `8× NVIDIA B200`, `manifest_pd_v3_all6.json`)

Prefill reports total wall time in seconds (**↓**); Decode reports median per-step latency in ms (**↓**). Best non-oracle in **bold**.

| Model / Method | PG-19 32M (s) | NaturalMix 32M (s) | ProdGateway 32M (s) | PG-19 KV (ms) | NaturalMix (ms) | ProdGateway (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Inkling-FP8`** (`TP=8, DP=1, EP=8`) | | | | | | |
| Static EP | `655.60` | `677.67` | `662.04` | **`32.37`** | **`37.60`** | **`36.51`** |
| EPLB (2048) | `642.96` | `675.76` | `659.55` | `34.10` | `39.95` | `39.08` |
| LPLB | `769.75` | `773.72` | `771.73` | `48.26` | `52.38` | `51.66` |
| **`PCLB v6.6-D3e` (Ours)** | **`616.10`** | **`645.21`** | **`635.03`** | `32.55` | `38.11` | `36.97` |
| Oracle (Round-Robin) | `610.40` | `629.56` | `622.51` | `42.44` | `42.51` | `42.48` |
| **`DeepSeek-V4.1-Flash`** (`DP=8, TP=1, EP=8`) | | | | | | |
| Static EP | `59.63` | `71.66` | `128.96` | **`10.04`** | `13.11` | **`12.00`** |
| EPLB (512) | `83.60` | `75.95` | `161.16` | `11.98` | `13.46` | `14.74` |
| LPLB | `64.54` | `75.78` | `138.04` | `18.66` | `20.40` | `20.24` |
| **`PCLB v6.6-D3e` (Ours)** | **`56.49`** | **`69.30`** | **`126.31`** | `10.29` | **`11.48`** | `12.10` |
| Oracle (Round-Robin) | `55.19` | `74.86` | `129.96` | `9.26` | `9.63` | `9.87` |
| **`Hy-4`** (`DP=8, TP=1, EP=8`) | | | | | | |
| **`PCLB v6.6-D3e` (Ours)** | `630.52` | *queued* | *queued* | *queued* | *queued* | *queued* |

- **`Inkling-FP8`**: `PCLB` wins **3/3 P-Node suites** (`-98.96 s` / `-5.0%` vs Static EP, `-18.1%` vs LPLB), closing **`87.4%`** of the PG-19 Oracle gap and **`74.5%`** overall (**5.8×** EPLB's `12.8%`), while keeping decode within `0.5%–1.4%` of Static EP (vs Oracle RR `+13%–31%` degradation).
- **`DeepSeek-V4.1-Flash`**: `PCLB` wins **3/3 P-Node suites** (`-9.4%` vs LPLB, `-21.4%` vs EPLB), beats Static EP on `D2` decode by **`-12.4%`**, beats EPLB on **6/6**, and runs **`1.67×–1.81×`** faster than LPLB on decode.

### 4.2 Component Ablation (`Inkling-FP8` `16M` P-Node, Exclusive `8× B200`)

| Variant | PG-19 (s) | NaturalMix (s) | ProdGateway (s) | Total (s ↓) | Oracle Gap Closed (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Static EP | `327.87` | `339.33` | `331.82` | `999.02` | `0.0%` |
| Per-layer CE (`v6.4e`) | `313.35` | `327.05` | `323.42` | `963.82` | `54.0%` |
| + Batched Idle-SM + Greedy+SD (`G1`) | `307.71` | `324.18` | `320.01` | `951.91` | `72.2%` |
| **+ Idle-Slot $O(1)$ + $\cos^2$ Cost (`v6.6-D3e`)** | **`307.91`** | **`322.79`** | **`318.61`** | **`949.32`** | **`76.2%`** |
| Oracle (Round-Robin) | `305.51` | `315.30` | `312.98` | `933.79` | `100.0%` |

### 4.3 Mid-Chunk Lookahead Diagnostics (`Inkling-FP8` `16M`, Same-Window Paired)

| Arm | C1 (s) | C2 (s) | C3 (s) | `trig=0` p50 (ms) | `trig=1 gate=0` p50 (ms) | `trig=1 gate=1` p50 (ms) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v69ctl_d3e` (`v6.6-D3e`) | `314.78` | `327.46` | `324.93` | `152.3 / 156.6 / 156.6` | `148.2 / 151.7 / 150.9` | — | Stable baseline |
| `v69probe_ce_s6` (`v6.9` Cand 1) | `317.53` | `328.98` | `328.41` | `153.2 / 156.4 / 156.6` | `153.9 / 159.1 / 155.4` | `154.0 / 155.8 / 155.5` | Bottlenecked by `gate=0` CPU/lock tax (`+3.1–4.0 ms`) |
| `v692_*` (`A/B/C/D` paired) | *running* | *running* | *running* | *running* | *running* | *running* | Lock-free commit + range CE jobs in eval |
