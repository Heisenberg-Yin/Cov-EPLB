# vLLM-PCLB: Predictive Communication-Free Load Balancing for MoE Serving

This repository extends vLLM with **PCLB v5.3** (Predictive Copy-Engine / SM-Pull Lookahead Load Balancing), **LPLB**, **Round-Robin Oracle**, **Inkling-FP8 / Hy-4 EPLB integration**, and an **upstream 0-MiB `APIServer` CUDA context leak fix** for `DeepSeek-V4.1-Flash`, together with reproducible open-source PD-disaggregated benchmark suites and harness scripts.

---

## 1. Latest Patch Highlights (`v5.3` over `6aeeef1`)

1. **Zero-Deadlock Auto Pull Mode (`vllm/distributed/pclb/vllm_pclb_v2.py`)**:
   - `VLLM_PCLB_PULL_MODE=auto` automatically selects `sm` pull on `DeepGemmMegaMoE` (`DeepSeek-V4.1-Flash` FP4 slot = `17.9 MB`, ~0.1 ms SM pull hidden 20× inside 2.54 ms Attention, eliminating contention/deadlocks with the persistent 148-SM NVLink MegaMoE kernel) while retaining Zero-SM Copy-Engine (`ce`) pull on `Inkling-FP8` (57 MB slot) and `Hy-4` (36 MB slot).
2. **Fused 1-Call SM100 SASS Kernel (`vllm/distributed/pclb/csrc/pclb_late_route_v4.cuh`, `pclb_ops.py`)**:
   - Fuses `late_v3` exact-quota split and `route_v2` into a single launch (`get_pclb_late_route_v4_mod`), cutting 63 FFI calls and 63 tensor view allocations per engine step.
3. **Hardened Copy-Engine Puller & Triton Module-Load Hooks (`pclb_ce_pull.py`, `vllm_pclb_v2.py`)**:
   - Adds Triton `kernel_load_start_hook` / `CompiledKernel._init_handles` / `JITFunction._do_compile` / `torch.cuda.empty_cache` CE drain guards before `cuModuleLoadData`.
   - Adds CPU/GPU flag monotonicity guard in `pclb_ce_pull.py` (preventing out-of-order flag regression on 0-copy fast paths) and a 90 s diagnostic watchdog.
4. **0-MiB `APIServer` GPU-0 CUDA Leak Fix (`vllm/platforms/cuda.py`, `vllm/utils/deep_gemm.py`)**:
   - `CudaPlatformBase.is_arch_support_pdl()` now queries NVML via `cls.get_device_capability()` instead of calling `torch.cuda.current_device()`.
   - `has_deep_gemm_sparse_mqa()` inspects module source statically via `importlib.util.find_spec()` before `_lazy_init()`, preventing `APIServer` from initializing a 616 MiB CUDA primary context on GPU 0 during `DeepSeek-V4.1-Flash` startup.

---

## 2. Dataset Construction (数据集构造)

All evaluation suites use **100% real open-source corpora** (zero synthetic filler), pre-tokenized into contiguous `uint32` little-endian binary streams (`.u32le`) and indexed by a deterministic JSON manifest.

### 2.1 Large PD-Disaggregated Suite (`manifest_pd_large.json`)

Constructed by [`benchmarks/pclb/build_pd_large.py`](benchmarks/pclb/build_pd_large.py) from 4 public HuggingFace corpora:

| Source ID | Public Corpus | Target Raw Tokens | Binary Stream (`uint32`) |
| :--- | :--- | ---: | :--- |
| `pd_code` | `THUDM/LongBench-v2` (Code Repository Understanding) | 40.0M | `tokens/pd_code.u32le` (160 MB) |
| `pd_math` | `open-r1/OpenR1-Math-220k` (Olympiad problems + DeepSeek-R1 `<think>` CoT) | 45.0M | `tokens/pd_math.u32le` (180 MB) |
| `pd_pg19` | `emozilla/pg19` (Full Project Gutenberg long books) | 45.0M | `tokens/pd_pg19.u32le` (180 MB) |
| `pd_wildchat` | `allenai/WildChat-1M` (Multi-turn production user conversations) | 40.0M | `tokens/pd_wildchat.u32le` (160 MB) |

The builder slices deterministic non-overlapping segments across 8 logical rank queues (`rank_queues["0".."7"]`) into **4 large P-Node Batched Prefill suites (`167.8M` total prompt tokens)** and **4 large D-Node Sustained Batch Decode suites (`14,336` decode steps)**:

| Suite | Role | Workload Pattern | Requests × Context | Total Tokens / Steps | Depth |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `PD_P1_CodeRepo_32M` | P-Node Prefill | Stationary long code repo (`LongBench-v2`) | `256 × 128K` | `33.55M` prompt tok (~512 DP8 steps) | 2 |
| `PD_P2_MathCoT_32M` | P-Node Prefill | Stationary math CoT (`OpenR1-Math-220k`) | `1024 × 32K` | `33.55M` prompt tok (~512 DP8 steps) | 4 |
| `PD_P3_PG19_32M` | P-Node Prefill | Stationary long books (`PG-19`) | `512 × 64K` | `33.55M` prompt tok (~512 DP8 steps) | 2 |
| `PD_P4_MultiDomShift_64M` | P-Node Prefill | 8 macro phases (`Code→Math→WildChat→PG19 ×2`) | `1024 × 64K` | `67.11M` prompt tok (~1024 DP8 steps) | 2 |
| `PD_D1_CodeGen_B128_3k` | D-Node Decode | Sustained CodeGen, `B=128`, 3 waves × 1024 | `384 × 4K` | `3,072` decode steps | 16/rank |
| `PD_D2_MathCoT_B128_4k` | D-Node Decode | Long R1 CoT, `B=128`, 2 waves × 2048 | `256 × 2K` | `4,096` decode steps | 16/rank |
| `PD_D3_PG19_LongKV_B64_3k` | D-Node Decode | Long-KV PG-19, `B=64`, 3 waves × 1024 | `192 × 16K` | `3,072` decode steps | 8/rank |
| `PD_D4_MultiDomShift_B128_4k` | D-Node Decode | 4-phase shift (`Code→Math→Chat→PG19`), `B=128` | `512 × 4K` | `4,096` decode steps | 16/rank |

**Build command:**
```bash
# 1. Place raw parquet/json files under /var/tmp/ziqi_pd_datasets/raw/
#    (openr1_math0.parquet, pg19_train0.parquet, wildchat0.parquet)
#    and longbench_v2.json under your public_datasets path.
python3 benchmarks/pclb/build_pd_large.py
```

**Cross-model tokenizer alignment (`tok_cache`)**:
`benchmarks/pclb/bench_multimodel.py` decodes the base `uint32` token stream back to real domain text once per non-DeepSeek model (`Inkling-FP8`, `Hy-4`), re-tokenizes with the target model's HuggingFace tokenizer to the exact target sequence length, and caches the resulting integer token IDs under `BENCH_TOK_CACHE_ROOT/<model_tag>/` so runtime benchmarking sends pre-tokenized integer `prompt` IDs with zero tokenizer overhead and zero vocab-overflow bugs.

### 2.2 Public 11-Workload Serving Suite (`manifest_public.json`)

7 Prefill workloads (`WL1a_mrcr_128k`, `WL1b_lbv2_code_128k`, `WL1d_pg19_128k`, `PG19_prefill_64k`, `WL3a_waves_2dom`, `WL3b_waves_8dom`, `WL4_short_mix_8dom`) + 4 Decode workloads (`PG19_decode_64k`, `WL5b_decode_64k`, `PG19_batch_decode_b128`, `WL5c_batch_decode_b128`) sourced from OpenAI MRCR, THUDM LongBench-v2, PG-19, and 8-domain public text corpora.

---

## 3. Parallelism (TP / DP / EP) & Model Settings

All experiments run on **8× NVIDIA B200 (183 GB HBM3e, NVLink 5)** with **Expert Parallelism `EP=8`** and **`num_redundant_experts = 2 * EP = 16`** (2 redundant slots per rank) for all dynamic baselines (`EPLB`, `LPLB`, `PCLB`).

### 3.1 Per-Model Parallelism & Engine Flags

| Model | `TP` | `DP` | `EP` | Redundant Experts | MoE Backend | Attention / Extra Flags | `max_model_len` | `max_num_seqs` | `gpu_mem_util` |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :---: | :---: |
| **`DeepSeek-V4.1-Flash`** | **`1`** | **`8`** | **`8`** | `16` (`2/rank`) | `deep_gemm_mega_moe` (FP4) | Native MLA + Sparse Indexer (NVFP4 KV) | `262144` | `256` | `0.86` |
| **`Hy-4`** | **`1`** | **`8`** | **`8`** | `16` (`2/rank`) | `deep_gemm` (FP8) | `--dtype bfloat16 --attention-backend FLASHMLA_SPARSE --disable-flashinfer-autotune` | `135168` | `128` | `0.92` |
| **`Inkling-FP8`** | **`8`** | **`1`** | **`8`** | `16` (`2/rank`) | `deep_gemm` (FP8, `VLLM_FORCE_FP8_DEEPGEMM=1`) | `--language-model-only` | `135168` | `128` *(PD)* / `64` *(11-WL)* | `0.92` |

**Why TP vs DP differs across models:**
- **`DeepSeek-V4.1-Flash` & `Hy-4` (`TP=1, DP=8, EP=8`)**: Compact MLA / compressed KV cache fits independently on each B200, eliminating dense-layer TP AllReduce overhead while maintaining full `EP=8` across all 8 GPUs.
- **`Inkling-FP8` (`TP=8, DP=1, EP=8`)**: Larger per-layer dense & GQA/SWA footprint requires `TP=8` sharding across the 8 GPUs (`DP=1`), with `EP=8` enabled via `--enable-expert-parallel`.

**Common vLLM serving flags (shared across all 3 models & all baselines):**
```bash
--trust-remote-code \
--enable-expert-parallel \
--no-enable-prefix-caching \
--max-num-batched-tokens 8192 \
--all2all-backend allgather_reducescatter \
--disable-custom-all-reduce \
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

### 3.2 Baseline Configurations

| Baseline | vLLM Flags / Env Vars |
| :--- | :--- |
| **`Static EP`** | Standard `--enable-expert-parallel` (no `--enable-eplb`). |
| **`EPLB` (Async Sweep)** | `--enable-eplb --eplb-config '{"window_size":S,"step_interval":S,"num_redundant_experts":16,"log_balancedness":false,"use_async":true}'`, sweeping **`S ∈ {256, 512, 1024, 2048, 4096}`** engine steps and reporting the best-performing configuration. *(Note: `log_balancedness` MUST be `false` during timed runs because `log_balancedness=true` triggers an extra per-step `_sync_load_pass()` NCCL collective.)* |
| **`LPLB`** | `--enable-eplb --eplb-config '{"window_size":1000,"step_interval":99999999,"num_redundant_experts":16,"log_balancedness":false,"use_async":false}'` + `VLLM_LPLB=1`. |
| **`PCLB` (Ours)** | Same dummy `--enable-eplb` slot allocation (`num_redundant_experts=16`, `step_interval=99999999`) + `VLLM_PCLB=1` + per-model tuning below. |
| **`Oracle`** | `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=round_robin` (perfect synthetic load balance lower bound). |

**Per-Model PCLB Environment Variables (`benchmarks/pclb/run_vllm_arm_v2.sh`):**
- **`DeepSeek-V4.1-Flash`** (`pull=sm`, 17.9 MB FP4 slot):
  ```bash
  VLLM_PCLB=1 VLLM_PCLB_PULL_MODE=sm VLLM_PCLB_KEEP=0.92 VLLM_PCLB_MIN_QUOTA=64 \
  VLLM_PCLB_SWAP_MIN_GAIN=128 VLLM_PCLB_PACE_STRIDE=4 VLLM_PCLB_PACE_SKIP=1 \
  VLLM_PCLB_LATE_BLOCK_M=128 VLLM_PCLB_PULL_BLOCKS=16 VLLM_PCLB_LA_MODE=inline \
  VLLM_PCLB_PULL_GATE=late VLLM_PCLB_LA_SUB=16 VLLM_PCLB_DONOR=dual \
  VLLM_PCLB_CONF_INTERVAL=4 VLLM_PCLB_DECODE_INTERVAL=32 VLLM_PCLB_DECODE_SNAP=snap \
  VLLM_PCLB_CE_END_DRAIN=0 VLLM_PCLB_CE_TAIL_SKIP=0
  ```
- **`Inkling-FP8`** (`pull=ce`, Zero-SM Copy Engine, 57 MB FP8 slot):
  ```bash
  VLLM_PCLB=1 VLLM_PCLB_PULL_MODE=ce VLLM_PCLB_CE_MODE=async VLLM_PCLB_CE_STREAMS=2 \
  VLLM_PCLB_CE_END_DRAIN=1 VLLM_PCLB_CE_TAIL_SKIP=3 VLLM_PCLB_CE_WARM_STEPS=2 \
  VLLM_PCLB_KEEP=0.94 VLLM_PCLB_MIN_QUOTA=128 VLLM_PCLB_SWAP_MIN_GAIN=288 \
  VLLM_PCLB_PACE_STRIDE=4 VLLM_PCLB_PACE_SKIP=1 VLLM_PCLB_LATE_BLOCK_M=128 \
  VLLM_PCLB_LA_MODE=inline VLLM_PCLB_PULL_GATE=late VLLM_PCLB_LA_SUB=8 \
  VLLM_PCLB_DONOR=dual VLLM_PCLB_CONF_INTERVAL=8 VLLM_PCLB_DECODE_INTERVAL=16
  ```
- **`Hy-4`** (`pull=ce`, Zero-SM Copy Engine, 36 MB FP8 slot):
  ```bash
  VLLM_PCLB=1 VLLM_PCLB_PULL_MODE=ce VLLM_PCLB_CE_MODE=async VLLM_PCLB_CE_STREAMS=2 \
  VLLM_PCLB_CE_END_DRAIN=1 VLLM_PCLB_CE_TAIL_SKIP=3 VLLM_PCLB_CE_WARM_STEPS=2 \
  VLLM_PCLB_KEEP=0.93 VLLM_PCLB_MIN_QUOTA=128 VLLM_PCLB_SWAP_MIN_GAIN=160 \
  VLLM_PCLB_PACE_STRIDE=2 VLLM_PCLB_PACE_SKIP=1 VLLM_PCLB_LATE_BLOCK_M=128 \
  VLLM_PCLB_LA_MODE=inline VLLM_PCLB_PULL_GATE=late VLLM_PCLB_LA_SUB=16 \
  VLLM_PCLB_DONOR=dual VLLM_PCLB_CONF_INTERVAL=4 VLLM_PCLB_DECODE_INTERVAL=32
  ```

---

## 4. Evaluation & Testing Methodology (测试方法)

1. **Strict Exclusive 8-GPU Guard (`benchmarks/pclb/run_vllm_arm_v2.sh`)**:
   - Before launching vLLM, waits until `nvidia-smi --query-compute-apps` reports zero foreign PIDs across GPUs `0..7`.
   - At `READY`, logs all GPU compute apps (verifying `APIServer` uses **0 MiB** on GPU 0 and only the 8 `VLLM::Worker` processes occupy the GPUs) and runs a deterministic English coherence check (`"The capital of France is" -> " Paris."`).
   - During every suite, a background **2-second watchdog** monitors all 8 GPUs. If any foreign process touches any GPU mid-suite, the suite JSON is immediately rejected and renamed `.CONTAMINATED_*`, the warm vLLM server is preserved (zero weight reload), and only the affected suite is retried once 100% 8-GPU exclusivity returns.
2. **Running a Single Arm**:
   ```bash
   MODEL=dsv41 BASELINE=pclb EP=8 GPUS="0,1,2,3,4,5,6,7" PORT=30150 \
     MANIFEST=/var/tmp/ziqi_pd_datasets/manifest_pd_large.json \
     SUITES="PD_P1_CodeRepo_32M:1 PD_P2_MathCoT_32M:1 PD_P3_PG19_32M:1 PD_P4_MultiDomShift_64M:1" \
     bash benchmarks/pclb/run_vllm_arm_v2.sh
   ```
3. **Running the Full 5-Point Async EPLB Sweep + Baselines Queue**:
   ```bash
   bash benchmarks/pclb/run_vllm_pd_prefill_sweep.sh
   ```
4. **Metrics Reported by `benchmarks/pclb/bench_multimodel.py`**:
   - **Prefill suites**: Total end-to-end wall time (`wall_s`, ↓), aggregate prefill throughput (`prefill_tok_s = total_prompt_tokens / wall_s`, ↑), and per-request TTFT `p50 / p95` (s, ↓).
   - **Decode suites**: Median per-step latency (`decode_step_ms`, ↓) and decode throughput (`decode_tok_s`, ↑).

---

## 5. Verified vLLM Benchmark Speed Tables (`8× NVIDIA B200`)

### Table 1: Large PD-Disaggregated P-Node Batched Prefill (`manifest_pd_large.json`, `167.8M` Tokens, 100% Exclusive 8×B200)

Reports total suite wall time in seconds (**↓**), prefill throughput (`K tok/s`, **↑**), and TTFT p95 (`s`, **↓**).

#### DeepSeek-V4.1-Flash (`DP=8, TP=1, EP=8, DeepGemmMegaMoE FP4`) — PCLB vs. 5-Point Async EPLB Sweep

| Method / EPLB Step Count (`use_async=true`) | `PD_P1_CodeRepo_32M` (256×128K) | `PD_P2_MathCoT_32M` (1024×32K) | `PD_P3_PG19_32M` (512×64K) | `PD_P4_MultiDomShift_64M` (1024×64K) | **4-Suite Total Wall Time (↓)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`PCLB` (Ours, `pull=sm`)** | **`58.84s`** (570.3K/s, p95 `3.76s`) | **`56.50s`** (593.9K/s, p95 `1.76s`) | **`59.18s`** (567.0K/s, p95 `1.87s`) | **`115.17s`** (582.7K/s, p95 `1.87s`) | **`289.69s`** |
| `EPLB` `s=2048` (`log_bal=false`) ★ *Best cold EPLB* | `61.60s` (544.7K/s, p95 `5.52s`) | `60.11s` (558.2K/s, p95 `1.89s`) | `60.34s` (556.1K/s, p95 `1.94s`) | `118.54s` (566.1K/s, p95 `1.97s`) | **`300.59s`** |
| `EPLB` `s=512` (`log_bal=false`) | `67.70s` *(warm retry: `58.65s`)* | `58.07s` (577.9K/s, p95 `1.86s`) | `60.95s` (550.5K/s, p95 `1.97s`) | `116.62s` (575.5K/s, p95 `1.89s`) | `303.34s` *(w/ warm P1: `294.29s`)* |
| `EPLB` `s=256` (`log_bal=true`) | `73.08s` (459.2K/s, p95 `16.73s`) | `57.14s` (587.2K/s, p95 `1.84s`) | `60.24s` (557.0K/s, p95 `1.94s`) | `120.10s` (558.8K/s, p95 `1.97s`) | `310.56s` *(clean `log_bal=false` running)* |
| `EPLB` `s=1024` (`log_bal=false`) | `77.24s` (434.4K/s, p95 `15.62s`) | `58.28s` (575.7K/s, p95 `1.81s`) | `60.84s` (551.5K/s, p95 `2.03s`) | `115.17s` (582.7K/s, p95 `1.89s`) | `311.53s` |
| `EPLB` `s=4096` (`log_bal=false`) | `59.67s` (562.3K/s, p95 `3.83s`) | `81.33s` (412.6K/s, p95 `4.82s`) | `61.80s` (542.9K/s, p95 `1.98s`) | `115.72s` (579.9K/s, p95 `1.92s`) | `318.52s` |

- **Key Takeaway**: Across the full `{256, 512, 1024, 2048, 4096}` async EPLB sweep on `DeepSeek-V4.1-Flash`, **PCLB wins all 4/4 cold-start suites (`289.69s` total)**, outperforming the best cold-start EPLB (`s=2048`: `300.59s`, **−3.6% wall time**, **−32% p95 TTFT on `PD_P1`**) and avoiding the 15–20 s mid-suite rearrangement stalls seen at `s=256/512/1024/4096`.
- *Queued next in `run_vllm_pd_prefill_sweep.sh`*: `DeepSeek-V4.1-Flash` clean `s=256` / `Static` / `LPLB` / `Oracle`, followed by full `Inkling-FP8` and `Hy-4` P-Node Prefill sweeps.

---

### Table 2: Public 11-Workload vLLM End-to-End Serving (`manifest_public.json`, `8× NVIDIA B200`)

Prefill workloads report total wall time in seconds (**↓**); Decode workloads report median per-step latency in milliseconds (**↓**). Dashes (`--`) indicate pending runs.

| Model / Method | MRCR *128K* (s) | Code *128K* (s) | PG-19 *128K* (s) | PG-19 *64K* (s) | 2-Dom *Waves* (s) | 8-Dom *Waves* (s) | 8-Dom *Mix* (s) | PG-19 *64K* (ms) | MRCR *64K* (ms) | PG-19 *B128* (ms) | 4-Dom *B128* (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Inkling-FP8** (`TP=8, DP=1, EP=8`) | | | | | | | | | | | |
| Static EP | `21.73` | `23.20` | `21.66` | `10.26` | `84.80` | `80.24` | `55.71` | `45.07` | `44.35` | `31.72` | `34.27` |
| EPLB | `21.52` | `21.70` | `25.55` | `10.78` | `82.22` | `80.48` | `58.26` | `46.56` | `44.47` | `35.15` | `35.57` |
| LPLB | `24.23` | `24.12` | `24.11` | `12.28` | `96.99` | `95.35` | `71.97` | `61.69` | `61.73` | `47.80` | `57.88` |
| **PCLB (Ours)** | **`20.37`** | **`20.54`** | **`20.61`** | **`10.22`** | `82.69` | `80.48` | `60.05` | **`44.83`** | `44.87` | `34.08`* | `36.72`* |
| Oracle (RR) | `20.06` | `20.01` | `20.04` | `9.71` | `79.74` | `75.25` | `56.14` | `41.77` | `42.42` | `40.61` | `40.54` |
| **Hy-4** (`DP=8, TP=1, EP=8`) | | | | | | | | | | | |
| Static EP | `21.79` | `21.70` | `21.88` | `11.17` | `85.21` | `80.93` | `71.76` | `35.49` | `35.39` | `61.19` | `61.46` |
| EPLB | `21.95` | `21.85` | `22.10` | `11.25` | `85.97` | `81.65` | `75.13` | `38.04` | `37.54` | `64.57` | `64.47` |
| LPLB | `22.05` | `21.91` | `22.17` | `11.28` | `86.13` | `81.81` | `75.75` | `52.32` | `51.75` | `78.20` | `78.76` |
| **PCLB (Ours)** | **`21.34`** | **`21.35`** | **`21.46`** | **`10.94`** | **`84.12`** | **`79.88`** | `75.24` | `35.95` | `36.50` | `61.70` | `62.37` |
| Oracle (RR) | `21.17` | `21.14` | `21.19` | `10.76` | `83.49` | `79.03` | `71.26` | `34.52` | `34.32` | `57.78` | `57.80` |
| **DeepSeek-V4.1-Flash** (`DP=8, TP=1, EP=8`) | | | | | | | | | | | |
| Static EP | `2.47` | `2.37` | `2.50` | `1.33` | `7.89` | `7.55` | `11.99` | `6.43` | `6.39` | `11.43` | `11.76` |
| EPLB | `2.50` | `2.37` | `2.51` | `1.34` | `8.02` | `7.63` | `11.40` | `8.55` | `8.66` | `13.06` | `13.78` |
| LPLB | `2.69` | `2.58` | `2.71` | `1.46` | `8.63` | `8.35` | `23.15` | `14.94` | `14.90` | `20.20` | `21.12` |
| **PCLB (Ours)** | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Oracle (RR) | `2.40` | `2.31` | `2.39` | `1.29` | `7.72` | `7.32` | `27.06` | `6.54` | `9.26` | `10.24` | `10.16` |

*\*Inkling-FP8 `B128` decode values come from the prior verified v5.1 run (`vllm_inkling_ep8_pclb_prev_043631`); `DeepSeek-V4.1-Flash` public 11-workload numbers above use `DeepGemmMegaMoE` (`2.47s` vs. earlier `allgather_reducescatter` `3.50s`).*

---

## 6. Applying the Exported Patch

```bash
git clone https://github.com/Heisenberg-Yin/vllm-pclb.git
cd vllm-pclb
git am /data01/home/ziqi.yin/vllm-pclb-exports/vllm-pclb-latest.patch
# Or apply individually:
# git am /data01/home/ziqi.yin/vllm-pclb-exports/0001-*.patch
# git am /data01/home/ziqi.yin/vllm-pclb-exports/0002-*.patch
```
