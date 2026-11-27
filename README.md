# vLLM-PCLB: Predict and Correct — Lightweight Dynamic MoE Load Balancing

This repository extends vLLM with **PCLB** (Predictive Copy-Engine / SM-Pull Lookahead Load Balancing) for dynamic Mixture-of-Experts (MoE) serving, alongside unified implementations of **EPLB**, **LPLB**, and a **Round-Robin Oracle**, plus reproducible open-source PD-disaggregated benchmarks.

## Key Highlights

- **Adaptive Pull Mode (`VLLM_PCLB_PULL_MODE=auto`)**: Automatically uses low-latency SM pull on `DeepGemmMegaMoE` (e.g., DeepSeek-V4.1-Flash FP4) to avoid persistent-kernel contention, and zero-SM Copy-Engine (`ce`) pull on FP8 models (Inkling-FP8, Hy-4).
- **Fused SM100 Routing Kernel**: Combines quota splitting and routing into a single kernel launch (`pclb_late_route_v4`), significantly reducing per-step host FFI overhead.
- **Reproducible Evaluation Harness**: End-to-end benchmarking across open-source long-context Prefill and Decode suites with exclusive GPU verification and multi-model tokenizer alignment.

---

## 1. Benchmark Dataset (`manifest_pd_large.json`)

Built with [`benchmarks/pclb/build_pd_large.py`](https://github.com/Heisenberg-Yin/vllm-pclb/blob/main/benchmarks/pclb/build_pd_large.py) from 4 public HuggingFace corpora (100% real data, zero synthetic filler): **THUDM/LongBench-v2** (Code), **open-r1/OpenR1-Math-220k** (Math CoT), **emozilla/pg19** (Long Books), and **allenai/WildChat-1M** (Multi-turn Chat).

It defines 4 P-Node Prefill suites (**167.8M** prompt tokens) and 4 D-Node Decode suites (**14,336** steps):

| Suite | Role | Workload Pattern | Requests × Context | Scale |
| :--- | :--- | :--- | :--- | :--- |
| `PD_P1_CodeRepo_32M` | Prefill | Long code repositories (LongBench-v2) | 256 × 128K | 33.55M tok |
| `PD_P2_MathCoT_32M` | Prefill | Math CoT (OpenR1-Math-220k) | 1024 × 32K | 33.55M tok |
| `PD_P3_PG19_32M` | Prefill | Long books (PG-19) | 512 × 64K | 33.55M tok |
| `PD_P4_MultiDomShift_64M` | Prefill | 8-phase domain shift (Code→Math→Chat→PG19 ×2) | 1024 × 64K | 67.11M tok |
| `PD_D1_CodeGen_B128_3k` | Decode | Sustained CodeGen (B=128, 3 waves) | 384 × 4K | 3,072 steps |
| `PD_D2_MathCoT_B128_4k` | Decode | Long R1 CoT (B=128, 2 waves) | 256 × 2K | 4,096 steps |
| `PD_D3_PG19_LongKV_B64_3k` | Decode | Long-KV PG-19 (B=64, 3 waves) | 192 × 16K | 3,072 steps |
| `PD_D4_MultiDomShift_B128_4k` | Decode | 4-phase domain shift (B=128) | 512 × 4K | 4,096 steps |

> For non-DeepSeek models (Inkling-FP8, Hy-4), `benchmarks/pclb/bench_multimodel.py` automatically re-tokenizes and caches prompts using the target model's tokenizer before timing.

---

## 2. Experimental Setup

All experiments run on **8× NVIDIA B200** with Expert Parallelism **EP=8** and **16 redundant experts** (2 per rank) for all dynamic load-balancing methods.

### Model Configurations

| Model | TP / DP / EP | MoE Backend | Max Context | PCLB Pull Mode |
| :--- | :---: | :--- | :---: | :---: |
| **DeepSeek-V4.1-Flash** | 1 / 8 / 8 | `deep_gemm_mega_moe` (FP4) | 262,144 | `sm` |
| **Hy-4** | 1 / 8 / 8 | `deep_gemm` (FP8) | 135,168 | `ce` (Zero-SM) |
| **Inkling-FP8** | 8 / 1 / 8 | `deep_gemm` (FP8) | 135,168 | `ce` (Zero-SM) |

### Baselines

- **Static EP**: Standard `--enable-expert-parallel` without dynamic rebalancing.
- **EPLB (Async)**: `--enable-eplb` with `use_async=true, log_balancedness=false`, sweeping `window_size = step_interval ∈ {256, 512, 1024, 2048, 4096}`.
- **LPLB**: Enabled via `VLLM_LPLB=1` on top of redundant expert slots.
- **PCLB (Ours)**: Enabled via `VLLM_PCLB=1` with per-model presets in
