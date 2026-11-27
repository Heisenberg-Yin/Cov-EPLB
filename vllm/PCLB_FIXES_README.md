# vLLM Fixed + PCLB v3 Package (base commit: `90108b00f`, 2026-11-27)

## Included Fixes & Optimizations
1. **Upstream Bugfix — Triton JIT Warmup & Bucket Pinning** (`vllm_pr1_triton_jit_warmup.patch` applied natively):
   - `vllm/model_executor/kernels/attention/dsa/candidate_blocks.py`: `do_not_specialize` strides + `precompile_candidate_block_kernels()`.
   - `vllm/model_executor/layers/fused_moe/utils.py`: pin `_count_expert_num_tokens` `BLOCK_SIZE` to `{128, 1024}` + `warmup_count_expert_num_tokens()`.
   - `vllm/models/deepseek_v41/nvidia/specialized_decode/attention/candidate_topk.py` & `runtime/warmup.py`: precompile candidate block & expert count Triton kernels during startup warmup.
2. **Upstream Bugfix — `DeepGemmMegaMoEExperts._map_global_expert_id`**:
   - `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py`: when `num_redundant_experts > 0`, consult `EplbState.build_initial_global_physical_to_logical_map(...)` instead of hardcoding `p % num_logical_experts`.
3. **Native `vllm/distributed/pclb/` Package** (auto-activated via `vllm/__init__.py` on env flags):
   - `vllm_pclb_v2.py` (v3): Zero-SM Copy-Engine async weight pull (`pclb_ce_pull.py`), Pure CUDA VMM peer weights (`pclb_vmm.py`), zero-deadlock `CE_END_DRAIN=0` (`triton.compile` + `torch.cuda.synchronize` + unseen-`tok_step` pre-drain), race-free `PACE_SKIP`, native `DeepGemmMegaMoEExperts` support, CUDA Graph capture safety, `DECODE_SNAP` & `DECODE_INTERVAL` decode balancing.
   - `vllm_oracle_rr.py`: 1-kernel Triton deterministic rank-striped `round_robin` Oracle (supports both `BaseRouter` and `DeepGemmMegaMoEExperts`).
   - `triton_compat.py`, `inkling_eplb_patch.py`, `hy4_eplb_patch.py`: Triton-3.6 `_indexer_decode_metadata_kernel` compat and Inkling/HY-4 EPLB wiring.
   - `csrc/`: Complete SM100 Blackwell SASS-optimized PCLB CUDA kernels (`pclb_late_v3.cuh`, `pclb_route_v2.cuh`, `pclb_jit.cuh`, `pclb_la_count_v2.cuh`, etc.).

## Usage
Replace your `vllm/` source directory (keep existing compiled `*.so` files in place) or prepend the extracted parent directory to `PYTHONPATH`.
