"""Generalized multi-model PCLB CUDA + CUTLASS/CuTe ops for any (EP, E, TOPK).
Works identically across SGLang (MegaMoE, DeepEP, InklingMoE) and vLLM (FusedMoE/DeepEP/MegaMoE).
"""
from functools import lru_cache

from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args


@lru_cache(maxsize=4)
def get_pclb_route_mod():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "pclb_route_fused_v1",
        *args,
        cuda_files=["pclb/pclb_route.cuh"],
        cuda_wrappers=[("run", f"PclbRouteFusedKernel<{args}>::run")],
    )


@lru_cache(maxsize=4)
def get_pclb_route_v2_mod():
    """SASS-optimized 32-lane full-warp, 0-div, 0-atomic exact-quota & shared-hist plan route kernel."""
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "pclb_route_v2",
        *args,
        cuda_files=["pclb/pclb_route_v2.cuh"],
        cuda_wrappers=[
            ("run_exact", f"PclbRouteV2Kernel<{args}>::run_exact"),
            ("run_plan", f"PclbRouteV2Kernel<{args}>::run_plan"),
        ],
    )


@lru_cache(maxsize=16)
def get_pclb_la_mod(ep_size: int, num_experts: int, top_k: int):
    tag = f"pclb_la_v1_r{ep_size}_e{num_experts}_k{top_k}"
    tpl = f"PclbLaStepKernel<{ep_size}, {num_experts}, {top_k}>"
    return load_jit(
        tag,
        cuda_files=["pclb/pclb_common.cuh", "pclb/pclb_la.cuh"],
        cuda_wrappers=[("run", f"{tpl}::run")],
    )


@lru_cache(maxsize=16)
def get_pclb_la_cnt_v2_mod(num_experts: int, top_k: int):
    """SASS-optimized standalone <3KB smem, 128-CTA, REDUX.SYNC.MAX.U32 lookahead count kernel (v5.4)."""
    tag = f"pclb_la_cnt_v2_v54_e{num_experts}_k{top_k}"
    tpl = f"PclbLaCountV2Kernel<{num_experts}, {top_k}>"
    return load_jit(
        tag,
        cuda_files=["pclb/pclb_common.cuh", "pclb/pclb_la_count_v2.cuh"],
        cuda_wrappers=[("run", f"{tpl}::run")],
    )


@lru_cache(maxsize=16)
def get_pclb_jit_mod(ep_size: int, num_experts: int, top_k: int):
    tag = f"pclb_jit_v57b_r{ep_size}_e{num_experts}_k{top_k}"
    tpl = f"PclbJitPullKernel<{ep_size}, {num_experts}, {top_k}>"
    return load_jit(
        tag,
        cuda_files=["pclb/pclb_common.cuh", "pclb/pclb_jit.cuh"],
        cuda_wrappers=[
            ("run_after_moe", f"{tpl}::run_after_moe"),
            ("run_begin_step", f"{tpl}::run_begin_step"),
        ],
    )


@lru_cache(maxsize=16)
def get_pclb_late_mod(ep_size: int, num_experts: int):
    """Late-bound token split: re-solve home/replica thresholds from the layer's TRUE routing histogram."""
    tag = f"pclb_late_v1_r{ep_size}_e{num_experts}"
    tpl = f"PclbLateSplitKernel<{ep_size}, {num_experts}>"
    return load_jit(
        tag,
        cuda_files=["pclb/pclb_common.cuh", "pclb/pclb_late.cuh"],
        cuda_wrappers=[("run", f"{tpl}::run")],
    )


@lru_cache(maxsize=16)
def get_pclb_late_v2_mod(ep_size: int, num_experts: int):
    """Multi-block (32-CTA) late-bound true-count split (~5-6 us); replaces la_mod solve + 1-blk late."""
    tag = f"pclb_late_v2_r{ep_size}_e{num_experts}"
    tpl = f"PclbLateSplitV2Kernel<{ep_size}, {num_experts}>"
    return load_jit(
        tag,
        cuda_files=["pclb/pclb_common.cuh", "pclb/pclb_late_v2.cuh"],
        cuda_wrappers=[("run", f"{tpl}::run")],
    )


@lru_cache(maxsize=16)
def get_pclb_late_v3_mod(ep_size: int, num_experts: int):
    """SASS-optimized STACK:0, M-tile-aware exact-quota warp-scan prefix split + cnt + conf save + true_hist_ema + PDL (v5.5)."""
    args = make_cpp_args(is_arch_support_pdl())
    tag = f"pclb_late_v3_v55_r{ep_size}_e{num_experts}"
    tpl = f"PclbLateSplitV3Kernel<{ep_size}, {num_experts}, {args}>"
    return load_jit(
        tag,
        *args,
        cuda_files=["pclb/pclb_common.cuh", "pclb/pclb_late_v3.cuh"],
        cuda_wrappers=[("run", f"{tpl}::run")],
    )


@lru_cache(maxsize=16)
def get_pclb_late_route_v4_mod(ep_size: int, num_experts: int):
    """Fused 1-call SM100 late_v3 + exact route_v2 (v5.8a with local-L2 cur_all + zero-rep/zero-move fast paths)."""
    args = make_cpp_args(is_arch_support_pdl())
    tag = f"pclb_late_route_v4_v58a_r{ep_size}_e{num_experts}"
    tpl = f"PclbLateRouteV4Kernel<{ep_size}, {num_experts}, {args}>"
    return load_jit(
        tag,
        *args,
        cuda_files=["pclb/pclb_common.cuh", "pclb/pclb_late_v3.cuh", "pclb/pclb_route_v2.cuh", "pclb/pclb_late_route_v4.cuh"],
        cuda_wrappers=[("run_fused", f"{tpl}::run_fused"), ("run_fused_local", f"{tpl}::run_fused_local")],
    )


@lru_cache(maxsize=16)
def get_pclb_late_dp_route_v4_mod(ep_size: int, num_experts: int):
    """Symmetric NVLink5 Exact Late-Bound DP Split + Exact Route v4 (v5.6b with global cnt_out handoff for Exact-Async)."""
    args = make_cpp_args(is_arch_support_pdl())
    tag = f"pclb_late_dp_route_v4_v56b_r{ep_size}_e{num_experts}"
    tpl = f"PclbLateDpRouteV4Kernel<{ep_size}, {num_experts}, {args}>"
    return load_jit(
        tag,
        *args,
        cuda_files=["pclb/pclb_common.cuh", "pclb/pclb_late_v3.cuh", "pclb/pclb_route_v2.cuh", "pclb/pclb_late_dp_v4.cuh"],
        cuda_wrappers=[("run_fused_dp", f"{tpl}::run_fused_dp")],
    )


@lru_cache(maxsize=16)
def get_pclb_exact_async_mod(ep_size: int, num_experts: int):
    """v6.6-D3e Clean Exact-Async Inter-Chunk Batched-63 Idle-Slot-Aware O(1) Planner & Idle-SM Pull (0-spill sm_100a)."""
    tag = f"pclb_exact_async_v66d3e_clean_r{ep_size}_e{num_experts}"
    tpl = f"PclbExactAsyncKernel<{ep_size}, {num_experts}>"
    return load_jit(
        tag,
        cuda_files=["pclb/pclb_common.cuh", "pclb/pclb_exact_async.cuh"],
        cuda_wrappers=[
            ("run_batch_end", f"{tpl}::run_batch_end"),
        ],
    )


@lru_cache(maxsize=16)
def get_pclb_late_route_single_v5_mod(ep_size: int, num_experts: int):
    """v6.9.2 Live Exact-Batch Centered-Slack Weyl Single-Kernel Router + Static Table Bypass + Zero-Launch Calib Capture
    + Lock-Free Commit-If-Landed mid-chunk replica commit (0-spill sm_100a)."""
    tag = f"pclb_late_route_single_v692_r{ep_size}_e{num_experts}"
    tpl = f"PclbLateRouteSingleV5Kernel<{ep_size}, {num_experts}>"
    return load_jit(
        tag,
        cuda_files=["pclb/pclb_common.cuh", "pclb/pclb_late_route_single_v5.cuh"],
        cuda_wrappers=[
            ("run_single_weyl_local", f"{tpl}::run_single_weyl_local"),
            ("run_single_weyl_local_cal", f"{tpl}::run_single_weyl_local_cal"),
            ("run_single_weyl_commit", f"{tpl}::run_single_weyl_commit"),
            ("run_table_local", f"{tpl}::run_table_local"),
        ],
    )


@lru_cache(maxsize=16)
def get_pclb_mid_la_mod(ep_size: int, num_experts: int, top_k: int):
    """v6.9.2 Attention-Aligned Post-MoE Top-2k Predict-and-Correct + TP-Local Prediction + GPU-Direct Flags
    + Lock-Free Commit staging (0-spill sm_100a)."""
    tag = f"pclb_mid_la_v692_r{ep_size}_e{num_experts}_k{top_k}"
    tpl = f"PclbMidLaKernel<{ep_size}, {num_experts}, {top_k}>"
    return load_jit(
        tag,
        cuda_files=["pclb/pclb_common.cuh", "pclb/pclb_exact_async.cuh", "pclb/pclb_mid_la.cuh"],
        cuda_wrappers=[
            ("run_check_shift", f"{tpl}::run_check_shift"),
            ("run_mid_gather_x", f"{tpl}::run_mid_gather_x"),
            ("run_mid_post_moe", f"{tpl}::run_mid_post_moe"),
            ("run_mid_checkpoint", f"{tpl}::run_mid_checkpoint"),
            ("run_calib_update", f"{tpl}::run_calib_update"),
        ],
    )
