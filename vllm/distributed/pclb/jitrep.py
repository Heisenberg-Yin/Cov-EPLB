"""JITREP Stage 2-5.10 v7 kernels.
- Stage 2 route kernel (deepseek_v4/jitrep.cuh): per-token threshold split + send counts.
- Stage 3-5.10 look-ahead step (deepseek_v4/jitrep_la.cuh): Blackwell order_key + merge_sort +
  hardware redux.sync exact top-6, single last-CTA __threadfence_system(), and instant split_plan
  + exp_dir fast path (~3 us vs ~18 us serial water-fill).
- Stage 5-5.10 JIT plan + pull + stamp (deepseek_v4/jitrep_jit.cuh): Blackwell redux.sync 76-CTA
  conf_pack, precomputed exact split_plan + exp_dir off critical path, Unified Hybrid CONF+EG
  residual calibration, dual-peer parallel coalesced uint4 pull, and single-call run_begin_step.
"""

import os
from typing import Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

JITREP_ROUTE_MODULE = "dpsk_v4_jitrep_route"
JITREP_ROUTE_SOURCE = "deepseek_v4/jitrep.cuh"
JITREP_COMMON_SOURCE = "deepseek_v4/jitrep_common.cuh"


@cache_once
def _jit_jitrep_route_module():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        JITREP_ROUTE_MODULE,
        *args,
        cuda_files=[JITREP_ROUTE_SOURCE],
        cuda_wrappers=[("run", f"JitRepRouteKernel<{args}>::run")],
    )


def jitrep_route(
    topk_ids: torch.Tensor,
    split: torch.Tensor,
    cnt: torch.Tensor,
    err: torch.Tensor,
    num_local: int = 50,
    num_home: int = 48,
) -> None:
    _jit_jitrep_route_module().run(topk_ids, split, cnt, err, num_local, num_home)


# ------------------------------------------------------------------ stage 3-5.12 (PCLB v10)
JITREP_LA_MODULE = "dpsk_v4_jitrep_la_v14"
JITREP_LA_SOURCE = "deepseek_v4/jitrep_la.cuh"


@cache_once
def _jit_jitrep_la_module():
    return load_jit(
        JITREP_LA_MODULE,
        cuda_files=[JITREP_COMMON_SOURCE, JITREP_LA_SOURCE],
        cuda_wrappers=[
            ("run_r8", "JitRepLaStepKernel<8>::run"),
            ("run_r4", "JitRepLaStepKernel<4>::run"),
        ],
    )


def _get_capped_la_gemm_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _pers_la_gemm_kernel(
        A_ptr, B_ptr, C_ptr, HNORM_ptr, M, N: tl.constexpr, K: tl.constexpr,
        sam, sak, sbk, sbn, scm, scn,
        NUM_SMS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        COMPUTE_NORM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_m = tl.cdiv(M, BM)
        num_n = tl.cdiv(N, BN)
        for tid in range(pid, num_m * num_n, NUM_SMS):
            tm = tid // num_n
            tn = tid % num_n
            om = tm * BM + tl.arange(0, BM)
            on = tn * BN + tl.arange(0, BN)
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            if COMPUTE_NORM:
                norm2 = tl.zeros((BM,), dtype=tl.float32)
            for k0 in range(0, K, BK):
                ok = k0 + tl.arange(0, BK)
                a = tl.load(
                    A_ptr + om[:, None] * sam + ok[None, :] * sak,
                    mask=(om[:, None] < M) & (ok[None, :] < K),
                    other=0.0,
                )
                if COMPUTE_NORM:
                    if tn == 0:
                        af = a.to(tl.float32)
                        norm2 += tl.sum(af * af, axis=1)
                b = tl.load(
                    B_ptr + ok[:, None] * sbk + on[None, :] * sbn,
                    mask=(ok[:, None] < K) & (on[None, :] < N),
                    other=0.0,
                )
                acc += tl.dot(a, b, out_dtype=tl.float32)
            tl.store(
                C_ptr + om[:, None] * scm + on[None, :] * scn,
                acc,
                mask=(om[:, None] < M) & (on[None, :] < N),
            )
            if COMPUTE_NORM:
                if tn == 0:
                    tl.store(HNORM_ptr + om, tl.sqrt(norm2), mask=(om < M))

    return _pers_la_gemm_kernel


_CAPPED_LA_GEMM_KERNEL = None
_CUTLASS_LA_FUNCS = None


def jitrep_la_gemm_backend() -> str:
    """Active 2-SM lookahead GEMM backend ('cutlass' default on SM100, 'triton' override)."""
    v = os.environ.get("SGLANG_JITREP_LA_GEMM_BACKEND", "cutlass").strip().lower()
    return "triton" if v == "triton" else "cutlass"


def _get_cutlass_la_funcs():
    global _CUTLASS_LA_FUNCS
    if _CUTLASS_LA_FUNCS is None:
        try:
            from sglang.kernels.ops.moe.cutedsl_la_gemm import (
                cutedsl_la_gemm_2sm_auto,
                cutedsl_la_gemm_2sm_eligible,
                warmup_cutedsl_la_gemm_2sm,
            )
            _CUTLASS_LA_FUNCS = (
                cutedsl_la_gemm_2sm_eligible,
                cutedsl_la_gemm_2sm_auto,
                warmup_cutedsl_la_gemm_2sm,
            )
        except Exception:
            _CUTLASS_LA_FUNCS = False
    return _CUTLASS_LA_FUNCS if _CUTLASS_LA_FUNCS is not False else None


def jitrep_la_gemm_warmup(
    wt0: torch.Tensor,
    logits_buf: torch.Tensor,
    *,
    num_sms: int = 2,
    hnorm_buf: Optional[torch.Tensor] = None,
) -> str:
    """Pre-warm the active 2-SM lookahead GEMM backend at server startup (0 first-step JIT stall)."""
    h_dim = int(wt0.shape[0])
    max_m = int(logits_buf.shape[0])
    dev = wt0.device
    want = jitrep_la_gemm_backend()
    if want == "cutlass" and hnorm_buf is None:
        funcs = _get_cutlass_la_funcs()
        if funcs is not None:
            eligible_fn, auto_fn, warmup_fn = funcs
            wm = min(128, max_m)
            dummy_a = torch.empty((wm, h_dim), dtype=torch.bfloat16, device=dev)
            if eligible_fn(dummy_a, wt0, logits_buf[:wm], num_sms):
                warmup_fn(num_sms=num_sms)
                auto_fn(dummy_a, wt0, logits_buf[:wm], num_sms=num_sms)
                del dummy_a
                return "cutlass"
            del dummy_a
    for wm in (min(128, max_m), min(256, max_m)):
        dummy_a = torch.empty((wm, h_dim), dtype=torch.bfloat16, device=dev)
        hn_out = hnorm_buf[:wm] if hnorm_buf is not None else None
        jitrep_la_gemm_capped(dummy_a, wt0, logits_buf[:wm], num_sms=num_sms, hnorm_out=hn_out, backend="triton")
    del dummy_a
    return "triton"


def jitrep_la_gemm_capped(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    num_sms: int = 2,
    hnorm_out: Optional[torch.Tensor] = None,
    backend: Optional[str] = None,
) -> torch.Tensor:
    """SM-capped persistent BF16->FP32 lookahead GEMM (grid=(num_sms,)).
    Default on SM100 (Blackwell): CUTLASS / CuTe DSL 2-SM tcgen05.mma.cta_group::2 + TMA + TVM-FFI
    (1.85-2.7x faster GPU + 3.8x lower CPU enqueue than Triton; strictly <= num_sms SMs, 0 wave-spill).
    Falls back to Triton when SGLANG_JITREP_LA_GEMM_BACKEND=triton, non-SM100, or hnorm_out is requested."""
    m = int(a.shape[0])
    if m == 0:
        return out
    use_backend = backend if backend is not None else jitrep_la_gemm_backend()
    if use_backend != "triton" and hnorm_out is None:
        funcs = _get_cutlass_la_funcs()
        if funcs is not None:
            eligible_fn, auto_fn, _ = funcs
            if eligible_fn(a, b, out, num_sms):
                return auto_fn(a, b, out, num_sms=num_sms)
    global _CAPPED_LA_GEMM_KERNEL
    if _CAPPED_LA_GEMM_KERNEL is None:
        _CAPPED_LA_GEMM_KERNEL = _get_capped_la_gemm_kernel()
    k = int(a.shape[1])
    n = int(b.shape[1])
    bm = 128 if m <= 128 else 256
    compute_norm = hnorm_out is not None
    hn_ptr = hnorm_out if compute_norm else out
    _CAPPED_LA_GEMM_KERNEL[(num_sms,)](
        a, b, out, hn_ptr, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1),
        NUM_SMS=num_sms, BM=bm, BN=128, BK=64, COMPUTE_NORM=compute_norm,
        num_warps=8, num_stages=3,
    )
    return out


def jitrep_la_step(
    logits: torch.Tensor,
    bias: torch.Tensor,
    bias_alt: Optional[torch.Tensor],
    ids: Optional[torch.Tensor],
    c_next: Optional[torch.Tensor],
    boards: torch.Tensor,
    ghist: torch.Tensor,
    rep: torch.Tensor,
    split: torch.Tensor,
    stat: torch.Tensor,
    *,
    layer: int,
    num_layers: int,
    epoch: int,
    min_quota: int,
    block_m: int,
    alt_token_id: int,
    iters: int,
    dry: bool,
    done_next: Optional[torch.Tensor] = None,
    c_near_next: Optional[torch.Tensor] = None,
    la_bar_next: Optional[torch.Tensor] = None,
    rep_out: Optional[torch.Tensor] = None,
    la_top_out: Optional[torch.Tensor] = None,
    la_snr_out: Optional[torch.Tensor] = None,
    hnorm: Optional[torch.Tensor] = None,
    conf_S: Optional[torch.Tensor] = None,
    conf_tail: Optional[torch.Tensor] = None,
    dual_q12: Optional[torch.Tensor] = None,
    dual_snr_thr: Optional[torch.Tensor] = None,
    g_plan: Optional[torch.Tensor] = None,
    split_plan: Optional[torch.Tensor] = None,
    exp_dir: Optional[torch.Tensor] = None,
    count_mode: int = 0,
    thr_z: float = 2.15,
    use_done: int = 0,
    donor_mode: int = 0,
    donor_tau: float = 0.6,
    jit_epoch: int = 0,
    use_ghist: int = 1,
    conf_m_save: int = 0,
    conf_stride: int = 1,
    wait_evt_ptr: int = 0,
    max_count_blocks: int = 0,
) -> None:
    mod = _jit_jitrep_la_module()
    fn = mod.run_r4 if int(boards.shape[0]) == 4 else mod.run_r8
    fn(
        logits, bias, bias_alt, ids, c_next, c_near_next, done_next, la_bar_next,
        boards, ghist, rep, rep_out, split, stat, la_top_out, la_snr_out, hnorm,
        conf_S, conf_tail, dual_q12, dual_snr_thr, g_plan, split_plan, exp_dir,
        int(layer), int(num_layers), int(epoch), int(min_quota), int(block_m),
        int(alt_token_id), int(iters), int(bool(dry)),
        int(count_mode), float(thr_z), int(bool(use_done)), int(donor_mode), float(donor_tau),
        int(jit_epoch), int(bool(use_ghist)), int(conf_m_save), int(conf_stride), int(wait_evt_ptr),
        int(max_count_blocks),
    )


# ------------------------------------------------------------------ stage 5-5.12 (PCLB v10)
JITREP_JIT_MODULE = "dpsk_v4_jitrep_jit_v14"
JITREP_JIT_SOURCE = "deepseek_v4/jitrep_jit.cuh"


@cache_once
def _jit_jitrep_jit_module():
    return load_jit(
        JITREP_JIT_MODULE,
        cuda_files=[JITREP_COMMON_SOURCE, JITREP_JIT_SOURCE],
        cuda_wrappers=[
            ("run_board_step_r8", "JitRepJitPullKernel<8>::run_board_step"),
            ("run_board_step_r4", "JitRepJitPullKernel<4>::run_board_step"),
            ("run_conf_update_r8", "JitRepJitPullKernel<8>::run_conf_update"),
            ("run_conf_update_r4", "JitRepJitPullKernel<4>::run_conf_update"),
            ("run_plan_r8", "JitRepJitPullKernel<8>::run_plan"),
            ("run_plan_r4", "JitRepJitPullKernel<4>::run_plan"),
            ("run_pull_r8", "JitRepJitPullKernel<8>::run_pull"),
            ("run_pull_r4", "JitRepJitPullKernel<4>::run_pull"),
            ("run_after_moe_r8", "JitRepJitPullKernel<8>::run_after_moe"),
            ("run_after_moe_r4", "JitRepJitPullKernel<4>::run_after_moe"),
            ("run_begin_step_r8", "JitRepJitPullKernel<8>::run_begin_step"),
            ("run_begin_step_r4", "JitRepJitPullKernel<4>::run_begin_step"),
        ],
    )


def jitrep_conf_update(
    conf_bufs: torch.Tensor,
    conf_J: torch.Tensor,
    conf_cnt: torch.Tensor,
    conf_S: torch.Tensor,
    conf_tail: torch.Tensor,
    conf_dJ: torch.Tensor,
    *,
    me: int,
    num_layers: int,
    prev_epoch: int,
    new_epoch: int,
    new_m_save: int,
    ema_decay: float = 0.92,
    ema_decay_hi: float = -1.0,
    shrink: float = 25.0,
    donor_mode: int = 2,
    dual_ema: Optional[torch.Tensor] = None,
    dual_q12: Optional[torch.Tensor] = None,
    dual_scalars: Optional[torch.Tensor] = None,
    dual_snr_thr: Optional[torch.Tensor] = None,
    copy_stream_ptr: int = 0,
    war_evt_ptr: int = 0,
) -> None:
    mod = _jit_jitrep_jit_module()
    fn = mod.run_conf_update_r4 if int(conf_bufs.shape[0]) == 4 else mod.run_conf_update_r8
    fn(
        conf_bufs, conf_J, conf_cnt, conf_S, conf_tail, conf_dJ,
        dual_ema, dual_q12, dual_scalars, dual_snr_thr,
        int(me), int(num_layers), int(prev_epoch), int(new_epoch), int(new_m_save),
        float(ema_decay), float(ema_decay_hi), float(shrink), int(donor_mode),
        int(copy_stream_ptr), int(war_evt_ptr),
    )


def jitrep_board_step(
    own_board: torch.Tensor,
    cnt_dev: torch.Tensor,
    split_dev: torch.Tensor,
    rep_out_dev: torch.Tensor,
    board_barrier: torch.Tensor,
    *,
    num_layers: int,
    update_prev: int,
    prev_scale: int,
    new_epoch: int,
    new_ntok: int,
    new_la6: int,
    new_scale: int,
    new_la_rows: int,
    new_has_prev: int,
    new_ntok_prev: int,
    new_jit_epoch: int,
    zero_aux: int = 0,
) -> None:
    mod = _jit_jitrep_jit_module()
    fn = mod.run_board_step_r4 if int(split_dev.shape[1]) == 392 else mod.run_board_step_r8
    fn(
        own_board, cnt_dev, split_dev, rep_out_dev, board_barrier,
        int(num_layers), int(bool(update_prev)), int(prev_scale),
        int(new_epoch), int(new_ntok), int(new_la6), int(new_scale),
        int(new_la_rows), int(bool(new_has_prev)), int(new_ntok_prev), int(new_jit_epoch),
        int(bool(zero_aux)),
    )


def jitrep_jit_plan(
    boards: torch.Tensor,
    ghist: torch.Tensor,
    own_cur: torch.Tensor,
    jit_plan: torch.Tensor,
    jit_barrier: torch.Tensor,
    jit_stat: torch.Tensor,
    *,
    me: int,
    layer: int,
    num_layers: int,
    epoch: int,
    jit_epoch: int,
    keep_q: int,
    block_m: int,
    min_quota: int,
    min_rows: int,
    iters: int,
    count_mode: int = 0,
    use_done: int = 1,
    donor_mode: int = 1,
    donor_tau: float = 0.6,
    use_ghist: int = 1,
    conf_S: Optional[torch.Tensor] = None,
    conf_tail: Optional[torch.Tensor] = None,
    dual_q12: Optional[torch.Tensor] = None,
    g_out: Optional[torch.Tensor] = None,
    split_plan: Optional[torch.Tensor] = None,
    exp_dir: Optional[torch.Tensor] = None,
    own_dir: Optional[torch.Tensor] = None,
    swap_min_gain: int = 0,
    spin_us: int = 0,
) -> None:
    mod = _jit_jitrep_jit_module()
    fn = mod.run_plan_r4 if int(boards.shape[0]) == 4 else mod.run_plan_r8
    fn(
        boards, ghist, own_cur, jit_plan, jit_barrier, jit_stat,
        conf_S, conf_tail, dual_q12, g_out, split_plan, exp_dir, own_dir,
        int(me), int(layer), int(num_layers), int(epoch), int(jit_epoch),
        int(keep_q), int(block_m), int(min_quota), int(min_rows), int(iters),
        int(count_mode), int(bool(use_done)), int(donor_mode), float(donor_tau),
        int(bool(use_ghist)), int(swap_min_gain), int(spin_us),
    )


def jitrep_jit_pull_stamp(
    jit_plan: torch.Tensor,
    own_cur: torch.Tensor,
    jit_barrier: torch.Tensor,
    jit_stat: torch.Tensor,
    mirror_ptrs: torch.Tensor,
    dst_ptrs: torch.Tensor,
    slot_nb: torch.Tensor,
    own_dir: Optional[torch.Tensor],
    *,
    layer: int,
    num_layers: int,
    num_tensors: int,
    jit_epoch: int,
    pull_blocks: int = 64,
) -> None:
    mod = _jit_jitrep_jit_module()
    r = int(mirror_ptrs.numel()) // (int(num_layers) * int(num_tensors))
    fn = mod.run_pull_r4 if r == 4 else mod.run_pull_r8
    fn(
        jit_plan, own_cur, jit_barrier, jit_stat, mirror_ptrs, dst_ptrs, slot_nb, own_dir,
        int(layer), int(num_layers), int(num_tensors), int(jit_epoch), int(pull_blocks),
    )


def jitrep_jit_after_moe(
    boards: torch.Tensor,
    ghist: torch.Tensor,
    own_cur: torch.Tensor,
    jit_plan: torch.Tensor,
    jit_barrier: torch.Tensor,
    jit_stat: torch.Tensor,
    mirror_ptrs: torch.Tensor,
    dst_ptrs: torch.Tensor,
    slot_nb: torch.Tensor,
    *,
    me: int,
    layer: int,
    num_layers: int,
    num_tensors: int,
    epoch: int,
    jit_epoch: int,
    keep_q: int,
    block_m: int,
    min_quota: int,
    min_rows: int,
    iters: int,
    count_mode: int = 0,
    use_done: int = 1,
    donor_mode: int = 1,
    donor_tau: float = 0.6,
    use_ghist: int = 0,
    conf_S: Optional[torch.Tensor] = None,
    conf_tail: Optional[torch.Tensor] = None,
    dual_q12: Optional[torch.Tensor] = None,
    g_out: Optional[torch.Tensor] = None,
    split_plan: Optional[torch.Tensor] = None,
    exp_dir: Optional[torch.Tensor] = None,
    own_dir: Optional[torch.Tensor] = None,
    swap_min_gain: int = 0,
    spin_us: int = 0,
    pull_blocks: int = 64,
    early_stamp: int = 1,
    copy_stream_ptr: int = 0,
    post_evt_ptr: int = 0,
    la_evt_ptr: int = 0,
    plan_evt_ptr: int = 0,
    done_evt_ptr: int = 0,
) -> None:
    mod = _jit_jitrep_jit_module()
    fn = mod.run_after_moe_r4 if int(boards.shape[0]) == 4 else mod.run_after_moe_r8
    fn(
        boards, ghist, own_cur, jit_plan, jit_barrier, jit_stat,
        conf_S, conf_tail, dual_q12, g_out, split_plan, exp_dir, own_dir,
        mirror_ptrs, dst_ptrs, slot_nb,
        int(me), int(layer), int(num_layers), int(num_tensors), int(epoch), int(jit_epoch),
        int(keep_q), int(block_m), int(min_quota), int(min_rows), int(iters),
        int(count_mode), int(bool(use_done)), int(donor_mode), float(donor_tau),
        int(bool(use_ghist)), int(swap_min_gain), int(spin_us), int(pull_blocks), int(bool(early_stamp)),
        int(copy_stream_ptr), int(post_evt_ptr), int(la_evt_ptr), int(plan_evt_ptr), int(done_evt_ptr),
    )
