"""Clean runtime PCLB + LPLB plugin for vLLM 0.33 (all 5 MoE model families).

Reuses the exact same generalized CUDA kernels (`pclb_ops.py`), SM100 CUTLASS/CuTe 2-SM
tcgen05 lookahead GEMM (`cutedsl_la_gemm.py`), and 5-IPM GPU LPLB solver (`torch_solver.py`
+ `dispatch_probability`) used in SGLang, with zero modifications to `/data01` vLLM sources.
"""
from __future__ import annotations

import atexit
from collections import deque
import ctypes
import logging
import os
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist

logger = logging.getLogger("vllm.pclb")

_INSTALLED = False
_CE_HOOKS_INSTALLED = False
_PCLB_RT: Optional["VllmPclbRuntime"] = None


def _drain_ce_now() -> None:
    rt = _PCLB_RT
    if rt is not None and rt.ce_puller is not None:
        if rt.ce_puller.submitted > rt.ce_puller.issued.value:
            rt.ce_puller.wait_all_issued()
            rt._ce_step_last_h.clear()
            if hasattr(rt, "_ea_step_ce_h"):
                rt._ea_step_ce_h.clear()
            if hasattr(rt, "_mid_step_ce_h"):
                rt._mid_step_ce_h.clear()


def _compute_batch_turnover(prev_toks: Optional[dict], cur_toks: Optional[dict]) -> float:
    """Host-only L1 token-share turnover in [0.0, 1.0] between consecutive prefill steps (~200 ns on stationary hits)."""
    if not prev_toks or not cur_toks:
        return 1.0
    if prev_toks == cur_toks:
        return 0.0
    s_prev = sum(prev_toks.values())
    s_cur = sum(cur_toks.values())
    if s_prev <= 0 or s_cur <= 0:
        return 1.0
    inv_p = 1.0 / s_prev
    inv_c = 1.0 / s_cur
    l1 = 0.0
    for k, vc in cur_toks.items():
        l1 += abs(vc * inv_c - prev_toks.get(k, 0) * inv_p)
    for k, vp in prev_toks.items():
        if k not in cur_toks:
            l1 += vp * inv_p
    return 0.5 * l1


def _install_ce_drain_hooks() -> None:
    global _CE_HOOKS_INSTALLED
    if _CE_HOOKS_INSTALLED:
        return
    _CE_HOOKS_INSTALLED = True
    # 1. Triton official built-in kernel_load_start_hook: fires BEFORE EVERY cuModuleLoadData (even disk-cache hits!)
    try:
        import triton
        _prev_load_hook = getattr(triton.knobs.runtime, "kernel_load_start_hook", None)

        def _guarded_kernel_load_start(*args, **kwargs):
            _drain_ce_now()
            if _prev_load_hook is not None:
                return _prev_load_hook(*args, **kwargs)

        triton.knobs.runtime.kernel_load_start_hook = _guarded_kernel_load_start
    except Exception:
        pass
    # 2. Belt-and-suspenders: CompiledKernel._init_handles (only drains on first-ever load when self.module is None)
    try:
        import triton.compiler.compiler as _tc
        _orig_init_handles = _tc.CompiledKernel._init_handles

        def _guarded_init_handles(self, *args, **kwargs):
            if getattr(self, "module", None) is None:
                _drain_ce_now()
            return _orig_init_handles(self, *args, **kwargs)

        _tc.CompiledKernel._init_handles = _guarded_init_handles
    except Exception:
        pass
    # 3. JITFunction._do_compile + all triton.compile aliases
    try:
        import triton.runtime.jit as _tj
        _orig_do_compile = _tj.JITFunction._do_compile

        def _guarded_do_compile(self, *args, **kwargs):
            _drain_ce_now()
            return _orig_do_compile(self, *args, **kwargs)

        _tj.JITFunction._do_compile = _guarded_do_compile
    except Exception:
        pass
    try:
        import triton
        import triton.compiler as _tcomp
        import triton.compiler.compiler as _tc
        _orig_compile = _tc.compile

        def _guarded_triton_compile(*args, **kwargs):
            _drain_ce_now()
            return _orig_compile(*args, **kwargs)

        _tc.compile = _guarded_triton_compile
        _tcomp.compile = _guarded_triton_compile
        triton.compile = _guarded_triton_compile
    except Exception:
        pass
    # 4. PyTorch context-sync / allocator flush hooks
    try:
        _orig_cuda_sync = torch.cuda.synchronize

        def _guarded_cuda_sync(device=None):
            _drain_ce_now()
            return _orig_cuda_sync(device)

        torch.cuda.synchronize = _guarded_cuda_sync
    except Exception:
        pass
    try:
        _orig_empty_cache = torch.cuda.empty_cache

        def _guarded_empty_cache():
            _drain_ce_now()
            return _orig_empty_cache()

        torch.cuda.empty_cache = _guarded_empty_cache
    except Exception:
        pass
_LPLB_SOLVERS: dict[int, Any] = {}
_RUNNER_TO_IDX: dict[int, int] = {}
_ROUTER_TO_IDX: dict[int, int] = {}
_MEGA_TO_IDX: dict[int, int] = {}

K_RED = 2
CONF_SUB = 256
CONF_K = 32
SCALE_BITS = 10
KEEP_SHIFT = 16
WF_ITERS = 16
EPOCH_MASK = 0x7FFFFFFF
HDR_WORDS = 16


# ---- Lazy Pure CUDA VMM helpers (imported ONLY inside GPU Worker processes, NEVER in APIServer!) ----
_VMM_MOD = None


def _get_vmm():
    global _VMM_MOD
    if _VMM_MOD is not None:
        return _VMM_MOD
    # Guard triton.next_power_of_2: importing sglang.srt.utils overwrites it, breaking Triton 3.6 JIT AST checks in vLLM.
    try:
        import triton as _tg
        _orig_np2 = getattr(_tg, "next_power_of_2", None)
    except Exception:
        _tg = None
        _orig_np2 = None
    try:
        from . import pclb_vmm as _vmm
    except ImportError:
        import pclb_vmm as _vmm
    if _tg is not None and _orig_np2 is not None:
        _tg.next_power_of_2 = _orig_np2
    _VMM_MOD = _vmm
    return _vmm


def _slot_bytes_view(t: torch.Tensor) -> torch.Tensor:
    lp = t.shape[0]
    n_el0 = t[0].numel()
    assert t.stride(0) == n_el0 and _get_vmm()._is_dense_inner(t[0]), (
        f"Non-dense-slot MoE weight tensor {tuple(t.shape)} stride={t.stride()}"
    )
    row_bytes = n_el0 * t.element_size()
    raw = torch.empty(0, dtype=torch.uint8, device=t.device)
    raw.set_(t.untyped_storage(), t.storage_offset() * t.element_size(), (lp, row_bytes), (row_bytes, 1))
    return raw


def _la_rows_of(num_tokens: int, la_sub: int) -> int:
    if num_tokens <= 0:
        return 0
    return num_tokens if la_sub <= 1 else max(1, (num_tokens + la_sub - 1) // la_sub)


def _la_scale_of(num_tokens: int, la_rows: int) -> int:
    if num_tokens <= 0 or la_rows <= 0:
        return 0
    return max(1, int(round((num_tokens * (1 << SCALE_BITS)) / la_rows)))


class VllmPclbRuntime:
    """vLLM-native PCLB runtime backed by generalized pclb_ops + SM100 CUTLASS/CuTe 2-SM GEMM."""

    def __init__(self, moe_model, eplb_state):
        from vllm.distributed.parallel_state import get_dp_group, get_ep_group
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
        try:
            from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import DeepGemmMegaMoEExperts
            _moe_types: tuple = (MoERunner, DeepGemmMegaMoEExperts)
        except Exception:
            DeepGemmMegaMoEExperts = None
            _moe_types = (MoERunner,)
        try:
            import triton as _tg2
            _orig_np2_2 = getattr(_tg2, "next_power_of_2", None)
        except Exception:
            _tg2 = None
            _orig_np2_2 = None
        try:
            from .jitrep import jitrep_la_gemm_capped, jitrep_la_gemm_warmup
        except ImportError:
            from sglang.kernels.ops.moe.jitrep import jitrep_la_gemm_capped, jitrep_la_gemm_warmup
        self._la_gemm_capped = jitrep_la_gemm_capped
        try:
            from .pclb_ops import (
                get_pclb_exact_async_mod,
                get_pclb_jit_mod,
                get_pclb_late_dp_route_v4_mod,
                get_pclb_late_route_single_v5_mod,
                get_pclb_late_route_v4_mod,
                get_pclb_late_v3_mod,
                get_pclb_la_mod,
                get_pclb_la_cnt_v2_mod,
                get_pclb_mid_la_mod,
                get_pclb_route_v2_mod,
            )
        except ImportError:
            from sglang.kernels.ops.moe.pclb_ops import (
                get_pclb_exact_async_mod,
                get_pclb_jit_mod,
                get_pclb_late_dp_route_v4_mod,
                get_pclb_late_route_single_v5_mod,
                get_pclb_late_route_v4_mod,
                get_pclb_late_v3_mod,
                get_pclb_la_mod,
                get_pclb_la_cnt_v2_mod,
                get_pclb_mid_la_mod,
                get_pclb_route_v2_mod,
            )
        _vmm = _get_vmm()
        if _tg2 is not None and _orig_np2_2 is not None:
            _tg2.next_power_of_2 = _orig_np2_2

        ep_grp = get_ep_group()
        self.R = int(ep_grp.world_size)
        self.me = int(ep_grp.rank_in_group)
        self.grp_ep = ep_grp.cpu_group
        try:
            dp_sz = int(get_dp_group().world_size)
        except Exception:
            dp_sz = 1
        # When DP=1 (TP=EP), all R ranks hold identical replicated tokens so summed board counts sG are R*true;
        # scale token-count hysteresis thresholds by R to prevent 8x over-eager NVLink copy churn!
        self.rep_scale = self.R if (dp_sz == 1 and self.R > 1) else 1

        # Discover EPLB-registered MoERunner modules in forward order along with their parent gate weights!
        runners: list[tuple[str, Any, Any]] = []
        parent_map = {}
        name_map = {}
        for pname, pmod in moe_model.named_modules():
            name_map[id(pmod)] = pname
            for cname, cmod in pmod.named_children():
                parent_map[id(cmod)] = pmod
        eplb_layers = getattr(moe_model, "moe_layers", None)
        if eplb_layers and len(eplb_layers) == len(moe_model.expert_weights) and all(isinstance(m, _moe_types) for m in eplb_layers):
            for mod in eplb_layers:
                runners.append((name_map.get(id(mod), ""), mod, parent_map.get(id(mod))))
        else:
            for name, mod in moe_model.named_modules():
                if isinstance(mod, _moe_types):
                    runners.append((name, mod, parent_map.get(id(mod))))

        assert len(runners) == len(moe_model.expert_weights), (
            f"MoE runner count {len(runners)} != expert_weights {len(moe_model.expert_weights)}"
        )
        self.NL = len(runners)
        self.E = int(moe_model.num_logical_experts)
        self.LP = int(moe_model.num_local_physical_experts)
        self.EH = self.E // self.R
        self.K = self.LP - self.EH
        self.P = self.R * self.LP
        self.NREP = self.R * self.K
        r0 = runners[0][1]
        self.topk = int(getattr(r0, "top_k", None) or (r0.router.top_k if hasattr(r0, "router") else getattr(runners[0][2], "n_activated_experts", 0)))

        assert self.K == K_RED, f"VLLM_PCLB requires s={K_RED} redundant slots/rank, got K={self.K}"
        assert self.E % self.R == 0 and self.E % 32 == 0 and self.topk % 2 == 0

        # Parse knobs
        g = lambda k, d: os.environ.get(k, d).strip()
        self.la_sub = max(1, int(g("VLLM_PCLB_LA_SUB", "8")))
        self.la_sms = max(1, int(g("VLLM_PCLB_LA_SMS", "2")))
        self.keep = float(g("VLLM_PCLB_KEEP", "0.98"))
        self.keep_q = int(round(self.keep * (1 << KEEP_SHIFT)))
        self.block_m = max(1, int(g("VLLM_PCLB_BLOCK_M", "16")))
        self.min_quota = max(1, int(g("VLLM_PCLB_MIN_QUOTA", "64"))) * self.rep_scale
        self.pull_blocks = max(1, int(g("VLLM_PCLB_PULL_BLOCKS", "16")))
        self.copy_prio = int(g("VLLM_PCLB_COPY_PRIO", "-1"))
        self.swap_min_gain = max(0, int(g("VLLM_PCLB_SWAP_MIN_GAIN", "0"))) * self.rep_scale
        self.max_new_rk = max(0, int(g("VLLM_PCLB_MAX_NEW_RK", "1")))
        self.max_fanout = max(0, int(g("VLLM_PCLB_MAX_FANOUT", "2")))
        self.early_pull = int(g("VLLM_PCLB_EARLY_PULL", "0")) != 0
        self.pull_gate = g("VLLM_PCLB_PULL_GATE", "early" if self.early_pull else "late").lower()
        self.pull_mode = g("VLLM_PCLB_PULL_MODE", "auto").lower()
        self.ce_mode = g("VLLM_PCLB_CE_MODE", "safe").lower()
        self.ce_streams = max(1, min(2, int(g("VLLM_PCLB_CE_STREAMS", "2"))))
        self.ce_warm_steps = max(0, int(g("VLLM_PCLB_CE_WARM_STEPS", "2")))
        self.ce_end_drain = int(g("VLLM_PCLB_CE_END_DRAIN", "0")) != 0
        self.pace_stride = max(1, int(g("VLLM_PCLB_PACE_STRIDE", "1")))
        self.plan_mode_packed = ((self.max_fanout & 0xFF) << 16) | ((self.max_new_rk & 0xFF) << 8)
        self.la_spin_us = max(0, int(g("VLLM_PCLB_LA_SPIN_US", "300")))
        self.donor_name = g("VLLM_PCLB_DONOR", "dual").lower()
        self.donor_mode = {"self": 0, "eg": 1, "conf": 2, "hyb": 3, "dual": 4}[self.donor_name]
        self.donor_tau = float(g("VLLM_PCLB_DONOR_TAU", "0.50"))
        self.conf_decay = float(g("VLLM_PCLB_CONF_DECAY", "0.60"))
        self.conf_decay_hi = float(g("VLLM_PCLB_CONF_DECAY_HI", "0.85"))
        self.conf_shrink = float(g("VLLM_PCLB_CONF_SHRINK", "15.0"))
        self.conf_interval = max(1, int(g("VLLM_PCLB_CONF_INTERVAL", "1")))
        self.decode_interval = max(0, int(g("VLLM_PCLB_DECODE_INTERVAL", "16")))
        self.verify = int(g("VLLM_PCLB_VERIFY", "0"))
        self.dual_on = self.donor_mode >= 4
        self.la_mode = g("VLLM_PCLB_LA_MODE", "after" if self.rep_scale > 1 else "stream").lower()
        self.split_mode = g("VLLM_PCLB_SPLIT_MODE", "true" if self.rep_scale > 1 else "dp_true").lower()
        self.dp_spin_us = max(0, int(g("VLLM_PCLB_DP_SPIN_US", "200000")))
        self.inline_cnt_blocks = max(1, int(g("VLLM_PCLB_INLINE_CNT_BLOCKS", "128")))
        self.late_min_quota = max(1, int(g("VLLM_PCLB_LATE_MIN_QUOTA", "16"))) * self.rep_scale
        self.local_late_min_quota = max(1, int(g("VLLM_PCLB_LATE_MIN_QUOTA", "16")))
        self.mtile_mode = int(g("VLLM_PCLB_MTILE_MODE", "1" if self.rep_scale > 1 else "0"))
        self.late_block_m = max(1, int(g("VLLM_PCLB_LATE_BLOCK_M", "128" if self.mtile_mode else str(self.block_m))))
        self.la_pos = g("VLLM_PCLB_LA_POS", "pre_moe").lower()
        self._is_exact_async = self.la_pos == "exact_async"
        self.batch_end = (1 if int(g("VLLM_PCLB_BATCH_END", "0")) != 0 else 0) if self._is_exact_async else 0
        self.batch_pull_blocks = max(1, int(g("VLLM_PCLB_BATCH_PULL_BLOCKS", "128")))
        self.o1_plan = (1 if int(g("VLLM_PCLB_O1_PLAN", "0")) != 0 else 0) if self.batch_end else 0
        self.o1_max_swaps = max(1, min(16, int(g("VLLM_PCLB_O1_MAX_SWAPS", "4"))))
        self.mid_la = (1 if int(g("VLLM_PCLB_MID_LA", "0")) != 0 else 0) if self.batch_end else 0
        if self.mid_la:
            self.dual_on = True
        self.mid_calib = int(g("VLLM_PCLB_MID_CALIB", "1")) != 0
        self.mid_post_moe = int(g("VLLM_PCLB_MID_POST_MOE", "1")) != 0
        self.mid_pull_mode = g("VLLM_PCLB_MID_PULL_MODE", "ce").lower()
        self.mid_ce_safe = int(g("VLLM_PCLB_MID_CE_SAFE", "0")) != 0
        self.mid_turnover_thr = float(g("VLLM_PCLB_MID_TURNOVER_THR", "0.25"))
        self.mid_sh_thr = float(g("VLLM_PCLB_MID_SH_THR", "0.85"))
        self.mid_det_layers = max(1, int(g("VLLM_PCLB_MID_DET_LAYERS", "2")))
        self.mid_stride = max(2, min(20, int(g("VLLM_PCLB_MID_STRIDE", "6"))))
        _def_start = self.mid_det_layers if self.mid_sh_thr > 0.0 else 0
        self.mid_start_layer = max(_def_start, int(g("VLLM_PCLB_MID_START_LAYER", str(max(2, _def_start)))))
        self.mid_m_local = 16
        self.mid_max_swaps = max(1, min(4, int(g("VLLM_PCLB_MID_SWAPS", "2"))))
        self.mid_gain = max(64, int(g("VLLM_PCLB_MID_GAIN", "384")))
        self.mid_pull_blocks = max(1, int(g("VLLM_PCLB_MID_PULL_BLOCKS", "6" if self.mid_post_moe else "24")))
        # v6.9.2 critical-path removal knobs:
        #   (B) MID_LOCAL: TP-local replicated 128-row prediction (no NVLink barrier; TP rep_scale>1 only)
        #   (A) MID_GPU_FLAGS: one CE range job per checkpoint + GPU-direct host-mapped landed flags (no CPU on no-copy path)
        #   (C) MID_COMMIT=lockfree: main stream NEVER waits on lookahead (router commit-if-landed), or "wait"
        #   (D) MID_CAL_ASYNC: calib_update off the inter-step gap (separate low-prio stream + cnt snapshot)
        self.mid_local = (int(g("VLLM_PCLB_MID_LOCAL", "1")) != 0) and (self.rep_scale > 1)
        self.mid_gpu_flags = int(g("VLLM_PCLB_MID_GPU_FLAGS", "1")) != 0
        self.mid_commit_req = g("VLLM_PCLB_MID_COMMIT", "lockfree").lower()
        self.mid_cal_async = int(g("VLLM_PCLB_MID_CAL_ASYNC", "1")) != 0
        self.mid_rows = 128 if self.mid_local else self.mid_m_local
        if self.batch_end:
            self.pace_stride = 1
            self.pull_mode = "sm"
            self.ce_end_drain = False
            self.copy_prio = int(g("VLLM_PCLB_BATCH_COPY_PRIO", "0"))
        self.bayes_wmax = max(0.0, min(0.95, float(g("VLLM_PCLB_BAYES_WMAX", "0.0"))))
        self.true_ema_decay = max(0.0, min(0.99, float(g("VLLM_PCLB_TRUE_EMA_DECAY", "0.70"))))
        self.prune_cost = max(0, int(g("VLLM_PCLB_PRUNE_COST", "0"))) * self.rep_scale
        self.prune_floor_scaled = max(0, int(g("VLLM_PCLB_PRUNE_FLOOR", "0"))) * self.rep_scale
        self.prune_cost_packed = ((self.prune_floor_scaled & 0xFFFF) << 16) | (self.prune_cost & 0xFFFF)
        self.ea_prune_cost = max(0, int(g("VLLM_PCLB_PRUNE_COST", "0")))
        self.ea_prune_floor = max(0, int(g("VLLM_PCLB_PRUNE_FLOOR", "0")))
        self.ea_min_quota = max(1, int(g("VLLM_PCLB_MIN_QUOTA", "64")))
        self.ea_block_m = max(1, int(g("VLLM_PCLB_EA_BLOCK_M", str(self.late_block_m if self.mtile_mode else self.block_m))))
        self.ea_exact_route = int(g("VLLM_PCLB_EXACT_ROUTE", "0")) != 0
        self.roof_min_tokens = max(1, int(g("VLLM_PCLB_ROOF_MIN_TOKENS", "2048" if self.rep_scale > 1 else "256")))
        self.roof_static_bypass = int(g("VLLM_PCLB_ROOF_STATIC_BYPASS", "1")) != 0
        self._v5_weyl_iters = max(1, int(g("VLLM_PCLB_V5_WEYL_ITERS", "6")))
        self.n_static_bypass = 0
        _al = int(g("VLLM_PCLB_ACTIVE_LAYERS", "0"))
        self.active_layers = _al if (0 < _al <= self.NL) else self.NL
        self._mm_out_ok = True

        t0 = time.perf_counter()
        from collections import Counter

        # Mixed-precision models (e.g., Inkling-FP8-block: layer 2 BF16, layers 3..65 FP8)
        # have differing weight signatures; attach PCLB to the dominant uniform-shape group.
        cand = []
        for orig_idx, (rname, runner, parent) in enumerate(runners):
            w_eplb = list(moe_model.expert_weights[orig_idx])
            if hasattr(runner, "get_expert_weights"):
                w_primary = list(runner.get_expert_weights())
                if len(w_primary) != len(w_eplb):
                    w_primary = w_eplb
            else:
                w_primary = w_eplb
            views = [_slot_bytes_view(w if w.shape[0] == self.LP else w[: self.LP]) for w in w_primary]
            sig = tuple(int(v.shape[1]) for v in views)
            cand.append((sig, orig_idx, rname, runner, parent, w_primary, w_eplb, views))
        dom_sig, _ = Counter(x[0] for x in cand).most_common(1)[0]
        kept = [x for x in cand if x[0] == dom_sig]
        if len(kept) != len(cand) and self.me == 0:
            logger.info(
                "VLLM_PCLB: skipping %d mixed-precision layer(s); attaching to %d uniform layers (slot_nb=%s)",
                len(cand) - len(kept), len(kept), list(dom_sig),
            )
        self.NL = len(kept)
        self.raw: list[list[torch.Tensor]] = []
        self._weight_lists: list[list[torch.Tensor]] = []
        self._weight_aliases: list[list[list[torch.Tensor]]] = []
        self.gate_wt: list[torch.Tensor] = []
        self.gate_wt_post: list[torch.Tensor] = []
        self.bias: list[Optional[torch.Tensor]] = []
        self.score_act: list[int] = []
        self.dev: Optional[torch.device] = None
        self._attn_hook_count = 0
        self._attn_targets: list[tuple[int, Any, int]] = []

        for idx, (_sig, orig_idx, rname, runner, parent, w_primary, w_eplb, views) in enumerate(kept):
            if DeepGemmMegaMoEExperts is not None and isinstance(runner, DeepGemmMegaMoEExperts):
                _MEGA_TO_IDX[id(runner)] = idx
                # Disable built-in EPLB remapping inside prepare_megamoe_inputs (PCLB outputs physical IDs directly!)
                if getattr(runner, "eplb_state", None) is not None:
                    runner.eplb_state.logical_to_physical_map = None
            else:
                _RUNNER_TO_IDX[id(runner)] = idx
                _ROUTER_TO_IDX[id(runner.router)] = idx
            self._weight_lists.append(w_primary)
            self._weight_aliases.append(_vmm.collect_storage_aliases(w_primary, [runner, parent, w_eplb]))
            self.raw.append(views)
            if self.dev is None:
                self.dev = views[0].device

            # Resolve gate linear weight + correction bias + scoring func
            gate_mod = getattr(runner, "gate", None)
            if gate_mod is None and parent is not None:
                gate_mod = getattr(parent, "gate", None)
            assert gate_mod is not None and hasattr(gate_mod, "weight"), (
                f"VLLM_PCLB: cannot find gate.weight for layer {rname}"
            )
            gw = gate_mod.weight.data[: self.E].to(dtype=torch.bfloat16, device=self.dev).contiguous().t()
            self.gate_wt.append(gw)

            # v5.5: Discover enclosing DecoderLayer attn + norm weights for exact post-MoE LA1 pre-folding!
            dec_layer = None
            cur_anc = parent
            for _ in range(4):
                if cur_anc is None:
                    break
                if hasattr(cur_anc, "attn") or hasattr(cur_anc, "self_attn"):
                    dec_layer = cur_anc
                    break
                cur_anc = parent_map.get(id(cur_anc))
            gw_post = gw
            if dec_layer is not None:
                attn_mod = getattr(dec_layer, "attn", None)
                if attn_mod is None:
                    attn_mod = getattr(dec_layer, "self_attn", None)
                an = getattr(dec_layer, "attn_norm", None)
                if an is None:
                    an = getattr(dec_layer, "input_layernorm", None)
                fn = getattr(dec_layer, "ffn_norm", None)
                if fn is None:
                    fn = getattr(dec_layer, "mlp_norm", None)
                if fn is None:
                    fn = getattr(dec_layer, "post_attention_layernorm", None)
                if (
                    an is not None
                    and fn is not None
                    and hasattr(an, "weight")
                    and hasattr(fn, "weight")
                    and an.weight.ndim == 1
                    and fn.weight.ndim == 1
                    and an.weight.shape == fn.weight.shape
                    and int(an.weight.shape[0]) == int(gw.shape[0])
                ):
                    aw = an.weight.data.to(dtype=torch.float32, device=self.dev)
                    fw = fn.weight.data.to(dtype=torch.float32, device=self.dev)
                    ratio = torch.where(aw.abs() > 1e-4, fw / aw, torch.ones_like(fw)).clamp(-10.0, 10.0)
                    gw_post = (
                        gate_mod.weight.data[: self.E].to(dtype=torch.float32, device=self.dev)
                        * ratio.unsqueeze(0)
                    ).to(dtype=torch.bfloat16).contiguous().t()
                if attn_mod is not None:
                    self._attn_targets.append((idx, attn_mod, int(gw.shape[0])))
            self.gate_wt_post.append(gw_post)

            router_mod = getattr(runner, "router", None)
            bias_t = getattr(router_mod, "e_score_correction_bias", None) if router_mod is not None else None
            if bias_t is None:
                bias_t = getattr(gate_mod, "e_score_correction_bias", None)
            if bias_t is None:
                bias_t = getattr(gate_mod, "bias", None)
            self.bias.append(
                bias_t.data[: self.E].to(dtype=torch.float32, device=self.dev).contiguous()
                if bias_t is not None
                else None
            )

            sf = str(
                (getattr(router_mod, "scoring_func", "") if router_mod is not None else "")
                or getattr(parent, "scoring_func", "")
                or getattr(gate_mod, "gate_activation", "")
                or ""
            )
            sf_l = sf.lower()
            if "sqrt_softplus" in sf_l or "sqrtsoftplus" in sf_l:
                self.score_act.append(0)
            elif "sigmoid" in sf_l or bias_t is not None:
                self.score_act.append(1)
            else:
                self.score_act.append(2)

        dev = self.dev
        assert dev is not None
        if self.la_pos == "post_moe":
            if len(self._attn_targets) == self.NL:
                for _li, _amod, _hdim in self._attn_targets:
                    if _li >= self.active_layers:
                        continue
                    _orig_af = _amod.forward

                    def _make_pre_attn_wrap(rt_self, layer_i, hdim_i, orig_fn):
                        def _wrapped_attn_fwd(*args, **kwargs):
                            if rt_self.step_active:
                                x_in = kwargs.get("hidden_states", None)
                                if x_in is None:
                                    if len(args) >= 2 and isinstance(args[1], torch.Tensor):
                                        x_in = args[1]
                                    elif len(args) == 1 and isinstance(args[0], torch.Tensor):
                                        x_in = args[0]
                                if isinstance(x_in, torch.Tensor) and x_in.ndim == 2 and int(x_in.shape[1]) == hdim_i:
                                    rt_self.pre_attn(layer_i, x_in)
                            return orig_fn(*args, **kwargs)
                        return _wrapped_attn_fwd

                    _amod.forward = _make_pre_attn_wrap(self, _li, _hdim, _orig_af)
                    self._attn_hook_count += 1
            else:
                if self.me == 0:
                    logger.warning(
                        "VLLM_PCLB: post_moe LA requested but found %d/%d attn modules; falling back to pre_moe",
                        len(self._attn_targets), self.NL,
                    )
                self.la_pos = "pre_moe"
        self._attn_targets.clear()
        self.slot_nb = [int(v.shape[1]) for v in self.raw[0]]
        self.slot_bytes_total = sum(self.slot_nb)
        if self.pull_mode == "auto":
            # Pure GPU SM pull finishes in ~80-200 us inside multi-ms Attention for <=40MB slots
            # (DSV4.1 18.8MB, Hy-4 36.3MB), eliminating all CE drain/safe-wait host stalls!
            self.pull_mode = "sm" if (_MEGA_TO_IDX or self.slot_bytes_total <= 40_000_000) else "ce"
        self.decode_snap = g("VLLM_PCLB_DECODE_SNAP", "zero" if self.slot_bytes_total >= 40_000_000 else "off").lower()
        self.num_tensors = len(self.slot_nb)

        # Drop ALL temporary views referencing old PyTorch weight storages BEFORE VMM migration
        # so each layer's old block frees immediately during in-place VMM rebind (<= 1 layer peak VRAM)!
        import gc
        self.raw.clear()
        del cand, kept, views, w_primary, w_eplb
        gc.collect()
        torch.cuda.empty_cache()

        # 1. Pure CUDA VMM peer home weight pointers (ZERO peer CUDA contexts, ZERO cudaIpcOpenMemHandle!)
        self._ipc_keep_alive: list = []
        m_ptrs, self.raw = _vmm.setup_vmm_peer_weights(
            self.grp_ep, self.me, self.R, self._weight_lists, self._ipc_keep_alive,
            dev=dev, routed_lp=self.LP, extra_aliases=self._weight_aliases,
        )
        self._weight_lists.clear()
        self._weight_aliases.clear()
        self.dst_rows = [
            [[self.raw[l][t][self.EH + k] for t in range(self.num_tensors)] for k in range(self.K)]
            for l in range(self.NL)
        ]
        d_ptrs = np.empty((self.NL, self.K, self.num_tensors), dtype=np.int64)
        for l in range(self.NL):
            for k in range(self.K):
                for t in range(self.num_tensors):
                    d_ptrs[l, k, t] = int(self.dst_rows[l][k][t].data_ptr())
        self.mirror_ptrs_dev = torch.from_numpy(m_ptrs.reshape(-1)).to(dev)
        self.dst_ptrs_dev = torch.from_numpy(d_ptrs.reshape(-1)).to(dev)
        self.slot_nb_dev = torch.tensor(self.slot_nb, dtype=torch.int64, device=dev)

        # 2. Symmetric NVLink boards + confusion buffers (v5.4: trailing double-buffered dp_h + dp_ep)
        nl, e_dim, k_dim = self.NL, self.E, self.K
        nle = nl * e_dim
        dn0 = HDR_WORDS + 4 * nle
        dir0 = (dn0 + nl + 1) & ~1
        dp_h0 = (dir0 + 2 * nl * k_dim * 2 + 3) & ~3
        dp_ep0 = dp_h0 + 2 * nle
        ea_h0 = (dp_ep0 + nl + 3) & ~3
        ea_ep0 = ea_h0 + 2 * nle
        self._dp_ep0 = dp_ep0
        self.board_words = ea_ep0 + 2 * nl
        self._board_slab = _vmm.VmmSymmSlab(self.grp_ep, dev, self.board_words * 4, self.me, self.R)
        self.own_board = self._board_slab.local.view(torch.int32)
        self.board_ptrs = torch.tensor(self._board_slab.ptrs, dtype=torch.int64, device=dev)

        self.b_c = [self.own_board[HDR_WORDS + l * e_dim : HDR_WORDS + (l + 1) * e_dim] for l in range(nl)]
        self.b_cp = [
            self.own_board[HDR_WORDS + 3 * nle + l * e_dim : HDR_WORDS + 3 * nle + (l + 1) * e_dim]
            for l in range(nl)
        ]
        self.b_done = [self.own_board[dn0 + l : dn0 + l + 1] for l in range(nl)]
        self.b_dir_flat = self.own_board[dir0 : dir0 + 2 * nl * k_dim * 2].view(torch.int64)
        self.b_dir = self.b_dir_flat.view(2, nl, k_dim)

        la_k = (2 * self.topk) if self.dual_on else self.topk
        la_bytes = nl * CONF_SUB * la_k * 2
        tr_bytes = nl * CONF_SUB * self.topk * 4
        buf_bytes = 16 + la_bytes + tr_bytes
        self._conf_slab = _vmm.VmmSymmSlab(self.grp_ep, dev, 2 * buf_bytes, self.me, self.R)
        self.conf_ptrs = torch.tensor(self._conf_slab.ptrs, dtype=torch.int64, device=dev)
        self.conf_la_views = [[], []]
        self.conf_tr_views = [[], []]
        self._conf_la_flat = []
        for b in range(2):
            base = b * buf_bytes + 16
            la_flat = self._conf_slab.local[base : base + la_bytes].view(torch.int16)
            self._conf_la_flat.append(la_flat)
            la_all = la_flat.view(nl, CONF_SUB, la_k)
            tr_all = self._conf_slab.local[base + la_bytes : base + la_bytes + tr_bytes].view(torch.int32).view(nl, CONF_SUB, self.topk)
            for l in range(nl):
                self.conf_la_views[b].append(la_all[l])
                self.conf_tr_views[b].append(tr_all[l])

        self.conf_J = torch.zeros(nl, e_dim, e_dim, dtype=torch.float32, device=dev)
        self.conf_cnt = torch.zeros(nl, e_dim, dtype=torch.float32, device=dev)
        self.conf_S = torch.zeros(nl, e_dim, CONF_K, dtype=torch.int32, device=dev)
        self.conf_tail = torch.zeros(nl, e_dim, dtype=torch.int32, device=dev)
        self.conf_dJ = torch.zeros(nl, e_dim, e_dim, dtype=torch.int32, device=dev)
        self.dual_ema = torch.zeros(nl, 8, e_dim, dtype=torch.float32, device=dev) if self.dual_on else None
        self.dual_q12 = torch.zeros(nl, 4, e_dim, dtype=torch.int32, device=dev) if self.dual_on else None
        self.dual_scalars = torch.zeros(nl, 4, dtype=torch.float32, device=dev) if self.dual_on else None
        if self.mid_la and self.dual_q12 is not None:
            # Cold-start Empirical-Bayes priors (Paper Eq. 6: alpha=0.72, beta=0.18, uniform far-jump tail=0.10)
            self.dual_q12[:, 0, :].fill_(2949)
            self.dual_q12[:, 1, :].fill_(737)
            self.conf_tail.fill_(410)
        self.far_b_ema = torch.zeros(nl, e_dim, dtype=torch.float32, device=dev) if self.dual_on else None
        self.prev_la_ema = torch.zeros(nl, e_dim, dtype=torch.float32, device=dev) if self.dual_on else None
        self.conf_far_p = (
            torch.full((nl, e_dim), (1 << 12) // e_dim, dtype=torch.int32, device=dev)
            if self.dual_on else None
        )

        # 3. Device buffers
        self.cnt_dev = torch.zeros(nl, self.P, dtype=torch.int32, device=dev)
        self.split_dev = torch.zeros(nl, self.P, dtype=torch.int32, device=dev)
        self._zero_split = torch.zeros(self.P, dtype=torch.int32, device=dev)
        self.ghist_dev = torch.zeros(nl, e_dim, dtype=torch.int32, device=dev)
        self.true_hist_ema = torch.zeros(nl, e_dim, dtype=torch.float32, device=dev)
        self._use_true_ema = (self.bayes_wmax > 0.0) or (self.prune_cost > 0) or self._is_exact_async
        cur_all0 = np.tile(
            np.array([r * self.EH + k for r in range(self.R) for k in range(self.K)], dtype=np.int32),
            (nl, 1),
        )
        self.cur_all_flat = torch.from_numpy(cur_all0.reshape(-1)).to(dev)
        self.rep_dev = torch.full((nl, self.NREP * 3), -1, dtype=torch.int32, device=dev)
        self.rep_out_dev = torch.full((nl, self.NREP * 3), -1, dtype=torch.int32, device=dev)
        self.err_dev = torch.zeros(2, dtype=torch.int32, device=dev)
        self.la_stat = torch.zeros(8, dtype=torch.int32, device=dev)
        self.jit_stat = torch.zeros(8, dtype=torch.int32, device=dev)
        self.board_barrier = torch.zeros(1, dtype=torch.int32, device=dev)
        self.la_bar = [torch.zeros(1, dtype=torch.int32, device=dev) for _ in range(nl)]
        self.ce_puller = None
        if self.pull_mode == "ce" or (self.mid_la and self.mid_pull_mode == "ce"):
            try:
                from .pclb_ce_pull import PclbCePuller
            except ImportError:
                from pclb_ce_pull import PclbCePuller
            self.ce_puller = PclbCePuller(
                nl=nl, ep_size=self.R, k_red=self.K, slot_nb=self.slot_nb,
                mirror_ptrs=m_ptrs, dst_ptrs=d_ptrs, device=dev,
                num_streams=self.ce_streams, fake=False,
            )
            self.jit_plan_dev = self.ce_puller.jit_plan_dev
            self.jit_plan_call_dev = self.ce_puller.jit_plan_full_dev
        else:
            self.jit_plan_dev = torch.zeros(nl * 8, dtype=torch.int32, device=dev)
            self.jit_plan_call_dev = self.jit_plan_dev
        self.ce_handles: list = [None] * nl
        self._ce_seen_toks: set[int] = set()
        self._ce_seen_layer_m: set[int] = set()
        self._ce_max_tok: int = 0
        self._ce_is_new_high: bool = False
        self._ce_step_last_h: deque = deque()
        self._last_ce_h: Any = None
        self.jit_barrier_dev = torch.zeros(nl, dtype=torch.int32, device=dev)
        self.jit_g_dev = torch.zeros(nl, e_dim, dtype=torch.int32, device=dev)
        self.jit_split_plan = torch.zeros(nl, self.P, dtype=torch.int32, device=dev)
        self.jit_exp_dir = torch.full((nl, self.NREP), -1, dtype=torch.int32, device=dev)

        cur0 = np.tile(np.array([self.me * self.EH, self.me * self.EH + 1], dtype=np.int32), (nl, 1))
        self.own_cur = torch.from_numpy(cur0).to(dev)
        self.own_cur_flat = self.own_cur.view(-1)
        for b in range(2):
            self.b_dir[b].copy_(self.own_cur.to(torch.int64))

        self.la_empty = torch.empty((0, e_dim), dtype=torch.float32, device=dev)
        self.la_logits_max_m = 4096
        self.la_logits_buf = torch.empty((self.la_logits_max_m, e_dim), dtype=torch.float32, device=dev)

        # 4. Streams & events
        self.la_stream = torch.cuda.Stream(device=dev)
        self.copy_stream = torch.cuda.Stream(device=dev, priority=self.copy_prio)
        self.copy_stream_ptr = int(self.copy_stream.cuda_stream)
        self.war_evt = torch.cuda.Event()
        self.war_evt.record(self.copy_stream)
        self.war_evt_ptr = int(self.war_evt.cuda_event)
        self.hs_ready_evt = [torch.cuda.Event() for _ in range(nl)]
        self.post_moe_evt = [torch.cuda.Event() for _ in range(nl)]
        self.la_done_evt = [torch.cuda.Event() for _ in range(nl)]
        self.jit_plan_evt = [torch.cuda.Event(enable_timing=(self.me == 0)) for _ in range(nl)]
        self.jit_done_evt = [torch.cuda.Event(enable_timing=(self.me == 0)) for _ in range(nl)]
        self._batch_plan_evt = torch.cuda.Event()
        self._batch_done_evt = torch.cuda.Event()
        for ev in self.hs_ready_evt + self.post_moe_evt + self.jit_plan_evt + self.jit_done_evt + [self._batch_plan_evt, self._batch_done_evt]:
            ev.record(self.copy_stream)
        for ev in self.la_done_evt:
            ev.record(self.la_stream)
        self.post_moe_evt_ptrs = [int(ev.cuda_event) for ev in self.post_moe_evt]
        self.la_done_evt_ptrs = [int(ev.cuda_event) for ev in self.la_done_evt]
        self.jit_plan_evt_ptrs = [int(ev.cuda_event) for ev in self.jit_plan_evt]
        self.jit_done_evt_ptrs = [int(ev.cuda_event) for ev in self.jit_done_evt]
        self._batch_plan_evt_ptr = int(self._batch_plan_evt.cuda_event)
        self._batch_done_evt_ptr = int(self._batch_done_evt.cuda_event)
        self._gap_end_evt = torch.cuda.Event(enable_timing=True) if self.me == 0 else None
        self._gap_begin_evt = torch.cuda.Event(enable_timing=True) if self.me == 0 else None
        self._gap_pre0_evt = torch.cuda.Event(enable_timing=True) if self.me == 0 else None
        self._gap_bstart_evt = torch.cuda.Event(enable_timing=True) if self.me == 0 else None
        self._gap_bend_evt = torch.cuda.Event(enable_timing=True) if self.me == 0 else None
        self._gap_sample_next = False
        self._gap_sample_ready = False
        self._gap_b_ready = False
        self._post_end_t = 0.0
        self._gap_cpu_ms = 0.0
        self._gap_cpu_n = 0
        assert self.war_evt_ptr != 0 and all(self.post_moe_evt_ptrs) and all(self.la_done_evt_ptrs)
        assert all(self.jit_plan_evt_ptrs) and all(self.jit_done_evt_ptrs)
        assert self._batch_plan_evt_ptr != 0 and self._batch_done_evt_ptr != 0

        # 5. Compile & warm up CUDA + CUTLASS/CuTe kernels (sm_100a SASS; skip unused legacy mods in exact_async!)
        self.route_v2_mod = get_pclb_route_v2_mod()
        self.la_mod = None if self._is_exact_async else get_pclb_la_mod(self.R, self.E, self.topk)
        self.la_cnt_v2_mod = None if self._is_exact_async else get_pclb_la_cnt_v2_mod(self.E, self.topk)
        self.jit_mod = None if self._is_exact_async else get_pclb_jit_mod(self.R, self.E, self.topk)
        self.late_scratch = torch.zeros(self.E, dtype=torch.int32, device=dev)
        self.late_bar = torch.zeros(1, dtype=torch.int32, device=dev)
        self.late_bar_v5 = torch.zeros(2, dtype=torch.int32, device=dev)
        self._route_mode_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        self.split_exact = torch.zeros(self.E, dtype=torch.int32, device=dev)
        self.late_blk_hist = torch.zeros(32 * self.E, dtype=torch.int32, device=dev)
        self.late_blk_quota = torch.zeros(32 * self.NREP, dtype=torch.int32, device=dev)
        self._v5_single_route = int(g("VLLM_PCLB_SINGLE_ROUTE_V5", "1")) != 0
        self._v5_mtile_arg = self.mtile_mode & 1
        self._v5_skip_nonpaced_ema = int(g("VLLM_PCLB_V5_SKIP_NONPACED_EMA", "1")) != 0
        self.late_mod = get_pclb_late_v3_mod(self.R, self.E) if (self.rep_scale > 1 and not self._is_exact_async) else None
        self.late_route_mod = (
            get_pclb_late_route_v4_mod(self.R, self.E)
            if (self.rep_scale > 1 and (not self._is_exact_async or not self._v5_single_route))
            else None
        )
        _want_whole_bf = int(g("VLLM_PCLB_WHOLE_BF", "1")) != 0
        self.late_single_v5_mod = (
            get_pclb_late_route_single_v5_mod(self.R, self.E)
            if (self._is_exact_async and self.rep_scale > 1 and self.ea_exact_route and self._v5_single_route)
            else None
        )
        self._ea_whole_bf_solver = (self.late_single_v5_mod is not None) and _want_whole_bf
        self._ea_whole_bf = (self.late_single_v5_mod is not None) and _want_whole_bf and self.ea_exact_route
        self.ea_hybrid_mtiles = max(1, min(255, int(g("VLLM_PCLB_HYBRID_MTILES", "1"))))
        self._run_table_local = self.late_single_v5_mod.run_table_local if self.late_single_v5_mod is not None else None
        self._run_single_weyl_local = (
            self.late_single_v5_mod.run_single_weyl_local
            if self.late_single_v5_mod is not None else None
        )
        self._run_single_weyl_local_cal = (
            getattr(self.late_single_v5_mod, "run_single_weyl_local_cal", None)
            if self.late_single_v5_mod is not None else None
        )
        self._ce_wait_stream = self.ce_puller.wait_stream_fast if self.ce_puller is not None else None
        self._ea_fast_single = bool(
            self._is_exact_async
            and (self._run_single_weyl_local is not None)
            and self.ea_exact_route
        )
        self._home_phys_map = torch.tensor(
            [(e // self.EH) * self.LP + (e % self.EH) for e in range(self.E)],
            dtype=torch.int32, device=dev,
        )
        if self._ea_whole_bf:
            self.split_dev[:, : self.E].copy_(self._home_phys_map.unsqueeze(0))
        self._ce_last_m_hs = -1
        self.late_dp_route_mod = (
            get_pclb_late_dp_route_v4_mod(self.R, self.E)
            if (self.rep_scale == 1 and self.split_mode == "dp_true")
            else None
        )
        self._ea_fast_dp = bool(
            self._is_exact_async
            and (self.rep_scale == 1)
            and self.ea_exact_route
            and (self.late_dp_route_mod is not None)
        )
        self.exact_async_mod = get_pclb_exact_async_mod(self.R, self.E) if self._is_exact_async else None
        self._empty_ids2d = torch.empty((0, self.topk), dtype=torch.int32, device=dev)
        self._cur_all_v = [self.cur_all_flat[l * self.NREP : (l + 1) * self.NREP] for l in range(nl)]
        _w_ids2d = torch.zeros((1, self.topk), dtype=torch.int32, device=dev)
        _w_sp = torch.zeros(self.P, dtype=torch.int32, device=dev)
        _w_cnt = torch.zeros(self.P, dtype=torch.int32, device=dev)
        self.route_v2_mod.run_plan(_w_ids2d, _w_sp, _w_cnt, None, self.LP, self.EH, self.E, 1, 0, 1, 0)
        if self.late_mod is not None:
            self.late_mod.run(
                _w_ids2d.view(-1), self.board_ptrs, _w_sp, self.split_exact,
                self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                None, None, None, None, 0.0, 1, self.topk, 0, 1, 0, 0, self.NL, 0,
                self.late_block_m, 1, 1, self.mtile_mode, 0,
            )
            self.route_v2_mod.run_exact(_w_ids2d.view(-1), self.split_exact, self.late_blk_quota, self.LP, self.EH, self.E, self.NREP, 0)
        if self.late_route_mod is not None:
            self.late_route_mod.run_fused(
                _w_ids2d, self.board_ptrs, _w_sp, self.split_exact,
                self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                None, None, None, None, 0.0, 0, 1, 0, 0, self.NL, 0,
                self.late_block_m, 1, 1, self.mtile_mode, 0, 0,
            )
            self.late_route_mod.run_fused_local(
                _w_ids2d, self._cur_all_v[0], self.split_exact,
                self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                self._route_mode_dev, None, None, 0.0,
                self.late_block_m, 1, 1, self.mtile_mode, 0,
            )
        if self.late_single_v5_mod is not None:
            self._run_single_weyl_local(
                _w_ids2d, self._cur_all_v[0], self.split_exact,
                self.late_scratch, self.late_bar_v5,
                None, None, 0.0,
                self.late_block_m, 1, self._v5_weyl_iters, self._v5_mtile_arg, 0,
            )
            if self._run_single_weyl_local_cal is not None and self.mid_la:
                _w_cal_tr = torch.zeros((self.mid_m_local, self.topk), dtype=torch.int32, device=dev)
                self._run_single_weyl_local_cal(
                    _w_ids2d, self._cur_all_v[0], self.split_exact,
                    self.late_scratch, self.late_bar_v5,
                    None, None, 0.0,
                    self.late_block_m, 1, self._v5_weyl_iters, self._v5_mtile_arg, 0,
                    _w_cal_tr, 0, 1, self.mid_m_local,
                )
            if self._ea_whole_bf or self.roof_static_bypass:
                _w_pmap = self._home_phys_map if self.roof_static_bypass else self.split_dev[0]
                self.late_single_v5_mod.run_table_local(_w_ids2d, _w_pmap, None, 0)
                self.late_single_v5_mod.run_table_local(_w_ids2d, _w_pmap, _w_cnt, 0)
        if self.late_dp_route_mod is not None:
            self.late_dp_route_mod.run_fused_dp(
                _w_ids2d, self.board_ptrs, _w_sp, self.split_exact,
                self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                None, None, None, 0.0, 0, 1, 0, self.me, 0, self.NL, 0x7FFFFFFE, 0,
                self.block_m, self.min_quota, 1, 0, 0, 0,
            )
            self.own_board[self._dp_ep0 :].zero_()
        # Pre-slice per-layer tensor views ONCE at init (eliminates ~250 PyTorch view allocations/step!)
        self._split_v = [self.split_dev[l] for l in range(nl)]
        self._cnt_v = [self.cnt_dev[l] for l in range(nl)]
        self._ghist_v = [self.ghist_dev[l] for l in range(nl)]
        self._true_ema_v = [self.true_hist_ema[l] for l in range(nl)] if self._use_true_ema else [None] * nl
        self._rep_v = [self.rep_dev[l] for l in range(nl)]
        self._rep_out_v = [self.rep_out_dev[l] for l in range(nl)]
        self._jit_g_v = [self.jit_g_dev[l] for l in range(nl)]
        self._jit_sp_v = [self.jit_split_plan[l] for l in range(nl)]
        self._jit_ed_v = [self.jit_exp_dir[l] for l in range(nl)]
        self._conf_S_v = [self.conf_S[l] for l in range(nl)] if self.donor_mode >= 2 else [None] * nl
        self._conf_tail_v = [self.conf_tail[l] for l in range(nl)] if self.donor_mode >= 2 else [None] * nl
        self._dual_q12_v = [self.dual_q12[l] for l in range(nl)] if self.dual_on else [None] * nl
        self._conf_far_p_v = [self.conf_far_p[l] for l in range(nl)] if self.dual_on else [None] * nl
        if self.la_cnt_v2_mod is not None:
            _w_log = torch.zeros((8, self.E), dtype=torch.float32, device=dev)
            _w_c = torch.zeros(self.E, dtype=torch.int32, device=dev)
            _w_dn = torch.zeros(1, dtype=torch.int32, device=dev)
            _w_bar = torch.zeros(1, dtype=torch.int32, device=dev)
            self.la_cnt_v2_mod.run(_w_log, self.bias[0], _w_c, _w_c if self.dual_on else None, _w_dn, _w_bar, None, 0, 1, int(self.dual_on), 8, self.score_act[0], 8)
        self.la_gemm_backend = (
            "none"
            if self._is_exact_async
            else ("inline" if self.la_mode == "inline" else jitrep_la_gemm_warmup(self.gate_wt[0], self.la_logits_buf, num_sms=self.la_sms))
        )

        self._begin_cfg = torch.zeros(33, dtype=torch.int64)
        self._begin_cfg_np = self._begin_cfg.numpy()
        self._la_cfg = torch.zeros(18, dtype=torch.int64)
        self._la_cfg_np = self._la_cfg.numpy()
        self._after_cfg = torch.zeros(25, dtype=torch.int64)
        self._after_cfg_np = self._after_cfg.numpy()
        self._ea_cfg = torch.zeros(24, dtype=torch.int64)
        self._ea_cfg_np = self._ea_cfg.numpy()
        self._use_ce = (self.pull_mode == "ce") and (self.ce_puller is not None)
        self._mid_use_ce = bool(self.mid_la and (self.mid_pull_mode == "ce") and (self.ce_puller is not None))
        # batch_end (128-CTA idle-SM pull, ce_mode=0) keeps a pure-HBM jit_plan when only mid-chunk uses CE
        self.jit_plan_batch_dev = (
            self.jit_plan_call_dev if (self._use_ce or self.ce_puller is None)
            else torch.zeros(nl * 8, dtype=torch.int32, device=dev)
        )
        self._mid_range = bool(self._mid_use_ce and self.mid_gpu_flags and self.mid_post_moe)
        self._mid_commit = bool(
            self._mid_range and self.mid_commit_req == "lockfree" and self.rep_scale > 1 and self._ea_fast_single
        )

        self._ea_base_mtile = (
            (self.mtile_mode & 1)
            | (2 if self.ea_exact_route else 0)
            | ((4 | (self.ea_hybrid_mtiles << 8)) if self._ea_whole_bf_solver else 0)
            | (64 if self.o1_plan else 0)
        )
        if self.exact_async_mod is not None:
            ec0 = self._ea_cfg_np
            ec0[0], ec0[2], ec0[3] = self.me, self.NL, self.num_tensors
            ec0[6] = 0 if (self.rep_scale > 1 or self.ea_exact_route) else 1
            ec0[8] = self._ea_base_mtile
            ec0[9], ec0[10], ec0[11] = self.ea_block_m, self.ea_min_quota, WF_ITERS
            ec0[12], ec0[13], ec0[14], ec0[15] = self.max_new_rk, self.max_fanout, self.ea_prune_cost, self.ea_prune_floor
            ec0[16], ec0[17], ec0[18], ec0[19] = self.dp_spin_us, int(self._use_ce), self.pull_blocks, self.copy_stream_ptr
            ec0[23] = 0
            # Warmup JIT module on local dummy buffers (dp_mode=0, allow_copy=0, zero side effects!)
            _ec_w = self._ea_cfg.clone()
            _ec_w[6] = 0
            _ec_w[7] = 0
            _ec_w[20] = 0
            _ec_w[21] = 0
            _ec_w[23] = 0
            _w_cur = torch.full((self.NL * self.K,), -1, dtype=torch.int32, device=dev)
            _w_all = torch.full((self.NL * self.NREP,), -1, dtype=torch.int32, device=dev)
            if (not self.batch_end) and hasattr(self.exact_async_mod, "run_post_moe"):
                _w_ema = torch.zeros(self.E, dtype=torch.float32, device=dev)
                self.exact_async_mod.run_post_moe(
                    self.board_ptrs, _w_cnt, _w_sp, _w_ema, _w_cur, _w_all,
                    self.jit_plan_call_dev, self.jit_barrier_dev, self.jit_stat, None,
                    self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev, _ec_w, 0.70,
                    None, None,
                )
            if self.batch_end:
                _w_cnt_all = torch.zeros((self.NL, self.P), dtype=torch.int32, device=dev)
                _w_sp_all = torch.zeros((self.NL, self.P), dtype=torch.int32, device=dev)
                _w_ema_all = torch.zeros((self.NL, self.E), dtype=torch.float32, device=dev)
                _w_jp = torch.zeros_like(self.jit_plan_call_dev)
                _ec_b = _ec_w.clone()
                _ec_b[1] = self.active_layers
                _ec_b[7] = 1
                _ec_b[17] = 0
                _ec_b[18] = self.batch_pull_blocks
                self.exact_async_mod.run_batch_end(
                    self.board_ptrs, _w_cnt_all, _w_sp_all, _w_ema_all, _w_cur, _w_all,
                    _w_jp, self.jit_barrier_dev, self.jit_stat, None,
                    self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev, _ec_b, 0.70,
                )
            self.copy_stream.synchronize()
            self.jit_stat.zero_()
        self._mid_wait_evt: list[int] = [0] * nl
        self._mid_ce_h: list[Any] = [None] * nl
        self._mid_step_ce_h: deque = deque()
        self._mid_last_ce_h: Any = None
        self._mid_post_pending: list[Optional[tuple[int, int, int, int]]] = [None] * nl
        self._mid_use_safe = False
        self._mid_src_to_ckpt: list[int] = [-1] * nl
        self._mid_ckpts: list[tuple[int, int, torch.Tensor, Optional[torch.Tensor], int, int, int]] = []
        self._mid_det_last = min(self.mid_det_layers, self.active_layers) - 1
        self._mid_l_min = self.active_layers
        self._mid_host_shift = False
        self._mid_host_shift_cnt = 0
        self._prev_sched_toks: Optional[dict] = None
        self._mid_cal_buf = 0
        self._mid_cal_epoch = 0
        self._dp_turn_cpu = torch.zeros(1, dtype=torch.int32)
        self.mid_la_mod = None
        self._mid_stat: Optional[torch.Tensor] = None
        self._mid_shift_flag_one: Optional[torch.Tensor] = None
        if self.mid_la:
            self.mid_la_mod = get_pclb_mid_la_mod(self.R, self.E, self.topk)
            self._mid_H = int(self.gate_wt[0].shape[0])
            self._mid_x_buf = torch.zeros((2, self.mid_rows, self._mid_H), dtype=torch.bfloat16, device=dev)
            self._mid_shift_flag = torch.zeros(1, dtype=torch.int32, device=dev)
            self._mid_shift_flag_one = torch.ones(1, dtype=torch.int32, device=dev)
            # [0..7] v6.8-C stats, [8]=o1 vetoed by router snapshot, [9]=o1 planned (C), [10..11] spare
            self._mid_stat = torch.zeros(12, dtype=torch.int32, device=dev)
            self._mid_pre_evts: list[torch.cuda.Event] = []
            self._mid_done_evts: list[torch.cuda.Event] = []
            # (B) TP-local partial histograms [kMidMaxTgt=20, n_part=8, 2, E] (stream-ordered on copy_stream)
            self._mid_n_part = (self.mid_rows // self.mid_m_local) if self.mid_local else 0
            self._mid_local_part = (
                torch.zeros(20 * 8 * 2 * self.E, dtype=torch.int32, device=dev) if self.mid_local else None
            )
            self._mid_cs_evt = torch.cuda.Event()
            # (C) lock-free commit state: cst[NL], pend[NL, 4], publish stats[4]
            self._mid_cst = torch.zeros(nl, dtype=torch.int32, device=dev)
            self._mid_pend = torch.zeros(nl * 4, dtype=torch.int32, device=dev)
            self._mid_cm_stat = torch.zeros(4, dtype=torch.int32, device=dev)
            self._mid_landed_ptr = int(self.ce_puller.mflag_dev) if self._mid_range else 0
            self._mid_ck_h: list[tuple[int, Any]] = []
            self._mid_wait_l: list[Any] = [None] * nl
            self._mid_cfg = torch.zeros(37, dtype=torch.int64)
            self._mid_cfg_np = self._mid_cfg.numpy()
            mc0 = self._mid_cfg_np
            mc0[0], mc0[3], mc0[4] = self.me, self.NL, self.num_tensors
            mc0[6], mc0[7] = self._mid_H, self.mid_rows
            mc0[11], mc0[12], mc0[13], mc0[14] = self._ea_base_mtile, self.ea_block_m, self.ea_min_quota, self._v5_weyl_iters
            mc0[15], mc0[16], mc0[17] = self.mid_max_swaps, self.mid_gain, self.mid_pull_blocks
            mc0[19], mc0[23], mc0[24], mc0[26] = self.copy_stream_ptr, 1000, (0 if self.mid_local else 1), self.max_fanout
            mc0[27] = int(self.mid_calib)
            mc0[29] = int(self._mid_use_ce)
            mc0[31] = self._mid_n_part
            mc0[32] = int(self._mid_commit)
            mc0[33] = int(self._mid_local_part.data_ptr()) if self._mid_local_part is not None else 0
            mc0[34] = self._mid_landed_ptr
            mc0[35] = int(self._mid_cst.data_ptr()) if self._mid_commit else 0
            mc0[36] = int(self._mid_pend.data_ptr()) if self._mid_commit else 0
            # (C) router commit cfg: [0]=NL,[1]=pub,[2]=read,[3]=ep,[4]=cst,[5]=landed,[6]=pend,[7]=stat,[8]=boards,[9]=own
            self._cm_cfg = torch.zeros(10, dtype=torch.int64)
            self._cm_cfg_np = self._cm_cfg.numpy()
            cm0 = self._cm_cfg_np
            cm0[0], cm0[1], cm0[2], cm0[3] = self.NL, -1, -1, 1
            if self._mid_commit:
                cm0[4], cm0[5], cm0[6] = int(self._mid_cst.data_ptr()), self._mid_landed_ptr, int(self._mid_pend.data_ptr())
                cm0[7], cm0[8], cm0[9] = int(self._mid_cm_stat.data_ptr()), int(self.board_ptrs.data_ptr()), int(self.own_board.data_ptr())
            self._run_single_weyl_commit = (
                getattr(self.late_single_v5_mod, "run_single_weyl_commit", None)
                if self.late_single_v5_mod is not None else None
            )
            if self._mid_commit and self._run_single_weyl_commit is None:
                self._mid_commit = False
                mc0[32], mc0[35], mc0[36] = 0, 0, 0
            self._mid_cal_cfg = torch.zeros(12, dtype=torch.int64)
            self._mid_cal_cfg_np = self._mid_cal_cfg.numpy()
            cc0 = self._mid_cal_cfg_np
            cc0[0], cc0[2], cc0[3] = self.me, self.active_layers, self.NL
            cc0[6], cc0[7], cc0[8], cc0[9] = self.mid_rows, 1000, (0 if self.mid_local else 1), self.copy_stream_ptr
            # (D) async calib: low-priority stream + cnt snapshot (calib no longer extends the inter-step gap)
            self._cal_stream = torch.cuda.Stream(device=dev, priority=0) if self.mid_cal_async else None
            self._cal_stream_ptr = int(self._cal_stream.cuda_stream) if self._cal_stream is not None else 0
            self._cal_cnt_snap = torch.zeros_like(self.cnt_dev) if self.mid_cal_async else None
            self._cal_snap_evt = torch.cuda.Event()
            self._cal_done_evt = torch.cuda.Event()
            self._cal_pending = False
            for l_src in range(self.mid_start_layer, self.active_layers - 2, self.mid_stride):
                l_lo = l_src + 2
                n_tgt = min(self.mid_stride, self.active_layers - l_lo)
                if n_tgt <= 0:
                    break
                w_pk = torch.stack([self.gate_wt[l].t().contiguous() for l in range(l_lo, l_lo + n_tgt)], dim=0).contiguous()
                b_pk = (
                    torch.stack([self.bias[l] for l in range(l_lo, l_lo + n_tgt)], dim=0).contiguous()
                    if self.bias[l_lo] is not None else None
                )
                pe = torch.cuda.Event()
                de = torch.cuda.Event()
                pe.record(self.copy_stream)
                de.record(self.copy_stream)
                self._mid_pre_evts.append(pe)
                self._mid_done_evts.append(de)
                ci = len(self._mid_ckpts)
                self._mid_src_to_ckpt[l_src] = ci
                self._mid_ckpts.append((l_lo, n_tgt, w_pk, b_pk, self.score_act[l_lo], int(pe.cuda_event), int(de.cuda_event)))
            assert len(self._mid_ckpts) <= 64, "too many mid checkpoints for 64 ckpt-done flags"
            if self._mid_ckpts:
                self._mid_l_min = self._mid_ckpts[0][0]
                cc0[1] = self._mid_l_min
            # Verify unused board region fits v6.9.2 Top-2k + commit snapshot layout (64 + 80*E + 5*NL <= 4*NL*E)
            assert (64 + 80 * self.E + 5 * self.NL) <= (4 * self.NL * self.E), "board region too small for mid_la"
            # Local zero-side-effect JIT warmup (shift_flag=0, peer_sync=0)
            self.mid_la_mod.run_check_shift(
                self.board_ptrs, self.cnt_dev, self.true_hist_ema, self._mid_shift_flag, self._mid_stat,
                self.me, min(self.mid_det_layers, self.active_layers), 1, 20000, 0, self.mid_sh_thr, 0,
            )
            self._mid_shift_flag.zero_()
            if self._mid_ckpts:
                _l0, _nt, _wp, _bp, _sa, _pep, _dep = self._mid_ckpts[0]
                self.mid_la_mod.run_mid_gather_x(
                    self._mid_x_buf[0], self._mid_x_buf[1], self._mid_shift_flag,
                    self.mid_rows, self._mid_H, self.mid_rows, 0, 1, self._mid_H,
                )
                _mcw = self._mid_cfg.clone()
                _mcw[1], _mcw[2], _mcw[5], _mcw[8], _mcw[9] = _l0, _nt, self.mid_rows, 0, 1
                _mcw[10], _mcw[18], _mcw[20], _mcw[21] = self.mid_rows * self.topk, _sa, _pep, _dep
                _mcw[22], _mcw[24], _mcw[25], _mcw[28] = 1, 0, self._mid_H, 1
                _mcw[29], _mcw[30], _mcw[34] = 0, 1, 0
                self.mid_la_mod.run_mid_post_moe(
                    self._mid_x_buf[0], _wp, _bp, self.board_ptrs, self.own_board,
                    self._conf_la_flat[0], self._mid_shift_flag, self.own_cur_flat, self.cur_all_flat,
                    self.jit_plan_call_dev, self._mid_stat, None, self.dual_q12, self.conf_S, self.conf_tail,
                    self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev, _mcw,
                )
                if self._mid_use_ce:
                    _mcw[21], _mcw[29], _mcw[30] = 0, 1, 1
                    self.mid_la_mod.run_mid_post_moe(
                        self._mid_x_buf[0], _wp, _bp, self.board_ptrs, self.own_board,
                        self._conf_la_flat[0], self._mid_shift_flag, self.own_cur_flat, self.cur_all_flat,
                        self.jit_plan_call_dev, self._mid_stat, None, self.dual_q12, self.conf_S, self.conf_tail,
                        self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev, _mcw,
                    )
                if self._mid_commit:
                    # Router commit variant JIT warmup: pub/read = -1 -> pure Weyl route of a 1-token dummy batch
                    _w_ids_cm = torch.zeros((1, self.topk), dtype=torch.int32, device=dev)
                    _cmw = self._cm_cfg.clone()
                    _cmw[1], _cmw[2] = -1, -1
                    self._run_single_weyl_commit(
                        _w_ids_cm, self._cur_all_v[0], self.split_exact, self.late_scratch, self.late_bar_v5,
                        None, None, 0.0, self.late_block_m, 1, self._v5_weyl_iters, self._v5_mtile_arg, 0,
                        None, 0, 1, 0, _cmw,
                    )
                _ccw = self._mid_cal_cfg.clone()
                _ccw[4], _ccw[5], _ccw[8], _ccw[10] = 0, 1, 0, 0
                self.mid_la_mod.run_calib_update(
                    self.board_ptrs, self.conf_ptrs, self.cnt_dev, self._mid_shift_flag,
                    self.conf_J, self.conf_cnt, self.conf_dJ, self.conf_S, self.conf_tail,
                    self.dual_ema, self.dual_q12, self.dual_scalars, self._mid_stat,
                    _ccw, self.conf_shrink, self.conf_decay, self.conf_decay_hi,
                )
            torch.cuda.synchronize(dev)
            if self._mid_use_ce:
                self.jit_plan_call_dev.zero_()
                if self._mid_range:
                    self.ce_puller.mid_flags_dev.zero_()
                torch.cuda.synchronize(dev)
            self._mid_stat.zero_()
            self._mid_cst.zero_()
            self._mid_cm_stat.zero_()
            self.own_board[HDR_WORDS : HDR_WORDS + 64 + 80 * self.E + 5 * self.NL].zero_()
        self._ea_pending = [False] * nl
        self._ea_layer_je = [0] * nl
        self._ea_ce_handles: list[Any] = [None] * nl
        self._ea_step_ce_h: deque = deque()
        self._ea_last_ce_h: Any = None
        self._ea_batch_pending = False
        self._is_inline = self.la_mode == "inline"
        self._is_after = self.la_mode == "after"
        self._use_safe_step = False
        self._main_stream = torch.cuda.current_stream(dev)
        self._main_stream_ptr = int(self._main_stream.cuda_stream)
        self.ce_tail_skip = 0 if self.batch_end > 0 else max(0, int(g("VLLM_PCLB_CE_TAIL_SKIP", "3" if self.ce_end_drain else "0")))
        if self.ce_tail_skip >= nl - 1:
            self.ce_tail_skip = 0
        self.pace_skip = (
            (self.batch_end == 0)
            and (int(g("VLLM_PCLB_PACE_SKIP", "1")) != 0)
            and (self.pace_stride > 1 or self.ce_tail_skip > 0)
        )
        self.pace_l0 = (
            (self.la_pos in ("post_moe", "exact_async"))
            and (int(g("VLLM_PCLB_PACE_L0", "1")) != 0)
        )
        self._ea_skip_launch = (
            self._is_exact_async
            and self.ea_exact_route
            and (self.batch_end == 0)
            and (int(g("VLLM_PCLB_EA_SKIP_LAUNCH", "1")) != 0)
        )
        self._pace_cut = min(nl - self.ce_tail_skip, self.active_layers)
        self._pace_allow_bool: list[list[bool]] = []
        self._pace_skip_idx: list[Optional[torch.Tensor]] = []
        if self.pace_skip:
            ps = self.pace_stride
            cut = self._pace_cut
            for ph in range(ps):
                if self.pace_l0:
                    allow = [(l < cut) and (((l + ph) % ps) == 0) for l in range(nl)]
                else:
                    allow = [
                        (l < self.active_layers) and ((l == 0) or ((l < cut) and (((l + ph) % ps) == 0)))
                        for l in range(nl)
                    ]
                self._pace_allow_bool.append(allow)
                sk = [l for l in range(0 if self.pace_l0 else 1, self.active_layers) if not allow[l]]
                self._pace_skip_idx.append(
                    torch.tensor(sk, dtype=torch.int64, device=dev) if sk else None
                )
        self._step_allow_copy: Optional[list[bool]] = None
        self._step_do_conf = False
        self._ce_is_unseen_tok = False
        self._post_decode_safe_rem = 0
        self.log_every = max(0, int(g("VLLM_PCLB_LOG_EVERY", "0")))
        # Diagnostics: GPU-event stall probe + nsys cudaProfilerApi window (both default OFF, zero cost when off)
        _ps = g("VLLM_PCLB_PROF_STEPS", "")
        self.prof_lo, self.prof_hi = (int(_ps.split(":")[0]), int(_ps.split(":")[1])) if ":" in _ps else (-1, -1)
        self.prof_ranks = {int(x) for x in g("VLLM_PCLB_PROF_RANKS", "0").split(",") if x.strip()}
        self._prof_on = False
        self._prof_pushed = False
        self._probe = None
        if int(g("VLLM_PCLB_STALL_PROBE", "0")) != 0 and self._is_exact_async:
            try:
                from .pclb_probe import PclbStallProbe
            except ImportError:
                from pclb_probe import PclbStallProbe
            self._probe = PclbStallProbe(self, g("VLLM_PCLB_PROBE_DIR", "/dev/shm/ziqi-vllm-pclb/dsa_topk/pclb_probe"))
        if self._use_ce or self._mid_use_ce:
            _install_ce_drain_hooks()
        self._step_t0 = 0.0
        self._cpu_step_ms = 0.0
        self._cpu_drain_ms = 0.0
        self._pclb_py_ms = 0.0
        self._cpu_steps = 0
        # Pre-populate invariant fields of _after_cfg_np ONCE (eliminates 17 numpy writes/layer!)
        ac0 = self._after_cfg_np
        ac0[0], ac0[2], ac0[3] = self.me, self.NL, self.num_tensors
        ac0[6], ac0[7], ac0[8] = self.keep_q, self.block_m, self.min_quota
        ac0[9], ac0[10], ac0[11], ac0[12], ac0[13], ac0[14] = 0, WF_ITERS, self.plan_mode_packed, 1, self.donor_mode, 0
        ac0[16], ac0[17], ac0[19] = self.la_spin_us, self.pull_blocks, self.copy_stream_ptr
        ac0[24] = self.prune_cost_packed

        self.board_epoch = 0
        self.jit_epoch = 0
        self.conf_epoch = 0
        self.conf_prev_epoch = 0
        self.conf_buf_cur = 0
        self.conf_m_save = 0
        self.conf_row_stride = 1
        self.zg_steps = 0
        self.zg_prev_tok = 0
        self.zg_prev_scale = 0
        self.has_prev = False
        self.ntok_prev_board = 0
        self.step_active = False
        self._prev_was_extend = False
        self.tok_step = 0
        self.la_rows = 0
        self.la_scale = 0
        self.decode_steps_since_sync = 0
        self.decode_tok_accum = 0
        self.la_pending = [False] * nl
        self.jit_plan_pending = [False] * nl
        self.jit_pending = [False] * nl
        self._la_deferred: list[Optional[torch.Tensor]] = [None] * nl
        self.n_prefill = 0
        self.n_decode = 0
        try:
            from .pclb_timeline import PclbTimelineRecorder
        except ImportError:
            from pclb_timeline import PclbTimelineRecorder
        self._tl = PclbTimelineRecorder(
            engine="vllm", rank=self.me, R=self.R, E=self.E, NL=self.NL,
            early_pull=self.early_pull, rep_scale=self.rep_scale,
            pull_blocks=self.pull_blocks, slot_bytes=sum(self.slot_nb), dev=dev,
        )

        # Free unused EPLB staging buffer (~1.94 GB on Inkling) & temporary allocator slabs before KV profiling!
        for _ms in eplb_state.model_states.values():
            if getattr(_ms, "expert_buffer", None):
                _ms.expert_buffer.clear()
        gc.collect()
        torch.cuda.empty_cache()

        torch.cuda.synchronize(dev)
        dist.barrier(group=self.grp_ep)
        if self.me == 0:
            logger.info(
                "VLLM_PCLB v6.9.2 installed: R=%d E=%d K=%d (s=%d, LP=%d) NL=%d(act=%d) pull=%s batch_end=%d(pb=%d,prio=%d,o1=%d[sw=%d,hm=%d]) mid_la=%d(cal=%d,pm=%d,mp=%s,L%dR%dC%dD%d,ck=%d,turn=%.2f,cos=%.2f,st=%d,sw=%d,g=%d,pb=%d) gemm=%s la_mode=%s la_pos=%s pace=%d roof(min_tok=%d,st_byp=%d) weyl_it=%d wbf=%d late_bm=%d rep_scale=%d min_q=%d prune=%d(fl=%d) ea_rt=%d in %.2fs",
                self.R, self.E, self.topk, self.K, self.LP, self.NL, self.active_layers, self.pull_mode,
                self.batch_end, self.batch_pull_blocks, self.copy_prio, self.o1_plan, self.o1_max_swaps, self.ea_hybrid_mtiles,
                self.mid_la, int(self.mid_calib), int(self.mid_post_moe), self.mid_pull_mode,
                int(self.mid_local), int(self._mid_range), int(self._mid_commit), int(self.mid_cal_async), len(self._mid_ckpts), self.mid_turnover_thr, self.mid_sh_thr, self.mid_stride, self.mid_max_swaps, self.mid_gain, self.mid_pull_blocks,
                self.la_gemm_backend, self.la_mode, self.la_pos, self.pace_stride,
                self.roof_min_tokens, int(self.roof_static_bypass), self._v5_weyl_iters,
                int(self._ea_whole_bf_solver), self.late_block_m, self.rep_scale,
                self.min_quota,
                self.ea_prune_cost if self._is_exact_async else self.prune_cost,
                self.ea_prune_floor, int(self.ea_exact_route), time.perf_counter() - t0,
            )
        atexit.register(self._log_summary)

    def _log_summary(self):
        try:
            if getattr(self, "_probe", None) is not None:
                self._probe.harvest()
                self._probe.flush()
            ce_s = f" ce={self.ce_puller.stats_dict()}" if self.ce_puller is not None else ""
            if self.ce_puller is not None:
                self.ce_puller.close()
            err = self.err_dev.cpu().tolist()
            st = self.jit_stat.cpu().tolist()[:6]
            logger.info(
                "VLLM_PCLB summary rank=%d R=%d E=%d K=%d NL=%d gemm=%s pull=%s prefill=%d decode=%d bypass=%d err=%s stat=%s%s",
                self.me, self.R, self.E, self.topk, self.NL, self.la_gemm_backend, self.pull_mode,
                self.n_prefill, self.n_decode, self.n_static_bypass, err, st, ce_s,
            )
        except Exception:
            pass

    def _snap_decode_split(self) -> None:
        """For giant-expert models (>=40MB/expert, e.g., Inkling 57MB), eliminate fractional splits
        during memory-bound decode so no expert loads 2x 57MB weight matrices from HBM."""
        if self._ea_whole_bf:
            return
        if self.decode_snap == "off":
            return
        if self.decode_snap == "zero":
            self.split_dev.zero_()
            return
        s = self.split_dev
        thr = s >> 10
        alt = s & 1023
        snapped = torch.where(thr >= (1 << 16), ((1 << 17) << 10) | alt, torch.zeros_like(s))
        s.copy_(snapped)

    def begin_step(self, num_tokens: int, is_extend: bool, batch_toks: Optional[dict] = None) -> None:
        if torch.cuda.is_current_stream_capturing():
            self.step_active = False
            return
        if not is_extend:
            was_ext = self._prev_was_extend
            self._prev_was_extend = False
            self._prev_sched_toks = None
            self._mid_host_shift = False
            self.step_active = False
            if was_ext:
                self._post_end_t = 0.0
                self._gap_sample_next = False
                if self._is_exact_async:
                    if self.ce_puller is not None:
                        main_cur = torch.cuda.current_stream(self.dev)
                        main_cur_ptr = int(main_cur.cuda_stream)
                        self.ce_puller.wait_all_issued()
                        for _l in range(self.NL):
                            _h = self._ea_ce_handles[_l]
                            if _h is not None:
                                self.ce_puller.wait_stream_fast(main_cur_ptr, _h[1], _h[2])
                                self._ea_ce_handles[_l] = None
                            _mh = self._mid_ce_h[_l]
                            if _mh is not None:
                                self.ce_puller.wait_stream_fast(main_cur_ptr, _mh[1], _mh[2])
                                self._mid_ce_h[_l] = None
                        self._ea_step_ce_h.clear()
                        self._ea_last_ce_h = None
                        self._mid_step_ce_h.clear()
                        self._mid_last_ce_h = None
                    torch.cuda.current_stream(self.dev).wait_stream(self.copy_stream)
                    self._ea_pending = [False] * self.NL
                    self._ea_batch_pending = False
                    if self.mid_la:
                        self._mid_wait_evt = [0] * self.NL
                        self._mid_post_pending = [None] * self.NL
                elif self.ce_puller is not None:
                    self.ce_puller.wait_all_issued()
                    self._ce_step_last_h.clear()
                self._snap_decode_split()
            self._post_decode_safe_rem = 2
            self.n_decode += 1
            self.decode_steps_since_sync += 1
            self.decode_tok_accum += int(num_tokens)
            if self.decode_interval > 0 and self.decode_steps_since_sync >= self.decode_interval:
                self._refresh_decode()
            return

        self._step_t0 = time.perf_counter()
        self.n_prefill += 1
        was_ext = self._prev_was_extend
        self.step_active = True
        self._prev_was_extend = True
        self.tok_step = int(num_tokens)
        main = torch.cuda.current_stream(self.dev)
        self._main_stream = main
        self._main_stream_ptr = int(main.cuda_stream)
        self._ce_is_new_high = self.tok_step > self._ce_max_tok
        self._ce_tok_key = self.tok_step if _MEGA_TO_IDX else (self.tok_step >> 9)
        self._ce_is_unseen_tok = (self._ce_tok_key not in self._ce_seen_toks)
        post_dec_safe = self._post_decode_safe_rem > 0
        if post_dec_safe:
            self._post_decode_safe_rem -= 1
        self._use_safe_step = (
            self.ce_mode == "safe"
            or self.n_prefill <= self.ce_warm_steps
            or self._ce_is_new_high
            or post_dec_safe
        )
        if self._is_exact_async:
            if self._post_end_t > 0.0:
                self._gap_cpu_ms += (self._step_t0 - self._post_end_t) * 1e3
                self._gap_cpu_n += 1
                self._post_end_t = 0.0
            if self._gap_sample_next and self._gap_begin_evt is not None:
                self._gap_begin_evt.record(main)
            self.zg_steps += 1
            self.board_epoch = (self.board_epoch % EPOCH_MASK) + 1
            self.jit_epoch = (self.jit_epoch % EPOCH_MASK) + 1
            if not was_ext:
                self.cnt_dev.zero_()
                self._ea_batch_pending = False
                if self._ea_skip_launch and not self.batch_end:
                    sync_je = (max(self.jit_epoch, max(self._ea_layer_je)) % EPOCH_MASK) + 1
                    self.jit_epoch = sync_je
                    self._ea_layer_je = [sync_je] * self.NL
                self.b_dir[self.jit_epoch & 1].copy_(
                    self.own_cur.to(torch.int64) | (int(self.jit_epoch) << 32)
                )
                if self.ce_puller is not None:
                    self.ce_puller.wait_all_issued()
                    self._ea_step_ce_h.clear()
                    self._mid_step_ce_h.clear()
            elif self.batch_end == 0 and self.ce_puller is not None and not self.ce_end_drain:
                if self._ce_is_new_high or self._ce_is_unseen_tok or post_dec_safe:
                    self.ce_puller.wait_all_issued()
                    self._ea_step_ce_h.clear()
                else:
                    while len(self._ea_step_ce_h) >= 2:
                        h_old = self._ea_step_ce_h.popleft()
                        self.ce_puller.wait_issued_fast(h_old[0] if isinstance(h_old, tuple) else h_old.index)
            self._step_allow_copy = self._pace_allow_bool[self.zg_steps % self.pace_stride] if self.pace_skip else None
            self._ea_last_ce_h = None
            if self.mid_la:
                self._mid_wait_evt = [0] * self.NL
                self._mid_ce_h = [None] * self.NL
                self._mid_post_pending = [None] * self.NL
                self._mid_last_ce_h = None
                self._mid_use_safe = (
                    self.mid_ce_safe
                    or self.n_prefill <= self.ce_warm_steps
                    or self._ce_is_new_high
                    or self._ce_is_unseen_tok
                    or post_dec_safe
                )
                turnover = 1.0 if (not was_ext) else _compute_batch_turnover(self._prev_sched_toks, batch_toks)
                self._prev_sched_toks = batch_toks
                if self.rep_scale == 1:
                    self._dp_turn_cpu[0] = int(round(turnover * 1000.0))
                    dist.all_reduce(self._dp_turn_cpu, group=self.grp_ep)
                    turnover = float(self._dp_turn_cpu[0].item()) / (1000.0 * self.R)
                self._mid_host_shift = (turnover >= self.mid_turnover_thr)
                if self._mid_host_shift:
                    self._mid_host_shift_cnt += 1
                    self._mid_cal_buf = self.board_epoch & 1
                    self._mid_cal_epoch = (self._mid_cal_epoch % 0x1FFFFFFF) + 1
                    self._mid_ck_h = []
                    if self._mid_range:
                        self._mid_wait_l = [None] * self.NL
                    if self._cal_pending:
                        # (D) previous async calib must finish before this step's GEMM/o1/cal-capture touch its buffers
                        self.copy_stream.wait_event(self._cal_done_evt)
                        main.wait_event(self._cal_done_evt)
                        self._cal_pending = False
                    if self._mid_use_ce:
                        if self._mid_use_safe or self._ce_is_unseen_tok:
                            self.ce_puller.wait_all_issued()
                            self._mid_step_ce_h.clear()
                        else:
                            # Keep at most 2 host-shift steps in-flight in the 4-slot DEVICEMAP ce_plan/ce_seq ring!
                            while len(self._mid_step_ce_h) >= 2:
                                h_old = self._mid_step_ce_h.popleft()
                                self.ce_puller.wait_issued_fast(h_old[0])
            if self._probe is not None or self.prof_lo > 0:
                self._probe_begin(was_ext, batch_toks, main)
            self._tl.maybe_start(self.n_prefill, self.tok_step, self.jit_stat, main)
            if self._tl.active:
                self._tl.mark_begin_end(main)
            return
        if self.ce_puller is not None and not self.ce_end_drain:
            if self._ce_is_new_high or self._ce_is_unseen_tok or post_dec_safe:
                self.ce_puller.wait_all_issued()
                self._ce_step_last_h.clear()
            else:
                while len(self._ce_step_last_h) >= 2:
                    h_old = self._ce_step_last_h.popleft()
                    self.ce_puller.wait_issued_fast(h_old[0] if isinstance(h_old, tuple) else h_old.index)
        self.zg_steps += 1
        self.board_epoch = (self.board_epoch % EPOCH_MASK) + 1
        self.jit_epoch = (self.jit_epoch % EPOCH_MASK) + 1
        self.la_rows = _la_rows_of(self.tok_step, self.la_sub)
        self.la_scale = _la_scale_of(self.tok_step, self.la_rows)

        update_prev = 1 if self.zg_prev_tok > 0 else 0
        prev_scale = self.zg_prev_scale if update_prev else 0
        if update_prev:
            self.has_prev = True
            self.ntok_prev_board = self.zg_prev_tok

        do_conf = self.donor_mode >= 2 and (self.zg_steps <= 4 or ((self.zg_steps - 1) % self.conf_interval == 0))
        if do_conf:
            self.conf_epoch = (self.conf_epoch % EPOCH_MASK) + 1
            self.conf_m_save = min(self.la_rows, CONF_SUB)
            self.conf_row_stride = max(1, self.la_rows // self.conf_m_save) if self.conf_m_save > 0 else 1
            self.conf_buf_cur = self.conf_epoch & 1
        else:
            self.conf_m_save = 0
            self.conf_row_stride = 1

        nl = self.NL
        self.la_pending = [False] * nl
        self.jit_plan_pending = [False] * nl
        self.jit_pending = [False] * nl
        self.ce_handles = [None] * nl
        self._la_deferred = [None] * nl

        use_ce = self._use_ce
        self._step_do_conf = do_conf
        c13_packed = int(self.dual_on)
        if self.pace_skip:
            ph = self.zg_steps % self.pace_stride
            self._step_allow_copy = self._pace_allow_bool[ph]
            c13_packed |= (
                (int(self.pace_l0) << 1)
                | ((self.pace_stride & 0xFF) << 8)
                | ((ph & 0xFF) << 16)
                | ((self._pace_cut & 0xFF) << 24)
            )
        else:
            self._step_allow_copy = None

        c = self._begin_cfg_np
        c[0], c[1], c[2] = self.me, (nl | (self.active_layers << 16)), self.num_tensors
        c[3], c[4] = update_prev, prev_scale
        c[5], c[6], c[7], c[8], c[9] = self.board_epoch, self.tok_step, self.la_rows * self.topk, self.la_scale, self.la_rows
        c[10], c[11], c[12], c[13] = int(self.has_prev), self.ntok_prev_board, self.jit_epoch, c13_packed
        do_l0 = 0 if self.la_pos == "post_moe" else 1
        c[14], c[15], c[16], c[17], c[18], c[19] = do_l0, self.keep_q, self.block_m, self.min_quota, 0, WF_ITERS
        c[20], c[21], c[22], c[23], c[24] = self.plan_mode_packed, self.donor_mode, self.swap_min_gain, self.pull_blocks, (1 | (4 if use_ce else 0))
        c[25], c[26], c[27], c[28] = int(do_conf), self.conf_prev_epoch, self.conf_epoch, self.conf_m_save
        c[29], c[30], c[31], c[32] = self.copy_stream_ptr, self.war_evt_ptr, self.jit_plan_evt_ptrs[0], self.jit_done_evt_ptrs[0]
        # Update per-step fields of _after_cfg_np ONCE per step!
        ac0 = self._after_cfg_np
        ac0[4], ac0[5] = self.board_epoch, self.jit_epoch

        self._tl.maybe_start(self.n_prefill, self.tok_step, self.jit_stat, main)
        dual_on = do_conf and self.dual_on
        self.jit_mod.run_begin_step(
            self.own_board, self.cnt_dev, self.split_dev, self.rep_out_dev, self.board_barrier,
            self.board_ptrs, self.ghist_dev[0], self.own_cur_flat, self.jit_plan_call_dev,
            self.jit_barrier_dev, self.jit_stat, self.jit_g_dev[0], self.jit_split_plan[0],
            self.jit_exp_dir[0], self.b_dir_flat, self.mirror_ptrs_dev, self.dst_ptrs_dev,
            self.slot_nb_dev,
            self.conf_ptrs if do_conf else None,
            self.conf_J if do_conf else None,
            self.conf_cnt if do_conf else None,
            self.conf_S if do_conf else None,
            self.conf_tail if do_conf else None,
            self.conf_dJ if do_conf else None,
            self.dual_ema if dual_on else None,
            self.dual_q12 if dual_on else None,
            self.dual_scalars if dual_on else None,
            None,
            self.far_b_ema if dual_on else None,
            self.prev_la_ema if dual_on else None,
            self.conf_far_p if dual_on else None,
            self._begin_cfg,
            self.donor_tau, self.conf_decay, self.conf_decay_hi, self.conf_shrink,
        )
        if self._tl.active:
            self._tl.mark_begin_end(main)
        if do_l0 != 0:
            self.jit_plan_pending[0] = True
            if use_ce:
                h0 = self.ce_puller.submit_fast(0, self.jit_epoch, 0)
                assert h0 is not None, "VLLM_PCLB CE puller ring full at layer 0"
                self.ce_handles[0] = h0
                self._last_ce_h = h0
                self.jit_pending[0] = False
            else:
                self.jit_pending[0] = True
        if do_conf:
            self.conf_prev_epoch = self.conf_epoch

    def _refresh_decode(self) -> None:
        if self._is_exact_async:
            if self.ce_puller is not None:
                self.ce_puller.wait_all_issued()
                self._ea_step_ce_h.clear()
            self.decode_steps_since_sync = 0
            self.decode_tok_accum = 0
            self.cnt_dev.zero_()
            self._snap_decode_split()
            return
        if self.ce_puller is not None:
            self.ce_puller.wait_all_issued()
            self._ce_step_last_h.clear()
        tok_acc = self.decode_tok_accum
        self.decode_steps_since_sync = 0
        self.decode_tok_accum = 0
        self.board_epoch = (self.board_epoch % EPOCH_MASK) + 1
        self.jit_epoch = (self.jit_epoch % EPOCH_MASK) + 1
        if tok_acc > 0:
            self.has_prev = True
            self.ntok_prev_board = tok_acc
        c = self._begin_cfg_np
        c[:] = 0
        c[0], c[1], c[2] = self.me, self.NL, self.num_tensors
        c[3] = 1 if tok_acc > 0 else 0
        c[5], c[6] = self.board_epoch, max(tok_acc, 1)
        c[10], c[11], c[12], c[13] = int(self.has_prev), self.ntok_prev_board, self.jit_epoch, int(self.dual_on)
        self.jit_mod.run_begin_step(
            self.own_board, self.cnt_dev, self.split_dev, self.rep_out_dev, self.board_barrier,
            self.board_ptrs, self.ghist_dev[0], self.own_cur_flat, self.jit_plan_dev,
            self.jit_barrier_dev, self.jit_stat, None, None, None, self.b_dir_flat,
            self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev,
            None, None, None, None, None, None, None, None, None, None,
            None, None, None,
            self._begin_cfg, self.donor_tau, self.conf_decay, self.conf_decay_hi, self.conf_shrink,
        )
        main = torch.cuda.current_stream(self.dev)
        self.war_evt.record(main)
        self.copy_stream.wait_event(self.war_evt)
        ac = self._after_cfg_np
        ac[:] = 0
        ac[0], ac[2], ac[3] = self.me, self.NL, self.num_tensors
        ac[4], ac[5], ac[6] = self.board_epoch, self.jit_epoch, self.keep_q
        ac[7], ac[8], ac[10] = max(1, min(self.block_m, 8)), max(1, self.min_quota // 4), WF_ITERS
        ac[17], ac[18], ac[19] = self.pull_blocks, 1, self.copy_stream_ptr
        for l in range(self.NL):
            ac[1] = l
            ac[22] = 0
            ac[23] = self.jit_done_evt_ptrs[l]
            self.jit_mod.run_after_moe(
                self.board_ptrs, self.ghist_dev[l], self.own_cur_flat, self.jit_plan_dev,
                self.jit_barrier_dev, self.jit_stat, None, None, None, None,
                None,
                self.jit_g_dev[l], self.jit_split_plan[l], self.jit_exp_dir[l],
                self.b_dir_flat, self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev,
                self._after_cfg, self.donor_tau, 0.0,
            )
        # Restore pre-populated _after_cfg_np invariants after _refresh_decode overwrote it!
        ac[:] = 0
        ac[0], ac[2], ac[3] = self.me, self.NL, self.num_tensors
        ac[6], ac[7], ac[8] = self.keep_q, self.block_m, self.min_quota
        ac[9], ac[10], ac[11], ac[12], ac[13], ac[14] = 0, WF_ITERS, self.plan_mode_packed, 1, self.donor_mode, 0
        ac[16], ac[17], ac[19] = self.la_spin_us, self.pull_blocks, self.copy_stream_ptr
        ac[24] = self.prune_cost_packed
        self.jit_done_evt[self.NL - 1].record(self.copy_stream)
        main.wait_event(self.jit_done_evt[self.NL - 1])
        self.split_dev.copy_(self.jit_split_plan)
        self._snap_decode_split()

    def pre_attn(self, idx: int, attn_in: torch.Tensor) -> None:
        """v5.5/v5.7 Post-MoE LA1 trigger right before Attention(idx): overlaps LA1 + plan + pull 100% with Attention!"""
        if not self.step_active or idx >= self.active_layers:
            return
        m_hs = int(attn_in.shape[0])
        if m_hs <= 0 or self.la_rows <= 0:
            return
        want_plan = (self._step_allow_copy is None) or self._step_allow_copy[idx]
        need_conf = self._step_do_conf and (idx > 0)
        if not (want_plan or need_conf):
            return
        _tp0 = time.perf_counter()
        eff_sub = max(1, m_hs // self.la_rows) if m_hs >= self.la_rows else 1
        la_off = ((self.me * eff_sub) // self.R) if (self.rep_scale > 1 and eff_sub > 1) else 0
        la_x = attn_in[la_off::eff_sub] if eff_sub > 1 else attn_in
        if la_x.shape[0] > self.la_rows:
            la_x = la_x[: self.la_rows]
        m_la = int(la_x.shape[0])
        if m_la > self.la_logits_max_m:
            self.la_logits_max_m = max(m_la, self.la_logits_max_m * 2)
            self.la_logits_buf = torch.empty((self.la_logits_max_m, self.E), dtype=torch.float32, device=self.dev)
        self._launch_la(idx, idx, la_x, m_hs=m_hs, inline=self._is_inline, use_post_wt=True, force_evt=want_plan)
        if want_plan:
            self._launch_next_plan_pull(idx, idx, gate="none")
        self._pclb_py_ms += (time.perf_counter() - _tp0) * 1e3

    def _probe_begin(self, was_ext: bool, batch_toks: Optional[dict], main) -> None:
        if self.prof_lo > 0 and self.me in self.prof_ranks:
            if self.n_prefill == self.prof_lo and not self._prof_on:
                torch.cuda.synchronize(self.dev)
                torch.cuda.profiler.start()
                self._prof_on = True
            elif self.n_prefill >= self.prof_hi and self._prof_on:
                torch.cuda.synchronize(self.dev)
                torch.cuda.profiler.stop()
                self._prof_on = False
        if self.mid_la:
            trig = self._mid_host_shift
        else:
            turnover = 1.0 if (not was_ext) else _compute_batch_turnover(self._prev_sched_toks, batch_toks)
            self._prev_sched_toks = batch_toks
            trig = turnover >= self.mid_turnover_thr
        if self._prof_on:
            torch.cuda.nvtx.range_push(f"pclb_step{self.n_prefill}_tok{self.tok_step}_hsh{int(trig)}")
            self._prof_pushed = True
        if self._probe is not None:
            self._probe.begin(self.n_prefill, self.tok_step, trig, self._mid_cal_epoch & 3, main)

    def _wait_mid_ce(self, idx: int, m_hs: int) -> None:
        if self._mid_range:
            # (A) wait mode: main waits the host-mapped landed flag (o1_plan GPU-writes it for no-copy layers;
            #     the CE stream writes it after the DMA lands) -> no CPU helper on the no-copy path.
            h = self._mid_wait_l[idx]
            if h is None:
                return
            self._mid_wait_l[idx] = None
            pr = self._probe
            if pr is not None and pr.active:
                pr.wa[idx].record(self._main_stream)
            if self._mid_use_safe or m_hs <= 16:
                self.ce_puller.wait_issued_fast(h[0])
            self.ce_puller.wait_addr_fast(self._main_stream_ptr, self._mid_landed_ptr + 4 * idx, h[2])
            if pr is not None and pr.active:
                pr.wb[idx].record(self._main_stream)
                pr.waited.append(idx)
            return
        h = self._mid_ce_h[idx]
        if h is None:
            return
        self._mid_ce_h[idx] = None
        pr = self._probe
        if pr is not None and pr.active:
            pr.wa[idx].record(self._main_stream)
        if self._mid_use_safe or m_hs <= 16:
            copied = self.ce_puller.wait_issued_fast(h[0])
            if copied > 0:
                self._ce_wait_stream(self._main_stream_ptr, h[1], h[2])
        else:
            self._ce_wait_stream(self._main_stream_ptr, h[1], h[2])
        if pr is not None and pr.active:
            pr.wb[idx].record(self._main_stream)
            pr.waited.append(idx)

    def _has_mid_wait(self, idx: int) -> bool:
        if self._mid_range:
            return self._mid_wait_l[idx] is not None
        return self._mid_ce_h[idx] is not None

    def _commit_route(self, idx: int, topk_ids, cnt, ema, ema_dec, wait_evt, cal_tr, roff, rstr, mrows) -> None:
        """(C) Weyl router with lock-free commit: publish layer idx+1 snapshot, commit layer idx from 8 snapshots."""
        cm = self._cm_cfg_np
        lmin = self._mid_l_min
        nxt = idx + 1
        cm[1] = nxt if (lmin <= nxt < self.active_layers) else -1
        cm[2] = idx if idx >= lmin else -1
        cm[3] = self._mid_cal_epoch
        self._run_single_weyl_commit(
            topk_ids, self._cur_all_v[idx], self.split_exact,
            self.late_scratch, self.late_bar_v5,
            cnt, ema, ema_dec,
            self.late_block_m, self.local_late_min_quota, self._v5_weyl_iters, self._v5_mtile_arg,
            wait_evt, cal_tr, roff, rstr, mrows, self._cm_cfg,
        )

    def _launch_mid_post_moe(self, idx: int, pend: tuple[int, int, int, int]) -> None:
        ckpt, m_hs, row_off, row_stride = pend
        l_lo, n_tgt, w_pk, b_pk, s_act, _pe_ptr, de_ptr = self._mid_ckpts[ckpt]
        mid_seq = ((self.board_epoch & 0x03FFFFFF) << 5) | (ckpt + 1)
        flag_t = self._mid_shift_flag if self.mid_sh_thr > 0.0 else self._mid_shift_flag_one
        ce_mode = 1 if self._mid_use_ce else 0
        ce_ep = self._mid_cal_epoch
        mc = self._mid_cfg_np
        mc[1], mc[2] = l_lo, n_tgt
        mc[5], mc[8], mc[9] = m_hs, row_off, row_stride
        mc[10], mc[18] = max(self.tok_step, m_hs) * self.topk, s_act
        mc[20] = self.post_moe_evt_ptrs[idx]
        mc[21] = 0 if ce_mode else de_ptr
        mc[22] = mid_seq
        mc[25] = self._mid_H
        mc[27] = int(self.mid_calib)
        mc[28] = self.jit_epoch
        mc[29] = ce_mode
        mc[30] = ce_ep
        mc[7] = self.mid_rows
        pr = self._probe
        if pr is not None and pr.active:
            pr.post[ckpt].record(self._main_stream)
        self.mid_la_mod.run_mid_post_moe(
            self._mid_x_buf[ckpt & 1], w_pk, b_pk,
            self.board_ptrs, self.own_board,
            self._conf_la_flat[self._mid_cal_buf] if self.mid_calib else None,
            flag_t, self.own_cur_flat, self.cur_all_flat,
            self.jit_plan_call_dev, self._mid_stat,
            self.b_dir_flat if self.rep_scale == 1 else None,
            self.dual_q12, self.conf_S, self.conf_tail,
            self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev, self._mid_cfg,
        )
        if pr is not None and pr.active:
            pr.cdone[ckpt].record(self.copy_stream)
            pr.ckpts.append((ckpt, l_lo, n_tgt))
        if ce_mode and self._mid_range:
            # (A) ONE range job per checkpoint (vs n_tgt per-layer jobs); helper copies only nc != 0 layers
            h = self.ce_puller.submit_range(l_lo, n_tgt, ce_ep, ckpt)
            assert h is not None, f"VLLM_PCLB mid CE puller ring full at ckpt {ckpt}"
            self._mid_ck_h.append((ckpt, h))
            self._mid_last_ce_h = h
            if not self._mid_commit:
                wl = self._mid_wait_l
                for l in range(l_lo, l_lo + n_tgt):
                    wl[l] = h
        elif ce_mode:
            submit_fast = self.ce_puller.submit_fast
            ce_h = self._mid_ce_h
            last_h = None
            for l in range(l_lo, l_lo + n_tgt):
                h = submit_fast(l, ce_ep, 0)
                assert h is not None, f"VLLM_PCLB mid CE puller ring full at layer {l}"
                ce_h[l] = h
                last_h = h
            self._mid_last_ce_h = last_h
        else:
            self._mid_wait_evt[l_lo] = de_ptr

    def _maybe_run_mid_la(self, idx: int, hidden_states: torch.Tensor) -> None:
        if not self._mid_host_shift:
            return
        if self.mid_sh_thr > 0.0 and idx == self._mid_det_last:
            pr = self._probe
            if pr is not None and pr.active:
                pr.csa.record(self._main_stream)
            if self.mid_local:
                # (B) TP-local Stage-2 gate (cnt_all is identical on all TP ranks): runs on copy_stream with ZERO
                #     NVLink spin -> completely off the main stream.
                self._mid_cs_evt.record(self._main_stream)
                self.copy_stream.wait_event(self._mid_cs_evt)
                self.mid_la_mod.run_check_shift(
                    self.board_ptrs, self.cnt_dev, self.true_hist_ema,
                    self._mid_shift_flag, self._mid_stat,
                    self.me, self.mid_det_layers, self.board_epoch, 0, 0, self.mid_sh_thr, self.copy_stream_ptr,
                )
            else:
                self.mid_la_mod.run_check_shift(
                    self.board_ptrs, self.cnt_dev, self.true_hist_ema,
                    self._mid_shift_flag, self._mid_stat,
                    self.me, self.mid_det_layers, self.board_epoch, 2000, 1, self.mid_sh_thr, 0,
                )
            if pr is not None and pr.active:
                pr.csb.record(self._main_stream)
                pr.cs = True
        ckpt = self._mid_src_to_ckpt[idx]
        if ckpt >= 0 and hidden_states.dtype is torch.bfloat16:
            m_hs = int(hidden_states.shape[0])
            if self.mid_local:
                row_stride = max(1, m_hs // self.mid_rows)
                row_off = 0
            else:
                row_stride = max(1, m_hs // self.mid_m_local)
                row_off = ((self.me * row_stride) // self.R) if (self.rep_scale > 1 and row_stride > 1) else 0
            flag_t = self._mid_shift_flag if self.mid_sh_thr > 0.0 else self._mid_shift_flag_one
            if self.mid_post_moe:
                # Attention-aligned v6.9: ONLY gather rows (<1us) in pre_moe(idx); defer GEMM+Plan+DMA to post_moe(idx)!
                # (B) local mode: shift_flag is produced on copy_stream -> gather unconditionally (never read it on main)
                self.mid_la_mod.run_mid_gather_x(
                    hidden_states, self._mid_x_buf[ckpt & 1],
                    self._mid_shift_flag_one if self.mid_local else flag_t,
                    m_hs, self._mid_H, self.mid_rows, row_off, row_stride, int(hidden_states.stride(0)),
                )
                self._mid_post_pending[idx] = (ckpt, m_hs, row_off, row_stride)
                return
            l_lo, n_tgt, w_pk, b_pk, s_act, pe_ptr, de_ptr = self._mid_ckpts[ckpt]
            mid_seq = ((self.board_epoch & 0x03FFFFFF) << 5) | (ckpt + 1)
            ce_mode = 1 if self._mid_use_ce else 0
            ce_ep = self._mid_cal_epoch
            mc = self._mid_cfg_np
            mc[1], mc[2] = l_lo, n_tgt
            mc[5], mc[8], mc[9] = m_hs, row_off, row_stride
            mc[10], mc[18] = max(self.tok_step, m_hs) * self.topk, s_act
            mc[20], mc[21], mc[22] = pe_ptr, (0 if ce_mode else de_ptr), mid_seq
            mc[25] = int(hidden_states.stride(0))
            mc[27] = int(self.mid_calib)
            mc[28] = self.jit_epoch
            mc[29] = ce_mode
            mc[30] = ce_ep
            self.mid_la_mod.run_mid_checkpoint(
                hidden_states, self._mid_x_buf[ckpt & 1], w_pk, b_pk,
                self.board_ptrs, self.own_board,
                self._conf_la_flat[self._mid_cal_buf] if self.mid_calib else None,
                flag_t, self.own_cur_flat, self.cur_all_flat,
                self.jit_plan_call_dev, self._mid_stat,
                self.b_dir_flat if self.rep_scale == 1 else None,
                self.dual_q12, self.conf_S, self.conf_tail,
                self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev, self._mid_cfg,
            )
            if ce_mode:
                submit_fast = self.ce_puller.submit_fast
                ce_h = self._mid_ce_h
                last_h = None
                for l in range(l_lo, l_lo + n_tgt):
                    h = submit_fast(l, ce_ep, 0)
                    assert h is not None, f"VLLM_PCLB mid CE puller ring full at layer {l}"
                    ce_h[l] = h
                    last_h = h
                self._mid_last_ce_h = last_h
            else:
                self._mid_wait_evt[l_lo] = de_ptr

    def pre_moe(self, idx: int, hidden_states: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        # Decode / CUDA graph path: native int32/int64 route_v2 (zero cast kernels, 100% graph-safe!)
        if self.step_active and idx == 0 and torch.cuda.is_current_stream_capturing():
            self.step_active = False
        if not self.step_active:
            if topk_ids.shape[0] > 0:
                if self.roof_static_bypass and self._run_table_local is not None:
                    if idx == 0:
                        self.n_static_bypass += 1
                    if topk_ids.is_contiguous() and topk_ids.dtype in (torch.int32, torch.int64):
                        self._run_table_local(topk_ids, self._home_phys_map, None, 0)
                    else:
                        t32 = topk_ids.to(torch.int32).contiguous()
                        self._run_table_local(t32, self._home_phys_map, None, 0)
                        return t32.to(topk_ids.dtype)
                    return topk_ids
                if self._ea_whole_bf:
                    cnt_d = self._cnt_v[idx] if self.decode_interval > 0 else None
                    if topk_ids.is_contiguous() and topk_ids.dtype in (torch.int32, torch.int64):
                        self._run_table_local(topk_ids, self._split_v[idx], cnt_d, 0)
                    else:
                        t32 = topk_ids.to(torch.int32).contiguous()
                        self._run_table_local(t32, self._split_v[idx], cnt_d, 0)
                        return t32.to(topk_ids.dtype)
                elif topk_ids.is_contiguous() and topk_ids.dtype in (torch.int32, torch.int64):
                    self.route_v2_mod.run_plan(
                        topk_ids, self._split_v[idx], self._cnt_v[idx], None,
                        self.LP, self.EH, self.E, 1, 0, 1, 0,
                    )
                else:
                    t32 = topk_ids.to(torch.int32).contiguous()
                    self.route_v2_mod.run_plan(
                        t32, self._split_v[idx], self._cnt_v[idx], None,
                        self.LP, self.EH, self.E, 1, 0, 1, 0,
                    )
                    return t32.to(topk_ids.dtype)
            return topk_ids

        # Ultra-thin steady-state fast path for v6.6/v6.7 (Inter-Chunk Batched-63 O(1) + Optional Shift-Triggered Mid-Chunk LA)
        if self.batch_end and self._ea_fast_single and (not self._tl.active) and idx < self.active_layers:
            m_hs = hidden_states.shape[0]
            if m_hs > 16 and topk_ids.is_contiguous():
                dt = topk_ids.dtype
                if dt is torch.int32 or dt is torch.int64:
                    _tp0 = time.perf_counter()
                    if self._gap_sample_next and idx == 0:
                        self._gap_pre0_evt.record(self._main_stream)
                        self._gap_sample_ready = True
                        self._gap_sample_next = False
                    if self._ea_batch_pending:
                        self._ea_batch_pending = False
                        wait_evt = self._batch_done_evt_ptr
                    elif self._mid_host_shift and self._mid_wait_evt[idx] != 0:
                        wait_evt = self._mid_wait_evt[idx]
                        self._mid_wait_evt[idx] = 0
                    else:
                        wait_evt = 0
                    if self._mid_use_ce and self._mid_host_shift and self._has_mid_wait(idx):
                        self._wait_mid_ce(idx, m_hs)
                    if self._mid_commit and self._mid_host_shift and (self._mid_l_min - 1) <= idx:
                        # (C) lock-free: NO main-stream wait; router publishes (idx+1) snapshot & commits idx
                        _cal = self.mid_calib and idx >= self._mid_l_min
                        _rstr = max(1, m_hs // self.mid_rows) if self.mid_local else max(1, m_hs // self.mid_m_local)
                        _roff = 0 if self.mid_local else (((self.me * _rstr) // self.R) if _rstr > 1 else 0)
                        self._commit_route(
                            idx, topk_ids, self._cnt_v[idx], None, 0.0, wait_evt,
                            self.conf_tr_views[self._mid_cal_buf][idx] if _cal else None,
                            _roff, _rstr, self.mid_rows if _cal else 0,
                        )
                    elif self._mid_host_shift and self.mid_calib and idx >= self._mid_l_min and self._run_single_weyl_local_cal is not None:
                        if self.mid_local:
                            _rstr = max(1, m_hs // self.mid_rows)
                            _roff = 0
                        else:
                            _rstr = max(1, m_hs // self.mid_m_local)
                            _roff = ((self.me * _rstr) // self.R) if (self.rep_scale > 1 and _rstr > 1) else 0
                        self._run_single_weyl_local_cal(
                            topk_ids, self._cur_all_v[idx], self.split_exact,
                            self.late_scratch, self.late_bar_v5,
                            self._cnt_v[idx], None, 0.0,
                            self.late_block_m, self.local_late_min_quota, self._v5_weyl_iters, self._v5_mtile_arg,
                            wait_evt,
                            self.conf_tr_views[self._mid_cal_buf][idx], _roff, _rstr, self.mid_rows,
                        )
                    else:
                        self._run_single_weyl_local(
                            topk_ids, self._cur_all_v[idx], self.split_exact,
                            self.late_scratch, self.late_bar_v5,
                            self._cnt_v[idx], None, 0.0,
                            self.late_block_m, self.local_late_min_quota, self._v5_weyl_iters, self._v5_mtile_arg,
                            wait_evt,
                        )
                    if self._mid_host_shift:
                        self._maybe_run_mid_la(idx, hidden_states)
                    self._pclb_py_ms += (time.perf_counter() - _tp0) * 1e3
                    return topk_ids

        # Ultra-thin steady-state fast path for v6.4 Live Exact-Batch Centered-Slack Weyl Single-Kernel Router (Inkling TP=8)
        if self._ea_fast_single and (not self._tl.active) and idx < self.active_layers:
            m_hs = hidden_states.shape[0]
            if (
                m_hs == self._ce_last_m_hs
                and m_hs > 16
                and (not self._use_safe_step)
                and topk_ids.is_contiguous()
            ):
                dt = topk_ids.dtype
                if dt is torch.int32 or dt is torch.int64:
                    _tp0 = time.perf_counter()
                    pend = self._ea_pending
                    if pend[idx]:
                        pend[idx] = False
                        wait_evt = self.jit_done_evt_ptrs[idx]
                    else:
                        wait_evt = 0
                    ce_l = self._ea_ce_handles
                    ce_h = ce_l[idx]
                    if ce_h is not None:
                        ce_l[idx] = None
                        self._ce_wait_stream(self._main_stream_ptr, ce_h[1], ce_h[2])
                    sc = self._step_allow_copy
                    allow_next = (not self._ea_skip_launch) or (sc is None) or sc[idx]
                    ema_arg = None if (allow_next or self._v5_skip_nonpaced_ema) else self._true_ema_v[idx]
                    ema_dec = 0.0 if ema_arg is None else self.true_ema_decay
                    self._run_single_weyl_local(
                        topk_ids, self._cur_all_v[idx], self.split_exact,
                        self.late_scratch, self.late_bar_v5,
                        self._cnt_v[idx] if allow_next else None,
                        ema_arg, ema_dec,
                        self.late_block_m, self.local_late_min_quota, self._v5_weyl_iters, self._v5_mtile_arg,
                        wait_evt,
                    )
                    self._pclb_py_ms += (time.perf_counter() - _tp0) * 1e3
                    return topk_ids

        # Ultra-thin steady-state fast path for DP=8 Exact-Async Router (DeepSeek-V4.1-Flash & Hy-4, supports batch_end=1!)
        if self._ea_fast_dp and (not self._tl.active) and idx < self.active_layers:
            m_hs = hidden_states.shape[0]
            if (
                ((not self._use_ce) or (m_hs == self._ce_last_m_hs and m_hs > 16))
                and (not self._use_safe_step)
                and topk_ids.is_contiguous()
            ):
                dt = topk_ids.dtype
                if dt is torch.int32 or dt is torch.int64:
                    _tp0 = time.perf_counter()
                    if self.batch_end:
                        if self._gap_sample_next and idx == 0:
                            self._gap_pre0_evt.record(self._main_stream)
                            self._gap_sample_ready = True
                            self._gap_sample_next = False
                        if self._ea_batch_pending:
                            self._ea_batch_pending = False
                            wait_evt = self._batch_done_evt_ptr
                        elif self._mid_host_shift and self._mid_wait_evt[idx] != 0:
                            wait_evt = self._mid_wait_evt[idx]
                            self._mid_wait_evt[idx] = 0
                        else:
                            wait_evt = 0
                        if self._mid_use_ce and self._mid_host_shift and self._has_mid_wait(idx):
                            self._wait_mid_ce(idx, m_hs)
                        allow_next = True
                        je_cur = self.jit_epoch
                    else:
                        pend = self._ea_pending
                        if pend[idx]:
                            pend[idx] = False
                            wait_evt = self.jit_done_evt_ptrs[idx]
                        else:
                            wait_evt = 0
                        ce_l = self._ea_ce_handles
                        ce_h = ce_l[idx]
                        if ce_h is not None:
                            ce_l[idx] = None
                            self._ce_wait_stream(self._main_stream_ptr, ce_h[1], ce_h[2])
                        sc = self._step_allow_copy
                        allow_next = (not self._ea_skip_launch) or (sc is None) or sc[idx]
                        je_cur = self._ea_layer_je[idx] if self._ea_skip_launch else self.jit_epoch
                    _dp_cal_tr = None
                    _dp_cal_m, _dp_cal_str, _dp_cal_off = 0, 1, 0
                    if self.batch_end and self._mid_host_shift and self.mid_calib and idx >= self._mid_l_min and m_hs > 0:
                        _dp_cal_tr = self.conf_tr_views[self._mid_cal_buf][idx]
                        _dp_cal_m = self.mid_m_local
                        _dp_cal_str = max(1, m_hs // self.mid_m_local)
                        _dp_cal_off = 0
                    self.late_dp_route_mod.run_fused_dp(
                        topk_ids if m_hs > 0 else self._empty_ids2d,
                        self.board_ptrs, self._split_v[idx], self.split_exact,
                        self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                        self._cnt_v[idx] if allow_next else None,
                        _dp_cal_tr,
                        None if allow_next else self._true_ema_v[idx],
                        -1.0 if allow_next else self.true_ema_decay,
                        _dp_cal_m, _dp_cal_str, _dp_cal_off,
                        self.me, idx, self.NL, self.board_epoch, je_cur,
                        self.block_m, self.min_quota, WF_ITERS, self.dp_spin_us,
                        wait_evt, 0,
                    )
                    if self.batch_end and self._mid_host_shift:
                        self._maybe_run_mid_la(idx, hidden_states)
                    self._pclb_py_ms += (time.perf_counter() - _tp0) * 1e3
                    return topk_ids

        _tp0 = time.perf_counter()
        tl_on = self._tl.active
        main = self._main_stream
        if tl_on:
            self._tl.mark_pre_in(idx, int(hidden_states.shape[0]), main)

        if idx >= self.active_layers:
            if tl_on:
                self._tl.mark_after_solve(idx, main)
                self._tl.mark_after_wait(idx, main)
            if topk_ids.shape[0] > 0:
                if topk_ids.is_contiguous() and topk_ids.dtype in (torch.int32, torch.int64):
                    self.route_v2_mod.run_plan(
                        topk_ids, self._zero_split, self._cnt_v[idx], None,
                        self.LP, self.EH, self.E, 1, 0, 1, 0,
                    )
                else:
                    t32 = topk_ids.to(torch.int32).contiguous()
                    self.route_v2_mod.run_plan(
                        t32, self._zero_split, self._cnt_v[idx], None,
                        self.LP, self.EH, self.E, 1, 0, 1, 0,
                    )
                    topk_ids = t32.to(topk_ids.dtype)
            if tl_on:
                self._tl.mark_after_route(idx, main)
                self._tl.mark_after_trig(idx, main)
            self._pclb_py_ms += (time.perf_counter() - _tp0) * 1e3
            return topk_ids

        if self._is_exact_async:
            if self._gap_sample_next and idx == 0 and self._gap_pre0_evt is not None:
                self._gap_pre0_evt.record(main)
                self._gap_sample_ready = True
                self._gap_sample_next = False
            if self.batch_end:
                if self._ea_batch_pending:
                    self._ea_batch_pending = False
                    wait_evt = self._batch_done_evt_ptr
                elif self.mid_la and self._mid_wait_evt[idx] != 0:
                    wait_evt = self._mid_wait_evt[idx]
                    self._mid_wait_evt[idx] = 0
                else:
                    wait_evt = 0
                if self._mid_use_ce and self._mid_host_shift and self._has_mid_wait(idx):
                    self._wait_mid_ce(idx, int(hidden_states.shape[0]))
                ce_h = None
            else:
                wait_evt = self.jit_done_evt_ptrs[idx] if self._ea_pending[idx] else 0
                self._ea_pending[idx] = False
                ce_h = self._ea_ce_handles[idx]
                self._ea_ce_handles[idx] = None
                m_hs = hidden_states.shape[0]
                _unseen_m = False
                if self._use_ce and m_hs > 0 and m_hs != self._ce_last_m_hs:
                    m_key = (m_hs >> 6) if m_hs >= 64 else m_hs
                    if m_key not in self._ce_seen_layer_m:
                        _unseen_m = True
                        self.ce_puller.wait_all_issued()
                        self._ea_step_ce_h.clear()
                        self._ce_seen_layer_m.add(m_key)
                    self._ce_last_m_hs = m_hs
                if ce_h is not None:
                    if self._use_safe_step or _unseen_m or m_hs <= 16:
                        copied = self.ce_puller.wait_issued_fast(ce_h[0])
                        if copied > 0:
                            self.ce_puller.wait_stream_fast(self._main_stream_ptr, ce_h[1], ce_h[2])
                    else:
                        self.ce_puller.wait_stream_fast(self._main_stream_ptr, ce_h[1], ce_h[2])
            if tl_on:
                self._tl.mark_after_solve(idx, main)
                if wait_evt != 0:
                    main.wait_event(self.jit_done_evt[idx])
                    wait_evt = 0
                self._tl.mark_after_wait(idx, main)
            je_cur = self._ea_layer_je[idx] if self._ea_skip_launch else self.jit_epoch
            allow_next = (not self._ea_skip_launch) or (self._step_allow_copy is None) or self._step_allow_copy[idx]
            if self.ea_exact_route and self.rep_scale == 1 and self.late_dp_route_mod is not None:
                orig_dtype = topk_ids.dtype
                need_cast = False
                if topk_ids.shape[0] == 0:
                    ids_in = self._empty_ids2d
                elif topk_ids.is_contiguous() and orig_dtype in (torch.int32, torch.int64):
                    ids_in = topk_ids
                else:
                    ids_in = topk_ids.to(torch.int32).contiguous()
                    need_cast = True
                self.late_dp_route_mod.run_fused_dp(
                    ids_in, self.board_ptrs, self._split_v[idx], self.split_exact,
                    self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                    self._cnt_v[idx] if allow_next else None,
                    None,
                    None if allow_next else self._true_ema_v[idx],
                    -1.0 if allow_next else self.true_ema_decay,
                    0, 1, 0,
                    self.me, idx, self.NL, self.board_epoch, je_cur,
                    self.block_m, self.min_quota, WF_ITERS, self.dp_spin_us,
                    wait_evt, 0,
                )
                if need_cast:
                    topk_ids = ids_in.to(orig_dtype)
            elif self.ea_exact_route and topk_ids.shape[0] > 0 and self._run_single_weyl_local is not None:
                if not topk_ids.is_contiguous() or topk_ids.dtype not in (torch.int32, torch.int64):
                    topk_ids = topk_ids.to(torch.int32).contiguous()
                ema_arg = None if (allow_next or self._v5_skip_nonpaced_ema) else self._true_ema_v[idx]
                ema_dec = 0.0 if ema_arg is None else self.true_ema_decay
                if self._mid_commit and self._mid_host_shift and (self._mid_l_min - 1) <= idx:
                    # (C) every router on a host-shift step MUST take part in publish/commit (consistency on all ranks)
                    self._commit_route(
                        idx, topk_ids, self._cnt_v[idx] if allow_next else None, ema_arg, ema_dec, wait_evt,
                        None, 0, 1, 0,
                    )
                else:
                    self._run_single_weyl_local(
                        topk_ids, self._cur_all_v[idx], self.split_exact,
                        self.late_scratch, self.late_bar_v5,
                        self._cnt_v[idx] if allow_next else None,
                        ema_arg, ema_dec,
                        self.late_block_m, self.local_late_min_quota, self._v5_weyl_iters, self._v5_mtile_arg,
                        wait_evt,
                    )
            elif self.ea_exact_route and topk_ids.shape[0] > 0 and self.late_route_mod is not None:
                if not topk_ids.is_contiguous() or topk_ids.dtype not in (torch.int32, torch.int64):
                    topk_ids = topk_ids.to(torch.int32).contiguous()
                self.late_route_mod.run_fused_local(
                    topk_ids, self._cur_all_v[idx], self.split_exact,
                    self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                    self._route_mode_dev,
                    self._cnt_v[idx] if allow_next else None,
                    None if allow_next else self._true_ema_v[idx],
                    0.0 if allow_next else self.true_ema_decay,
                    self.late_block_m, self.local_late_min_quota, WF_ITERS, self.mtile_mode,
                    wait_evt,
                )
            elif topk_ids.shape[0] > 0:
                if topk_ids.is_contiguous() and topk_ids.dtype in (torch.int32, torch.int64):
                    self.route_v2_mod.run_plan(
                        topk_ids, self._split_v[idx], self._cnt_v[idx], None,
                        self.LP, self.EH, self.E, 1, 0, 1, wait_evt,
                    )
                else:
                    t32 = topk_ids.to(torch.int32).contiguous()
                    self.route_v2_mod.run_plan(
                        t32, self._split_v[idx], self._cnt_v[idx], None,
                        self.LP, self.EH, self.E, 1, 0, 1, wait_evt,
                    )
                    topk_ids = t32.to(topk_ids.dtype)
            elif wait_evt != 0:
                main.wait_event(self.jit_done_evt[idx])
            if self.batch_end and self.mid_la:
                self._maybe_run_mid_la(idx, hidden_states)
            if tl_on:
                self._tl.mark_after_route(idx, main)
                self._tl.mark_after_trig(idx, main)
            self._pclb_py_ms += (time.perf_counter() - _tp0) * 1e3
            return topk_ids

        conf_tr = None
        c_msave = 0
        c_step = 1
        c_off = 0
        if self.donor_mode >= 2 and self.conf_m_save > 0 and topk_ids.shape[0] > 0:
            conf_tr = self.conf_tr_views[self.conf_buf_cur][idx]
            m_tk = int(topk_ids.shape[0])
            eff_sub_cur = max(1, m_tk // self.la_rows) if (self.la_rows > 0 and m_tk >= self.la_rows) else 1
            c_off = ((self.me * eff_sub_cur) // self.R) if (self.rep_scale > 1 and eff_sub_cur > 1) else 0
            c_step = max(1, eff_sub_cur * self.conf_row_stride)
            c_msave = min(self.conf_m_save, (m_tk - 1 - c_off) // c_step + 1) if c_off < m_tk else 0

        ran_late_v3 = False
        ran_fused = False
        ce_h = self.ce_handles[idx]
        self.ce_handles[idx] = None
        wait_pull = self.jit_done_evt_ptrs[idx] if self.jit_pending[idx] else 0
        self.jit_pending[idx] = False
        if self.split_mode == "dp_true" and self.late_dp_route_mod is not None:
            wait_plan = self.jit_plan_evt_ptrs[idx] if self.jit_plan_pending[idx] else 0
            self.jit_plan_pending[idx] = False
            orig_dtype = topk_ids.dtype
            need_cast = False
            if topk_ids.shape[0] == 0:
                ids_in = self._empty_ids2d
            elif topk_ids.is_contiguous() and orig_dtype in (torch.int32, torch.int64):
                ids_in = topk_ids
            else:
                ids_in = topk_ids.to(torch.int32).contiguous()
                need_cast = True
            self.late_dp_route_mod.run_fused_dp(
                ids_in, self.board_ptrs, self._split_v[idx], self.split_exact,
                self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                self._cnt_v[idx], conf_tr, self._true_ema_v[idx], self.true_ema_decay,
                c_msave, c_step, c_off,
                self.me, idx, self.NL, self.board_epoch, self.jit_epoch,
                self.block_m, self.min_quota, WF_ITERS, self.dp_spin_us,
                wait_plan, wait_pull,
            )
            if need_cast:
                topk_ids = ids_in.to(orig_dtype)
            wait_pull = 0
            ran_fused = True
        elif self.jit_plan_pending[idx] or (self.pace_skip and self.split_mode == "true" and idx > 0):
            wait_plan = self.jit_plan_evt_ptrs[idx] if self.jit_plan_pending[idx] else 0
            self.jit_plan_pending[idx] = False
            if self.split_mode == "true" and self.late_mod is not None and topk_ids.shape[0] > 0:
                if not topk_ids.is_contiguous() or topk_ids.dtype not in (torch.int32, torch.int64):
                    topk_ids = topk_ids.to(torch.int32).contiguous()
                if ce_h is not None or tl_on:
                    evt_first = wait_plan
                else:
                    evt_first = wait_pull if wait_pull != 0 else wait_plan
                    wait_pull = 0
                if (not tl_on) and self.late_route_mod is not None:
                    self.late_route_mod.run_fused(
                        topk_ids, self.board_ptrs, self._split_v[idx], self.split_exact,
                        self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                        self._cnt_v[idx], conf_tr, None, self._true_ema_v[idx], self.true_ema_decay,
                        c_msave, c_step, c_off,
                        idx, self.NL, self.jit_epoch,
                        self.late_block_m, self.local_late_min_quota, WF_ITERS, self.mtile_mode,
                        evt_first, wait_pull,
                    )
                    wait_pull = 0
                    ran_fused = True
                else:
                    self.late_mod.run(
                        topk_ids.view(-1), self.board_ptrs, self._split_v[idx], self.split_exact,
                        self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                        self._cnt_v[idx], conf_tr, None, self._true_ema_v[idx], self.true_ema_decay,
                        int(topk_ids.shape[0]), self.topk, c_msave, c_step, c_off,
                        idx, self.NL, self.jit_epoch,
                        self.late_block_m, self.local_late_min_quota, WF_ITERS, self.mtile_mode, evt_first,
                    )
                    ran_late_v3 = True
            else:
                c = self._la_cfg_np
                c[0], c[1], c[2], c[3], c[4] = idx, self.NL, self.board_epoch, self.min_quota, self.block_m
                c[5], c[6], c[7], c[8], c[9] = -1, WF_ITERS, 0, 0, 1
                c[10], c[11], c[12], c[13], c[14] = self.donor_mode, self.jit_epoch, 0, 0, 1
                c[15], c[16], c[17] = wait_plan, 0, self.score_act[idx]
                self.la_mod.run(
                    self.la_empty, self.bias[idx], None, None, None, None, None, None,
                    self.board_ptrs, self._ghist_v[idx], self._rep_v[idx], self._rep_out_v[idx],
                    self._split_v[idx], self.la_stat, None, None, None,
                    self._conf_S_v[idx], self._conf_tail_v[idx], self._dual_q12_v[idx],
                    None, self._jit_g_v[idx], self._jit_sp_v[idx], self._jit_ed_v[idx],
                    self._la_cfg, 0.0, self.donor_tau,
                )

        if tl_on:
            self._tl.mark_after_solve(idx, main)
            if wait_pull != 0:
                main.wait_event(self.jit_done_evt[idx])
                wait_pull = 0
            self._tl.mark_after_wait(idx, main)

        if (not ran_fused) and topk_ids.shape[0] > 0:
            if ran_late_v3:
                self.route_v2_mod.run_exact(
                    topk_ids.view(-1), self.split_exact, self.late_blk_quota,
                    self.LP, self.EH, self.E, self.NREP, wait_pull,
                )
            else:
                if topk_ids.is_contiguous() and topk_ids.dtype in (torch.int32, torch.int64):
                    self.route_v2_mod.run_plan(
                        topk_ids, self._split_v[idx], self._cnt_v[idx], conf_tr,
                        self.LP, self.EH, self.E, 1, c_msave, c_step, wait_pull,
                    )
                else:
                    t32 = topk_ids.to(torch.int32).contiguous()
                    self.route_v2_mod.run_plan(
                        t32, self._split_v[idx], self._cnt_v[idx], conf_tr,
                        self.LP, self.EH, self.E, 1, c_msave, c_step, wait_pull,
                    )
                    topk_ids = t32.to(topk_ids.dtype)
        elif wait_pull != 0:
            main.wait_event(self.jit_done_evt[idx])

        m_hs = int(hidden_states.shape[0])
        _unseen_m = False
        if self._use_ce and m_hs > 0:
            m_key = (m_hs >> 6) if m_hs >= 64 else m_hs
            if m_key not in self._ce_seen_layer_m:
                _unseen_m = True
                self.ce_puller.wait_all_issued()
                self._ce_step_last_h.clear()
                self._ce_seen_layer_m.add(m_key)

        if ce_h is not None:
            if self._use_safe_step or _unseen_m or m_hs <= 16:
                copied = self.ce_puller.wait_issued_fast(ce_h[0])
                if copied > 0:
                    self.ce_puller.wait_stream_fast(self._main_stream_ptr, ce_h[1], ce_h[2])
            else:
                self.ce_puller.wait_stream_fast(self._main_stream_ptr, ce_h[1], ce_h[2])
        if tl_on:
            self._tl.mark_after_route(idx, main)

        nxt = idx + 1
        if self.la_pos != "post_moe" and nxt < self.NL and self.la_rows > 0 and m_hs > 0:
            want_plan = (self._step_allow_copy is None) or self._step_allow_copy[nxt]
            if want_plan or self._step_do_conf:
                # Adapt stride on token-compressed layers (e.g. DSV4.1 compress_ratios=2) AND
                # stagger DP=1 TP ranks by la_off=(me*eff_sub)//R for 100% disjoint full-batch LA + 8x conf samples!
                eff_sub = max(1, m_hs // self.la_rows) if m_hs >= self.la_rows else 1
                la_off = ((self.me * eff_sub) // self.R) if (self.rep_scale > 1 and eff_sub > 1) else 0
                la_x = hidden_states[la_off::eff_sub] if eff_sub > 1 else hidden_states
                if la_x.shape[0] > self.la_rows:
                    la_x = la_x[: self.la_rows]
                m_la = int(la_x.shape[0])
                if m_la > self.la_logits_max_m:
                    self.la_logits_max_m = max(m_la, self.la_logits_max_m * 2)
                    self.la_logits_buf = torch.empty((self.la_logits_max_m, self.E), dtype=torch.float32, device=self.dev)
                if self._is_after:
                    # Defer 2-SM LA to post_moe(idx): overlaps Attention(nxt), ZERO main-stream stall & ZERO MoE SM steal!
                    self._la_deferred[idx] = (la_x, m_hs)
                else:
                    self._launch_la(idx, nxt, la_x, m_hs=m_hs, inline=self._is_inline)
                    if self.pull_gate == "early" and want_plan:
                        self._launch_next_plan_pull(idx, nxt, gate="none")

        if tl_on:
            self._tl.mark_after_trig(idx, main)
        self._pclb_py_ms += (time.perf_counter() - _tp0) * 1e3
        return topk_ids

    def _launch_la(
        self, idx: int, nxt: int, la_x: torch.Tensor, *, m_hs: int, inline: bool,
        use_post_wt: bool = False, force_evt: bool = False,
    ) -> None:
        main = self._main_stream
        tl_on = self._tl.active
        m_la = int(la_x.shape[0])
        gw_t = self.gate_wt_post[nxt] if use_post_wt else self.gate_wt[nxt]
        if inline:
            ls = main
        else:
            self.hs_ready_evt[idx].record(main)
            ls = self.la_stream
            la_x.record_stream(ls)
            torch.cuda.set_stream(ls)
        try:
            if not inline:
                ls.wait_event(self.hs_ready_evt[idx])
            if tl_on:
                self._tl.mark_la_start(nxt, m_la, ls)
            if inline:
                out_buf = self.la_logits_buf[:m_la]
                if self._mm_out_ok:
                    try:
                        logits = torch.mm(la_x, gw_t, out_dtype=torch.float32, out=out_buf)
                    except Exception:
                        self._mm_out_ok = False
                        out_buf.copy_(torch.mm(la_x, gw_t))
                        logits = out_buf
                else:
                    out_buf.copy_(torch.mm(la_x, gw_t))
                    logits = out_buf
            else:
                logits = self._la_gemm_capped(la_x, gw_t, self.la_logits_buf[:m_la], num_sms=self.la_sms)
            if tl_on:
                self._tl.mark_la_after_gemm(nxt, ls)
            c_st = self.conf_row_stride if (self.donor_mode >= 2 and self.conf_m_save > 0 and nxt > 0) else 1
            c_ms = min(self.conf_m_save, (m_la + c_st - 1) // c_st) if (self.donor_mode >= 2 and self.conf_m_save > 0 and nxt > 0) else 0
            la_top_out = self.conf_la_views[self.conf_buf_cur][nxt] if c_ms > 0 else None
            if self.donor_mode <= 4:
                self.la_cnt_v2_mod.run(
                    logits, self.bias[nxt],
                    self.b_c[nxt], self.b_cp[nxt] if self.dual_on else None,
                    self.b_done[nxt], self.la_bar[nxt], la_top_out,
                    c_ms, c_st, int(self.dual_on),
                    self.inline_cnt_blocks if inline else self.la_sms,
                    self.score_act[nxt],
                    m_hs,
                )
            else:
                c = self._la_cfg_np
                c[0], c[1], c[2], c[3], c[4] = -1, self.NL, self.board_epoch, self.min_quota, self.block_m
                c[5], c[6], c[7], c[8], c[9] = -1, WF_ITERS, 0, 0, 1
                c[10], c[11], c[12], c[13], c[14] = self.donor_mode, self.jit_epoch, 0, c_ms, c_st
                c[15], c[16], c[17] = 0, (self.inline_cnt_blocks if inline else self.la_sms), self.score_act[nxt]
                self.la_mod.run(
                    logits, self.bias[nxt], None, None,
                    self.b_c[nxt], self.b_cp[nxt] if self.dual_on else None,
                    self.b_done[nxt], self.la_bar[nxt],
                    self.board_ptrs, self.ghist_dev[idx], self.rep_dev[idx], None,
                    self.split_dev[idx], self.la_stat, la_top_out, None, None,
                    None, None, None, None, None, None, None,
                    self._la_cfg, 0.0, self.donor_tau,
                )
            if tl_on:
                self._tl.mark_la_end(nxt, ls)
            if (not inline) or self.pull_gate == "early" or force_evt:
                self.la_done_evt[nxt].record(ls)
                self.la_pending[nxt] = True
        finally:
            if not inline:
                torch.cuda.set_stream(main)

    def _launch_next_plan_pull(self, idx: int, nxt: int, *, gate: str = "post") -> None:
        la_evt = self.la_done_evt_ptrs[nxt] if self.la_pending[nxt] else 0
        self.la_pending[nxt] = False
        if self._step_allow_copy is not None:
            allow_copy = self._step_allow_copy[nxt]
        else:
            allow_copy = (
                (self.pace_stride <= 1)
                or ((not self.pace_l0) and (nxt == 0))
                or (((nxt + self.zg_steps) % self.pace_stride) == 0)
            )
        eff_smg = self.swap_min_gain if allow_copy else 0x3FFFFFFF
        use_ce = self._use_ce
        ac = self._after_cfg_np
        ac[1] = nxt
        ac[15] = eff_smg
        ac[18] = 1 | (2 if gate == "post" else 0) | (4 if use_ce else 0)
        ac[20] = self.post_moe_evt_ptrs[idx] if gate in ("post", "late") else 0
        ac[21] = la_evt
        ac[22] = self.jit_plan_evt_ptrs[nxt]
        ac[23] = self.jit_done_evt_ptrs[nxt]
        if self._tl.active:
            if gate == "late":
                self.post_moe_evt[idx].record(self._main_stream)
            self._tl.mark_copy_start(nxt, self.copy_stream, post_evt=(self.post_moe_evt[idx] if gate == "late" else None), la_evt=(self.la_done_evt[nxt] if la_evt != 0 else None))
        has_conf = (nxt > 0) and (self.donor_mode >= 2)
        need_sp = self.split_mode not in ("true", "dp_true")
        self.jit_mod.run_after_moe(
            self.board_ptrs, self._ghist_v[nxt], self.own_cur_flat, self.jit_plan_call_dev,
            self.jit_barrier_dev, self.jit_stat,
            self._conf_S_v[nxt] if has_conf else None,
            self._conf_tail_v[nxt] if has_conf else None,
            self._dual_q12_v[nxt] if has_conf else None,
            self._conf_far_p_v[nxt] if has_conf else None,
            self._true_ema_v[nxt],
            self._jit_g_v[nxt] if need_sp else None,
            self._jit_sp_v[nxt] if need_sp else None,
            self._jit_ed_v[nxt] if need_sp else None,
            self.b_dir_flat, self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev,
            self._after_cfg, self.donor_tau, self.bayes_wmax,
        )
        self.jit_plan_pending[nxt] = True
        if use_ce:
            h = self.ce_puller.submit_fast(
                nxt, self.jit_epoch,
                self.post_moe_evt_ptrs[idx] if gate == "post" else 0,
            )
            assert h is not None, f"VLLM_PCLB CE puller ring full at layer {nxt}"
            self.ce_handles[nxt] = h
            self._last_ce_h = h
            self.jit_pending[nxt] = False
        else:
            self.jit_pending[nxt] = True

    def post_moe(self, idx: int) -> None:
        if not self.step_active:
            return
        if self.mid_la and self.mid_post_moe and self._mid_host_shift:
            pend = self._mid_post_pending[idx]
            if pend is not None:
                self._mid_post_pending[idx] = None
                _tp_m = time.perf_counter()
                self._launch_mid_post_moe(idx, pend)
                self._pclb_py_ms += (time.perf_counter() - _tp_m) * 1e3
        if self.batch_end > 0 and idx + 1 < self.NL:
            return
        if (
            self._is_exact_async
            and not self._tl.active
            and idx + 1 < self.NL
            and self._ea_skip_launch
            and self._step_allow_copy is not None
            and not self._step_allow_copy[idx]
        ):
            return
        _tp0 = time.perf_counter()
        if self._tl.active:
            self._tl.mark_post(idx, self._main_stream)
        if self._is_exact_async:
            if self.batch_end > 0:
                sample_gap = (
                    self.me == 0
                    and self._gap_end_evt is not None
                    and (
                        self.n_prefill == 4
                        or (self.log_every > 0 and (self.n_prefill % self.log_every) == (self.log_every - 1))
                    )
                )
                if sample_gap:
                    self._gap_end_evt.record(self._main_stream)
                    self._gap_sample_next = True
                next_je = (self.jit_epoch % EPOCH_MASK) + 1
                ec = self._ea_cfg_np
                ec[1] = self.active_layers
                ec[4] = self.board_epoch
                ec[5] = next_je
                ec[7] = 1
                ec[8] = self._ea_base_mtile
                if self.o1_plan:
                    ec[12] = self.o1_max_swaps
                ec[17] = 0
                ec[18] = self.batch_pull_blocks
                ec[21] = self._batch_done_evt_ptr
                ec[22] = 0
                if sample_gap:
                    self.post_moe_evt[idx].record(self._main_stream)
                    self.copy_stream.wait_event(self.post_moe_evt[idx])
                    self._gap_bstart_evt.record(self.copy_stream)
                    post_ptr = 0
                else:
                    post_ptr = self.post_moe_evt_ptrs[idx]
                if self._mid_commit and self._mid_host_shift and self._mid_ck_h:
                    # (C) main never waited on lookahead: order batch_end's SM pull strictly after every mid CE DMA
                    #     of this step on copy_stream only (host-mapped ckpt-done flags; guard can force them open).
                    if self._mid_use_safe:
                        self.ce_puller.wait_all_issued()
                    for _ck, _h in self._mid_ck_h:
                        self.ce_puller.wait_addr_fast(self.copy_stream_ptr, self._mid_landed_ptr + 4 * (self.NL + _ck), _h[2])
                if self.mid_la and self.mid_calib and self._mid_host_shift and self._mid_l_min < self.active_layers:
                    cc = self._mid_cal_cfg_np
                    cc[4] = self._mid_cal_buf
                    cc[5] = self._mid_cal_epoch
                    flag_t = self._mid_shift_flag if self.mid_sh_thr > 0.0 else self._mid_shift_flag_one
                    if self.mid_cal_async:
                        # (D) snapshot cnt_dev on copy_stream (before plan_batch_o1 zeroes it), run batch_end first,
                        #     and run calib_update on a low-priority side stream -> no longer extends the step gap.
                        if post_ptr != 0:
                            self.post_moe_evt[idx].record(self._main_stream)
                            self.copy_stream.wait_event(self.post_moe_evt[idx])
                            post_ptr = 0
                        with torch.cuda.stream(self.copy_stream):
                            self._cal_cnt_snap.copy_(self.cnt_dev)
                        self._cal_snap_evt.record(self.copy_stream)
                        self._cal_stream.wait_event(self._cal_snap_evt)
                        cc[9] = self._cal_stream_ptr
                        cc[10] = 0
                        self.mid_la_mod.run_calib_update(
                            self.board_ptrs, self.conf_ptrs, self._cal_cnt_snap, flag_t,
                            self.conf_J, self.conf_cnt, self.conf_dJ, self.conf_S, self.conf_tail,
                            self.dual_ema, self.dual_q12, self.dual_scalars, self._mid_stat,
                            self._mid_cal_cfg, self.conf_shrink, self.conf_decay, self.conf_decay_hi,
                        )
                        self._cal_done_evt.record(self._cal_stream)
                        self._cal_pending = True
                    else:
                        cc[9] = self.copy_stream_ptr
                        cc[10] = post_ptr
                        self.mid_la_mod.run_calib_update(
                            self.board_ptrs, self.conf_ptrs, self.cnt_dev, flag_t,
                            self.conf_J, self.conf_cnt, self.conf_dJ, self.conf_S, self.conf_tail,
                            self.dual_ema, self.dual_q12, self.dual_scalars, self._mid_stat,
                            self._mid_cal_cfg, self.conf_shrink, self.conf_decay, self.conf_decay_hi,
                        )
                        post_ptr = 0
                ec[20] = post_ptr
                self.exact_async_mod.run_batch_end(
                    self.board_ptrs, self.cnt_dev, self.split_dev, self.true_hist_ema,
                    self.own_cur_flat, self.cur_all_flat, self.jit_plan_batch_dev,
                    self.jit_barrier_dev, self.jit_stat, self.b_dir_flat,
                    self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev,
                    self._ea_cfg, self.true_ema_decay,
                )
                if sample_gap:
                    self._gap_bend_evt.record(self.copy_stream)
                    self._gap_b_ready = True
                self._ea_batch_pending = True
                self._pclb_py_ms += (time.perf_counter() - _tp0) * 1e3
            elif idx < self.active_layers:
                allow_copy = 1 if (self._step_allow_copy is None or self._step_allow_copy[idx]) else 0
                if allow_copy or (not self._ea_skip_launch):
                    next_je = (
                        ((self._ea_layer_je[idx] % EPOCH_MASK) + 1)
                        if (self._ea_skip_launch and allow_copy)
                        else (self._ea_layer_je[idx] if self._ea_skip_launch else ((self.jit_epoch % EPOCH_MASK) + 1))
                    )
                    step_ep = self.board_epoch
                    ec = self._ea_cfg_np
                    ec[1] = idx
                    ec[4] = step_ep
                    ec[5] = next_je
                    ec[7] = allow_copy
                    ec[8] = self._ea_base_mtile
                    ec[20] = self.post_moe_evt_ptrs[idx]
                    ec[21] = self.jit_done_evt_ptrs[idx]
                    ec[22] = self.jit_plan_evt_ptrs[idx] if self._tl.active else 0
                    if self._tl.active:
                        self.post_moe_evt[idx].record(self._main_stream)
                        self._tl.mark_copy_start(idx, self.copy_stream, post_evt=self.post_moe_evt[idx], la_evt=None)
                    self.exact_async_mod.run_post_moe(
                        self.board_ptrs, self._cnt_v[idx], self._split_v[idx], self._true_ema_v[idx],
                        self.own_cur_flat, self.cur_all_flat, self.jit_plan_call_dev,
                        self.jit_barrier_dev, self.jit_stat, self.b_dir_flat,
                        self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev,
                        self._ea_cfg, self.true_ema_decay,
                        None, None,
                    )
                    if self._ea_skip_launch and allow_copy:
                        self._ea_layer_je[idx] = next_je
                    self._ea_pending[idx] = True
                    if allow_copy and self._use_ce:
                        h = self.ce_puller.submit_fast(idx, next_je, 0)
                        assert h is not None, f"VLLM_PCLB CE puller ring full at layer {idx}"
                        self._ea_ce_handles[idx] = h
                        self._ea_last_ce_h = h
                self._pclb_py_ms += (time.perf_counter() - _tp0) * 1e3
            if idx + 1 < self.NL:
                return
            self.step_active = False
            if self._probe is not None:
                self._probe.end(self._main_stream)
            if self._prof_pushed:
                torch.cuda.nvtx.range_pop()
                self._prof_pushed = False
            was_new_high = self._ce_is_new_high
            was_unseen = self._ce_is_unseen_tok
            if was_new_high:
                self._ce_max_tok = max(self._ce_max_tok, self.tok_step)
                self._ce_is_new_high = False
            if was_unseen:
                self._ce_seen_toks.add(self._ce_tok_key)
                self._ce_is_unseen_tok = False
            td0 = time.perf_counter()
            want_log = (
                self.me == 0
                and (
                    self.n_prefill == 5
                    or (self.log_every > 0 and self.n_prefill % self.log_every == 0)
                )
            )
            if self.ce_puller is not None:
                if self._mid_use_ce and not self._use_ce:
                    if self._mid_host_shift:
                        for _l in range(self.NL):
                            if self._has_mid_wait(_l):
                                self._wait_mid_ce(_l, self.tok_step)
                        if self._mid_use_safe or was_unseen or self._tl.active:
                            self.ce_puller.wait_all_issued()
                            self._mid_step_ce_h.clear()
                        else:
                            if self._mid_last_ce_h is not None:
                                self._mid_step_ce_h.append(self._mid_last_ce_h)
                            self.ce_puller.poll()
                    self._mid_last_ce_h = None
                else:
                    need_drain = (
                        self.ce_end_drain
                        or was_new_high
                        or (not self.ce_end_drain and was_unseen)
                        or self.n_prefill <= self.ce_warm_steps
                        or self._tl.active
                    )
                    if need_drain:
                        self.ce_puller.wait_all_issued()
                        self._ea_step_ce_h.clear()
                    elif self._ea_last_ce_h is not None:
                        self._ea_step_ce_h.append(self._ea_last_ce_h)
                    self._ea_last_ce_h = None
            td1 = time.perf_counter()
            if not want_log:
                self._post_end_t = td1
            if self._step_t0 > 0.0:
                self._cpu_step_ms += (td0 - self._step_t0) * 1e3
                self._cpu_drain_ms += (td1 - td0) * 1e3
                self._cpu_steps += 1
            if self._tl.active:
                self._tl.begin_rec = False
                self._tl.finish_and_dump(jit_plan_evt=self.jit_plan_evt, jit_done_evt=self.jit_done_evt, jit_plan_dev=self.jit_plan_dev, jit_stat_dev=self.jit_stat)
            if want_log:
                err = self.err_dev.cpu().tolist()
                st = self.jit_stat.cpu().tolist()[:6]
                ce_s = f" ce={self.ce_puller.stats_dict()}" if self.ce_puller is not None else ""
                cs = max(self._cpu_steps, 1)
                gap_s = ""
                if self.batch_end > 0:
                    g_cpu = self._gap_cpu_ms / max(self._gap_cpu_n, 1)
                    g_gpu = -1.0
                    g_pre0 = -1.0
                    g_batch = -1.0
                    try:
                        if self._gap_sample_ready:
                            g_gpu = float(self._gap_end_evt.elapsed_time(self._gap_begin_evt))
                            g_pre0 = float(self._gap_end_evt.elapsed_time(self._gap_pre0_evt))
                            self._gap_sample_ready = False
                        if self._gap_b_ready:
                            self._gap_bend_evt.synchronize()
                            g_batch = float(self._gap_bstart_evt.elapsed_time(self._gap_bend_evt))
                            self._gap_b_ready = False
                    except Exception:
                        pass
                    gap_s = f" gap(cpu={g_cpu:.2f}ms,gpu={g_gpu:.2f}ms,pre0={g_pre0:.2f}ms,batch={g_batch:.2f}ms)"
                    self._gap_cpu_ms = 0.0
                    self._gap_cpu_n = 0
                mid_s = ""
                if self._mid_stat is not None:
                    ms = self._mid_stat.cpu().tolist()
                    cn = max(ms[7], 1) if len(ms) >= 8 else 1
                    rc = (ms[5] / (65536.0 * cn)) if (len(ms) >= 8 and ms[7] > 0) else -1.0
                    cc = (ms[6] / (65536.0 * cn)) if (len(ms) >= 8 and ms[7] > 0) else -1.0
                    cm_s = ""
                    if self._mid_commit:
                        cs4 = self._mid_cm_stat.cpu().tolist()
                        cm_s = f",o1_veto={ms[8]},o1_plan={ms[9]},snap(veto={cs4[1]},ready={cs4[2]},inflight={cs4[3]})"
                    mid_s = (
                        f" mid(hsh={self._mid_host_shift_cnt}/{self.n_prefill},"
                        f"chk={ms[0]},tr={ms[1]},cp={ms[2]},pl={ms[3]},to={ms[4]},"
                        f"raw_cos={rc:.4f},cal_cos={cc:.4f},n={ms[7] if len(ms) >= 8 else 0}"
                        f",mode=L{int(self.mid_local)}R{int(self._mid_range)}C{int(self._mid_commit)}D{int(self.mid_cal_async)}{cm_s})"
                    )
                logger.info(
                    "VLLM_PCLB telemetry rank=0 prefill=%d decode=%d bypass=%d gemm=%s cpu_ms=%.2f py_ms=%.2f drain_ms=%.2f%s err=%s stat=%s%s%s",
                    self.n_prefill, self.n_decode, self.n_static_bypass, self.la_gemm_backend,
                    self._cpu_step_ms / cs, self._pclb_py_ms / cs, self._cpu_drain_ms / cs, gap_s, err, st, mid_s, ce_s,
                )
                self._cpu_step_ms = 0.0
                self._pclb_py_ms = 0.0
                self._cpu_drain_ms = 0.0
                self._cpu_steps = 0
            return
        nxt = idx + 1
        if nxt < self.NL:
            if self.la_pos == "post_moe":
                return
            want_plan = (self._step_allow_copy is None) or self._step_allow_copy[nxt]
            la_item = self._la_deferred[idx]
            if la_item is not None:
                self._la_deferred[idx] = None
                la_x, la_m_hs = la_item
                self._launch_la(idx, nxt, la_x, m_hs=la_m_hs, inline=False)  # hs_ready recorded after MoE(idx)
                if want_plan:
                    self._launch_next_plan_pull(idx, nxt, gate="none" if self.pull_gate == "early" else self.pull_gate)
            elif want_plan and not self.jit_plan_pending[nxt]:
                self._launch_next_plan_pull(idx, nxt, gate=self.pull_gate if self.pull_gate != "early" else "late")
            self._pclb_py_ms += (time.perf_counter() - _tp0) * 1e3
        else:
            self.step_active = False
            self.zg_prev_tok = self.tok_step
            self.zg_prev_scale = self.la_scale
            was_new_high = self._ce_is_new_high
            was_unseen = self._ce_is_unseen_tok
            if was_new_high:
                self._ce_max_tok = max(self._ce_max_tok, self.tok_step)
                self._ce_is_new_high = False
            if was_unseen:
                self._ce_seen_toks.add(self._ce_tok_key)
                self._ce_is_unseen_tok = False
            td0 = time.perf_counter()
            want_log = (
                self.me == 0
                and (
                    self.n_prefill == 5
                    or (self.log_every > 0 and self.n_prefill % self.log_every == 0)
                )
            )
            if self.ce_puller is not None:
                need_drain = (
                    self.ce_end_drain
                    or was_new_high
                    or (not self.ce_end_drain and was_unseen)
                    or self.n_prefill <= self.ce_warm_steps
                    or self._tl.active
                )
                if need_drain:
                    self.ce_puller.wait_all_issued()
                    self._ce_step_last_h.clear()
                elif self._last_ce_h is not None:
                    self._ce_step_last_h.append(self._last_ce_h)
                self._last_ce_h = None
            td1 = time.perf_counter()
            if self._step_t0 > 0.0:
                self._cpu_step_ms += (td0 - self._step_t0) * 1e3
                self._cpu_drain_ms += (td1 - td0) * 1e3
                self._cpu_steps += 1
            if self._tl.active:
                if self.la_pos == "post_moe":
                    self._tl.begin_rec = False
                self._tl.finish_and_dump(jit_plan_evt=self.jit_plan_evt, jit_done_evt=self.jit_done_evt, jit_plan_dev=self.jit_plan_dev, jit_stat_dev=self.jit_stat)
            if want_log:
                err = self.err_dev.cpu().tolist()
                st = self.jit_stat.cpu().tolist()[:6]
                ce_s = f" ce={self.ce_puller.stats_dict()}" if self.ce_puller is not None else ""
                cs = max(self._cpu_steps, 1)
                logger.info(
                    "VLLM_PCLB telemetry rank=0 prefill=%d decode=%d bypass=%d gemm=%s cpu_ms=%.2f py_ms=%.2f drain_ms=%.2f err=%s stat=%s%s",
                    self.n_prefill, self.n_decode, self.n_static_bypass, self.la_gemm_backend,
                    self._cpu_step_ms / cs, self._pclb_py_ms / cs, self._cpu_drain_ms / cs, err, st, ce_s,
                )
                self._cpu_step_ms = 0.0
                self._pclb_py_ms = 0.0
                self._cpu_drain_ms = 0.0
                self._cpu_steps = 0


def _init_vllm_lplb(moe_model, eplb_state) -> None:
    """Instantiate our exact GPU 5-IPM LPLBSolver for every MoE layer in vLLM."""
    from vllm.distributed.parallel_state import get_ep_group
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    try:
        import triton as _tg_lplb
        _orig_np2_lplb = getattr(_tg_lplb, "next_power_of_2", None)
    except Exception:
        _tg_lplb = None
        _orig_np2_lplb = None
    try:
        from sglang.kernels.ops.lplb import cuda_solver
        from sglang.kernels.ops.lplb.torch_solver import warmup as ipm_warmup
    finally:
        if _tg_lplb is not None and _orig_np2_lplb is not None:
            _tg_lplb.next_power_of_2 = _orig_np2_lplb

    ep_grp = get_ep_group()
    R = int(ep_grp.world_size)
    mstate = next(iter(eplb_state.model_states.values()))
    p2l_all = mstate.physical_to_logical_map
    l2p_all = mstate.logical_to_physical_map
    cnt_all = mstate.logical_replica_count

    class _MiniLplbLayer:
        def __init__(self, p2l, l2p, nvalid):
            dev = p2l.device
            self.E = l2p.shape[0]
            self.P = p2l.shape[0]
            self.l2p = l2p.to(torch.int64).contiguous()
            self.l2p_i32 = l2p.to(torch.int32).contiguous()
            self.nvalid = nvalid.to(torch.int32).contiguous()
            self.ep_group = ep_grp
            lp = self.P // R
            logcnt = torch.bincount(p2l, minlength=self.E)
            self.log_single = torch.nonzero(logcnt == 1).flatten().to(torch.int64)
            self.phy_single = self.l2p[self.log_single, 0]
            self.log_rep = torch.nonzero(logcnt > 1).flatten().to(torch.int64)
            self.phy_rep = torch.nonzero(logcnt[p2l] > 1).flatten().to(torch.int64)
            B_full = torch.zeros((R, self.P), dtype=torch.float32, device=dev)
            for r in range(R):
                B_full[r, r * lp : (r + 1) * lp] = 1.0
            self.B1 = B_full[:, self.phy_single].contiguous()
            B2 = B_full[:, self.phy_rep]
            C = torch.zeros((len(self.log_rep), len(self.phy_rep)), dtype=torch.float32, device=dev)
            p2l_rep = p2l[self.phy_rep]
            for i in range(len(self.log_rep)):
                C[i, p2l_rep == self.log_rep[i]] = 1.0
            A_top = torch.hstack([C, torch.zeros((len(self.log_rep), R + 1), dtype=torch.float32, device=dev)])
            A_bot = torch.hstack([B2, torch.eye(R, dtype=torch.float32, device=dev), torch.full((R, 1), -1.0, dtype=torch.float32, device=dev)])
            self.A_base = torch.vstack([A_top, A_bot]).contiguous()
            nc = self.A_base.shape[0]
            nv = self.A_base.shape[1] + 1
            self.c_vec = torch.zeros(nv, dtype=torch.float32, device=dev)
            self.c_vec[-2] = 1.0
            self.c_vec[-1] = 1000.0
            self.A_row_sum = self.A_base.sum(dim=1).contiguous()
            self.A_full = torch.empty((nc, nv), dtype=torch.float32, device=dev)
            self.A_full[:, : nv - 1].copy_(self.A_base)
            self.b = torch.empty(nc, dtype=torch.float32, device=dev)
            self.t1 = torch.empty(len(self.log_single), dtype=torch.float32, device=dev)
            self.x = torch.empty(nv, dtype=torch.float32, device=dev)
            self.prob = torch.empty(self.l2p.shape, dtype=torch.float32, device=dev)
            ipm_warmup(nc, nv, num_iters=5, device=dev)

        def map_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
            dev = topk_ids.device
            counts = torch.zeros(self.E + 1, dtype=torch.int32, device=dev)
            flat = topk_ids.reshape(-1).to(torch.int64)
            safe = torch.where((flat >= 0) & (flat < self.E), flat, self.E)
            counts.scatter_add_(0, safe, torch.ones_like(safe, dtype=torch.int32))
            gc = counts[: self.E].float()
            dist.all_reduce(gc, op=dist.ReduceOp.SUM, group=self.ep_group.device_group)
            cuda_solver.prep_lp_inputs(
                self.A_full, self.b, self.t1, gc,
                self.log_single, self.log_rep, self.B1, self.A_row_sum,
            )
            cuda_solver.solve_ipm(self.A_full, self.b, self.c_vec, result=self.x)
            cuda_solver.extract_log2phy_prob(
                self.prob, self.x, self.t1, self.phy_single, self.phy_rep, self.l2p,
            )
            orig_dtype = topk_ids.dtype
            n = topk_ids.numel()
            idx_u = torch.arange(n, dtype=torch.int64, device=dev)
            rv = (((idx_u * 2654435761) ^ (idx_u >> 16)) & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)
            out = cuda_solver.dispatch_probability(
                topk_ids.to(torch.int32).contiguous(), self.prob, self.l2p_i32, random_vals=rv
            )
            return out.to(orig_dtype)

    try:
        from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import DeepGemmMegaMoEExperts
        _lplb_types: tuple = (MoERunner, DeepGemmMegaMoEExperts)
    except Exception:
        DeepGemmMegaMoEExperts = None
        _lplb_types = (MoERunner,)
    eplb_layers = getattr(moe_model, "moe_layers", None)
    if eplb_layers and len(eplb_layers) == p2l_all.shape[0] and all(isinstance(m, _lplb_types) for m in eplb_layers):
        lplb_runners = list(eplb_layers)
    else:
        lplb_runners = [mod for _, mod in moe_model.named_modules() if isinstance(mod, _lplb_types)]
    idx = 0
    for mod in lplb_runners:
        if DeepGemmMegaMoEExperts is not None and isinstance(mod, DeepGemmMegaMoEExperts):
            _MEGA_TO_IDX[id(mod)] = idx
            if getattr(mod, "eplb_state", None) is not None:
                mod.eplb_state.logical_to_physical_map = None
        else:
            _ROUTER_TO_IDX[id(mod.router)] = idx
        _LPLB_SOLVERS[idx] = _MiniLplbLayer(p2l_all[idx], l2p_all[idx], cnt_all[idx])
        idx += 1
    if ep_grp.rank_in_group == 0:
        logger.info("VLLM_LPLB (5-IPM CUDA) installed for %d MoE layers (R=%d, s=2)", idx, R)


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    use_pclb = os.environ.get("VLLM_PCLB", "0").strip() == "1"
    use_lplb = os.environ.get("VLLM_LPLB", "0").strip() == "1"
    if not (use_pclb or use_lplb):
        return
    if use_pclb:
        os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    _INSTALLED = True

    from vllm.distributed.eplb.eplb_state import EplbState

    # 1. Patch initial physical_to_logical_map so weights load directly in homes-first (PCLB) or xrank (LPLB)!
    orig_build_map = EplbState.build_initial_global_physical_to_logical_map

    @staticmethod
    def _patched_build_map(num_routed_experts: int, num_redundant_experts: int):
        if num_redundant_experts > 0 and num_redundant_experts % K_RED == 0:
            R = num_redundant_experts // K_RED
            if R >= 2 and num_routed_experts % R == 0:
                EH = num_routed_experts // R
                out = []
                for r in range(R):
                    homes = list(range(r * EH, (r + 1) * EH))
                    if use_pclb:
                        out.extend(homes + [r * EH, r * EH + 1])
                    else:
                        out.extend(homes + [((r + 1) % R) * EH, ((r + 2) % R) * EH + 1])
                return out
        return orig_build_map(num_routed_experts, num_redundant_experts)

    EplbState.build_initial_global_physical_to_logical_map = _patched_build_map

    _LAST_DP_SYNC: list = [None, None]
    _LAST_SCHED_TOKS: list = [None]
    _CG_FULL = None
    _WORKER_HOOKS_DONE = [False]

    def _install_worker_hooks() -> None:
        nonlocal _CG_FULL
        if _WORKER_HOOKS_DONE[0]:
            return
        _WORKER_HOOKS_DONE[0] = True
        try:
            from vllm.config.compilation import CUDAGraphMode as _CGM
            _CG_FULL = _CGM.FULL
            import vllm.v1.worker.gpu.dp_utils as _dp_u
            import vllm.v1.worker.gpu.model_runner as _mr_u
            _orig_dispatch_dp = _dp_u.dispatch_cg_and_sync_dp

            def _patched_dispatch_dp(*args, **kwargs):
                bd, ds = _orig_dispatch_dp(*args, **kwargs)
                _LAST_DP_SYNC[0] = bd
                _LAST_DP_SYNC[1] = ds
                return bd, ds

            _dp_u.dispatch_cg_and_sync_dp = _patched_dispatch_dp
            _mr_u.dispatch_cg_and_sync_dp = _patched_dispatch_dp
        except Exception:
            pass
        # Host-only zero-GPU-cost scheduler batch-turnover hook (supports both V2 and V1 GPUModelRunner)
        for _mr_mod_name in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
            try:
                _mrm = __import__(_mr_mod_name, fromlist=["GPUModelRunner"])
                _mr_cls = getattr(_mrm, "GPUModelRunner", None)
                if _mr_cls is not None and hasattr(_mr_cls, "execute_model"):
                    _orig_exec = _mr_cls.execute_model

                    def _make_patched_exec(_oe):
                        def _patched_exec(self, scheduler_output, *args, **kwargs):
                            if not kwargs.get("dummy_run", False) and scheduler_output is not None:
                                _nst = getattr(scheduler_output, "num_scheduled_tokens", None)
                                if _nst:
                                    _LAST_SCHED_TOKS[0] = dict(_nst)
                            return _oe(self, scheduler_output, *args, **kwargs)
                        return _patched_exec

                    _mr_cls.execute_model = _make_patched_exec(_orig_exec)
            except Exception:
                pass
        from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
        _patch_router_and_runner(BaseRouter, MoERunner)

    # 2. Patch EplbState.add_model to install PCLB or LPLB runtime & worker-only hooks (ZERO CUDA init in APIServer!)
    orig_add_model = EplbState.add_model

    def _patched_add_model(self, model, model_config, model_name=None):
        _install_worker_hooks()
        orig_add_model(self, model, model_config, model_name=model_name)
        self.expert_rearrangement_step_interval = 10**9
        self.is_async = False
        global _PCLB_RT
        if use_pclb:
            _PCLB_RT = VllmPclbRuntime(model, self)
        elif use_lplb:
            _init_vllm_lplb(model, self)

    EplbState.add_model = _patched_add_model

    # 3. Patch EplbState.prepare_forward -> DP-lockstep PCLB begin_step, and disable unused EplbState.step()
    orig_prepare = EplbState.prepare_forward

    def _patched_prepare(self, model_config, num_unpadded_tokens, ubatch_slices=None):
        orig_prepare(self, model_config, num_unpadded_tokens, ubatch_slices=ubatch_slices)
        if _PCLB_RT is not None:
            bd, ds = _LAST_DP_SYNC
            if ds is not None and getattr(ds, "num_tokens_across_dp", None) is not None:
                max_tok_global = int(ds.num_tokens_across_dp.max().item())
            else:
                max_tok_global = int(num_unpadded_tokens)
            is_full_cg = (_CG_FULL is not None and bd is not None and getattr(bd, "cg_mode", None) == _CG_FULL)
            is_ext = (not torch.cuda.is_current_stream_capturing()) and (not is_full_cg) and (max_tok_global >= _PCLB_RT.roof_min_tokens)
            _PCLB_RT.begin_step(max(int(num_unpadded_tokens), 1), is_extend=is_ext, batch_toks=_LAST_SCHED_TOKS[0])

    EplbState.prepare_forward = _patched_prepare

    def _patched_eplb_step(self, is_dummy=False, is_profile=False, log_stats=False):
        return

    EplbState.step = _patched_eplb_step

    def _patch_router_and_runner(BaseRouter, MoERunner) -> None:
        # 4. Patch BaseRouter._apply_eplb_mapping
        orig_apply_map = BaseRouter._apply_eplb_mapping

        def _patched_apply_map(self, topk_ids: torch.Tensor) -> torch.Tensor:
            if use_pclb and _PCLB_RT is not None and id(self) in _ROUTER_TO_IDX:
                return topk_ids  # PCLB route kernel converts logical->home + redirects in one fused pass
            if use_lplb:
                idx = _ROUTER_TO_IDX.get(id(self))
                if idx is not None and idx in _LPLB_SOLVERS:
                    return _LPLB_SOLVERS[idx].map_ids(topk_ids)
            return orig_apply_map(self, topk_ids)

        BaseRouter._apply_eplb_mapping = _patched_apply_map

        # 5. Patch MoERunner._apply_quant_method for PCLB pre_moe + post_moe (zero per-layer import!)
        if use_pclb:
            from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
            _NO_OVERLAP = SharedExpertsOrder.NO_OVERLAP
            orig_apply_qm = MoERunner._apply_quant_method

            def _patched_apply_qm(
                self,
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids=None,
                shared_experts_overlapping=False,
            ):
                idx = _RUNNER_TO_IDX.get(id(self))
                rt = _PCLB_RT
                if rt is None or idx is None or self.routed_experts.quant_method.is_monolithic:
                    return orig_apply_qm(
                        self, hidden_states, router_logits, shared_experts_input,
                        input_ids=input_ids, shared_experts_overlapping=shared_experts_overlapping,
                    )
                self._maybe_apply_shared_experts(shared_experts_input, _NO_OVERLAP)
                topk_weights, topk_ids = self.router.select_experts(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    topk_indices_dtype=self._quant_method.topk_indices_dtype,
                    input_ids=input_ids,
                )
                topk_ids = rt.pre_moe(idx, hidden_states, topk_ids)
                fused_out = self.routed_experts.forward_modular(
                    x=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=self._shared_experts,
                    shared_experts_input=shared_experts_input,
                )
                rt.post_moe(idx)
                if shared_experts_overlapping:
                    assert self._shared_experts is not None
                    self._shared_experts.wait()
                return (
                    self._shared_experts.output if self._shared_experts is not None else None,
                    fused_out,
                )

            MoERunner._apply_quant_method = _patched_apply_qm
    # 6. Patch DeepGemmMegaMoEExperts weight-load mapping + forward for native MegaMoE PCLB + LPLB (e.g., DeepSeek-V4.1-Flash!)
    try:
        from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import DeepGemmMegaMoEExperts

        orig_mega_map_gid = DeepGemmMegaMoEExperts._map_global_expert_id

        def _patched_mega_map_gid(self, expert_id: int) -> list[int]:
            num_red = self.num_experts - self.num_logical_experts
            if num_red > 0:
                p2l = EplbState.build_initial_global_physical_to_logical_map(
                    self.num_logical_experts, num_red
                )
                return [
                    p - self.experts_start_idx
                    for p in range(self.experts_start_idx, self.experts_end_idx)
                    if p2l[p] == expert_id
                ]
            return orig_mega_map_gid(self, expert_id)

        DeepGemmMegaMoEExperts._map_global_expert_id = _patched_mega_map_gid

        orig_mega_fwd = DeepGemmMegaMoEExperts.forward

        def _patched_mega_fwd(self, hidden_states, topk_weights, topk_ids, shared_experts=None):
            idx = _MEGA_TO_IDX.get(id(self))
            if idx is not None:
                if use_pclb and _PCLB_RT is not None:
                    topk_ids = _PCLB_RT.pre_moe(idx, hidden_states, topk_ids)
                    out = orig_mega_fwd(self, hidden_states, topk_weights, topk_ids, shared_experts)
                    _PCLB_RT.post_moe(idx)
                    return out
                if use_lplb and idx in _LPLB_SOLVERS:
                    topk_ids = _LPLB_SOLVERS[idx].map_ids(topk_ids)
            return orig_mega_fwd(self, hidden_states, topk_weights, topk_ids, shared_experts)

        DeepGemmMegaMoEExperts.forward = _patched_mega_fwd
    except Exception:
        pass
