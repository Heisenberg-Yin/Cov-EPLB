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
                get_pclb_jit_mod,
                get_pclb_late_route_v4_mod,
                get_pclb_late_v3_mod,
                get_pclb_la_mod,
                get_pclb_la_cnt_v2_mod,
                get_pclb_route_mod,
                get_pclb_route_v2_mod,
            )
        except ImportError:
            from sglang.kernels.ops.moe.pclb_ops import (
                get_pclb_jit_mod,
                get_pclb_late_route_v4_mod,
                get_pclb_late_v3_mod,
                get_pclb_la_mod,
                get_pclb_la_cnt_v2_mod,
                get_pclb_route_mod,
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
        self.split_mode = g("VLLM_PCLB_SPLIT_MODE", "true" if self.rep_scale > 1 else "plan").lower()
        self.inline_cnt_blocks = max(1, int(g("VLLM_PCLB_INLINE_CNT_BLOCKS", "128")))
        self.late_min_quota = max(1, int(g("VLLM_PCLB_LATE_MIN_QUOTA", "16"))) * self.rep_scale
        self.local_late_min_quota = max(1, int(g("VLLM_PCLB_LATE_MIN_QUOTA", "16")))
        self.mtile_mode = int(g("VLLM_PCLB_MTILE_MODE", "1" if self.rep_scale > 1 else "0"))
        self.late_block_m = max(1, int(g("VLLM_PCLB_LATE_BLOCK_M", "128" if self.mtile_mode else str(self.block_m))))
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
        self.bias: list[Optional[torch.Tensor]] = []
        self.score_act: list[int] = []
        self.dev: Optional[torch.device] = None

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
        self.slot_nb = [int(v.shape[1]) for v in self.raw[0]]
        self.slot_bytes_total = sum(self.slot_nb)
        if self.pull_mode == "auto":
            # DeepGemmMegaMoE (e.g. DSV4.1 FP4, ~18 MB/slot) uses persistent 148-SM NVLink kernels;
            # pure GPU SM pull on copy_stream finishes in ~0.1 ms inside 2.5 ms Attention with 0 CE sync!
            self.pull_mode = "sm" if _MEGA_TO_IDX else "ce"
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

        # 2. Symmetric NVLink boards + confusion buffers
        nl, e_dim, k_dim = self.NL, self.E, self.K
        nle = nl * e_dim
        dn0 = HDR_WORDS + 4 * nle
        dir0 = (dn0 + nl + 1) & ~1
        self.board_words = dir0 + 2 * nl * k_dim * 2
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
        for b in range(2):
            base = b * buf_bytes + 16
            la_all = self._conf_slab.local[base : base + la_bytes].view(torch.int16).view(nl, CONF_SUB, la_k)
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
        self.dual_scalars = torch.zeros(nl, 2, dtype=torch.float32, device=dev) if self.dual_on else None

        # 3. Device buffers
        self.cnt_dev = torch.zeros(nl, self.P, dtype=torch.int32, device=dev)
        self.split_dev = torch.zeros(nl, self.P, dtype=torch.int32, device=dev)
        self.ghist_dev = torch.zeros(nl, e_dim, dtype=torch.int32, device=dev)
        self.rep_dev = torch.full((nl, self.NREP * 3), -1, dtype=torch.int32, device=dev)
        self.rep_out_dev = torch.full((nl, self.NREP * 3), -1, dtype=torch.int32, device=dev)
        self.err_dev = torch.zeros(2, dtype=torch.int32, device=dev)
        self.la_stat = torch.zeros(8, dtype=torch.int32, device=dev)
        self.jit_stat = torch.zeros(8, dtype=torch.int32, device=dev)
        self.board_barrier = torch.zeros(1, dtype=torch.int32, device=dev)
        self.la_bar = [torch.zeros(1, dtype=torch.int32, device=dev) for _ in range(nl)]
        self.ce_puller = None
        if self.pull_mode == "ce":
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
        for ev in self.hs_ready_evt + self.post_moe_evt + self.jit_plan_evt + self.jit_done_evt:
            ev.record(self.copy_stream)
        for ev in self.la_done_evt:
            ev.record(self.la_stream)
        self.post_moe_evt_ptrs = [int(ev.cuda_event) for ev in self.post_moe_evt]
        self.la_done_evt_ptrs = [int(ev.cuda_event) for ev in self.la_done_evt]
        self.jit_plan_evt_ptrs = [int(ev.cuda_event) for ev in self.jit_plan_evt]
        self.jit_done_evt_ptrs = [int(ev.cuda_event) for ev in self.jit_done_evt]
        assert self.war_evt_ptr != 0 and all(self.post_moe_evt_ptrs) and all(self.la_done_evt_ptrs)
        assert all(self.jit_plan_evt_ptrs) and all(self.jit_done_evt_ptrs)

        # 5. Compile & warm up CUDA + CUTLASS/CuTe kernels (sm_100a SASS v3!)
        self.route_mod = get_pclb_route_mod()
        self.route_v2_mod = get_pclb_route_v2_mod()
        self.la_mod = get_pclb_la_mod(self.R, self.E, self.topk)
        self.la_cnt_v2_mod = get_pclb_la_cnt_v2_mod(self.E, self.topk)
        self.jit_mod = get_pclb_jit_mod(self.R, self.E, self.topk)
        self.late_scratch = torch.zeros(self.E, dtype=torch.int32, device=dev)
        self.late_bar = torch.zeros(1, dtype=torch.int32, device=dev)
        self.split_exact = torch.zeros(self.E, dtype=torch.int32, device=dev)
        self.late_blk_hist = torch.zeros(32 * self.E, dtype=torch.int32, device=dev)
        self.late_blk_quota = torch.zeros(32 * self.NREP, dtype=torch.int32, device=dev)
        self.late_mod = get_pclb_late_v3_mod(self.R, self.E) if self.rep_scale > 1 else None
        self.late_route_mod = get_pclb_late_route_v4_mod(self.R, self.E) if self.rep_scale > 1 else None
        _w_ids2d = torch.zeros((1, self.topk), dtype=torch.int32, device=dev)
        _w_sp = torch.zeros(self.P, dtype=torch.int32, device=dev)
        _w_cnt = torch.zeros(self.P, dtype=torch.int32, device=dev)
        self.route_v2_mod.run_plan(_w_ids2d, _w_sp, _w_cnt, None, self.LP, self.EH, self.E, 1, 0, 1, 0)
        if self.late_mod is not None:
            self.late_mod.run(
                _w_ids2d.view(-1), self.board_ptrs, _w_sp, self.split_exact,
                self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                None, None, None, 1, self.topk, 0, 1, 0, self.NL, 0,
                self.late_block_m, 1, 1, self.mtile_mode, 0,
            )
            self.route_v2_mod.run_exact(_w_ids2d.view(-1), self.split_exact, self.late_blk_quota, self.LP, self.EH, self.E, self.NREP, 0)
        if self.late_route_mod is not None:
            self.late_route_mod.run_fused(
                _w_ids2d, self.board_ptrs, _w_sp, self.split_exact,
                self.late_blk_hist, self.late_blk_quota, self.late_scratch, self.late_bar,
                None, None, None, 0, 1, 0, self.NL, 0,
                self.late_block_m, 1, 1, self.mtile_mode, 0, 0,
            )
        # Pre-slice per-layer tensor views ONCE at init (eliminates ~250 PyTorch view allocations/step!)
        self._split_v = [self.split_dev[l] for l in range(nl)]
        self._cnt_v = [self.cnt_dev[l] for l in range(nl)]
        self._ghist_v = [self.ghist_dev[l] for l in range(nl)]
        self._rep_v = [self.rep_dev[l] for l in range(nl)]
        self._rep_out_v = [self.rep_out_dev[l] for l in range(nl)]
        self._jit_g_v = [self.jit_g_dev[l] for l in range(nl)]
        self._jit_sp_v = [self.jit_split_plan[l] for l in range(nl)]
        self._jit_ed_v = [self.jit_exp_dir[l] for l in range(nl)]
        self._conf_S_v = [self.conf_S[l] for l in range(nl)] if self.donor_mode >= 2 else [None] * nl
        self._conf_tail_v = [self.conf_tail[l] for l in range(nl)] if self.donor_mode >= 2 else [None] * nl
        self._dual_q12_v = [self.dual_q12[l] for l in range(nl)] if self.dual_on else [None] * nl
        _w_log = torch.zeros((8, self.E), dtype=torch.float32, device=dev)
        _w_c = torch.zeros(self.E, dtype=torch.int32, device=dev)
        _w_dn = torch.zeros(1, dtype=torch.int32, device=dev)
        _w_bar = torch.zeros(1, dtype=torch.int32, device=dev)
        self.la_cnt_v2_mod.run(_w_log, self.bias[0], _w_c, _w_c if self.dual_on else None, _w_dn, _w_bar, None, 0, 1, int(self.dual_on), 8, self.score_act[0])
        self.la_gemm_backend = "inline" if self.la_mode == "inline" else jitrep_la_gemm_warmup(self.gate_wt[0], self.la_logits_buf, num_sms=self.la_sms)

        self._begin_cfg = torch.zeros(33, dtype=torch.int64)
        self._begin_cfg_np = self._begin_cfg.numpy()
        self._la_cfg = torch.zeros(18, dtype=torch.int64)
        self._la_cfg_np = self._la_cfg.numpy()
        self._after_cfg = torch.zeros(24, dtype=torch.int64)
        self._after_cfg_np = self._after_cfg.numpy()
        self._use_ce = (self.pull_mode == "ce") and (self.ce_puller is not None)
        self._is_inline = self.la_mode == "inline"
        self._is_after = self.la_mode == "after"
        self._use_safe_step = False
        self._main_stream = torch.cuda.current_stream(dev)
        self._main_stream_ptr = int(self._main_stream.cuda_stream)
        self.ce_tail_skip = max(0, int(g("VLLM_PCLB_CE_TAIL_SKIP", "3" if self.ce_end_drain else "0")))
        if self.ce_tail_skip >= nl - 1:
            self.ce_tail_skip = 0
        self.pace_skip = (
            (int(g("VLLM_PCLB_PACE_SKIP", "1")) != 0)
            and (self.pace_stride > 1 or self.ce_tail_skip > 0)
        )
        self._pace_allow_bool: list[list[bool]] = []
        self._pace_skip_idx: list[Optional[torch.Tensor]] = []
        if self.pace_skip:
            ps = self.pace_stride
            cut = nl - self.ce_tail_skip
            for ph in range(ps):
                allow = [
                    (l == 0) or ((l < cut) and (((l + ph) % ps) == 0))
                    for l in range(nl)
                ]
                self._pace_allow_bool.append(allow)
                sk = [l for l in range(1, nl) if not allow[l]]
                self._pace_skip_idx.append(
                    torch.tensor(sk, dtype=torch.int64, device=dev) if sk else None
                )
        self._step_allow_copy: Optional[list[bool]] = None
        self._step_do_conf = False
        self._ce_is_unseen_tok = False
        self._post_decode_safe_rem = 0
        self.log_every = max(0, int(g("VLLM_PCLB_LOG_EVERY", "0")))
        if self._use_ce:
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
                "VLLM_PCLB installed: R=%d E=%d K=%d (s=%d, LP=%d) NL=%d pull=%s gemm=%s la_mode=%s ce_mode=%s ce_drain=%d(tail=%d) pace=%d(skip=%d) dec_snap=%s dec_int=%d late_bm=%d donor=%s rep_scale=%d min_q=%d swap_g=%d in %.2fs",
                self.R, self.E, self.topk, self.K, self.LP, self.NL, self.pull_mode,
                self.la_gemm_backend, self.la_mode, self.ce_mode, int(self.ce_end_drain), self.ce_tail_skip, self.pace_stride, int(self.pace_skip), self.decode_snap, self.decode_interval, self.late_block_m,
                self.donor_name, self.rep_scale,
                self.min_quota, self.swap_min_gain, time.perf_counter() - t0,
            )
        atexit.register(self._log_summary)

    def _log_summary(self):
        try:
            ce_s = f" ce={self.ce_puller.stats_dict()}" if self.ce_puller is not None else ""
            if self.ce_puller is not None:
                self.ce_puller.close()
            err = self.err_dev.cpu().tolist()
            st = self.jit_stat.cpu().tolist()[:6]
            logger.info(
                "VLLM_PCLB summary rank=%d R=%d E=%d K=%d NL=%d gemm=%s pull=%s prefill=%d decode=%d err=%s stat=%s%s",
                self.me, self.R, self.E, self.topk, self.NL, self.la_gemm_backend, self.pull_mode,
                self.n_prefill, self.n_decode, err, st, ce_s,
            )
        except Exception:
            pass

    def _snap_decode_split(self) -> None:
        """For giant-expert models (>=40MB/expert, e.g., Inkling 57MB), eliminate fractional splits
        during memory-bound decode so no expert loads 2x 57MB weight matrices from HBM."""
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

    def begin_step(self, num_tokens: int, is_extend: bool) -> None:
        if torch.cuda.is_current_stream_capturing():
            self.step_active = False
            return
        if not is_extend:
            was_ext = self._prev_was_extend
            self._prev_was_extend = False
            self.step_active = False
            if was_ext:
                if self.ce_puller is not None:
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
        c = self._begin_cfg_np
        c[0], c[1], c[2] = self.me, nl, self.num_tensors
        c[3], c[4] = update_prev, prev_scale
        c[5], c[6], c[7], c[8], c[9] = self.board_epoch, self.tok_step, self.la_rows * self.topk, self.la_scale, self.la_rows
        c[10], c[11], c[12], c[13] = int(self.has_prev), self.ntok_prev_board, self.jit_epoch, int(self.dual_on)
        c[14], c[15], c[16], c[17], c[18], c[19] = 1, self.keep_q, self.block_m, self.min_quota, 0, WF_ITERS
        c[20], c[21], c[22], c[23], c[24] = self.plan_mode_packed, self.donor_mode, self.swap_min_gain, self.pull_blocks, (1 | (4 if use_ce else 0))
        c[25], c[26], c[27], c[28] = int(do_conf), self.conf_prev_epoch, self.conf_epoch, self.conf_m_save
        c[29], c[30], c[31], c[32] = self.copy_stream_ptr, self.war_evt_ptr, self.jit_plan_evt_ptrs[0], self.jit_done_evt_ptrs[0]
        # Update per-step fields of _after_cfg_np ONCE per step!
        ac0 = self._after_cfg_np
        ac0[4], ac0[5] = self.board_epoch, self.jit_epoch

        self._step_do_conf = do_conf
        if self.pace_skip:
            ph = self.zg_steps % self.pace_stride
            self._step_allow_copy = self._pace_allow_bool[ph]
            sk = self._pace_skip_idx[ph]
            if sk is not None:
                # Race-free pre-stamp for non-paced layers BEFORE run_begin_step's __threadfence_system!
                # Required on BOTH split_mode=="true" (DP=1) and split_mode=="plan" (DP=8) so sCur stays fresh!
                self.b_dir[self.jit_epoch & 1].index_copy_(
                    0, sk, self.own_cur.index_select(0, sk).to(torch.int64) | (int(self.jit_epoch) << 32)
                )
        else:
            self._step_allow_copy = None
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
            self._begin_cfg,
            self.donor_tau, self.conf_decay, self.conf_decay_hi, self.conf_shrink,
        )
        if self._tl.active:
            self._tl.mark_begin_end(main)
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
                self.jit_barrier_dev, self.jit_stat, None, None, None,
                self.jit_g_dev[l], self.jit_split_plan[l], self.jit_exp_dir[l],
                self.b_dir_flat, self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev,
                self._after_cfg, self.donor_tau,
            )
        # Restore pre-populated _after_cfg_np invariants after _refresh_decode overwrote it!
        ac[:] = 0
        ac[0], ac[2], ac[3] = self.me, self.NL, self.num_tensors
        ac[6], ac[7], ac[8] = self.keep_q, self.block_m, self.min_quota
        ac[9], ac[10], ac[11], ac[12], ac[13], ac[14] = 0, WF_ITERS, self.plan_mode_packed, 1, self.donor_mode, 0
        ac[16], ac[17], ac[19] = self.la_spin_us, self.pull_blocks, self.copy_stream_ptr
        self.jit_done_evt[self.NL - 1].record(self.copy_stream)
        main.wait_event(self.jit_done_evt[self.NL - 1])
        self.split_dev.copy_(self.jit_split_plan)
        self._snap_decode_split()

    def pre_moe(self, idx: int, hidden_states: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        # Decode / CUDA graph path: native int32/int64 route_v2 (zero cast kernels, 100% graph-safe!)
        if self.step_active and idx == 0 and torch.cuda.is_current_stream_capturing():
            self.step_active = False
        if not self.step_active:
            if topk_ids.shape[0] > 0:
                if topk_ids.is_contiguous() and topk_ids.dtype in (torch.int32, torch.int64):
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

        _tp0 = time.perf_counter()
        tl_on = self._tl.active
        main = self._main_stream
        if tl_on:
            self._tl.mark_pre_in(idx, int(hidden_states.shape[0]), main)
        conf_tr = None
        c_msave = 0
        c_step = 1
        if self.donor_mode >= 2 and self.conf_m_save > 0 and topk_ids.shape[0] > 0:
            conf_tr = self.conf_tr_views[self.conf_buf_cur][idx]
            m_tk = int(topk_ids.shape[0])
            eff_sub_cur = max(1, m_tk // self.la_rows) if (self.la_rows > 0 and m_tk >= self.la_rows) else 1
            c_step = max(1, eff_sub_cur * self.conf_row_stride)
            c_msave = min(self.conf_m_save, (m_tk + c_step - 1) // c_step)

        ran_late_v3 = False
        ran_fused = False
        ce_h = self.ce_handles[idx]
        self.ce_handles[idx] = None
        wait_pull = self.jit_done_evt_ptrs[idx] if self.jit_pending[idx] else 0
        self.jit_pending[idx] = False
        if self.jit_plan_pending[idx] or (self.pace_skip and self.split_mode == "true" and idx > 0):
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
                        self._cnt_v[idx], conf_tr, None,
                        c_msave, c_step,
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
                        self._cnt_v[idx], conf_tr, None,
                        int(topk_ids.shape[0]), self.topk, c_msave, c_step,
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
        if nxt < self.NL and self.la_rows > 0 and m_hs > 0:
            want_plan = (self._step_allow_copy is None) or self._step_allow_copy[nxt]
            if want_plan or self._step_do_conf:
                # Adapt stride on token-compressed layers (e.g. DSV4.1 compress_ratios=2) so m_la == self.la_rows!
                eff_sub = max(1, m_hs // self.la_rows) if m_hs >= self.la_rows else 1
                la_x = hidden_states[::eff_sub] if eff_sub > 1 else hidden_states
                if la_x.shape[0] > self.la_rows:
                    la_x = la_x[: self.la_rows]
                m_la = int(la_x.shape[0])
                if m_la > self.la_logits_max_m:
                    self.la_logits_max_m = max(m_la, self.la_logits_max_m * 2)
                    self.la_logits_buf = torch.empty((self.la_logits_max_m, self.E), dtype=torch.float32, device=self.dev)
                if self._is_after:
                    # Defer 2-SM LA to post_moe(idx): overlaps Attention(nxt), ZERO main-stream stall & ZERO MoE SM steal!
                    self._la_deferred[idx] = la_x
                else:
                    self._launch_la(idx, nxt, la_x, inline=self._is_inline)
                    if self.pull_gate == "early" and want_plan:
                        self._launch_next_plan_pull(idx, nxt, gate="none")

        if tl_on:
            self._tl.mark_after_trig(idx, main)
        self._pclb_py_ms += (time.perf_counter() - _tp0) * 1e3
        return topk_ids

    def _launch_la(self, idx: int, nxt: int, la_x: torch.Tensor, *, inline: bool) -> None:
        main = self._main_stream
        tl_on = self._tl.active
        m_la = int(la_x.shape[0])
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
                        logits = torch.mm(la_x, self.gate_wt[nxt], out_dtype=torch.float32, out=out_buf)
                    except Exception:
                        self._mm_out_ok = False
                        out_buf.copy_(torch.mm(la_x, self.gate_wt[nxt]))
                        logits = out_buf
                else:
                    out_buf.copy_(torch.mm(la_x, self.gate_wt[nxt]))
                    logits = out_buf
            else:
                logits = self._la_gemm_capped(la_x, self.gate_wt[nxt], self.la_logits_buf[:m_la], num_sms=self.la_sms)
            if tl_on:
                self._tl.mark_la_after_gemm(nxt, ls)
            c_st = self.conf_row_stride if (self.donor_mode >= 2 and self.conf_m_save > 0) else 1
            c_ms = min(self.conf_m_save, (m_la + c_st - 1) // c_st) if (self.donor_mode >= 2 and self.conf_m_save > 0) else 0
            la_top_out = self.conf_la_views[self.conf_buf_cur][nxt] if c_ms > 0 else None
            if self.donor_mode <= 4:
                self.la_cnt_v2_mod.run(
                    logits, self.bias[nxt],
                    self.b_c[nxt], self.b_cp[nxt] if self.dual_on else None,
                    self.b_done[nxt], self.la_bar[nxt], la_top_out,
                    c_ms, c_st, int(self.dual_on),
                    self.inline_cnt_blocks if inline else self.la_sms,
                    self.score_act[nxt],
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
            if (not inline) or self.pull_gate == "early":
                self.la_done_evt[nxt].record(ls)
                self.la_pending[nxt] = True
        finally:
            if not inline:
                torch.cuda.set_stream(main)

    def _launch_next_plan_pull(self, idx: int, nxt: int, *, gate: str = "post") -> None:
        la_evt = self.la_done_evt_ptrs[nxt] if self.la_pending[nxt] else 0
        self.la_pending[nxt] = False
        allow_copy = (self.pace_stride <= 1) or (((nxt + self.zg_steps) % self.pace_stride) == 0)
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
        self.jit_mod.run_after_moe(
            self.board_ptrs, self._ghist_v[nxt], self.own_cur_flat, self.jit_plan_call_dev,
            self.jit_barrier_dev, self.jit_stat,
            self._conf_S_v[nxt], self._conf_tail_v[nxt], self._dual_q12_v[nxt],
            self._jit_g_v[nxt], self._jit_sp_v[nxt], self._jit_ed_v[nxt],
            self.b_dir_flat, self.mirror_ptrs_dev, self.dst_ptrs_dev, self.slot_nb_dev,
            self._after_cfg, self.donor_tau,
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
        _tp0 = time.perf_counter()
        if self._tl.active:
            self._tl.mark_post(idx, self._main_stream)
        nxt = idx + 1
        if nxt < self.NL:
            want_plan = (self._step_allow_copy is None) or self._step_allow_copy[nxt]
            la_x = self._la_deferred[idx]
            if la_x is not None:
                self._la_deferred[idx] = None
                self._launch_la(idx, nxt, la_x, inline=False)  # hs_ready recorded after MoE(idx)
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
                    or want_log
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
                self._tl.finish_and_dump(jit_plan_evt=self.jit_plan_evt, jit_done_evt=self.jit_done_evt, jit_plan_dev=self.jit_plan_dev, jit_stat_dev=self.jit_stat)
            if want_log:
                err = self.err_dev.cpu().tolist()
                st = self.jit_stat.cpu().tolist()[:6]
                ce_s = f" ce={self.ce_puller.stats_dict()}" if self.ce_puller is not None else ""
                cs = max(self._cpu_steps, 1)
                logger.info(
                    "VLLM_PCLB telemetry rank=0 prefill=%d decode=%d gemm=%s cpu_ms=%.2f py_ms=%.2f drain_ms=%.2f err=%s stat=%s%s",
                    self.n_prefill, self.n_decode, self.la_gemm_backend,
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
    from sglang.kernels.ops.lplb import cuda_solver
    from sglang.kernels.ops.lplb.torch_solver import warmup as ipm_warmup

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
            is_ext = (not torch.cuda.is_current_stream_capturing()) and (not is_full_cg) and (max_tok_global >= 256)
            _PCLB_RT.begin_step(max(int(num_unpadded_tokens), 1), is_extend=is_ext)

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
