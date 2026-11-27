"""Clean runtime MixtureOfExperts / EPLB support for vLLM 0.33 Inkling (zero edits to /data01)."""
from __future__ import annotations

import logging
import math
import re

import torch

logger = logging.getLogger("vllm.inkling_eplb")
_INSTALLED = False


def _is_ignored_moe_prefix(quant_config, prefix: str) -> bool:
    if quant_config is None:
        return False
    ignores = getattr(quant_config, "ignore", None) or []
    probe = f"{prefix}.experts.0.w13_weight"
    for pat in ignores:
        if isinstance(pat, str):
            if pat.startswith("re:"):
                if re.match(pat[3:], probe) or re.search(pat[3:], probe):
                    return True
            elif pat == probe or probe.startswith(pat + "."):
                return True
    return False


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    try:
        from vllm.config import get_current_vllm_config
        from vllm.distributed.eplb.eplb_state import EplbState
        from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
        from vllm.model_executor.models import interfaces as _ifaces
        from vllm.model_executor.models.interfaces import MixtureOfExperts
        from vllm.models.inkling.nvidia import model as _ink_model
        from vllm.models.inkling.nvidia import moe as _ink_moe
        from vllm.v1.worker.gpu import eplb_utils as _eplb_utils
    except Exception:
        return

    # 1. Patch InklingMoE.__init__ so FusedMoEFactory enables EPLB + redundant slots on uniform quantized layers
    _orig_moe_init = _ink_moe.InklingMoE.__init__

    def _patched_moe_init(self, config, *, prefix="", quant_config=None):
        vcfg = get_current_vllm_config()
        pcfg = vcfg.parallel_config
        enable_eplb = bool(getattr(pcfg, "enable_eplb", False))
        n_red = int(pcfg.eplb_config.num_redundant_experts) if enable_eplb else 0
        if not enable_eplb or n_red == 0 or _is_ignored_moe_prefix(quant_config, prefix):
            self.n_redundant_experts = 0
            return _orig_moe_init(self, config, prefix=prefix, quant_config=quant_config)

        _orig_factory = _ink_moe.FusedMoEFactory

        def _eplb_factory(*args, **kwargs):
            kwargs.setdefault("enable_eplb", True)
            kwargs.setdefault("num_redundant_experts", n_red)
            return _orig_factory(*args, **kwargs)

        _ink_moe.FusedMoEFactory = _eplb_factory
        try:
            _orig_moe_init(self, config, prefix=prefix, quant_config=quant_config)
        finally:
            _ink_moe.FusedMoEFactory = _orig_factory
        self.n_redundant_experts = n_red

    _ink_moe.InklingMoE.__init__ = _patched_moe_init

    # 2. Patch InklingMoE.load_expert_weight so physical_to_logical_map handles redundant slots & duplicate logical IDs
    _orig_load_ew = _ink_moe.InklingMoE.load_expert_weight

    def _patched_load_ew(self, name: str, weight: torch.Tensor) -> list[str]:
        if name.startswith("shared_experts."):
            return _orig_load_ew(self, name, weight)
        experts = self.experts.routed_experts
        n_red = int(getattr(self, "n_redundant_experts", 0))
        if n_red <= 0:
            return _orig_load_ew(self, name, weight)

        key = name.split(".", 1)[1]
        if key.endswith(".original_shape") or key.endswith(".input_amax"):
            return _orig_load_ew(self, name, weight)

        param = getattr(experts, key)
        manager = experts.expert_map_manager
        p2l = list(
            EplbState.build_initial_global_physical_to_logical_map(
                self.n_routed_experts, n_red
            )
        )
        if manager.expert_map is None:
            pairs = [(int(p2l[pid]), pid) for pid in range(len(p2l))]
        else:
            emap = manager.expert_map.tolist()
            pairs = [
                (int(p2l[pid]), int(lid))
                for pid, lid in enumerate(emap)
                if lid >= 0 and pid < len(p2l)
            ]
        gids = [g for g, _ in pairs]
        lids = [l for _, l in pairs]
        tp_rank = experts.moe_config.moe_parallel_config.tp_rank

        if key.endswith(("_scale_2", "_global_scale")):
            vals = weight[gids].float().reshape(len(gids), -1)
            target_width = math.prod(param.shape[1:])
            if vals.shape[1] == 1:
                vals = vals.expand(-1, target_width)
            param.data[lids] = vals.reshape(len(gids), *param.shape[1:]).to(param.device)
        elif key == "w2_weight_scale" and weight.shape[-1] == 1:
            param.data[lids] = weight[gids].to(device=param.device, dtype=param.dtype)
        elif key.startswith("w13"):
            half = param.shape[1] // 2
            for gid, lid in pairs:
                slab = weight[gid].narrow(0, tp_rank * 2 * half, 2 * half).to(param.device)
                param.data[lid, :half].copy_(slab[0::2])
                param.data[lid, half:].copy_(slab[1::2])
        else:
            shard = param.shape[2]
            for gid, lid in pairs:
                param.data[lid].copy_(weight[gid].narrow(1, tp_rank * shard, shard))
        return [f"experts.routed_experts.{key}"]

    _ink_moe.InklingMoE.load_expert_weight = _patched_load_ew

    # 3. Attach MixtureOfExperts metadata & methods onto _TmlForCausalLMBase
    _orig_build = _ink_model._TmlForCausalLMBase._build

    def _patched_build(self, vllm_config, text_config, prefix):
        _orig_build(self, vllm_config, text_config, prefix)
        all_moe_mlps = [
            layer.mlp
            for layer in self.model.layers
            if isinstance(getattr(layer, "mlp", None), _ink_moe.InklingMoE)
        ]
        pcfg = vllm_config.parallel_config
        n_red = (
            int(pcfg.eplb_config.num_redundant_experts)
            if getattr(pcfg, "enable_eplb", False)
            else 0
        )
        if n_red > 0:
            moe_mlps = [m for m in all_moe_mlps if int(getattr(m, "n_redundant_experts", 0)) > 0]
        else:
            moe_mlps = all_moe_mlps
        self.moe_layers = [m.experts for m in moe_mlps]
        self.expert_weights = []
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_routed_experts = int(text_config.n_routed_experts)
        self.num_logical_experts = int(text_config.n_routed_experts)
        self.num_shared_experts = int(text_config.n_shared_experts)
        self.num_redundant_experts = n_red
        self.num_physical_experts = self.num_logical_experts + n_red
        ep_sz = max(1, int(_ink_moe._inkling_moe_ep_size()))
        self.num_local_physical_experts = self.num_physical_experts // ep_sz
        self._inkling_moe_mlps = moe_mlps

    def _update_phys_meta(self, num_physical_experts: int, num_local_physical_experts: int) -> None:
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for m in getattr(self, "_inkling_moe_mlps", []):
            m.n_redundant_experts = self.num_redundant_experts
            m.experts.update_expert_map()

    _ink_model._TmlForCausalLMBase._build = _patched_build
    _ink_model._TmlForCausalLMBase.set_eplb_state = MixtureOfExperts.set_eplb_state
    _ink_model._TmlForCausalLMBase.update_physical_experts_metadata = _update_phys_meta

    # 4. Recognize _TmlForCausalLMBase in is_mixture_of_experts / get_mixture_of_experts_model
    _orig_is_moe = _ifaces.is_mixture_of_experts

    def _patched_is_moe(model: object) -> bool:
        if isinstance(model, _ink_model._TmlForCausalLMBase) and getattr(model, "num_moe_layers", 0) > 0:
            return True
        return _orig_is_moe(model)

    _ifaces.is_mixture_of_experts = _patched_is_moe
    _orig_get_moe = _ifaces.get_mixture_of_experts_model

    def _patched_get_moe(model: object):
        if isinstance(model, _ink_model._TmlForCausalLMBase) and getattr(model, "num_moe_layers", 0) > 0:
            return model
        return _orig_get_moe(model)

    _ifaces.get_mixture_of_experts_model = _patched_get_moe
    _eplb_utils.get_mixture_of_experts_model = _patched_get_moe

    # 5. Fix upstream vLLM 0.33 InklingConvState.block_size drift when unify_kv_cache_spec_page_size
    #    scales the sconv page from kernel_size (4) to e.g. 16 to match FA4's 64/128 attention page size.
    try:
        from vllm.models.inkling.nvidia import sconv_swa_attn as _ink_sconv

        def _get_conv_bs(self) -> int:
            kv = getattr(self, "kv_cache", None)
            if isinstance(kv, torch.Tensor) and kv.ndim == 4 and kv.shape[2] > 0:
                return int(kv.shape[2])
            return int(getattr(self, "_init_block_size", 4))

        def _set_conv_bs(self, val: int) -> None:
            self._init_block_size = int(val)

        _ink_sconv.InklingConvState.block_size = property(_get_conv_bs, _set_conv_bs)
    except Exception:
        pass

    # 5b. Fix vLLM RoutingSimulatorRouter OOB expert IDs on Inkling padded gate logits (264 cols vs 256 routed experts)
    try:
        from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
            RoutingSimulatorRouter as _SimRouter,
        )

        _orig_sim_route = _SimRouter._compute_routing

        def _patched_sim_route(self, hidden_states, router_logits, indices_type, *, input_ids=None):
            if router_logits is not None and router_logits.shape[-1] > self.global_num_experts:
                router_logits = router_logits[..., : self.global_num_experts]
            return _orig_sim_route(self, hidden_states, router_logits, indices_type, input_ids=input_ids)

        _SimRouter._compute_routing = _patched_sim_route
    except Exception:
        pass

    # 6. One-shot passive motivation trace collector for Inkling (runs ONLY on rank 0 during rep=0
    #    of WL1a_mrcr_128k & WL1b_code_128k until norm_dump_inkling/DONE exists; <0.2s total, 0 med1p impact).
    try:
        import glob as _glob
        import os as _os
        import numpy as _np
        import torch.nn.functional as _F

        _DUMP_ROOT = "/dev/shm/ziqi-megaflux-20261122/dsa_topk/norm_dump_inkling"
        _DONE_FILE = f"{_DUMP_ROOT}/DONE"
        if not _os.path.exists(_DONE_FILE):
            _mot_state = {
                "done": False,
                "active_dir": None,
                "phase": "mrcr_128k",  # then "code_128k"
                "step_in_phase": 0,
                "saved_steps": {"mrcr_128k": 0, "code_128k": 0},
                "buf": {},
                "x_prev": None,
                "capturing": False,
                "nl": 64,
                "mod_to_idx": {},
            }

            _orig_fp = _ink_moe.InklingMoE.forward_partials

            def _wrapped_fp(self, x: torch.Tensor):
                if _mot_state["done"] or torch.cuda.is_current_stream_capturing():
                    return _orig_fp(self, x)
                if x.device.index != 0:
                    _mot_state["done"] = True
                    return _orig_fp(self, x)
                t_rows = int(x.shape[0])
                if t_rows < 4096:
                    return _orig_fp(self, x)

                m_idx = _mot_state["mod_to_idx"].get(id(self))
                if m_idx is None:
                    # Lazily discover MoE layer index from module order on first large prefill
                    m_idx = len(_mot_state["mod_to_idx"])
                    _mot_state["mod_to_idx"][id(self)] = m_idx
                    _mot_state["nl"] = max(_mot_state["nl"], m_idx + 1)

                if m_idx == 0:
                    if _os.path.exists(_DONE_FILE):
                        _mot_state["done"] = True
                        return _orig_fp(self, x)
                    if _mot_state["active_dir"] is None:
                        for d in sorted(_glob.glob("/dev/shm/ziqi-megaflux-20261122/dsa_topk/vllm_runs/vllm_inkling_ep8_*")):
                            if _os.path.isdir(d) and not _os.path.exists(f"{d}/CLEAN_OK"):
                                _mot_state["active_dir"] = d
                                break
                    adir = _mot_state["active_dir"]
                    wl1a_started = adir is not None and _os.path.exists(f"{adir}/logs/bench_WL1a_mrcr_128k.log")
                    wl1b_started = adir is not None and _os.path.exists(f"{adir}/logs/bench_WL1b_code_128k.log")
                    wl1b_done = adir is not None and _os.path.exists(f"{adir}/bench_WL1b_code_128k.json")
                    if wl1b_done:
                        _mot_state["done"] = True
                        return _orig_fp(self, x)
                    if not wl1a_started:
                        return _orig_fp(self, x)
                    if _mot_state["phase"] == "mrcr_128k" and wl1b_started:
                        _mot_state["phase"] = "code_128k"
                        _mot_state["step_in_phase"] = 0
                    ph = _mot_state["phase"]
                    _mot_state["step_in_phase"] += 1
                    st = _mot_state["step_in_phase"]
                    # Capture 4 evenly-spaced chunks during rep=0 (steps 4, 12, 20, 28 -> 4 x 2048 = 8192 real tokens)
                    _mot_state["capturing"] = (
                        _mot_state["saved_steps"][ph] < 4 and st in (4, 12, 20, 28)
                    )
                    _mot_state["x_prev"] = None

                if _mot_state["capturing"]:
                    with torch.no_grad():
                        x_s = x[:8192:4]  # [<=2048, H]
                        n_s = int(x_s.shape[0])
                        E_r = int(self.gate.n_routed_experts)
                        K_r = int(self.gate.topk)
                        bias = self.gate.bias
                        logits_t = self.gate.compute_logits(x_s)[:, :E_r].float()
                        sel_t = torch.sigmoid(logits_t)
                        if bias is not None:
                            sel_t = sel_t + bias.float()
                        tr_idx = sel_t.topk(K_r, dim=-1).indices.to(torch.int16).cpu().numpy()

                        ph = _mot_state["phase"]
                        b = _mot_state["buf"].setdefault(ph, {"cos": {}, "la": {}, "tr": {}})
                        b["tr"].setdefault(m_idx, []).append(tr_idx)

                        xp = _mot_state["x_prev"]
                        if xp is not None and xp.shape[0] == n_s:
                            cs = _F.cosine_similarity(xp.float(), x_s.float(), dim=-1).cpu().numpy().astype(_np.float32)
                            logits_la = self.gate.compute_logits(xp)[:, :E_r].float()
                            sel_la = torch.sigmoid(logits_la)
                            if bias is not None:
                                sel_la = sel_la + bias.float()
                            la_idx = sel_la.topk(2 * K_r, dim=-1).indices.to(torch.int16).cpu().numpy()
                            b["cos"].setdefault(m_idx, []).append(cs)
                            b["la"].setdefault(m_idx, []).append(la_idx)
                        _mot_state["x_prev"] = x_s.detach()

                        if m_idx == _mot_state["nl"] - 1:
                            _mot_state["saved_steps"][ph] += 1
                            _mot_state["capturing"] = False
                            _mot_state["x_prev"] = None
                            if _mot_state["saved_steps"][ph] == 4:
                                out_d = f"{_DUMP_ROOT}/{ph}"
                                _os.makedirs(out_d, exist_ok=True)
                                nl = _mot_state["nl"]
                                tr_all = _np.stack([_np.concatenate(b["tr"][l], axis=0) for l in range(nl)], axis=0)
                                N_tot = tr_all.shape[1]
                                cos_all = _np.zeros((nl, N_tot), dtype=_np.float32)
                                la_all = _np.full((nl, N_tot, 2 * K_r), -1, dtype=_np.int16)
                                for l in range(1, nl):
                                    if l in b["cos"]:
                                        cos_all[l] = _np.concatenate(b["cos"][l], axis=0)
                                        la_all[l] = _np.concatenate(b["la"][l], axis=0)
                                _np.save(f"{out_d}/cos_x.npy", cos_all)
                                _np.save(f"{out_d}/latop_12.npy", la_all)
                                _np.save(f"{out_d}/true_top6.npy", tr_all)
                                b.clear()
                                logger.info("INKLING_MOTIVATION_DUMP saved %s shape=%s", out_d, tuple(tr_all.shape))
                                if _mot_state["saved_steps"]["mrcr_128k"] >= 4 and _mot_state["saved_steps"]["code_128k"] >= 4:
                                    open(_DONE_FILE, "w").write("ok\n")
                                    _mot_state["done"] = True
                return _orig_fp(self, x)

            _ink_moe.InklingMoE.forward_partials = _wrapped_fp
    except Exception as _ex:
        logger.warning("INKLING_MOTIVATION_DUMP hook skipped: %s", _ex)
