"""Clean runtime MixtureOfExperts / EPLB support for vLLM 0.33 HY-4 (zero edits to /data01)."""
from __future__ import annotations

import logging

logger = logging.getLogger("vllm.hy4_eplb")
_INSTALLED = False


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    try:
        from vllm.config import get_current_vllm_config
        from vllm.model_executor.models import interfaces as _ifaces
        from vllm.model_executor.models.interfaces import MixtureOfExperts
        from vllm.models.hy_v4.nvidia import model as _hy_model
        from vllm.models.hy_v4.nvidia import moe as _hy_moe
        from vllm.v1.worker.gpu import eplb_utils as _eplb_utils
    except Exception:
        return

    # 1. HYV4DecoderLayer forgets to pass enable_eplb=parallel_config.enable_eplb to HYV4MoEFused
    _orig_moe_init = _hy_moe.HYV4MoEFused.__init__

    def _patched_moe_init(self, config, quant_config=None, prefix="", enable_eplb: bool = False):
        if not enable_eplb:
            vcfg = get_current_vllm_config()
            enable_eplb = bool(getattr(vcfg.parallel_config, "enable_eplb", False))
        return _orig_moe_init(self, config, quant_config=quant_config, prefix=prefix, enable_eplb=enable_eplb)

    _hy_moe.HYV4MoEFused.__init__ = _patched_moe_init

    # 2. Forward MixtureOfExperts attributes + set_eplb_state on HYV4ForCausalLM
    _orig_lm_init = _hy_model.HYV4ForCausalLM.__init__

    def _patched_lm_init(self, *, vllm_config, prefix: str = ""):
        _orig_lm_init(self, vllm_config=vllm_config, prefix=prefix)
        m = self.model
        self.expert_weights = m.expert_weights
        self.moe_layers = m.moe_layers
        self.num_moe_layers = m.num_moe_layers
        self.num_logical_experts = m.num_logical_experts
        self.num_physical_experts = m.num_physical_experts
        self.num_local_physical_experts = m.num_local_physical_experts
        self.num_routed_experts = m.num_routed_experts
        self.num_shared_experts = int(getattr(self.config, "num_shared_experts", 0))
        self.num_redundant_experts = m.num_redundant_experts
        self.num_expert_groups = getattr(m, "num_expert_groups", 1)

    def _update_phys_meta(self, num_physical_experts: int, num_local_physical_experts: int) -> None:
        self.model.update_physical_experts_metadata(num_physical_experts, num_local_physical_experts)
        self.num_physical_experts = self.model.num_physical_experts
        self.num_local_physical_experts = self.model.num_local_physical_experts
        self.num_redundant_experts = self.model.num_redundant_experts

    _hy_model.HYV4ForCausalLM.__init__ = _patched_lm_init
    _hy_model.HYV4ForCausalLM.set_eplb_state = MixtureOfExperts.set_eplb_state
    _hy_model.HYV4ForCausalLM.update_physical_experts_metadata = _update_phys_meta

    # 3. Recognize HYV4ForCausalLM in is_mixture_of_experts / get_mixture_of_experts_model
    _orig_is_moe = _ifaces.is_mixture_of_experts

    def _patched_is_moe(model: object) -> bool:
        if isinstance(model, _hy_model.HYV4ForCausalLM) and getattr(model, "num_moe_layers", 0) > 0:
            return True
        return _orig_is_moe(model)

    _ifaces.is_mixture_of_experts = _patched_is_moe

    _orig_get_moe = _ifaces.get_mixture_of_experts_model

    def _patched_get_moe(model: object):
        if isinstance(model, _hy_model.HYV4ForCausalLM) and getattr(model, "num_moe_layers", 0) > 0:
            return model
        return _orig_get_moe(model)

    _ifaces.get_mixture_of_experts_model = _patched_get_moe
    _eplb_utils.get_mixture_of_experts_model = _patched_get_moe
    logger.info("hy4_eplb_patch installed cleanly")
