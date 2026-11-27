"""Native PCLB v3 (Zero-SM CE Pull + Pure CUDA VMM + SM100 SASS kernels), LPLB,
Round-Robin Oracle, Triton-3.6 compat, and Inkling/HY-4 EPLB integration for vLLM."""
from __future__ import annotations

import os
import sys

_BOOTSTRAPPED = False


def install_from_env() -> None:
    """Auto-install enabled runtime extensions based on environment variables."""
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    _BOOTSTRAPPED = True

    if os.environ.get("VLLM_TRITON_COMPAT", "0").strip() == "1":
        try:
            from . import triton_compat
            triton_compat.install_triton_compat()
        except Exception:
            pass

    if os.environ.get("VLLM_FORCE_FP8_DEEPGEMM", "0").strip() == "1":
        try:
            import vllm.model_executor.layers.fused_moe.oracle.fp8 as _fp8_ora

            _orig_pri = _fp8_ora._get_priority_backends

            def _deepgemm_first_pri(moe_config, weight_key, activation_key):
                lst = list(_orig_pri(moe_config, weight_key, activation_key))
                dg = _fp8_ora.Fp8MoeBackend.DEEPGEMM
                if dg in lst:
                    lst.remove(dg)
                    lst.insert(0, dg)
                return lst

            _fp8_ora._get_priority_backends = _deepgemm_first_pri
        except Exception:
            pass
        try:
            from . import inkling_eplb_patch
            inkling_eplb_patch.install()
        except Exception:
            pass
        try:
            from . import hy4_eplb_patch
            hy4_eplb_patch.install()
        except Exception:
            pass

    if os.environ.get("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", "").strip() == "round_robin":
        try:
            from . import vllm_oracle_rr
            vllm_oracle_rr.install()
        except Exception as _ex:
            print(f"[vllm.distributed.pclb] vllm_oracle_rr failed: {_ex}", file=sys.stderr, flush=True)
            raise

    if (
        os.environ.get("VLLM_PCLB", "0").strip() == "1"
        or os.environ.get("VLLM_LPLB", "0").strip() == "1"
    ):
        try:
            from . import vllm_pclb_v2
            vllm_pclb_v2.install()
        except Exception as _ex:
            print(f"[vllm.distributed.pclb] vllm_pclb_v2 failed: {_ex}", file=sys.stderr, flush=True)
            raise
