"""Ultra-fast 1-kernel Triton deterministic rank-striped round-robin Oracle router for vLLM.

Matches SGLang's `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1` (`_simulate_balanced_routing_kernel`):
  - Single fused Triton launch (~2 us/layer) vs PyTorch `torch.rand + torch.topk` (~50-200 us/layer)
  - 100% deterministic M-shapes (zero random DeepGEMM JIT compile stalls!)
  - Stripes consecutively across EP ranks `(deal % ep_size) * experts_per_rank + (deal // ep_size) % experts_per_rank`
    so even small decode batches (`B=8`) achieve exact +/-1 token balance across all 8 GPUs.
  - 100% CUDA-graph safe (no host sync, no dynamic shape ops).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _vllm_rr_routing_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    num_tokens,
    num_ranks,
    experts_per_rank,
    deal_offset,
    inv_k,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < num_tokens
    j = tl.arange(0, BLOCK_K)
    k_mask = j < K
    mask = t_mask[:, None] & k_mask[None, :]

    deal = t[:, None] * K + j[None, :] + deal_offset
    gid = (deal % num_ranks) * experts_per_rank + (deal // num_ranks) % experts_per_rank
    offs = t[:, None] * K + j[None, :]
    tl.store(topk_ids_ptr + offs, gid, mask=mask)
    tl.store(topk_weights_ptr + offs, inv_k, mask=mask)


def install() -> None:
    from vllm.distributed.parallel_state import get_dp_group, get_ep_group
    from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
        RoutingSimulator,
        RoutingStrategy,
    )

    class RoundRobinRouting(RoutingStrategy):
        def __init__(self) -> None:
            self._call_idx = 0

        @property
        def supports_monolithic_logits(self) -> bool:
            return False

        def route_tokens(
            self,
            hidden_states: torch.Tensor,
            router_logits: torch.Tensor,
            top_k: int,
            indices_type: torch.dtype | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            num_tokens = hidden_states.shape[0]
            num_experts = router_logits.shape[-1]
            device = hidden_states.device
            if indices_type is None:
                indices_type = torch.int32
            topk_ids = torch.empty((num_tokens, top_k), dtype=indices_type, device=device)
            topk_weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
            if num_tokens == 0 or top_k == 0:
                return topk_weights, topk_ids
            try:
                ep_grp = get_ep_group()
                ep_size = int(ep_grp.world_size)
                ep_rank = int(ep_grp.rank_in_group)
            except Exception:
                ep_size, ep_rank = 1, 0
            try:
                dp_grp = get_dp_group()
                dp_size = int(dp_grp.world_size)
                dp_rank = int(dp_grp.rank_in_group)
            except Exception:
                dp_size, dp_rank = 1, 0
            if ep_size < 1 or (num_experts % ep_size) != 0:
                ep_size = 1
            experts_per_rank = num_experts // ep_size
            # Replicated tokens (DP=1, TP=EP): every rank MUST emit identical topk_ids!
            # Scattered tokens (DP>1): rotate by dp_rank so partial tail blocks balance across ranks.
            if dp_size > 1:
                rank_rot = (dp_rank * max(ep_size, dp_size)) // dp_size
                exp_rot = dp_rank * ep_size
                deal_offset = rank_rot + exp_rot
            else:
                deal_offset = 0
            block_k = triton.next_power_of_2(top_k)
            block_t = 64
            grid = (triton.cdiv(num_tokens, block_t),)
            _vllm_rr_routing_kernel[grid](
                topk_ids,
                topk_weights,
                num_tokens,
                ep_size,
                experts_per_rank,
                deal_offset,
                1.0 / float(top_k),
                K=top_k,
                BLOCK_K=block_k,
                BLOCK_T=block_t,
                num_warps=4,
            )
            return topk_weights, topk_ids

    rr = RoundRobinRouting()
    RoutingSimulator.register_strategy("round_robin", rr)

    # Also support DeepGemmMegaMoEExperts (which bypasses BaseRouter in native MegaMoE forward!)
    try:
        from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import DeepGemmMegaMoEExperts

        if not getattr(DeepGemmMegaMoEExperts, "_rr_oracle_patched", False):
            _orig_mega_fwd = DeepGemmMegaMoEExperts.forward

            def _rr_mega_fwd(self, hidden_states, topk_weights, topk_ids, shared_experts=None):
                num_tokens = hidden_states.shape[0]
                if num_tokens > 0 and topk_ids.shape[1] > 0:
                    dummy_logits = torch.empty(
                        (num_tokens, self.num_logical_experts),
                        dtype=torch.float32,
                        device=hidden_states.device,
                    )
                    topk_weights, topk_ids = rr.route_tokens(
                        hidden_states=hidden_states,
                        router_logits=dummy_logits,
                        top_k=topk_ids.shape[1],
                        indices_type=topk_ids.dtype,
                    )
                return _orig_mega_fwd(self, hidden_states, topk_weights, topk_ids, shared_experts)

            DeepGemmMegaMoEExperts.forward = _rr_mega_fwd
            DeepGemmMegaMoEExperts._rr_oracle_patched = True
    except Exception:
        pass
