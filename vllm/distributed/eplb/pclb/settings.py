# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolved settings of predict-and-correct EPLB.

``resolve_pclb_settings`` turns ``EPLBConfig.pclb`` into the values the runtime
passes to the PCLB ops, with fixed constants for tensor-parallel ("tp") and
data-parallel ("dp") EP.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from vllm.config.parallel import PCLBConfig

# The PCLB kernels are built for 8 EP ranks.
_EP_SIZE: Final = 8
# A balanced layer pulls at most two experts per step, and the end-of-step
# pull kernel queues at most 256 pulls.
_MAX_PULL_TASKS: Final = 256


@dataclass(frozen=True)
class PclbSettings:
    """Resolved PCLB settings of one EP rank.

    Attributes:
        mode: "tp" when the EP group is the tensor-parallel group, so every
            rank routes the same tokens; "dp" when it is the data-parallel
            group.
        ep_size: Number of EP ranks.
        ep_rank: Rank of this process in the EP group.
        num_layers: Number of MoE layers.
        active_layers: Number of leading MoE layers that are balanced; the
            others route home.
        prefill_min_tokens: Smallest step, in tokens (the maximum over
            data-parallel ranks), that is balanced as a prefill step.
        planner_block_m: Token granularity of the planner's load model.
        planner_mtile: Whether the planner counts each expert's load in whole
            ``planner_block_m`` tiles, as the grouped GEMM computes it.
        planner_whole_expert: Whether the planner also models moving whole
            experts.
        min_move_tokens: Smallest token count the planner and the
            data-parallel router move to a replica.
        swap_cost: Token-equivalent cost of pulling one expert, before
            scaling by the squared cosine of consecutive histograms.
        swap_cost_floor: Lower bound of the swap cost.
        forecast_decay: Base decay of the per-layer histogram forecast.
        router_block_m: Token granularity of the router's moves.
        router_mtile: Whether the tensor-parallel router counts loads in
            ``router_block_m`` tiles.
        dp_timeout_us: How long the data-parallel router waits for the peer
            histograms of a layer before routing it home.

    """

    mode: Literal["tp", "dp"]
    ep_size: int
    ep_rank: int
    num_layers: int
    active_layers: int
    prefill_min_tokens: int
    planner_block_m: int
    planner_mtile: bool
    planner_whole_expert: bool
    min_move_tokens: int
    swap_cost: int
    swap_cost_floor: int
    forecast_decay: float
    router_block_m: int
    router_mtile: bool
    dp_timeout_us: int


def pclb_prefill_min_tokens(data_parallel_size: int) -> int:
    """Return the smallest step, in tokens, that PCLB balances.

    A step's size is the token count of its largest data-parallel rank.

    Args:
        data_parallel_size: Data-parallel size; 1 selects tensor-parallel EP.

    """
    return 2048 if data_parallel_size == 1 else 256


def resolve_pclb_settings(
    pclb: "PCLBConfig",
    *,
    ep_size: int,
    ep_rank: int,
    data_parallel_size: int,
    num_layers: int,
) -> PclbSettings:
    """Resolve the PCLB settings of one EP rank.

    Args:
        pclb: The user configuration, ``EPLBConfig.pclb``.
        ep_size: Number of EP ranks.
        ep_rank: Rank of this process in the EP group.
        data_parallel_size: Data-parallel size; 1 selects tensor-parallel EP.
        num_layers: Number of MoE layers.

    Returns:
        The resolved settings.

    Raises:
        ValueError: If the topology or the configuration is not supported.

    """
    if ep_size != _EP_SIZE:
        raise ValueError(
            f"The PCLB kernels are built for {_EP_SIZE} EP ranks, got "
            f"ep_size={ep_size}."
        )
    if not 0 <= ep_rank < ep_size:
        raise ValueError(f"EP rank {ep_rank} is outside [0, {ep_size}).")
    if num_layers < 1:
        raise ValueError("PCLB needs a model with MoE layers.")
    active_layers = min(pclb.max_balanced_layers or num_layers, num_layers)
    if 2 * active_layers > _MAX_PULL_TASKS:
        raise ValueError(
            f"PCLB balances at most {_MAX_PULL_TASKS // 2} MoE layers, got "
            f"{active_layers}; set eplb_config.pclb.max_balanced_layers."
        )
    tp = data_parallel_size == 1
    swap_cost = pclb.swap_cost
    if swap_cost is None:
        swap_cost = 320 if tp else 256
    forecast_decay = pclb.forecast_decay
    if forecast_decay is None:
        forecast_decay = 0.88 if tp else 0.80
    return PclbSettings(
        mode="tp" if tp else "dp",
        ep_size=ep_size,
        ep_rank=ep_rank,
        num_layers=num_layers,
        active_layers=active_layers,
        prefill_min_tokens=pclb_prefill_min_tokens(data_parallel_size),
        planner_block_m=128 if tp else 16,
        planner_mtile=tp,
        planner_whole_expert=tp,
        min_move_tokens=pclb.min_move_tokens,
        swap_cost=swap_cost,
        swap_cost_floor=pclb.swap_cost_floor,
        forecast_decay=forecast_decay,
        router_block_m=128 if tp else 16,
        router_mtile=tp,
        dp_timeout_us=200_000,
    )
