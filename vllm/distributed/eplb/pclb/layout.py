# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert-slot, board and workspace layouts of predict-and-correct EPLB.

EP rank ``r`` of ``R`` holds its ``EH = E / R`` home experts followed by
``PCLB_REPLICA_SLOTS_PER_RANK`` replica slots. With ``LP = EH + 2`` slots per
rank, physical expert ``r * LP + k`` is the home slot of expert ``r * EH + k``
for ``k < EH`` and replica slot ``k - EH`` of rank ``r`` otherwise. Replica
slots are numbered ``2 * r + k`` across ranks.

The offsets here must match the kernels in ``csrc/moe/pclb``.
"""

from dataclasses import dataclass
from typing import Final

PCLB_REPLICA_SLOTS_PER_RANK: Final = 2
BOARD_HEADER_WORDS: Final = 16
EPOCH_MASK: Final = 0x7FFFFFFF


def _check_topology(ep_size: int, num_experts: int) -> None:
    if ep_size < 2:
        raise ValueError(f"PCLB needs at least 2 EP ranks, got {ep_size}.")
    if num_experts % ep_size != 0:
        raise ValueError(
            f"PCLB needs the {num_experts} routed experts to divide evenly over "
            f"the {ep_size} EP ranks."
        )
    if num_experts < PCLB_REPLICA_SLOTS_PER_RANK * ep_size:
        raise ValueError(
            f"PCLB needs at least {PCLB_REPLICA_SLOTS_PER_RANK} routed experts "
            f"per EP rank, got {num_experts} for {ep_size} ranks."
        )


def pclb_initial_physical_to_logical_map(
    num_routed_experts: int, num_redundant_experts: int
) -> list[int]:
    """Build the initial physical-to-logical expert map of PCLB.

    Each EP rank holds its home experts in order, followed by copies of its
    first two home experts. A replica of an expert homed on the same rank is
    idle, so the model starts out routing exactly like static EP.

    Args:
        num_routed_experts: Number of logical routed experts.
        num_redundant_experts: Number of redundant experts, two per EP rank.

    Returns:
        The logical expert of each of the
        ``num_routed_experts + num_redundant_experts`` physical experts.

    Raises:
        ValueError: If the expert counts do not fit the PCLB layout.

    """
    if num_redundant_experts % PCLB_REPLICA_SLOTS_PER_RANK != 0:
        raise ValueError(
            f"PCLB needs {PCLB_REPLICA_SLOTS_PER_RANK} redundant experts per EP "
            f"rank, got num_redundant_experts={num_redundant_experts}."
        )
    ep_size = num_redundant_experts // PCLB_REPLICA_SLOTS_PER_RANK
    _check_topology(ep_size, num_routed_experts)
    experts_per_rank = num_routed_experts // ep_size
    physical_to_logical: list[int] = []
    for rank in range(ep_size):
        first = rank * experts_per_rank
        physical_to_logical.extend(range(first, first + experts_per_rank))
        physical_to_logical.extend(range(first, first + PCLB_REPLICA_SLOTS_PER_RANK))
    return physical_to_logical


@dataclass(frozen=True)
class PclbTopology:
    """Expert-slot topology of a PCLB model.

    Attributes:
        ep_size: Number of EP ranks (R).
        num_experts: Number of logical routed experts (E).
        num_layers: Number of MoE layers (NL).

    """

    ep_size: int
    num_experts: int
    num_layers: int

    def __post_init__(self) -> None:
        _check_topology(self.ep_size, self.num_experts)
        if self.num_layers < 1:
            raise ValueError(f"PCLB needs a MoE layer, got {self.num_layers}.")

    @property
    def experts_per_rank(self) -> int:
        """Home experts per EP rank (EH)."""
        return self.num_experts // self.ep_size

    @property
    def slots_per_rank(self) -> int:
        """Physical expert slots per EP rank (LP), home slots first."""
        return self.experts_per_rank + PCLB_REPLICA_SLOTS_PER_RANK

    @property
    def num_physical(self) -> int:
        """Physical experts over all EP ranks (P)."""
        return self.ep_size * self.slots_per_rank

    @property
    def num_replica_slots(self) -> int:
        """Replica slots over all EP ranks."""
        return self.ep_size * PCLB_REPLICA_SLOTS_PER_RANK

    def home_slot(self, expert: int) -> int:
        """Return the physical index of the home slot of ``expert``."""
        if not 0 <= expert < self.num_experts:
            raise ValueError(f"Expert {expert} is outside [0, {self.num_experts}).")
        rank, k = divmod(expert, self.experts_per_rank)
        return rank * self.slots_per_rank + k

    def home_slot_map(self) -> list[int]:
        """Return the home slot of every logical expert (the ``home_map``)."""
        return [self.home_slot(expert) for expert in range(self.num_experts)]

    def home_expert_per_slot(self) -> list[int]:
        """Return the expert homed in each physical slot, -1 for replicas."""
        experts: list[int] = []
        for slot in range(self.num_physical):
            rank, k = divmod(slot, self.slots_per_rank)
            is_home = k < self.experts_per_rank
            experts.append(rank * self.experts_per_rank + k if is_home else -1)
        return experts

    def initial_replica_residents(self) -> list[int]:
        """Return the initial expert of each replica slot (a ``cur_all`` row).

        Rank ``r`` starts with copies of its first two home experts, matching
        ``pclb_initial_physical_to_logical_map``.
        """
        experts_per_rank = self.experts_per_rank
        return [
            rank * experts_per_rank + k
            for rank in range(self.ep_size)
            for k in range(PCLB_REPLICA_SLOTS_PER_RANK)
        ]


@dataclass(frozen=True)
class BoardLayout:
    """Offsets, in int32 words, of the symmetric per-rank PCLB board.

    The board holds a header, a reserved region that the kernels' offsets
    skip, per-layer done flags, the published replica directory and the
    histograms exchanged by the data-parallel router.

    Attributes:
        num_words: Size of the board.
        dir_offset: Start of the int64 ``[2, num_layers, 2]`` directory of
            replica residents, each tagged with its epoch in the high word.
        dp_hist_offset: Start of the double-buffered int32
            ``[2, num_layers, num_experts]`` data-parallel histograms.
        dp_epoch_offset: Start of the int32 ``[num_layers]`` epochs that
            publish those histograms.
        reserved_offset: Start of the reserved region, which nothing reads or
            writes.
        reserved_words: Its size; the kernels place the done flags after it.

    """

    num_words: int
    dir_offset: int
    dp_hist_offset: int
    dp_epoch_offset: int
    reserved_offset: int
    reserved_words: int


def board_layout(num_layers: int, num_experts: int) -> BoardLayout:
    """Lay out the symmetric PCLB board.

    Args:
        num_layers: Number of MoE layers.
        num_experts: Number of logical routed experts.

    Returns:
        The board layout shared by the planner and the routers.

    """
    layer_expert_words = num_layers * num_experts
    reserved_words = 4 * layer_expert_words
    done_offset = BOARD_HEADER_WORDS + reserved_words
    dir_offset = (done_offset + num_layers + 1) & ~1
    dir_words = 2 * num_layers * PCLB_REPLICA_SLOTS_PER_RANK * 2
    dp_hist_offset = (dir_offset + dir_words + 3) & ~3
    dp_epoch_offset = dp_hist_offset + 2 * layer_expert_words
    return BoardLayout(
        num_words=dp_epoch_offset + num_layers,
        dir_offset=dir_offset,
        dp_hist_offset=dp_hist_offset,
        dp_epoch_offset=dp_epoch_offset,
        reserved_offset=BOARD_HEADER_WORDS,
        reserved_words=reserved_words,
    )


def router_workspace_numel(num_experts: int, ep_size: int) -> int:
    """Return the int32 size of the zero-initialized router workspace.

    The workspace holds the per-step split table (``num_experts``), the
    histogram scratch (``num_experts``), a 4-word barrier, the per-CTA
    histograms (``32 * num_experts``) and the per-CTA quotas
    (``32 * 2 * ep_size``).
    """
    return 34 * num_experts + 4 + 64 * ep_size
