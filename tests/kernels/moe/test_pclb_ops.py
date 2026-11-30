# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCLB ops against the CPU references in ``pclb_reference.py``.

Routed ids, counts, quotas and plans are compared exactly. Router thresholds
come from ``__fdividef``, whose hardware reciprocal the CPU reference only
emulates, so they are compared to within one and the routing is then checked
exactly against the kernel's own threshold table. The planner's forecast takes
a hardware ``rsqrtf``, so plans are compared exactly where the histogram cosine
cannot matter (a fresh forecast, or no decay with a constant swap cost) and by
their invariants elsewhere. The data-parallel router runs against eight fake
EP ranks whose boards share one allocation.
"""

from collections.abc import Callable
from typing import NamedTuple

import pytest
import torch

from tests.kernels.moe import pclb_reference as ref
from vllm.distributed.eplb.pclb import ops
from vllm.distributed.eplb.pclb.layout import board_layout, router_workspace_numel
from vllm.platforms import current_platform

if not (
    current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and ops.pclb_ops_available()
):
    pytest.skip(
        "PCLB ops need an SM100-family GPU and a CUDA >= 12.9 build",
        allow_module_level=True,
    )

EP_SIZE = 8
DEVICE = "cuda"
# Routed expert counts the kernels are built for; the tensor-parallel router
# only takes 256.
NUM_EXPERTS = [256, 384]
TP_NUM_EXPERTS = [256]
MODE_NUM_EXPERTS = [("tp", 256), ("dp", 256), ("dp", 384)]
TP_BLOCK_M = 128
DP_BLOCK_M = 16
DP_MIN_QUOTA = 32
DP_TIMEOUT_US = 200_000


class PlannerArgs(NamedTuple):
    """Trailing ``plan_and_pull`` arguments, in op order."""

    block_m: int
    mtile: bool
    whole_expert: bool
    min_quota: int
    swap_cost: int
    swap_cost_floor: int
    ema_decay: float


# Tensor-parallel defaults and the DeepSeek-V4.1 data-parallel recipe.
PLANNER_ARGS = {
    "tp": PlannerArgs(128, True, True, 128, 320, 128, 0.88),
    "dp": PlannerArgs(16, False, False, 32, 48, 24, 0.80),
}


def _expert_weights(num_experts: int, generator: torch.Generator) -> torch.Tensor:
    """Zipf-like expert popularity in a random expert order."""
    ranks = torch.randperm(num_experts, generator=generator).double()
    return (ranks + 1.0) ** -1.1


def _topk_ids(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    *,
    seed: int,
    dtype: torch.dtype = torch.int32,
    num_padding: int = 0,
) -> torch.Tensor:
    """Skewed CPU top-k ids of distinct experts per token, with
    ``num_padding`` ids of -1 or ``num_experts`` that must pass through."""
    generator = torch.Generator().manual_seed(seed)
    if num_tokens == 0:
        return torch.empty(0, top_k, dtype=dtype)
    weights = _expert_weights(num_experts, generator).expand(num_tokens, -1)
    ids = torch.multinomial(weights, top_k, generator=generator)
    flat = ids.view(-1)
    pad = torch.randperm(flat.numel(), generator=generator)[:num_padding]
    flat[pad[::2]] = -1
    flat[pad[1::2]] = num_experts
    return ids.to(dtype)


def _histogram(num_ids: int, num_experts: int, *, seed: int) -> torch.Tensor:
    """Skewed int64 histogram of ``num_ids`` routed ids."""
    generator = torch.Generator().manual_seed(seed)
    weights = _expert_weights(num_experts, generator)
    picks = torch.multinomial(weights, num_ids, True, generator=generator)
    return torch.bincount(picks, minlength=num_experts)


def _on_device(ids: torch.Tensor, row_offset: int = 0) -> torch.Tensor:
    """Copy ``ids`` to the GPU, ``row_offset`` rows into a larger buffer so
    the kernels also see unaligned starts."""
    buf = torch.full(
        (ids.shape[0] + row_offset, ids.shape[1]), -7, dtype=ids.dtype, device=DEVICE
    )
    view = buf[row_offset:]
    view.copy_(ids)
    return view


def _hot_replicas(hist: torch.Tensor) -> torch.Tensor:
    """A ``cur_all`` row copying the hottest experts to the coldest ranks.

    The last replica duplicates the first copied expert, so the kernels must
    ignore it, and replica 1 holds no expert.
    """
    num_experts = hist.numel()
    eh = num_experts // EP_SIZE
    row = ref.initial_cur_all(num_experts, EP_SIZE).tolist()
    loads = hist.view(EP_SIZE, eh).sum(1)
    replicas = [2 * r + k for r in torch.argsort(loads).tolist() for k in range(2)]
    hot = torch.argsort(hist, descending=True, stable=True).tolist()
    for q in replicas[:-1]:
        row[q] = next(e for e in hot if e // eh != q // 2 and e not in row)
    first = row[replicas[0]]
    last = replicas[-1]
    if first // eh != last // 2:
        row[last] = first
    row[1] = -1
    return torch.tensor(row, dtype=torch.int32)


def _random_split(topo: ref.Topology, seed: int) -> torch.Tensor:
    """A split row of random thresholds, the extremes included, to random
    replica slots, with about 40% of the home slots unsplit."""
    generator = torch.Generator().manual_seed(seed)
    num_physical = topo.num_physical
    thresholds = torch.randint(0, ref.THR_ONE + 1, (num_physical,), generator=generator)
    thresholds[:4] = torch.tensor([0, 1, ref.THR_ONE - 1, ref.THR_ONE])
    nrep = topo.num_replica_slots
    replicas = torch.tensor([topo.replica_slot(q) for q in range(nrep)])
    picks = torch.randint(0, nrep, (num_physical,), generator=generator)
    split = (thresholds << ref.ALT_BITS) | replicas[picks]
    split[torch.rand(num_physical, generator=generator) < 0.4] = 0
    return split.to(torch.int32)


def _random_counts(num_physical: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 1000, (num_physical,), generator=generator).to(torch.int32)


def _slot_experts(cur_all_row: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Expert held by every physical slot."""
    topo = ref.Topology(EP_SIZE, num_experts)
    held = torch.full((topo.num_physical,), -1, dtype=torch.int64)
    held[topo.home_slots()] = torch.arange(num_experts)
    for q, expert in enumerate(cur_all_row.tolist()):
        held[topo.replica_slot(q)] = expert
    return held


def _assert_home_or_replica(
    routed: torch.Tensor, ids: torch.Tensor, cur_all_row: torch.Tensor, num_experts
) -> None:
    """Every id lands on a slot holding its expert; others pass through."""
    flat_in = ids.reshape(-1).to(torch.int64)
    flat_out = routed.cpu().reshape(-1).to(torch.int64)
    valid = (flat_in >= 0) & (flat_in < num_experts)
    assert torch.equal(flat_out[~valid], flat_in[~valid])
    held = _slot_experts(cur_all_row, num_experts)
    assert torch.equal(held[flat_out[valid]], flat_in[valid])


def _assert_split_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Split entries match exactly except ``__fdividef`` thresholds, which
    may differ by one."""
    actual = actual.cpu().to(torch.int64)
    expected = expected.to(torch.int64)
    assert torch.equal(actual == 0, expected == 0)
    assert torch.equal(actual & 1023, expected & 1023)
    thr_diff = (actual >> ref.ALT_BITS) - (expected >> ref.ALT_BITS)
    assert thr_diff.abs().le(1).all()


def _workspace(num_experts: int) -> torch.Tensor:
    numel = router_workspace_numel(num_experts, EP_SIZE)
    return torch.zeros(numel, dtype=torch.int32, device=DEVICE)


def _assert_workspace_restored(workspace: torch.Tensor, num_experts: int) -> None:
    """The histogram scratch and the arrival counter are zero again."""
    workspace = workspace.cpu()
    assert not workspace[num_experts : 2 * num_experts].any()
    assert int(workspace[2 * num_experts]) == 0


def test_pclb_supported_matches_instantiations():
    assert ops.pclb_supported(8, 256)
    assert ops.pclb_supported(8, 384)
    assert not ops.pclb_supported(4, 256)
    assert not ops.pclb_supported(8, 288)


@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_tokens", [0, 1, 3, 1000, 8192])
@pytest.mark.parametrize("top_k", [6, 8])
@pytest.mark.parametrize("row_offset", [0, 1])
def test_route_home_matches_reference(
    num_experts, dtype, num_tokens, top_k, row_offset
):
    """route_home is a pure table lookup that passes other ids through."""
    ids = _topk_ids(num_tokens, top_k, num_experts, seed=1, dtype=dtype, num_padding=9)
    num_physical = num_experts + 2 * EP_SIZE
    generator = torch.Generator().manual_seed(2)
    home_map = torch.randperm(num_physical, generator=generator)[:num_experts]
    home_map = home_map.to(torch.int32)
    routed = _on_device(ids, row_offset)

    ops.route_home(routed, home_map.to(DEVICE))

    assert torch.equal(routed.cpu(), ref.route_home(ids, home_map))


@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_tokens", [0, 1, 1000, 8192])
@pytest.mark.parametrize("top_k", [6, 8])
def test_route_split_matches_reference(num_experts, dtype, num_tokens, top_k):
    """route_split hashes (row, home slot) against each split threshold and
    counts every id at its home slot."""
    topo = ref.Topology(EP_SIZE, num_experts)
    ids = _topk_ids(num_tokens, top_k, num_experts, seed=3, dtype=dtype, num_padding=9)
    split = _random_split(topo, seed=4)
    cnt = _random_counts(topo.num_physical, seed=5)
    routed = _on_device(ids)
    cnt_dev = cnt.to(DEVICE)

    ops.route_split(routed, split.to(DEVICE), cnt_dev, EP_SIZE)

    expected_ids, expected_cnt = ref.route_split(ids, split, cnt, EP_SIZE)
    assert torch.equal(routed.cpu(), expected_ids)
    assert torch.equal(cnt_dev.cpu(), expected_cnt)


class _TpResult(NamedTuple):
    ids: torch.Tensor
    cnt_row: torch.Tensor
    workspace: torch.Tensor


def _route_tp(
    ids: torch.Tensor,
    cur_all: torch.Tensor,
    cnt: torch.Tensor,
    *,
    block_m: int,
    mtile: bool,
    row_offset: int = 0,
) -> _TpResult:
    """Run route_tp on GPU copies of the inputs."""
    routed = _on_device(ids, row_offset)
    cnt_dev = cnt.to(DEVICE)
    workspace = _workspace(cnt.numel() - 2 * EP_SIZE)
    ops.route_tp(routed, cur_all.to(DEVICE), cnt_dev, workspace, block_m, mtile)
    return _TpResult(routed.cpu(), cnt_dev.cpu(), workspace.cpu())


def _check_route_tp(
    ids: torch.Tensor,
    cur_all: torch.Tensor,
    num_experts: int,
    *,
    block_m: int,
    mtile: bool,
    row_offset: int = 0,
) -> None:
    """Compare route_tp with the reference and with a second launch, as on
    another TP rank, and check that it restores its workspace."""
    topo = ref.Topology(EP_SIZE, num_experts)
    cnt = _random_counts(topo.num_physical, seed=6)
    actual = _route_tp(
        ids, cur_all, cnt, block_m=block_m, mtile=mtile, row_offset=row_offset
    )
    expected = ref.route_tp(ids, cur_all, cnt, block_m=block_m, mtile=mtile)

    assert torch.equal(actual.cnt_row, expected.cnt_row)
    table = actual.workspace[: topo.num_replica_slots]
    if expected.table is None:
        assert not table.any()
        assert torch.equal(actual.ids, expected.ids)
    else:
        _assert_split_close(table, expected.table)
        by_table = ref.apply_tp_table(ids, cur_all, table, num_experts)
        assert torch.equal(actual.ids, by_table)
    _assert_home_or_replica(actual.ids, ids, cur_all, num_experts)
    _assert_workspace_restored(actual.workspace, num_experts)

    other_rank = _route_tp(ids, cur_all, cnt, block_m=block_m, mtile=mtile)
    assert torch.equal(other_rank.ids, actual.ids)
    assert torch.equal(other_rank.cnt_row, actual.cnt_row)
    assert torch.equal(other_rank.workspace[: topo.num_replica_slots], table)


@pytest.mark.parametrize("num_experts", TP_NUM_EXPERTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_tokens", [0, 1, 3, 16, 17, 1000, 2048, 8192])
@pytest.mark.parametrize("top_k", [6, 8])
@pytest.mark.parametrize("row_offset", [0, 1])
def test_route_tp_matches_reference(num_experts, dtype, num_tokens, top_k, row_offset):
    """The tensor-parallel router counts the layer exactly, solves the replica
    table from the histogram alone and routes each id by its position and
    expert, so every TP rank routes identically."""
    ids = _topk_ids(num_tokens, top_k, num_experts, seed=7, dtype=dtype, num_padding=9)
    cur_all = _hot_replicas(ref.expert_histogram(ids, num_experts))
    _check_route_tp(
        ids,
        cur_all,
        num_experts,
        block_m=TP_BLOCK_M,
        mtile=True,
        row_offset=row_offset,
    )


@pytest.mark.parametrize("num_experts", TP_NUM_EXPERTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_tokens", [1000, 12288])
def test_route_tp_token_mode_matches_reference(num_experts, dtype, num_tokens):
    """Without tiles the router balances tokens. With 12288 tokens a
    replicated expert exceeds the 4095 tokens the warp's packed water-fill
    can hold, so the unpacked water-fill runs."""
    ids = _topk_ids(num_tokens, 8, num_experts, seed=8, dtype=dtype, num_padding=9)
    hist = ref.expert_histogram(ids, num_experts)
    cur_all = _hot_replicas(hist)
    eh = num_experts // EP_SIZE
    replicated = [
        e
        for q, e in enumerate(cur_all.tolist())
        if 0 <= e < num_experts and e // eh != q // 2
    ]
    assert (int(hist[replicated].max()) >= 4096) == (num_tokens > 8192)
    _check_route_tp(ids, cur_all, num_experts, block_m=DP_BLOCK_M, mtile=False)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_route_tp_without_replicas_routes_home_and_counts(dtype):
    """With only idle replicas (copies of each rank's own experts) the router
    takes its single-pass path: every id goes home, the layer is still
    counted and the replica table is left alone."""
    num_experts = 256
    topo = ref.Topology(EP_SIZE, num_experts)
    ids = _topk_ids(3000, 8, num_experts, seed=9, dtype=dtype, num_padding=9)
    cur_all = ref.initial_cur_all(num_experts, EP_SIZE)
    cnt = _random_counts(topo.num_physical, seed=10)

    actual = _route_tp(ids, cur_all, cnt, block_m=TP_BLOCK_M, mtile=True)

    home_map = ref.home_slot_map(num_experts, EP_SIZE)
    assert torch.equal(actual.ids, ref.route_home(ids, home_map))
    expected = ref.route_tp(ids, cur_all, cnt, block_m=TP_BLOCK_M, mtile=True)
    assert expected.table is None
    assert torch.equal(actual.cnt_row, expected.cnt_row)
    assert not actual.workspace[: topo.num_replica_slots].any()
    _assert_workspace_restored(actual.workspace, num_experts)


@pytest.mark.parametrize("num_experts", TP_NUM_EXPERTS)
def test_route_tp_does_not_depend_on_the_grid(num_experts):
    """Padding rows change the launch grid but neither the histogram nor the
    positions of the real ids, so the real rows must route identically."""
    ids = _topk_ids(1000, 8, num_experts, seed=11)
    cur_all = _hot_replicas(ref.expert_histogram(ids, num_experts))
    padded = torch.cat([ids, torch.full((15000, 8), -1, dtype=ids.dtype)])
    cnt = torch.zeros(num_experts + 2 * EP_SIZE, dtype=torch.int32)

    small = _route_tp(ids, cur_all, cnt, block_m=TP_BLOCK_M, mtile=True)
    large = _route_tp(padded, cur_all, cnt, block_m=TP_BLOCK_M, mtile=True)

    assert torch.equal(large.ids[: ids.shape[0]], small.ids)
    assert torch.equal(large.cnt_row, small.cnt_row)


class _FakeBoards:
    """The PCLB boards of all EP ranks in one allocation.

    The data-parallel router of one rank publishes to its own board and reads
    the others, so each rank's view of the world is set up by writing the
    others' boards directly.
    """

    def __init__(self, num_layers: int, num_experts: int) -> None:
        self.layout = board_layout(num_layers, num_experts)
        self.num_layers = num_layers
        self.num_experts = num_experts
        # Keep every board 256-byte aligned like a separate allocation.
        stride = -(-self.layout.num_words // 64) * 64
        self.words = torch.zeros(EP_SIZE, stride, dtype=torch.int32, device=DEVICE)
        base = self.words.data_ptr()
        self.ptrs = torch.tensor(
            [base + 4 * stride * rank for rank in range(EP_SIZE)],
            dtype=torch.int64,
            device=DEVICE,
        )

    def hist_row(self, rank: int, layer: int, board_epoch: int) -> torch.Tensor:
        """The histogram ``rank`` publishes for ``layer`` under the epoch."""
        row = (board_epoch & 1) * self.num_layers + layer
        start = self.layout.dp_hist_offset + row * self.num_experts
        return self.words[rank, start : start + self.num_experts]

    def epoch(self, rank: int, layer: int) -> int:
        return int(self.words[rank, self.layout.dp_epoch_offset + layer])

    def publish(
        self, rank: int, layer: int, board_epoch: int, hist: torch.Tensor
    ) -> None:
        self.hist_row(rank, layer, board_epoch).copy_(hist)
        self.words[rank, self.layout.dp_epoch_offset + layer] = board_epoch

    def set_directory(self, layer: int, dir_epoch: int, entries: torch.Tensor) -> None:
        """Publish every rank's int64 ``[2]`` replica directory entries."""
        directory = ref.board_directory(
            self.words, self.layout.dir_offset, self.num_layers
        )
        directory[:, dir_epoch & 1, layer] = entries.to(DEVICE)


def _directory(residents: torch.Tensor, dir_epoch: int) -> torch.Tensor:
    """int64 ``[R, 2]`` directory entries of a ``cur_all`` row."""
    words = [ref.dir_entry(dir_epoch, int(e)) for e in residents.tolist()]
    return torch.tensor(words, dtype=torch.int64).view(EP_SIZE, 2)


def _route_dp(
    ids: torch.Tensor,
    boards: _FakeBoards,
    cnt: torch.Tensor,
    *,
    rank: int,
    layer: int,
    board_epoch: int,
    dir_epoch: int,
    timeout_us: int = DP_TIMEOUT_US,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run route_dp as ``rank``; return the ids, counts, split and workspace."""
    routed = _on_device(ids)
    cnt_dev = cnt.to(DEVICE)
    # The router rewrites the whole split row.
    split = torch.full_like(cnt_dev, 12345)
    workspace = _workspace(boards.num_experts)
    ops.route_dp(
        routed,
        boards.ptrs,
        split,
        cnt_dev,
        workspace,
        rank,
        layer,
        boards.num_layers,
        board_epoch,
        dir_epoch,
        DP_BLOCK_M,
        DP_MIN_QUOTA,
        timeout_us,
    )
    return routed.cpu(), cnt_dev.cpu(), split.cpu(), workspace.cpu()


@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_route_dp_matches_reference(num_experts, dtype):
    """Each rank routes its own tokens by the global histogram: the ranks
    together move exactly the global quota of every replicated expert, write
    the same decode split and take the global totals as their counts."""
    num_layers, layer, board_epoch, dir_epoch = 3, 1, 9, 4
    topo = ref.Topology(EP_SIZE, num_experts)
    boards = _FakeBoards(num_layers, num_experts)
    tokens = [700, 0, 1, 33, 256, 1000, 64, 2048]
    ids = [
        _topk_ids(n, 8, num_experts, seed=20 + rank, dtype=dtype, num_padding=5)
        for rank, n in enumerate(tokens)
    ]
    hists = torch.stack([ref.expert_histogram(i, num_experts) for i in ids])
    residents = _hot_replicas(hists.sum(0))
    entries = _directory(residents, dir_epoch)
    # A replica published for another step is not routed to.
    entries[3, 1] = ref.dir_entry(dir_epoch + 2, int(residents[7]))
    boards.set_directory(layer, dir_epoch, entries)
    for rank in range(EP_SIZE):
        boards.publish(rank, layer, board_epoch, hists[rank])

    moved = torch.zeros(num_experts, dtype=torch.int64)
    splits = []
    for rank, rank_ids in enumerate(ids):
        cnt = _random_counts(topo.num_physical, seed=rank)
        routed, cnt_out, split, workspace = _route_dp(
            rank_ids,
            boards,
            cnt,
            rank=rank,
            layer=layer,
            board_epoch=board_epoch,
            dir_epoch=dir_epoch,
        )
        expected = ref.route_dp(
            rank_ids,
            hists,
            entries,
            cnt,
            rank=rank,
            dir_epoch=dir_epoch,
            block_m=DP_BLOCK_M,
            min_quota=DP_MIN_QUOTA,
        )
        assert expected.split is not None

        assert torch.equal(routed, expected.ids)
        assert torch.equal(cnt_out, expected.cnt_row)
        assert torch.equal(workspace[:num_experts], expected.split_exact)
        _assert_split_close(split, expected.split_row)
        _assert_workspace_restored(workspace, num_experts)
        published = boards.hist_row(rank, layer, board_epoch).cpu()
        assert torch.equal(published, hists[rank].to(torch.int32))
        assert boards.epoch(rank, layer) == board_epoch

        flat_in = rank_ids.reshape(-1).to(torch.int64)
        flat_out = routed.reshape(-1).to(torch.int64)
        valid = (flat_in >= 0) & (flat_in < num_experts)
        homes = topo.home_slots()[flat_in.clamp(0, num_experts - 1)]
        to_replica = valid & (flat_out != homes)
        moved += torch.bincount(flat_in[to_replica], minlength=num_experts)
        splits.append(split)

    assert torch.equal(moved, expected.split.global_moves)
    assert expected.split.global_moves.any()
    assert all(torch.equal(split, splits[0]) for split in splits)


def test_route_dp_routes_home_when_a_peer_times_out():
    """If a peer does not publish within the timeout, the layer routes home
    and its counts are dropped instead of waiting forever."""
    num_experts, num_layers, layer, epoch = 256, 2, 0, 3
    topo = ref.Topology(EP_SIZE, num_experts)
    boards = _FakeBoards(num_layers, num_experts)
    ids = _topk_ids(512, 8, num_experts, seed=30, num_padding=5)
    hist = ref.expert_histogram(ids, num_experts)
    hists = hist.expand(EP_SIZE, -1)
    entries = _directory(_hot_replicas(hist), epoch)
    boards.set_directory(layer, epoch, entries)
    for rank in range(EP_SIZE):
        boards.publish(rank, layer, epoch if rank != 6 else epoch - 1, hist)
    cnt = _random_counts(topo.num_physical, seed=31)

    routed, cnt_out, split, workspace = _route_dp(
        ids,
        boards,
        cnt,
        rank=0,
        layer=layer,
        board_epoch=epoch,
        dir_epoch=epoch,
        timeout_us=2000,
    )

    expected = ref.route_dp(
        ids,
        hists,
        entries,
        cnt,
        rank=0,
        dir_epoch=epoch,
        block_m=DP_BLOCK_M,
        min_quota=DP_MIN_QUOTA,
        peers_ready=False,
    )
    assert torch.equal(routed, expected.ids)
    assert torch.equal(cnt_out, expected.cnt_row)
    assert not split.any()
    assert not workspace[:num_experts].any()
    assert boards.epoch(0, layer) == epoch


def test_route_dp_publishes_an_empty_batch():
    """A rank without tokens still publishes an empty histogram, so its peers
    never wait for it, and it takes the global counts."""
    num_experts, num_layers, layer, epoch = 384, 2, 1, 5
    topo = ref.Topology(EP_SIZE, num_experts)
    boards = _FakeBoards(num_layers, num_experts)
    hists = torch.stack(
        [_histogram(500, num_experts, seed=40 + rank) for rank in range(EP_SIZE)]
    )
    hists[2] = 0
    boards.set_directory(layer, epoch, _directory(_hot_replicas(hists.sum(0)), epoch))
    for rank in range(EP_SIZE):
        boards.publish(rank, layer, epoch, hists[rank])
    # Rank 2 last published two steps ago, into the same histogram buffer.
    boards.publish(2, layer, epoch - 2, torch.ones(num_experts, dtype=torch.int32))
    empty = torch.empty(0, 6, dtype=torch.int32)
    cnt = torch.zeros(topo.num_physical, dtype=torch.int32)

    _, cnt_out, _, workspace = _route_dp(
        empty, boards, cnt, rank=2, layer=layer, board_epoch=epoch, dir_epoch=epoch
    )

    assert boards.epoch(2, layer) == epoch
    assert not boards.hist_row(2, layer, epoch).any()
    assert torch.equal(cnt_out, ref.home_count_rows(hists.sum(0), EP_SIZE))
    _assert_workspace_restored(workspace, num_experts)


class _PlannerState(NamedTuple):
    """The mutable tensors of ``plan_and_pull``, in op order."""

    cnt: torch.Tensor
    ema: torch.Tensor
    own_cur: torch.Tensor
    cur_all: torch.Tensor
    plan: torch.Tensor
    stats: torch.Tensor
    scratch: torch.Tensor
    own_dir: torch.Tensor

    @classmethod
    def initial(cls, num_layers: int, num_experts: int, rank: int) -> "_PlannerState":
        """CPU state of a fresh runtime, with stale values in the count
        columns of the replica slots and in the scratch."""
        topo = ref.Topology(EP_SIZE, num_experts)
        cur_all = ref.initial_cur_all(num_experts, EP_SIZE).repeat(num_layers, 1)
        cnt = torch.full((num_layers, topo.num_physical), 99, dtype=torch.int32)
        cnt[:, topo.home_slots()] = 0
        return cls(
            cnt=cnt,
            ema=torch.zeros(num_layers, num_experts, dtype=torch.float32),
            own_cur=cur_all[:, 2 * rank : 2 * rank + 2].clone(),
            cur_all=cur_all,
            plan=torch.zeros(num_layers, 8, dtype=torch.int32),
            stats=torch.zeros(8, dtype=torch.int32),
            scratch=torch.full((num_layers,), 7, dtype=torch.int32),
            own_dir=torch.zeros(2, num_layers, 2, dtype=torch.int64),
        )

    def to(self, device: str) -> "_PlannerState":
        return _PlannerState(*(t.to(device, copy=True) for t in self))

    def add_counts(self, hists: torch.Tensor) -> None:
        """Count a step's ``[NL, E]`` histograms at the home slots."""
        home = ref.Topology(EP_SIZE, hists.shape[1]).home_slots()
        self.cnt[:, home.to(self.cnt.device)] += hists.to(self.cnt)


class _PeerSlabs:
    """Every EP rank's per-layer expert slabs, on one GPU.

    Tensor ``t`` of rank ``r`` in layer ``l`` is an ``[LP, SLOT_BYTES[t]]``
    uint8 slab of random bytes. The pull copies home rows of other ranks'
    slabs into the replica rows of ``rank``'s slabs.
    """

    # The second slot size is not a multiple of 16 bytes.
    SLOT_BYTES = (4096, 1036)

    def __init__(self, num_layers: int, num_experts: int, rank: int) -> None:
        topo = ref.Topology(EP_SIZE, num_experts)
        generator = torch.Generator(device=DEVICE).manual_seed(0)
        self.rank = rank
        self.experts_per_rank = topo.experts_per_rank
        self.slabs = [
            [
                [
                    torch.randint(
                        0,
                        256,
                        (topo.slots_per_rank, nbytes),
                        dtype=torch.uint8,
                        device=DEVICE,
                        generator=generator,
                    )
                    for nbytes in self.SLOT_BYTES
                ]
                for _ in range(EP_SIZE)
            ]
            for _ in range(num_layers)
        ]
        eh = self.experts_per_rank
        self.mirror_ptrs = torch.tensor(
            [
                [[slab.data_ptr() for slab in tensors] for tensors in layer]
                for layer in self.slabs
            ],
            dtype=torch.int64,
            device=DEVICE,
        )
        self.dst_ptrs = torch.tensor(
            [
                [[slab[eh + k].data_ptr() for slab in layer[rank]] for k in range(2)]
                for layer in self.slabs
            ],
            dtype=torch.int64,
            device=DEVICE,
        )
        self.slot_nbytes = torch.tensor(
            self.SLOT_BYTES, dtype=torch.int64, device=DEVICE
        )

    def replica_rows(self) -> list[list[list[torch.Tensor]]]:
        """Snapshot of ``rank``'s replica rows, ``[layer][k][tensor]``."""
        eh = self.experts_per_rank
        return [
            [[slab[eh + k].clone() for slab in layer[self.rank]] for k in range(2)]
            for layer in self.slabs
        ]

    def assert_pulled(
        self, tasks: list[ref.PullTask], before: list[list[list[torch.Tensor]]]
    ) -> None:
        """Replica rows hold the pulled home rows; the others are untouched."""
        eh = self.experts_per_rank
        expected = [[list(rows) for rows in layer] for layer in before]
        for task in tasks:
            for t, slab in enumerate(self.slabs[task.layer][task.owner]):
                expected[task.layer][task.slot][t] = slab[task.row]
        for layer, rows in enumerate(expected):
            for k, tensors in enumerate(rows):
                for t, row in enumerate(tensors):
                    actual = self.slabs[layer][self.rank][t][eh + k]
                    assert torch.equal(actual, row), (layer, k, t)


def _plan_and_pull(
    state: _PlannerState,
    slabs: _PeerSlabs,
    *,
    rank: int,
    active_layers: int,
    next_dir_epoch: int,
    args: PlannerArgs,
) -> None:
    ops.plan_and_pull(
        *state,
        slabs.mirror_ptrs,
        slabs.dst_ptrs,
        slabs.slot_nbytes,
        rank,
        active_layers,
        next_dir_epoch,
        *args,
    )


def _step_histograms(step: int, num_layers: int, num_experts: int) -> torch.Tensor:
    """Per-layer histograms of 8192 tokens with top-8 routing. The expert
    popularity holds for two steps, then shifts."""
    return torch.stack(
        [
            _histogram(8192 * 8, num_experts, seed=1000 * (step // 2) + layer)
            for layer in range(num_layers)
        ]
    )


def _check_plan_matches_reference(
    num_experts: int, args: PlannerArgs, num_steps: int
) -> None:
    num_layers, rank = 4, 3
    active_layers = num_layers - 1
    expected = _PlannerState.initial(num_layers, num_experts, rank)
    actual = expected.to(DEVICE)
    slabs = _PeerSlabs(num_layers, num_experts, rank)
    moved = False
    for step in range(num_steps):
        hists = _step_histograms(step, num_layers, num_experts)
        expected.add_counts(hists)
        actual.add_counts(hists)
        before = slabs.replica_rows()
        residents = expected.cur_all.clone()

        _plan_and_pull(
            actual,
            slabs,
            rank=rank,
            active_layers=active_layers,
            next_dir_epoch=step + 1,
            args=args,
        )

        tasks = ref.plan_and_pull(
            *expected,
            rank=rank,
            active_layers=active_layers,
            next_dir_epoch=step + 1,
            **args._asdict(),
        )
        for name, want, got in zip(_PlannerState._fields, expected, actual):
            assert torch.equal(got.cpu(), want), f"{name} differs at step {step}"
        slabs.assert_pulled(tasks, before)
        moved = moved or not torch.equal(expected.cur_all, residents)
    # Whether this rank pulls a replica depends on the data; any move counts.
    assert moved, "the planner moved no replica"


@pytest.mark.parametrize(("mode", "num_experts"), MODE_NUM_EXPERTS)
def test_plan_and_pull_matches_reference_from_a_fresh_forecast(num_experts, mode):
    """Without a forecast the planner's histogram cosine is zero, so the whole
    plan, including the cosine-scaled swap cost, is exact."""
    _check_plan_matches_reference(num_experts, PLANNER_ARGS[mode], num_steps=1)


@pytest.mark.parametrize(("mode", "num_experts"), MODE_NUM_EXPERTS)
def test_plan_and_pull_matches_reference_over_steps(num_experts, mode):
    """Without decay and with a constant swap cost the cosine cannot change
    the plan, so chained steps, where replicas persist and move again, stay
    exact."""
    args = PLANNER_ARGS[mode]
    args = args._replace(ema_decay=0.0, swap_cost=args.swap_cost_floor)
    _check_plan_matches_reference(num_experts, args, num_steps=5)


@pytest.mark.parametrize(("mode", "num_experts"), MODE_NUM_EXPERTS)
def test_plan_and_pull_invariants(num_experts, mode):
    """With the PLANNER_ARGS settings over chained steps, each balanced layer
    consumes its counts, follows the forecast update and re-places at most
    four replicas, at most two of them from one source rank, never onto an
    expert's home rank and never as a second replica of an expert; the plan,
    the published directory and the pulled bytes follow the new replicas."""
    args = PLANNER_ARGS[mode]
    num_layers, rank = 4, 5
    active = num_layers - 1
    topo = ref.Topology(EP_SIZE, num_experts)
    eh = topo.experts_per_rank
    home = topo.home_slots()
    is_home = torch.zeros(topo.num_physical, dtype=torch.bool)
    is_home[home] = True
    state = _PlannerState.initial(num_layers, num_experts, rank).to(DEVICE)
    slabs = _PeerSlabs(num_layers, num_experts, rank)
    for step in range(5):
        state.add_counts(_step_histograms(step, num_layers, num_experts))
        old = state.to("cpu")
        before = slabs.replica_rows()
        epoch = step + 1

        _plan_and_pull(
            state,
            slabs,
            rank=rank,
            active_layers=active,
            next_dir_epoch=epoch,
            args=args,
        )

        new = state.to("cpu")
        kept = 0
        for name in ("cnt", "ema", "own_cur", "cur_all", "plan", "scratch"):
            assert torch.equal(getattr(new, name)[active:], getattr(old, name)[active:])
        assert not new.cnt[:active, home].any()
        assert torch.equal(new.cnt[:, ~is_home], old.cnt[:, ~is_home])
        assert not new.scratch[:active].any()
        assert torch.equal(new.own_dir[(epoch & 1) ^ 1], old.own_dir[(epoch & 1) ^ 1])
        for layer in range(active):
            forecast = ref.forecast(
                old.cnt[layer, home].to(torch.int64), old.ema[layer], args.ema_decay
            )
            torch.testing.assert_close(
                new.ema[layer], forecast.ema, rtol=1e-5, atol=1e-5
            )

            row = new.cur_all[layer].tolist()
            old_row = old.cur_all[layer].tolist()
            changed = [q for q in range(topo.num_replica_slots) if row[q] != old_row[q]]
            sources = [row[q] // eh for q in changed]
            assert len(changed) <= 4
            assert all(sources.count(src) <= 2 for src in sources)
            assert all(row[q] // eh != q // 2 for q in changed)
            replicated = [
                e
                for q, e in enumerate(row)
                if 0 <= e < num_experts and e // eh != q // 2
            ]
            assert len(replicated) == len(set(replicated))
            kept += not changed

            for k in range(2):
                want = row[2 * rank + k]
                have = int(old.own_cur[layer, k])
                plan = new.plan[layer, 4 * k : 4 * k + 4].tolist()
                assert plan == [want, int(want != have), want // eh, want % eh]
                assert int(new.own_cur[layer, k]) == want
                entry = int(new.own_dir[epoch & 1, layer, k])
                assert entry == ref.dir_entry(epoch, want)

        stats = (new.stats - old.stats).tolist()
        assert stats[0] == active
        assert stats[1] == kept
        assert stats[3] == 2 * active
        assert stats[2] + stats[4] == 2 * active
        assert stats[5] == 0
        slabs.assert_pulled(ref.pull_tasks(new.plan, active), before)


def _capture_refusal_calls(
    num_experts: int,
) -> tuple[dict[str, Callable[[], None]], list[torch.Tensor]]:
    """One valid call of each op that must refuse capture, and the tensors
    it would modify."""
    num_layers = 2
    topo = ref.Topology(EP_SIZE, num_experts)
    ids = _on_device(_topk_ids(64, 8, num_experts, seed=50))
    cur_all = _hot_replicas(_histogram(512, num_experts, seed=51)).to(DEVICE)
    cnt = torch.zeros(topo.num_physical, dtype=torch.int32, device=DEVICE)
    split = torch.zeros_like(cnt)
    workspace = _workspace(num_experts)
    boards = _FakeBoards(num_layers, num_experts)
    state = _PlannerState.initial(num_layers, num_experts, 0).to(DEVICE)
    slabs = _PeerSlabs(num_layers, num_experts, 0)
    calls = {
        "route_tp": lambda: ops.route_tp(
            ids, cur_all, cnt, workspace, TP_BLOCK_M, True
        ),
        "route_dp": lambda: ops.route_dp(
            ids,
            boards.ptrs,
            split,
            cnt,
            workspace,
            0,
            0,
            num_layers,
            1,
            1,
            DP_BLOCK_M,
            DP_MIN_QUOTA,
            DP_TIMEOUT_US,
        ),
        "plan_and_pull": lambda: _plan_and_pull(
            state,
            slabs,
            rank=0,
            active_layers=num_layers,
            next_dir_epoch=1,
            args=PLANNER_ARGS["tp"],
        ),
    }
    return calls, [ids, cnt, split, workspace, boards.words, *state]


@pytest.mark.parametrize("op", ["route_tp", "route_dp", "plan_and_pull"])
def test_balancing_ops_refuse_cuda_graph_capture(op):
    """The balancing ops take per-launch host values (a barrier generation or
    epochs) that a replayed graph would repeat, so they raise under capture
    and leave their tensors untouched."""
    calls, tensors = _capture_refusal_calls(256)
    snapshot = [t.clone() for t in tensors]
    graph = torch.cuda.CUDAGraph()

    with pytest.raises(RuntimeError), torch.cuda.graph(graph):
        calls[op]()

    for before, after in zip(snapshot, tensors):
        assert torch.equal(before, after)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_static_routes_replay_in_cuda_graph(dtype):
    """Decode steps capture route_home and route_split into CUDA graphs, and
    each replay must route the ids of that step and count them."""
    num_experts, num_tokens, top_k = 256, 32, 8
    topo = ref.Topology(EP_SIZE, num_experts)
    home_map = ref.home_slot_map(num_experts, EP_SIZE)
    split = _random_split(topo, seed=60)
    home_map_dev = home_map.to(DEVICE)
    split_dev = split.to(DEVICE)
    static_ids = torch.zeros(num_tokens, top_k, dtype=dtype, device=DEVICE)
    home_ids = torch.empty_like(static_ids)
    split_ids = torch.empty_like(static_ids)
    cnt = torch.zeros(topo.num_physical, dtype=torch.int32, device=DEVICE)

    def route() -> None:
        home_ids.copy_(static_ids)
        ops.route_home(home_ids, home_map_dev)
        split_ids.copy_(static_ids)
        ops.route_split(split_ids, split_dev, cnt, EP_SIZE)

    route()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        route()

    for seed in (61, 62):
        ids = _topk_ids(
            num_tokens, top_k, num_experts, seed=seed, dtype=dtype, num_padding=3
        )
        static_ids.copy_(ids)
        cnt.zero_()
        graph.replay()

        expected_ids, expected_cnt = ref.route_split(
            ids, split, torch.zeros_like(cnt, device="cpu"), EP_SIZE
        )
        assert torch.equal(home_ids.cpu(), ref.route_home(ids, home_map))
        assert torch.equal(split_ids.cpu(), expected_ids)
        assert torch.equal(cnt.cpu(), expected_cnt)
