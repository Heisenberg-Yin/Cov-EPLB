# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.parallel import EPLBConfig, PCLBConfig
from vllm.distributed.eplb.eplb_state import (
    EplbState,
    _commit_eplb_maps,
    _commit_eplb_maps_for_layer,
)
from vllm.distributed.eplb.pclb.layout import (
    PclbTopology,
    board_layout,
    pclb_initial_physical_to_logical_map,
    router_workspace_numel,
)
from vllm.distributed.eplb.pclb.settings import resolve_pclb_settings
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts


def _make_model_state(
    phy2log: torch.Tensor,
    log2phy: torch.Tensor,
    logcnt: torch.Tensor,
    phy2log_storage: torch.Tensor | None = None,
) -> MagicMock:
    """Build a minimal EplbModelState mock with its map tensors."""
    state = MagicMock()
    state.physical_to_logical_map = phy2log
    state.physical_to_logical_map_buffer = (
        phy2log if phy2log_storage is None else phy2log_storage
    )
    state.logical_to_physical_map = log2phy
    state.logical_replica_count = logcnt
    return state


def test_commit_eplb_maps_shape_change():
    """When the number of physical experts changes, resize the active map within its
    preallocated storage.
    """
    num_layers, num_logical, num_physical = 2, 4, 6
    max_replicas = 3

    # Build current state tensors
    storage = torch.full((num_layers, num_physical + 2), -1, dtype=torch.long)
    model_state = _make_model_state(
        phy2log=storage[:, :num_physical],
        phy2log_storage=storage,
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )

    # The new map has two more physical experts. These new physical experts will
    # automatically map to the first two logical experts
    new_phy2log_larger = (
        (torch.arange(num_physical + 2, dtype=torch.long) % num_logical)
        .unsqueeze(0)
        .expand(num_layers, -1)
    )
    _commit_eplb_maps(model_state, new_phy2log_larger)

    # Check that the number of physical experts has been updated and that the values
    # match
    assert model_state.physical_to_logical_map.shape[1] == num_physical + 2
    assert model_state.physical_to_logical_map.data_ptr() == storage.data_ptr()
    assert torch.equal(model_state.physical_to_logical_map, new_phy2log_larger)


def test_commit_eplb_maps_for_layer_logical_padding():
    """Test that logical_to_physical_map is padded with -1 to fill the
    pre-allocated slots when the new map has fewer replicas than the max.
    """
    num_layers, num_logical, num_physical = 2, 4, 6
    max_replicas = 3

    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, num_physical, dtype=torch.long),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )

    new_phy2log = (
        (torch.arange(num_physical, dtype=torch.long) % num_logical)
        .unsqueeze(0)
        .expand(num_layers, -1)
        .contiguous()
    )
    layer = 0
    _commit_eplb_maps_for_layer(model_state, new_phy2log[layer], layer)

    assert torch.all(model_state.logical_to_physical_map[layer, :, 2] == -1)


def test_commit_eplb_maps_for_layer_shape_assert():
    """Test that a mismatched number of physical experts triggers an assertion error."""
    num_layers, num_logical, num_physical = 2, 4, 6

    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, num_physical, dtype=torch.long),
        log2phy=torch.full((num_layers, num_logical, 2), -1, dtype=torch.long),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )
    bad_phy2log = torch.zeros(num_layers, num_physical + 1, dtype=torch.long)
    with pytest.raises(AssertionError):
        _commit_eplb_maps_for_layer(model_state, bad_phy2log, layer=0)


def test_commit_eplb_maps():
    """Test that all values are copied correctly into model_state."""
    num_layers, num_logical, num_physical, max_replicas = 2, 3, 4, 2

    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, num_physical, dtype=torch.long),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )

    new_phy2log = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]], dtype=torch.long)
    new_log2phy = torch.tensor(
        [[[0, 3], [1, -1], [2, -1]], [[2, -1], [0, 3], [1, -1]]], dtype=torch.long
    )
    new_logcnt = torch.tensor([[2, 1, 1], [1, 2, 1]], dtype=torch.long)

    _commit_eplb_maps(model_state, new_phy2log)

    assert torch.equal(model_state.physical_to_logical_map, new_phy2log)
    assert torch.equal(model_state.logical_to_physical_map, new_log2phy)
    assert torch.equal(model_state.logical_replica_count, new_logcnt)


def test_commit_eplb_maps_for_layer():
    """Test that only the target layer is updated"""
    num_layers, num_logical, max_replicas = 2, 3, 2

    original_phy2log = torch.tensor([[9, 9, 9, 9], [8, 8, 8, 8]], dtype=torch.long)
    model_state = _make_model_state(
        phy2log=original_phy2log.clone(),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )

    new_phy2log = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]], dtype=torch.long)
    new_log2phy = torch.tensor(
        [[[0, 3], [1, -1], [2, -1]], [[2, -1], [0, 3], [1, -1]]], dtype=torch.long
    )
    new_logcnt = torch.tensor([[2, 1, 1], [1, 2, 1]], dtype=torch.long)

    _commit_eplb_maps_for_layer(model_state, new_phy2log[0], layer=0)

    # Layer 0 updated
    assert torch.equal(model_state.physical_to_logical_map[0], new_phy2log[0])
    assert torch.equal(model_state.logical_to_physical_map[0], new_log2phy[0])
    assert torch.equal(model_state.logical_replica_count[0], new_logcnt[0])

    # Layer 1 untouched
    assert torch.equal(model_state.physical_to_logical_map[1], original_phy2log[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_commit_eplb_maps_for_layer_does_not_sync_host():
    """Async EPLB commits a layer from the main thread every step, so the commit
    must not synchronize the host with the GPU."""
    num_layers, num_logical, max_replicas = 2, 3, 2
    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, 4, dtype=torch.long, device="cuda"),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas),
            -1,
            dtype=torch.long,
            device="cuda",
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long, device="cuda"),
    )
    new_phy2log = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _commit_eplb_maps_for_layer(model_state, new_phy2log, layer=0)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)


def test_pclb_initial_map_puts_homes_first_then_own_copies():
    """Each rank holds its own experts in order, then copies of its first two,
    which no router uses, so PCLB starts out routing like static EP."""
    physical_to_logical = pclb_initial_physical_to_logical_map(256, 16)

    expected = []
    for rank in range(8):
        homes = list(range(32 * rank, 32 * rank + 32))
        expected += homes + homes[:2]
    assert physical_to_logical == expected


@pytest.mark.parametrize(
    ("num_routed_experts", "num_redundant_experts", "match"),
    [
        (256, 15, "2 redundant experts per EP rank"),
        (250, 16, "divide evenly"),
        (256, 2, "at least 2 EP ranks"),
        (8, 16, "at least 2 routed experts per EP rank"),
    ],
)
def test_pclb_initial_map_rejects_unsupported_counts(
    num_routed_experts, num_redundant_experts, match
):
    with pytest.raises(ValueError, match=match):
        pclb_initial_physical_to_logical_map(num_routed_experts, num_redundant_experts)


def test_build_initial_map_selects_layout_by_mode():
    """The default layout is unchanged; PCLB mode switches to its own layout,
    and without redundant experts both are the identity."""
    build = EplbState.build_initial_global_physical_to_logical_map
    periodic = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3]
    assert list(build(8, 4)) == periodic
    assert list(build(8, 4, "periodic")) == periodic
    assert list(build(8, 4, "pclb")) == [0, 1, 2, 3, 0, 1, 4, 5, 6, 7, 4, 5]
    assert list(build(8, 0, "pclb")) == list(range(8))


def test_pclb_topology_matches_initial_map():
    topology = PclbTopology(ep_size=8, num_experts=256, num_layers=63)
    physical_to_logical = pclb_initial_physical_to_logical_map(256, 16)

    assert topology.experts_per_rank == 32
    assert topology.slots_per_rank == 34
    assert topology.num_physical == len(physical_to_logical) == 272
    assert topology.num_replica_slots == 16
    home_slots = topology.home_slot_map()
    assert [physical_to_logical[slot] for slot in home_slots] == list(range(256))
    home_experts = topology.home_expert_per_slot()
    assert [home_experts[slot] for slot in home_slots] == list(range(256))
    assert home_experts.count(-1) == 16
    replica_slots = [r * 34 + 32 + k for r in range(8) for k in range(2)]
    assert all(home_experts[slot] == -1 for slot in replica_slots)
    assert topology.initial_replica_residents() == [
        physical_to_logical[slot] for slot in replica_slots
    ]


def _kernel_board_offsets(num_layers: int, num_experts: int) -> tuple:
    """Board offsets as the planner and data-parallel router kernels compute
    them."""
    nle = num_layers * num_experts
    done = 16 + 4 * nle
    directory = (done + num_layers + 1) & ~1
    dp_hist = (directory + 2 * num_layers * 2 * 2 + 3) & ~3
    dp_epoch = dp_hist + 2 * nle
    return directory, dp_hist, dp_epoch


@pytest.mark.parametrize(("num_layers", "num_experts"), [(63, 256), (40, 384)])
def test_board_layout_matches_kernel_offsets(num_layers, num_experts):
    """The planner and the data-parallel router compute these offsets on the
    device, so the board the runtime allocates must agree with them."""
    layout = board_layout(num_layers, num_experts)
    directory, dp_hist, dp_epoch = _kernel_board_offsets(num_layers, num_experts)

    assert layout.dir_offset == directory
    assert layout.dp_hist_offset == dp_hist
    assert layout.dp_epoch_offset == dp_epoch
    assert layout.num_words == dp_epoch + num_layers
    assert layout.reserved_offset == 16
    assert layout.reserved_words == 4 * num_layers * num_experts
    # The directory is read as int64 words and the histograms as int4 vectors.
    assert layout.dir_offset % 2 == 0
    assert layout.dp_hist_offset % 4 == 0


def test_board_layout_known_values():
    layout = board_layout(63, 256)
    assert (
        layout.dir_offset,
        layout.dp_hist_offset,
        layout.dp_epoch_offset,
        layout.num_words,
    ) == (64592, 65096, 97352, 97415)


@pytest.mark.parametrize("num_experts", [256, 384])
def test_router_workspace_holds_every_region(num_experts):
    """Exact split, histogram scratch, barrier, 32 per-CTA histograms and 32
    per-CTA replica quotas."""
    ep_size = 8
    regions = [num_experts, num_experts, 4, 32 * num_experts, 32 * 2 * ep_size]
    assert router_workspace_numel(num_experts, ep_size) == sum(regions)


def test_resolve_pclb_settings_tensor_parallel_defaults():
    settings = resolve_pclb_settings(
        PCLBConfig(), ep_size=8, ep_rank=3, data_parallel_size=1, num_layers=63
    )

    assert settings.mode == "tp"
    assert settings.ep_rank == 3
    assert settings.active_layers == 63
    assert settings.swap_cost == 320
    assert settings.swap_cost_floor == 128
    assert settings.forecast_decay == 0.88
    assert settings.min_move_tokens == 128
    assert settings.planner_block_m == settings.router_block_m == 128
    assert settings.planner_mtile and settings.router_mtile
    assert settings.planner_whole_expert
    assert settings.prefill_min_tokens == 2048
    assert settings.dp_timeout_us == 200_000


def test_resolve_pclb_settings_data_parallel_defaults():
    settings = resolve_pclb_settings(
        PCLBConfig(), ep_size=8, ep_rank=0, data_parallel_size=8, num_layers=40
    )

    assert settings.mode == "dp"
    assert settings.active_layers == 40
    assert settings.swap_cost == 256
    assert settings.forecast_decay == 0.80
    assert settings.planner_block_m == settings.router_block_m == 16
    assert not settings.planner_mtile and not settings.router_mtile
    assert not settings.planner_whole_expert
    assert settings.prefill_min_tokens == 256


def test_resolve_pclb_settings_uses_explicit_values():
    """The DeepSeek-V4.1 recipe overrides."""
    pclb = PCLBConfig(
        min_move_tokens=32, swap_cost=48, swap_cost_floor=24, max_balanced_layers=20
    )
    settings = resolve_pclb_settings(
        pclb, ep_size=8, ep_rank=5, data_parallel_size=8, num_layers=40
    )

    assert settings.active_layers == 20
    assert settings.min_move_tokens == 32
    assert settings.swap_cost == 48
    assert settings.swap_cost_floor == 24
    assert settings.forecast_decay == 0.80


@pytest.mark.parametrize(
    ("ep_size", "num_layers", "match"),
    [
        (4, 63, "built for 8 EP ranks"),
        (16, 63, "built for 8 EP ranks"),
        (8, 129, "at most 128 MoE layers"),
    ],
)
def test_resolve_pclb_settings_rejects_unsupported(ep_size, num_layers, match):
    with pytest.raises(ValueError, match=match):
        resolve_pclb_settings(
            PCLBConfig(),
            ep_size=ep_size,
            ep_rank=0,
            data_parallel_size=1,
            num_layers=num_layers,
        )


def _logical_expert_of_slots(num_experts: int, num_redundant_experts: int) -> dict:
    mapping = RoutedExperts.make_expert_params_mapping(
        torch.nn.Module(),
        ckpt_gate_proj_name="gate_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="up_proj",
        num_experts=num_experts,
        num_redundant_experts=num_redundant_experts,
    )
    return {
        physical: int(weight_name.split(".")[1])
        for _, weight_name, physical, _ in mapping
    }


def test_expert_params_mapping_loads_the_pclb_layout():
    """Weight loading fills replica slot k of rank r with expert r*EH+k under
    PCLB, and with the periodic layout otherwise. The mapping reads only the
    EPLB mode of the current config."""
    vllm_config = VllmConfig()
    vllm_config.parallel_config.eplb_config = EPLBConfig(mode="pclb")
    with set_current_vllm_config(vllm_config):
        pclb = _logical_expert_of_slots(256, 16)
    periodic = _logical_expert_of_slots(256, 16)

    for rank in range(8):
        for k in range(32):
            assert pclb[rank * 34 + k] == rank * 32 + k
        for k in range(2):
            assert pclb[rank * 34 + 32 + k] == rank * 32 + k
    assert [periodic[slot] for slot in range(256, 272)] == list(range(16))
