# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Predict-and-correct EPLB (``eplb_config.mode="pclb"``) on eight SM100 GPUs.

Covers what the single-GPU kernel tests cannot: moving expert weights into
symmetric memory and pulling replicas from peer ranks, the routers agreeing
across real ranks, end-to-end generation with tensor- and data-parallel EP
against PCLB that never places a replica (which routes like static EP on the
same weights), and the EPLB registration of Inkling and Hy-4.
"""

import asyncio
from typing import Any

import pytest
import torch

from tests.kernels.moe import pclb_reference as ref
from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_marks
from vllm import SamplingParams
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    get_tp_group,
)
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

from .eplb_utils import distributed_run, set_env_vars_and_device

NUM_GPUS = 8
NUM_EXPERTS = 256
EXPERTS_PER_RANK = NUM_EXPERTS // NUM_GPUS
SLOTS_PER_RANK = EXPERTS_PER_RANK + 2

pytestmark = [
    *multi_gpu_marks(num_gpus=NUM_GPUS),
    pytest.mark.skipif(
        not current_platform.is_device_capability_family(100),
        reason="PCLB needs SM100-family GPUs.",
    ),
]


@pytest.fixture(scope="module", autouse=True)
def require_pclb_ops():
    from vllm.distributed.eplb.pclb import ops

    if not ops.pclb_ops_available():
        pytest.skip("This build has no PCLB kernels.")


def _init_ep_group(env: dict[str, str], world_size: int):
    """Initialize this worker with its TP group as the EP group."""
    set_env_vars_and_device(env)
    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size
    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
        )
    group = get_tp_group()
    device = torch.device("cuda", torch.accelerator.current_device_index())
    return group, device


# Expert slot shapes of the fake MoE layers; the second slot is 60 bytes, so
# the pull also takes its unaligned byte path.
SLOT_SHAPES = ((64, 32), (3, 5))
NUM_LAYERS = 2


def _expert_rows(
    layer: int, experts: list[int], tensor: int, device: torch.device
) -> torch.Tensor:
    """int32 rows of ``tensor`` for ``experts``, unique per layer and expert."""
    shape = SLOT_SHAPES[tensor]
    numel = shape[0] * shape[1]
    rows = [
        ((layer * 1024 + expert) * 4 + tensor) * numel + torch.arange(numel)
        for expert in experts
    ]
    return torch.stack(rows).view(len(experts), *shape).to(device, torch.int32)


def _slot_experts(rank: int, replicas: list[int]) -> list[int]:
    homes = list(range(rank * EXPERTS_PER_RANK, (rank + 1) * EXPERTS_PER_RANK))
    return homes + replicas


class _FakeMoELayer(torch.nn.Module):
    """Expert tensors of one MoE layer in the initial PCLB layout, plus a
    cached view of the home slots that must move along."""

    def __init__(self, layer: int, rank: int, device: torch.device) -> None:
        super().__init__()
        first = rank * EXPERTS_PER_RANK
        experts = _slot_experts(rank, [first, first + 1])
        self.w13 = torch.nn.Parameter(
            _expert_rows(layer, experts, 0, device), requires_grad=False
        )
        self.w2 = torch.nn.Parameter(
            _expert_rows(layer, experts, 1, device), requires_grad=False
        )
        self.w13_homes = self.w13[:EXPERTS_PER_RANK]


def _migrate_and_pull(env: dict[str, str], world_size: int) -> None:
    from torch.multiprocessing.reductions import StorageWeakRef

    from vllm.distributed.eplb.pclb import ops
    from vllm.distributed.eplb.pclb.peer_memory import (
        collect_storage_aliases,
        migrate_expert_weights,
    )

    group, device = _init_ep_group(env, world_size)
    rank = group.rank_in_group
    model = torch.nn.ModuleList(
        _FakeMoELayer(layer, rank, device) for layer in range(NUM_LAYERS)
    )
    weights = [[layer.w13, layer.w2] for layer in model]
    old_storages = [StorageWeakRef(w.untyped_storage()) for ws in weights for w in ws]
    aliases = collect_storage_aliases(weights, [model])

    peer_weights = migrate_expert_weights(
        weights,
        aliases,
        routed_slots=SLOTS_PER_RANK,
        experts_per_rank=EXPERTS_PER_RANK,
        group=group,
        device=device,
    )

    # The tensors keep their values and objects; their old storage is freed.
    assert all(storage.expired() for storage in old_storages)
    for layer_id, layer in enumerate(model):
        assert layer.w13_homes.data_ptr() == layer.w13.data_ptr()
        first = rank * EXPERTS_PER_RANK
        experts = _slot_experts(rank, [first, first + 1])
        assert torch.equal(layer.w13, _expert_rows(layer_id, experts, 0, device))
        assert torch.equal(layer.w2, _expert_rows(layer_id, experts, 1, device))

    # Every rank plans the same moves from the same counts, which make rank
    # 0's experts hot, and pulls its new replicas from their owners.
    hist = torch.full((NUM_EXPERTS,), 8, dtype=torch.int64)
    hist[:EXPERTS_PER_RANK] = 4096
    cnt = ref.home_count_rows(hist.expand(NUM_LAYERS, -1), NUM_GPUS).to(device)
    cur_all = ref.initial_cur_all(NUM_EXPERTS, NUM_GPUS).repeat(NUM_LAYERS, 1)
    cur_all = cur_all.to(device)
    own_cur = cur_all[:, 2 * rank : 2 * rank + 2].clone()
    ops.plan_and_pull(
        cnt,
        torch.zeros(NUM_LAYERS, NUM_EXPERTS, device=device),
        own_cur,
        cur_all,
        torch.zeros(NUM_LAYERS, 8, dtype=torch.int32, device=device),
        torch.zeros(8, dtype=torch.int32, device=device),
        torch.zeros(NUM_LAYERS, dtype=torch.int32, device=device),
        None,
        peer_weights.mirror_ptrs,
        peer_weights.dst_ptrs,
        peer_weights.slot_nbytes,
        rank,
        NUM_LAYERS,
        1,
        16,
        False,
        False,
        32,
        0,
        0,
        0.0,
    )
    torch.accelerator.synchronize()

    for layer_id, layer in enumerate(model):
        experts = _slot_experts(rank, own_cur[layer_id].tolist())
        assert torch.equal(layer.w13, _expert_rows(layer_id, experts, 0, device))
        assert torch.equal(layer.w2, _expert_rows(layer_id, experts, 1, device))
    residents: list[Any] = [None] * world_size
    torch.distributed.all_gather_object(
        residents, cur_all.tolist(), group=group.cpu_group
    )
    assert all(row == residents[0] for row in residents)
    eh = EXPERTS_PER_RANK
    moved = [
        (layer, q)
        for layer, row in enumerate(residents[0])
        for q, expert in enumerate(row)
        if expert // eh != q // 2
    ]
    assert moved, "the planner moved no replica"


def test_pclb_moves_weights_to_symmetric_memory_and_pulls_from_peers():
    distributed_run(_migrate_and_pull, NUM_GPUS)


def _rank_ids(rank: int) -> torch.Tensor:
    """Skewed top-8 expert ids of ``rank``'s tokens; rank 2 has none."""
    generator = torch.Generator().manual_seed(rank)
    num_tokens = 0 if rank == 2 else 300 * (rank + 1)
    if num_tokens == 0:
        return torch.empty(0, 8, dtype=torch.int32)
    order = torch.randperm(NUM_EXPERTS, generator=generator).double()
    weights = ((order + 1.0) ** -1.1).expand(num_tokens, -1)
    return torch.multinomial(weights, 8, generator=generator).to(torch.int32)


def _hot_replicas(hist: torch.Tensor) -> list[int]:
    """Replica residents copying the hottest experts to the coldest ranks."""
    eh = EXPERTS_PER_RANK
    loads = hist.view(NUM_GPUS, eh).sum(1)
    hot = torch.argsort(hist, descending=True, stable=True).tolist()
    row = ref.initial_cur_all(NUM_EXPERTS, NUM_GPUS).tolist()
    used: set[int] = set()
    for rank in torch.argsort(loads).tolist():
        for k in range(2):
            expert = next(e for e in hot if e // eh != rank and e not in used)
            used.add(expert)
            row[2 * rank + k] = expert
    return row


def _routers_agree_across_ranks(env: dict[str, str], world_size: int) -> None:
    from vllm.distributed.eplb.pclb import ops
    from vllm.distributed.eplb.pclb.layout import (
        board_layout,
        router_workspace_numel,
    )
    from vllm.distributed.eplb.pclb.peer_memory import SymmetricBoard

    group, device = _init_ep_group(env, world_size)
    rank = group.rank_in_group
    topo = ref.Topology(NUM_GPUS, NUM_EXPERTS)
    workspace = torch.zeros(
        router_workspace_numel(NUM_EXPERTS, NUM_GPUS), dtype=torch.int32, device=device
    )

    # Data-parallel EP: every rank routes its own tokens by the histograms all
    # ranks publish on their symmetric boards.
    num_layers, layer, epoch = 2, 1, 1
    layout = board_layout(num_layers, NUM_EXPERTS)
    board = SymmetricBoard(layout.num_words, device, group)
    all_ids = [_rank_ids(r) for r in range(world_size)]
    hists = torch.stack([ref.expert_histogram(ids, NUM_EXPERTS) for ids in all_ids])
    residents = _hot_replicas(hists.sum(0))
    entries = torch.tensor(
        [ref.dir_entry(epoch, expert) for expert in residents], dtype=torch.int64
    ).view(NUM_GPUS, 2)
    directory = ref.board_directory(board.local, layout.dir_offset, num_layers)
    directory[epoch & 1, layer] = entries[rank]
    torch.accelerator.synchronize()
    group.barrier()

    ids = all_ids[rank].to(device)
    cnt = torch.zeros(topo.num_physical, dtype=torch.int32, device=device)
    split = torch.zeros_like(cnt)
    ops.route_dp(
        ids,
        board.ptrs_tensor,
        split,
        cnt,
        workspace,
        rank,
        layer,
        num_layers,
        epoch,
        epoch,
        16,
        32,
        200_000,
    )
    expected = ref.route_dp(
        all_ids[rank],
        hists,
        entries,
        torch.zeros(topo.num_physical, dtype=torch.int32),
        rank=rank,
        dir_epoch=epoch,
        block_m=16,
        min_quota=32,
    )
    assert expected.split is not None
    assert torch.equal(ids.cpu(), expected.ids)
    assert torch.equal(cnt.cpu(), expected.cnt_row)
    flat_in = all_ids[rank].reshape(-1).to(torch.int64)
    homes = topo.home_slots()[flat_in]
    to_replica = ids.cpu().reshape(-1).to(torch.int64) != homes
    moved = torch.bincount(flat_in[to_replica], minlength=NUM_EXPERTS).to(device)
    torch.distributed.all_reduce(moved, group=group.device_group)
    assert torch.equal(moved.cpu(), expected.split.global_moves)
    assert expected.split.global_moves.any()

    # Tensor-parallel EP: every rank routes the same tokens identically.
    tp_ids = torch.cat(all_ids).to(device)
    cur_all = torch.tensor(residents, dtype=torch.int32, device=device)
    cnt.zero_()
    ops.route_tp(tp_ids, cur_all, cnt, workspace, 128, True)
    routed: list[Any] = [None] * world_size
    torch.distributed.all_gather_object(
        routed, tp_ids.cpu().tolist(), group=group.cpu_group
    )
    assert all(r == routed[0] for r in routed)
    assert torch.equal(cnt.cpu(), ref.home_count_rows(hists.sum(0), NUM_GPUS))


def test_pclb_routers_agree_across_ranks():
    distributed_run(_routers_agree_across_ranks, NUM_GPUS)


MODEL = "Qwen/Qwen3-30B-A3B"
# Two layers with 256 routed experts and top-8 routing, a topology the PCLB
# kernels are built for.
SMALL_MOE_CONFIG = {
    "num_hidden_layers": 2,
    "hidden_size": 512,
    "intermediate_size": 1024,
    "moe_intermediate_size": 256,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "num_experts": NUM_EXPERTS,
    "num_experts_per_tok": 8,
}
# Dummy weights are drawn from +-1e-3, which leaves the routed experts almost
# no influence on the logits; scaled to +-1 they dominate them.
WEIGHT_SCALE = 1000.0
NEVER_SWAP = 2**31 - 1
EPLB_CONFIGS = {
    # Never keeps a swap, so the replicas stay idle copies of each rank's own
    # experts and every token goes home, as with static EP.
    "static": {
        "mode": "pclb",
        "pclb": {"swap_cost": NEVER_SWAP, "swap_cost_floor": NEVER_SWAP},
    },
    # Keeps every swap that lowers the peak load, so replicas move and take
    # tokens from the first prefill step on.
    "pclb": {
        "mode": "pclb",
        "pclb": {"min_move_tokens": 1, "swap_cost": 0, "swap_cost_floor": 0},
    },
}
MAX_TOKENS = 16
NUM_LOGPROBS = 5


def _engine_kwargs(eplb_config: dict[str, Any]) -> dict[str, Any]:
    return dict(
        load_format="dummy",
        hf_overrides=SMALL_MOE_CONFIG,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=eplb_config,
        moe_backend="triton",
        max_model_len=2048,
        enable_prefix_caching=False,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        seed=0,
    )


def _prompt_token_ids(num_prompts: int, num_tokens: int, seed: int) -> list:
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(1000, 50000, (num_prompts, num_tokens), generator=generator)
    return ids.tolist()


def _scale_weights(worker) -> None:
    torch.accelerator.synchronize()
    with torch.no_grad():
        for param in worker.model_runner.model.parameters():
            if param.is_floating_point():
                param.mul_(WEIGHT_SCALE)
    torch.accelerator.synchronize()


def _pclb_state(worker) -> tuple[list[int], list[list[int]]]:
    """Planner counters and replica residents of this rank."""
    [model_state] = worker.model_runner.eplb.state.model_states.values()
    pclb = model_state.pclb
    torch.accelerator.synchronize()
    return pclb.stats.tolist(), pclb.cur_all.tolist()


def _remote_replicas(cur_all: list[list[int]]) -> list[tuple[int, int, int]]:
    """(layer, replica, expert) of every replica holding a remote expert."""
    eh = EXPERTS_PER_RANK
    return [
        (layer, q, expert)
        for layer, row in enumerate(cur_all)
        for q, expert in enumerate(row)
        if 0 <= expert < NUM_EXPERTS and expert // eh != q // 2
    ]


def test_pclb_tensor_parallel_matches_static_routing(vllm_runner, enable_pickle):
    """Steps of 2048 prefill tokens are balanced; the replicas must compute
    exactly what the home experts compute."""
    prompts = _prompt_token_ids(num_prompts=8, num_tokens=600, seed=0)
    outputs: dict[str, Any] = {}
    states: dict[str, Any] = {}
    for name, eplb_config in EPLB_CONFIGS.items():
        with vllm_runner(
            MODEL,
            tensor_parallel_size=NUM_GPUS,
            enable_chunked_prefill=True,
            max_num_batched_tokens=2048,
            max_num_seqs=16,
            **_engine_kwargs(eplb_config),
        ) as runner:
            runner.collective_rpc(_scale_weights)
            outputs[name] = runner.generate_greedy_logprobs(
                prompts, MAX_TOKENS, NUM_LOGPROBS
            )
            states[name] = runner.collective_rpc(_pclb_state)

    check_logprobs_close(
        outputs_0_lst=outputs["static"],
        outputs_1_lst=outputs["pclb"],
        name_0="static",
        name_1="pclb",
    )
    for name, per_rank in states.items():
        # The ranks plan from identical counts, so they place the same replicas.
        assert all(cur_all == per_rank[0][1] for _, cur_all in per_rank), name
        assert all(stats[0] == per_rank[0][0][0] for stats, _ in per_rank), name
    assert not _remote_replicas(states["static"][0][1])
    assert _remote_replicas(states["pclb"][0][1])
    assert sum(stats[2] for stats, _ in states["pclb"]) > 0


async def _generate(
    engine: AsyncLLM, request_id: str, prompt_token_ids: list[int], rank: int
) -> tuple[list[int], str, Any]:
    params = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        logprobs=NUM_LOGPROBS,
        ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    final = None
    async for output in engine.generate(
        request_id=request_id,
        prompt={"prompt_token_ids": prompt_token_ids},
        sampling_params=params,
        data_parallel_rank=rank,
    ):
        final = output
    assert final is not None
    completion = final.outputs[0]
    return list(completion.token_ids), completion.text, completion.logprobs


@pytest.mark.asyncio
async def test_pclb_data_parallel_matches_static_routing(enable_pickle):
    """Each rank prefills four 200-token prompts in steps above the 256-token
    threshold; decode steps then route by the snapped split of the last
    prefill step. Both must compute what the home experts compute."""
    prompts = _prompt_token_ids(num_prompts=4 * NUM_GPUS, num_tokens=200, seed=1)
    outputs: dict[str, Any] = {}
    states: dict[str, Any] = {}
    for name, eplb_config in EPLB_CONFIGS.items():
        engine_args = AsyncEngineArgs(
            model=MODEL,
            data_parallel_size=NUM_GPUS,
            all2all_backend="allgather_reducescatter",
            max_num_batched_tokens=512,
            **_engine_kwargs(eplb_config),
        )
        engine = AsyncLLM.from_engine_args(engine_args)
        try:
            await engine.collective_rpc(_scale_weights)
            outputs[name] = await asyncio.gather(
                *(
                    _generate(engine, f"{name}-{i}", prompt, i % NUM_GPUS)
                    for i, prompt in enumerate(prompts)
                )
            )
            states[name] = await engine.collective_rpc(_pclb_state)
        finally:
            engine.shutdown()

    check_logprobs_close(
        outputs_0_lst=outputs["static"],
        outputs_1_lst=outputs["pclb"],
        name_0="static",
        name_1="pclb",
    )
    assert not _remote_replicas(states["static"][0][1])
    assert _remote_replicas(states["pclb"][0][1])


def _small_hy4_config(config):
    config.update(
        {
            "hidden_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 64,
            "q_lora_rank": 128,
            "intermediate_size": 512,
            "moe_intermediate_size": 256,
            "n_routed_experts": NUM_EXPERTS,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "index_n_heads": 32,
            "index_topk": 2048,
            "layer_types": ["deepseek_sparse_attention"] * 2,
            "indexer_types": ["full", "shared"],
            "num_nextn_predict_layers": 0,
        }
    )
    return config


def _small_inkling_config(config):
    text_config = getattr(config, "text_config", config)
    text_config.update(
        {
            "num_hidden_layers": 4,
            "dense_mlp_idx": 1,
            "local_layer_ids": [0, 1, 2],
            "hidden_size": 1024,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "swa_num_attention_heads": 8,
            "swa_num_key_value_heads": 8,
            "swa_head_dim": 128,
            "intermediate_size": 256,
            "dense_intermediate_size": 1024,
            "n_routed_experts": NUM_EXPERTS,
            "num_experts_per_tok": 6,
        }
    )
    return config


def _eplb_registration(model) -> tuple[int, int, int, int, bool] | None:
    from vllm.model_executor.models.interfaces import get_mixture_of_experts_model

    moe_model = get_mixture_of_experts_model(model)
    if moe_model is None:
        return None
    return (
        moe_model.num_moe_layers,
        moe_model.num_logical_experts,
        moe_model.num_redundant_experts,
        moe_model.num_local_physical_experts,
        len(moe_model.moe_layers) == moe_model.num_moe_layers
        and all(layer.eplb_state is not None for layer in moe_model.moe_layers),
    )


@pytest.mark.parametrize(
    ("model", "hf_overrides", "extra_kwargs"),
    [
        pytest.param(
            "thinkingmachines/Inkling-NVFP4",
            _small_inkling_config,
            {"language_model_only": True},
            id="inkling",
        ),
        pytest.param("tencent/Hy4-preview", _small_hy4_config, {}, id="hy4"),
    ],
)
def test_models_register_with_eplb(
    vllm_runner, enable_pickle, model, hf_overrides, extra_kwargs
):
    """Inkling and Hy-4 expose their MoE layers to EPLB, including the two
    redundant experts per EP rank that PCLB re-places."""
    with vllm_runner(
        model,
        trust_remote_code=True,
        skip_tokenizer_init=True,
        load_format="dummy",
        hf_overrides=hf_overrides,
        tensor_parallel_size=NUM_GPUS,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config={
            "num_redundant_experts": 2 * NUM_GPUS,
            "use_async": False,
            "communicator": "torch_nccl",
        },
        max_model_len=1024,
        enforce_eager=True,
        **extra_kwargs,
    ) as runner:
        registrations = runner.apply_model(_eplb_registration)

    assert all(registration == registrations[0] for registration in registrations)
    num_moe_layers, *experts = registrations[0]
    assert num_moe_layers > 0
    assert experts == [NUM_EXPERTS, 2 * NUM_GPUS, SLOTS_PER_RANK, True]
