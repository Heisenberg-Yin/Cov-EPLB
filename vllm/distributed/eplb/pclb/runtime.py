# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step protocol of predict-and-correct EPLB (``EPLBConfig.mode="pclb"``).

On a prefill step, the router of each balanced MoE layer splits every
expert's tokens between its home slot and its replicas and adds the layer's
expert histogram to ``cnt``. After the last MoE layer, ``plan_and_pull`` runs on
a copy stream: it folds the histograms into per-layer forecasts, re-places the
replicas for the next step and pulls the new replicas' weights from their
owners over NVLink, overlapping the rest of the step. The first balanced layer
of the next prefill step waits for it, and so does a decode step at its start.
Decode steps route home with tensor-parallel EP, and by the last prefill
step's split with data-parallel EP.

With ``VLLM_NVTX_SCOPES_FOR_PROFILING=1``, the host work of ``begin_step``,
every layer's routing and the end-of-step launch is wrapped in the NVTX ranges
``pclb.begin_step``, ``pclb.route[<layer>]`` and ``pclb.plan_and_pull``.
"""

import time
from typing import TYPE_CHECKING, Any

import torch
import torch.cuda.nvtx as nvtx

import vllm.envs as envs
from vllm.config import CUDAGraphMode
from vllm.distributed.eplb.pclb import ops
from vllm.distributed.eplb.pclb.layout import (
    EPOCH_MASK,
    PCLB_REPLICA_SLOTS_PER_RANK,
    PclbTopology,
    board_layout,
    router_workspace_numel,
)
from vllm.distributed.eplb.pclb.peer_memory import (
    SymmetricBoard,
    collect_storage_aliases,
    migrate_expert_weights,
    slot_bytes_view,
)
from vllm.distributed.eplb.pclb.settings import resolve_pclb_settings
from vllm.distributed.parallel_state import get_ep_group
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ParallelConfig
    from vllm.model_executor.models.interfaces import MixtureOfExperts

logger = init_logger(__name__)

_INT32 = torch.int32
_INT64 = torch.int64
# A split entry is ``(threshold << 10) | replica_slot``; a threshold of
# ``1 << 17`` moves every token of the expert to the replica.
_SPLIT_ALT_BITS = 10
_SPLIT_ALL_TO_REPLICA = (1 << 17) << _SPLIT_ALT_BITS
_SPLIT_SNAP_THRESHOLD = 1 << 16


def _layer_name(layer: object) -> str:
    return str(
        getattr(layer, "layer_name", None)
        or getattr(layer, "prefix", None)
        or type(layer).__name__
    )


def _check_layers(layers: list[Any]) -> int:
    """Check that PCLB can drive every MoE layer and return their top-k."""
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        DeepGemmMegaMoEExperts,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    top_ks: set[int] = set()
    for layer in layers:
        if isinstance(layer, DeepGemmMegaMoEExperts):
            top_ks.add(layer.top_k)
            continue
        name = _layer_name(layer)
        if not isinstance(layer, MoERunner):
            raise ValueError(
                f"eplb_config.mode='pclb' does not support the MoE layer {name} "
                f"({type(layer).__name__}); use eplb_config.mode='periodic'."
            )
        if layer.is_monolithic:
            raise ValueError(
                f"eplb_config.mode='pclb' needs a modular MoE kernel, but {name} "
                "uses a monolithic one; select another MoE backend."
            )
        if layer.eplb_state is None:
            raise ValueError(
                f"The MoE layer {name} is not set up for EPLB; the model must "
                "create it with enable_eplb."
            )
        if layer.do_naive_dispatch_combine or layer.moe_config.is_sequence_parallel:
            raise ValueError(
                "eplb_config.mode='pclb' needs every EP rank to route its own "
                f"tokens, but {name} routes gathered or sequence-parallel "
                "tokens; select an all2all backend that the MoE kernel "
                "dispatches itself, without sequence-parallel MoE."
            )
        top_ks.add(layer.moe_config.experts_per_token)
    if len(top_ks) != 1:
        raise ValueError(
            f"PCLB needs one top-k for all MoE layers, got {sorted(top_ks)}."
        )
    return top_ks.pop()


def _check_topology(
    model: "MixtureOfExperts", topology: PclbTopology, top_k: int, tp: bool
) -> None:
    num_experts = topology.num_experts
    if num_experts % 32:
        raise ValueError(
            f"PCLB needs a multiple of 32 routed experts, got {num_experts}; use "
            "eplb_config.mode='periodic'."
        )
    if top_k % 2:
        raise ValueError(
            f"PCLB needs an even top-k, got {top_k}; use eplb_config.mode='periodic'."
        )
    if model.num_local_physical_experts != topology.slots_per_rank:
        raise ValueError(
            f"PCLB needs {PCLB_REPLICA_SLOTS_PER_RANK} redundant experts per EP rank "
            f"(eplb_config.num_redundant_experts="
            f"{PCLB_REPLICA_SLOTS_PER_RANK * topology.ep_size}), but the model has "
            f"{model.num_local_physical_experts} expert slots per rank for "
            f"{topology.experts_per_rank} routed experts."
        )
    if not ops.pclb_ops_available():
        raise RuntimeError(
            "This build of vLLM has no PCLB kernels; they are built with CUDA "
            "12.9 or newer for SM100-family GPUs. Use a build with them or "
            "eplb_config.mode='periodic'."
        )
    if not ops.pclb_supported(topology.ep_size, num_experts):
        raise ValueError(
            f"The PCLB kernels are not built for {topology.ep_size} EP ranks "
            f"with {num_experts} routed experts; use eplb_config.mode='periodic'."
        )
    if tp and num_experts != 256:
        raise ValueError(
            "The tensor-parallel PCLB router is built for 256 routed experts "
            f"only, got {num_experts}; use data-parallel EP or "
            "eplb_config.mode='periodic'."
        )


def _check_slot_sizes(
    layers: list[Any], weights: list[list[torch.Tensor]], slots_per_rank: int
) -> None:
    expected: list[int] | None = None
    for layer, layer_weights in zip(layers, weights):
        sizes = [slot_bytes_view(w[:slots_per_rank]).shape[1] for w in layer_weights]
        if expected is None:
            expected = sizes
        elif sizes != expected:
            raise ValueError(
                "PCLB needs the same expert weight layout in every balanced MoE "
                f"layer, but the expert slots of {_layer_name(layer)} take "
                f"{sizes} bytes and those of {_layer_name(layers[0])} "
                f"{expected}; leave MoE layers with other weight formats out of "
                "EPLB."
            )


class PclbRuntime:
    """Predict-and-correct expert load balancing of one MoE model.

    ``EplbState.add_model`` builds it before registering the EPLB state,
    because it moves the expert weights into symmetric memory. Afterwards the
    MoE layers call it through their ``EplbLayerState.pclb`` handles, and
    ``EplbState.prepare_forward`` calls ``begin_step`` before every forward
    pass. Nothing on the per-layer path synchronizes with the device or reads
    device memory.
    """

    def __init__(
        self,
        model: "MixtureOfExperts",
        parallel_config: "ParallelConfig",
        device: torch.device,
    ) -> None:
        """Set up PCLB for ``model``; a collective over the EP group.

        Args:
            model: The MoE model, before ``set_eplb_state``.
            parallel_config: Parallel configuration with ``eplb_config``.
            device: This rank's device.

        Raises:
            ValueError: If the model, its layers or the topology are not
                supported.
            RuntimeError: If the PCLB kernels are not built.

        """
        assert isinstance(model, torch.nn.Module)
        start_time = time.perf_counter()
        ep_group = get_ep_group()
        layers = list(model.moe_layers)
        settings = resolve_pclb_settings(
            parallel_config.eplb_config.pclb,
            ep_size=ep_group.world_size,
            ep_rank=ep_group.rank_in_group,
            data_parallel_size=parallel_config.data_parallel_size,
            num_layers=len(layers),
        )
        top_k = _check_layers(layers)
        topology = PclbTopology(
            ep_size=settings.ep_size,
            num_experts=model.num_logical_experts,
            num_layers=len(layers),
        )
        _check_topology(model, topology, top_k, tp=settings.mode == "tp")

        self.settings = settings
        self.topology = topology
        self.board_layout = board_layout(topology.num_layers, topology.num_experts)
        self.device = device

        weights = [list(layer.get_expert_weights()) for layer in layers]
        _check_slot_sizes(layers, weights, topology.slots_per_rank)
        self.peer_weights = migrate_expert_weights(
            weights,
            collect_storage_aliases(weights, [model]),
            routed_slots=topology.slots_per_rank,
            experts_per_rank=topology.experts_per_rank,
            group=ep_group,
            device=device,
        )
        del weights
        self.board = SymmetricBoard(self.board_layout.num_words, device, ep_group)
        self._init_state()

        self.copy_stream = torch.cuda.Stream(device=device, priority=0)
        self.main_stream = torch.cuda.current_stream(device)
        self._post_event = torch.cuda.Event()
        self._plan_done = torch.cuda.Event()
        self._plan_done.record(self.copy_stream)

        moe_ops = torch.ops._moe_C
        self._route_home = moe_ops.pclb_route_home.default
        self._route_split = moe_ops.pclb_route_split.default
        self._route_tp = moe_ops.pclb_route_tp.default
        self._route_dp = moe_ops.pclb_route_dp.default
        self._plan_and_pull = moe_ops.pclb_plan_and_pull.default

        num_layers = topology.num_layers
        self._tp = settings.mode == "tp"
        self._rank = settings.ep_rank
        self._ep_size = settings.ep_size
        self._num_layers = num_layers
        self._last_layer = num_layers - 1
        self._active_layers = settings.active_layers
        self._prefill_min_tokens = settings.prefill_min_tokens
        self._router_block_m = settings.router_block_m
        self._router_mtile = settings.router_mtile
        self._min_move_tokens = settings.min_move_tokens
        self._dp_timeout_us = settings.dp_timeout_us
        self._board_ptrs = self.board.ptrs_tensor

        self.board_epoch = 0
        self.dir_epoch = 0
        self.n_prefill = 0
        self.n_decode = 0
        self._step_active = False
        self._prev_was_prefill = False
        self._plan_pending = False
        # The first prefill step checks that the layers run in the order of
        # ``model.moe_layers``; afterwards only the last layer's
        # ``after_experts`` does any work.
        self._check_order = True
        self._next_layer = 0
        self._after_experts_from = 0

        self._nvtx = envs.VLLM_NVTX_SCOPES_FOR_PROFILING
        self._nvtx_route_names: list[str] = []
        if self._nvtx:
            self._nvtx_route_names = [f"pclb.route[{i}]" for i in range(num_layers)]

        eplb_config = parallel_config.eplb_config
        self._log_interval = eplb_config.log_balancedness_interval
        self._log_calls = 0
        self._stats_host: torch.Tensor | None = None
        self._stats_event: torch.cuda.Event | None = None
        self._stats_pending = False
        self._stats_steps = (0, 0)
        if eplb_config.log_balancedness and self._rank == 0:
            self._stats_host = torch.zeros(8, dtype=_INT32, pin_memory=True)
            self._stats_event = torch.cuda.Event()

        torch.accelerator.synchronize(device)
        ep_group.barrier()
        if self._rank == 0:
            logger.info(
                "PCLB enabled: mode=%s R=%d E=%d LP=%d NL=%d active=%d top_k=%d, "
                "set up in %.2f s.",
                settings.mode,
                topology.ep_size,
                topology.num_experts,
                topology.slots_per_rank,
                num_layers,
                settings.active_layers,
                top_k,
                time.perf_counter() - start_time,
            )

    def _init_state(self) -> None:
        """Allocate the device state and the per-layer row views."""
        topology = self.topology
        device = self.device
        num_layers = topology.num_layers
        num_experts = topology.num_experts
        num_physical = topology.num_physical
        rank = self.settings.ep_rank
        residents = topology.initial_replica_residents()
        first = PCLB_REPLICA_SLOTS_PER_RANK * rank
        own_residents = residents[first : first + PCLB_REPLICA_SLOTS_PER_RANK]
        self.cnt = torch.zeros((num_layers, num_physical), dtype=_INT32, device=device)
        self.ema = torch.zeros(
            (num_layers, num_experts), dtype=torch.float32, device=device
        )
        self.cur_all = torch.tensor(
            [residents] * num_layers, dtype=_INT32, device=device
        )
        self.own_cur = torch.tensor(
            [own_residents] * num_layers, dtype=_INT32, device=device
        )
        self.plan = torch.zeros((num_layers, 8), dtype=_INT32, device=device)
        self.stats = torch.zeros(8, dtype=_INT32, device=device)
        self.scratch = torch.zeros(num_layers, dtype=_INT32, device=device)
        self.workspace = torch.zeros(
            router_workspace_numel(num_experts, topology.ep_size),
            dtype=_INT32,
            device=device,
        )
        self.home_map = torch.tensor(
            topology.home_slot_map(), dtype=_INT32, device=device
        )
        self.cnt_rows = list(self.cnt.unbind(0))
        self.cur_all_rows = list(self.cur_all.unbind(0))

        self.split: torch.Tensor | None = None
        self.split_rows: list[torch.Tensor] = []
        self._home_expert_per_slot: torch.Tensor | None = None
        if self.settings.mode == "dp":
            self.split = torch.zeros(
                (num_layers, num_physical), dtype=_INT32, device=device
            )
            self.split_rows = list(self.split.unbind(0))
            self._home_expert_per_slot = torch.tensor(
                topology.home_expert_per_slot(), dtype=_INT32, device=device
            )

        dir_offset = self.board_layout.dir_offset
        dir_words = 2 * num_layers * PCLB_REPLICA_SLOTS_PER_RANK * 2
        self._dir = (
            self.board.local[dir_offset : dir_offset + dir_words]
            .view(_INT64)
            .view(2, num_layers, PCLB_REPLICA_SLOTS_PER_RANK)
        )
        self._dir.copy_(self.own_cur.to(_INT64).expand(2, -1, -1))

    def attach(self, model: "MixtureOfExperts") -> None:
        """Hand every MoE layer its PCLB handle in ``EplbLayerState.pclb``."""
        layers = model.moe_layers
        if len(layers) != self.topology.num_layers:
            raise ValueError(
                f"PCLB was set up for {self.topology.num_layers} MoE layers, "
                f"got {len(layers)}."
            )
        for index, layer in enumerate(layers):
            eplb_state = layer.eplb_state
            if eplb_state is None:
                raise ValueError(
                    f"The MoE layer {_layer_name(layer)} is not set up for EPLB."
                )
            eplb_state.pclb = PclbLayer(self, index)

    def begin_step(
        self,
        num_tokens: int,
        *,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_mode: CUDAGraphMode,
    ) -> None:
        """Classify the coming forward pass and set up its PCLB state.

        The pass is balanced as a prefill step unless the stream is being
        captured, it replays a full CUDA graph, or its largest per-rank token
        count is below ``settings.prefill_min_tokens``. Only host state changes,
        except at transitions between decode and prefill steps.

        Args:
            num_tokens: Tokens of this rank in the pass.
            num_tokens_across_dp: CPU tensor of the token counts of all
                data-parallel ranks, or None without data parallelism.
            cudagraph_mode: CUDA graph mode the pass runs in.

        """
        if not self._nvtx:
            self._begin_step(num_tokens, num_tokens_across_dp, cudagraph_mode)
            return
        nvtx.range_push("pclb.begin_step")
        try:
            self._begin_step(num_tokens, num_tokens_across_dp, cudagraph_mode)
        finally:
            nvtx.range_pop()

    def _begin_step(
        self,
        num_tokens: int,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_mode: CUDAGraphMode,
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            self._step_active = False
            return
        max_tokens = (
            num_tokens
            if num_tokens_across_dp is None
            else int(num_tokens_across_dp.max())
        )
        if (
            cudagraph_mode == CUDAGraphMode.FULL
            or max_tokens < self._prefill_min_tokens
        ):
            self._begin_decode()
            return

        self.main_stream = torch.cuda.current_stream(self.device)
        was_prefill = self._prev_was_prefill
        self._prev_was_prefill = True
        self._step_active = True
        self.n_prefill += 1
        self.board_epoch = self.board_epoch % EPOCH_MASK + 1
        self.dir_epoch = self.dir_epoch % EPOCH_MASK + 1
        if not was_prefill:
            self.cnt.zero_()
            self._plan_pending = False
            self._dir[self.dir_epoch & 1].copy_(
                self.own_cur.to(_INT64) | (self.dir_epoch << 32)
            )

    def _begin_decode(self) -> None:
        self._step_active = False
        self.n_decode += 1
        if not self._prev_was_prefill:
            return
        self._prev_was_prefill = False
        main = torch.cuda.current_stream(self.device)
        self.main_stream = main
        main.wait_stream(self.copy_stream)
        self._plan_pending = False
        if self.split is not None:
            self._snap_decode_split()

    def _snap_decode_split(self) -> None:
        """Turn the last prefill step's split into whole-expert moves.

        An expert keeps its replica for decode if the split moved at least half
        of its tokens there and the replica slot still holds it after the
        end-of-step plan; otherwise it routes home.
        """
        split = self.split
        assert split is not None and self._home_expert_per_slot is not None
        topology = self.topology
        slots_per_rank = topology.slots_per_rank
        replica = split & ((1 << _SPLIT_ALT_BITS) - 1)
        slot_in_rank = replica % slots_per_rank - topology.experts_per_rank
        replica_index = (
            replica // slots_per_rank * PCLB_REPLICA_SLOTS_PER_RANK + slot_in_rank
        )
        resident = self.cur_all.gather(
            1, replica_index.clamp(0, topology.num_replica_slots - 1).to(_INT64)
        )
        keep = (
            (split >> _SPLIT_ALT_BITS >= _SPLIT_SNAP_THRESHOLD)
            & (slot_in_rank >= 0)
            & (replica < topology.num_physical)
            & (resident == self._home_expert_per_slot)
        )
        split.copy_(torch.where(keep, replica | _SPLIT_ALL_TO_REPLICA, 0))

    def route(self, layer: int, topk_ids: torch.Tensor) -> torch.Tensor:
        """Map one MoE layer's logical expert ids to physical expert slots.

        Args:
            layer: Index of the layer in ``model.moe_layers``.
            topk_ids: ``[num_tokens, top_k]`` logical expert ids.

        Returns:
            The physical expert ids: ``topk_ids`` rewritten in place if it is a
            contiguous int32 or int64 tensor, otherwise a new tensor of its
            dtype.

        """
        dtype = topk_ids.dtype
        if not (dtype is _INT32 or dtype is _INT64) or not topk_ids.is_contiguous():
            ids = topk_ids.to(_INT32).contiguous()
            return self.route(layer, ids).to(dtype)
        if not self._step_active:
            if self._tp:
                self._route_home(topk_ids, self.home_map)
            else:
                self._route_split(
                    topk_ids,
                    self.split_rows[layer],
                    self.cnt_rows[layer],
                    self._ep_size,
                )
            return topk_ids
        if layer >= self._active_layers:
            self._route_home(topk_ids, self.home_map)
            return topk_ids
        if self._plan_pending:
            self._plan_pending = False
            self.main_stream.wait_event(self._plan_done)
        if not self._tp:
            self._route_dp(
                topk_ids,
                self._board_ptrs,
                self.split_rows[layer],
                self.cnt_rows[layer],
                self.workspace,
                self._rank,
                layer,
                self._num_layers,
                self.board_epoch,
                self.dir_epoch,
                self._router_block_m,
                self._min_move_tokens,
                self._dp_timeout_us,
            )
        else:
            self._route_tp(
                topk_ids,
                self.cur_all_rows[layer],
                self.cnt_rows[layer],
                self.workspace,
                self._router_block_m,
                self._router_mtile,
            )
        return topk_ids

    def _route_with_nvtx(self, layer: int, topk_ids: torch.Tensor) -> torch.Tensor:
        nvtx.range_push(self._nvtx_route_names[layer])
        try:
            return self.route(layer, topk_ids)
        finally:
            nvtx.range_pop()

    def after_experts(self, layer: int) -> None:
        """Hook run after a MoE layer's routed experts are enqueued.

        After the last MoE layer of a prefill step, it launches the
        end-of-step planner and pull on the copy stream.

        Args:
            layer: Index of the layer in ``model.moe_layers``.

        """
        if layer < self._after_experts_from or not self._step_active:
            return
        if self._check_order:
            self._check_layer_order(layer)
        if layer != self._last_layer:
            return
        if not self._nvtx:
            self._launch_plan_and_pull()
            return
        nvtx.range_push("pclb.plan_and_pull")
        try:
            self._launch_plan_and_pull()
        finally:
            nvtx.range_pop()

    def _check_layer_order(self, layer: int) -> None:
        if layer != self._next_layer:
            raise RuntimeError(
                "PCLB needs the MoE layers to run once per step in the order of "
                f"model.moe_layers, but MoE layer {layer} ran when layer "
                f"{self._next_layer} was expected."
            )
        self._next_layer = layer + 1
        if layer == self._last_layer:
            self._check_order = False
            self._after_experts_from = self._last_layer

    def _launch_plan_and_pull(self) -> None:
        copy = self.copy_stream
        self._post_event.record(self.main_stream)
        copy.wait_event(self._post_event)
        settings = self.settings
        peer_weights = self.peer_weights
        with torch.cuda.stream(copy):
            self._plan_and_pull(
                self.cnt,
                self.ema,
                self.own_cur,
                self.cur_all,
                self.plan,
                self.stats,
                self.scratch,
                self._dir,
                peer_weights.mirror_ptrs,
                peer_weights.dst_ptrs,
                peer_weights.slot_nbytes,
                self._rank,
                self._active_layers,
                self.dir_epoch % EPOCH_MASK + 1,
                settings.planner_block_m,
                settings.planner_mtile,
                settings.planner_whole_expert,
                settings.min_move_tokens,
                settings.swap_cost,
                settings.swap_cost_floor,
                settings.forecast_decay,
            )
        self._plan_done.record(copy)
        self._plan_pending = True
        self._step_active = False

    def quiesce(self) -> None:
        """Order the current stream after all in-flight PCLB work.

        Call before synchronizing the device or freeing cached memory outside
        a forward pass.
        """
        torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
        self._plan_pending = False

    def log_stats(self) -> None:
        """Log the planner counters every ``log_balancedness_interval`` calls.

        Only EP rank 0 logs, and only with ``eplb_config.log_balancedness``.
        The counters are copied to pinned memory without a host sync and
        logged by a later call, once the copy is complete.
        """
        host = self._stats_host
        event = self._stats_event
        if host is None or event is None:
            return
        if self._stats_pending and event.query():
            self._stats_pending = False
            plans, kept, copies, stamps, skipped = host.tolist()[:5]
            logger.info(
                "PCLB counters after %d prefill and %d decode steps: plans=%d "
                "kept=%d copies=%d stamps=%d skipped=%d",
                *self._stats_steps,
                plans,
                kept,
                copies,
                stamps,
                skipped,
            )
        self._log_calls += 1
        if (
            self._stats_pending
            or self._log_calls % self._log_interval
            or self.n_prefill == self._stats_steps[0]
        ):
            return
        with torch.cuda.stream(self.copy_stream):
            host.copy_(self.stats, non_blocking=True)
        event.record(self.copy_stream)
        self._stats_pending = True
        self._stats_steps = (self.n_prefill, self.n_decode)


class PclbLayer:
    """PCLB handle of one MoE layer, stored in ``EplbLayerState.pclb``."""

    __slots__ = ("_runtime", "_layer")

    def __init__(self, runtime: PclbRuntime, layer: int) -> None:
        self._runtime = runtime
        self._layer = layer

    def map_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """Map the layer's logical expert ids to physical expert slots.

        Args:
            topk_ids: ``[num_tokens, top_k]`` logical expert ids.

        Returns:
            The physical expert ids; see ``PclbRuntime.route``.

        """
        runtime = self._runtime
        if runtime._nvtx:
            return runtime._route_with_nvtx(self._layer, topk_ids)
        return runtime.route(self._layer, topk_ids)

    def after_experts(self) -> None:
        """Hook run after the layer's routed experts are enqueued."""
        runtime = self._runtime
        layer = self._layer
        if layer >= runtime._after_experts_from:
            runtime.after_experts(layer)
