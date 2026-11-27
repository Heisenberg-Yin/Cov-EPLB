"""CUTLASS / CuTe DSL SM100 (Blackwell tcgen05.mma.cta_group::2 + TMA) 2-SM Persistent
Lookahead GEMM for PCLB:
    out[M, N] (FP32, row-major) = a[M, K] (BF16, K-major, arbitrary 16B-aligned row stride)
                                @ b[K, N] (BF16, N-major / W_gate.T)

Designed specifically to run strictly inside SGLang MegaMoE's RESERVED_SMS=2 without
causing wave-spill on the 146-SM persistent MegaMoE kernel:
  - Launches ONE 2-CTA Blackwell cluster: grid=(num_sms, 1, 1), cluster=(2, 1, 1) (num_sms even).
  - Uses tcgen05.mma.cta_group::2 (2-SM collaborative MMA) + SM100_TMA_LOAD_2SM: each SM
    loads only half of B and half of A, doubling arithmetic intensity and halving SMEM traffic.
  - Continuous zero-bubble K-ring TMA pipeline across all persistent output tiles.
  - Double-buffered TMEM accumulator (acc_stage=2): epilogue of tile t overlaps 100% with
    tcgen05.mma of tile t+1.
  - Supports non-contiguous strided views (e.g., hidden_states[::8]) directly in TMA hardware.
"""

from __future__ import annotations

from typing import Dict, Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import (
    from_dlpack,
    make_fake_stream,
    make_fake_tensor,
)


def _tcgen05_fence(*, before: bool) -> None:
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{'before' if before else 'after'}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class Persistent2SmLaGemmCute:
    """Persistent 2-SM (2x1 cluster) Blackwell tcgen05 BF16->FP32 GEMM.

    Uses the A<->B swap convention from TgvGemmCuteExtKernel so that kernel-M maps
    to PyTorch N (= 384 experts) and kernel-N maps to PyTorch M (= la_rows <= 1040),
    producing M-major kernel output = row-major PyTorch out[M, N].
    """

    def __init__(
        self,
        cta_m: int = 64,
        cta_n: int = 192,
        cta_k: int = 128,
        num_ab_stage: int = 5,
        acc_stage: int = 2,
        num_sms: int = 2,
        use_2cta: bool = True,
    ):
        if use_2cta:
            assert num_sms >= 2 and num_sms % 2 == 0, f"num_sms must be even >= 2, got {num_sms}"
        else:
            assert num_sms >= 1, f"num_sms must be >= 1, got {num_sms}"
        assert cta_n % 16 == 0
        assert cta_n * acc_stage <= 512, f"TMEM overflow: {cta_n} * {acc_stage} > 512 cols"
        self.acc_dtype: Type[cutlass.Numeric] = cutlass.Float32
        self.out_dtype: Type[cutlass.Numeric] = cutlass.Float32
        self.cta_m = cta_m
        self.cta_n = cta_n
        self.cta_k = cta_k
        self.num_ab_stage = num_ab_stage
        self.acc_stage = acc_stage
        self.num_sms = num_sms
        self.use_2cta = use_2cta
        self.num_mma_ctas = 2 if use_2cta else 1
        self.num_clusters = (num_sms // 2) if use_2cta else num_sms
        self.threads_per_cta = 256  # 8 warps: 0=DMA_A, 1=DMA_B, 2=MMA, 3=idle, 4..7=EPILOG
        if use_2cta:
            self.cluster_shape = (2, 1, 1)
            self.mma_tiler_mn = (cta_m * 2, cta_n)
            self.cta_group = tcgen05.CtaGroup.TWO
            self.tma_op = cute_ext.OperationTypeEnum.SM100_TMA_LOAD_2SM
        else:
            self.cluster_shape = (1, 1, 1)
            self.mma_tiler_mn = (cta_m, cta_n)
            self.cta_group = tcgen05.CtaGroup.ONE
            self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        # Compute exact required dynamic SMEM (sA + sB + mbarriers, 1024B-aligned)
        # instead of reserving 100% of SM100 SMEM (228 KB), avoiding L1/SMEM carveout stalls.
        a_smem = (cta_m * cta_k * 2 * num_ab_stage + 1023) & ~1023
        b_smem = ((cta_n // self.num_mma_ctas) * cta_k * 2 * num_ab_stage + 1023) & ~1023
        self.smem_bytes = a_smem + b_smem + 4096
        assert self.smem_bytes <= 232448, f"SMEM overflow: {self.smem_bytes} > 232448"

    def __repr__(self) -> str:
        return (
            f"Persistent{'2Sm' if self.use_2cta else '1Sm'}LaGemmCute_cta{self.cta_m}x{self.cta_n}x{self.cta_k}"
            f"_st{self.num_ab_stage}_acc{self.acc_stage}_sms{self.num_sms}_smem{self.smem_bytes // 1024}K"
        )

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,  # (Gemm_M=N_pt, Gemm_K=K, L=1), K-major
        b: cute.Tensor,  # (Gemm_N=M_pt, Gemm_K=K, L=1), K-major (possibly strided along Gemm_N)
        c: cute.Tensor,  # (Gemm_M=N_pt, Gemm_N=M_pt, L=1), M-major FP32
        stream: cuda.CUstream,
    ):
        self.kernel(a, b, c).launch(
            grid=(self.num_sms, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,  # (Gemm_M, Gemm_K, 1), K-major
        mB: cute.Tensor,  # (Gemm_N, Gemm_K, 1), K-major
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, 1), M-major FP32
    ):
        DMA_Stage = self.num_ab_stage
        ACC_Stage = self.acc_stage

        a_major = utils.LayoutEnum.from_tensor(mA).mma_major_mode()
        b_major = utils.LayoutEnum.from_tensor(mB).mma_major_mode()
        ab_dtype = mA.element_type
        c_dtype = mC.element_type
        d_layout = utils.LayoutEnum.from_tensor(mC)

        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            a_major,
            b_major,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        num_mma_ctas = self.num_mma_ctas
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = self.cta_k // mma_inst_shape_k

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        a_tiler_mk = (self.cta_m, self.cta_k)
        b_tiler_nk = (self.cta_n // num_mma_ctas, self.cta_k)
        c_tiler_mn = (self.cta_m, self.cta_n)

        bidx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()

        leader_rank = cutlass.Int32(0)
        if cutlass.const_expr(self.use_2cta):
            cta_rank_in_cluster = cute.arch.make_warp_uniform(
                cute.arch.block_idx_in_cluster()
            )
            is_leader = cta_rank_in_cluster == 0
            cluster_id = cute.arch.make_warp_uniform(bidx // 2)
        else:
            cta_rank_in_cluster = cutlass.Int32(0)
            is_leader = cutlass.Boolean(True)
            cluster_id = cute.arch.make_warp_uniform(bidx)

        # Persistent grid dimensions (in cluster tiles)
        num_m_tiles = cute.ceil_div(cute.size(mC, mode=[0]), self.cta_m * num_mma_ctas)
        num_n_tiles = cute.ceil_div(cute.size(mC, mode=[1]), self.cta_n)
        total_tiles = num_m_tiles * num_n_tiles
        k_tile_count = cute.ceil_div(cute.size(mA, mode=[1]), self.cta_k)

        # SMEM A/B staged tensors
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, mnk_tiler, ab_dtype, DMA_Stage
        )
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, mnk_tiler, ab_dtype, DMA_Stage
        )
        sA = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem, a_smem_layout_staged, alignment=1024
        )
        sB = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem, b_smem_layout_staged, alignment=1024
        )

        # Double-buffered TMEM accumulator layout
        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=ACC_Stage
        )

        # Raw mbarriers
        bar_full_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(DMA_Stage), alignment=8
        )
        bar_empty_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(DMA_Stage), alignment=8
        )
        bar_mma_epilog_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(ACC_Stage), alignment=8
        )
        bar_epilog_mma_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(ACC_Stage), alignment=8
        )
        bar_tmem_alloc_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        )
        bar_tmem_dealloc_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        )
        tmem_base_arr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        )

        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator
        bar_mma_epilog = bar_mma_epilog_arr.iterator
        bar_epilog_mma = bar_epilog_mma_arr.iterator
        bar_tmem_alloc = bar_tmem_alloc_arr.iterator
        bar_tmem_dealloc = bar_tmem_dealloc_arr.iterator
        tmem_base_ptr = tmem_base_arr.iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(DMA_Stage):
                    cute.arch.mbarrier_init(bar_full + i, 2 * num_mma_ctas)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                for i in range(ACC_Stage):
                    cute.arch.mbarrier_init(bar_mma_epilog + i, 1)
                    # Both CTAs' 4 epilog warps arrive (1 thread per CTA -> 2 arrivals on leader's bar!)
                    cute.arch.mbarrier_init(bar_epilog_mma + i, 128 * num_mma_ctas)
                cute.arch.mbarrier_init(bar_tmem_alloc, 32 + 128)
                cute.arch.mbarrier_init(bar_tmem_dealloc, 32)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.use_2cta):
            cute.arch.cluster_arrive_relaxed()

        a_cta_v_map = cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A")
        b_cta_v_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")

        if cutlass.const_expr(self.use_2cta):
            cute.arch.cluster_wait()
        else:
            cute.arch.sync_threads()

        if warp_idx == 0:
            self.dma_a_warp(
                bar_full,
                bar_empty,
                leader_rank,
                cta_rank_in_cluster,
                mA,
                sA,
                a_tiler_mk,
                a_cta_v_map,
                cluster_id,
                num_m_tiles,
                total_tiles,
                k_tile_count,
            )
        elif warp_idx == 1:
            self.dma_b_warp(
                bar_full,
                bar_empty,
                leader_rank,
                cta_rank_in_cluster,
                mB,
                sB,
                b_tiler_nk,
                b_cta_v_map,
                cluster_id,
                num_m_tiles,
                total_tiles,
                k_tile_count,
            )
        elif warp_idx == 2:
            self.mma_warp(
                is_leader,
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_epilog_mma,
                bar_tmem_alloc,
                bar_tmem_dealloc,
                cta_rank_in_cluster,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                mma_inst_tile_k,
                cluster_id,
                total_tiles,
                k_tile_count,
            )
        elif warp_idx >= 4:
            epi_tid = tidx - 128
            self.epilog_warp(
                bar_mma_epilog,
                bar_epilog_mma,
                bar_tmem_alloc,
                leader_rank,
                cta_rank_in_cluster,
                tmem_base_ptr,
                acc_layout,
                mC,
                c_tiler_mn,
                epi_tid,
                c_dtype,
                d_layout,
                cluster_id,
                num_m_tiles,
                total_tiles,
            )

        if cutlass.const_expr(self.use_2cta):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

    @cute.experimental.jit
    def dma_a_warp(
        self,
        bar_full,
        bar_empty,
        leader_rank: cutlass.Int32,
        cta_rank_in_cluster: cutlass.Int32,
        mA: cute.Tensor,
        sA: cute.Tensor,
        a_tiler_mk: cutlass.Constexpr,
        a_cta_v_map: cute.Layout,
        cluster_id: cutlass.Int32,
        num_m_tiles: cutlass.Int32,
        total_tiles: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        DMA_Stage = self.num_ab_stage
        tx_bytes = cute.size_in_bytes(
            sA.element_type, cute.slice_(sA.layout, (None, None, None, 0))
        )
        ab_step = cutlass.Int32(0)
        empty_phase = cutlass.Int32(1)
        tile_idx = cluster_id
        while tile_idx < total_tiles:
            m_cluster = tile_idx % num_m_tiles
            m_idx = (m_cluster * 2 + cta_rank_in_cluster) if self.use_2cta else m_cluster
            gA_tile = cute.local_tile(mA, a_tiler_mk, (m_idx, None, 0))
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = ab_step % DMA_Stage
                cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_full + stage,
                        tx_bytes,
                        peer_cta_rank_in_cluster=leader_rank if self.use_2cta else None,
                    )
                cute_ext.tma_load(
                    gA_tile[None, None, k_tile],
                    sA[None, None, None, stage],
                    (bar_full + stage).value,
                    cta_v_map=a_cta_v_map,
                    tma_operation_type=self.tma_op,
                    update_expect_tx=False,
                )
                if stage == (DMA_Stage - 1):
                    empty_phase = empty_phase ^ 1
                ab_step = ab_step + 1
            tile_idx = tile_idx + self.num_clusters

        # Producer tail: drain remaining MMA commits
        for i in cutlass.range(DMA_Stage, unroll=1):
            stage = (ab_step + i) % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def dma_b_warp(
        self,
        bar_full,
        bar_empty,
        leader_rank: cutlass.Int32,
        cta_rank_in_cluster: cutlass.Int32,
        mB: cute.Tensor,
        sB: cute.Tensor,
        b_tiler_nk: cutlass.Constexpr,
        b_cta_v_map: cute.Layout,
        cluster_id: cutlass.Int32,
        num_m_tiles: cutlass.Int32,
        total_tiles: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        DMA_Stage = self.num_ab_stage
        tx_bytes = cute.size_in_bytes(
            sB.element_type, cute.slice_(sB.layout, (None, None, None, 0))
        )
        ab_step = cutlass.Int32(0)
        empty_phase = cutlass.Int32(1)
        tile_idx = cluster_id
        while tile_idx < total_tiles:
            n_cluster = tile_idx // num_m_tiles
            gB_n_idx = (n_cluster * 2 + cta_rank_in_cluster) if self.use_2cta else n_cluster
            gB_tile = cute.local_tile(mB, b_tiler_nk, (gB_n_idx, None, 0))
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = ab_step % DMA_Stage
                cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_full + stage,
                        tx_bytes,
                        peer_cta_rank_in_cluster=leader_rank if self.use_2cta else None,
                    )
                cute_ext.tma_load(
                    gB_tile[None, None, k_tile],
                    sB[None, None, None, stage],
                    (bar_full + stage).value,
                    cta_v_map=b_cta_v_map,
                    tma_operation_type=self.tma_op,
                    update_expect_tx=False,
                )
                if stage == (DMA_Stage - 1):
                    empty_phase = empty_phase ^ 1
                ab_step = ab_step + 1
            tile_idx = tile_idx + self.num_clusters

        for i in cutlass.range(DMA_Stage, unroll=1):
            stage = (ab_step + i) % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        is_leader: cutlass.Boolean,
        bar_full,
        bar_empty,
        bar_mma_epilog,
        bar_epilog_mma,
        bar_tmem_alloc,
        bar_tmem_dealloc,
        cta_rank_in_cluster: cutlass.Int32,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        cluster_id: cutlass.Int32,
        total_tiles: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        DMA_Stage = self.num_ab_stage
        ACC_Stage = self.acc_stage
        num_tmem_cols = self.cta_n * ACC_Stage
        # Round up to next power-of-two >= 32 (max 512)
        alloc_cols = 512 if num_tmem_cols > 256 else (256 if num_tmem_cols > 128 else 128)
        cute.arch.alloc_tmem(alloc_cols, tmem_base_ptr, is_two_cta=self.use_2cta)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)  # phase 0: 32 of 160
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=self.use_2cta)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        tAcc = cute.make_tensor(tmem_ptr, acc_layout)

        if is_leader:
            mma_atom = cute.make_mma_atom(tiled_mma.op)
            commit_mask = 0b11 if self.use_2cta else None
            ab_step = cutlass.Int32(0)
            full_phase = cutlass.Int32(0)
            acc_iter = cutlass.Int32(0)
            epi_done_phase = cutlass.Int32(1)

            tile_idx = cluster_id
            while tile_idx < total_tiles:
                acc_st = acc_iter % ACC_Stage
                # Wait until both CTAs' epilogues finished reading this TMEM slot
                cute.arch.mbarrier_wait(bar_epilog_mma + acc_st, epi_done_phase)
                acc_view = tAcc[None, None, None, acc_st]

                for k_tile in cutlass.range(k_tile_count, unroll=1):
                    stage = ab_step % DMA_Stage
                    cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                    for k_block in range(mma_inst_tile_k):
                        if k_block == 0:
                            mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                        else:
                            mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                        a_frag = cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3)
                        b_frag = cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3)
                        cute_ext.dot(mma_atom, a_frag, b_frag, acc_view)

                    with cute.arch.elect_one():
                        tcgen05.commit(bar_empty + stage, commit_mask, self.cta_group)
                    if stage == (DMA_Stage - 1):
                        full_phase = full_phase ^ 1
                    ab_step = ab_step + 1

                with cute.arch.elect_one():
                    tcgen05.commit(bar_mma_epilog + acc_st, commit_mask, self.cta_group)
                if acc_st == (ACC_Stage - 1):
                    epi_done_phase = epi_done_phase ^ 1
                acc_iter = acc_iter + 1
                tile_idx = tile_idx + self.num_clusters

        # Wait for epilogue warps to finish ALL tiles before collective TMEM dealloc
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)  # phase 1: 32 of 160
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        if cutlass.const_expr(self.use_2cta):
            cute.arch.mbarrier_arrive(bar_tmem_dealloc, cta_rank_in_cluster ^ 1)
            cute.arch.mbarrier_wait(bar_tmem_dealloc, 0)
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, alloc_cols, is_two_cta=self.use_2cta)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_mma_epilog,
        bar_epilog_mma,
        bar_tmem_alloc,
        leader_rank: cutlass.Int32,
        cta_rank_in_cluster: cutlass.Int32,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mC: cute.Tensor,
        c_tiler_mn: cutlass.Constexpr,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        cluster_id: cutlass.Int32,
        num_m_tiles: cutlass.Int32,
        total_tiles: cutlass.Int32,
    ):
        ACC_Stage = self.acc_stage
        epi_tile = (self.cta_m, self.cta_n)

        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        tCtAcc = cute.make_tensor(tmem_ptr, acc_layout)

        # Build tiled copy & RMEM buffer once (reused across all tiles)
        acc_view0 = tCtAcc[((None, None), 0, 0, 0)]
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k),
            d_layout,
            c_dtype,
            self.acc_dtype,
            epi_tile,
            True,
        )
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(copy_atom_t2r, acc_view0)
        gD_dummy = cute.local_tile(mC, c_tiler_mn, (0, 0, 0))
        gD_epi_dummy = cute.flat_divide(gD_dummy, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi_dummy, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        acc_iter = cutlass.Int32(0)
        mma_phase = cutlass.Int32(0)
        tile_idx = cluster_id
        while tile_idx < total_tiles:
            acc_st = acc_iter % ACC_Stage
            m_cluster = tile_idx % num_m_tiles
            n_cluster = tile_idx // num_m_tiles
            m_idx = (m_cluster * 2 + cta_rank_in_cluster) if self.use_2cta else m_cluster

            gD_tile = cute.local_tile(mC, c_tiler_mn, (m_idx, n_cluster, 0))
            gD_epi = cute.flat_divide(gD_tile, epi_tile)
            acc_view = tCtAcc[((None, None), 0, 0, acc_st)]

            cute.arch.mbarrier_wait(bar_mma_epilog + acc_st, mma_phase)

            cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
            cute.arch.fence_view_async_tmem_load()
            _tcgen05_fence(before=True)
            # Release TMEM slot BEFORE GMEM stores so next tile's tcgen05.mma overlaps GMEM store!
            cute.arch.mbarrier_arrive(
                bar_epilog_mma + acc_st,
                peer_cta_rank_in_cluster=leader_rank if self.use_2cta else None,
            )
            cute_ext.partition_and_copy(thr_t2r, rAcc, gD_epi[None, None, 0, 0])

            if acc_st == (ACC_Stage - 1):
                mma_phase = mma_phase ^ 1
            acc_iter = acc_iter + 1
            tile_idx = tile_idx + self.num_clusters

        # Signal MMA warp that all epilog work is complete (phase 1 of bar_tmem_alloc)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)


@cute.experimental.jit
def _la_2d_entry(
    gemm_op: cutlass.Constexpr,
    a_pt: cute.Tensor,  # (M, K) BF16, stride (s0, 1) (supports strided hs[::sub]!)
    b_pt: cute.Tensor,  # (K, N) BF16, stride (1, K) (= w_gate.T)
    c_pt: cute.Tensor,  # (M, N) FP32, stride (N, 1)
    stream: cuda.CUstream,
):
    # A<->B swap inside MLIR: zero Python view allocations!
    a_v = cute.append_ones(
        cute.make_tensor(b_pt.iterator, cute.select(b_pt.layout, mode=[1, 0])),
        up_to_rank=3,
    )
    b_v = cute.append_ones(a_pt, up_to_rank=3)
    c_v = cute.append_ones(
        cute.make_tensor(c_pt.iterator, cute.select(c_pt.layout, mode=[1, 0])),
        up_to_rank=3,
    )
    gemm_op(a_v, b_v, c_v, stream)


import os

_COMPILE_CACHE: Dict[Tuple, object] = {}
_AUTO_CACHE: Dict[Tuple[int, bool], Tuple[Tuple[int, int, int, int, int, int], object]] = {}
_ENV_2CTA_RAW = os.environ.get("SGLANG_PCLB_CUTLASS_2CTA", "").strip()
_ENV_2CTA_OVERRIDE: bool | None = (
    True if _ENV_2CTA_RAW == "1" else (False if _ENV_2CTA_RAW == "0" else None)
)


def _use_2cta_mode(num_sms: int = 2) -> bool:
    """Default to 2-CTA cluster=(2,1,1) for even num_sms>=2 so lookahead consumes exactly
    ONE intact 2-SM hardware pair (zero pair-fragmentation wave-spill on SM100 2-CTA
    DeepGEMM/MegaMoE); automatically uses 1-CTA for num_sms==1 or explicit =0 override."""
    if _ENV_2CTA_OVERRIDE is not None:
        return _ENV_2CTA_OVERRIDE and (num_sms >= 2 and (num_sms & 1) == 0)
    return num_sms >= 2 and (num_sms & 1) == 0


def _get_compiled_la_gemm(
    cta_m: int,
    cta_n: int,
    cta_k: int,
    num_ab_stage: int,
    acc_stage: int,
    num_sms: int,
    use_2cta: bool = True,
):
    key = (cta_m, cta_n, cta_k, num_ab_stage, acc_stage, num_sms, use_2cta)
    compiled = _COMPILE_CACHE.get(key)
    if compiled is not None:
        return compiled

    gemm = Persistent2SmLaGemmCute(
        cta_m=cta_m,
        cta_n=cta_n,
        cta_k=cta_k,
        num_ab_stage=num_ab_stage,
        acc_stage=acc_stage,
        num_sms=num_sms,
        use_2cta=use_2cta,
    )
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=8)
    k_sym = cute.sym_int(divisibility=16)
    a_fake = make_fake_tensor(
        cutlass.BFloat16,
        (m_sym, k_sym),
        stride=(cute.sym_int64(divisibility=8), 1),
        assumed_align=16,
    )
    b_fake = make_fake_tensor(
        cutlass.BFloat16,
        (k_sym, n_sym),
        stride=(1, cute.sym_int64(divisibility=8)),
        assumed_align=16,
    )
    c_fake = make_fake_tensor(
        cutlass.Float32,
        (m_sym, n_sym),
        stride=(cute.sym_int64(divisibility=4), 1),
        assumed_align=16,
    )
    st_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    compiled = cute_ext.compile(
        _la_2d_entry,
        gemm,
        a_fake,
        b_fake,
        c_fake,
        st_fake,
        options="--enable-tvm-ffi",
    )
    _COMPILE_CACHE[key] = compiled
    return compiled


_LA_TILE_CONFIGS_2CTA = (
    # (cta_m, cta_n, cta_k, num_ab_stage, acc_stage, cost_per_n_tile)
    # Exact SMEM: 64x128x128 st5=164KB, 64x192x64 st8=164KB, 64x256x64 st6=148KB
    # Uses 1 intact 2-SM pair (zero pair-fragmentation against 146-SM 2-CTA DeepGEMM/MegaMoE!).
    (64, 128, 128, 5, 2, 205),
    (64, 192,  64, 8, 2, 277),
    (64, 256,  64, 6, 2, 373),
)

_LA_TILE_CONFIGS_1CTA = (
    # 1-SM tcgen05.mma.cta_group::1 (cluster=(1,1,1)) with exact SMEM (148-164KB).
    # Best used with num_sms=1 (zero 2-SM pair fragmentation, minimal HBM/L2 footprint).
    (128, 128, 64, 5, 2, 180),
    (128, 192, 64, 4, 2, 250),
    (128, 256, 64, 3, 2, 330),
)

_LA_TILE_CONFIGS = _LA_TILE_CONFIGS_2CTA

_SM100_CAP_CACHE: Dict[int, bool] = {}


def _is_sm100_device(dev: torch.device) -> bool:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    v = _SM100_CAP_CACHE.get(idx)
    if v is None:
        v = torch.cuda.get_device_capability(idx)[0] == 10
        _SM100_CAP_CACHE[idx] = v
    return v


def select_la_tile_cfg(
    m: int, use_2cta: bool | None = None, num_sms: int = 2
) -> Tuple[int, int, int, int, int]:
    """Pick the minimum-latency SM100 tile config for M rows."""
    if use_2cta is None:
        use_2cta = _use_2cta_mode(num_sms)
    cfgs = _LA_TILE_CONFIGS_2CTA if use_2cta else _LA_TILE_CONFIGS_1CTA
    best = cfgs[0]
    best_cost = ((m + best[1] - 1) // best[1]) * best[5]
    for cfg in cfgs[1:]:
        cost = ((m + cfg[1] - 1) // cfg[1]) * cfg[5]
        if cost < best_cost:
            best_cost = cost
            best = cfg
    return best[0], best[1], best[2], best[3], best[4]


def _get_auto_table(num_sms: int, use_2cta: bool):
    key = (num_sms, use_2cta)
    tbl = _AUTO_CACHE.get(key)
    if tbl is not None:
        return tbl
    cfgs = _LA_TILE_CONFIGS_2CTA if use_2cta else _LA_TILE_CONFIGS_1CTA
    tbl = tuple(
        (
            cfg[1],
            cfg[5],
            _get_compiled_la_gemm(
                cta_m=cfg[0],
                cta_n=cfg[1],
                cta_k=cfg[2],
                num_ab_stage=cfg[3],
                acc_stage=cfg[4],
                num_sms=num_sms,
                use_2cta=use_2cta,
            ),
        )
        for cfg in cfgs
    )
    _AUTO_CACHE[key] = tbl
    return tbl


def cutedsl_la_gemm_2sm_eligible(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    num_sms: int,
) -> bool:
    """Return True when (a, b, out) satisfy the SM100 CUTLASS/CuTe kernel contract."""
    if num_sms < 1 or not a.is_cuda or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or out.dtype != torch.float32:
        return False
    if not _is_sm100_device(a.device):
        return False
    if a.dim() != 2 or b.dim() != 2 or out.dim() != 2:
        return False
    sa0, sa1 = a.stride()
    sb0, sb1 = b.stride()
    sc0, sc1 = out.stride()
    return (
        sa1 == 1
        and (sa0 & 7) == 0
        and sb0 == 1
        and (sb1 & 7) == 0
        and sc1 == 1
        and (sc0 & 3) == 0
        and (a.shape[1] & 15) == 0
        and (b.shape[1] & 7) == 0
        and ((a.data_ptr() | b.data_ptr() | out.data_ptr()) & 15) == 0
    )


def warmup_cutedsl_la_gemm_2sm(num_sms: int = 2) -> None:
    """Compile & cache all 3 auto-dispatched SM100 tile configs upfront."""
    use_2cta = _use_2cta_mode(num_sms)
    _get_auto_table(num_sms, use_2cta)


def cutedsl_la_gemm_2sm_auto(
    a: torch.Tensor,  # [M, K] BF16, K-major (stride(-1)==1, stride(0)%8==0)
    b: torch.Tensor,  # [K, N] BF16, N-major (stride(0)==1, stride(1)%8==0)
    out: torch.Tensor,  # [M, N] FP32 contiguous
    *,
    num_sms: int = 2,
) -> torch.Tensor:
    """Auto-dispatched SM100 CUTLASS/CuTe Persistent tcgen05 Lookahead GEMM
    (2-CTA intact pair default for even num_sms>=2, 1-CTA for num_sms==1)."""
    m = a.shape[0]
    if m == 0:
        return out
    use_2cta = _use_2cta_mode(num_sms)
    tbl = _AUTO_CACHE.get((num_sms, use_2cta))
    if tbl is None:
        tbl = _get_auto_table(num_sms, use_2cta)
    n0, c0, f0 = tbl[0]
    best_cost = ((m + n0 - 1) // n0) * c0
    best_fn = f0
    n1, c1, f1 = tbl[1]
    cost1 = ((m + n1 - 1) // n1) * c1
    if cost1 < best_cost:
        best_cost = cost1
        best_fn = f1
    n2, c2, f2 = tbl[2]
    if ((m + n2 - 1) // n2) * c2 < best_cost:
        best_fn = f2
    best_fn(a, b, out)
    return out


def cutedsl_la_gemm_2sm(
    a: torch.Tensor,  # [M, K] BF16, K-major (stride(-1)==1, stride(0)%8==0)
    b: torch.Tensor,  # [K, N] BF16, N-major (stride(0)==1, stride(1)%8==0)
    out: torch.Tensor,  # [M, N] FP32 contiguous
    *,
    num_sms: int = 2,
    cta_m: int = 64,
    cta_n: int = 192,
    cta_k: int = 64,
    num_ab_stage: int = 8,
    acc_stage: int = 2,
    use_2cta: bool | None = None,
) -> torch.Tensor:
    """SM100 CUTLASS/CuTe Persistent tcgen05 Lookahead GEMM (BF16 -> FP32, TVM-FFI)."""
    m = a.shape[0]
    if m == 0:
        return out
    if use_2cta is None:
        use_2cta = _use_2cta_mode(num_sms)
    compiled = _get_compiled_la_gemm(
        cta_m=cta_m,
        cta_n=cta_n,
        cta_k=cta_k,
        num_ab_stage=num_ab_stage,
        acc_stage=acc_stage,
        num_sms=num_sms,
        use_2cta=use_2cta,
    )
    compiled(a, b, out)
    return out
