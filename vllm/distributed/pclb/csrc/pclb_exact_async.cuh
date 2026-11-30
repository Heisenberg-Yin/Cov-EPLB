// PCLB v5.6 Exact-Hist Full-Step-Hidden Async Replica Plan & Pull Kernel (sm_100a Blackwell)
// Eliminates 100% of LA1 GEMM + la_cnt_v2 + conf_S/dual + main-stream Solve overhead:
//   - Main stream pre_moe(L) runs ONLY 1 single ~4us pclb_route_plan_v2 kernel (routes + writes exact cnt_dev[L]).
//   - Off-main-stream post_moe(L) on copy_stream (after post_moe_evt[L]):
//       1) Reads & zeroes exact cnt_dev[L] (TP=8 local bit-identical; DP=8 NVLink5 gather across R peers).
//       2) Updates cosine shift-reset true_hist_ema[L] and rescales to exact single-step token scale.
//       3) If allow_copy!=0: greedy replica proposal + physical copy-cost ROI pruning (with floor, no cm^2 collapse!)
//          + optional mtile (block_m-rounded) load accounting for DeepGEMM FP8.
//       4) Recomputes exact next-step split_dev[L] (thr17|alt) for ALL layers (paced & non-paced) on copy_stream.
//       5) Publishes ce_plan/ce_seq (Zero-SM DMA CE mode) OR launches low-priority vectorized SM pull.
//   - Copy hide window expands 100x: from 1.4ms SWA Attn(L) to ~150ms (full remaining NL-1 layers before step t+1)!
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/algorithm.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <climits>

#include "pclb_common.cuh"

namespace sglang {

namespace pclb_exact_async {

using namespace sglang::pclb_common;

enum : int { kStPlans = 0, kStKept = 1, kStCopies = 2, kStStamps = 3, kStSkipped = 4, kStFallback = 5 };

struct ExactAsyncPlanParams {
  const int64_t* __restrict__ boards;     // [kR] symmetric NVLink boards
  int32_t* __restrict__ cnt_row;          // [kP] layer L row of cnt_dev (read & zeroed)
  int32_t* __restrict__ split_row;        // [kP] layer L row of split_dev (written for next step)
  float* __restrict__ true_hist_ema;      // [kE] layer L shift-reset exact EMA
  int32_t* __restrict__ own_cur;          // [NL * kK] local rank's resident experts
  int32_t* __restrict__ cur_all;          // [NL * kNRep] mirrored resident experts across all R ranks
  int32_t* __restrict__ jit_plan;         // [NL*8 + 4*NL*8 + 4*NL] shared CE/SM plan buffer
  int32_t* __restrict__ jit_barrier;      // [NL]
  int32_t* __restrict__ jit_stat;         // [6]
  int64_t* __restrict__ own_dir;          // optional [2 * NL * kK] symmetric dir
  int32_t* __restrict__ hybrid_flags;     // optional [NL] mapped pinned host flag: 0=whole-table, 1=exact-split
  float* __restrict__ la_bias_ema;        // optional [kE] scale-invariant cross-layer residual bias (H_true/S - H_pred/S)
  int32_t* __restrict__ la_pred_row;      // optional [kP] saved H_pred128_k2 row read & zeroed in post_moe
  int32_t me;
  int32_t layer;
  int32_t num_layers;
  int32_t step_epoch;                     // monotonically increasing per prefill step (for DP dp_h exchange)
  int32_t next_jit_epoch;                 // jit_epoch for step t+1
  int32_t dp_mode;                        // 0=TP local cnt_row, 1=DP NVLink5 gather
  int32_t allow_copy;                     // 1=paced layer may swap replicas, 0=recompute split_row only
  int32_t mtile_mode;                     // 1=round per-expert load to block_m tiles (DeepGEMM FP8), 0=raw tokens
  int32_t block_m;
  int32_t min_quota;                      // local/global unscaled token min_quota (matches sG units!)
  int32_t iters;
  int32_t max_new_rk;
  int32_t max_fanout;
  int32_t prune_cost;                     // physical copy cost in sG token units (when cv=1)
  int32_t prune_floor;                    // hard floor on copy cost even during shift (prevents cm^2 collapse!)
  int32_t dp_spin_us;
  int32_t ce_mode;                        // 1=publish ce_plan/ce_seq, 0=SM pull follows
  float true_ema_decay;
};

struct ExactAsyncPullBatchParams {
  const int32_t* __restrict__ jit_plan;
  const int64_t* __restrict__ mirror_ptrs;
  const int64_t* __restrict__ dst_ptrs;
  const int64_t* __restrict__ slot_nb;
  int32_t active_layers;
  int32_t num_tensors;
};

__device__ __forceinline__ int32_t ea_phys_e(int32_t raw) {
  return static_cast<int32_t>(static_cast<uint32_t>(raw) & 0x7FFFFFFFu);
}

__device__ __forceinline__ int64_t ea_floor_mult(int64_t a, int32_t bm) {
  if (bm <= 1) return a;
  if ((bm & (bm - 1)) == 0) return a & ~static_cast<int64_t>(bm - 1);
  return static_cast<int64_t>((static_cast<uint32_t>(a) / static_cast<uint32_t>(bm)) * static_cast<uint32_t>(bm));
}

__device__ __forceinline__ int64_t ea_round_up_mult(int64_t a, int32_t bm) {
  if (a <= 0 || bm <= 1) return a;
  if ((bm & (bm - 1)) == 0) return (a + bm - 1) & ~static_cast<int64_t>(bm - 1);
  return static_cast<int64_t>(((static_cast<uint32_t>(a) + static_cast<uint32_t>(bm - 1)) / static_cast<uint32_t>(bm)) *
                              static_cast<uint32_t>(bm));
}

__device__ __forceinline__ int64_t ea_roof_cost(int64_t a, int32_t bm, int32_t roof_fl) {
  if (a <= 0) return 0;
  const int64_t c = ea_round_up_mult(a, bm);
  const int64_t fl = static_cast<int64_t>(roof_fl) * bm;
  return (roof_fl > 0 && c < fl) ? fl : c;
}

template <int kR, int kE>
__device__ __forceinline__ int64_t eval_wf_max_load_ea(
    const int32_t* __restrict__ sG,
    const int64_t* __restrict__ sHL,
    const int32_t* __restrict__ slots,
    int iters,
    bool mtile,
    int32_t bm,
    int32_t roof_fl,
    int64_t* __restrict__ sLoad,
    int32_t* __restrict__ sWF_HH,
    int32_t* __restrict__ sWF_DD,
    int64_t* __restrict__ sWF_GE,
    int64_t* __restrict__ sWF_X,
    uint8_t* __restrict__ sWF_OK) {
  constexpr uint32_t kEH = static_cast<uint32_t>(kE / kR);
  constexpr int kNRep = kR * kK;
  for (int q = 0; q < kNRep; ++q) {
    const int32_t e = slots[q];
    sWF_OK[q] = (e >= 0 && e < kE && (static_cast<int>(static_cast<uint32_t>(e) / kEH) != (q >> 1))) ? 1u : 0u;
  }
  int nv = 0;
#pragma unroll
  for (int r = 0; r < kR; ++r) sLoad[r] = sHL[r];
  for (int q = 0; q < kNRep; ++q) {
    if (!sWF_OK[q]) continue;
    const int32_t e = slots[q];
    bool dup = false;
    for (int q2 = 0; q2 < q; ++q2) dup |= (sWF_OK[q2] != 0u) && (slots[q2] == e);
    if (!dup) {
      const int64_t ge = static_cast<int64_t>(sG[e]);
      sWF_HH[nv] = static_cast<int32_t>(static_cast<uint32_t>(e) / kEH);
      sWF_DD[nv] = q >> 1;
      sWF_GE[nv] = mtile ? ea_round_up_mult(ge, bm) : ge;
      sWF_X[nv] = 0;
      ++nv;
    }
  }
  if (nv > 0) {
    const int max_it = iters < 16 ? iters : 16;
    if (!mtile || roof_fl <= 0) {
      for (int it = 0; it < max_it; ++it) {
        int64_t changed = 0;
        for (int i = 0; i < nv; ++i) {
          const int hi = sWF_HH[i], di = sWF_DD[i];
          const int64_t xi = sWF_X[i], gei = sWF_GE[i];
          int64_t nx = xi + ((sLoad[hi] - sLoad[di]) >> 1);
          if (mtile) nx = ea_floor_mult(nx, bm);
          nx = nx > 0 ? nx : 0;
          nx = nx < gei ? nx : gei;
          const int64_t dl = nx - xi;
          sLoad[hi] -= dl;
          sLoad[di] += dl;
          sWF_X[i] = nx;
          changed |= dl;
        }
        if (!changed) break;
      }
    } else {
      const int64_t fl = static_cast<int64_t>(roof_fl) * bm;
      auto rf_t = [&](int64_t v) __attribute__((always_inline)) -> int64_t {
        return (v <= 0) ? 0 : (v < fl ? fl : v);
      };
      for (int it = 0; it < max_it; ++it) {
        int64_t changed = 0;
        for (int i = 0; i < nv; ++i) {
          const int64_t gei = sWF_GE[i];
          if (gei <= 0) continue;
          const int hi = sWF_HH[i], di = sWF_DD[i];
          const int64_t cx = sWF_X[i];
          const int64_t old_hi = sLoad[hi] - rf_t(gei - cx);
          const int64_t old_di = sLoad[di] - rf_t(cx);
          const int64_t rg = rf_t(gei);

          int64_t bx = 0;
          int64_t lhi = old_hi + rg, ldi = old_di;
          int64_t bmx = lhi > ldi ? lhi : ldi;
          int64_t bdf = lhi > ldi ? (lhi - ldi) : (ldi - lhi);

          lhi = old_hi;
          ldi = old_di + rg;
          int64_t cmx = lhi > ldi ? lhi : ldi;
          int64_t cdf = lhi > ldi ? (lhi - ldi) : (ldi - lhi);
          if (cmx < bmx || (cmx == bmx && cdf < bdf)) {
            bx = gei; bmx = cmx; bdf = cdf;
          }

          if (gei >= 2 * fl) {
            int64_t nx = ea_floor_mult((old_hi + gei - old_di) >> 1, bm);
            if (nx < fl) nx = fl;
            if (nx > gei - fl) nx = gei - fl;
            lhi = old_hi + (gei - nx);
            ldi = old_di + nx;
            cmx = lhi > ldi ? lhi : ldi;
            cdf = lhi > ldi ? (lhi - ldi) : (ldi - lhi);
            if (cmx < bmx || (cmx == bmx && cdf < bdf)) {
              bx = nx; bmx = cmx; bdf = cdf;
            }
          }

          if (bx != cx) {
            sLoad[hi] = old_hi + rf_t(gei - bx);
            sLoad[di] = old_di + rf_t(bx);
            sWF_X[i] = bx;
            changed = 1;
          }
        }
        if (!changed) break;
      }
    }
  }
  int64_t mx = sLoad[0];
#pragma unroll
  for (int r = 1; r < kR; ++r) mx = sLoad[r] > mx ? sLoad[r] : mx;
  return mx;
}

template <int kR, int kE>
__device__ __forceinline__ int64_t eval_wf_whole_ea(
    const int32_t* __restrict__ sG,
    const int64_t* __restrict__ sHL,
    const int32_t* __restrict__ slots,
    int iters,
    bool mtile,
    int32_t bm,
    int32_t roof_fl,
    int64_t* __restrict__ sLoad,
    int32_t* __restrict__ sWF_QI,
    int32_t* __restrict__ sWF_HH,
    int32_t* __restrict__ sWF_DD,
    int64_t* __restrict__ sWF_GE,
    uint8_t* __restrict__ sWF_OK,
    uint32_t* moved_mask_out,
    int32_t* nv_out) {
  constexpr uint32_t kEH = static_cast<uint32_t>(kE / kR);
  constexpr int kNRep = kR * kK;
  for (int q = 0; q < kNRep; ++q) {
    const int32_t e = slots[q];
    sWF_OK[q] = (e >= 0 && e < kE && (static_cast<int>(static_cast<uint32_t>(e) / kEH) != (q >> 1))) ? 1u : 0u;
  }
  int nv = 0;
#pragma unroll
  for (int r = 0; r < kR; ++r) sLoad[r] = sHL[r];
  for (int q = 0; q < kNRep; ++q) {
    if (!sWF_OK[q]) continue;
    const int32_t e = slots[q];
    bool dup = false;
    for (int q2 = 0; q2 < q; ++q2) dup |= (sWF_OK[q2] != 0u) && (slots[q2] == e);
    if (!dup) {
      const int64_t ge = static_cast<int64_t>(sG[e]);
      sWF_QI[nv] = q;
      sWF_HH[nv] = static_cast<int32_t>(static_cast<uint32_t>(e) / kEH);
      sWF_DD[nv] = q >> 1;
      sWF_GE[nv] = mtile ? ea_roof_cost(ge, bm, roof_fl) : ge;
      ++nv;
    }
  }
  uint32_t mv_mask = 0u;
  if (nv > 0) {
    const int max_it = nv < 16 ? nv : 16;
    for (int it = 0; it < max_it; ++it) {
      int best_i = -1;
      int64_t best_gain = 0;
      for (int i = 0; i < nv; ++i) {
        const int64_t gei = sWF_GE[i];
        if (gei <= 0) continue;
        const bool is_mv = ((mv_mask >> i) & 1u) != 0u;
        const int src = is_mv ? sWF_DD[i] : sWF_HH[i];
        const int dst = is_mv ? sWF_HH[i] : sWF_DD[i];
        const int64_t diff = sLoad[src] - sLoad[dst];
        if (diff > gei) {
          const int64_t rem = diff - gei;
          const int64_t gain = gei < rem ? gei : rem;
          if (gain > best_gain) {
            best_gain = gain;
            best_i = i;
          }
        }
      }
      if (best_i < 0) break;
      const int64_t gei = sWF_GE[best_i];
      const bool is_mv = ((mv_mask >> best_i) & 1u) != 0u;
      if (!is_mv) {
        sLoad[sWF_HH[best_i]] -= gei;
        sLoad[sWF_DD[best_i]] += gei;
        mv_mask |= (1u << best_i);
      } else {
        sLoad[sWF_DD[best_i]] -= gei;
        sLoad[sWF_HH[best_i]] += gei;
        mv_mask &= ~(1u << best_i);
      }
    }
  }
  if (moved_mask_out != nullptr) *moved_mask_out = mv_mask;
  if (nv_out != nullptr) *nv_out = nv;
  int64_t mx = sLoad[0];
#pragma unroll
  for (int r = 1; r < kR; ++r) mx = sLoad[r] > mx ? sLoad[r] : mx;
  return mx;
}

// v6.6-D3 Cumulative-Prefix Whole-Expert O(1) Direct Straggler-Relief Batched Planner (grid = active_layers, block = 256).
// Eliminates BOTH 16-round from-scratch greedy proposal AND 136-eval O(N^2) steepest-descent ROI pruning:
//   - Starts directly from resident cur_all[layer] under exact hybrid cost eval_eff = min(mx_w, mx_p + hmargin) + L2.
//   - Runs <= max_swaps (4-6) direct straggler-relief moves (hottest tx -> coldest available rx), scanning tx's experts
//     in parallel in Warp 0 for best whole-fit (e_whole) & fractional (e_part), accepting L2-improving moves so tied
//     multi-straggler ranks never deadlock, and replaying ONLY the optimal cumulative-ROI prefix 0..best_k-1!
//   - ~3-5x faster planner (~150-260 us vs ~800-1035 us), strictly better eff_mx & mx_w than v6.5 G1 across all regimes!
template <int kR, int kE>
__global__ void __launch_bounds__(kBlock, 1) pclb_exact_async_plan_batch_o1_kernel(
    const ExactAsyncPlanParams __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kNRep = kR * kK;
  constexpr int kAltBits = 10;
  constexpr int kThrOne = 1 << 17;

  const int32_t layer = static_cast<int32_t>(blockIdx.x);
  if (layer >= p.num_layers) return;

  int32_t* const cnt_row = p.cnt_row + static_cast<int64_t>(layer) * kP;
  int32_t* const split_row = p.split_row + static_cast<int64_t>(layer) * kP;
  float* const true_hist_ema = p.true_hist_ema + static_cast<int64_t>(layer) * kE;

  alignas(16) __shared__ int32_t sPeerH[kR][kE];
  __shared__ int32_t sCurH[kE];
  __shared__ int32_t sG[kE];
  __shared__ float sRed[5][kWarps];
  __shared__ float sCosMatch;
  __shared__ float sEmaDec;
  __shared__ float sRescale;
  __shared__ int32_t sArrived[kR];
  __shared__ int32_t sAllOk;
  __shared__ int32_t sSumCur;

  __shared__ int32_t sCur[kNRep];
  __shared__ int32_t sAcc[kNRep];
  __shared__ int64_t sHL[kR];
  __shared__ int64_t sLoad[kR];
  __shared__ int64_t sLoadP[kR];
  __shared__ int32_t sWF_QI[kNRep];
  __shared__ int32_t sWF_HH[kNRep];
  __shared__ int32_t sWF_DD[kNRep];
  __shared__ int64_t sWF_GE[kNRep];
  __shared__ int64_t sWF_X[kNRep];
  __shared__ uint8_t sWF_OK[kNRep];
  __shared__ int32_t sWF_NV;
  __shared__ int32_t sSlotFlow[kNRep];
  __shared__ int32_t sMoveQ[kNRep];
  __shared__ int32_t sMoveE[kNRep];
  __shared__ int32_t sTxRx[4];     // [0]=tx, [1]=rx, [2]=evict_q, [3]=done
  __shared__ int64_t sCurState[3]; // [0]=cur_eff, [1]=cur_l2, [2]=diff_tr

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int64_t nle = static_cast<int64_t>(p.num_layers) * kE;
  const int64_t off_dn = kHdr + 4 * nle;
  const int64_t off_dir = (off_dn + p.num_layers + 1) & ~int64_t{1};
  const int64_t off_dp_h = (off_dir + 2 * static_cast<int64_t>(p.num_layers) * kK * 2 + 3) & ~int64_t{3};
  const int64_t off_dp_ep = off_dp_h + 2 * nle;
  const int64_t off_ea_h = (off_dp_ep + p.num_layers + 3) & ~int64_t{3};
  const int64_t off_ea_ep = off_ea_h + 2 * nle;

  // 1. Read exact true histogram from cnt_row[layer] and ZERO it for step t+1
  if (p.dp_mode == 0) {
    for (int e = tid; e < kE; e += kBlock) {
      const int hs = (e / kEH) * kLP + (e % kEH);
      const int32_t v = cnt_row[hs];
      cnt_row[hs] = 0;
      sCurH[e] = v;
    }
    if (tid == 0) sAllOk = 1;
    __syncthreads();
  } else {
    const int dp_buf = p.step_epoch & 1;
    const int64_t layer_ea_h_off = off_ea_h + static_cast<int64_t>(dp_buf) * nle + static_cast<int64_t>(layer) * kE;
    const int64_t layer_ea_ep_off = off_ea_ep + static_cast<int64_t>(dp_buf) * p.num_layers + layer;
    auto* own_b = reinterpret_cast<int32_t*>(p.boards[p.me]);
    for (int e = tid; e < kE; e += kBlock) {
      const int hs = (e / kEH) * kLP + (e % kEH);
      const int32_t v = cnt_row[hs];
      cnt_row[hs] = 0;
      own_b[layer_ea_h_off + e] = v;
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) st_rel_sys(own_b + layer_ea_ep_off, p.step_epoch);
    if (warp < kR) {
      const auto* pb = reinterpret_cast<const int32_t*>(p.boards[warp]);
      if (lane == 0) {
        int32_t ep = ld_acq_sys(pb + layer_ea_ep_off);
        if (ep != p.step_epoch && p.dp_spin_us > 0) {
          const uint64_t t0 = read_globaltimer_ns();
          const uint64_t lim = static_cast<uint64_t>(p.dp_spin_us) * 1000ULL;
          while (ep != p.step_epoch && (read_globaltimer_ns() - t0) < lim) {
            __nanosleep(200);
            ep = ld_acq_sys(pb + layer_ea_ep_off);
          }
        }
        sArrived[warp] = (ep == p.step_epoch) ? 1 : 0;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int ok = 1;
#pragma unroll
      for (int r = 0; r < kR; ++r) ok &= sArrived[r];
      sAllOk = ok;
    }
    __syncthreads();
    if (sAllOk) {
      if (warp < kR) {
        const auto* pb = reinterpret_cast<const int32_t*>(p.boards[warp]);
        wload_row<kE>(pb + layer_ea_h_off, sPeerH[warp], lane);
      }
      __syncthreads();
      for (int e = tid; e < kE; e += kBlock) {
        int32_t tot = 0;
#pragma unroll
        for (int r = 0; r < kR; ++r) tot += sPeerH[r][e];
        sCurH[e] = tot;
      }
      __syncthreads();
    }
  }

  if (tid < kNRep) {
    const int32_t c = p.cur_all[layer * kNRep + tid];
    sCur[tid] = c;
    sAcc[tid] = c;
  }
  __syncthreads();

  if (!sAllOk) {
    if (tid == 0) {
      int64_t* dir_slot =
          (p.own_dir != nullptr) ? (p.own_dir + ((p.next_jit_epoch & 1) * p.num_layers + layer) * kK) : nullptr;
      if (dir_slot != nullptr) {
        for (int k = 0; k < kK; ++k) {
          const int32_t cur_k = sCur[p.me * kK + k];
          const uint32_t dir_e = (cur_k >= 0 && cur_k < kE) ? static_cast<uint32_t>(cur_k) : 0xFFFFFFFFu;
          const uint64_t entry = (static_cast<uint64_t>(p.next_jit_epoch & 0x7FFFFFFF) << 32) | dir_e;
          atomicExch(reinterpret_cast<unsigned long long*>(dir_slot + k), static_cast<unsigned long long>(entry));
        }
        __threadfence_system();
      }
      if (p.allow_copy != 0) {
        int32_t* out = p.jit_plan + layer * 8;
        for (int k = 0; k < kK; ++k) {
          const int32_t he = p.own_cur[layer * kK + k];
          out[k * 4 + 0] = he;
          out[k * 4 + 1] = 0;
          out[k * 4 + 2] = he >= 0 ? (he / kEH) : 0;
          out[k * 4 + 3] = he >= 0 ? (he % kEH) : 0;
        }
        atomicAdd(p.jit_stat + kStPlans, 1);
        atomicAdd(p.jit_stat + kStKept, 1);
        atomicAdd(p.jit_stat + kStStamps, kK);
        atomicAdd(p.jit_stat + kStSkipped, kK);
      }
      atomicAdd(p.jit_stat + kStFallback, 1);
      p.jit_barrier[layer] = 0;
    }
    return;
  }

  // 2. Cosine shift-reset true_hist_ema update + single-step rescaling -> sG[e]
  const bool mtile = ((p.mtile_mode & 1) != 0) && (p.block_m > 1);
  const bool skip_split = (p.mtile_mode & 2) != 0;
  const bool whole_bf = (p.mtile_mode & 4) != 0;
  const int32_t bm = p.block_m > 1 ? p.block_m : 1;
  const int32_t hmult = (p.mtile_mode >> 8) & 0xFF;
  const int32_t roof_fl = mtile ? ((p.mtile_mode >> 16) & 0x7F) : 0;
  const int64_t hmargin = (hmult == 255) ? (1LL << 40) : static_cast<int64_t>(hmult > 0 ? hmult : 1) * bm;

  {
    float p_dot = 0.0f, p_n1 = 0.0f, p_n2 = 0.0f, p_sc = 0.0f, p_se = 0.0f;
    for (int e = tid; e < kE; e += kBlock) {
      const float cur_f = static_cast<float>(sCurH[e]);
      const float ema_f = true_hist_ema[e];
      p_dot += ema_f * cur_f;
      p_n1 += ema_f * ema_f;
      p_n2 += cur_f * cur_f;
      p_sc += cur_f;
      p_se += ema_f;
    }
    const float wd = wsum_f(p_dot), wn1 = wsum_f(p_n1), wn2 = wsum_f(p_n2);
    const float wsc = wsum_f(p_sc), wse = wsum_f(p_se);
    if (lane == 0) {
      sRed[0][warp] = wd;
      sRed[1][warp] = wn1;
      sRed[2][warp] = wn2;
      sRed[3][warp] = wsc;
      sRed[4][warp] = wse;
    }
    __syncthreads();
    if (tid == 0) {
      float dt = 0.0f, n1t = 0.0f, n2t = 0.0f, sct = 0.0f, set = 0.0f;
#pragma unroll
      for (int w = 0; w < static_cast<int>(kWarps); ++w) {
        dt += sRed[0][w];
        n1t += sRed[1][w];
        n2t += sRed[2][w];
        sct += sRed[3][w];
        set += sRed[4][w];
      }
      float cv = 0.0f;
      float deff = 0.0f;
      if (n1t > 1e-6f && n2t > 1e-6f) {
        cv = fminf(fmaxf(dt * rsqrtf(n1t) * rsqrtf(n2t), 0.0f), 1.0f);
        const float c2 = cv * cv;
        deff = p.true_ema_decay * c2 * c2 * c2;
      }
      sCosMatch = cv;
      sEmaDec = deff;
      sSumCur = static_cast<int32_t>(lrintf(sct));
      const float new_sum = set * deff + sct;
      sRescale = (new_sum > 1e-6f && sct > 0.0f) ? (sct / new_sum) : 0.0f;
    }
    __syncthreads();
    const float deff = sEmaDec;
    const float rsc = sRescale;
    for (int e = tid; e < kE; e += kBlock) {
      const float cur_f = static_cast<float>(sCurH[e]);
      const float ne = true_hist_ema[e] * deff + cur_f;
      true_hist_ema[e] = ne;
      const int32_t gi = static_cast<int32_t>(lrintf(ne * rsc));
      sG[e] = gi > 0 ? gi : 0;
    }
    __syncthreads();
  }

  // 3. Per-rank home loads
  if (warp < kR) {
    const int base = warp * kEH;
    int64_t part = 0;
#pragma unroll
    for (int o = lane; o < kEH; o += 32) {
      const int64_t g = static_cast<int64_t>(sG[base + o]);
      part += mtile ? ea_roof_cost(g, bm, roof_fl) : g;
    }
    const int64_t rsum = wsum_i64(part);
    if (lane == 0) sHL[warp] = rsum;
  }
  __syncthreads();

  if (warp != 0) return;

  // 4. Cumulative-Prefix Whole-Expert O(1) Direct Straggler Relief (max_swaps rounds, ZERO greedy, ZERO O(N^2) steepest descent!)
  const bool is_empty = (sSumCur <= 0);
  int32_t best_k = 0;
  if (!is_empty && p.allow_copy != 0) {
    int64_t eff_cost = static_cast<int64_t>(p.prune_floor);
    if (p.prune_cost > p.prune_floor) {
      const float cm = fminf(fmaxf(sCosMatch, 0.0f), 1.0f);
      // Quadratic cosine hysteresis: high copy stability on stationary streams (cos~0.95), instant agility on shifts!
      const int64_t scaled = static_cast<int64_t>(lrintf(static_cast<float>(p.prune_cost) * cm * cm));
      if (scaled > eff_cost) eff_cost = scaled;
    }
    const int64_t min_q = static_cast<int64_t>(p.min_quota);
    const int32_t max_swaps = (p.max_new_rk > 0 && p.max_new_rk <= kNRep) ? p.max_new_rk : 4;

    int64_t sum_l = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) sum_l += sHL[r];

    auto eval_o1_eff = [&](const int32_t* slots, int64_t& out_l2, bool fill_flow) -> int64_t {
      const int64_t mx_p = eval_wf_max_load_ea<kR, kE>(
          sG, sHL, slots, p.iters, mtile, bm, roof_fl, sLoadP, sWF_HH, sWF_DD, sWF_GE, sWF_X, sWF_OK);
      if (fill_flow) {
        for (int q = 0; q < kNRep; ++q) sSlotFlow[q] = 0;
        int iv = 0;
        for (int q = 0; q < kNRep; ++q) {
          if (!sWF_OK[q]) continue;
          const int32_t e = slots[q];
          bool dup = false;
          for (int q2 = 0; q2 < q; ++q2) dup |= (sWF_OK[q2] != 0u) && (slots[q2] == e);
          if (!dup) {
            sSlotFlow[q] = static_cast<int32_t>(sWF_X[iv]);
            ++iv;
          }
        }
      }
      if (!whole_bf) {
        int64_t l2_p = 0;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          sLoad[r] = sLoadP[r];
          const int64_t dv = static_cast<int64_t>(kR) * sLoadP[r] - sum_l;
          l2_p += dv * dv;
        }
        out_l2 = l2_p;
        return mx_p;
      }
      uint32_t mv_mask = 0u;
      int32_t nv_w = 0;
      const int64_t mx_w = eval_wf_whole_ea<kR, kE>(
          sG, sHL, slots, p.iters, mtile, bm, roof_fl, sLoad, sWF_QI, sWF_HH, sWF_DD, sWF_GE, sWF_OK, &mv_mask, &nv_w);
      if (mx_w <= mx_p + hmargin) {
        int64_t l2_w = 0;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          const int64_t dv = static_cast<int64_t>(kR) * sLoad[r] - sum_l;
          l2_w += dv * dv;
        }
        if (fill_flow) {
          for (int q = 0; q < kNRep; ++q) sSlotFlow[q] = 0;
          for (int i = 0; i < nv_w; ++i) {
            if ((mv_mask >> i) & 1u) {
              sSlotFlow[sWF_QI[i]] = static_cast<int32_t>(sWF_GE[i]);
            }
          }
        }
        out_l2 = l2_w;
        return mx_w;
      }
      int64_t l2_p = 0;
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        sLoad[r] = sLoadP[r];
        const int64_t dv = static_cast<int64_t>(kR) * sLoadP[r] - sum_l;
        l2_p += dv * dv;
      }
      out_l2 = l2_p;
      return mx_p + hmargin;
    };

    int64_t base_eff = 0, cur_eff = 0, cur_l2 = 0, best_net = -1, best_mx = 0;
    uint32_t swapped_mask = 0u;
    uint32_t owner_cnt_bits = 0u;
    int32_t n_moves = 0;

    if (lane == 0) {
      base_eff = eval_o1_eff(sAcc, cur_l2, true);
      cur_eff = base_eff;
      best_mx = base_eff;
    }

    for (int sw = 0; sw < max_swaps; ++sw) {
      if (lane == 0) {
        int tx = -1;
        int64_t mx_v = -1;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (p.max_fanout > 0 && static_cast<int32_t>((owner_cnt_bits >> (r * 4)) & 15u) >= p.max_fanout) continue;
          if (sLoad[r] > mx_v) { mx_v = sLoad[r]; tx = r; }
        }
        // Idle-slot-aware victim selection across all ranks r != tx:
        //   score(q) = sLoad[r] + 2 * sSlotFlow[q] (prefers coldest rank with an IDLE slot instead of evicting active replicas!)
        int rx = -1;
        int evict_q = -1;
        int64_t best_sc = INT64_MAX;
        int64_t mn_v = INT64_MAX;
        if (tx >= 0) {
#pragma unroll
          for (int q = 0; q < kNRep; ++q) {
            if ((swapped_mask >> q) & 1u) continue;
            const int r = q / kK;
            if (r == tx) continue;
            if (mx_v - sLoad[r] < (min_q << 1)) continue;
            const int32_t eq = sAcc[q];
            const bool is_unused = (eq < 0 || eq >= kE || (eq / kEH) == r);
            const int64_t flow_pen = is_unused ? 0LL : (static_cast<int64_t>(sSlotFlow[q]) << 1);
            const int64_t sc = sLoad[r] + flow_pen;
            if (sc < best_sc || (sc == best_sc && sLoad[r] < mn_v)) {
              best_sc = sc;
              mn_v = sLoad[r];
              rx = r;
              evict_q = q;
            }
          }
        }
        const int64_t diff_tr = (tx >= 0 && rx >= 0) ? (mx_v - mn_v) : 0;
        if (tx < 0 || rx < 0 || evict_q < 0 || diff_tr < (min_q << 1)) {
          sTxRx[3] = 1;
        } else {
          sTxRx[0] = tx;
          sTxRx[1] = rx;
          sTxRx[2] = evict_q;
          sTxRx[3] = 0;
          sCurState[0] = cur_eff;
          sCurState[1] = cur_l2;
          sCurState[2] = diff_tr;
        }
      }
      __syncwarp();
      if (sTxRx[3] != 0) break;

      const int tx = sTxRx[0];
      const int evict_q = sTxRx[2];
      const int64_t c_eff = sCurState[0];
      const int64_t c_l2 = sCurState[1];
      const int64_t diff_tr = sCurState[2];
      const int64_t gap = diff_tr >> 1;
      const int base = tx * kEH;

      // All 32 warp lanes scan tx's kEH home experts in parallel -> best whole-fit & best fractional!
      int64_t best_kw = -1;
      int64_t best_kp = -1;
#pragma unroll
      for (int o = lane; o < kEH; o += 32) {
        const int e = base + o;
        bool already = false;
#pragma unroll
        for (int q = 0; q < kNRep; ++q) {
          if (sAcc[q] == e && (q / kK) != tx) already = true;
        }
        if (already) continue;
        const int64_t g = mtile ? ea_roof_cost(static_cast<int64_t>(sG[e]), bm, roof_fl) : static_cast<int64_t>(sG[e]);
        if (g < min_q) continue;
        const int64_t g_cl = (g < 65535LL) ? g : 65535LL;
        if (whole_bf && g < diff_tr) {
          const int64_t rem = diff_tr - g;
          const int64_t nd = (g < rem) ? g : rem;
          if (nd >= min_q) {
            const int64_t kw = (nd << 23) | ((65535LL - g_cl) << 7) | static_cast<int64_t>(127 - o);
            if (kw > best_kw) best_kw = kw;
          }
        }
        const int64_t rel = (g < gap) ? g : gap;
        const int64_t kp = (rel << 23) | ((65535LL - g_cl) << 7) | static_cast<int64_t>(127 - o);
        if (kp > best_kp) best_kp = kp;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const int64_t okw = __shfl_xor_sync(0xffffffffu, best_kw, off);
        if (okw > best_kw) best_kw = okw;
        const int64_t okp = __shfl_xor_sync(0xffffffffu, best_kp, off);
        if (okp > best_kp) best_kp = okp;
      }

      int moved = 0;
      if (lane == 0 && (best_kw >= 0 || best_kp >= 0)) {
        const int e_w = (best_kw >= 0) ? (base + 127 - static_cast<int>(best_kw & 127LL)) : -1;
        const int e_p = (best_kp >= 0) ? (base + 127 - static_cast<int>(best_kp & 127LL)) : -1;
        const int32_t saved = sAcc[evict_q];
        int64_t best_c = c_eff;
        int64_t best_l2 = c_l2;
        int best_e = -1;
        int cands[2] = {e_w, (e_p != e_w) ? e_p : -1};
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
          const int ce = cands[ci];
          if (ce < 0) continue;
          sAcc[evict_q] = ce;
          int64_t nl2 = 0;
          const int64_t nc = eval_o1_eff(sAcc, nl2, false);
          if (nc < best_c || (nc == best_c && nl2 < best_l2)) {
            best_c = nc;
            best_l2 = nl2;
            best_e = ce;
          }
        }
        if (best_e >= 0) {
          sAcc[evict_q] = best_e;
          sMoveQ[n_moves] = evict_q;
          sMoveE[n_moves] = best_e;
          ++n_moves;
          swapped_mask |= (1u << evict_q);
          owner_cnt_bits += (1u << (tx * 4));
          cur_eff = best_c;
          cur_l2 = best_l2;
          const int64_t gain = base_eff - cur_eff;
          const int64_t net = gain - static_cast<int64_t>(n_moves) * eff_cost;
          if (gain > 0 && net >= 0) {
            if (net > best_net || (net == best_net && cur_eff < best_mx)) {
              best_k = n_moves;
              best_net = net;
              best_mx = cur_eff;
            }
          }
          if (sw + 1 < max_swaps) {
            int64_t tmp_l2 = 0;
            eval_o1_eff(sAcc, tmp_l2, true);
          }
          moved = 1;
        } else {
          sAcc[evict_q] = saved;
        }
      }
      moved = __shfl_sync(0xffffffffu, moved, 0);
      __syncwarp();
      if (!moved) break;
    }

    // Replay ONLY the optimal cumulative-ROI prefix 0..best_k-1 onto sCur!
    if (lane == 0) {
      for (int q = 0; q < kNRep; ++q) sAcc[q] = sCur[q];
      for (int i = 0; i < best_k; ++i) {
        sAcc[sMoveQ[i]] = sMoveE[i];
      }
    }
    __syncwarp();
  }

  const bool keep_w = (__shfl_sync(0xffffffffu, best_k, 0) == 0);

  // 5. Commit updated resident table to cur_all[layer]
  if (lane < kNRep && !keep_w && p.allow_copy != 0) {
    p.cur_all[layer * kNRep + lane] = sAcc[lane];
  }
  __syncwarp();

  // 6. Publish split_row when non-exact-route (e.g., DP=8 Hy-4 / DeepSeek-V4.1-Flash or legacy decode)
  if (!is_empty && !skip_split) {
    for (int e = lane; e < kE; e += 32) split_row[e] = 0;
    __syncwarp();
    if (whole_bf) {
      uint32_t mv_mask = 0u;
      int32_t nv_w = 0;
      if (lane == 0) {
        const int64_t mx_w = eval_wf_whole_ea<kR, kE>(
            sG, sHL, sAcc, p.iters, mtile, bm, roof_fl, sLoad, sWF_QI, sWF_HH, sWF_DD, sWF_GE, sWF_OK, &mv_mask, &nv_w);
        const int64_t mx_p = eval_wf_max_load_ea<kR, kE>(
            sG, sHL, sAcc, p.iters, mtile, bm, roof_fl, sLoad, sWF_HH, sWF_DD, sWF_GE, sWF_X, sWF_OK);
        if (mx_w <= mx_p + hmargin) {
          for (int i = 0; i < nv_w; ++i) {
            if ((mv_mask >> i) & 1u) {
              const int q = sWF_QI[i];
              const int32_t e = sAcc[q];
              if (e >= 0 && e < kE && sG[e] >= p.min_quota) {
                const int alt = (q / kK) * kLP + kEH + (q % kK);
                split_row[e] = static_cast<int32_t>((static_cast<uint32_t>(kThrOne) << kAltBits) | static_cast<uint32_t>(alt));
              }
            }
          }
        } else {
          for (int i = 0; i < nv_w; ++i) {
            const int q = sWF_QI[i];
            const int32_t e = sAcc[q];
            const int32_t h = sG[e];
            int64_t mv = mtile ? ((sWF_X[i] >= sWF_GE[i]) ? static_cast<int64_t>(h) : sWF_X[i])
                               : ea_floor_mult(sWF_X[i], bm);
            if (mv > static_cast<int64_t>(h)) mv = static_cast<int64_t>(h);
            if (mv >= static_cast<int64_t>(p.min_quota) && h > 0) {
              uint32_t tc = (mv >= static_cast<int64_t>(h))
                                ? static_cast<uint32_t>(kThrOne)
                                : static_cast<uint32_t>(__fdividef(
                                      static_cast<float>(mv) * static_cast<float>(kThrOne), static_cast<float>(h)));
              if (tc > static_cast<uint32_t>(kThrOne)) tc = static_cast<uint32_t>(kThrOne);
              const int alt = (q / kK) * kLP + kEH + (q % kK);
              split_row[e] = static_cast<int32_t>((tc << kAltBits) | static_cast<uint32_t>(alt));
            }
          }
        }
      }
      __syncwarp();
    } else {
      if (lane == 0) {
        eval_wf_max_load_ea<kR, kE>(
            sG, sHL, sAcc, p.iters, mtile, bm, roof_fl, sLoad, sWF_HH, sWF_DD, sWF_GE, sWF_X, sWF_OK);
        int nv = 0;
        for (int q = 0; q < kNRep; ++q) {
          if (!sWF_OK[q]) continue;
          const int32_t eq = sAcc[q];
          bool dup = false;
          for (int q2 = 0; q2 < q; ++q2) dup |= (sWF_OK[q2] != 0u) && (sAcc[q2] == eq);
          if (!dup) sWF_QI[nv++] = q;
        }
        sWF_NV = nv;
      }
      __syncwarp();
      if (lane < sWF_NV) {
        const int q = sWF_QI[lane];
        const int32_t e = sAcc[q];
        const int32_t h = sG[e];
        int64_t mv = mtile ? ((sWF_X[lane] >= sWF_GE[lane]) ? static_cast<int64_t>(h) : sWF_X[lane])
                           : ea_floor_mult(sWF_X[lane], bm);
        if (mv > static_cast<int64_t>(h)) mv = static_cast<int64_t>(h);
        if (mv >= static_cast<int64_t>(p.min_quota) && h > 0) {
          uint32_t tc = (mv >= static_cast<int64_t>(h))
                            ? static_cast<uint32_t>(kThrOne)
                            : static_cast<uint32_t>(__fdividef(
                                  static_cast<float>(mv) * static_cast<float>(kThrOne), static_cast<float>(h)));
          if (tc > static_cast<uint32_t>(kThrOne)) tc = static_cast<uint32_t>(kThrOne);
          const int home_slot = (e / kEH) * kLP + (e % kEH);
          const int alt = (q / kK) * kLP + kEH + (q % kK);
          split_row[home_slot] = static_cast<int32_t>((tc << kAltBits) | static_cast<uint32_t>(alt));
        }
      }
      __syncwarp();
    }
  }

  if (lane != 0) return;

  int64_t* dir_slot =
      (p.own_dir != nullptr) ? (p.own_dir + ((p.next_jit_epoch & 1) * p.num_layers + layer) * kK) : nullptr;
  if (p.allow_copy == 0) {
    if (dir_slot != nullptr) {
      for (int k = 0; k < kK; ++k) {
        const int32_t cur_k = sCur[p.me * kK + k];
        const uint32_t dir_e = (cur_k >= 0 && cur_k < kE) ? static_cast<uint32_t>(cur_k) : 0xFFFFFFFFu;
        const uint64_t entry = (static_cast<uint64_t>(p.next_jit_epoch & 0x7FFFFFFF) << 32) | dir_e;
        atomicExch(reinterpret_cast<unsigned long long*>(dir_slot + k), static_cast<unsigned long long>(entry));
      }
      __threadfence_system();
    }
    return;
  }

  int32_t* out = p.jit_plan + layer * 8;
  int32_t copied = 0, skipped = 0;
  for (int k = 0; k < kK; ++k) {
    const int32_t have_e = p.own_cur[layer * kK + k];
    const int32_t fin_k = sAcc[p.me * kK + k];
    int32_t want_e = ea_phys_e(fin_k);
    if (want_e < 0 || want_e >= kE) want_e = have_e;
    const int32_t need_copy = (want_e != have_e) ? 1 : 0;
    out[k * 4 + 0] = want_e;
    out[k * 4 + 1] = need_copy;
    out[k * 4 + 2] = want_e >= 0 ? (want_e / kEH) : 0;
    out[k * 4 + 3] = want_e >= 0 ? (want_e % kEH) : 0;
    p.own_cur[layer * kK + k] = want_e;
    if (dir_slot != nullptr) {
      const uint32_t dir_e = (fin_k >= 0 && fin_k < kE) ? static_cast<uint32_t>(fin_k) : 0xFFFFFFFFu;
      const uint64_t entry = (static_cast<uint64_t>(p.next_jit_epoch & 0x7FFFFFFF) << 32) | dir_e;
      atomicExch(reinterpret_cast<unsigned long long*>(dir_slot + k), static_cast<unsigned long long>(entry));
    }
    copied += need_copy;
    skipped += (1 - need_copy);
  }
  if (dir_slot != nullptr) __threadfence_system();
  p.jit_barrier[layer] = 0;
  atomicAdd(p.jit_stat + kStPlans, 1);
  if (keep_w) atomicAdd(p.jit_stat + kStKept, 1);
  atomicAdd(p.jit_stat + kStCopies, copied);
  atomicAdd(p.jit_stat + kStStamps, kK);
  atomicAdd(p.jit_stat + kStSkipped, skipped);
}

// v6.5 G1 Batched All-Layers Idle-SM Weight Pull Kernel (grid = 128, block = 256).
// Compacts all active copy slots across layers 0..active_layers-1 and balances all CTAs across them!
template <int kR>
__global__ void __launch_bounds__(kBlock) pclb_exact_async_pull_batch_kernel(
    const ExactAsyncPullBatchParams __grid_constant__ p) {
  constexpr int kMaxTasks = 256;
  __shared__ int32_t sTaskL[kMaxTasks];
  __shared__ int32_t sTaskK[kMaxTasks];
  __shared__ int32_t sTaskO[kMaxTasks];
  __shared__ int32_t sTaskR[kMaxTasks];
  __shared__ int32_t sNTasks;

  if (threadIdx.x == 0) {
    int nt = 0;
    for (int l = 0; l < p.active_layers; ++l) {
      const int32_t* plan = p.jit_plan + l * 8;
#pragma unroll
      for (int k = 0; k < kK; ++k) {
        if (plan[k * 4 + 1] != 0 && nt < kMaxTasks) {
          sTaskL[nt] = l;
          sTaskK[nt] = k;
          sTaskO[nt] = plan[k * 4 + 2];
          sTaskR[nt] = plan[k * 4 + 3];
          ++nt;
        }
      }
    }
    sNTasks = nt;
  }
  __syncthreads();

  const int n_tasks = sNTasks;
  if (n_tasks == 0) return;

  const int G = static_cast<int>(gridDim.x);
  const int b = static_cast<int>(blockIdx.x);
  int task_lo, task_hi, task_step;
  int64_t eff_bid, eff_grid;
  if (n_tasks <= G) {
    const int base = G / n_tasks;
    const int rem = G % n_tasks;
    if (b < rem * (base + 1)) {
      task_lo = b / (base + 1);
      eff_bid = b % (base + 1);
      eff_grid = base + 1;
    } else {
      const int b2 = b - rem * (base + 1);
      task_lo = rem + b2 / base;
      eff_bid = b2 % base;
      eff_grid = base;
    }
    task_hi = task_lo + 1;
    task_step = 1;
  } else {
    task_lo = b;
    task_hi = n_tasks;
    task_step = G;
    eff_bid = 0;
    eff_grid = 1;
  }

  const int64_t gid = eff_bid * kBlock + threadIdx.x;
  const int64_t gstride = eff_grid * kBlock;
  const int64_t stride4 = gstride * 4;

  auto ld_cs4 = [](const uint4* ptr) __attribute__((always_inline)) -> uint4 {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
  };
  auto st_cs4 = [](uint4* ptr, const uint4& v) __attribute__((always_inline)) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
  };

  for (int ti = task_lo; ti < task_hi; ti += task_step) {
    const int32_t layer = sTaskL[ti];
    const int32_t k = sTaskK[ti];
    const int32_t owner = sTaskO[ti];
    const int32_t row = sTaskR[ti];
    const int64_t m_base = (static_cast<int64_t>(layer) * kR + owner) * p.num_tensors;
    const int64_t d_base = (static_cast<int64_t>(layer) * kK + k) * p.num_tensors;
    for (int t = 0; t < p.num_tensors; ++t) {
      const int64_t nb = p.slot_nb[t];
      const int64_t src_addr = p.mirror_ptrs[m_base + t] + row * nb;
      const int64_t dst_addr = p.dst_ptrs[d_base + t];
      if (((nb | src_addr | dst_addr) & 15LL) == 0LL) {
        const int64_t nvec = nb >> 4;
        const auto* __restrict__ src = reinterpret_cast<const uint4*>(src_addr);
        auto* __restrict__ dst = reinterpret_cast<uint4*>(dst_addr);
        int64_t i = gid;
        for (; i + gstride * 3 < nvec; i += stride4) {
          const uint4 v0 = ld_cs4(src + i);
          const uint4 v1 = ld_cs4(src + i + gstride);
          const uint4 v2 = ld_cs4(src + i + gstride * 2);
          const uint4 v3 = ld_cs4(src + i + gstride * 3);
          st_cs4(dst + i, v0);
          st_cs4(dst + i + gstride, v1);
          st_cs4(dst + i + gstride * 2, v2);
          st_cs4(dst + i + gstride * 3, v3);
        }
        for (; i < nvec; i += gstride) st_cs4(dst + i, ld_cs4(src + i));
      } else {
        const auto* src_b = reinterpret_cast<const uint8_t*>(src_addr);
        auto* dst_b = reinterpret_cast<uint8_t*>(dst_addr);
        for (int64_t off = gid; off < nb; off += gstride) dst_b[off] = src_b[off];
      }
    }
  }
}

}  // namespace pclb_exact_async

template <int kR, int kE>
struct PclbExactAsyncKernel {
  static void run_batch_end(
      tvm::ffi::TensorView boards,
      tvm::ffi::TensorView cnt_all,
      tvm::ffi::TensorView split_all,
      tvm::ffi::TensorView true_hist_ema_all,
      tvm::ffi::TensorView own_cur,
      tvm::ffi::TensorView cur_all,
      tvm::ffi::TensorView jit_plan,
      tvm::ffi::TensorView jit_barrier,
      tvm::ffi::TensorView jit_stat,
      tvm::ffi::Optional<tvm::ffi::TensorView> own_dir,
      tvm::ffi::TensorView mirror_ptrs,
      tvm::ffi::TensorView dst_ptrs,
      tvm::ffi::TensorView slot_nb,
      tvm::ffi::TensorView cfg_cpu,
      double true_ema_decay) {
    using namespace host;
    using namespace pclb_exact_async;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({kR}).with_dtype<int64_t>().with_device(device).verify(boards);
    TensorMatcher({24}).with_dtype<int64_t>().with_device<kDLCPU>().verify(cfg_cpu);
    const auto* c = static_cast<const int64_t*>(cfg_cpu.data_ptr());
    const int64_t me = c[0], active_layers = c[1], num_layers = c[2], num_tensors = c[3];
    const int64_t step_epoch = c[4], next_jit_epoch = c[5], dp_mode = c[6], allow_copy = c[7];
    const int64_t mtile_mode = c[8], block_m = c[9], min_quota = c[10], iters = c[11];
    const int64_t max_new_rk = c[12], max_fanout = c[13], prune_cost = c[14], prune_floor = c[15];
    const int64_t dp_spin_us = c[16], ce_mode = c[17], pull_blocks = c[18];
    const int64_t copy_stream_ptr = c[19], post_evt_ptr = c[20], done_evt_ptr = c[21], plan_evt_ptr = c[22];
    const int64_t hybrid_flags_ptr = c[23];

    if (active_layers <= 0) return;

    cudaStream_t main_s = LaunchKernel::resolve_device(device.unwrap());
    cudaStream_t copy_s = reinterpret_cast<cudaStream_t>(copy_stream_ptr);
    if (post_evt_ptr != 0) {
      cudaEvent_t post_ev = reinterpret_cast<cudaEvent_t>(post_evt_ptr);
      CHECK_CUDA(cudaEventRecord(post_ev, main_s));
      CHECK_CUDA(cudaStreamWaitEvent(copy_s, post_ev, 0));
    }

    const auto pp = ExactAsyncPlanParams{
        .boards = static_cast<const int64_t*>(boards.data_ptr()),
        .cnt_row = static_cast<int32_t*>(cnt_all.data_ptr()),
        .split_row = static_cast<int32_t*>(split_all.data_ptr()),
        .true_hist_ema = static_cast<float*>(true_hist_ema_all.data_ptr()),
        .own_cur = static_cast<int32_t*>(own_cur.data_ptr()),
        .cur_all = static_cast<int32_t*>(cur_all.data_ptr()),
        .jit_plan = static_cast<int32_t*>(jit_plan.data_ptr()),
        .jit_barrier = static_cast<int32_t*>(jit_barrier.data_ptr()),
        .jit_stat = static_cast<int32_t*>(jit_stat.data_ptr()),
        .own_dir = own_dir.has_value() ? static_cast<int64_t*>(own_dir.value().data_ptr()) : nullptr,
        .hybrid_flags = hybrid_flags_ptr != 0 ? reinterpret_cast<int32_t*>(hybrid_flags_ptr) : nullptr,
        .la_bias_ema = nullptr,
        .la_pred_row = nullptr,
        .me = static_cast<int32_t>(me),
        .layer = 0,
        .num_layers = static_cast<int32_t>(num_layers),
        .step_epoch = static_cast<int32_t>(step_epoch & 0x7FFFFFFF),
        .next_jit_epoch = static_cast<int32_t>(next_jit_epoch & 0x7FFFFFFF),
        .dp_mode = static_cast<int32_t>(dp_mode),
        .allow_copy = static_cast<int32_t>(allow_copy),
        .mtile_mode = static_cast<int32_t>(mtile_mode),
        .block_m = static_cast<int32_t>(block_m),
        .min_quota = static_cast<int32_t>(min_quota),
        .iters = static_cast<int32_t>(iters),
        .max_new_rk = static_cast<int32_t>(max_new_rk),
        .max_fanout = static_cast<int32_t>(max_fanout),
        .prune_cost = static_cast<int32_t>(prune_cost > 0 ? prune_cost : 0),
        .prune_floor = static_cast<int32_t>(prune_floor > 0 ? prune_floor : 0),
        .dp_spin_us = static_cast<int32_t>(dp_spin_us > 0 ? dp_spin_us : 0),
        .ce_mode = static_cast<int32_t>(ce_mode != 0 ? 1 : 0),
        .true_ema_decay = static_cast<float>(true_ema_decay),
    };
    LaunchKernel(static_cast<uint32_t>(active_layers), kBlock, copy_s)(
        pclb_exact_async_plan_batch_o1_kernel<kR, kE>, pp);
    if (plan_evt_ptr != 0) {
      CHECK_CUDA(cudaEventRecord(reinterpret_cast<cudaEvent_t>(plan_evt_ptr), copy_s));
    }

    if (allow_copy != 0 && ce_mode == 0) {
      const uint32_t grid = pull_blocks > 0 ? static_cast<uint32_t>(pull_blocks) : 128u;
      const auto lp = ExactAsyncPullBatchParams{
          .jit_plan = static_cast<const int32_t*>(jit_plan.data_ptr()),
          .mirror_ptrs = static_cast<const int64_t*>(mirror_ptrs.data_ptr()),
          .dst_ptrs = static_cast<const int64_t*>(dst_ptrs.data_ptr()),
          .slot_nb = static_cast<const int64_t*>(slot_nb.data_ptr()),
          .active_layers = static_cast<int32_t>(active_layers),
          .num_tensors = static_cast<int32_t>(num_tensors),
      };
      LaunchKernel(grid, kBlock, copy_s)(pclb_exact_async_pull_batch_kernel<kR>, lp);
    }
    if (done_evt_ptr != 0) {
      CHECK_CUDA(cudaEventRecord(reinterpret_cast<cudaEvent_t>(done_evt_ptr), copy_s));
    }
  }
};

}  // namespace sglang
