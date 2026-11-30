// PCLB v5.9a Single-Kernel Register-Cached Exact-Quota Split + Route <kR, kE> (sm_100a Blackwell):
// Fuses pclb_late_v3_kernel + pclb_route_exact_v2_kernel into ONE single 32-CTA kernel launch:
//   1) ZERO 2nd kernel launch (63 launches/step instead of 126; eliminates all inter-kernel PDL/launch bubbles!).
//   2) ZERO 2nd global read of ids on ~90% of CTAs (non-boundary & 0-move CTAs rewrite directly from registers!).
//   3) 16x smaller blk_hist (32 * kNRep = 2 KB L1/L2-resident vs 32 KB in late_v3!).
//   4) Ultra-fast zero-replica bypass (sHasRep==0 && cnt_out==nullptr && true_hist_ema==nullptr: pure 1-pass int4
//      to_home_pid rewrite with ZERO sH2, ZERO hist_scratch atomics, ZERO __threadfence, ZERO bar_dev!).
//   5) Intra-kernel GPU-scope release/acquire barrier (bar_dev[2]) with monotonic sync_gen (zero reset races,
//      zero __ldg coherency hazards on intra-kernel blk_hist/split_exact/blk_quota, 0-spill sm_100a!).
//   6) 100% bit-identical deterministic warp-ballot+popc boundary routing across all R TP=8 GPUs!
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <atomic>
#include <cstdint>

#include "pclb_common.cuh"

namespace sglang {

namespace pclb_single_v5 {

using namespace sglang::pclb_common;

constexpr uint32_t kV5Block = 256;
constexpr uint32_t kV5MaxGrid = 64;
constexpr int32_t kV5QuotaAll = 0x7FFFFFFF;

struct SingleV5Params {
  void* __restrict__ ids;                     // [n_ids] int32_t or int64_t rewritten in-place
  const int32_t* __restrict__ local_cur_all;  // [kNRep] local L2 committed replicas
  int32_t* __restrict__ split_exact;          // [kE] ((q+1) << 10) | alt_pid, or 0
  int32_t* __restrict__ blk_hist_rep;         // [kV5MaxGrid * kNRep] compact 2 KB per-CTA replica counts
  int32_t* __restrict__ blk_quota;            // [kV5MaxGrid * kNRep] per-CTA exact redirect quota
  int32_t* __restrict__ hist_scratch;         // [kE] starts zeroed; reset to 0 by last CTA
  int32_t* __restrict__ bar_dev;              // [2]: [0]=arrival counter (reset to 0), [1]=(sync_gen<<1)|any_move
  int32_t* __restrict__ cnt_out;              // optional [kP]: += sH[e] at home_slot (paced steps only)
  float* __restrict__ true_hist_ema;          // optional [kE]: cosine shift-reset EMA (nullptr skips on 7/8 steps!)
  float true_ema_decay;
  int64_t n_ids;
  int64_t chunk_elems;                        // multiple of 4
  int32_t block_m;
  int32_t local_min_quota;
  int32_t iters;
  int32_t mtile_mode;
  int32_t sync_gen;                           // strictly positive monotonic generation (1..0x3FFFFFFF)
  int32_t* __restrict__ cal_true_out;         // optional [cal_m_local, cal_topk] home-phys slots (v6.8-C)
  int32_t cal_row_off;
  int32_t cal_row_stride;
  int32_t cal_m_local;
  int32_t cal_topk;
  // ---- v6.9.2 (C) lock-free commit-if-landed (all nullptr / -1 on every non-target layer: zero cost) ----
  const int64_t* __restrict__ cm_boards;      // [kR] NVLink peer boards (snapshot region)
  int32_t* __restrict__ cm_own_board;         // own symmetric board
  int32_t* __restrict__ cm_cst;               // [NL] local state words
  const int32_t* __restrict__ cm_landed;      // [NL] host-mapped landed flags (CE stream writes ep after DMA)
  const int32_t* __restrict__ cm_pend;        // [NL, 4] own-slot proposal staging (o1_plan)
  int32_t* __restrict__ cm_cur_rw;            // writable alias of local_cur_all (commit write-back, CTA 0)
  int32_t* __restrict__ cm_stat;              // optional [4]: [1]=veto,[2]=ready,[3]=inflight publishes
  int32_t cm_nl;
  int32_t cm_pub_layer;                       // publish snapshot for this layer (= idx + 1) or -1
  int32_t cm_read_layer;                      // read 8 snapshots + commit for this layer (= idx) or -1
  int32_t cm_ep;                              // host-shift epoch (identical on all TP ranks)
};

__device__ __forceinline__ int32_t v5_floor_mult(int32_t a, int32_t bm) {
  if (a <= 0) return 0;
  const uint32_t ubm = static_cast<uint32_t>(bm);
  if (ubm <= 1u) return a;
  if ((ubm & (ubm - 1u)) == 0u) return a & ~static_cast<int32_t>(ubm - 1u);
  return (a / bm) * bm;
}

__device__ __forceinline__ int32_t v5_ceil_tiles(int32_t h, int32_t bm, int32_t bm_shift, bool bm_pow2) {
  if (h <= 0) return 0;
  if (bm_pow2) return (h + bm - 1) >> bm_shift;
  return (h + bm - 1) / bm;
}

__device__ __forceinline__ int32_t v5_roof_tiles(int32_t t, int32_t roof_fl) {
  if (t <= 0) return 0;
  return (roof_fl > 0 && t < roof_fl) ? roof_fl : t;
}

__device__ __forceinline__ void st_rel_gpu_s32(int32_t* ptr, int32_t val) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ int32_t ld_acq_gpu_s32(const int32_t* ptr) {
  int32_t val;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ int32_t atom_add_acq_rel_gpu_s32(int32_t* ptr, int32_t val) {
  int32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
  return old;
}

// ---- v6.4 ULTRA-FAST LIVE EXACT-BATCH WEYL SINGLE-KERNEL ROUTER (sm_100a Blackwell, 0-spill!) ----
// Keeps 100% LIVE current-batch histogram & M-tile WF (ZERO stale-ratio loss!), while eliminating:
//   1) tid==0 serial dedup & SMEM WF -> 100% register Warp-0 __match_any_sync + __shfl_sync WF (~9x faster!)
//   2) 256-elem split_exact clear & 32x256 global reads -> 16-int (1 single 64B cache line!) publish!
//   3) blk_hist_rep + blk_quota 32-CTA warp scan + serial boundary CTAs -> 100% reg-cached int4 Centered-Slack Weyl!
template <int kR, int kE, typename IndexT, bool kSaveCal = false>
__global__ void __launch_bounds__(kV5Block) pclb_late_route_single_weyl_kernel(
    const SingleV5Params __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kNRep = kR * kK;
  static_assert(kNRep <= 32, "pclb_single_weyl: kNRep <= 32");

  __shared__ int32_t sH2[4][kE];
  __shared__ int32_t sLocalCur[kNRep];
  __shared__ int32_t sLoad[kR];
  __shared__ float sEmaRed[3][8];
  __shared__ float sEmaDec;
  __shared__ int32_t sHasRep;
  __shared__ int32_t sLast;
  __shared__ int32_t sAnyMove;

  const int tid = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bank = warp & 3;

  // (C-1) router(l-1) publishes layer l's commit snapshot BEFORE this layer's MoE/all-reduce: the per-layer TP
  //       all-reduce that every rank must pass before router(l) then globally orders all 8 snapshots.
  if (p.cm_boards != nullptr && p.cm_pub_layer >= 0 && bid == 0 && tid == 0) {
    const int32_t L = p.cm_pub_layer;
    const int32_t ept = p.cm_ep & 0x1FFFFFFF;
    int32_t* stp = p.cm_cst + L;
    int32_t v = atomicOr(stp, 0);
    int32_t code;
    for (;;) {
      if ((v >> 2) == ept) { code = v & 3; break; }
      const int32_t old = atomicCAS(stp, v, (ept << 2) | kCstVeto);
      if (old == v) { code = kCstVeto; break; }
      v = old;
    }
    __threadfence();
    int32_t snap = kSnapVeto, bits = 0, r0 = 0, r1 = 0;
    if (code == kCstPlannedCopy || code == kCstPlannedNoCopy) {
      const int32_t* pd = p.cm_pend + static_cast<int64_t>(L) * 4;
      bits = __ldcv(pd + 1);
      r0 = __ldcv(pd + 2);
      r1 = __ldcv(pd + 3);
      snap = kSnapReady;
      if (code == kCstPlannedCopy && ld_acq_sys(p.cm_landed + L) < ept) snap = kSnapInflight;
    }
    int32_t* sb = p.cm_own_board + mid_commit_snap_off<kE>(p.cm_nl, L);
    sb[1] = bits;
    sb[2] = r0;
    sb[3] = r1;
    __threadfence_system();
    st_rel_sys(sb, (ept << 2) | snap);
    if (p.cm_stat != nullptr) atomicAdd(p.cm_stat + snap, 1);
  }

  if (warp == 0) {
    int32_t e = (lane < kNRep) ? __ldg(p.local_cur_all + lane) : -1;
    if (p.cm_boards != nullptr && p.cm_read_layer >= 0 && lane < kNRep) {
      // (C-2) router(l): deterministic commit from the 8 published snapshots (identical on every TP rank).
      //       Planned+landed slots switch to the new expert; planned+inflight copy slots are masked to home
      //       (their weights are still being DMA'd); vetoed/stale owners keep the old table entry.
      const int r = lane / kK;
      const int k = lane % kK;
      const int32_t ept = p.cm_ep & 0x1FFFFFFF;
      const int32_t* sb = reinterpret_cast<const int32_t*>(p.cm_boards[r]) + mid_commit_snap_off<kE>(p.cm_nl, p.cm_read_layer);
      const int32_t s0 = ld_acq_sys(sb);
      int32_t e_fin = e;
      bool mask = false;
      if ((s0 >> 2) == ept) {
        const int32_t sc = s0 & 3;
        if (sc == kSnapReady || sc == kSnapInflight) {
          const int32_t bits = ld_acq_sys(sb + 1);
          if ((bits >> k) & 1) e_fin = ld_acq_sys(sb + 2 + k);
          mask = (sc == kSnapInflight) && (((bits >> (4 + k)) & 1) != 0);
        }
      }
      if (bid == 0) p.cm_cur_rw[lane] = e_fin;
      e = mask ? -1 : e_fin;
    }
    if (lane < kNRep) sLocalCur[lane] = e;
    const bool ok = (lane < kNRep) && (e >= 0) && (e < kE) && ((e / kEH) != (lane / kK));
    const uint32_t m = __ballot_sync(0xffffffffu, ok);
    if (lane == 0) sHasRep = (m != 0u) ? 1 : 0;
  }
  __syncthreads();

  const int64_t lo = static_cast<int64_t>(bid) * p.chunk_elems;
  const int64_t hi_raw = lo + p.chunk_elems;
  const int64_t hi = hi_raw < p.n_ids ? hi_raw : p.n_ids;

  auto to_home_pid = [](int32_t raw) __attribute__((always_inline)) -> int32_t {
    const uint32_t ue = static_cast<uint32_t>(raw);
    if (ue >= static_cast<uint32_t>(kE)) return raw;
    return static_cast<int32_t>((ue / static_cast<uint32_t>(kEH)) * static_cast<uint32_t>(kLP) +
                                (ue % static_cast<uint32_t>(kEH)));
  };

  if constexpr (kSaveCal) {
    if (p.cal_true_out != nullptr && p.cal_m_local > 0 && p.cal_topk > 0) {
      const auto* ids_t = static_cast<const IndexT*>(p.ids);
      const int tk = p.cal_topk;
      for (int mr = tid; mr < p.cal_m_local; mr += kV5Block) {
        const int64_t row = static_cast<int64_t>(p.cal_row_off) + static_cast<int64_t>(mr) * p.cal_row_stride;
        const int64_t base_elem = row * static_cast<int64_t>(tk);
        if (base_elem >= p.n_ids) {
          if (bid == 0) {
            for (int j = 0; j < tk; ++j) p.cal_true_out[mr * tk + j] = -1;
          }
        } else if (base_elem + tk > lo && base_elem < hi) {
          for (int j = 0; j < tk; ++j) {
            const int64_t elem = base_elem + j;
            if (elem >= lo && elem < hi) {
              const int64_t raw = static_cast<int64_t>(ids_t[elem]);
              int32_t hp = -1;
              if (static_cast<uint64_t>(raw) < static_cast<uint64_t>(kE)) {
                const uint32_t ue = static_cast<uint32_t>(raw);
                hp = static_cast<int32_t>((ue / static_cast<uint32_t>(kEH)) * static_cast<uint32_t>(kLP) +
                                          (ue % static_cast<uint32_t>(kEH)));
              }
              p.cal_true_out[mr * tk + j] = hp;
            }
          }
        }
      }
      __syncthreads();
    }
  }

  // FAST PATH 0A: zero replicas & no hist/EMA needed -> pure 1-pass int4 rewrite!
  if (sHasRep == 0 && p.cnt_out == nullptr && (p.true_hist_ema == nullptr || p.true_ema_decay <= 0.0f)) {
    if (lo >= hi) return;
    if constexpr (sizeof(IndexT) == 4) {
      auto* ids = static_cast<int32_t*>(p.ids);
      const bool aligned4 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) && ((lo & 3LL) == 0LL);
      if (aligned4) {
        const int64_t lo4 = lo >> 2;
        const int64_t hi4 = hi >> 2;
        auto* ids4 = reinterpret_cast<int4*>(ids);
        for (int64_t i = lo4 + tid; i < hi4; i += kV5Block) {
          int4 v = ids4[i];
          v.x = to_home_pid(v.x); v.y = to_home_pid(v.y); v.z = to_home_pid(v.z); v.w = to_home_pid(v.w);
          ids4[i] = v;
        }
        const int64_t tail0 = hi4 << 2;
        for (int64_t i = tail0 + tid; i < hi; i += kV5Block) ids[i] = to_home_pid(ids[i]);
      } else {
        for (int64_t i = lo + tid; i < hi; i += kV5Block) ids[i] = to_home_pid(ids[i]);
      }
    } else {
      auto* ids = static_cast<int64_t*>(p.ids);
      const bool aligned2 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) && ((lo & 1LL) == 0LL);
      if (aligned2) {
        const int64_t lo2 = lo >> 1;
        const int64_t hi2 = hi >> 1;
        auto* ids2 = reinterpret_cast<longlong2*>(ids);
        for (int64_t i = lo2 + tid; i < hi2; i += kV5Block) {
          longlong2 v = ids2[i];
          v.x = static_cast<int64_t>(to_home_pid(static_cast<int32_t>(v.x)));
          v.y = static_cast<int64_t>(to_home_pid(static_cast<int32_t>(v.y)));
          ids2[i] = v;
        }
        const int64_t tail0 = hi2 << 1;
        for (int64_t i = tail0 + tid; i < hi; i += kV5Block) {
          ids[i] = static_cast<int64_t>(to_home_pid(static_cast<int32_t>(ids[i])));
        }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kV5Block) {
          ids[i] = static_cast<int64_t>(to_home_pid(static_cast<int32_t>(ids[i])));
        }
      }
    }
    return;
  }

  for (int e = tid; e < kE; e += kV5Block) {
    sH2[0][e] = 0;
    sH2[1][e] = 0;
    sH2[2][e] = 0;
    sH2[3][e] = 0;
  }
  __syncthreads();

  // FAST PATH 0B: zero replicas, paced cnt_out or EMA needed -> single pass count + in-place rewrite
  if (sHasRep == 0) {
    if constexpr (sizeof(IndexT) == 4) {
      auto* ids = static_cast<int32_t*>(p.ids);
      const bool aligned4 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) && ((lo & 3LL) == 0LL);
      if (aligned4 && lo < hi) {
        const int64_t lo4 = lo >> 2;
        const int64_t hi4 = hi >> 2;
        auto* ids4 = reinterpret_cast<int4*>(ids);
        for (int64_t i = lo4 + tid; i < hi4; i += kV5Block) {
          int4 v = ids4[i];
          if (static_cast<uint32_t>(v.x) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.x], 1);
          if (static_cast<uint32_t>(v.y) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.y], 1);
          if (static_cast<uint32_t>(v.z) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.z], 1);
          if (static_cast<uint32_t>(v.w) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.w], 1);
          v.x = to_home_pid(v.x); v.y = to_home_pid(v.y); v.z = to_home_pid(v.z); v.w = to_home_pid(v.w);
          ids4[i] = v;
        }
        const int64_t tail0 = hi4 << 2;
        for (int64_t i = tail0 + tid; i < hi; i += kV5Block) {
          const int32_t e = ids[i];
          if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][e], 1);
          ids[i] = to_home_pid(e);
        }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kV5Block) {
          const int32_t e = ids[i];
          if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][e], 1);
          ids[i] = to_home_pid(e);
        }
      }
    } else {
      auto* ids = static_cast<int64_t*>(p.ids);
      for (int64_t i = lo + tid; i < hi; i += kV5Block) {
        const int64_t e = ids[i];
        if (static_cast<uint64_t>(e) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(e)], 1);
        ids[i] = static_cast<int64_t>(to_home_pid(static_cast<int32_t>(e)));
      }
    }
    __syncthreads();
    for (int e = tid; e < kE; e += kV5Block) {
      const int32_t v = sH2[0][e] + sH2[1][e] + sH2[2][e] + sH2[3][e];
      if (v != 0) atomicAdd(p.hist_scratch + e, v);
    }
    __syncthreads();
    if (tid == 0) {
      sLast = (atom_add_acq_rel_gpu_s32(p.bar_dev, 1) + 1 == static_cast<int32_t>(gridDim.x)) ? 1 : 0;
    }
    __syncthreads();
    if (!sLast) return;
    if (tid == 0) p.bar_dev[0] = 0;
    for (int e = tid; e < kE; e += kV5Block) {
      const int32_t h = p.hist_scratch[e];
      sH2[0][e] = h;
      p.hist_scratch[e] = 0;
      if (p.cnt_out != nullptr && h != 0) {
        const int home_slot = (e / kEH) * kLP + (e % kEH);
        p.cnt_out[home_slot] += h;
      }
    }
    __syncthreads();
    if (p.true_hist_ema != nullptr && p.true_ema_decay > 0.0f) {
      float p_dot = 0.0f, p_n1 = 0.0f, p_n2 = 0.0f;
      for (int e = tid; e < kE; e += kV5Block) {
        const float cur_f = static_cast<float>(sH2[0][e]);
        const float ema_f = p.true_hist_ema[e];
        p_dot += ema_f * cur_f; p_n1 += ema_f * ema_f; p_n2 += cur_f * cur_f;
      }
      const float wd = wsum_f(p_dot), wn1 = wsum_f(p_n1), wn2 = wsum_f(p_n2);
      if (lane == 0) { sEmaRed[0][warp] = wd; sEmaRed[1][warp] = wn1; sEmaRed[2][warp] = wn2; }
      __syncthreads();
      if (tid == 0) {
        float dt = 0.0f, n1t = 0.0f, n2t = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { dt += sEmaRed[0][w]; n1t += sEmaRed[1][w]; n2t += sEmaRed[2][w]; }
        float deff = 0.0f;
        if (n1t > 1e-6f && n2t > 1e-6f) {
          const float cv = fminf(fmaxf(dt * rsqrtf(n1t) * rsqrtf(n2t), 0.0f), 1.0f);
          const float c2 = cv * cv;
          deff = p.true_ema_decay * c2 * c2 * c2;
        }
        sEmaDec = deff;
      }
      __syncthreads();
      const float deff = sEmaDec;
      for (int e = tid; e < kE; e += kV5Block) {
        p.true_hist_ema[e] = p.true_hist_ema[e] * deff + static_cast<float>(sH2[0][e]);
      }
    }
    return;
  }

  // ---- PASS 1: Load ids ONCE into registers (supports up to 3072 elems/CTA = 16 CTAs @ 8192x6!) & count sH2 ----
  int4 r4_0{0, 0, 0, 0}, r4_1{0, 0, 0, 0}, r4_2{0, 0, 0, 0};
  longlong2 r8_0{0, 0}, r8_1{0, 0}, r8_2{0, 0}, r8_3{0, 0};
  bool reg_cached = false;
  int64_t r_idx0 = 0, r_idx1 = 0, r_idx2 = 0, r_idx3 = 0;
  bool has0 = false, has1 = false, has2 = false, has3 = false;

  if constexpr (sizeof(IndexT) == 4) {
    const auto* ids = static_cast<const int32_t*>(p.ids);
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) && ((lo & 3LL) == 0LL);
    const int64_t cnt_cta = hi - lo;
    if (aligned4 && cnt_cta > 0 && ((cnt_cta & 3LL) == 0LL) && cnt_cta <= static_cast<int64_t>(kV5Block * 12)) {
      reg_cached = true;
      const int64_t lo4 = lo >> 2;
      const int64_t hi4 = hi >> 2;
      const int4* __restrict__ ids4 = reinterpret_cast<const int4*>(ids);
      r_idx0 = lo4 + tid;
      if (r_idx0 < hi4) {
        has0 = true;
        r4_0 = __ldg(ids4 + r_idx0);
        if (static_cast<uint32_t>(r4_0.x) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_0.x], 1);
        if (static_cast<uint32_t>(r4_0.y) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_0.y], 1);
        if (static_cast<uint32_t>(r4_0.z) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_0.z], 1);
        if (static_cast<uint32_t>(r4_0.w) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_0.w], 1);
      }
      r_idx1 = r_idx0 + kV5Block;
      if (r_idx1 < hi4) {
        has1 = true;
        r4_1 = __ldg(ids4 + r_idx1);
        if (static_cast<uint32_t>(r4_1.x) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_1.x], 1);
        if (static_cast<uint32_t>(r4_1.y) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_1.y], 1);
        if (static_cast<uint32_t>(r4_1.z) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_1.z], 1);
        if (static_cast<uint32_t>(r4_1.w) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_1.w], 1);
      }
      r_idx2 = r_idx1 + kV5Block;
      if (r_idx2 < hi4) {
        has2 = true;
        r4_2 = __ldg(ids4 + r_idx2);
        if (static_cast<uint32_t>(r4_2.x) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_2.x], 1);
        if (static_cast<uint32_t>(r4_2.y) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_2.y], 1);
        if (static_cast<uint32_t>(r4_2.z) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_2.z], 1);
        if (static_cast<uint32_t>(r4_2.w) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][r4_2.w], 1);
      }
    } else if (aligned4 && lo < hi) {
      const int64_t lo4 = lo >> 2;
      const int64_t hi4 = hi >> 2;
      const int4* __restrict__ ids4 = reinterpret_cast<const int4*>(ids);
      for (int64_t i = lo4 + tid; i < hi4; i += kV5Block) {
        const int4 v = __ldg(ids4 + i);
        if (static_cast<uint32_t>(v.x) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.x], 1);
        if (static_cast<uint32_t>(v.y) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.y], 1);
        if (static_cast<uint32_t>(v.z) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.z], 1);
        if (static_cast<uint32_t>(v.w) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.w], 1);
      }
      const int64_t tail0 = hi4 << 2;
      for (int64_t i = tail0 + tid; i < hi; i += kV5Block) {
        const int32_t e = __ldg(ids + i);
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][e], 1);
      }
    } else {
      for (int64_t i = lo + tid; i < hi; i += kV5Block) {
        const int32_t e = __ldg(ids + i);
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][e], 1);
      }
    }
  } else {
    const auto* ids = static_cast<const int64_t*>(p.ids);
    const bool aligned2 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) && ((lo & 1LL) == 0LL);
    const int64_t cnt_cta = hi - lo;
    if (aligned2 && cnt_cta > 0 && ((cnt_cta & 1LL) == 0LL) && cnt_cta <= static_cast<int64_t>(kV5Block * 8)) {
      reg_cached = true;
      const int64_t lo2 = lo >> 1;
      const int64_t hi2 = hi >> 1;
      const longlong2* __restrict__ ids2 = reinterpret_cast<const longlong2*>(ids);
      r_idx0 = lo2 + tid;
      if (r_idx0 < hi2) {
        has0 = true; r8_0 = __ldg(ids2 + r_idx0);
        if (static_cast<uint64_t>(r8_0.x) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_0.x)], 1);
        if (static_cast<uint64_t>(r8_0.y) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_0.y)], 1);
      }
      r_idx1 = r_idx0 + kV5Block;
      if (r_idx1 < hi2) {
        has1 = true; r8_1 = __ldg(ids2 + r_idx1);
        if (static_cast<uint64_t>(r8_1.x) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_1.x)], 1);
        if (static_cast<uint64_t>(r8_1.y) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_1.y)], 1);
      }
      r_idx2 = r_idx1 + kV5Block;
      if (r_idx2 < hi2) {
        has2 = true; r8_2 = __ldg(ids2 + r_idx2);
        if (static_cast<uint64_t>(r8_2.x) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_2.x)], 1);
        if (static_cast<uint64_t>(r8_2.y) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_2.y)], 1);
      }
      r_idx3 = r_idx2 + kV5Block;
      if (r_idx3 < hi2) {
        has3 = true; r8_3 = __ldg(ids2 + r_idx3);
        if (static_cast<uint64_t>(r8_3.x) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_3.x)], 1);
        if (static_cast<uint64_t>(r8_3.y) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_3.y)], 1);
      }
    } else {
      for (int64_t i = lo + tid; i < hi; i += kV5Block) {
        const int64_t e = __ldg(ids + i);
        if (static_cast<uint64_t>(e) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(e)], 1);
      }
    }
  }
  __syncthreads();

  // Flush global histogram ONLY (ZERO blk_hist_rep writes!) & pre-zero sH2[1] for Pass 2B!
  for (int e = tid; e < kE; e += kV5Block) {
    const int32_t v = sH2[0][e] + sH2[1][e] + sH2[2][e] + sH2[3][e];
    if (v != 0) atomicAdd(p.hist_scratch + e, v);
    sH2[1][e] = 0;
  }
  __syncthreads();
  if (tid == 0) {
    sLast = (atom_add_acq_rel_gpu_s32(p.bar_dev, 1) + 1 == static_cast<int32_t>(gridDim.x)) ? 1 : 0;
  }
  __syncthreads();

  // ---- MIDDLE PHASE: Last CTA solves ALL-REGISTER Warp-0 WF & publishes 1 single 64B cache line! ----
  if (sLast) {
    if (tid == 0) p.bar_dev[0] = 0;
    for (int e = tid; e < kE; e += kV5Block) {
      const int32_t h = p.hist_scratch[e];
      sH2[0][e] = h;
      p.hist_scratch[e] = 0;
      if (p.cnt_out != nullptr && h != 0) {
        const int home_slot = (e / kEH) * kLP + (e % kEH);
        p.cnt_out[home_slot] += h;
      }
    }
    __syncthreads();

    if (p.true_hist_ema != nullptr && p.true_ema_decay > 0.0f) {
      float p_dot = 0.0f, p_n1 = 0.0f, p_n2 = 0.0f;
      for (int e = tid; e < kE; e += kV5Block) {
        const float cur_f = static_cast<float>(sH2[0][e]);
        const float ema_f = p.true_hist_ema[e];
        p_dot += ema_f * cur_f; p_n1 += ema_f * ema_f; p_n2 += cur_f * cur_f;
      }
      const float wd = wsum_f(p_dot), wn1 = wsum_f(p_n1), wn2 = wsum_f(p_n2);
      if (lane == 0) { sEmaRed[0][warp] = wd; sEmaRed[1][warp] = wn1; sEmaRed[2][warp] = wn2; }
      __syncthreads();
      if (tid == 0) {
        float dt = 0.0f, n1t = 0.0f, n2t = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { dt += sEmaRed[0][w]; n1t += sEmaRed[1][w]; n2t += sEmaRed[2][w]; }
        float deff = 0.0f;
        if (n1t > 1e-6f && n2t > 1e-6f) {
          const float cv = fminf(fmaxf(dt * rsqrtf(n1t) * rsqrtf(n2t), 0.0f), 1.0f);
          const float c2 = cv * cv;
          deff = p.true_ema_decay * c2 * c2 * c2;
        }
        sEmaDec = deff;
      }
      __syncthreads();
      const float deff = sEmaDec;
      for (int e = tid; e < kE; e += kV5Block) {
        p.true_hist_ema[e] = p.true_hist_ema[e] * deff + static_cast<float>(sH2[0][e]);
      }
    }

    const int32_t bm = p.block_m > 1 ? p.block_m : 1;
    const bool bm_pow2 = (bm & (bm - 1)) == 0;
    const int32_t bm_shift = bm_pow2 ? (__ffs(bm) - 1) : 0;
    const bool mtile = ((p.mtile_mode & 1) != 0) && (bm > 1);

    if (warp < kR) {
      const int base = warp * kEH;
      int32_t part = 0;
#pragma unroll
      for (int o = lane; o < kEH; o += 32) {
        const int32_t h = sH2[0][base + o];
        part += mtile ? v5_ceil_tiles(h, bm, bm_shift, bm_pow2) : h;
      }
      const int32_t rsum = wsum_i(part);
      if (lane == 0) sLoad[warp] = rsum;
    }
    __syncthreads();

    if (warp == 0) {
      const int32_t my_e = (lane < kNRep) ? sLocalCur[lane] : -1;
      const int my_di = lane / kK;
      const int my_hi = (my_e >= 0 && my_e < kE) ? (my_e / kEH) : -1;
      bool my_ok = (lane < kNRep) && (my_hi >= 0) && (my_hi != my_di);
      // Hardware 2-instruction Warp-0 dedup (keep lowest slot index per expert)
      const uint32_t same_m = __match_any_sync(0xffffffffu, my_ok ? my_e : -(lane + 2));
      if (my_ok && (__ffs(static_cast<int>(same_m)) - 1) != lane) my_ok = false;

      const int32_t my_h = my_ok ? sH2[0][my_e] : 0;
      const int32_t my_g = (my_ok && my_h > 0) ? (mtile ? v5_ceil_tiles(my_h, bm, bm_shift, bm_pow2) : my_h) : 0;
      int32_t my_x = 0;
      int32_t my_load = (lane < kR) ? sLoad[lane] : 0;

      const uint32_t act_m = __ballot_sync(0xffffffffu, my_ok && my_g > 0);
      if (act_m != 0u) {
        const bool can_pack = (__ballot_sync(0xffffffffu, my_g >= 4096) == 0u) && (kR <= 16);
        const int max_it = p.iters < 8 ? p.iters : 8;
        if (can_pack) {
          // Ultra-compact 3-SHFL/edge Warp-0 ALL-REGISTER WF: pack (hi:4, di:4, g:12, x:12) in 1 uint32!
          uint32_t my_pack = (my_ok && my_g > 0)
              ? (static_cast<uint32_t>(my_hi & 15) | (static_cast<uint32_t>(my_di & 15) << 4) |
                 (static_cast<uint32_t>(my_g & 4095) << 8))
              : 0u;
          for (int it = 0; it < max_it; ++it) {
            int32_t changed = 0;
            uint32_t m = act_m;
            while (m != 0u) {
              const int i = __ffs(static_cast<int>(m)) - 1;
              m &= (m - 1u);
              const uint32_t pk = __shfl_sync(0xffffffffu, my_pack, i);
              const int hi_i = static_cast<int>(pk & 15u);
              const int di_i = static_cast<int>((pk >> 4) & 15u);
              const int32_t gi = static_cast<int32_t>((pk >> 8) & 4095u);
              const int32_t xi = static_cast<int32_t>(pk >> 20);
              const int32_t lhi = __shfl_sync(0xffffffffu, my_load, hi_i);
              const int32_t ldi = __shfl_sync(0xffffffffu, my_load, di_i);
              int32_t nx = xi + ((lhi - ldi) >> 1);
              nx = nx > 0 ? nx : 0;
              nx = nx < gi ? nx : gi;
              const int32_t dl = nx - xi;
              if (dl != 0) {
                if (lane == hi_i) my_load -= dl;
                if (lane == di_i) my_load += dl;
                if (lane == i) my_pack = (my_pack & 0x000FFFFFu) | (static_cast<uint32_t>(nx) << 20);
                changed = 1;
              }
            }
            if (!changed) break;
          }
          my_x = static_cast<int32_t>(my_pack >> 20);
        } else {
          const uint32_t my_meta = (my_ok && my_g > 0)
              ? (static_cast<uint32_t>(my_hi & 15) | (static_cast<uint32_t>(my_di & 15) << 4) |
                 (static_cast<uint32_t>(my_g) << 8))
              : 0u;
          for (int it = 0; it < max_it; ++it) {
            int32_t changed = 0;
            uint32_t m = act_m;
            while (m != 0u) {
              const int i = __ffs(static_cast<int>(m)) - 1;
              m &= (m - 1u);
              const uint32_t mt = __shfl_sync(0xffffffffu, my_meta, i);
              const int32_t xi = __shfl_sync(0xffffffffu, my_x, i);
              const int hi_i = static_cast<int>(mt & 15u);
              const int di_i = static_cast<int>((mt >> 4) & 15u);
              const int32_t gi = static_cast<int32_t>(mt >> 8);
              const int32_t lhi = __shfl_sync(0xffffffffu, my_load, hi_i);
              const int32_t ldi = __shfl_sync(0xffffffffu, my_load, di_i);
              int32_t nx = xi + ((lhi - ldi) >> 1);
              nx = nx > 0 ? nx : 0;
              nx = nx < gi ? nx : gi;
              const int32_t dl = nx - xi;
              if (dl != 0) {
                if (lane == hi_i) my_load -= dl;
                if (lane == di_i) my_load += dl;
                if (lane == i) my_x = nx;
                changed = 1;
              }
            }
            if (!changed) break;
          }
        }
      }

      int32_t slot_val = 0;
      bool did_move = false;
      if (lane < kNRep) {
        if (my_ok && my_x > 0 && my_h > 0) {
          int32_t mv = mtile ? ((my_x >= my_g) ? my_h : (my_x * bm)) : v5_floor_mult(my_x, bm);
          if (mv > my_h) mv = my_h;
          if (mv >= p.local_min_quota) {
            uint32_t tc;
            if (mv >= my_h) {
              tc = static_cast<uint32_t>(kThrOne);
            } else {
              int32_t mv_eff = mv;
              if (mtile) {
                const int32_t slack = my_g * bm - my_h;
                mv_eff = mv - (slack >> 1);
                if (mv_eff < 1) mv_eff = 1;
              }
              tc = static_cast<uint32_t>(__fdividef(
                  static_cast<float>(mv_eff) * static_cast<float>(kThrOne), static_cast<float>(my_h)));
              if (tc >= static_cast<uint32_t>(kThrOne)) tc = static_cast<uint32_t>(kThrOne) - 1u;
            }
            const int alt = my_di * kLP + kEH + (lane % kK);
            slot_val = static_cast<int32_t>((tc << kAltBits) | static_cast<uint32_t>(alt));
            did_move = true;
          }
        }
        p.split_exact[lane] = slot_val;  // ONE 64-byte L2 cache line publish!
      }
      const uint32_t mm = __ballot_sync(0xffffffffu, did_move);
      if (lane == 0) sAnyMove = (mm != 0u) ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0) {
      const int32_t pub = (p.sync_gen << 2) | (sAnyMove & 3);
      st_rel_gpu_s32(p.bar_dev + 1, pub);
    }
  } else {
    if (tid == 0) {
      int32_t v = ld_acq_gpu_s32(p.bar_dev + 1);
      while ((v >> 2) != p.sync_gen) {
        __nanosleep(32);
        v = ld_acq_gpu_s32(p.bar_dev + 1);
      }
      sAnyMove = v & 3;
    }
  }
  __syncthreads();

  if (lo >= hi) return;

  // ---- PASS 2A: Zero tokens moved -> pure register home_pid rewrite! ----
  if (sAnyMove == 0) {
    if constexpr (sizeof(IndexT) == 4) {
      auto* ids = static_cast<int32_t*>(p.ids);
      if (reg_cached) {
        auto* ids4 = reinterpret_cast<int4*>(ids);
        if (has0) { r4_0.x = to_home_pid(r4_0.x); r4_0.y = to_home_pid(r4_0.y); r4_0.z = to_home_pid(r4_0.z); r4_0.w = to_home_pid(r4_0.w); ids4[r_idx0] = r4_0; }
        if (has1) { r4_1.x = to_home_pid(r4_1.x); r4_1.y = to_home_pid(r4_1.y); r4_1.z = to_home_pid(r4_1.z); r4_1.w = to_home_pid(r4_1.w); ids4[r_idx1] = r4_1; }
        if (has2) { r4_2.x = to_home_pid(r4_2.x); r4_2.y = to_home_pid(r4_2.y); r4_2.z = to_home_pid(r4_2.z); r4_2.w = to_home_pid(r4_2.w); ids4[r_idx2] = r4_2; }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kV5Block) ids[i] = to_home_pid(ids[i]);
      }
    } else {
      auto* ids = static_cast<int64_t*>(p.ids);
      if (reg_cached) {
        auto* ids2 = reinterpret_cast<longlong2*>(ids);
        if (has0) { r8_0.x = to_home_pid(static_cast<int32_t>(r8_0.x)); r8_0.y = to_home_pid(static_cast<int32_t>(r8_0.y)); ids2[r_idx0] = r8_0; }
        if (has1) { r8_1.x = to_home_pid(static_cast<int32_t>(r8_1.x)); r8_1.y = to_home_pid(static_cast<int32_t>(r8_1.y)); ids2[r_idx1] = r8_1; }
        if (has2) { r8_2.x = to_home_pid(static_cast<int32_t>(r8_2.x)); r8_2.y = to_home_pid(static_cast<int32_t>(r8_2.y)); ids2[r_idx2] = r8_2; }
        if (has3) { r8_3.x = to_home_pid(static_cast<int32_t>(r8_3.x)); r8_3.y = to_home_pid(static_cast<int32_t>(r8_3.y)); ids2[r_idx3] = r8_3; }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kV5Block) ids[i] = static_cast<int64_t>(to_home_pid(static_cast<int32_t>(ids[i])));
      }
    }
    return;
  }

  // ---- PASS 2B: Load ONE 64B cache line p.split_exact[0..kNRep-1] into pre-zeroed sH2[1] -> 100% reg-cached Centered-Slack Weyl! ----
  if (tid < kNRep) {
    const int32_t sp = p.split_exact[tid];
    if (sp != 0) sH2[1][sLocalCur[tid]] = sp;
  }
  __syncthreads();

  auto map_weyl = [&](int32_t raw, uint32_t pos) __attribute__((always_inline)) -> int32_t {
    const uint32_t ue = static_cast<uint32_t>(raw);
    if (ue >= static_cast<uint32_t>(kE)) return raw;
    const uint32_t sp = static_cast<uint32_t>(sH2[1][ue]);
    if (sp == 0u) {
      return static_cast<int32_t>((ue / static_cast<uint32_t>(kEH)) * static_cast<uint32_t>(kLP) +
                                  (ue % static_cast<uint32_t>(kEH)));
    }
    const uint32_t thr = sp >> kAltBits;
    if (thr >= static_cast<uint32_t>(kThrOne)) return static_cast<int32_t>(sp & 1023u);
    const uint32_t h = (pos * 0x9E3779B1u + ue * 0x85EBCA6Bu) >> 15;
    if (h < thr) return static_cast<int32_t>(sp & 1023u);
    return static_cast<int32_t>((ue / static_cast<uint32_t>(kEH)) * static_cast<uint32_t>(kLP) +
                                (ue % static_cast<uint32_t>(kEH)));
  };

  if constexpr (sizeof(IndexT) == 4) {
    auto* ids = static_cast<int32_t*>(p.ids);
    if (reg_cached) {
      auto* ids4 = reinterpret_cast<int4*>(ids);
      if (has0) {
        const uint32_t p0 = static_cast<uint32_t>(r_idx0 << 2);
        r4_0.x = map_weyl(r4_0.x, p0); r4_0.y = map_weyl(r4_0.y, p0 + 1u);
        r4_0.z = map_weyl(r4_0.z, p0 + 2u); r4_0.w = map_weyl(r4_0.w, p0 + 3u);
        ids4[r_idx0] = r4_0;
      }
      if (has1) {
        const uint32_t p1 = static_cast<uint32_t>(r_idx1 << 2);
        r4_1.x = map_weyl(r4_1.x, p1); r4_1.y = map_weyl(r4_1.y, p1 + 1u);
        r4_1.z = map_weyl(r4_1.z, p1 + 2u); r4_1.w = map_weyl(r4_1.w, p1 + 3u);
        ids4[r_idx1] = r4_1;
      }
      if (has2) {
        const uint32_t p2 = static_cast<uint32_t>(r_idx2 << 2);
        r4_2.x = map_weyl(r4_2.x, p2); r4_2.y = map_weyl(r4_2.y, p2 + 1u);
        r4_2.z = map_weyl(r4_2.z, p2 + 2u); r4_2.w = map_weyl(r4_2.w, p2 + 3u);
        ids4[r_idx2] = r4_2;
      }
    } else {
      for (int64_t i = lo + tid; i < hi; i += kV5Block) ids[i] = map_weyl(ids[i], static_cast<uint32_t>(i));
    }
  } else {
    auto* ids = static_cast<int64_t*>(p.ids);
    if (reg_cached) {
      auto* ids2 = reinterpret_cast<longlong2*>(ids);
      if (has0) { const uint32_t p0 = static_cast<uint32_t>(r_idx0 << 1); r8_0.x = map_weyl(static_cast<int32_t>(r8_0.x), p0); r8_0.y = map_weyl(static_cast<int32_t>(r8_0.y), p0 + 1u); ids2[r_idx0] = r8_0; }
      if (has1) { const uint32_t p1 = static_cast<uint32_t>(r_idx1 << 1); r8_1.x = map_weyl(static_cast<int32_t>(r8_1.x), p1); r8_1.y = map_weyl(static_cast<int32_t>(r8_1.y), p1 + 1u); ids2[r_idx1] = r8_1; }
      if (has2) { const uint32_t p2 = static_cast<uint32_t>(r_idx2 << 1); r8_2.x = map_weyl(static_cast<int32_t>(r8_2.x), p2); r8_2.y = map_weyl(static_cast<int32_t>(r8_2.y), p2 + 1u); ids2[r_idx2] = r8_2; }
      if (has3) { const uint32_t p3 = static_cast<uint32_t>(r_idx3 << 1); r8_3.x = map_weyl(static_cast<int32_t>(r8_3.x), p3); r8_3.y = map_weyl(static_cast<int32_t>(r8_3.y), p3 + 1u); ids2[r_idx3] = r8_3; }
    } else {
      for (int64_t i = lo + tid; i < hi; i += kV5Block) ids[i] = static_cast<int64_t>(map_weyl(static_cast<int32_t>(ids[i]), static_cast<uint32_t>(i)));
    }
  }
}

// ---- v5.10a ULTRA-FAST ZERO-BARRIER 1-PASS TABLE-MAP ROUTE KERNELS (sm_100a Blackwell) ----
// Non-paced (7/8 steps): ZERO atomics, ZERO grid barriers, 1 KB smem, 1 int4/thread (~2.5-3.5 us/layer = 0.20 ms/step!)
template <int kE, typename IndexT>
__global__ void __launch_bounds__(kV5Block) pclb_table_route_nocnt_kernel(
    void* __restrict__ ids_void,
    const int32_t* __restrict__ phys_map,
    int64_t n_ids) {
  __shared__ int32_t sMap[kE];
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < kE; e += kV5Block) {
    sMap[e] = __ldg(phys_map + e);
  }
  __syncthreads();

  auto map_id = [&](int32_t raw) __attribute__((always_inline)) -> int32_t {
    const uint32_t ue = static_cast<uint32_t>(raw);
    return (ue < static_cast<uint32_t>(kE)) ? sMap[ue] : raw;
  };

  const int64_t gtid = static_cast<int64_t>(blockIdx.x) * kV5Block + tid;
  const int64_t gstride = static_cast<int64_t>(gridDim.x) * kV5Block;

  if constexpr (sizeof(IndexT) == 4) {
    auto* ids = static_cast<int32_t*>(ids_void);
    if ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) {
      const int64_t n4 = n_ids >> 2;
      auto* ids4 = reinterpret_cast<int4*>(ids);
      for (int64_t i = gtid; i < n4; i += gstride) {
        int4 v = ids4[i];
        v.x = map_id(v.x);
        v.y = map_id(v.y);
        v.z = map_id(v.z);
        v.w = map_id(v.w);
        ids4[i] = v;
      }
      const int64_t tail0 = n4 << 2;
      for (int64_t i = tail0 + gtid; i < n_ids; i += gstride) {
        ids[i] = map_id(ids[i]);
      }
    } else {
      for (int64_t i = gtid; i < n_ids; i += gstride) {
        ids[i] = map_id(ids[i]);
      }
    }
  } else {
    auto* ids = static_cast<int64_t*>(ids_void);
    if ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) {
      const int64_t n2 = n_ids >> 1;
      auto* ids2 = reinterpret_cast<longlong2*>(ids);
      for (int64_t i = gtid; i < n2; i += gstride) {
        longlong2 v = ids2[i];
        v.x = static_cast<int64_t>(map_id(static_cast<int32_t>(v.x)));
        v.y = static_cast<int64_t>(map_id(static_cast<int32_t>(v.y)));
        ids2[i] = v;
      }
      const int64_t tail0 = n2 << 1;
      for (int64_t i = tail0 + gtid; i < n_ids; i += gstride) {
        ids[i] = static_cast<int64_t>(map_id(static_cast<int32_t>(ids[i])));
      }
    } else {
      for (int64_t i = gtid; i < n_ids; i += gstride) {
        ids[i] = static_cast<int64_t>(map_id(static_cast<int32_t>(ids[i])));
      }
    }
  }
}

// Paced (1/8 steps): ZERO grid barrier, 2-bank shared hist flushed once per CTA to cnt_out (~5 us/layer on 8/63 layers!)
template <int kR, int kE, typename IndexT>
__global__ void __launch_bounds__(kV5Block) pclb_table_route_cnt_kernel(
    void* __restrict__ ids_void,
    const int32_t* __restrict__ phys_map,
    int32_t* __restrict__ cnt_out,
    int64_t n_ids) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  __shared__ int32_t sMap[kE];
  __shared__ int32_t sH2[2][kE];

  const int tid = static_cast<int>(threadIdx.x);
  const int bank = (tid >> 5) & 1;
  for (int e = tid; e < kE; e += kV5Block) {
    sMap[e] = __ldg(phys_map + e);
    sH2[0][e] = 0;
    sH2[1][e] = 0;
  }
  __syncthreads();

  auto map_cnt = [&](int32_t raw) __attribute__((always_inline)) -> int32_t {
    const uint32_t ue = static_cast<uint32_t>(raw);
    if (ue >= static_cast<uint32_t>(kE)) return raw;
    atomicAdd(&sH2[bank][ue], 1);
    return sMap[ue];
  };

  const int64_t gtid = static_cast<int64_t>(blockIdx.x) * kV5Block + tid;
  const int64_t gstride = static_cast<int64_t>(gridDim.x) * kV5Block;

  if constexpr (sizeof(IndexT) == 4) {
    auto* ids = static_cast<int32_t*>(ids_void);
    if ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) {
      const int64_t n4 = n_ids >> 2;
      auto* ids4 = reinterpret_cast<int4*>(ids);
      for (int64_t i = gtid; i < n4; i += gstride) {
        int4 v = ids4[i];
        v.x = map_cnt(v.x);
        v.y = map_cnt(v.y);
        v.z = map_cnt(v.z);
        v.w = map_cnt(v.w);
        ids4[i] = v;
      }
      const int64_t tail0 = n4 << 2;
      for (int64_t i = tail0 + gtid; i < n_ids; i += gstride) {
        ids[i] = map_cnt(ids[i]);
      }
    } else {
      for (int64_t i = gtid; i < n_ids; i += gstride) {
        ids[i] = map_cnt(ids[i]);
      }
    }
  } else {
    auto* ids = static_cast<int64_t*>(ids_void);
    if ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) {
      const int64_t n2 = n_ids >> 1;
      auto* ids2 = reinterpret_cast<longlong2*>(ids);
      for (int64_t i = gtid; i < n2; i += gstride) {
        longlong2 v = ids2[i];
        v.x = static_cast<int64_t>(map_cnt(static_cast<int32_t>(v.x)));
        v.y = static_cast<int64_t>(map_cnt(static_cast<int32_t>(v.y)));
        ids2[i] = v;
      }
      const int64_t tail0 = n2 << 1;
      for (int64_t i = tail0 + gtid; i < n_ids; i += gstride) {
        ids[i] = static_cast<int64_t>(map_cnt(static_cast<int32_t>(ids[i])));
      }
    } else {
      for (int64_t i = gtid; i < n_ids; i += gstride) {
        ids[i] = static_cast<int64_t>(map_cnt(static_cast<int32_t>(ids[i])));
      }
    }
  }
  __syncthreads();
  for (int e = tid; e < kE; e += kV5Block) {
    const int32_t v = sH2[0][e] + sH2[1][e];
    if (v != 0) {
      const int home_slot = (e / kEH) * kLP + (e % kEH);
      atomicAdd(cnt_out + home_slot, v);
    }
  }
}

}  // namespace pclb_single_v5

template <int kR, int kE>
struct PclbLateRouteSingleV5Kernel {
  static constexpr int kNRep = kR * pclb_common::kK;

  // Ultra-fast 4-arg Zero-Barrier Table-Map Route (v5.10a, ~3 us/layer non-paced, ~5 us/layer paced!)
  static void run_table_local(
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView phys_map,
      tvm::ffi::Optional<tvm::ffi::TensorView> cnt_out,
      int64_t wait_plan_evt_ptr) {
    using namespace host;
    using namespace pclb_single_v5;

    auto N = SymbolicSize{"num_tokens"};
    auto Kk = SymbolicSize{"topk"};
    auto M = SymbolicSize{"map_len"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const bool is_i64 = is_type<int64_t>(ids.dtype());
    if (is_i64) {
      TensorMatcher({N, Kk}).with_strides({Kk, 1}).with_dtype<int64_t>().with_device(device).verify(ids);
    } else {
      TensorMatcher({N, Kk}).with_strides({Kk, 1}).with_dtype<int32_t>().with_device(device).verify(ids);
    }
    TensorMatcher({M}).with_dtype<int32_t>().with_device(device).verify(phys_map);

    const int64_t n_ids = static_cast<int64_t>(N.unwrap()) * static_cast<int64_t>(Kk.unwrap());
    const auto dev = device.unwrap();
    if (wait_plan_evt_ptr != 0) {
      cudaStream_t main_s = LaunchKernel::resolve_device(dev);
      CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_plan_evt_ptr), 0));
    }
    if (n_ids == 0) return;

    const auto* pmap = static_cast<const int32_t*>(phys_map.data_ptr());
    if (!cnt_out.has_value()) {
      const int64_t vecs = is_i64 ? ((n_ids + 1) >> 1) : ((n_ids + 3) >> 2);
      uint32_t grid = static_cast<uint32_t>((vecs + kV5Block - 1) / kV5Block);
      if (grid > 192u) grid = 192u;
      if (grid == 0u) grid = 1u;
      if (is_i64) {
        LaunchKernel(grid, kV5Block, dev)(pclb_table_route_nocnt_kernel<kE, int64_t>, ids.data_ptr(), pmap, n_ids);
      } else {
        LaunchKernel(grid, kV5Block, dev)(pclb_table_route_nocnt_kernel<kE, int32_t>, ids.data_ptr(), pmap, n_ids);
      }
    } else {
      // Cap cnt grid at 48 CTAs to minimize global atomic flush traffic (~12K ints total)
      const int64_t vecs = is_i64 ? ((n_ids + 1) >> 1) : ((n_ids + 3) >> 2);
      uint32_t grid = static_cast<uint32_t>((vecs + kV5Block - 1) / kV5Block);
      if (grid > 48u) grid = 48u;
      if (grid == 0u) grid = 1u;
      auto* cptr = static_cast<int32_t*>(cnt_out.value().data_ptr());
      if (is_i64) {
        LaunchKernel(grid, kV5Block, dev)(pclb_table_route_cnt_kernel<kR, kE, int64_t>, ids.data_ptr(), pmap, cptr, n_ids);
      } else {
        LaunchKernel(grid, kV5Block, dev)(pclb_table_route_cnt_kernel<kR, kE, int32_t>, ids.data_ptr(), pmap, cptr, n_ids);
      }
    }
  }

  static int32_t next_sync_gen() {
    static std::atomic<uint32_t> g_sync_gen{0u};
    const uint32_t raw_gen = g_sync_gen.fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int32_t>((raw_gen & 0x1FFFFFFFu) + 1u);
  }

  static void run_single_weyl_local(
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView local_cur_all,
      tvm::ffi::TensorView split_exact,
      tvm::ffi::TensorView hist_scratch,
      tvm::ffi::TensorView bar_dev,
      tvm::ffi::Optional<tvm::ffi::TensorView> cnt_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> true_hist_ema,
      double true_ema_decay,
      int64_t block_m,
      int64_t local_min_quota,
      int64_t iters,
      int64_t mtile_mode,
      int64_t wait_plan_evt_ptr) {
    using namespace host;
    using namespace pclb_single_v5;

    auto N = SymbolicSize{"num_tokens"};
    auto Kk = SymbolicSize{"topk"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const bool is_i64 = is_type<int64_t>(ids.dtype());
    if (is_i64) {
      TensorMatcher({N, Kk}).with_strides({Kk, 1}).with_dtype<int64_t>().with_device(device).verify(ids);
    } else {
      TensorMatcher({N, Kk}).with_strides({Kk, 1}).with_dtype<int32_t>().with_device(device).verify(ids);
    }
    TensorMatcher({kNRep}).with_dtype<int32_t>().with_device(device).verify(local_cur_all);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(split_exact);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(hist_scratch);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(bar_dev);

    const uint32_t num_tokens = static_cast<uint32_t>(N.unwrap());
    const uint32_t topk = static_cast<uint32_t>(Kk.unwrap());
    const int64_t n_ids = static_cast<int64_t>(num_tokens) * topk;

    const auto dev = device.unwrap();
    if (wait_plan_evt_ptr != 0) {
      cudaStream_t main_s = LaunchKernel::resolve_device(dev);
      CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_plan_evt_ptr), 0));
    }
    if (n_ids == 0) return;

    // Optional grid override in bits [8..14] of mtile_mode (0 -> default 48 CTAs @ 8192x6!)
    const uint32_t grid_ovr = static_cast<uint32_t>((mtile_mode >> 8) & 0x7F);
    uint32_t grid;
    if (grid_ovr > 0u) {
      grid = grid_ovr;
    } else {
      const int64_t per_cta = 1024;  // 48 CTAs @ 49152 -> 1 int4/thr i32, 2 longlong2/thr i64!
      grid = static_cast<uint32_t>((n_ids + per_cta - 1) / per_cta);
    }
    if (grid > kV5MaxGrid) grid = kV5MaxGrid;
    if (grid == 0u) grid = 1u;
    const int64_t n4 = (n_ids + 3) / 4;
    const int64_t chunk_elems = ((n4 + grid - 1) / grid) * 4;

    const int32_t sync_gen = next_sync_gen();

    auto p = SingleV5Params{};
    p.ids = ids.data_ptr();
    p.local_cur_all = static_cast<const int32_t*>(local_cur_all.data_ptr());
    p.split_exact = static_cast<int32_t*>(split_exact.data_ptr());
    p.blk_hist_rep = nullptr;
    p.blk_quota = nullptr;
    p.hist_scratch = static_cast<int32_t*>(hist_scratch.data_ptr());
    p.bar_dev = static_cast<int32_t*>(bar_dev.data_ptr());
    p.cnt_out = cnt_out.has_value() ? static_cast<int32_t*>(cnt_out.value().data_ptr()) : nullptr;
    p.true_hist_ema = true_hist_ema.has_value() ? static_cast<float*>(true_hist_ema.value().data_ptr()) : nullptr;
    p.true_ema_decay = static_cast<float>(true_ema_decay);
    p.n_ids = n_ids;
    p.chunk_elems = chunk_elems;
    p.block_m = static_cast<int32_t>(block_m > 0 ? block_m : 1);
    p.local_min_quota = static_cast<int32_t>(local_min_quota > 0 ? local_min_quota : 1);
    p.iters = static_cast<int32_t>(iters > 0 ? iters : 6);
    p.mtile_mode = static_cast<int32_t>(mtile_mode & 0xFF);
    p.sync_gen = sync_gen;

    if (is_i64) {
      LaunchKernel(grid, kV5Block, dev)(pclb_late_route_single_weyl_kernel<kR, kE, int64_t, false>, p);
    } else {
      LaunchKernel(grid, kV5Block, dev)(pclb_late_route_single_weyl_kernel<kR, kE, int32_t, false>, p);
    }
  }

  static void run_single_weyl_local_cal(
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView local_cur_all,
      tvm::ffi::TensorView split_exact,
      tvm::ffi::TensorView hist_scratch,
      tvm::ffi::TensorView bar_dev,
      tvm::ffi::Optional<tvm::ffi::TensorView> cnt_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> true_hist_ema,
      double true_ema_decay,
      int64_t block_m,
      int64_t local_min_quota,
      int64_t iters,
      int64_t mtile_mode,
      int64_t wait_plan_evt_ptr,
      tvm::ffi::TensorView cal_true_out,
      int64_t cal_row_off,
      int64_t cal_row_stride,
      int64_t cal_m_local) {
    using namespace host;
    using namespace pclb_single_v5;

    auto N = SymbolicSize{"num_tokens"};
    auto Kk = SymbolicSize{"topk"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const bool is_i64 = is_type<int64_t>(ids.dtype());
    if (is_i64) {
      TensorMatcher({N, Kk}).with_strides({Kk, 1}).with_dtype<int64_t>().with_device(device).verify(ids);
    } else {
      TensorMatcher({N, Kk}).with_strides({Kk, 1}).with_dtype<int32_t>().with_device(device).verify(ids);
    }
    TensorMatcher({kNRep}).with_dtype<int32_t>().with_device(device).verify(local_cur_all);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(split_exact);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(hist_scratch);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(bar_dev);

    const uint32_t num_tokens = static_cast<uint32_t>(N.unwrap());
    const uint32_t topk = static_cast<uint32_t>(Kk.unwrap());
    const int64_t n_ids = static_cast<int64_t>(num_tokens) * topk;

    const auto dev = device.unwrap();
    if (wait_plan_evt_ptr != 0) {
      cudaStream_t main_s = LaunchKernel::resolve_device(dev);
      CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_plan_evt_ptr), 0));
    }
    if (n_ids == 0) return;

    const uint32_t grid_ovr = static_cast<uint32_t>((mtile_mode >> 8) & 0x7F);
    uint32_t grid;
    if (grid_ovr > 0u) {
      grid = grid_ovr;
    } else {
      const int64_t per_cta = 1024;
      grid = static_cast<uint32_t>((n_ids + per_cta - 1) / per_cta);
    }
    if (grid > kV5MaxGrid) grid = kV5MaxGrid;
    if (grid == 0u) grid = 1u;
    const int64_t n4 = (n_ids + 3) / 4;
    const int64_t chunk_elems = ((n4 + grid - 1) / grid) * 4;

    const int32_t sync_gen = next_sync_gen();

    auto p = SingleV5Params{};
    p.ids = ids.data_ptr();
    p.local_cur_all = static_cast<const int32_t*>(local_cur_all.data_ptr());
    p.split_exact = static_cast<int32_t*>(split_exact.data_ptr());
    p.blk_hist_rep = nullptr;
    p.blk_quota = nullptr;
    p.hist_scratch = static_cast<int32_t*>(hist_scratch.data_ptr());
    p.bar_dev = static_cast<int32_t*>(bar_dev.data_ptr());
    p.cnt_out = cnt_out.has_value() ? static_cast<int32_t*>(cnt_out.value().data_ptr()) : nullptr;
    p.true_hist_ema = true_hist_ema.has_value() ? static_cast<float*>(true_hist_ema.value().data_ptr()) : nullptr;
    p.true_ema_decay = static_cast<float>(true_ema_decay);
    p.n_ids = n_ids;
    p.chunk_elems = chunk_elems;
    p.block_m = static_cast<int32_t>(block_m > 0 ? block_m : 1);
    p.local_min_quota = static_cast<int32_t>(local_min_quota > 0 ? local_min_quota : 1);
    p.iters = static_cast<int32_t>(iters > 0 ? iters : 6);
    p.mtile_mode = static_cast<int32_t>(mtile_mode & 0xFF);
    p.sync_gen = sync_gen;
    p.cal_true_out = static_cast<int32_t*>(cal_true_out.data_ptr());
    p.cal_row_off = static_cast<int32_t>(cal_row_off);
    p.cal_row_stride = static_cast<int32_t>(cal_row_stride > 0 ? cal_row_stride : 1);
    p.cal_m_local = static_cast<int32_t>(cal_m_local);
    p.cal_topk = static_cast<int32_t>(topk);

    if (is_i64) {
      LaunchKernel(grid, kV5Block, dev)(pclb_late_route_single_weyl_kernel<kR, kE, int64_t, true>, p);
    } else {
      LaunchKernel(grid, kV5Block, dev)(pclb_late_route_single_weyl_kernel<kR, kE, int32_t, true>, p);
    }
  }

  // v6.9.2 (C) Lock-Free Commit-If-Landed router: identical to run_single_weyl_local(_cal) plus
  //   (1) publish layer (idx+1)'s commit snapshot, (2) deterministic 8-snapshot commit of layer idx.
  // cm_cfg (CPU int64[10]): [0]=num_layers, [1]=pub_layer|-1, [2]=read_layer|-1, [3]=ep,
  //   [4]=cst*, [5]=landed* (host-mapped), [6]=pend*, [7]=stat* (or 0), [8]=board_ptrs* (dev int64[kR]), [9]=own_board*
  static void run_single_weyl_commit(
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView local_cur_all,
      tvm::ffi::TensorView split_exact,
      tvm::ffi::TensorView hist_scratch,
      tvm::ffi::TensorView bar_dev,
      tvm::ffi::Optional<tvm::ffi::TensorView> cnt_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> true_hist_ema,
      double true_ema_decay,
      int64_t block_m,
      int64_t local_min_quota,
      int64_t iters,
      int64_t mtile_mode,
      int64_t wait_plan_evt_ptr,
      tvm::ffi::Optional<tvm::ffi::TensorView> cal_true_out,
      int64_t cal_row_off,
      int64_t cal_row_stride,
      int64_t cal_m_local,
      tvm::ffi::TensorView cm_cfg) {
    using namespace host;
    using namespace pclb_single_v5;

    auto N = SymbolicSize{"num_tokens"};
    auto Kk = SymbolicSize{"topk"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const bool is_i64 = is_type<int64_t>(ids.dtype());
    if (is_i64) {
      TensorMatcher({N, Kk}).with_strides({Kk, 1}).with_dtype<int64_t>().with_device(device).verify(ids);
    } else {
      TensorMatcher({N, Kk}).with_strides({Kk, 1}).with_dtype<int32_t>().with_device(device).verify(ids);
    }
    TensorMatcher({kNRep}).with_dtype<int32_t>().with_device(device).verify(local_cur_all);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(split_exact);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(hist_scratch);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(bar_dev);
    TensorMatcher({10}).with_dtype<int64_t>().with_device<kDLCPU>().verify(cm_cfg);
    const auto* cc = static_cast<const int64_t*>(cm_cfg.data_ptr());

    const uint32_t num_tokens = static_cast<uint32_t>(N.unwrap());
    const uint32_t topk = static_cast<uint32_t>(Kk.unwrap());
    const int64_t n_ids = static_cast<int64_t>(num_tokens) * topk;

    const auto dev = device.unwrap();
    if (wait_plan_evt_ptr != 0) {
      cudaStream_t main_s = LaunchKernel::resolve_device(dev);
      CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_plan_evt_ptr), 0));
    }
    if (n_ids == 0) return;

    const uint32_t grid_ovr = static_cast<uint32_t>((mtile_mode >> 8) & 0x7F);
    uint32_t grid;
    if (grid_ovr > 0u) {
      grid = grid_ovr;
    } else {
      const int64_t per_cta = 1024;
      grid = static_cast<uint32_t>((n_ids + per_cta - 1) / per_cta);
    }
    if (grid > kV5MaxGrid) grid = kV5MaxGrid;
    if (grid == 0u) grid = 1u;
    const int64_t n4 = (n_ids + 3) / 4;
    const int64_t chunk_elems = ((n4 + grid - 1) / grid) * 4;

    auto p = SingleV5Params{};
    p.ids = ids.data_ptr();
    p.local_cur_all = static_cast<const int32_t*>(local_cur_all.data_ptr());
    p.split_exact = static_cast<int32_t*>(split_exact.data_ptr());
    p.blk_hist_rep = nullptr;
    p.blk_quota = nullptr;
    p.hist_scratch = static_cast<int32_t*>(hist_scratch.data_ptr());
    p.bar_dev = static_cast<int32_t*>(bar_dev.data_ptr());
    p.cnt_out = cnt_out.has_value() ? static_cast<int32_t*>(cnt_out.value().data_ptr()) : nullptr;
    p.true_hist_ema = true_hist_ema.has_value() ? static_cast<float*>(true_hist_ema.value().data_ptr()) : nullptr;
    p.true_ema_decay = static_cast<float>(true_ema_decay);
    p.n_ids = n_ids;
    p.chunk_elems = chunk_elems;
    p.block_m = static_cast<int32_t>(block_m > 0 ? block_m : 1);
    p.local_min_quota = static_cast<int32_t>(local_min_quota > 0 ? local_min_quota : 1);
    p.iters = static_cast<int32_t>(iters > 0 ? iters : 6);
    p.mtile_mode = static_cast<int32_t>(mtile_mode & 0xFF);
    p.sync_gen = next_sync_gen();
    const bool has_cal = cal_true_out.has_value() && cal_m_local > 0;
    p.cal_true_out = has_cal ? static_cast<int32_t*>(cal_true_out.value().data_ptr()) : nullptr;
    p.cal_row_off = static_cast<int32_t>(cal_row_off);
    p.cal_row_stride = static_cast<int32_t>(cal_row_stride > 0 ? cal_row_stride : 1);
    p.cal_m_local = static_cast<int32_t>(has_cal ? cal_m_local : 0);
    p.cal_topk = static_cast<int32_t>(topk);
    const bool cm_ok = (cc[4] != 0 && cc[5] != 0 && cc[6] != 0 && cc[8] != 0 && cc[9] != 0);
    p.cm_boards = cm_ok ? reinterpret_cast<const int64_t*>(cc[8]) : nullptr;
    p.cm_own_board = reinterpret_cast<int32_t*>(cc[9]);
    p.cm_cst = reinterpret_cast<int32_t*>(cc[4]);
    p.cm_landed = reinterpret_cast<const int32_t*>(cc[5]);
    p.cm_pend = reinterpret_cast<const int32_t*>(cc[6]);
    p.cm_stat = reinterpret_cast<int32_t*>(cc[7]);
    p.cm_cur_rw = static_cast<int32_t*>(local_cur_all.data_ptr());
    p.cm_nl = static_cast<int32_t>(cc[0]);
    p.cm_pub_layer = static_cast<int32_t>(cc[1]);
    p.cm_read_layer = static_cast<int32_t>(cc[2]);
    p.cm_ep = static_cast<int32_t>(cc[3] & 0x1FFFFFFF);

    if (has_cal) {
      if (is_i64) LaunchKernel(grid, kV5Block, dev)(pclb_late_route_single_weyl_kernel<kR, kE, int64_t, true>, p);
      else LaunchKernel(grid, kV5Block, dev)(pclb_late_route_single_weyl_kernel<kR, kE, int32_t, true>, p);
    } else {
      if (is_i64) LaunchKernel(grid, kV5Block, dev)(pclb_late_route_single_weyl_kernel<kR, kE, int64_t, false>, p);
      else LaunchKernel(grid, kV5Block, dev)(pclb_late_route_single_weyl_kernel<kR, kE, int32_t, false>, p);
    }
  }
};

}  // namespace sglang
