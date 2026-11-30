// Symmetric NVLink5 Exact Late-Bound DP Split + Exact Route v4 <kR, kE, kUsePDL> (sm_100a Blackwell):
// Eliminates BOTH major DP=8 (DSV4.1 / Hy-4) bottlenecks simultaneously:
//   1) Zero-split bug on non-paced layers (pace_stride>1, pace_skip=1): solves exact split on ALL layers
//      using resident committed replicas in peer boards (zero stale/zeroed split_dev!).
//   2) Eliminates 100% of lookahead split prediction error + Binomial hash variance on DP=8:
//      exchanges each rank's exact local true expert histogram (E*4B = 1-1.5KB) over symmetric NVLink5
//      peer boards in ~3 us, runs exact global water-filling on sum_r h_local_r, and partitions each
//      expert's global move quota across ranks via exact prefix conservation (sum_r mv_loc_r == mv_glob
//      to the single token!), then rewrites topk_ids in-place with pclb_route_exact_v2_kernel + PDL!
#pragma once

#include "pclb_common.cuh"
#include "pclb_late_v3.cuh"
#include "pclb_route_v2.cuh"

namespace sglang {

namespace pclb_late_dp_v4 {

using namespace sglang::pclb_common;
using namespace sglang::pclb_late_v3;
using namespace sglang::pclb_route_v2;

struct LateDpV4Params {
  const void* __restrict__ ids;          // [n_ids] int32_t or int64_t (contiguous [N, topk])
  const int64_t* __restrict__ boards;    // [kR] symmetric NVLink peer boards
  int32_t* __restrict__ split;           // [kP] standard thr17|alt
  int32_t* __restrict__ split_exact;     // [kE] ((q+1) << 10) | alt_pid, or 0
  int32_t* __restrict__ blk_hist;        // [kLateV3MaxGrid * kE]
  int32_t* __restrict__ blk_quota;       // [kLateV3MaxGrid * kNRep]
  int32_t* __restrict__ hist_scratch;    // [kE], starts 0, reset to 0 by last CTA
  int32_t* __restrict__ bar_dev;         // [1], starts 0, reset to 0 by last CTA
  int32_t* __restrict__ cnt_out;         // optional [kP]: += h_loc[e] at home_slot
  int32_t* __restrict__ conf_true_out;   // optional [>= conf_m_save, topk]
  float* __restrict__ true_hist_ema;     // optional [kE]: cosine shift-reset exact global hist EMA (v5.5)
  float true_ema_decay;
  int64_t n_ids;
  int64_t chunk_elems;
  uint32_t num_tokens;
  uint32_t topk;
  uint32_t conf_m_save;
  uint32_t conf_step;
  uint32_t conf_offset;
  int32_t me;
  int32_t layer;
  int32_t num_layers;
  int32_t board_epoch;
  int32_t jit_epoch;
  int32_t block_m;
  int32_t min_quota;                     // global min_quota across all R DP ranks
  int32_t iters;
  int32_t dp_spin_us;
};

template <int kR, int kE, typename IndexT, bool kUsePDL>
__global__ void __launch_bounds__(kLateV3Block) pclb_late_dp_v4_kernel(const LateDpV4Params __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kNRep = kR * kK;
  constexpr int kSeenWords = (kE + 63) / 64;

  __shared__ int32_t sH2[2][kE];
  __shared__ int32_t sLast;

  const int tid = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);
  const int bank = (tid >> 5) & 1;

  for (int e = tid; e < kE; e += kLateV3Block) {
    sH2[0][e] = 0;
    sH2[1][e] = 0;
  }
  __syncthreads();

  const int64_t lo = static_cast<int64_t>(bid) * p.chunk_elems;
  const int64_t hi_raw = lo + p.chunk_elems;
  const int64_t hi = hi_raw < p.n_ids ? hi_raw : p.n_ids;

  if (lo < hi) {
    if constexpr (sizeof(IndexT) == 4) {
      const auto* ids = static_cast<const int32_t*>(p.ids);
      const bool aligned4 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) && ((lo & 3LL) == 0LL);
      if (aligned4) {
        const int64_t lo4 = lo >> 2;
        const int64_t hi4 = hi >> 2;
        const int4* __restrict__ ids4 = reinterpret_cast<const int4*>(ids);
        for (int64_t i = lo4 + tid; i < hi4; i += kLateV3Block) {
          const int4 v = __ldg(ids4 + i);
          if (static_cast<uint32_t>(v.x) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.x], 1);
          if (static_cast<uint32_t>(v.y) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.y], 1);
          if (static_cast<uint32_t>(v.z) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.z], 1);
          if (static_cast<uint32_t>(v.w) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.w], 1);
        }
        const int64_t tail0 = hi4 << 2;
        for (int64_t i = tail0 + tid; i < hi; i += kLateV3Block) {
          const int32_t e = __ldg(ids + i);
          if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][e], 1);
        }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kLateV3Block) {
          const int32_t e = __ldg(ids + i);
          if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][e], 1);
        }
      }
    } else {
      const auto* ids = static_cast<const int64_t*>(p.ids);
      const bool aligned2 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) && ((lo & 1LL) == 0LL);
      if (aligned2) {
        const int64_t lo2 = lo >> 1;
        const int64_t hi2 = hi >> 1;
        const longlong2* __restrict__ ids2 = reinterpret_cast<const longlong2*>(ids);
        for (int64_t i = lo2 + tid; i < hi2; i += kLateV3Block) {
          const longlong2 v = __ldg(ids2 + i);
          if (static_cast<uint64_t>(v.x) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(v.x)], 1);
          if (static_cast<uint64_t>(v.y) < static_cast<uint64_t>(kE)) atomicAdd(&sH2[bank][static_cast<uint32_t>(v.y)], 1);
        }
        const int64_t tail0 = hi2 << 1;
        for (int64_t i = tail0 + tid; i < hi; i += kLateV3Block) {
          const int64_t e = __ldg(ids + i);
          if (static_cast<uint64_t>(e) < static_cast<uint64_t>(kE)) {
            atomicAdd(&sH2[bank][static_cast<uint32_t>(e)], 1);
          }
        }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kLateV3Block) {
          const int64_t e = __ldg(ids + i);
          if (static_cast<uint64_t>(e) < static_cast<uint64_t>(kE)) {
            atomicAdd(&sH2[bank][static_cast<uint32_t>(e)], 1);
          }
        }
      }
    }
  }

  if (p.conf_true_out != nullptr && p.conf_m_save > 0u && p.num_tokens > 0u) {
    const auto* ids_t = static_cast<const IndexT*>(p.ids);
    const uint32_t step = p.conf_step > 0u ? p.conf_step : 1u;
    const uint32_t off = p.conf_offset;
    const uint32_t topk = p.topk;
    const uint32_t gtid_c = static_cast<uint32_t>(bid) * kLateV3Block + static_cast<uint32_t>(tid);
    const uint32_t gstr_c = static_cast<uint32_t>(gridDim.x) * kLateV3Block;
    for (uint32_t q = gtid_c; q < p.conf_m_save; q += gstr_c) {
      const uint32_t row = q * step + off;
      if (row < p.num_tokens) {
        const int64_t src_row = static_cast<int64_t>(row) * topk;
        const int64_t dst_row = static_cast<int64_t>(q) * topk;
        for (uint32_t k = 0; k < topk; ++k) {
          const int64_t raw = static_cast<int64_t>(__ldg(ids_t + src_row + k));
          int32_t hp = -1;
          if (static_cast<uint64_t>(raw) < static_cast<uint64_t>(kE)) {
            const uint32_t ue = static_cast<uint32_t>(raw);
            hp = static_cast<int32_t>((ue / kEH) * kLP + (ue % kEH));
          }
          p.conf_true_out[dst_row + k] = hp;
        }
      }
    }
  }

  __syncthreads();

  int32_t* my_bh = p.blk_hist + static_cast<int64_t>(bid) * kE;
  for (int e = tid; e < kE; e += kLateV3Block) {
    const int32_t v = sH2[0][e] + sH2[1][e];
    my_bh[e] = v;
    if (v != 0) atomicAdd(p.hist_scratch + e, v);
  }
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    sLast = (atomicAdd(p.bar_dev, 1) + 1 == static_cast<int32_t>(gridDim.x)) ? 1 : 0;
  }
  __syncthreads();
  if (!sLast) return;

  // ---- Last CTA: publish local true hist to NVLink5 board, gather all R peers, solve exact global WF!
  alignas(16) __shared__ int32_t sPeerH[kR][kE];
  __shared__ int32_t sGlobH[kE];
  __shared__ int32_t sPrefBefore[kE];
  __shared__ int64_t sDir[kR][kK];
  __shared__ int32_t sArrived[kR];
  __shared__ int32_t sAllOk;
  __shared__ int64_t sLoad[kR];
  __shared__ int32_t sQE[kNRep], sQH[kNRep], sQD[kNRep], sQAlt[kNRep];
  __shared__ int64_t sX[kNRep], sGE[kNRep];
  __shared__ int32_t sMVLoc[kNRep];
  __shared__ uint64_t sSeen[kSeenWords];
  __shared__ int32_t sNV;
  __shared__ float sEmaRed[3][8];
  __shared__ float sEmaDec;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t nle = static_cast<int64_t>(p.num_layers) * kE;
  const int64_t off_dn = kHdr + 4 * nle;
  const int64_t off_dir = (off_dn + p.num_layers + 1) & ~int64_t{1};
  const int64_t off_dp_h = (off_dir + 2 * static_cast<int64_t>(p.num_layers) * kK * 2 + 3) & ~int64_t{3};
  const int64_t off_dp_ep = off_dp_h + 2 * nle;
  const int dp_buf = p.board_epoch & 1;
  const int64_t layer_dp_h_off = off_dp_h + static_cast<int64_t>(dp_buf) * nle + static_cast<int64_t>(p.layer) * kE;

  auto* own_b = reinterpret_cast<int32_t*>(p.boards[p.me]);
  if (tid == 0) *p.bar_dev = 0;
  for (int e = tid; e < kE; e += kLateV3Block) {
    const int32_t h = p.hist_scratch[e];
    p.hist_scratch[e] = 0;
    p.split_exact[e] = 0;
    own_b[layer_dp_h_off + e] = h;
    if (p.cnt_out != nullptr && p.true_ema_decay >= 0.0f && h != 0) {
      const int home_slot = (e / kEH) * kLP + (e % kEH);
      p.cnt_out[home_slot] += h;
    }
  }
  for (int s = tid; s < kP; s += kLateV3Block) p.split[s] = 0;
  __syncthreads();
  __threadfence_system();
  if (tid == 0) {
    st_rel_sys(own_b + off_dp_ep + p.layer, p.board_epoch);
  }

  // Wait for all R DP peers to publish their exact local true histogram (st_rel_sys happens AFTER
  // each peer's jit_plan_evt, so observing ep == board_epoch guarantees BOTH dp_h AND own_dir are visible!)
  if (warp < kR) {
    const auto* pb = reinterpret_cast<const int32_t*>(p.boards[warp]);
    if (lane == 0) {
      int32_t ep = ld_acq_sys(pb + off_dp_ep + p.layer);
      if (ep != p.board_epoch && p.dp_spin_us > 0) {
        const uint64_t t0 = read_globaltimer_ns();
        const uint64_t lim = static_cast<uint64_t>(p.dp_spin_us) * 1000ULL;
        while (ep != p.board_epoch && (read_globaltimer_ns() - t0) < lim) {
          __nanosleep(200);
          ep = ld_acq_sys(pb + off_dp_ep + p.layer);
        }
      }
      sArrived[warp] = (ep == p.board_epoch) ? 1 : 0;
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

  if (!sAllOk) {
    // Defensive timeout fallback: keep home-physical mapping (split_exact already 0), zero deadlock!
    if (p.cnt_out != nullptr && p.true_ema_decay < 0.0f) {
      for (int e = tid; e < kE; e += kLateV3Block) {
        const int home_slot = (e / kEH) * kLP + (e % kEH);
        p.cnt_out[home_slot] = 0;
      }
    }
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Vectorized 128-bit NVLink5 gather of all R peers' exact local true histograms + committed replica dir
  if (warp < kR) {
    const auto* pb = reinterpret_cast<const int32_t*>(p.boards[warp]);
    wload_row<kE>(pb + layer_dp_h_off, sPeerH[warp], lane);
    if (lane < kK) {
      const int buf_idx = p.jit_epoch & 1;
      const auto* dptr = reinterpret_cast<const int64_t*>(pb + off_dir) + (buf_idx * p.num_layers + p.layer) * kK;
      sDir[warp][lane] = ld_acq_sys64(dptr + lane);
    }
  }
  __syncthreads();

  for (int e = tid; e < kE; e += kLateV3Block) {
    int32_t tot = 0;
    int32_t pb = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      const int32_t v = sPeerH[r][e];
      if (r < p.me) pb += v;
      tot += v;
    }
    sGlobH[e] = tot;
    sPrefBefore[e] = pb;
    if (p.cnt_out != nullptr && p.true_ema_decay < 0.0f) {
      const int home_slot = (e / kEH) * kLP + (e % kEH);
      p.cnt_out[home_slot] = tot;
    }
  }
  __syncthreads();

  if (p.true_hist_ema != nullptr && p.true_ema_decay > 0.0f) {
    float p_dot = 0.0f, p_n1 = 0.0f, p_n2 = 0.0f;
    for (int e = tid; e < kE; e += kLateV3Block) {
      const float cur_f = static_cast<float>(sGlobH[e]);
      const float ema_f = p.true_hist_ema[e];
      p_dot += ema_f * cur_f;
      p_n1 += ema_f * ema_f;
      p_n2 += cur_f * cur_f;
    }
    const float wd = wsum_f(p_dot), wn1 = wsum_f(p_n1), wn2 = wsum_f(p_n2);
    if (lane == 0) {
      sEmaRed[0][warp] = wd;
      sEmaRed[1][warp] = wn1;
      sEmaRed[2][warp] = wn2;
    }
    __syncthreads();
    if (tid == 0) {
      float dt = 0.0f, n1t = 0.0f, n2t = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        dt += sEmaRed[0][w];
        n1t += sEmaRed[1][w];
        n2t += sEmaRed[2][w];
      }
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
    for (int e = tid; e < kE; e += kLateV3Block) {
      p.true_hist_ema[e] = p.true_hist_ema[e] * deff + static_cast<float>(sGlobH[e]);
    }
  }

  if (warp < kR) {
    const int base = warp * kEH;
    int64_t part = 0;
#pragma unroll
    for (int o = lane; o < kEH; o += 32) part += static_cast<int64_t>(sGlobH[base + o]);
    const int64_t rsum = wsum_i64(part);
    if (lane == 0) sLoad[warp] = rsum;
  }
  __syncthreads();

  if (tid == 0) {
#pragma unroll
    for (int w = 0; w < kSeenWords; ++w) sSeen[w] = 0ULL;
    const int32_t want_ep = p.jit_epoch & 0x7FFFFFFF;
    int nv = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
#pragma unroll
      for (int k = 0; k < kK; ++k) {
        const int64_t entry = sDir[r][k];
        const int32_t ep = static_cast<int32_t>((entry >> 32) & 0x7FFFFFFF);
        const uint32_t ue = static_cast<uint32_t>(entry & 0xFFFFFFFFu);
        bool ok = (ep == want_ep) && (ue < static_cast<uint32_t>(kE)) && (static_cast<int>(ue) / kEH != r);
        if (ok) {
          const int word = ue >> 6;
          const uint64_t bit = uint64_t{1} << (ue & 63u);
          if (sSeen[word] & bit) ok = false;
          else sSeen[word] |= bit;
        }
        if (ok) {
          sQE[nv] = static_cast<int32_t>(ue);
          sQH[nv] = static_cast<int32_t>(ue) / kEH;
          sQD[nv] = r;
          sQAlt[nv] = r * kLP + kEH + k;
          sX[nv] = 0;
          sGE[nv] = static_cast<int64_t>(sGlobH[ue]);
          ++nv;
        }
      }
    }
    for (int it = 0; it < p.iters && nv > 0; ++it) {
      int64_t changed = 0;
      for (int i = 0; i < nv; ++i) {
        const int hi = sQH[i], di = sQD[i];
        int64_t nx = sX[i] + ((sLoad[hi] - sLoad[di]) >> 1);
        nx = nx > 0 ? nx : 0;
        nx = nx < sGE[i] ? nx : sGE[i];
        const int64_t dl = nx - sX[i];
        sLoad[hi] -= dl;
        sLoad[di] += dl;
        sX[i] = nx;
        changed |= dl;
      }
      if (!changed) break;
    }
    sNV = nv;
  }
  __syncthreads();

  const int32_t bm = p.block_m > 1 ? p.block_m : 1;
  if (tid < sNV) {
    const int e = sQE[tid];
    const int64_t h_tot = sGE[tid];
    int64_t mv_glob = late3_floor_mult(static_cast<int32_t>(sX[tid]), bm);
    if (mv_glob > h_tot) mv_glob = h_tot;
    if (mv_glob < static_cast<int64_t>(p.min_quota)) mv_glob = 0;

    int32_t mv_loc = 0;
    if (mv_glob > 0 && h_tot > 0) {
      const int64_t pb = static_cast<int64_t>(sPrefBefore[e]);
      const int64_t pa = pb + static_cast<int64_t>(sPeerH[p.me][e]);
      mv_loc = static_cast<int32_t>((pa * mv_glob) / h_tot - (pb * mv_glob) / h_tot);
      const int32_t alt = sQAlt[tid];
      if (mv_loc > 0) {
        p.split_exact[e] = ((tid + 1) << kAltBits) | alt;
      }
      uint32_t tc = (mv_glob >= h_tot)
                        ? static_cast<uint32_t>(kThrOne)
                        : static_cast<uint32_t>(__fdividef(
                              static_cast<float>(mv_glob) * static_cast<float>(kThrOne), static_cast<float>(h_tot)));
      if (tc > static_cast<uint32_t>(kThrOne)) tc = static_cast<uint32_t>(kThrOne);
      const int home_slot = sQH[tid] * kLP + (e - sQH[tid] * kEH);
      p.split[home_slot] = static_cast<int32_t>((tc << kAltBits) | static_cast<uint32_t>(alt));
    }
    sMVLoc[tid] = mv_loc;
  }
  __syncthreads();

  // Exact per-CTA prefix quota scan over local blk_hist (matches pclb_route_exact_v2_kernel!)
  const int ngrid = static_cast<int>(gridDim.x);
  const int nv_total = sNV;
  for (int q = warp; q < nv_total; q += 8) {
    const int32_t mv = sMVLoc[q];
    int32_t bq = 0;
    if (mv > 0) {
      const int e = sQE[q];
      const int32_t c = (lane < ngrid) ? __ldg(p.blk_hist + static_cast<int64_t>(lane) * kE + e) : 0;
      int32_t pref = c;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, pref, off);
        if (lane >= off) pref += up;
      }
      const int32_t excl = pref - c;
      if (excl < mv && c > 0) {
        const int32_t need = mv - excl;
        bq = (need >= c) ? pclb_late_v3::kQuotaAll : need;
      }
    }
    if (lane < ngrid) {
      p.blk_quota[lane * kNRep + q] = bq;
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace pclb_late_dp_v4

template <int kR, int kE, bool kUsePDL>
struct PclbLateDpRouteV4Kernel {
  static constexpr int kEH = kE / kR;
  static constexpr int kLP = kEH + pclb_common::kK;
  static constexpr int kP = kR * kLP;
  static constexpr int kNRep = kR * pclb_common::kK;

  static void run_fused_dp(
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView boards,
      tvm::ffi::TensorView split,
      tvm::ffi::TensorView split_exact,
      tvm::ffi::TensorView blk_hist,
      tvm::ffi::TensorView blk_quota,
      tvm::ffi::TensorView hist_scratch,
      tvm::ffi::TensorView bar_dev,
      tvm::ffi::Optional<tvm::ffi::TensorView> cnt_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_true_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> true_hist_ema,
      double true_ema_decay,
      int64_t conf_m_save,
      int64_t conf_step,
      int64_t conf_offset,
      int64_t me,
      int64_t layer,
      int64_t num_layers,
      int64_t board_epoch,
      int64_t jit_epoch,
      int64_t block_m,
      int64_t min_quota,
      int64_t iters,
      int64_t dp_spin_us,
      int64_t wait_plan_evt_ptr,
      int64_t wait_pull_evt_ptr) {
    using namespace host;
    using namespace pclb_late_dp_v4;
    using namespace pclb_late_v3;
    using namespace pclb_route_v2;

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
    TensorMatcher({kR}).with_dtype<int64_t>().with_device(device).verify(boards);
    TensorMatcher({kP}).with_dtype<int32_t>().with_device(device).verify(split);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(split_exact);
    TensorMatcher({static_cast<int64_t>(kLateV3MaxGrid) * kE}).with_dtype<int32_t>().with_device(device).verify(blk_hist);
    TensorMatcher({static_cast<int64_t>(kLateV3MaxGrid) * kNRep}).with_dtype<int32_t>().with_device(device).verify(blk_quota);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(hist_scratch);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(bar_dev);
    static_assert(kE <= kMaxExactE, "PclbLateDpRouteV4: kE <= 512");
    static_assert(kNRep <= kMaxExactNRep, "PclbLateDpRouteV4: kNRep <= 32");

    const uint32_t num_tokens = static_cast<uint32_t>(N.unwrap());
    const uint32_t topk = static_cast<uint32_t>(Kk.unwrap());
    const int64_t n_ids = static_cast<int64_t>(num_tokens) * topk;

    const auto dev = device.unwrap();
    cudaStream_t main_s = nullptr;
    if (wait_plan_evt_ptr != 0 || wait_pull_evt_ptr != 0) {
      main_s = LaunchKernel::resolve_device(dev);
    }
    if (wait_plan_evt_ptr != 0) {
      CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_plan_evt_ptr), 0));
    }

    // Even when n_ids == 0, launch 1 CTA so this rank still stamps off_dp_ep and peers never wait!
    uint32_t grid = (n_ids > 0) ? static_cast<uint32_t>((n_ids + 1023) / 1024) : 1u;
    if (grid > kLateV3MaxGrid) grid = kLateV3MaxGrid;
    if (grid == 0) grid = 1u;
    const int64_t n4 = (n_ids + 3) / 4;
    const int64_t chunk_elems = (n_ids > 0) ? (((n4 + grid - 1) / grid) * 4) : 0;

    auto pl = LateDpV4Params{};
    pl.ids = ids.data_ptr();
    pl.boards = static_cast<const int64_t*>(boards.data_ptr());
    pl.split = static_cast<int32_t*>(split.data_ptr());
    pl.split_exact = static_cast<int32_t*>(split_exact.data_ptr());
    pl.blk_hist = static_cast<int32_t*>(blk_hist.data_ptr());
    pl.blk_quota = static_cast<int32_t*>(blk_quota.data_ptr());
    pl.hist_scratch = static_cast<int32_t*>(hist_scratch.data_ptr());
    pl.bar_dev = static_cast<int32_t*>(bar_dev.data_ptr());
    pl.cnt_out = cnt_out.has_value() ? static_cast<int32_t*>(cnt_out.value().data_ptr()) : nullptr;
    pl.conf_true_out = (conf_true_out.has_value() && conf_m_save > 0)
                           ? static_cast<int32_t*>(conf_true_out.value().data_ptr())
                           : nullptr;
    pl.true_hist_ema = true_hist_ema.has_value() ? static_cast<float*>(true_hist_ema.value().data_ptr()) : nullptr;
    pl.true_ema_decay = static_cast<float>(true_ema_decay);
    pl.n_ids = n_ids;
    pl.chunk_elems = chunk_elems;
    pl.num_tokens = num_tokens;
    pl.topk = topk;
    pl.conf_m_save = static_cast<uint32_t>(conf_m_save > 0 ? conf_m_save : 0);
    pl.conf_step = static_cast<uint32_t>(conf_step > 0 ? conf_step : 1);
    pl.conf_offset = static_cast<uint32_t>(conf_offset > 0 ? conf_offset : 0);
    pl.me = static_cast<int32_t>(me);
    pl.layer = static_cast<int32_t>(layer);
    pl.num_layers = static_cast<int32_t>(num_layers);
    pl.board_epoch = static_cast<int32_t>(board_epoch & 0x7FFFFFFF);
    pl.jit_epoch = static_cast<int32_t>(jit_epoch & 0x7FFFFFFF);
    pl.block_m = static_cast<int32_t>(block_m > 0 ? block_m : 1);
    pl.min_quota = static_cast<int32_t>(min_quota > 0 ? min_quota : 1);
    pl.iters = static_cast<int32_t>(iters > 0 ? iters : 1);
    pl.dp_spin_us = static_cast<int32_t>(dp_spin_us > 0 ? dp_spin_us : 0);

    static const FastDivU32 kHomeDiv = make_fast_div(static_cast<uint32_t>(kEH));
    const auto pr = ExactRouteParams{
        .ids = ids.data_ptr(),
        .split_exact = static_cast<const int32_t*>(split_exact.data_ptr()),
        .blk_quota = static_cast<const int32_t*>(blk_quota.data_ptr()),
        .n_ids = n_ids,
        .chunk_elems = chunk_elems,
        .num_logical = static_cast<uint32_t>(kE),
        .num_local = static_cast<uint32_t>(kLP),
        .n_rep = static_cast<uint32_t>(kNRep),
        .home_div = kHomeDiv,
    };

    if (is_i64) {
      LaunchKernel(grid, kLateV3Block, dev).enable_pdl(kUsePDL)(
          pclb_late_dp_v4_kernel<kR, kE, int64_t, kUsePDL>, pl);
      if (wait_pull_evt_ptr != 0) {
        CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_pull_evt_ptr), 0));
      }
      if (n_ids > 0) {
        LaunchKernel(grid, kRouteBlock, dev).enable_pdl(kUsePDL)(
            pclb_route_exact_v2_kernel<int64_t, kUsePDL>, pr);
      }
    } else {
      LaunchKernel(grid, kLateV3Block, dev).enable_pdl(kUsePDL)(
          pclb_late_dp_v4_kernel<kR, kE, int32_t, kUsePDL>, pl);
      if (wait_pull_evt_ptr != 0) {
        CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_pull_evt_ptr), 0));
      }
      if (n_ids > 0) {
        LaunchKernel(grid, kRouteBlock, dev).enable_pdl(kUsePDL)(
            pclb_route_exact_v2_kernel<int32_t, kUsePDL>, pr);
      }
    }
  }
};

}  // namespace sglang
