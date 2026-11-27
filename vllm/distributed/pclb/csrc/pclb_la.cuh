// Generalized templated PCLB Lookahead Step Kernel <kR, kE, kTopK> (kK=2):
// Supports DeepSeek-V4.1 (384,6), GLM-5.3-Flash (288,8), GLM-5.3/HY-4 (256,8),
// Inkling-FP8-block (256,6), and Mistral-Large-3 (128,4), with configurable
// score_act (0=sqrt_softplus, 1=sigmoid, 2=linear) and optional bias (nullptr OK).
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/algorithm.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include "pclb_common.cuh"

namespace sglang {

namespace pclb_la {

using namespace sglang::pclb_common;

constexpr uint32_t kMaxCountBlocks = 64;
constexpr uint32_t kRowsPerWarp = 4;
enum : int { kStatBlocks = 0, kStatPred = 1, kStatIdle = 2, kStatFallback = 3, kStatNoPred = 4, kStatWords = 5 };

__device__ __forceinline__ float apply_score_act(float x, int32_t act) {
  if (act == 0) return device::activation::sqrt_softplus(x);
  if (act == 1) return 1.0f / (1.0f + __expf(-x));
  return x;
}

template <int kR, int kE>
union LaSharedMem {
  static constexpr int kNRep = kR * kK;
  static constexpr int kKeyPitch = key_pitch_for_e<kE>();
  static constexpr int kSeenWords = (kE + 63) / 64;
  struct {
    int32_t hist[kE];
    int32_t hist_near[kE];
    int32_t sBlockRows;
    uint32_t s_key[kWarps][32 * kKeyPitch];
  } cnt;
  struct {
    alignas(16) int32_t sC[kR][kE];
    alignas(16) int32_t sBuf[kWarps][kE];
    int32_t sG[kE];
    int32_t sCSum[kE];
    int32_t sB[kR];
    int32_t sHdr[kR][8];
    int32_t sSum[kR];
    int32_t sDone[kR];
    int32_t sState[kR];
    int32_t sDonor[kR];
    int32_t sAlphaQ10[kR];
    float sCPMean[kR];
    float sCPInvNorm[kR];
    int64_t sWarpTail[kWarps];
    int64_t sDir[kR][kK];
    int32_t sAnyPred;
    int32_t sDirMatch;
    int32_t sQE[kNRep];
    int32_t sQD[kNRep];
    int32_t sQAlt[kNRep];
    int32_t sX[kNRep];
    int32_t sLD[kR];
    uint64_t sSeen[kSeenWords];
  } thr;
};

struct Params {
  const float* __restrict__ logits;
  const float* __restrict__ bias;      // optional (nullptr for Inkling / Mistral)
  const float* __restrict__ bias_alt;  // optional
  const int32_t* __restrict__ ids;     // optional
  int32_t* __restrict__ c_next;
  int32_t* __restrict__ c_near_next;
  int32_t* __restrict__ done_next;
  int32_t* __restrict__ la_bar_next;
  const int64_t* __restrict__ boards;
  const int32_t* __restrict__ ghist;
  const int32_t* __restrict__ rep;
  int32_t* __restrict__ rep_out;
  int32_t* __restrict__ split;
  int32_t* __restrict__ stat;
  int16_t* __restrict__ la_top_out;
  float* __restrict__ la_snr_out;
  const float* __restrict__ hnorm;
  const uint32_t* __restrict__ conf_S;
  const int32_t* __restrict__ conf_tail;
  const int32_t* __restrict__ dual_q12;
  const float* __restrict__ dual_snr_thr;
  const int32_t* __restrict__ g_plan;
  const int32_t* __restrict__ split_plan;
  const int32_t* __restrict__ exp_dir;
  int64_t logits_stride;
  int64_t ids_stride;
  uint32_t n_rows;
  uint32_t count_blocks;
  uint32_t conf_m_save;
  uint32_t conf_stride;
  int32_t layer;
  int32_t num_layers;
  int32_t epoch;
  int32_t min_quota;
  int32_t block_m;
  int32_t alt_token_id;
  int32_t iters;
  int32_t dry;
  int32_t count_mode;
  float thr_z;
  int32_t use_done;
  int32_t donor_mode;
  float donor_tau;
  int32_t jit_epoch;
  int32_t use_ghist;
  int32_t score_act;  // 0=sqrt_softplus, 1=sigmoid, 2=linear
};

__device__ __forceinline__ int32_t fast_floor_mult_i32(int32_t a, int32_t block_m) {
  if (a <= 0) return 0;
  const uint32_t bm = static_cast<uint32_t>(block_m);
  if ((bm & (bm - 1u)) == 0u) return a & ~static_cast<int32_t>(bm - 1u);
  return (a / block_m) * block_m;
}

template <int kR, int kE, int kTopK>
__device__ void count_rows(const Params& p, LaSharedMem<kR, kE>& sm, uint32_t cbid) {
  static_assert(kE % 32 == 0, "kE must be divisible by 32");
  constexpr int kPerLane = kE / 32;
  constexpr int kDualK = 2 * kTopK;
  constexpr int kKeyPitch = key_pitch_for_e<kE>();

  int32_t* hist = sm.cnt.hist;
  int32_t* hist_near = sm.cnt.hist_near;
  const bool dual_on = (p.count_mode == 0 && p.donor_mode >= 4);
  for (int e = threadIdx.x; e < kE; e += kBlock) {
    hist[e] = 0;
    if (dual_on || p.c_near_next != nullptr) hist_near[e] = 0;
  }
  if (threadIdx.x == 0) sm.cnt.sBlockRows = 0;
  __syncthreads();
  const uint32_t warp = threadIdx.x / 32;
  const int lane = static_cast<int>(threadIdx.x % 32);
  int32_t my_rows = 0;
  const bool aligned4 =
      ((reinterpret_cast<uintptr_t>(p.logits) |
        (p.bias != nullptr ? reinterpret_cast<uintptr_t>(p.bias) : uintptr_t{0}) |
        (static_cast<uintptr_t>(p.logits_stride) * sizeof(float))) &
       15u) == 0u &&
      (p.bias_alt == nullptr || (reinterpret_cast<uintptr_t>(p.bias_alt) & 15u) == 0u);

  const uint32_t cs = p.conf_stride > 0u ? p.conf_stride : 1u;
  const bool cs_pow2 = (cs & (cs - 1u)) == 0u;
  const uint32_t cs_shift = cs_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int>(cs)) - 1) : 0u;
  const uint32_t cs_mask = cs - 1u;
  const int base_e = lane * kPerLane;
  uint32_t* my_skey = &sm.cnt.s_key[warp][lane * kKeyPitch];
  const float snr_thr =
      (p.donor_mode == 5 && p.dual_snr_thr != nullptr) ? __ldg(p.dual_snr_thr) : 0.0f;

  for (uint32_t row = cbid * kWarps + warp; row < p.n_rows; row += p.count_blocks * kWarps) {
    ++my_rows;
    const float* x = p.logits + static_cast<int64_t>(row) * p.logits_stride;
    const float* b = p.bias;
    if (p.ids != nullptr && p.bias_alt != nullptr &&
        p.ids[static_cast<int64_t>(row) * p.ids_stride] == p.alt_token_id) {
      b = p.bias_alt;
    }
    const uint32_t q_slot = cs_pow2 ? (row >> cs_shift) : (row / cs);
    const bool on_stride = cs_pow2 ? ((row & cs_mask) == 0u) : ((row % cs) == 0u);
    const bool save_row =
        (p.la_top_out != nullptr) && (p.conf_m_save > 0u) && on_stride && (q_slot < p.conf_m_save);
    const uint32_t save_slot = save_row ? q_slot : 0u;

    uint32_t key[kPerLane];
    if constexpr (kPerLane % 4 == 0) {
      if (aligned4) {
        constexpr int kU = kPerLane / 4;
        const auto* x4 = reinterpret_cast<const float4*>(x + base_e);
        const auto* b4 = (b != nullptr) ? reinterpret_cast<const float4*>(b + base_e) : nullptr;
#pragma unroll
        for (int u = 0; u < kU; ++u) {
          const float4 xv = x4[u];
          const float4 bv = (b4 != nullptr) ? b4[u] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          const float xa[4] = {xv.x, xv.y, xv.z, xv.w};
          const float ba[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
          for (int bb = 0; bb < 4; ++bb) {
            const float v = apply_score_act(xa[bb], p.score_act) + ba[bb];
            const float fv = (v == v) ? (v + 0.0f) : -1e30f;
            const uint32_t k = order_key(fv);
            key[u * 4 + bb] = k;
            my_skey[u * 4 + bb] = k;
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
          const float bv = (b != nullptr) ? b[base_e + j] : 0.0f;
          const float v = apply_score_act(x[base_e + j], p.score_act) + bv;
          const float fv = (v == v) ? (v + 0.0f) : -1e30f;
          const uint32_t k = order_key(fv);
          key[j] = k;
          my_skey[j] = k;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        const float bv = (b != nullptr) ? b[base_e + j] : 0.0f;
        const float v = apply_score_act(x[base_e + j], p.score_act) + bv;
        const float fv = (v == v) ? (v + 0.0f) : -1e30f;
        const uint32_t k = order_key(fv);
        key[j] = k;
        my_skey[j] = k;
      }
    }

    device::merge_sort(key);
    uint32_t my_key = 0u, my_lane = 0u, my_run = 0u;
    uint32_t prev_key = 0u, prev_lane = 32u, run = 0u;
    if (!dual_on) {
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        const uint32_t m = device::warp::reduce_max(key[0]);
        const uint32_t winner = device::warp::reduce_min(key[0] == m ? static_cast<uint32_t>(lane) : 32u);
        const bool pop = (static_cast<uint32_t>(lane) == winner);
#pragma unroll
        for (int i = 0; i + 1 < kPerLane; ++i) {
          key[i] = pop ? key[i + 1] : key[i];
        }
        key[kPerLane - 1] = pop ? 0u : key[kPerLane - 1];
        run = (m == prev_key && winner == prev_lane) ? (run + 1u) : 0u;
        prev_key = m;
        prev_lane = winner;
        if (lane == k) {
          my_key = m;
          my_lane = winner;
          my_run = run;
        }
      }
      __syncwarp();
      if (lane < kTopK) {
        uint32_t hits = 0u;
        const uint32_t* lrow = &sm.cnt.s_key[warp][my_lane * kKeyPitch];
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
          hits |= (lrow[j] == my_key ? 1u : 0u) << j;
        }
        for (uint32_t rr = 0; rr < my_run; ++rr) hits &= (hits - 1u);
        const int expert = static_cast<int>(my_lane) * kPerLane + (__ffs(static_cast<int>(hits)) - 1);
        if (expert >= 0 && expert < kE) atomicAdd(&hist[expert], 1);
        if (save_row) {
          p.la_top_out[static_cast<int64_t>(save_slot) * kTopK + lane] =
              (expert >= 0 && expert < kE) ? static_cast<int16_t>(expert) : int16_t{-1};
        }
      }
    } else {
      uint32_t kk_hi = 0u, kk_lo = 0u;
#pragma unroll
      for (int k = 0; k < kDualK; ++k) {
        const uint32_t m = device::warp::reduce_max(key[0]);
        const uint32_t winner = device::warp::reduce_min(key[0] == m ? static_cast<uint32_t>(lane) : 32u);
        const bool pop = (static_cast<uint32_t>(lane) == winner);
#pragma unroll
        for (int i = 0; i + 1 < kPerLane; ++i) {
          key[i] = pop ? key[i + 1] : key[i];
        }
        key[kPerLane - 1] = pop ? 0u : key[kPerLane - 1];
        run = (m == prev_key && winner == prev_lane) ? (run + 1u) : 0u;
        prev_key = m;
        prev_lane = winner;
        if (k == kTopK - 1) kk_hi = m;
        if (k == kTopK) kk_lo = m;
        if (lane == k) {
          my_key = m;
          my_lane = winner;
          my_run = run;
        }
      }
      const float margin = fmaxf(key_to_float(kk_hi) - key_to_float(kk_lo), 0.0f);
      const float hn = (p.donor_mode == 5 && p.hnorm != nullptr) ? p.hnorm[row] : 1.0f;
      const float snr = hn * margin;
      const int32_t inc = (p.donor_mode == 5 && snr_thr > 0.0f && snr < snr_thr) ? 0x10000 : 1;
      __syncwarp();
      if (lane < kDualK) {
        uint32_t hits = 0u;
        const uint32_t* lrow = &sm.cnt.s_key[warp][my_lane * kKeyPitch];
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
          hits |= (lrow[j] == my_key ? 1u : 0u) << j;
        }
        for (uint32_t rr = 0; rr < my_run; ++rr) hits &= (hits - 1u);
        const int expert = static_cast<int>(my_lane) * kPerLane + (__ffs(static_cast<int>(hits)) - 1);
        if (expert >= 0 && expert < kE) {
          if (lane < kTopK) atomicAdd(&hist[expert], inc);
          else atomicAdd(&hist_near[expert], inc);
        }
        if (save_row) {
          p.la_top_out[static_cast<int64_t>(save_slot) * kDualK + lane] =
              (expert >= 0 && expert < kE) ? static_cast<int16_t>(expert) : int16_t{-1};
        }
      }
      if (save_row && lane == 0 && p.la_snr_out != nullptr) {
        p.la_snr_out[save_slot] = snr;
      }
    }
  }

  if (p.la_bar_next == nullptr && lane == 0 && my_rows > 0) atomicAdd(&sm.cnt.sBlockRows, my_rows);
  __syncthreads();
  for (int e = threadIdx.x; e < kE; e += kBlock) {
    if (hist[e] != 0) atomicAdd(p.c_next + e, hist[e]);
    if (p.c_near_next != nullptr && hist_near[e] != 0) atomicAdd(p.c_near_next + e, hist_near[e]);
  }
  if (p.done_next != nullptr) {
    __syncthreads();
    if (p.la_bar_next != nullptr) {
      __threadfence();
      if (threadIdx.x == 0) {
        if (atomicAdd(p.la_bar_next, 1) + 1 == static_cast<int32_t>(p.count_blocks)) {
          *p.la_bar_next = 0;
          __threadfence_system();
          st_rel_sys(p.done_next, static_cast<int32_t>(p.n_rows));
        }
      }
    } else {
      __threadfence_system();
      if (threadIdx.x == 0 && sm.cnt.sBlockRows > 0) atomicAdd(p.done_next, sm.cnt.sBlockRows);
    }
  }
}

template <int kR, int kE, int kTopK>
__device__ void solve_thresholds(const Params& p, LaSharedMem<kR, kE>& sm) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kNRep = kR * kK;
  constexpr int kSeenWords = (kE + 63) / 64;
  auto& st = sm.thr;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int64_t nle = static_cast<int64_t>(p.num_layers) * kE;
  const int64_t off_c = kHdr + static_cast<int64_t>(p.layer) * kE;
  const int64_t off_t = off_c + nle;
  const int64_t off_d = off_c + 2 * nle;
  const int64_t off_cp = off_c + 3 * nle;
  const int64_t off_dn = kHdr + 4 * nle;
  const int64_t off_dir = (off_dn + p.num_layers + 1) & ~int64_t{1};

  if (p.g_plan != nullptr && p.jit_epoch > 0) {
    if (warp < kR && lane < kK) {
      const auto* b = reinterpret_cast<const int32_t*>(p.boards[warp]);
      const int buf_idx = p.jit_epoch & 1;
      const auto* dptr = reinterpret_cast<const int64_t*>(b + off_dir) + (buf_idx * p.num_layers + p.layer) * kK;
      st.sDir[warp][lane] = ld_acq_sys64(dptr + lane);
    }
    if (p.split_plan != nullptr && p.exp_dir != nullptr && !p.dry) {
      __syncthreads();
      if (warp == 0) {
        bool ok = true;
        if (lane < kNRep) {
          const int64_t entry = st.sDir[lane / kK][lane % kK];
          const int32_t ep = static_cast<int32_t>((entry >> 32) & 0x7FFFFFFF);
          const int32_t ue = static_cast<int32_t>(entry & 0xFFFFFFFFu);
          const int32_t ee = p.exp_dir[lane];
          ok = (ee >= 0) && (ep == (p.jit_epoch & 0x7FFFFFFF)) && (ue == ee);
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, ok);
        if (lane == 0) st.sDirMatch = (mask == 0xffffffffu) ? 1 : 0;
      }
      __syncthreads();
      if (st.sDirMatch != 0) {
        for (int s = tid; s < kP; s += kBlock) p.split[s] = p.split_plan[s];
        if (p.rep_out != nullptr && tid == 0) {
#pragma unroll
          for (int w = 0; w < kSeenWords; ++w) st.sSeen[w] = 0ULL;
          for (int r = 0; r < kR; ++r) {
            for (int k = 0; k < kK; ++k) {
              const int q = r * kK + k;
              const uint32_t ue = static_cast<uint32_t>(st.sDir[r][k] & 0xFFFFFFFFu);
              bool ok = (ue < static_cast<uint32_t>(kE)) && (static_cast<int>(ue) / kEH != r);
              if (ok) {
                const int word = ue >> 6;
                const uint64_t bit = uint64_t{1} << (ue & 63u);
                if (st.sSeen[word] & bit) ok = false;
                else st.sSeen[word] |= bit;
              }
              p.rep_out[3 * q + 0] = ok ? static_cast<int32_t>(ue) : -1;
              p.rep_out[3 * q + 1] = ok ? r : -1;
              p.rep_out[3 * q + 2] = ok ? (r * kLP + kEH + k) : -1;
            }
          }
        }
        if (tid == 0) {
          atomicAdd(p.stat + kStatBlocks, 1);
          atomicAdd(p.stat + kStatPred, kR);
        }
        return;
      }
    }
    for (int e = tid; e < kE; e += kBlock) {
      const int32_t gv = p.g_plan[e];
      st.sG[e] = gv > 0 ? gv : 0;
    }
    if (!p.dry) {
      for (int s = tid; s < kP; s += kBlock) p.split[s] = 0;
    }
    if (tid == 0) {
      atomicAdd(p.stat + kStatBlocks, 1);
      atomicAdd(p.stat + kStatPred, kR);
    }
    __syncthreads();
    if (warp < kR) {
      const int base = warp * kEH;
      int32_t part = 0;
#pragma unroll
      for (int o = lane; o < kEH; o += 32) part += st.sG[base + o];
      const int32_t rsum = wsum_i(part);
      if (lane == 0) st.sB[warp] = rsum;
    }
    __syncthreads();
    if (warp != 0) return;
    goto phase5;
  }

  if (warp < kR) {
    const auto* b = reinterpret_cast<const int32_t*>(p.boards[warp]);
    if (lane == 0) st.sHdr[warp][kEpoch] = ld_acq_sys(b + kEpoch);
    __syncwarp();
    if (lane >= 1 && lane < 8) st.sHdr[warp][lane] = ld_b32(b + lane);
    if (lane == 0) {
      st.sB[warp] = 0;
      st.sDonor[warp] = warp;
      st.sAlphaQ10[warp] = 0;
      st.sCPMean[warp] = 0.0f;
      st.sCPInvNorm[warp] = 0.0f;
      st.sDone[warp] = p.use_done ? ld_acq_sys(b + off_dn + p.layer) : 0;
    }
    if (p.jit_epoch > 0 && lane < kK) {
      const int buf_idx = p.jit_epoch & 1;
      const auto* dptr = reinterpret_cast<const int64_t*>(b + off_dir) + (buf_idx * p.num_layers + p.layer) * kK;
      st.sDir[warp][lane] = ld_acq_sys64(dptr + lane);
    }
    __syncwarp();
    if (p.use_done) {
      if (lane == 0) {
        const bool same = st.sHdr[warp][kEpoch] == p.epoch;
        int s = kFallback;
        if (same && st.sHdr[warp][kNTok] <= 0) {
          s = kIdle;
        } else if (same && st.sHdr[warp][kNTok] > 0 && st.sHdr[warp][kLARows] > 0 && st.sDone[warp] == st.sHdr[warp][kLARows]) {
          s = kPred;
        }
        st.sState[warp] = s;
      }
      __syncwarp();
      if (st.sState[warp] == kPred) {
        const int32_t csum = wload_row_sum<kE>(b + off_c, st.sC[warp], lane);
        if (lane == 0) st.sSum[warp] = csum;
      } else if (lane == 0) {
        st.sSum[warp] = 0;
      }
    } else {
      const int32_t csum = wload_row_sum<kE>(b + off_c, st.sC[warp], lane);
      if (lane == 0) {
        st.sSum[warp] = csum;
        const bool same = st.sHdr[warp][kEpoch] == p.epoch;
        int s = kFallback;
        if (same && st.sHdr[warp][kNTok] <= 0) s = kIdle;
        else if (same && st.sHdr[warp][kNTok] > 0 && st.sHdr[warp][kLA6] > 0 && csum == st.sHdr[warp][kLA6]) s = kPred;
        st.sState[warp] = s;
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    int n_pred = 0, n_idle = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      n_pred += st.sState[r] == kPred;
      n_idle += st.sState[r] == kIdle;
    }
    st.sAnyPred = n_pred > 0;
    atomicAdd(p.stat + kStatPred, n_pred);
    atomicAdd(p.stat + kStatIdle, n_idle);
    atomicAdd(p.stat + kStatFallback, kR - n_pred - n_idle);
    atomicAdd(p.stat + (n_pred > 0 ? kStatBlocks : kStatNoPred), 1);
  }
  __syncthreads();
  if (!st.sAnyPred && p.jit_epoch == 0) return;

  form_predicted_G<kR, kE, kTopK>(
      p.boards, p.ghist, p.conf_S, p.conf_tail, p.dual_q12, st.sC, st.sBuf, st.sG, st.sCSum, st.sHdr, st.sSum,
      st.sState, st.sDonor, st.sAlphaQ10, st.sCPMean, st.sCPInvNorm, st.sWarpTail, st.sAnyPred != 0, off_t, off_d,
      off_cp, p.epoch, p.use_ghist, p.donor_mode, p.donor_tau, p.count_mode, tid, warp, lane);

  if (warp < kR) {
    const int base = warp * kEH;
    int32_t part = 0;
#pragma unroll
    for (int o = lane; o < kEH; o += 32) part += st.sG[base + o];
    const int32_t rsum = wsum_i(part);
    if (lane == 0) st.sB[warp] = rsum;
  }
  if (p.jit_epoch > 0 && !p.dry) {
    for (int s = tid; s < kP; s += kBlock) p.split[s] = 0;
  }
  __syncthreads();
  if (warp != 0) return;

phase5:
  if (lane == 0) {
    if (p.jit_epoch > 0) {
#pragma unroll
      for (int w = 0; w < kSeenWords; ++w) st.sSeen[w] = 0ULL;
      const int32_t want_ep = p.jit_epoch & 0x7FFFFFFF;
      for (int r = 0; r < kR; ++r) {
        for (int k = 0; k < kK; ++k) {
          const int q = r * kK + k;
          const int64_t entry = st.sDir[r][k];
          const int32_t ep = static_cast<int32_t>((entry >> 32) & 0x7FFFFFFF);
          const uint32_t ue = static_cast<uint32_t>(entry & 0xFFFFFFFFu);
          bool ok = (ep == want_ep) && (ue < static_cast<uint32_t>(kE)) && (static_cast<int>(ue) / kEH != r);
          if (ok) {
            const int word = ue >> 6;
            const uint64_t bit = uint64_t{1} << (ue & 63u);
            if (st.sSeen[word] & bit) ok = false;
            else st.sSeen[word] |= bit;
          }
          st.sQE[q] = ok ? static_cast<int32_t>(ue) : -1;
          st.sQD[q] = ok ? r : 0;
          st.sQAlt[q] = ok ? (r * kLP + kEH + k) : -1;
          st.sX[q] = 0;
          if (p.rep_out != nullptr) {
            p.rep_out[3 * q + 0] = st.sQE[q];
            p.rep_out[3 * q + 1] = ok ? r : -1;
            p.rep_out[3 * q + 2] = st.sQAlt[q];
          }
        }
      }
    } else {
#pragma unroll
      for (int q = 0; q < kNRep; ++q) {
        const int e = p.rep[3 * q], d = p.rep[3 * q + 1];
        const bool ok = e >= 0 && e < kE && d >= 0 && d < kR && d != e / kEH;
        st.sQE[q] = ok ? e : -1;
        st.sQD[q] = ok ? d : 0;
        st.sQAlt[q] = ok ? p.rep[3 * q + 2] : -1;
        st.sX[q] = 0;
      }
    }
    if (!p.dry) {
#pragma unroll
      for (int r = 0; r < kR; ++r) st.sLD[r] = st.sB[r];
      for (int it = 0; it < p.iters; ++it) {
        bool changed = false;
        for (int q = 0; q < kNRep; ++q) {
          const int e = st.sQE[q];
          if (e < 0) continue;
          const int h = e / kEH, d = st.sQD[q];
          int32_t nx = st.sX[q] + (st.sLD[h] - st.sLD[d]) / 2;
          nx = nx < 0 ? 0 : nx;
          nx = nx > st.sG[e] ? st.sG[e] : nx;
          if (nx != st.sX[q]) {
            st.sLD[h] -= nx - st.sX[q];
            st.sLD[d] += nx - st.sX[q];
            st.sX[q] = nx;
            changed = true;
          }
        }
        if (!changed) break;
      }
    }
  }
  if (p.dry) return;
  __syncwarp();
  if (lane < kNRep) {
    const int e = st.sQE[lane];
    if (e >= 0) {
      const int32_t xq = fast_floor_mult_i32(st.sX[lane], p.block_m);
      int64_t thr = 0;
      if (xq >= p.min_quota) {
        const uint64_t g = st.sG[e] > 0 ? static_cast<uint64_t>(st.sG[e]) : 1ULL;
        const uint64_t t = (static_cast<uint64_t>(xq) << kThrBits) / g;
        thr = static_cast<int64_t>(t < static_cast<uint64_t>(kThrOne) ? t : static_cast<uint64_t>(kThrOne));
      }
      const int slot = (e / kEH) * kLP + e % kEH;
      p.split[slot] = thr > 0 ? static_cast<int32_t>((thr << kAltBits) | st.sQAlt[lane]) : 0;
    }
  }
}

template <int kR, int kE, int kTopK>
__global__ void __launch_bounds__(kBlock) pclb_la_step_kernel(const Params __grid_constant__ p) {
  __shared__ LaSharedMem<kR, kE> sm;
  if (p.layer >= 0) {
    if (blockIdx.x == 0) solve_thresholds<kR, kE, kTopK>(p, sm);
    else count_rows<kR, kE, kTopK>(p, sm, blockIdx.x - 1u);
  } else {
    count_rows<kR, kE, kTopK>(p, sm, blockIdx.x);
  }
}

}  // namespace pclb_la

template <int kR, int kE, int kTopK>
struct PclbLaStepKernel {
  static constexpr auto kernel = pclb_la::pclb_la_step_kernel<kR, kE, kTopK>;
  static constexpr int kEH = kE / kR;
  static constexpr int kLP = kEH + pclb_common::kK;
  static constexpr int kP = kR * kLP;
  static constexpr int kNRep = kR * pclb_common::kK;
  static constexpr int kDualK = 2 * kTopK;

  static void run(
      tvm::ffi::TensorView logits,
      tvm::ffi::Optional<tvm::ffi::TensorView> bias,
      tvm::ffi::Optional<tvm::ffi::TensorView> bias_alt,
      tvm::ffi::Optional<tvm::ffi::TensorView> ids,
      tvm::ffi::Optional<tvm::ffi::TensorView> c_next,
      tvm::ffi::Optional<tvm::ffi::TensorView> c_near_next,
      tvm::ffi::Optional<tvm::ffi::TensorView> done_next,
      tvm::ffi::Optional<tvm::ffi::TensorView> la_bar_next,
      tvm::ffi::TensorView boards,
      tvm::ffi::TensorView ghist,
      tvm::ffi::TensorView rep,
      tvm::ffi::Optional<tvm::ffi::TensorView> rep_out,
      tvm::ffi::TensorView split,
      tvm::ffi::TensorView stat,
      tvm::ffi::Optional<tvm::ffi::TensorView> la_top_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> la_snr_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> hnorm,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_S,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_tail,
      tvm::ffi::Optional<tvm::ffi::TensorView> dual_q12,
      tvm::ffi::Optional<tvm::ffi::TensorView> dual_snr_thr,
      tvm::ffi::Optional<tvm::ffi::TensorView> g_plan,
      tvm::ffi::Optional<tvm::ffi::TensorView> split_plan,
      tvm::ffi::Optional<tvm::ffi::TensorView> exp_dir,
      tvm::ffi::TensorView cfg_cpu,
      double thr_z,
      double donor_tau) {
    using namespace host;
    using namespace pclb_la;
    auto N = SymbolicSize{"n_rows"};
    auto S = SymbolicSize{"logits_stride"};
    auto S1 = SymbolicSize{"logits_col_stride"};
    auto W = SymbolicSize{"stat_words"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, kE}).with_strides({S, S1}).with_dtype<float>().with_device(device).verify(logits);
    RuntimeCheck(N.unwrap() == 0 || S1.unwrap() == 1, "pclb_la_step: logits cols must be contiguous");
    TensorMatcher({kR}).with_dtype<int64_t>().with_device(device).verify(boards);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(ghist);
    TensorMatcher({kNRep * 3}).with_dtype<int32_t>().with_device(device).verify(rep);
    TensorMatcher({kP}).with_dtype<int32_t>().with_device(device).verify(split);
    TensorMatcher({W}).with_dtype<int32_t>().with_device(device).verify(stat);
    TensorMatcher({18}).with_dtype<int64_t>().with_device<kDLCPU>().verify(cfg_cpu);
    const auto* c = static_cast<const int64_t*>(cfg_cpu.data_ptr());
    const int64_t layer = c[0], num_layers = c[1], epoch = c[2], min_quota = c[3], block_m = c[4];
    const int64_t alt_token_id = c[5], iters = c[6], dry = c[7], count_mode = c[8], use_done = c[9];
    const int64_t donor_mode = c[10], jit_epoch = c[11], use_ghist = c[12], conf_m_save = c[13];
    const int64_t conf_stride = c[14], wait_evt_ptr = c[15], max_count_blocks = c[16], score_act = c[17];

    auto p = Params{};
    p.logits = static_cast<const float*>(logits.data_ptr());
    p.bias = bias.has_value() ? static_cast<const float*>(bias.value().data_ptr()) : nullptr;
    p.boards = static_cast<const int64_t*>(boards.data_ptr());
    p.ghist = static_cast<const int32_t*>(ghist.data_ptr());
    p.rep = static_cast<const int32_t*>(rep.data_ptr());
    p.split = static_cast<int32_t*>(split.data_ptr());
    p.stat = static_cast<int32_t*>(stat.data_ptr());
    p.logits_stride = N.unwrap() == 0 ? int64_t{kE} : static_cast<int64_t>(S.unwrap());
    p.n_rows = static_cast<uint32_t>(N.unwrap());
    p.conf_m_save = static_cast<uint32_t>(conf_m_save > 0 ? conf_m_save : 0);
    p.conf_stride = static_cast<uint32_t>(conf_stride > 0 ? conf_stride : 1);
    p.layer = static_cast<int32_t>(layer);
    p.num_layers = static_cast<int32_t>(num_layers);
    p.epoch = static_cast<int32_t>(epoch & 0x7FFFFFFF);
    p.min_quota = static_cast<int32_t>(min_quota);
    p.block_m = static_cast<int32_t>(block_m);
    p.alt_token_id = static_cast<int32_t>(alt_token_id);
    p.iters = static_cast<int32_t>(iters);
    p.dry = dry != 0;
    p.count_mode = static_cast<int32_t>(count_mode);
    p.thr_z = static_cast<float>(thr_z);
    p.use_done = use_done != 0;
    p.donor_mode = static_cast<int32_t>(donor_mode);
    p.donor_tau = static_cast<float>(donor_tau);
    p.jit_epoch = static_cast<int32_t>(jit_epoch & 0x7FFFFFFF);
    p.use_ghist = use_ghist != 0;
    p.score_act = static_cast<int32_t>(score_act);
    if (la_top_out.has_value()) p.la_top_out = static_cast<int16_t*>(la_top_out.value().data_ptr());
    if (la_snr_out.has_value()) p.la_snr_out = static_cast<float*>(la_snr_out.value().data_ptr());
    if (hnorm.has_value()) p.hnorm = static_cast<const float*>(hnorm.value().data_ptr());
    if (conf_S.has_value()) p.conf_S = static_cast<const uint32_t*>(conf_S.value().data_ptr());
    if (conf_tail.has_value()) p.conf_tail = static_cast<const int32_t*>(conf_tail.value().data_ptr());
    if (dual_q12.has_value()) p.dual_q12 = static_cast<const int32_t*>(dual_q12.value().data_ptr());
    if (dual_snr_thr.has_value()) p.dual_snr_thr = static_cast<const float*>(dual_snr_thr.value().data_ptr());
    if (g_plan.has_value()) p.g_plan = static_cast<const int32_t*>(g_plan.value().data_ptr());
    if (split_plan.has_value()) p.split_plan = static_cast<const int32_t*>(split_plan.value().data_ptr());
    if (exp_dir.has_value()) p.exp_dir = static_cast<const int32_t*>(exp_dir.value().data_ptr());
    if (c_next.has_value()) p.c_next = static_cast<int32_t*>(c_next.value().data_ptr());
    if (c_near_next.has_value()) p.c_near_next = static_cast<int32_t*>(c_near_next.value().data_ptr());
    if (done_next.has_value()) p.done_next = static_cast<int32_t*>(done_next.value().data_ptr());
    if (la_bar_next.has_value()) p.la_bar_next = static_cast<int32_t*>(la_bar_next.value().data_ptr());
    if (rep_out.has_value()) p.rep_out = static_cast<int32_t*>(rep_out.value().data_ptr());
    if (bias_alt.has_value()) p.bias_alt = static_cast<const float*>(bias_alt.value().data_ptr());
    if (ids.has_value() && p.bias_alt != nullptr) {
      const auto words = is_type<int64_t>(ids.value().dtype()) ? 2 : 1;
      p.ids = static_cast<const int32_t*>(ids.value().data_ptr());
      p.ids_stride = static_cast<int64_t>(ids.value().stride(0)) * words;
    }
    const uint32_t cb_cap =
        (max_count_blocks > 0 && static_cast<uint32_t>(max_count_blocks) < kMaxCountBlocks)
            ? static_cast<uint32_t>(max_count_blocks)
            : kMaxCountBlocks;
    p.count_blocks = p.n_rows == 0 ? 0u : div_ceil(p.n_rows, kWarps);
    p.count_blocks = p.count_blocks < cb_cap ? p.count_blocks : cb_cap;
    const uint32_t grid = p.count_blocks + (p.layer >= 0 ? 1u : 0u);
    if (grid == 0) return;
    if (wait_evt_ptr != 0) {
      cudaStream_t main_s = LaunchKernel::resolve_device(device.unwrap());
      CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_evt_ptr), 0));
    }
    LaunchKernel(grid, kBlock, device.unwrap())(kernel, p);
  }
};

}  // namespace sglang
