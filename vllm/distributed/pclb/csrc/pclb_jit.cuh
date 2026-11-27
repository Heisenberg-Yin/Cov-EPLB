// Generalized templated PCLB JIT Plan + NVLink Pull + Online Calibration <kR, kE, kTopK> (kK=2).
// Compiles cleanly for all 5 model families (E=128/256/288/384, K=4/6/8, R=4/8).
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/algorithm.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include "pclb_common.cuh"

namespace sglang {

namespace pclb_jit {

using namespace sglang::pclb_common;

enum : int { kStPlans = 0, kStKept = 1, kStCopies = 2, kStStamps = 3, kStSkipped = 4, kStFallback = 5, kStWords = 6 };
constexpr int kConfPackSplits = 4;

struct ConfUpdateParams {
  const int64_t* __restrict__ conf_bufs;
  float* __restrict__ conf_J;
  float* __restrict__ conf_cnt;
  uint32_t* __restrict__ conf_S;
  int32_t* __restrict__ conf_tail;
  int32_t* __restrict__ conf_dJ;
  float* __restrict__ dual_ema;
  int32_t* __restrict__ dual_q12;
  float* __restrict__ dual_scalars;
  float* __restrict__ dual_snr_thr;
  int32_t me;
  int32_t num_layers;
  int32_t prev_epoch;
  int32_t new_epoch;
  int32_t new_m_save;
  float ema_decay;
  float ema_decay_hi;
  float shrink;
  int32_t donor_mode;
};

struct BoardStepParams {
  int32_t* __restrict__ own_board;
  int32_t* __restrict__ cnt_dev;
  int32_t* __restrict__ split_dev;
  int32_t* __restrict__ rep_out_dev;
  int32_t* __restrict__ board_barrier;
  int64_t split_stride;
  int32_t num_layers;
  int32_t update_prev;
  int32_t prev_scale;
  int32_t new_epoch;
  int32_t new_ntok;
  int32_t new_la6;
  int32_t new_scale;
  int32_t new_la_rows;
  int32_t new_has_prev;
  int32_t new_ntok_prev;
  int32_t new_jit_epoch;
  int32_t zero_aux;
};

struct PlanParams {
  const int64_t* __restrict__ boards;
  const int32_t* __restrict__ ghist;
  int32_t* __restrict__ own_cur;
  int32_t* __restrict__ jit_plan;
  int32_t* __restrict__ jit_barrier;
  int32_t* __restrict__ jit_stat;
  const uint32_t* __restrict__ conf_S;
  const int32_t* __restrict__ conf_tail;
  const int32_t* __restrict__ dual_q12;
  int32_t* __restrict__ g_out;
  int32_t* __restrict__ split_plan;
  int32_t* __restrict__ exp_dir;
  int64_t* __restrict__ own_dir;
  int32_t me;
  int32_t layer;
  int32_t num_layers;
  int32_t epoch;
  int32_t jit_epoch;
  int32_t keep_q;
  int32_t block_m;
  int32_t min_quota;
  int32_t min_rows;
  int32_t iters;
  int32_t count_mode;
  int32_t use_done;
  int32_t donor_mode;
  float donor_tau;
  int32_t use_ghist;
  int32_t swap_min_gain;
  int32_t spin_us;
  int32_t ce_mode;
};

struct PullParams {
  const int32_t* __restrict__ jit_plan;
  int32_t* __restrict__ own_cur;
  int32_t* __restrict__ jit_barrier;
  int32_t* __restrict__ jit_stat;
  const int64_t* __restrict__ mirror_ptrs;
  const int64_t* __restrict__ dst_ptrs;
  const int64_t* __restrict__ slot_nb;
  int64_t* __restrict__ own_dir;
  int32_t layer;
  int32_t num_layers;
  int32_t num_tensors;
  int32_t jit_epoch;
};

__device__ __forceinline__ int64_t fast_floor_mult(int64_t a, int32_t block_m) {
  if (a <= 0) return 0;
  const uint32_t bm = static_cast<uint32_t>(block_m);
  if ((bm & (bm - 1u)) == 0u) return a & ~static_cast<int64_t>(bm - 1u);
  if (a <= 0x7FFFFFFFLL) return static_cast<int64_t>(static_cast<uint32_t>(a) / bm) * block_m;
  return (a / block_m) * block_m;
}

__device__ __forceinline__ float conf_layer_decay(const ConfUpdateParams& p, int l) {
  if (p.ema_decay_hi >= 0.0f && p.num_layers > 2) {
    const float frac = static_cast<float>(l - 1) / static_cast<float>(p.num_layers - 2);
    // Concave exponential saturation (k=5): rises rapidly in shallow layers matching top-k retention curve.
    // Precomputed 1 / (1 - exp(-5)) = 1.00678365f -> single MUFU.EX2 (~12 ns once per CTA, 0 divisions).
    const float u = (1.0f - __expf(-5.0f * frac)) * 1.00678365f;
    return p.ema_decay + (p.ema_decay_hi - p.ema_decay) * u;
  }
  return p.ema_decay;
}

template <int kR, int kE>
__device__ int64_t pred_max_dev(const int32_t* g, const int64_t* hl, const int32_t* rep_e,
                                const int32_t* rep_d, const int64_t* thr, int64_t* ld) {
  constexpr int kEH = kE / kR;
  constexpr int kNRep = kR * kK;
#pragma unroll
  for (int r = 0; r < kR; ++r) ld[r] = hl[r];
  for (int q = 0; q < kNRep; ++q) {
    const int32_t e = rep_e[q];
    if (e >= 0 && thr[q] > 0) {
      const int64_t mv = (static_cast<int64_t>(g[e]) * thr[q]) >> kThrBits;
      ld[e / kEH] -= mv;
      ld[rep_d[q]] += mv;
    }
  }
  int64_t m = ld[0];
#pragma unroll
  for (int r = 1; r < kR; ++r) m = ld[r] > m ? ld[r] : m;
  return m;
}

template <int kR, int kE>
__global__ void __launch_bounds__(kBlock) pclb_board_step_kernel(const BoardStepParams __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kNRep = kR * kK;
  const int l = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t nle = static_cast<int64_t>(p.num_layers) * kE;
  const int64_t off_c = kHdr + static_cast<int64_t>(l) * kE;
  const int64_t off_t = off_c + nle;
  const int64_t off_d = off_c + 2 * nle;
  const int64_t off_cp = off_c + 3 * nle;
  const int64_t off_dn = kHdr + 4 * nle;

  for (int e = tid; e < kE; e += kBlock) {
    if (p.update_prev) {
      const int home_slot = (e / kEH) * kLP + (e % kEH);
      const int32_t t_val = p.cnt_dev[static_cast<int64_t>(l) * kP + home_slot];
      p.own_board[off_t + e] = t_val;
      if (p.prev_scale > 0 && !p.zero_aux) {
        const int32_t c_val = p.own_board[off_c + e];
        const int32_t c_sc = static_cast<int32_t>((static_cast<int64_t>(c_val) * p.prev_scale) >> kScaleBits);
        p.own_board[off_cp + e] = c_sc;
        p.own_board[off_d + e] = t_val - c_sc;
      }
    }
    p.own_board[off_c + e] = 0;
    if (p.zero_aux) p.own_board[off_cp + e] = 0;
  }
  if (tid == 0) p.own_board[off_dn + l] = 0;
  __syncthreads();

  int32_t* cnt_row = p.cnt_dev + static_cast<int64_t>(l) * kP;
  int32_t* split_row = p.split_dev + static_cast<int64_t>(l) * p.split_stride;
  for (int s = tid; s < kP; s += kBlock) {
    cnt_row[s] = 0;
    split_row[s] = 0;
  }
  int32_t* rep_row = p.rep_out_dev + static_cast<int64_t>(l) * (kNRep * 3);
  for (int i = tid; i < kNRep * 3; i += kBlock) rep_row[i] = -1;

  __syncthreads();
  __threadfence_system();
  __shared__ int32_t sLast;
  if (tid == 0) sLast = (atomicAdd(p.board_barrier, 1) + 1 == p.num_layers);
  __syncthreads();
  if (sLast && tid == 0) {
    __threadfence_system();
    *p.board_barrier = 0;
    p.own_board[kNTok] = p.new_ntok;
    p.own_board[kLA6] = p.new_la6;
    p.own_board[kScale] = p.new_scale;
    p.own_board[kLARows] = p.new_la_rows;
    p.own_board[kHasPrev] = p.new_has_prev;
    p.own_board[kNTokPrev] = p.new_ntok_prev;
    p.own_board[kJitEpoch] = p.new_jit_epoch;
    __threadfence_system();
    st_rel_sys(p.own_board + kEpoch, p.new_epoch);
    __threadfence_system();
  }
}

template <int kR, int kE, int kTopK>
__global__ void __launch_bounds__(kBlock) pclb_conf_accum_kernel(const ConfUpdateParams __grid_constant__ p) {
  static_assert(kE % 32 == 0 && kTopK % 2 == 0, "kE%32==0 and kTopK even");
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kPerLane = kE / 32;
  constexpr int kDualK = 2 * kTopK;
  constexpr int kConfScale = conf_scale_for_topk<kTopK>();

  const int l = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const bool dual_on = p.donor_mode >= 4;
  const int la_k = dual_on ? kDualK : kTopK;
  const int64_t la_bytes = static_cast<int64_t>(p.num_layers) * kConfSub * la_k * 2;
  const int64_t tr_bytes = static_cast<int64_t>(p.num_layers) * kConfSub * kTopK * 4;
  const int64_t snr_bytes = (p.donor_mode == 5) ? (static_cast<int64_t>(p.num_layers) * kConfSub * 4) : 0;
  const int64_t buf_bytes = 16 + la_bytes + tr_bytes + snr_bytes;

  if (l == 0) {
    if (tid == 0) {
      const int cur_buf = p.new_epoch & 1;
      auto* hdr = reinterpret_cast<int32_t*>(p.conf_bufs[p.me] + cur_buf * buf_bytes);
      hdr[1] = p.new_m_save;
      __threadfence_system();
      st_rel_sys(hdr + 0, p.new_epoch);
      __threadfence_system();
    }
    return;
  }
  if (p.prev_epoch <= 0) return;

  __shared__ int32_t sDC[kE];
  __shared__ int32_t sDual[8][kE];
  __shared__ int32_t sSnrHist[256];
  __shared__ float sTot[8];
  __shared__ int32_t sPeerM[kR];
  __shared__ int32_t sAny;
  __shared__ int32_t sFarTot;
  __shared__ int32_t sSnrTot;

  for (int j = tid; j < kE; j += kBlock) {
    sDC[j] = 0;
    if (dual_on) {
#pragma unroll
      for (int c = 0; c < 8; ++c) sDual[c][j] = 0;
    }
  }
  if (p.donor_mode == 5) sSnrHist[tid] = 0;
  if (tid == 0) { sFarTot = 0; sSnrTot = 0; }
  if (tid < kR) {
    const int prev_buf = p.prev_epoch & 1;
    const auto* hdr = reinterpret_cast<const int32_t*>(p.conf_bufs[tid] + prev_buf * buf_bytes);
    const int32_t ep = ld_acq_sys(hdr + 0);
    const int32_t mr = ld_b32(hdr + 1);
    sPeerM[tid] = (ep == p.prev_epoch && mr > 0) ? (mr < kConfSub ? mr : kConfSub) : 0;
  }
  __syncthreads();
  if (tid == 0) {
    int tot = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) tot += sPeerM[r];
    sAny = tot > 0;
  }
  __syncthreads();
  if (!sAny) return;

  constexpr int kEE = kE * kE;
  int32_t* dJ_l = p.conf_dJ + static_cast<int64_t>(l) * kEE;
  const int prev_buf = p.prev_epoch & 1;
  const int64_t layer_la_off = 16 + static_cast<int64_t>(l) * kConfSub * la_k * 2;
  const int64_t layer_tr_off = 16 + la_bytes + static_cast<int64_t>(l) * kConfSub * kTopK * 4;
  const int64_t layer_snr_off = 16 + la_bytes + tr_bytes + static_cast<int64_t>(l) * kConfSub * 4;
  const float decay_l = conf_layer_decay(p, l);
  const float thr_old = (p.donor_mode == 5 && p.dual_snr_thr != nullptr) ? p.dual_snr_thr[l] : 0.0f;

  for (int r = 0; r < kR; ++r) {
    const int mr = sPeerM[r];
    if (mr <= 0 || tid >= mr) continue;
    const int64_t base = p.conf_bufs[r] + prev_buf * buf_bytes;
    const auto* b32 = reinterpret_cast<const int32_t*>(base + layer_tr_off + static_cast<int64_t>(tid) * kTopK * 4);
    int32_t B[kTopK];
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      const int32_t pid = __ldcv(b32 + j);
      if (pid >= 0 && pid < kP) {
        const int32_t loc = pid % kLP;
        B[j] = (loc < kEH) ? ((pid / kLP) * kEH + loc) : -1;
      } else {
        B[j] = -1;
      }
    }
    if (!dual_on) {
      const auto* a32 = reinterpret_cast<const int32_t*>(base + layer_la_off + static_cast<int64_t>(tid) * kTopK * 2);
      int16_t A[kTopK];
#pragma unroll
      for (int w = 0; w < kTopK / 2; ++w) {
        const int32_t packed = __ldcv(a32 + w);
        A[2 * w + 0] = static_cast<int16_t>(packed & 0xFFFF);
        A[2 * w + 1] = static_cast<int16_t>(packed >> 16);
      }
      bool stay_a[kTopK] = {};
      bool stay_b[kTopK] = {};
#pragma unroll
      for (int i = 0; i < kTopK; ++i) {
        const int a = A[i];
        if (a < 0 || a >= kE) continue;
#pragma unroll
        for (int j = 0; j < kTopK; ++j) {
          if (B[j] == a) { stay_a[i] = true; stay_b[j] = true; }
        }
      }
      int n_sw_b = 0;
#pragma unroll
      for (int j = 0; j < kTopK; ++j) {
        if (B[j] >= 0 && B[j] < kE && !stay_b[j]) ++n_sw_b;
      }
      const int32_t w_sw = (n_sw_b > 0) ? (kConfScale / n_sw_b) : 0;
#pragma unroll
      for (int i = 0; i < kTopK; ++i) {
        const int a = A[i];
        if (a < 0 || a >= kE) continue;
        atomicAdd(&sDC[a], kConfScale);
        if (stay_a[i] || n_sw_b == 0) {
          atomicAdd(dJ_l + a * kE + a, kConfScale);
        } else {
#pragma unroll
          for (int j = 0; j < kTopK; ++j) {
            const int b = B[j];
            if (b >= 0 && b < kE && !stay_b[j]) atomicAdd(dJ_l + a * kE + b, w_sw);
          }
        }
      }
    } else {
      const auto* a32 = reinterpret_cast<const int32_t*>(base + layer_la_off + static_cast<int64_t>(tid) * kDualK * 2);
      int16_t A[kDualK];
#pragma unroll
      for (int w = 0; w < kDualK / 2; ++w) {
        const int32_t packed = __ldcv(a32 + w);
        A[2 * w + 0] = static_cast<int16_t>(packed & 0xFFFF);
        A[2 * w + 1] = static_cast<int16_t>(packed >> 16);
      }
      int bin_off = 0;
      if (p.donor_mode == 5) {
        const auto* sp = reinterpret_cast<const float*>(base + layer_snr_off);
        const float snr = __ldcv(sp + tid);
        const int bidx = (snr <= 1e-4f) ? 0 : min(255, max(0, static_cast<int>((log2f(snr) + 14.0f) * 8.0f)));
        atomicAdd(&sSnrHist[bidx], 1);
        atomicAdd(&sSnrTot, 1);
        if (thr_old > 0.0f && snr < thr_old) bin_off = 4;
      }
      bool stay_a[kTopK] = {};
      bool nhit_a[kTopK] = {};
      bool hit_b[kTopK] = {};
#pragma unroll
      for (int i = 0; i < kTopK; ++i) {
        const int a = A[i];
        if (a >= 0 && a < kE) {
#pragma unroll
          for (int j = 0; j < kTopK; ++j) {
            if (B[j] == a) { stay_a[i] = true; hit_b[j] = true; }
          }
        }
        const int na = A[kTopK + i];
        if (na >= 0 && na < kE) {
#pragma unroll
          for (int j = 0; j < kTopK; ++j) {
            if (B[j] == na) { nhit_a[i] = true; hit_b[j] = true; }
          }
        }
      }
      int n_drop = 0;
#pragma unroll
      for (int i = 0; i < kTopK; ++i) {
        const int a = A[i];
        if (a >= 0 && a < kE) {
          atomicAdd(&sDC[a], kConfScale);
          atomicAdd(&sDual[bin_off + 0][a], 1);
          if (stay_a[i]) atomicAdd(&sDual[bin_off + 1][a], 1);
          else ++n_drop;
        }
        const int na = A[kTopK + i];
        if (na >= 0 && na < kE) {
          atomicAdd(&sDual[bin_off + 2][na], 1);
          if (nhit_a[i]) atomicAdd(&sDual[bin_off + 3][na], 1);
        }
      }
      int n_far = 0;
#pragma unroll
      for (int j = 0; j < kTopK; ++j) {
        if (B[j] >= 0 && B[j] < kE && !hit_b[j]) ++n_far;
      }
      if (n_far > 0) {
        const bool use_all = (n_drop == 0);
        const int denom = use_all ? kTopK : n_drop;
        const int32_t w_src = kConfScale / denom;
#pragma unroll
        for (int j = 0; j < kTopK; ++j) {
          const int b = B[j];
          if (b < 0 || b >= kE || hit_b[j]) continue;
#pragma unroll
          for (int i = 0; i < kTopK; ++i) {
            const int a = A[i];
            if (a >= 0 && a < kE && (use_all || !stay_a[i])) {
              atomicAdd(dJ_l + a * kE + b, w_src);
              atomicAdd(&sFarTot, w_src);
            }
          }
        }
      }
    }
  }
  __syncthreads();

  constexpr float kInvScale = 1.0f / static_cast<float>(kConfScale);
  float* cnt_l = p.conf_cnt + static_cast<int64_t>(l) * kE;
  for (int j = tid; j < kE; j += kBlock) {
    cnt_l[j] = cnt_l[j] * decay_l + static_cast<float>(sDC[j]) * kInvScale;
  }

  if (dual_on && p.dual_ema != nullptr && p.dual_q12 != nullptr) {
    float* ema_l = p.dual_ema + static_cast<int64_t>(l) * 8 * kE;
    for (int e = tid; e < kE; e += kBlock) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        ema_l[c * kE + e] = ema_l[c * kE + e] * decay_l + static_cast<float>(sDual[c][e]);
      }
    }
    __syncthreads();
    const int warp = tid / 32;
    const int lane = tid % 32;
    float part = 0.0f;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) part += ema_l[warp * kE + lane + 32 * j];
    const float wtot = wsum_f(part);
    if (lane == 0) sTot[warp] = wtot;
    __syncthreads();

    const float gsh = (sTot[0] > 1e-6f) ? (sTot[1] / sTot[0]) : 0.75f;
    const float gnh = (sTot[2] > 1e-6f) ? (sTot[3] / sTot[2]) : 0.15f;
    const float gsl = (sTot[4] > 1e-6f) ? (sTot[5] / sTot[4]) : gsh;
    const float gnl = (sTot[6] > 1e-6f) ? (sTot[7] / sTot[6]) : gnh;
    const float sh_p = p.shrink;
    int32_t* q_l = p.dual_q12 + static_cast<int64_t>(l) * 4 * kE;
    for (int e = tid; e < kE; e += kBlock) {
      const float s_hi = (ema_l[1 * kE + e] + sh_p * gsh) / (ema_l[0 * kE + e] + sh_p);
      const float b_hi = (ema_l[3 * kE + e] + sh_p * gnh) / (ema_l[2 * kE + e] + sh_p);
      const int32_t q_sh = static_cast<int32_t>(lrintf(fminf(fmaxf(s_hi, 0.0f), 1.0f) * static_cast<float>(kConfQ)));
      const int32_t q_bh = static_cast<int32_t>(lrintf(fminf(fmaxf(b_hi, 0.0f), 1.0f) * static_cast<float>(kConfQ)));
      int32_t q_sl = q_sh, q_bl = q_bh;
      if (p.donor_mode == 5 && sTot[4] > 1e-6f) {
        const float s_lo = (ema_l[5 * kE + e] + sh_p * gsl) / (ema_l[4 * kE + e] + sh_p);
        q_sl = static_cast<int32_t>(lrintf(fminf(fmaxf(s_lo, 0.0f), 1.0f) * static_cast<float>(kConfQ)));
      }
      if (p.donor_mode == 5 && sTot[6] > 1e-6f) {
        const float b_lo = (ema_l[7 * kE + e] + sh_p * gnl) / (ema_l[6 * kE + e] + sh_p);
        q_bl = static_cast<int32_t>(lrintf(fminf(fmaxf(b_lo, 0.0f), 1.0f) * static_cast<float>(kConfQ)));
      }
      q_l[0 * kE + e] = q_sh;
      q_l[1 * kE + e] = q_bh;
      q_l[2 * kE + e] = q_sl;
      q_l[3 * kE + e] = q_bl;
    }
    if (tid == 0) {
      if (p.dual_scalars != nullptr) {
        p.dual_scalars[2 * l + 0] = p.dual_scalars[2 * l + 0] * decay_l + static_cast<float>(sFarTot) * kInvScale;
        p.dual_scalars[2 * l + 1] = sTot[0] + sTot[4];
      }
      if (p.donor_mode == 5 && p.dual_snr_thr != nullptr && sSnrTot > 0) {
        const int half = (sSnrTot + 1) / 2;
        int acc = 0, mb = 0;
        for (int b = 0; b < 256; ++b) {
          acc += sSnrHist[b];
          if (acc >= half) { mb = b; break; }
        }
        const float med = (mb == 0) ? 1e-4f : exp2f((static_cast<float>(mb) + 0.5f) * 0.125f - 14.0f);
        p.dual_snr_thr[l] = (thr_old <= 0.0f) ? med : (decay_l * thr_old + (1.0f - decay_l) * med);
      }
    }
  }
}

template <int kR, int kE, int kTopK>
__global__ void __launch_bounds__(kBlock) pclb_conf_pack_kernel(const ConfUpdateParams __grid_constant__ p) {
  static_assert(kE % 32 == 0, "kE%32==0");
  constexpr int kPerLane = kE / 32;
  constexpr int kDualK = 2 * kTopK;
  constexpr int kConfScale = conf_scale_for_topk<kTopK>();
  constexpr int kConfKeyPitch = key_pitch_for_e<kE>();

  if (p.prev_epoch <= 0) return;
  const int l = 1 + static_cast<int>(blockIdx.x) / kConfPackSplits;
  const int split = static_cast<int>(blockIdx.x) % kConfPackSplits;
  if (l >= p.num_layers) return;
  const int tid = static_cast<int>(threadIdx.x);
  const bool dual_on = p.donor_mode >= 4;
  const int la_k = dual_on ? kDualK : kTopK;
  const int64_t la_bytes = static_cast<int64_t>(p.num_layers) * kConfSub * la_k * 2;
  const int64_t tr_bytes = static_cast<int64_t>(p.num_layers) * kConfSub * kTopK * 4;
  const int64_t snr_bytes = (p.donor_mode == 5) ? (static_cast<int64_t>(p.num_layers) * kConfSub * 4) : 0;
  const int64_t buf_bytes = 16 + la_bytes + tr_bytes + snr_bytes;

  __shared__ int32_t sPeerM[kR];
  __shared__ int32_t sAny;
  __shared__ uint32_t sKey[kWarps][32 * kConfKeyPitch];
  if (tid < kR) {
    const int prev_buf = p.prev_epoch & 1;
    const auto* hdr = reinterpret_cast<const int32_t*>(p.conf_bufs[tid] + prev_buf * buf_bytes);
    const int32_t ep = ld_acq_sys(hdr + 0);
    const int32_t mr = ld_b32(hdr + 1);
    sPeerM[tid] = (ep == p.prev_epoch && mr > 0) ? (mr < kConfSub ? mr : kConfSub) : 0;
  }
  __syncthreads();
  if (tid == 0) {
    int tot = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) tot += sPeerM[r];
    sAny = tot > 0;
  }
  __syncthreads();
  if (!sAny) return;

  constexpr int kEE = kE * kE;
  constexpr float kInvScale = 1.0f / static_cast<float>(kConfScale);
  constexpr int kRowsPerSplit = kE / kConfPackSplits;
  const int j_start = split * kRowsPerSplit;
  const int j_end = j_start + kRowsPerSplit;
  const float* cnt_l = p.conf_cnt + static_cast<int64_t>(l) * kE;
  float* J_l = p.conf_J + static_cast<int64_t>(l) * kEE;
  int32_t* dJ_l = p.conf_dJ + static_cast<int64_t>(l) * kEE;
  uint32_t* S_l = p.conf_S + static_cast<int64_t>(l) * kE * kConfK;
  int32_t* tail_l = p.conf_tail + static_cast<int64_t>(l) * kE;
  const int warp = tid / 32;
  const int lane = tid % 32;
  uint32_t* my_skey = &sKey[warp][lane * kConfKeyPitch];
  const float decay_l = conf_layer_decay(p, l);
  const float gf = (dual_on && p.dual_scalars != nullptr && p.dual_scalars[2 * l + 1] > 1e-6f)
                       ? (p.dual_scalars[2 * l + 0] / p.dual_scalars[2 * l + 1])
                       : 0.0f;
  const float prior_cell = dual_on ? (p.shrink * gf * (1.0f / static_cast<float>(kE))) : 0.0f;

  for (int j = j_start + warp; j < j_end; j += static_cast<int>(kWarps)) {
    const float cj = cnt_l[j];
    if (cj <= 1e-6f) {
      if (dual_on) {
        S_l[static_cast<int64_t>(j) * kConfK + lane] = 0u;
      } else {
        S_l[static_cast<int64_t>(j) * kConfK + lane] =
            (lane == 0) ? ((static_cast<uint32_t>(j) << 16) | static_cast<uint32_t>(kConfQ)) : 0u;
      }
      if (lane == 0) tail_l[j] = 0;
      continue;
    }
    const float inv_denom = 1.0f / (cj + p.shrink);
    const int64_t row_off = static_cast<int64_t>(j) * kE;

    uint32_t key[kPerLane];
    float my_diag = 0.0f;
    float my_j_sum = 0.0f;
    if constexpr (kPerLane % 4 == 0) {
      constexpr int kU = kPerLane / 4;
      auto* J4 = reinterpret_cast<float4*>(J_l + row_off);
      auto* dJ4 = reinterpret_cast<int4*>(dJ_l + row_off);
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const int c = lane * kU + u;
        const int e0 = c * 4;
        float4 jv = J4[c];
        const int4 dj = dJ4[c];
        if ((dj.x | dj.y | dj.z | dj.w) != 0) dJ4[c] = make_int4(0, 0, 0, 0);
        jv.x = jv.x * decay_l + static_cast<float>(dj.x) * kInvScale;
        jv.y = jv.y * decay_l + static_cast<float>(dj.y) * kInvScale;
        jv.z = jv.z * decay_l + static_cast<float>(dj.z) * kInvScale;
        jv.w = jv.w * decay_l + static_cast<float>(dj.w) * kInvScale;
        J4[c] = jv;
        if (dual_on) {
          my_j_sum += jv.x + jv.y + jv.z + jv.w;
          const float vals[4] = {
              (jv.x + prior_cell) * inv_denom,
              (jv.y + prior_cell) * inv_denom,
              (jv.z + prior_cell) * inv_denom,
              (jv.w + prior_cell) * inv_denom,
          };
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const uint32_t kv = (vals[b] > 0.0f) ? order_key(vals[b]) : 0u;
            key[u * 4 + b] = kv;
            my_skey[u * 4 + b] = kv;
          }
        } else {
          const float vals[4] = {
              (jv.x + ((j == e0 + 0) ? p.shrink : 0.0f)) * inv_denom,
              (jv.y + ((j == e0 + 1) ? p.shrink : 0.0f)) * inv_denom,
              (jv.z + ((j == e0 + 2) ? p.shrink : 0.0f)) * inv_denom,
              (jv.w + ((j == e0 + 3) ? p.shrink : 0.0f)) * inv_denom,
          };
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const int col = e0 + b;
            uint32_t kv = 0u;
            if (col == j) my_diag = vals[b];
            else if (vals[b] > 0.0f) kv = order_key(vals[b]);
            key[u * 4 + b] = kv;
            my_skey[u * 4 + b] = kv;
          }
        }
      }
    } else {
      float* Jr = J_l + row_off;
      int32_t* dJr = dJ_l + row_off;
      const int e_base = lane * kPerLane;
#pragma unroll
      for (int s = 0; s < kPerLane; ++s) {
        const int col = e_base + s;
        const int32_t dj = dJr[col];
        if (dj != 0) dJr[col] = 0;
        const float jv = Jr[col] * decay_l + static_cast<float>(dj) * kInvScale;
        Jr[col] = jv;
        if (dual_on) {
          my_j_sum += jv;
          const float v = (jv + prior_cell) * inv_denom;
          const uint32_t kv = (v > 0.0f) ? order_key(v) : 0u;
          key[s] = kv;
          my_skey[s] = kv;
        } else {
          const float v = (jv + ((j == col) ? p.shrink : 0.0f)) * inv_denom;
          uint32_t kv = 0u;
          if (col == j) my_diag = v;
          else if (v > 0.0f) kv = order_key(v);
          key[s] = kv;
          my_skey[s] = kv;
        }
      }
    }

    device::merge_sort(key);
    uint32_t my_key = 0u, my_lane = 0u, my_run = 0u;
    int32_t my_vq = 0, dq = 0, row_tot_q = kConfQ;
    if (!dual_on) {
      const int diag_lane = j / kPerLane;
      const float dval_all = __shfl_sync(0xffffffffu, my_diag, diag_lane);
      dq = static_cast<int32_t>(lrintf(fminf(fmaxf(dval_all, 0.0f), 1.0f) * static_cast<float>(kConfQ)));
      if (lane == 0) my_vq = dq;
    } else {
      const float tot_j = wsum_f(my_j_sum);
      row_tot_q = static_cast<int32_t>(
          lrintf(fminf(fmaxf((tot_j + p.shrink * gf) * inv_denom, 0.0f), 1.0f) * static_cast<float>(kConfQ)));
    }
    uint32_t prev_key = 0u, prev_lane = 32u, run = 0u;
    const int k_start = dual_on ? 0 : 1;

#pragma unroll 1
    for (int k = k_start; k < kConfK; ++k) {
      const uint32_t m = device::warp::reduce_max(key[0]);
      if (m == 0u) break;
      const float bv = key_to_float(m);
      const int32_t vq = static_cast<int32_t>(lrintf(fminf(bv, 1.0f) * static_cast<float>(kConfQ)));
      if (vq == 0) break;
      const uint32_t winner = device::warp::reduce_min(key[0] == m ? static_cast<uint32_t>(lane) : 32u);
      const bool pop = (static_cast<uint32_t>(lane) == winner);
#pragma unroll
      for (int i = 0; i + 1 < kPerLane; ++i) key[i] = pop ? key[i + 1] : key[i];
      key[kPerLane - 1] = pop ? 0u : key[kPerLane - 1];
      run = (m == prev_key && winner == prev_lane) ? (run + 1u) : 0u;
      prev_key = m;
      prev_lane = winner;
      if (lane == k) { my_key = m; my_lane = winner; my_run = run; my_vq = vq; }
    }
    __syncwarp();

    uint32_t my_packed = 0u;
    if (!dual_on && lane == 0) {
      my_packed = (static_cast<uint32_t>(j) << 16) | static_cast<uint32_t>(dq);
    } else if (my_vq > 0) {
      uint32_t hits = 0u;
      const uint32_t* lrow = &sKey[warp][my_lane * kConfKeyPitch];
#pragma unroll
      for (int s = 0; s < kPerLane; ++s) hits |= (lrow[s] == my_key ? 1u : 0u) << s;
      for (uint32_t rr = 0; rr < my_run; ++rr) hits &= (hits - 1u);
      const uint32_t be = my_lane * static_cast<uint32_t>(kPerLane) + static_cast<uint32_t>(__ffs(static_cast<int>(hits)) - 1);
      my_packed = (be << 16) | static_cast<uint32_t>(my_vq);
    }
    const int32_t sum_q12 = device::warp::reduce_sum(my_vq);
    S_l[static_cast<int64_t>(j) * kConfK + lane] = my_packed;
    if (lane == 0) tail_l[j] = (sum_q12 < row_tot_q) ? (row_tot_q - sum_q12) : 0;
  }
}

template <int kR, int kE, int kTopK>
__global__ void __launch_bounds__(kBlock) pclb_jit_plan_kernel(const PlanParams __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kNRep = kR * kK;
  alignas(16) __shared__ int32_t sC[kR][kE];
  alignas(16) __shared__ int32_t sBuf[kWarps][kE];
  __shared__ int32_t sG[kE];
  __shared__ int32_t sCSum[kE];
  __shared__ int32_t sRem[kE];
  __shared__ int32_t sHdr[kR][8];
  __shared__ int32_t sSum[kR];
  __shared__ int32_t sDone[kR];
  __shared__ int32_t sState[kR];
  __shared__ int32_t sDonor[kR];
  __shared__ int32_t sAlphaQ10[kR];
  __shared__ int32_t sCur[kNRep];
  __shared__ float sCPMean[kR];
  __shared__ float sCPInvNorm[kR];
  __shared__ int64_t sWarpTail[kWarps];
  __shared__ int32_t sAnyPred;
  __shared__ int64_t sHL[kR];
  __shared__ int64_t sLoad[kR];
  __shared__ int32_t sFree[kR];
  __shared__ int8_t sOwnerNew[kR];
  __shared__ int8_t sRankNew[kR];
  __shared__ int32_t sCh[kNRep];
  __shared__ int64_t sQt[kNRep];
  __shared__ int32_t sNW[kNRep];
  __shared__ int64_t sQV[kNRep];
  __shared__ int64_t sTF[kNRep];
  __shared__ int32_t sRepFE[kNRep];
  __shared__ int32_t sRepFD[kNRep];
  __shared__ int32_t sRKE[kNRep];
  __shared__ int32_t sRKD[kNRep];
  __shared__ int64_t sTK[kNRep];
  __shared__ int64_t sWF_X[kNRep];
  __shared__ int64_t sWF_GE[kNRep];
  __shared__ int32_t sWF_QI[kNRep];
  __shared__ int32_t sWF_HH[kNRep];
  __shared__ int32_t sWF_DD[kNRep];
  __shared__ uint8_t sWF_OK[kNRep];
  __shared__ int32_t sWF_NV;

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

  if (warp < kR) {
    const auto* b = reinterpret_cast<const int32_t*>(p.boards[warp]);
    if (lane == 0) sHdr[warp][kEpoch] = ld_acq_sys(b + kEpoch);
    __syncwarp();
    if (lane >= 1 && lane < 8) sHdr[warp][lane] = ld_b32(b + lane);
    if (lane == 0) {
      sDonor[warp] = warp;
      sAlphaQ10[warp] = 0;
      sCPMean[warp] = 0.0f;
      sCPInvNorm[warp] = 0.0f;
      sDone[warp] = p.use_done ? ld_acq_sys(b + off_dn + p.layer) : 0;
    }
    if (lane < kK) {
      const int prev_buf = (p.jit_epoch - 1) & 1;
      const auto* dptr = reinterpret_cast<const int64_t*>(b + off_dir) + (prev_buf * p.num_layers + p.layer) * kK;
      const int64_t entry = ld_acq_sys64(dptr + lane);
      sCur[warp * kK + lane] = static_cast<int32_t>(entry & 0xFFFFFFFFu);
    }
    __syncwarp();
    if (p.use_done) {
      if (lane == 0) {
        const bool same = sHdr[warp][kEpoch] == p.epoch;
        int st = kFallback;
        if (same && sHdr[warp][kNTok] <= 0) {
          st = kIdle;
        } else if (same && sHdr[warp][kNTok] > 0 && sHdr[warp][kLARows] > 0) {
          int32_t dn = sDone[warp];
          const int32_t want = sHdr[warp][kLARows];
          if (dn != want && p.spin_us > 0) {
            const uint64_t t0 = read_globaltimer_ns();
            const uint64_t lim = static_cast<uint64_t>(p.spin_us) * 1000ULL;
            while (dn != want && (read_globaltimer_ns() - t0) < lim) {
              __nanosleep(500);
              dn = ld_acq_sys(b + off_dn + p.layer);
            }
            sDone[warp] = dn;
          }
          if (dn == want) st = kPred;
        }
        sState[warp] = st;
      }
      __syncwarp();
      if (sState[warp] == kPred) {
        const int32_t csum = wload_row_sum<kE>(b + off_c, sC[warp], lane);
        if (lane == 0) sSum[warp] = csum;
      } else if (lane == 0) {
        sSum[warp] = 0;
      }
    } else {
      const int32_t csum = wload_row_sum<kE>(b + off_c, sC[warp], lane);
      if (lane == 0) {
        sSum[warp] = csum;
        const bool same = sHdr[warp][kEpoch] == p.epoch;
        int st = kFallback;
        if (same && sHdr[warp][kNTok] <= 0) st = kIdle;
        else if (same && sHdr[warp][kNTok] > 0 && sHdr[warp][kLA6] > 0 && csum == sHdr[warp][kLA6]) st = kPred;
        sState[warp] = st;
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    int n_pred = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) n_pred += sState[r] == kPred;
    sAnyPred = n_pred > 0;
  }
  __syncthreads();

  form_predicted_G<kR, kE, kTopK>(
      p.boards, p.ghist, p.conf_S, p.conf_tail, p.dual_q12, sC, sBuf, sG, sCSum, sHdr, sSum, sState, sDonor,
      sAlphaQ10, sCPMean, sCPInvNorm, sWarpTail, sAnyPred != 0, off_t, off_d, off_cp, p.epoch,
      p.use_ghist, p.donor_mode, p.donor_tau, (p.count_mode & 0xFF), tid, warp, lane);

  if (p.g_out != nullptr) {
    for (int e = tid; e < kE; e += kBlock) p.g_out[e] = sG[e];
  }

  if (warp < kR) {
    const int base = warp * kEH;
    int64_t part = 0;
#pragma unroll
    for (int o = lane; o < kEH; o += 32) part += static_cast<int64_t>(sG[base + o]);
    const int64_t rsum = wsum_i64(part);
    if (lane == 0) sHL[warp] = rsum;
  }
  __syncthreads();
  if (warp != 0) return;

  const int32_t min_rows_v = p.min_rows & 0xFFFF;
  const int32_t min_skew_pct = (p.min_rows >> 16) & 0xFFFF;
  const int64_t tot = wsum_i64(lane < kR ? sHL[lane] : 0);
  int64_t hl_max = (lane < kR) ? sHL[lane] : 0;
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    const int64_t o = __shfl_xor_sync(0xffffffffu, hl_max, off);
    if (o > hl_max) hl_max = o;
  }
  hl_max = __shfl_sync(0xffffffffu, hl_max, 0);
  const bool low_skew = (min_skew_pct > 0) && (tot > 0) &&
                        (hl_max * static_cast<int64_t>(kR) * 100LL <= static_cast<int64_t>(100 + min_skew_pct) * tot);
  const bool is_short = (tot < static_cast<int64_t>(min_rows_v)) || low_skew;
  const int32_t max_new_rk = (p.count_mode >> 8) & 0xFF;
  const int32_t max_fanout = (p.count_mode >> 16) & 0xFF;
  if (lane < kR) { sLoad[lane] = sHL[lane]; sFree[lane] = kK; sOwnerNew[lane] = 0; sRankNew[lane] = 0; }
  for (int e = lane; e < kE; e += 32) sRem[e] = is_short ? 0 : sG[e];
  if (lane < kNRep) { sCh[lane] = -1; sQt[lane] = 0; }
  __syncwarp();

  for (int round = 0; round < kNRep; ++round) {
    int64_t kl = (lane < kR && sFree[lane] > 0) ? ((sLoad[lane] << 3) | lane) : INT64_MAX;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const int64_t okl = __shfl_xor_sync(0xffffffffu, kl, off);
      if (okl < kl) kl = okl;
    }
    const int64_t kmin = __shfl_sync(0xffffffffu, kl, 0);
    if (kmin == INT64_MAX) break;
    const int rx = static_cast<int>(kmin & 7);
    const int32_t res0 = sCur[rx * kK + 0];
    const int32_t res1 = sCur[rx * kK + 1];
    const bool can_new_rx = (max_new_rk == 0) || (static_cast<int32_t>(sRankNew[rx]) < max_new_rk);

    // Pick heaviest eligible owner tx != rx: either has a free resident expert for rx OR has NVLink fanout capacity.
    bool tx_ok = false;
    if (lane < kR && lane != rx && sLoad[lane] > sLoad[rx]) {
      const bool has_res = ((res0 >= 0 && res0 < kE && (res0 / kEH) == lane && sRem[res0] > 0) ||
                            (res1 >= 0 && res1 < kE && (res1 / kEH) == lane && sRem[res1] > 0));
      const bool can_new_tx = can_new_rx && ((max_fanout == 0) || (static_cast<int32_t>(sOwnerNew[lane]) < max_fanout));
      tx_ok = has_res || can_new_tx;
    }
    int64_t kh = tx_ok ? ((sLoad[lane] << 3) | (kR - 1 - lane)) : -1;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const int64_t okh = __shfl_xor_sync(0xffffffffu, kh, off);
      if (okh > kh) kh = okh;
    }
    const int64_t kmax = __shfl_sync(0xffffffffu, kh, 0);
    if (kmax < 0) break;
    const int tx = kR - 1 - static_cast<int>(kmax & 7);
    const int base = tx * kEH;
    const bool allow_new_pair = can_new_rx && ((max_fanout == 0) || (static_cast<int32_t>(sOwnerNew[tx]) < max_fanout));

    int64_t mk = -1;
#pragma unroll
    for (int o = lane; o < kEH; o += 32) {
      const int e = base + o;
      const bool is_res = (e == res0 || e == res1);
      int64_t rv = (is_res || allow_new_pair) ? static_cast<int64_t>(sRem[e]) : 0;
      if (is_res) rv += (rv >> 2);
      const int64_t k2 = (rv << 7) | (127 - o);
      if (k2 > mk) mk = k2;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const int64_t omk = __shfl_xor_sync(0xffffffffu, mk, off);
      if (omk > mk) mk = omk;
    }

    int ok = 0;
    if (lane == 0) {
      const int j = 127 - static_cast<int>(mk & 127);
      const int e = base + j;
      const bool is_res = (e == res0 || e == res1);
      const int64_t gap = (sLoad[tx] - sLoad[rx]) >> 1;
      const int64_t rj = (is_res || allow_new_pair) ? static_cast<int64_t>(sRem[e]) : 0;
      int64_t a = rj < gap ? rj : gap;
      a = fast_floor_mult(a, p.block_m);
      if (a >= p.min_quota && sFree[rx] > 0 && tx != rx) {
        ok = 1;
        const int s = rx * kK + (kK - sFree[rx]);
        sCh[s] = e;
        sQt[s] = a;
        sRem[e] = 0;
        sLoad[tx] -= a;
        sLoad[rx] += a;
        sFree[rx] -= 1;
        if (!is_res) {
          sOwnerNew[tx] += 1;
          sRankNew[rx] += 1;
        }
      }
    }
    ok = __shfl_sync(0xffffffffu, ok, 0);
    if (!ok) break;
    __syncwarp();
  }

  if (lane < kR) {
    const int r = lane;
    const int32_t c0 = sCh[r * kK], c1 = sCh[r * kK + 1];
    const int64_t q0 = sQt[r * kK], q1 = sQt[r * kK + 1];
    const int32_t s0 = sCur[r * kK], s1 = sCur[r * kK + 1];
    const bool sw = (c0 >= 0 && c0 == s1) || (c1 >= 0 && c1 == s0);
    const int32_t n0 = sw ? c1 : c0, n1 = sw ? c0 : c1;
    const int64_t p0 = sw ? q1 : q0, p1 = sw ? q0 : q1;
    sNW[r * kK + 0] = (n0 < 0) ? s0 : n0;
    sNW[r * kK + 1] = (n1 < 0) ? s1 : n1;
    sQV[r * kK + 0] = (n0 < 0) ? 0 : p0;
    sQV[r * kK + 1] = (n1 < 0) ? 0 : p1;
  }
  __syncwarp();
  if (lane < kNRep) {
    const int q = lane;
    if (sQV[q] > 0) {
      const int32_t e = sNW[q];
      const uint64_t ge = sG[e] > 1 ? static_cast<uint64_t>(sG[e]) : 1ULL;
      const uint64_t t = (static_cast<uint64_t>(sQV[q]) << kThrBits) / ge;
      sTF[q] = static_cast<int64_t>(t < static_cast<uint64_t>(kThrOne) ? t : static_cast<uint64_t>(kThrOne));
      sRepFE[q] = e;
      sRepFD[q] = q / kK;
    } else {
      sTF[q] = 0; sRepFE[q] = -1; sRepFD[q] = -1;
    }
  }
  __syncwarp();

  bool keep = false;
  if (p.keep_q > 0) {
    if (lane == 0) {
      for (int q = 0; q < kNRep; ++q) {
        sWF_OK[q] = (sCur[q] >= 0 && sCur[q] < kE && (sCur[q] / kEH != q / kK)) ? 1u : 0u;
      }
      int nv = 0;
#pragma unroll
      for (int r = 0; r < kR; ++r) sLoad[r] = sHL[r];
      for (int q = 0; q < kNRep; ++q) {
        bool dup = false;
        for (int q2 = 0; q2 < q && sWF_OK[q]; ++q2) dup |= (sWF_OK[q2] != 0u) && (sCur[q2] == sCur[q]);
        const bool first = (sWF_OK[q] != 0u) && !dup && !is_short;
        const int32_t e = first ? sCur[q] : -1;
        sRKE[q] = e;
        sRKD[q] = first ? (q / kK) : -1;
        if (e >= 0) {
          sWF_QI[nv] = q; sWF_HH[nv] = e / kEH; sWF_DD[nv] = q / kK;
          sWF_GE[nv] = static_cast<int64_t>(sG[e]); sWF_X[nv] = 0; nv++;
        }
      }
      if (nv > 0) {
        for (int it = 0; it < p.iters; ++it) {
          int64_t changed = 0;
          for (int i = 0; i < nv; ++i) {
            const int hi = sWF_HH[i], di = sWF_DD[i];
            const int64_t xi = sWF_X[i], gei = sWF_GE[i];
            int64_t nx = xi + (sLoad[hi] - sLoad[di]) / 2;
            nx = nx > 0 ? nx : 0;
            nx = nx < gei ? nx : gei;
            const int64_t dl = nx - xi;
            sLoad[hi] -= dl; sLoad[di] += dl; sWF_X[i] = nx; changed |= dl;
          }
          if (!changed) break;
        }
      }
      sWF_NV = nv;
    }
    if (lane < kNRep) sTK[lane] = 0;
    __syncwarp();
    if (lane < sWF_NV) {
      const int64_t xq = fast_floor_mult(sWF_X[lane], p.block_m);
      if (xq >= p.min_quota) {
        const uint64_t ge = sWF_GE[lane] > 1 ? static_cast<uint64_t>(sWF_GE[lane]) : 1ULL;
        const uint64_t t = (static_cast<uint64_t>(xq) << kThrBits) / ge;
        sTK[sWF_QI[lane]] = static_cast<int64_t>(t < static_cast<uint64_t>(kThrOne) ? t : static_cast<uint64_t>(kThrOne));
      }
    }
    __syncwarp();
    if (lane == 0) {
      const int64_t pf = pred_max_dev<kR, kE>(sG, sHL, sRepFE, sRepFD, sTF, sLoad);
      const int64_t pk = pred_max_dev<kR, kE>(sG, sHL, sRKE, sRKD, sTK, sLoad);
      bool ratio_ok = (pf << kKeepShift) < static_cast<int64_t>(p.keep_q) * pk;
      bool gain_ok = true;
      if (ratio_ok && p.swap_min_gain > 0) {
        int max_rc = 0;
        for (int r = 0; r < kR; ++r) {
          int rc = 0;
          for (int k = 0; k < kK; ++k) {
            const int32_t we = sNW[r * kK + k];
            if (we >= 0 && we < kE && we != sCur[r * kK + k]) ++rc;
          }
          if (rc > max_rc) max_rc = rc;
        }
        gain_ok = (pk - pf) >= static_cast<int64_t>(p.swap_min_gain) * max_rc;
      }
      keep = !(ratio_ok && gain_ok) || is_short;
    }
  }

  const bool keep_w = __shfl_sync(0xffffffffu, keep ? 1 : 0, 0) != 0;
  if (p.split_plan != nullptr && p.exp_dir != nullptr) {
    for (int s = lane; s < kP; s += 32) p.split_plan[s] = 0;
    if (is_short) {
      if (lane < kNRep) p.exp_dir[lane] = -2;
    } else {
      if (lane < kNRep) {
        const int32_t cur_q = sCur[lane], nw_q = sNW[lane];
        p.exp_dir[lane] = keep_w ? cur_q : ((nw_q >= 0 && nw_q < kE) ? nw_q : cur_q);
      }
      __syncwarp();
      if (!keep_w || p.keep_q == 0) {
        if (lane == 0) {
          for (int q = 0; q < kNRep; ++q) {
            const int32_t eq = p.exp_dir[q];
            sWF_OK[q] = (eq >= 0 && eq < kE && (eq / kEH != q / kK)) ? 1u : 0u;
          }
          int nv = 0;
#pragma unroll
          for (int r = 0; r < kR; ++r) sLoad[r] = sHL[r];
          for (int q = 0; q < kNRep; ++q) {
            const int32_t eq = p.exp_dir[q];
            bool dup = false;
            for (int q2 = 0; q2 < q && sWF_OK[q]; ++q2) dup |= (sWF_OK[q2] != 0u) && (p.exp_dir[q2] == eq);
            const bool first = (sWF_OK[q] != 0u) && !dup;
            const int32_t e = first ? eq : -1;
            sRKE[q] = e;
            if (e >= 0) {
              sWF_QI[nv] = q; sWF_HH[nv] = e / kEH; sWF_DD[nv] = q / kK;
              sWF_GE[nv] = static_cast<int64_t>(sG[e]); sWF_X[nv] = 0; nv++;
            }
          }
          if (nv > 0) {
            for (int it = 0; it < p.iters; ++it) {
              int64_t changed = 0;
              for (int i = 0; i < nv; ++i) {
                const int hi = sWF_HH[i], di = sWF_DD[i];
                const int64_t xi = sWF_X[i], gei = sWF_GE[i];
                int64_t nx = xi + (sLoad[hi] - sLoad[di]) / 2;
                nx = nx > 0 ? nx : 0;
                nx = nx < gei ? nx : gei;
                const int64_t dl = nx - xi;
                sLoad[hi] -= dl; sLoad[di] += dl; sWF_X[i] = nx; changed |= dl;
              }
              if (!changed) break;
            }
          }
          sWF_NV = nv;
        }
        if (lane < kNRep) sTK[lane] = 0;
        __syncwarp();
        if (lane < sWF_NV) {
          const int64_t xq = fast_floor_mult(sWF_X[lane], p.block_m);
          if (xq >= p.min_quota) {
            const uint64_t ge = sWF_GE[lane] > 1 ? static_cast<uint64_t>(sWF_GE[lane]) : 1ULL;
            const uint64_t t = (static_cast<uint64_t>(xq) << kThrBits) / ge;
            sTK[sWF_QI[lane]] = static_cast<int64_t>(t < static_cast<uint64_t>(kThrOne) ? t : static_cast<uint64_t>(kThrOne));
          }
        }
        __syncwarp();
      }
      if (lane < kNRep) {
        const int32_t e = sRKE[lane];
        const int64_t thr = sTK[lane];
        if (e >= 0 && thr > 0) {
          const int slot = (e / kEH) * kLP + (e % kEH);
          const int alt = (lane / kK) * kLP + kEH + (lane % kK);
          p.split_plan[slot] = static_cast<int32_t>((thr << kAltBits) | alt);
        }
      }
      __syncwarp();
    }
  }

  if (lane != 0) return;
  int32_t* out = p.jit_plan + p.layer * 8;
  int32_t copied = 0, skipped = 0;
  int64_t* dir_slot =
      (p.own_dir != nullptr) ? (p.own_dir + ((p.jit_epoch & 1) * p.num_layers + p.layer) * kK) : nullptr;
  for (int k = 0; k < kK; ++k) {
    const int32_t have_e = p.own_cur[p.layer * kK + k];
    int32_t want_e = keep ? have_e : sNW[p.me * kK + k];
    if (want_e < 0 || want_e >= kE) want_e = have_e;
    const int32_t need_copy = (want_e != have_e) ? 1 : 0;
    out[k * 4 + 0] = want_e;
    out[k * 4 + 1] = need_copy;
    out[k * 4 + 2] = want_e / kEH;
    out[k * 4 + 3] = want_e % kEH;
    if (dir_slot != nullptr) {
      p.own_cur[p.layer * kK + k] = want_e;
      const uint64_t entry =
          (static_cast<uint64_t>(p.jit_epoch & 0x7FFFFFFF) << 32) | static_cast<uint32_t>(want_e);
      atomicExch(reinterpret_cast<unsigned long long*>(dir_slot + k), static_cast<unsigned long long>(entry));
      copied += need_copy;
      skipped += (1 - need_copy);
    }
  }
  if (dir_slot != nullptr) {
    __threadfence_system();
    atomicAdd(p.jit_stat + kStCopies, copied);
    atomicAdd(p.jit_stat + kStStamps, kK);
    atomicAdd(p.jit_stat + kStSkipped, skipped);
  }
  if (p.ce_mode != 0) {
    // Zero-SM CE puller handoff: publish 8-word plan + release-ordered jit_epoch stamp
    // into pinned DEVICEMAP host memory (4-deep ring indexed by jit_epoch & 3).
    const int64_t nl = static_cast<int64_t>(p.num_layers);
    const int64_t slot = static_cast<int64_t>(p.jit_epoch & 3);
    int32_t* ce_out = p.jit_plan + nl * 8 + (slot * nl + p.layer) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) ce_out[i] = out[i];
    int32_t* ce_seq = p.jit_plan + nl * 8 + 4 * nl * 8 + slot * nl + p.layer;
    __threadfence_system();
    st_rel_sys(ce_seq, p.jit_epoch);
  }
  p.jit_barrier[p.layer] = 0;
  atomicAdd(p.jit_stat + kStPlans, 1);
  if (keep) atomicAdd(p.jit_stat + kStKept, 1);
  if (!sAnyPred) atomicAdd(p.jit_stat + kStFallback, 1);
}

template <int kR>
__global__ void __launch_bounds__(kBlock) pclb_jit_pull_stamp_kernel(const PullParams __grid_constant__ p) {
  const int32_t* plan = p.jit_plan + p.layer * 8;
  const int32_t nc0 = plan[1], nc1 = plan[5];
  if ((nc0 | nc1) == 0) {
    if (p.own_dir != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
      const int buf_idx = p.jit_epoch & 1;
      int64_t* dir_slot = p.own_dir + (buf_idx * p.num_layers + p.layer) * kK;
      for (int k = 0; k < kK; ++k) {
        const int32_t ne = plan[k * 4 + 0];
        p.own_cur[p.layer * kK + k] = ne;
        const uint64_t entry =
            (static_cast<uint64_t>(p.jit_epoch & 0x7FFFFFFF) << 32) | static_cast<uint32_t>(ne);
        atomicExch(reinterpret_cast<unsigned long long*>(dir_slot + k), static_cast<unsigned long long>(entry));
      }
      __threadfence_system();
      atomicAdd(p.jit_stat + kStStamps, kK);
      atomicAdd(p.jit_stat + kStSkipped, kK);
    }
    return;
  }
  const bool both = (nc0 != 0) && (nc1 != 0) && (gridDim.x >= 2u);
  const uint32_t half_g = gridDim.x >> 1;
  int k_lo, k_hi;
  int64_t eff_bid, eff_grid;
  if (both) {
    const bool first_half = blockIdx.x < half_g;
    k_lo = first_half ? 0 : 1;
    k_hi = k_lo + 1;
    eff_bid = first_half ? static_cast<int64_t>(blockIdx.x) : static_cast<int64_t>(blockIdx.x - half_g);
    eff_grid = first_half ? static_cast<int64_t>(half_g) : static_cast<int64_t>(gridDim.x - half_g);
  } else {
    k_lo = (nc0 != 0) ? 0 : 1;
    k_hi = (nc1 != 0) ? 2 : 1;
    eff_bid = static_cast<int64_t>(blockIdx.x);
    eff_grid = static_cast<int64_t>(gridDim.x);
  }
  const int64_t gid = eff_bid * kBlock + threadIdx.x;
  const int64_t gstride = eff_grid * kBlock;
  const int64_t stride4 = gstride * 4;

  for (int k = k_lo; k < k_hi; ++k) {
    if (!plan[k * 4 + 1]) continue;
    const int32_t owner = plan[k * 4 + 2], row = plan[k * 4 + 3];
    const int64_t m_base = (static_cast<int64_t>(p.layer) * kR + owner) * p.num_tensors;
    const int64_t d_base = (static_cast<int64_t>(p.layer) * kK + k) * p.num_tensors;
    for (int t = 0; t < p.num_tensors; ++t) {
      const int64_t nb = p.slot_nb[t];
      const int64_t src_addr = p.mirror_ptrs[m_base + t] + row * nb;
      const int64_t dst_addr = p.dst_ptrs[d_base + t];
      if (((nb | src_addr | dst_addr) & 15LL) == 0LL) {
        const int64_t nvec = nb >> 4;
        const auto* __restrict__ src = reinterpret_cast<const uint4*>(src_addr);
        auto* __restrict__ dst = reinterpret_cast<uint4*>(dst_addr);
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
        for (int64_t b = gid; b < nb; b += gstride) dst_b[b] = src_b[b];
      }
    }
  }
  if (p.own_dir == nullptr) return;
  __syncthreads();
  __threadfence_system();
  __shared__ int32_t sLast;
  if (threadIdx.x == 0) sLast = (atomicAdd(&p.jit_barrier[p.layer], 1) + 1 == static_cast<int32_t>(gridDim.x));
  __syncthreads();
  if (sLast && threadIdx.x == 0) {
    __threadfence_system();
    const int buf_idx = p.jit_epoch & 1;
    int64_t* dir_slot = p.own_dir + (buf_idx * p.num_layers + p.layer) * kK;
    int32_t copied = 0, skipped = 0;
    for (int k = 0; k < kK; ++k) {
      const int32_t ne = plan[k * 4 + 0], nc = plan[k * 4 + 1];
      p.own_cur[p.layer * kK + k] = ne;
      const uint64_t entry =
          (static_cast<uint64_t>(p.jit_epoch & 0x7FFFFFFF) << 32) | static_cast<uint32_t>(ne);
      atomicExch(reinterpret_cast<unsigned long long*>(dir_slot + k), static_cast<unsigned long long>(entry));
      copied += nc;
      skipped += (1 - nc);
    }
    __threadfence_system();
    atomicAdd(p.jit_stat + kStCopies, copied);
    atomicAdd(p.jit_stat + kStStamps, kK);
    atomicAdd(p.jit_stat + kStSkipped, skipped);
  }
}

}  // namespace pclb_jit

template <int kR, int kE, int kTopK>
struct PclbJitPullKernel {
  static void run_after_moe(
      tvm::ffi::TensorView boards,
      tvm::ffi::TensorView ghist,
      tvm::ffi::TensorView own_cur,
      tvm::ffi::TensorView jit_plan,
      tvm::ffi::TensorView jit_barrier,
      tvm::ffi::TensorView jit_stat,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_S,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_tail,
      tvm::ffi::Optional<tvm::ffi::TensorView> dual_q12,
      tvm::ffi::Optional<tvm::ffi::TensorView> g_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> split_plan,
      tvm::ffi::Optional<tvm::ffi::TensorView> exp_dir,
      tvm::ffi::Optional<tvm::ffi::TensorView> own_dir,
      tvm::ffi::TensorView mirror_ptrs,
      tvm::ffi::TensorView dst_ptrs,
      tvm::ffi::TensorView slot_nb,
      tvm::ffi::TensorView cfg_cpu,
      double donor_tau) {
    using namespace host;
    using namespace pclb_jit;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({kR}).with_dtype<int64_t>().with_device(device).verify(boards);
    TensorMatcher({24}).with_dtype<int64_t>().with_device<kDLCPU>().verify(cfg_cpu);
    const auto* c = static_cast<const int64_t*>(cfg_cpu.data_ptr());
    const int64_t me = c[0], layer = c[1], num_layers = c[2], num_tensors = c[3], epoch = c[4];
    const int64_t jit_epoch = c[5], keep_q = c[6], block_m = c[7], min_quota = c[8], min_rows = c[9];
    const int64_t iters = c[10], count_mode = c[11], use_done = c[12], donor_mode = c[13], use_ghist = c[14];
    const int64_t swap_min_gain = c[15], spin_us = c[16], pull_blocks = c[17];
    // c[18] bit0 = early_stamp; bit1 = post_evt gates ONLY the pull; bit2 = ce_mode (Zero-SM CE puller).
    const int64_t early_stamp = c[18] & 1;
    const bool post_gates_pull_only = (c[18] & 2) != 0;
    const bool ce_mode = (c[18] & 4) != 0;
    const int64_t copy_stream_ptr = c[19], post_evt_ptr = c[20], la_evt_ptr = c[21], plan_evt_ptr = c[22], done_evt_ptr = c[23];

    cudaStream_t main_s = LaunchKernel::resolve_device(device.unwrap());
    cudaStream_t copy_s = reinterpret_cast<cudaStream_t>(copy_stream_ptr);
    if (post_evt_ptr != 0 && !post_gates_pull_only) {
      cudaEvent_t post_ev = reinterpret_cast<cudaEvent_t>(post_evt_ptr);
      CHECK_CUDA(cudaEventRecord(post_ev, main_s));
      CHECK_CUDA(cudaStreamWaitEvent(copy_s, post_ev, 0));
    }
    if (la_evt_ptr != 0) {
      CHECK_CUDA(cudaStreamWaitEvent(copy_s, reinterpret_cast<cudaEvent_t>(la_evt_ptr), 0));
    }
    int64_t* own_dir_ptr = own_dir.has_value() ? static_cast<int64_t*>(own_dir.value().data_ptr()) : nullptr;
    const auto plan_p = PlanParams{
        .boards = static_cast<const int64_t*>(boards.data_ptr()),
        .ghist = static_cast<const int32_t*>(ghist.data_ptr()),
        .own_cur = static_cast<int32_t*>(own_cur.data_ptr()),
        .jit_plan = static_cast<int32_t*>(jit_plan.data_ptr()),
        .jit_barrier = static_cast<int32_t*>(jit_barrier.data_ptr()),
        .jit_stat = static_cast<int32_t*>(jit_stat.data_ptr()),
        .conf_S = conf_S.has_value() ? static_cast<const uint32_t*>(conf_S.value().data_ptr()) : nullptr,
        .conf_tail = conf_tail.has_value() ? static_cast<const int32_t*>(conf_tail.value().data_ptr()) : nullptr,
        .dual_q12 = dual_q12.has_value() ? static_cast<const int32_t*>(dual_q12.value().data_ptr()) : nullptr,
        .g_out = g_out.has_value() ? static_cast<int32_t*>(g_out.value().data_ptr()) : nullptr,
        .split_plan = split_plan.has_value() ? static_cast<int32_t*>(split_plan.value().data_ptr()) : nullptr,
        .exp_dir = exp_dir.has_value() ? static_cast<int32_t*>(exp_dir.value().data_ptr()) : nullptr,
        .own_dir = early_stamp ? own_dir_ptr : nullptr,
        .me = static_cast<int32_t>(me),
        .layer = static_cast<int32_t>(layer),
        .num_layers = static_cast<int32_t>(num_layers),
        .epoch = static_cast<int32_t>(epoch & 0x7FFFFFFF),
        .jit_epoch = static_cast<int32_t>(jit_epoch & 0x7FFFFFFF),
        .keep_q = static_cast<int32_t>(keep_q),
        .block_m = static_cast<int32_t>(block_m),
        .min_quota = static_cast<int32_t>(min_quota),
        .min_rows = static_cast<int32_t>(min_rows),
        .iters = static_cast<int32_t>(iters),
        .count_mode = static_cast<int32_t>(count_mode),
        .use_done = use_done != 0,
        .donor_mode = static_cast<int32_t>(donor_mode),
        .donor_tau = static_cast<float>(donor_tau),
        .use_ghist = use_ghist != 0,
        .swap_min_gain = static_cast<int32_t>(swap_min_gain > 0 ? swap_min_gain : 0),
        .spin_us = static_cast<int32_t>(spin_us > 0 ? spin_us : 0),
        .ce_mode = ce_mode ? 1 : 0,
    };
    LaunchKernel(1u, kBlock, copy_s)(pclb_jit_plan_kernel<kR, kE, kTopK>, plan_p);
    if (early_stamp && plan_evt_ptr != 0) {
      CHECK_CUDA(cudaEventRecord(reinterpret_cast<cudaEvent_t>(plan_evt_ptr), copy_s));
    }
    if (post_evt_ptr != 0 && post_gates_pull_only) {
      // Defer ONLY the weight pull until MoE(idx) has finished on main_s:
      // in SM mode copy_s waits; in CE mode the helper's ce_stream waits on post_ev.
      cudaEvent_t post_ev = reinterpret_cast<cudaEvent_t>(post_evt_ptr);
      CHECK_CUDA(cudaEventRecord(post_ev, main_s));
      if (!ce_mode) CHECK_CUDA(cudaStreamWaitEvent(copy_s, post_ev, 0));
    }
    if (!ce_mode) {
      const uint32_t grid = pull_blocks > 0 ? static_cast<uint32_t>(pull_blocks) : kPullBlocks;
      const auto pull_p = PullParams{
          .jit_plan = static_cast<const int32_t*>(jit_plan.data_ptr()),
          .own_cur = static_cast<int32_t*>(own_cur.data_ptr()),
          .jit_barrier = static_cast<int32_t*>(jit_barrier.data_ptr()),
          .jit_stat = static_cast<int32_t*>(jit_stat.data_ptr()),
          .mirror_ptrs = static_cast<const int64_t*>(mirror_ptrs.data_ptr()),
          .dst_ptrs = static_cast<const int64_t*>(dst_ptrs.data_ptr()),
          .slot_nb = static_cast<const int64_t*>(slot_nb.data_ptr()),
          .own_dir = early_stamp ? nullptr : own_dir_ptr,
          .layer = static_cast<int32_t>(layer),
          .num_layers = static_cast<int32_t>(num_layers),
          .num_tensors = static_cast<int32_t>(num_tensors),
          .jit_epoch = static_cast<int32_t>(jit_epoch & 0x7FFFFFFF),
      };
      LaunchKernel(grid, kBlock, copy_s)(pclb_jit_pull_stamp_kernel<kR>, pull_p);
      if (done_evt_ptr != 0) {
        CHECK_CUDA(cudaEventRecord(reinterpret_cast<cudaEvent_t>(done_evt_ptr), copy_s));
      }
    }
  }

  static void run_begin_step(
      tvm::ffi::TensorView own_board,
      tvm::ffi::TensorView cnt_dev,
      tvm::ffi::TensorView split_dev,
      tvm::ffi::TensorView rep_out_dev,
      tvm::ffi::TensorView board_barrier,
      tvm::ffi::TensorView boards,
      tvm::ffi::TensorView ghist0,
      tvm::ffi::TensorView own_cur,
      tvm::ffi::TensorView jit_plan,
      tvm::ffi::TensorView jit_barrier,
      tvm::ffi::TensorView jit_stat,
      tvm::ffi::Optional<tvm::ffi::TensorView> g_out0,
      tvm::ffi::Optional<tvm::ffi::TensorView> split_plan0,
      tvm::ffi::Optional<tvm::ffi::TensorView> exp_dir0,
      tvm::ffi::Optional<tvm::ffi::TensorView> own_dir,
      tvm::ffi::TensorView mirror_ptrs,
      tvm::ffi::TensorView dst_ptrs,
      tvm::ffi::TensorView slot_nb,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_bufs,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_J,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_cnt,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_S,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_tail,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_dJ,
      tvm::ffi::Optional<tvm::ffi::TensorView> dual_ema,
      tvm::ffi::Optional<tvm::ffi::TensorView> dual_q12,
      tvm::ffi::Optional<tvm::ffi::TensorView> dual_scalars,
      tvm::ffi::Optional<tvm::ffi::TensorView> dual_snr_thr,
      tvm::ffi::TensorView cfg_cpu,
      double donor_tau,
      double conf_decay,
      double conf_decay_hi,
      double conf_shrink) {
    using namespace host;
    using namespace pclb_jit;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({kR}).with_dtype<int64_t>().with_device(device).verify(boards);
    TensorMatcher({33}).with_dtype<int64_t>().with_device<kDLCPU>().verify(cfg_cpu);
    const auto* c = static_cast<const int64_t*>(cfg_cpu.data_ptr());
    const int64_t me = c[0], num_layers = c[1], num_tensors = c[2], update_prev = c[3], prev_scale = c[4];
    const int64_t new_epoch = c[5], new_ntok = c[6], new_la6 = c[7], new_scale = c[8], new_la_rows = c[9];
    const int64_t new_has_prev = c[10], new_ntok_prev = c[11], new_jit_epoch = c[12], zero_aux = c[13];
    const int64_t do_l0 = c[14], keep_q = c[15], block_m = c[16], min_quota = c[17], min_rows = c[18];
    const int64_t iters = c[19], count_mode = c[20], donor_mode = c[21], swap_min_gain = c[22];
    const int64_t pull_blocks = c[23], early_stamp = c[24] & 1, do_conf = c[25], conf_prev_epoch = c[26];
    const bool ce_mode = (c[24] & 4) != 0;
    const int64_t conf_new_epoch = c[27], conf_new_m_save = c[28], copy_stream_ptr = c[29];
    const int64_t war_evt_ptr = c[30], plan_evt0_ptr = c[31], done_evt0_ptr = c[32];
    cudaStream_t main_s = LaunchKernel::resolve_device(device.unwrap());

    const auto bp = BoardStepParams{
        .own_board = static_cast<int32_t*>(own_board.data_ptr()),
        .cnt_dev = static_cast<int32_t*>(cnt_dev.data_ptr()),
        .split_dev = static_cast<int32_t*>(split_dev.data_ptr()),
        .rep_out_dev = static_cast<int32_t*>(rep_out_dev.data_ptr()),
        .board_barrier = static_cast<int32_t*>(board_barrier.data_ptr()),
        .split_stride = static_cast<int64_t>(split_dev.stride(0)),
        .num_layers = static_cast<int32_t>(num_layers),
        .update_prev = update_prev != 0,
        .prev_scale = static_cast<int32_t>(prev_scale),
        .new_epoch = static_cast<int32_t>(new_epoch & 0x7FFFFFFF),
        .new_ntok = static_cast<int32_t>(new_ntok),
        .new_la6 = static_cast<int32_t>(new_la6),
        .new_scale = static_cast<int32_t>(new_scale),
        .new_la_rows = static_cast<int32_t>(new_la_rows),
        .new_has_prev = new_has_prev != 0,
        .new_ntok_prev = static_cast<int32_t>(new_ntok_prev),
        .new_jit_epoch = static_cast<int32_t>(new_jit_epoch & 0x7FFFFFFF),
        .zero_aux = zero_aux != 0,
    };
    LaunchKernel(static_cast<uint32_t>(num_layers), kBlock, main_s)(pclb_board_step_kernel<kR, kE>, bp);

    if ((do_l0 == 0 && do_conf == 0) || copy_stream_ptr == 0) return;
    cudaStream_t copy_s = reinterpret_cast<cudaStream_t>(copy_stream_ptr);
    if (war_evt_ptr != 0) {
      cudaEvent_t war_ev = reinterpret_cast<cudaEvent_t>(war_evt_ptr);
      CHECK_CUDA(cudaEventRecord(war_ev, main_s));
      CHECK_CUDA(cudaStreamWaitEvent(copy_s, war_ev, 0));
    }

    if (do_l0 != 0) {
      int64_t* own_dir_ptr = own_dir.has_value() ? static_cast<int64_t*>(own_dir.value().data_ptr()) : nullptr;
      const auto plan_p = PlanParams{
          .boards = static_cast<const int64_t*>(boards.data_ptr()),
          .ghist = static_cast<const int32_t*>(ghist0.data_ptr()),
          .own_cur = static_cast<int32_t*>(own_cur.data_ptr()),
          .jit_plan = static_cast<int32_t*>(jit_plan.data_ptr()),
          .jit_barrier = static_cast<int32_t*>(jit_barrier.data_ptr()),
          .jit_stat = static_cast<int32_t*>(jit_stat.data_ptr()),
          .conf_S = nullptr, .conf_tail = nullptr, .dual_q12 = nullptr,
          .g_out = g_out0.has_value() ? static_cast<int32_t*>(g_out0.value().data_ptr()) : nullptr,
          .split_plan = split_plan0.has_value() ? static_cast<int32_t*>(split_plan0.value().data_ptr()) : nullptr,
          .exp_dir = exp_dir0.has_value() ? static_cast<int32_t*>(exp_dir0.value().data_ptr()) : nullptr,
          .own_dir = early_stamp ? own_dir_ptr : nullptr,
          .me = static_cast<int32_t>(me),
          .layer = 0,
          .num_layers = static_cast<int32_t>(num_layers),
          .epoch = static_cast<int32_t>(new_epoch & 0x7FFFFFFF),
          .jit_epoch = static_cast<int32_t>(new_jit_epoch & 0x7FFFFFFF),
          .keep_q = static_cast<int32_t>(keep_q),
          .block_m = static_cast<int32_t>(block_m),
          .min_quota = static_cast<int32_t>(min_quota),
          .min_rows = static_cast<int32_t>(min_rows),
          .iters = static_cast<int32_t>(iters),
          .count_mode = static_cast<int32_t>(count_mode),
          .use_done = 1,
          .donor_mode = static_cast<int32_t>(donor_mode),
          .donor_tau = static_cast<float>(donor_tau),
          .use_ghist = 0,
          .swap_min_gain = static_cast<int32_t>(swap_min_gain > 0 ? swap_min_gain : 0),
          .spin_us = 0,
          .ce_mode = ce_mode ? 1 : 0,
      };
      LaunchKernel(1u, kBlock, copy_s)(pclb_jit_plan_kernel<kR, kE, kTopK>, plan_p);
      if (early_stamp && plan_evt0_ptr != 0) {
        CHECK_CUDA(cudaEventRecord(reinterpret_cast<cudaEvent_t>(plan_evt0_ptr), copy_s));
      }
      if (!ce_mode) {
        const uint32_t grid = pull_blocks > 0 ? static_cast<uint32_t>(pull_blocks) : kPullBlocks;
        const auto pull_p = PullParams{
            .jit_plan = static_cast<const int32_t*>(jit_plan.data_ptr()),
            .own_cur = static_cast<int32_t*>(own_cur.data_ptr()),
            .jit_barrier = static_cast<int32_t*>(jit_barrier.data_ptr()),
            .jit_stat = static_cast<int32_t*>(jit_stat.data_ptr()),
            .mirror_ptrs = static_cast<const int64_t*>(mirror_ptrs.data_ptr()),
            .dst_ptrs = static_cast<const int64_t*>(dst_ptrs.data_ptr()),
            .slot_nb = static_cast<const int64_t*>(slot_nb.data_ptr()),
            .own_dir = early_stamp ? nullptr : own_dir_ptr,
            .layer = 0,
            .num_layers = static_cast<int32_t>(num_layers),
            .num_tensors = static_cast<int32_t>(num_tensors),
            .jit_epoch = static_cast<int32_t>(new_jit_epoch & 0x7FFFFFFF),
        };
        LaunchKernel(grid, kBlock, copy_s)(pclb_jit_pull_stamp_kernel<kR>, pull_p);
        if (done_evt0_ptr != 0) {
          CHECK_CUDA(cudaEventRecord(reinterpret_cast<cudaEvent_t>(done_evt0_ptr), copy_s));
        }
      }
    }

    if (do_conf != 0 && conf_bufs.has_value()) {
      const auto cp = ConfUpdateParams{
          .conf_bufs = static_cast<const int64_t*>(conf_bufs.value().data_ptr()),
          .conf_J = static_cast<float*>(conf_J.value().data_ptr()),
          .conf_cnt = static_cast<float*>(conf_cnt.value().data_ptr()),
          .conf_S = static_cast<uint32_t*>(conf_S.value().data_ptr()),
          .conf_tail = static_cast<int32_t*>(conf_tail.value().data_ptr()),
          .conf_dJ = static_cast<int32_t*>(conf_dJ.value().data_ptr()),
          .dual_ema = dual_ema.has_value() ? static_cast<float*>(dual_ema.value().data_ptr()) : nullptr,
          .dual_q12 = dual_q12.has_value() ? static_cast<int32_t*>(dual_q12.value().data_ptr()) : nullptr,
          .dual_scalars = dual_scalars.has_value() ? static_cast<float*>(dual_scalars.value().data_ptr()) : nullptr,
          .dual_snr_thr = dual_snr_thr.has_value() ? static_cast<float*>(dual_snr_thr.value().data_ptr()) : nullptr,
          .me = static_cast<int32_t>(me),
          .num_layers = static_cast<int32_t>(num_layers),
          .prev_epoch = static_cast<int32_t>(conf_prev_epoch & 0x7FFFFFFF),
          .new_epoch = static_cast<int32_t>(conf_new_epoch & 0x7FFFFFFF),
          .new_m_save = static_cast<int32_t>(conf_new_m_save),
          .ema_decay = static_cast<float>(conf_decay),
          .ema_decay_hi = static_cast<float>(conf_decay_hi),
          .shrink = static_cast<float>(conf_shrink),
          .donor_mode = static_cast<int32_t>(donor_mode),
      };
      LaunchKernel(static_cast<uint32_t>(num_layers), kBlock, copy_s)(pclb_conf_accum_kernel<kR, kE, kTopK>, cp);
      if (conf_prev_epoch > 0 && num_layers > 1) {
        LaunchKernel(static_cast<uint32_t>((num_layers - 1) * kConfPackSplits), kBlock, copy_s)(
            pclb_conf_pack_kernel<kR, kE, kTopK>, cp);
      }
    }
  }
};

}  // namespace sglang
