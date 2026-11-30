#pragma once
// Generalized PCLB shared device helpers templated on <kR, kE, kTopK> (kK=2 redundant slots/rank).
// Supports all 5 target MoE model families:
//   - DeepSeek-V4.1-Flash: E=384, K=6, R=4|8
//   - GLM-5.3-Flash:       E=288, K=8, R=8
//   - GLM-5.3 / GLM-5.2:   E=256, K=8, R=8
//   - HY-4:                E=256, K=8, R=8
//   - Inkling-FP8-block:   E=256, K=6, R=8
//   - Mistral-Large-3:     E=128, K=4, R=8
#include <cstdint>

namespace sglang {

namespace pclb_common {

constexpr int kK = 2;  // s=2 redundant slots per rank
constexpr int kHdr = 16;
constexpr int kEpoch = 0, kNTok = 1, kLA6 = 2, kScale = 3;
constexpr int kLARows = 4, kHasPrev = 5, kNTokPrev = 6, kJitEpoch = 7;
constexpr int kScaleBits = 10;
constexpr int kThrBits = 17;
constexpr int kThrOne = 1 << kThrBits;
constexpr int kAltBits = 10;
constexpr int kKeepShift = 16;
constexpr int kConfSub = 256;
constexpr int kConfK = 32;  // 32 entries/row * 4B = 128B (1 warp / 1 L2 cacheline)
constexpr int kConfQBits = 12;
constexpr int kConfQ = 1 << kConfQBits;
constexpr uint32_t kBlock = 256;
constexpr uint32_t kWarps = kBlock / 32;
constexpr uint32_t kPullBlocks = 64;

enum : int { kFallback = 0, kIdle = 1, kPred = 2 };

template <int kTopK>
constexpr int conf_scale_for_topk() {
  return (kTopK <= 4) ? 12 : ((kTopK <= 6) ? 60 : 840);
}

template <int kE>
constexpr int key_pitch_for_e() {
  constexpr int pl = kE / 32;
  return (pl % 2 == 0) ? (pl + 1) : pl;
}

__device__ __forceinline__ int32_t ld_b32(const int32_t* p) { return __ldcv(p); }
__device__ __forceinline__ int4 ld_b4(const int4* p) { return __ldcv(p); }
__device__ __forceinline__ int64_t ld_b64(const int64_t* p) { return __ldcv(p); }

__device__ __forceinline__ int32_t ld_acq_sys(const int32_t* p) {
  int32_t v;
  asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ int64_t ld_acq_sys64(const int64_t* p) {
  int64_t v;
  asm volatile("ld.acquire.sys.global.s64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_rel_sys(int32_t* p, int32_t v) {
  asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// ---- v6.9.2 Lock-Free Commit-If-Landed mid-chunk replica protocol (shared by pclb_mid_la & single_v5 router) ----
// Local per-layer state word cst[l] = (ep << 2) | code, ep in [1, 2^29):
//   code 1 = VETO (router(l-1) snapshotted before o1_plan(l) planned -> o1_plan(l) aborts)
//   code 2 = PLANNED_COPY (own slot DMA pending / landed via host-mapped landed[l] >= ep)
//   code 3 = PLANNED_NOCOPY (own slot table change without DMA, or no own change)
// NVLink board snapshot per layer (4 words, written by router(l-1), read by router(l) of every rank after
// the per-layer TP all-reduce): [0]=(ep<<2)|snap_code (1=VETO, 2=READY, 3=INFLIGHT), [1]=chg_bits|(copy_bits<<4),
// [2]=raw_new slot0, [3]=raw_new slot1. Located after the mid_la Top-2k region (64 + 80*kE + NL words).
constexpr int kMidCommitBase = 64;
constexpr int kMidCommitHistWords = 80;  // kMidSlots(2) * kMidMaxTgt(20) * 2
constexpr int32_t kCstVeto = 1, kCstPlannedCopy = 2, kCstPlannedNoCopy = 3;
constexpr int32_t kSnapVeto = 1, kSnapReady = 2, kSnapInflight = 3;

template <int kE>
__device__ __forceinline__ int64_t mid_commit_snap_off(int32_t num_layers, int32_t layer) {
  return kHdr + kMidCommitBase + static_cast<int64_t>(kMidCommitHistWords) * kE + num_layers +
         static_cast<int64_t>(layer) * 4;
}

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ int32_t wsum_i(int32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xffffffffu, v);
#else
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
#endif
}

__device__ __forceinline__ uint32_t order_key(float x) {
  const uint32_t u = __float_as_uint(x);
  return u ^ (static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u);
}

__device__ __forceinline__ float key_to_float(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ int64_t wsum_i64(int64_t v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float wsum_f(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

template <int kE>
__device__ __forceinline__ int32_t wload_row_sum(const int32_t* src, int32_t* dst, int lane) {
  static_assert(kE % 4 == 0, "kE must be divisible by 4");
  constexpr int kVec4 = kE / 4;
  const auto* s4 = reinterpret_cast<const int4*>(src);
  auto* d4 = reinterpret_cast<int4*>(dst);
  int32_t part = 0;
#pragma unroll
  for (int idx = lane; idx < kVec4; idx += 32) {
    const int4 v = ld_b4(s4 + idx);
    d4[idx] = v;
    part += v.x + v.y + v.z + v.w;
  }
  return wsum_i(part);
}

template <int kE>
__device__ __forceinline__ void wload_row(const int32_t* src, int32_t* dst, int lane) {
  static_assert(kE % 4 == 0, "kE must be divisible by 4");
  constexpr int kVec4 = kE / 4;
  const auto* s4 = reinterpret_cast<const int4*>(src);
  auto* d4 = reinterpret_cast<int4*>(dst);
#pragma unroll
  for (int idx = lane; idx < kVec4; idx += 32) {
    d4[idx] = ld_b4(s4 + idx);
  }
}

template <int kE>
__device__ __forceinline__ void conf_sparse_matvec_add(
    const int32_t* __restrict__ sCSum,
    const uint32_t* __restrict__ conf_S,
    const int32_t* __restrict__ conf_tail,
    int32_t* __restrict__ sOut,
    int64_t* __restrict__ sWarpTail,
    int32_t* __restrict__ sG,
    int tid,
    int warp,
    int lane,
    const int32_t* __restrict__ conf_far_p = nullptr) {
  for (int e = tid; e < kE; e += kBlock) sOut[e] = 0;
  __syncthreads();
  int64_t w_tail = 0;
  for (int j = warp; j < kE; j += static_cast<int>(kWarps)) {
    const int32_t cj = sCSum[j];
    if (cj == 0) continue;
    const uint32_t pk = conf_S[static_cast<int64_t>(j) * kConfK + lane];
    const uint32_t e = pk >> 16;
    const int32_t vq = static_cast<int32_t>(pk & 0xFFFFu);
    if (vq != 0 && e < static_cast<uint32_t>(kE)) {
      atomicAdd(sOut + e, cj * vq);
    }
    if (lane == 0) w_tail += static_cast<int64_t>(cj) * static_cast<int64_t>(conf_tail[j]);
  }
  if (lane == 0) sWarpTail[warp] = w_tail;
  __syncthreads();
  int64_t tail_tot = 0;
#pragma unroll
  for (int w = 0; w < static_cast<int>(kWarps); ++w) tail_tot += sWarpTail[w];
  const int64_t tail_per_e = tail_tot / kE;
  for (int e = tid; e < kE; e += kBlock) {
    const int64_t te = (conf_far_p != nullptr)
                           ? ((tail_tot * static_cast<int64_t>(conf_far_p[e])) >> kConfQBits)
                           : tail_per_e;
    const int64_t val = static_cast<int64_t>(sOut[e]) + te;
    const int64_t add = (val >= 0) ? ((val + (kConfQ >> 1)) >> kConfQBits)
                                   : -(((-val) + (kConfQ >> 1)) >> kConfQBits);
    const int64_t g = static_cast<int64_t>(sG[e]) + add;
    sG[e] = static_cast<int32_t>(g > 0 ? g : 0);
  }
}

template <int kR, int kE, int kTopK>
__device__ __forceinline__ void form_predicted_G(
    const int64_t* __restrict__ boards,
    const int32_t* __restrict__ ghist,
    const uint32_t* __restrict__ conf_S,
    const int32_t* __restrict__ conf_tail,
    const int32_t* __restrict__ dual_q12,
    int32_t sC[kR][kE],
    int32_t sBuf[kWarps][kE],
    int32_t sG[kE],
    int32_t sCSum[kE],
    int32_t sHdr[kR][8],
    int32_t sSum[kR],
    int32_t sState[kR],
    int32_t sDonor[kR],
    int32_t sAlphaQ10[kR],
    float sCPMean[kR],
    float sCPInvNorm[kR],
    int64_t sWarpTail[kWarps],
    bool any_pred,
    int64_t off_t,
    int64_t off_d,
    int64_t off_cp,
    int32_t epoch,
    int32_t use_ghist,
    int32_t donor_mode,
    float donor_tau,
    int32_t count_mode,
    int tid,
    int warp,
    int lane,
    const int32_t* __restrict__ conf_far_p = nullptr,
    const int32_t* __restrict__ sLayerScale = nullptr) {
  static_assert(kE % 32 == 0, "kE must be divisible by 32");
  constexpr int kPerLane = kE / 32;

  // Phase 2: cross-rank 'eg' / 'hyb' donor selection
  if (any_pred && (donor_mode == 1 || donor_mode == 3)) {
    if (warp < kR && sHdr[warp][kHasPrev] > 0 && sHdr[warp][kNTokPrev] > 0) {
      const auto* b = reinterpret_cast<const int32_t*>(boards[warp]);
      wload_row<kE>(b + off_cp, sBuf[warp], lane);
      float s1 = 0.0f;
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) s1 += static_cast<float>(sBuf[warp][lane + 32 * j]);
      const float m = wsum_f(s1) * (1.0f / static_cast<float>(kE));
      float s2 = 0.0f;
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        const float df = static_cast<float>(sBuf[warp][lane + 32 * j]) - m;
        s2 += df * df;
      }
      const float n2 = wsum_f(s2);
      if (lane == 0) {
        sCPMean[warp] = m;
        sCPInvNorm[warp] = n2 > 1e-6f ? rsqrtf(n2) : 0.0f;
      }
    }
    __syncthreads();
    if (warp < kR && sState[warp] == kPred) {
      float s1 = 0.0f;
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) s1 += static_cast<float>(sC[warp][lane + 32 * j]);
      const float mr = wsum_f(s1) * (1.0f / static_cast<float>(kE));
      float s2 = 0.0f;
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        const float rcj = static_cast<float>(sC[warp][lane + 32 * j]) - mr;
        s2 += rcj * rcj;
      }
      const float rn2 = wsum_f(s2);
      int best_q = -1;
      float best_s = -2.0f;
      if (rn2 > 1e-6f) {
        const float rinv = rsqrtf(rn2);
        for (int q = 0; q < kR; ++q) {
          const float qinv = sCPInvNorm[q];
          if (qinv <= 0.0f) continue;
          const float mq = sCPMean[q];
          float dot = 0.0f;
#pragma unroll
          for (int j = 0; j < kPerLane; ++j) {
            const float rcj = static_cast<float>(sC[warp][lane + 32 * j]) - mr;
            dot += rcj * (static_cast<float>(sBuf[q][lane + 32 * j]) - mq);
          }
          const float corr = wsum_f(dot) * rinv * qinv;
          if (corr > best_s) {
            best_s = corr;
            best_q = q;
          }
        }
      }
      if (lane == 0) {
        if (donor_mode == 1) {
          sDonor[warp] = (best_q >= 0 && best_s >= donor_tau) ? best_q : -1;
          sAlphaQ10[warp] = 0;
        } else {
          if (best_q >= 0 && best_s > donor_tau) {
            const float denom = fmaxf(1.0f - donor_tau, 1e-4f);
            const float a = fminf(1.0f, fmaxf(0.0f, (best_s - donor_tau) / denom));
            const int32_t aq = static_cast<int32_t>(lrintf(a * 1024.0f));
            sDonor[warp] = aq > 0 ? best_q : -1;
            sAlphaQ10[warp] = aq;
          } else {
            sDonor[warp] = -1;
            sAlphaQ10[warp] = 0;
          }
        }
      }
    }
    __syncthreads();

    if (donor_mode == 3) {
      for (int j = tid; j < kE; j += kBlock) {
        int64_t cs = 0;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (sState[r] != kPred) continue;
          const int64_t c_cur = (static_cast<int64_t>(sHdr[r][kScale]) * sC[r][j]) >> kScaleBits;
          const int dq = sDonor[r];
          const int32_t aq = sAlphaQ10[r];
          if (dq >= 0 && aq > 0) {
            int64_t cp = static_cast<int64_t>(sBuf[dq][j]);
            const int32_t nr = sHdr[r][kNTok], nq = sHdr[dq][kNTokPrev];
            if (nr != nq && nq > 0) cp = (cp * nr) / nq;
            cs += c_cur - ((static_cast<int64_t>(aq) * cp + 512) >> 10);
          } else {
            cs += c_cur;
          }
        }
        sCSum[j] = static_cast<int32_t>(cs);
      }
      __syncthreads();
    }
  }

  // Phase 3a: baseline contribution
  if (use_ghist) {
    if (any_pred) {
      if (warp < kR && sState[warp] != kFallback) {
        const auto* b = reinterpret_cast<const int32_t*>(boards[warp]);
        wload_row<kE>(b + off_t, sBuf[warp], lane);
      }
      __syncthreads();
      for (int e = tid; e < kE; e += kBlock) {
        int64_t g = ghist[e];
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (sState[r] != kFallback) g -= sBuf[r][e];
        }
        sG[e] = static_cast<int32_t>(g);
      }
      __syncthreads();
    } else {
      for (int e = tid; e < kE; e += kBlock) sG[e] = ghist[e] > 0 ? ghist[e] : 0;
      __syncthreads();
      return;
    }
  } else {
    if (warp < kR && sState[warp] == kFallback && sHdr[warp][kHasPrev] > 0) {
      const auto* b = reinterpret_cast<const int32_t*>(boards[warp]);
      wload_row<kE>(b + off_t, sBuf[warp], lane);
    }
    __syncthreads();
    for (int e = tid; e < kE; e += kBlock) {
      int64_t g = 0;
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        if (sState[r] != kFallback || sHdr[r][kHasPrev] <= 0) continue;
        const bool same = (sHdr[r][kEpoch] == epoch);
        const int32_t n_cur = sHdr[r][kNTok];
        const int32_t n_prev = sHdr[r][kNTokPrev];
        if (same) {
          if (n_prev > 0 && n_cur > 0 && n_cur <= 4 * n_prev) {
            g += (n_cur == n_prev) ? static_cast<int64_t>(sBuf[r][e])
                                   : (static_cast<int64_t>(sBuf[r][e]) * n_cur) / n_prev;
          }
        } else {
          g += static_cast<int64_t>(sBuf[r][e]);
        }
      }
      sG[e] = static_cast<int32_t>(g > 0 ? g : 0);
    }
    __syncthreads();
    if (!any_pred) return;
  }

  // Phase 3b: predicted counts for kPred peers
  if (donor_mode == 2 || donor_mode == 3) {
    if (donor_mode == 2) {
      for (int j = tid; j < kE; j += kBlock) {
        int64_t cs = 0;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (sState[r] == kPred) cs += (static_cast<int64_t>(sHdr[r][kScale]) * sC[r][j]) >> kScaleBits;
        }
        sCSum[j] = static_cast<int32_t>(cs);
      }
      __syncthreads();
    } else {
      bool need_t = false;
      if (warp < kR) {
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (sState[r] == kPred && sDonor[r] == warp && sAlphaQ10[r] > 0) need_t = true;
        }
      }
      if (need_t) {
        const auto* b = reinterpret_cast<const int32_t*>(boards[warp]);
        wload_row<kE>(b + off_t, sBuf[warp], lane);
      }
      __syncthreads();
      for (int e = tid; e < kE; e += kBlock) {
        int64_t g = sG[e];
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (sState[r] != kPred) continue;
          const int dq = sDonor[r];
          const int32_t aq = sAlphaQ10[r];
          if (dq >= 0 && aq > 0) {
            int64_t tp = static_cast<int64_t>(sBuf[dq][e]);
            const int32_t nr = sHdr[r][kNTok], nq = sHdr[dq][kNTokPrev];
            if (nr != nq && nq > 0) tp = (tp * nr) / nq;
            g += (static_cast<int64_t>(aq) * tp + 512) >> 10;
          }
        }
        sG[e] = static_cast<int32_t>(g);
      }
      __syncthreads();
    }
    if (conf_S != nullptr && conf_tail != nullptr) {
      conf_sparse_matvec_add<kE>(sCSum, conf_S, conf_tail, sBuf[0], sWarpTail, sG, tid, warp, lane, conf_far_p);
    } else {
      for (int e = tid; e < kE; e += kBlock) {
        const int64_t g = static_cast<int64_t>(sG[e]) + static_cast<int64_t>(sCSum[e]);
        sG[e] = static_cast<int32_t>(g > 0 ? g : 0);
      }
    }
  } else if (donor_mode == 4 || donor_mode == 5) {
    if (warp < kR && sState[warp] == kPred) {
      const auto* b = reinterpret_cast<const int32_t*>(boards[warp]);
      wload_row<kE>(b + off_cp, sBuf[warp], lane);
    }
    __syncthreads();
    for (int e = tid; e < kE; e += kBlock) {
      int64_t add = 0;
      if (donor_mode == 4) {
        int64_t ct = 0, cn = 0;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (sState[r] != kPred) continue;
          const int64_t sc = static_cast<int64_t>((sLayerScale != nullptr && sLayerScale[r] > 0) ? sLayerScale[r] : sHdr[r][kScale]);
          ct += (sc * static_cast<int64_t>(sC[r][e])) >> kScaleBits;
          cn += (sc * static_cast<int64_t>(sBuf[r][e])) >> kScaleBits;
        }
        sCSum[e] = static_cast<int32_t>(ct);
        if (dual_q12 != nullptr) {
          const int64_t sh = static_cast<int64_t>(dual_q12[e]);
          const int64_t bh = static_cast<int64_t>(dual_q12[kE + e]);
          add = (ct * sh + cn * bh + (kConfQ >> 1)) >> kConfQBits;
        } else {
          add = ct;
        }
      } else {
        int64_t cth = 0, ctl = 0, cnh = 0, cnl = 0;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (sState[r] != kPred) continue;
          const int64_t sc = static_cast<int64_t>(sHdr[r][kScale]);
          const uint32_t pt = static_cast<uint32_t>(sC[r][e]);
          const uint32_t pn = static_cast<uint32_t>(sBuf[r][e]);
          cth += (sc * static_cast<int64_t>(pt & 0xFFFFu)) >> kScaleBits;
          ctl += (sc * static_cast<int64_t>(pt >> 16)) >> kScaleBits;
          cnh += (sc * static_cast<int64_t>(pn & 0xFFFFu)) >> kScaleBits;
          cnl += (sc * static_cast<int64_t>(pn >> 16)) >> kScaleBits;
        }
        sCSum[e] = static_cast<int32_t>(cth + ctl);
        if (dual_q12 != nullptr) {
          const int64_t sh = static_cast<int64_t>(dual_q12[e]);
          const int64_t bh = static_cast<int64_t>(dual_q12[kE + e]);
          const int64_t sl = static_cast<int64_t>(dual_q12[2 * kE + e]);
          const int64_t bl = static_cast<int64_t>(dual_q12[3 * kE + e]);
          add = (cth * sh + ctl * sl + cnh * bh + cnl * bl + (kConfQ >> 1)) >> kConfQBits;
        } else {
          add = cth + ctl;
        }
      }
      const int64_t g = static_cast<int64_t>(sG[e]) + add;
      sG[e] = static_cast<int32_t>(g > 0 ? g : 0);
    }
    __syncthreads();
    if (conf_S != nullptr && conf_tail != nullptr) {
      conf_sparse_matvec_add<kE>(sCSum, conf_S, conf_tail, sBuf[0], sWarpTail, sG, tid, warp, lane, conf_far_p);
    }
  } else {
    bool need_d = false;
    if (warp < kR) {
      if (donor_mode == 0) {
        need_d = (sState[warp] == kPred);
      } else {
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (sState[r] == kPred && sDonor[r] == warp) need_d = true;
        }
      }
    }
    if (need_d) {
      const auto* b = reinterpret_cast<const int32_t*>(boards[warp]);
      wload_row<kE>(b + off_d, sBuf[warp], lane);
    }
    __syncthreads();

    for (int e = tid; e < kE; e += kBlock) {
      int64_t g = sG[e];
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        if (sState[r] != kPred) continue;
        const int64_t c_scaled = (static_cast<int64_t>(sHdr[r][kScale]) * sC[r][e]) >> kScaleBits;
        int64_t pr = 0;
        if (donor_mode == 0) {
          pr = c_scaled + sBuf[r][e];
        } else {
          const int dq = sDonor[r];
          if (dq >= 0) {
            int64_t dl = sBuf[dq][e];
            const int32_t nr = sHdr[r][kNTok], nq = sHdr[dq][kNTokPrev];
            if (nr != nq && nq > 0) dl = static_cast<int64_t>(static_cast<double>(dl) * nr / nq);
            pr = c_scaled + dl;
          } else if (count_mode == 1) {
            const int32_t tot = sSum[r];
            pr = tot > 0 ? (static_cast<int64_t>(sC[r][e]) * (static_cast<int64_t>(sHdr[r][kNTok]) * kTopK) / tot) : 0;
          } else {
            pr = c_scaled;
          }
        }
        g += (pr > 0 ? pr : 0);
      }
      sG[e] = static_cast<int32_t>(g > 0 ? g : 0);
    }
  }
  __syncthreads();
}

}  // namespace pclb_common

}  // namespace sglang
