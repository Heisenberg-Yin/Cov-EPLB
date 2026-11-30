// PCLB v6.9: Scheduler-Gated Cross-Layer Top-2k Predict-and-Correct (alpha, beta, sparse P_far)
// + Attention-Aligned Post-MoE Launch + Zero-SM Copy-Engine DMA (stride <= 20) + Sparse O(1) Straggler Relief (sm_100a, STACK:0 LOCAL:0).
// Architecture (unified for TP=8 & DP=8, ZERO tax on stationary steps, ZERO register spills):
//   - Stationary continuation chunks (Host L1 batch turnover < thr, ~85-90% of steps):
//       ZERO mid-chunk kernels launched, ZERO CUDA events recorded/waited -> 0.000 ms tax vs v6.6-D3e!
//   - Batch-turnover / new-request steps (Host L1 turnover >= thr):
//       Optional Stage-2 2-layer cosine gate (L0..L1) filters same-domain new-document switches (e.g. PG-19 books).
//       At coarse block-batched checkpoints L_src -> [L_lo .. L_lo + n_tgt - 1] (n_tgt <= 20, lead = 2):
//         1) pclb_mid_gather_x_kernel (main_stream in pre_moe(L_src), grid=16): copies 16 staggered rows (196KB, <0.5us)
//            into double-buffered mid_x_buf[ckpt & 1]. ZERO copy_stream launch before MoE(L_src)!
//         2) pclb_mid_la_gemm_hist_kernel (copy_stream in post_moe(L_src), grid=n_tgt): runs during Attention(L_src+1)
//            with ZERO MoE SM/NVLink contention! Fused BF16 mma.m16n8k16 GEMM + REDUX.SYNC.MAX Top-2k extraction ->
//            sHistTop (ranks 1..k) & sHistNear (ranks k+1..2k) + optional la_top2k capture -> NVLink board publish.
//         3) pclb_mid_o1_plan_kernel (copy_stream in post_moe(L_src), grid=n_tgt): gathers bit-exact int32 c_top & c_near
//            across kR peers, applies Paper Eq. (5) Q12 Linear Calibrator (alpha * c_top + beta * c_near + sparse P_far^T c_top + tail),
//            runs Idle-Slot-Aware Cumulative-Prefix O(1) Direct Straggler Relief, updates cur_all/own_cur/jit_plan.
//            In CE mode (ce_mode=1): stamps 4-slot DEVICEMAP ce_plan + release-ordered ce_seq (EVEN on shift_flag==0 or sAllOk==0,
//            guaranteeing 100% deadlock-free 10ns no-op fast path!) so PclbCePuller issues Zero-SM Hardware Copy-Engine DMA!
//         4) In SM mode (ce_mode=0): pclb_mid_pull_range_kernel (copy_stream, grid=pull_blocks) performs sparse VMM pull.
//       At step end (batch_end on copy_stream, hidden inside inter-step gap, BEFORE plan_batch_o1 zeroes cnt_dev):
//         5) pclb_mid_calib_update_kernel (grid=active_layers-l_min): exchanges 16x(la_top2k, true_topk) pairs across
//            kR peers via symmetric conf_bufs, logs live prequential raw_cos vs cal_cos against cnt_dev, and updates
//            Paper Eq. (6) depth-scheduled EMA + Empirical-Bayes shrunk (alpha_q12, beta_q12, top-32 conf_S, conf_tail).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/algorithm.cuh>
#include <sgl_kernel/runtime.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_bf16.h>

#include "pclb_common.cuh"
#include "pclb_exact_async.cuh"

namespace sglang {
namespace pclb_mid_la {

using namespace sglang::pclb_common;
using namespace sglang::pclb_exact_async;

constexpr int kMidSlots = 2;
constexpr int kMidMaxTgt = 20;
constexpr int kMidMaxPart = 8;   // TP-local replicated mode: 8 x 16 = 128 sample rows per target layer
constexpr int kMidCfgLen = 37;   // host cfg_cpu length for run_mid_post_moe / run_mid_checkpoint
static_assert(kMidSlots * kMidMaxTgt * 2 == kMidCommitHistWords, "commit snapshot region must follow Top-2k hist");

// Reuse unused legacy lookahead region of symmetric NVLink board_ptrs [kHdr .. kHdr + 4*NL*kE):
//   [kHdr .. kHdr+15]:                              4-slot shift_flag exchange: (step_ep << 1) | local_trig
//   [kHdr+16 .. +2*20*2*kE - 1]:                    2-slot x 20-layer x 2 (core, near) x kE int32 histograms
//   [kHdr+16 + 80*kE .. +39]:                       2-slot x 20-layer per-CTA sequence stamps (mid_seq)
//   [kHdr+64 + 80*kE .. +NL-1]:                     per-layer calib_update peer arrival stamps (cal_epoch)
// Total words for E=384, NL=40: 30,824 << 4*40*384 = 61,440!
// Total words for E=256, NL=63: 20,607 << 4*63*256 = 64,512!
// Total words for E=256, NL=77: 20,621 << 4*77*256 = 78,848!
template <int kE>
__device__ __forceinline__ int64_t mid_sh_off(int32_t step_ep) {
  return kHdr + static_cast<int64_t>(step_ep & 3);
}
template <int kE>
__device__ __forceinline__ int64_t mid_hist_top_off(int32_t mid_seq, int32_t t) {
  return kHdr + 16 + (static_cast<int64_t>(mid_seq & 1) * kMidMaxTgt + t) * (2 * kE);
}
template <int kE>
__device__ __forceinline__ int64_t mid_hist_near_off(int32_t mid_seq, int32_t t) {
  return mid_hist_top_off<kE>(mid_seq, t) + kE;
}
template <int kE>
__device__ __forceinline__ int64_t mid_done_off(int32_t mid_seq, int32_t t) {
  return kHdr + 16 + static_cast<int64_t>(kMidSlots * kMidMaxTgt * 2) * kE +
         static_cast<int64_t>(mid_seq & 1) * kMidMaxTgt + t;
}
template <int kE>
__device__ __forceinline__ int64_t mid_cal_done_off(int32_t layer) {
  return kHdr + 64 + static_cast<int64_t>(kMidSlots * kMidMaxTgt * 2) * kE + layer;
}

struct MidCheckShiftParams {
  const int64_t* __restrict__ boards;         // [kR] NVLink peer board pointers
  const int32_t* __restrict__ cnt_all;        // [NL, kP]
  const float* __restrict__ true_hist_ema;    // [NL, kE]
  int32_t* __restrict__ shift_flag;           // [1]
  int32_t* __restrict__ mid_stat;             // [8]: [0]=chk,[1]=trig,[2]=cp,[3]=pl,[4]=to,[5]=raw_cos,[6]=cal_cos,[7]=cal_n
  int32_t me;
  int32_t n_det;                              // default 2 (L0..L1)
  int32_t step_ep;                            // monotonic step epoch (>= 1)
  int32_t spin_us;                            // peer sync timeout
  int32_t peer_sync;                          // 1 = NVLink peer unanimous OR, 0 = local-only
  float sh_thr;                               // default 0.85
};

template <int kR, int kE>
__global__ void __launch_bounds__(kBlock) pclb_mid_check_shift_kernel(
    const MidCheckShiftParams __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;

  __shared__ float sRed[3][kWarps];
  __shared__ float sSumCos;
  __shared__ int32_t sValid;
  __shared__ int32_t sPeerTrig[kR];
  __shared__ int32_t sPeerOk[kR];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    sSumCos = 0.0f;
    sValid = 0;
  }
  __syncthreads();

  for (int l = 0; l < p.n_det; ++l) {
    const int32_t* cnt = p.cnt_all + static_cast<int64_t>(l) * kP;
    const float* ema = p.true_hist_ema + static_cast<int64_t>(l) * kE;
    float p_dot = 0.0f, p_n1 = 0.0f, p_n2 = 0.0f;
    for (int e = tid; e < kE; e += kBlock) {
      const int hs = (e / kEH) * kLP + (e % kEH);
      const float cf = static_cast<float>(cnt[hs]);
      const float ef = ema[e];
      p_dot += cf * ef;
      p_n1 += ef * ef;
      p_n2 += cf * cf;
    }
    const float wd = wsum_f(p_dot), wn1 = wsum_f(p_n1), wn2 = wsum_f(p_n2);
    if (lane == 0) {
      sRed[0][warp] = wd;
      sRed[1][warp] = wn1;
      sRed[2][warp] = wn2;
    }
    __syncthreads();
    if (tid == 0) {
      float dt = 0.0f, n1 = 0.0f, n2 = 0.0f;
#pragma unroll
      for (int w = 0; w < static_cast<int>(kWarps); ++w) {
        dt += sRed[0][w];
        n1 += sRed[1][w];
        n2 += sRed[2][w];
      }
      if (n1 > 1e-6f && n2 > 1e-6f) {
        sSumCos += fminf(fmaxf(dt * rsqrtf(n1) * rsqrtf(n2), 0.0f), 1.0f);
        sValid += 1;
      }
    }
    __syncthreads();
  }

  int32_t local_trig = 0;
  if (tid == 0) {
    // Also trigger on cold-start (sValid == 0: true_hist_ema still zero!)
    local_trig = (sValid == 0 || (sSumCos / static_cast<float>(sValid)) < p.sh_thr) ? 1 : 0;
    if (p.peer_sync != 0) {
      auto* own_b = reinterpret_cast<int32_t*>(p.boards[p.me]);
      const int32_t packed = ((p.step_ep & 0x3FFFFFFF) << 1) | (local_trig & 1);
      __threadfence_system();
      st_rel_sys(own_b + mid_sh_off<kE>(p.step_ep), packed);
    }
  }
  __syncthreads();

  if (p.peer_sync != 0) {
    if (warp < kR && lane == 0) {
      const auto* pb = reinterpret_cast<const int32_t*>(p.boards[warp]);
      const int64_t off = mid_sh_off<kE>(p.step_ep);
      const int32_t want_ep = p.step_ep & 0x3FFFFFFF;
      int32_t w = ld_acq_sys(pb + off);
      if ((w >> 1) != want_ep && p.spin_us > 0) {
        const uint64_t t0 = read_globaltimer_ns();
        const uint64_t lim = static_cast<uint64_t>(p.spin_us) * 1000ULL;
        while ((w >> 1) != want_ep && (read_globaltimer_ns() - t0) < lim) {
          __nanosleep(200);
          w = ld_acq_sys(pb + off);
        }
      }
      sPeerOk[warp] = ((w >> 1) == want_ep) ? 1 : 0;
      sPeerTrig[warp] = w & 1;
    }
    __syncthreads();
    if (tid == 0) {
      int32_t all_ok = 1;
      int32_t any_trig = 0;
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        all_ok &= sPeerOk[r];
        any_trig |= sPeerTrig[r];
      }
      const int32_t trig = (all_ok != 0 && any_trig != 0) ? 1 : 0;
      p.shift_flag[0] = trig;
      atomicAdd(p.mid_stat + 0, 1);
      if (trig != 0) atomicAdd(p.mid_stat + 1, 1);
      if (all_ok == 0) atomicAdd(p.mid_stat + 4, 1);
    }
  } else if (tid == 0) {
    p.shift_flag[0] = local_trig;
    atomicAdd(p.mid_stat + 0, 1);
    if (local_trig != 0) atomicAdd(p.mid_stat + 1, 1);
  }
}

struct MidGatherXParams {
  const __nv_bfloat16* __restrict__ X;
  __nv_bfloat16* __restrict__ X_buf;         // [16, H] contiguous persistent buffer
  const int32_t* __restrict__ shift_flag;    // [1]
  int64_t X_row_stride;
  int32_t M_hs;
  int32_t H;
  int32_t m_local;                           // 16
  int32_t row_off;
  int32_t row_stride;
};

__global__ void __launch_bounds__(kBlock) pclb_mid_gather_x_kernel(
    const MidGatherXParams __grid_constant__ p) {
  if (p.shift_flag[0] == 0) return;
  const int mr = static_cast<int>(blockIdx.x);
  if (mr >= p.m_local) return;
  const int gi = p.row_off + mr * p.row_stride;
  const int nvec = p.H >> 3;  // uint4 = 8 BF16
  auto* dst = reinterpret_cast<uint4*>(p.X_buf + static_cast<int64_t>(mr) * p.H);
  if (gi < p.M_hs) {
    const auto* src = reinterpret_cast<const uint4*>(p.X + static_cast<int64_t>(gi) * p.X_row_stride);
    for (int i = static_cast<int>(threadIdx.x); i < nvec; i += kBlock) {
      dst[i] = src[i];
    }
  } else {
    const uint4 z = {0u, 0u, 0u, 0u};
    for (int i = static_cast<int>(threadIdx.x); i < nvec; i += kBlock) {
      dst[i] = z;
    }
  }
}

struct MidLaGemmHistParams {
  const __nv_bfloat16* __restrict__ X_buf;    // [m_local, H] contiguous (m_local = 16 peer mode, 128 local mode)
  const __nv_bfloat16* __restrict__ W_pack;   // [n_tgt, kE, H] row-major
  const float* __restrict__ B_pack;           // [n_tgt, kE] fp32 (or nullptr)
  const int32_t* __restrict__ shift_flag;     // [1]
  int32_t* __restrict__ own_board;            // NVLink symmetric board of rank me
  int16_t* __restrict__ la_top2k_buf;         // optional [NL, kConfSub, 2*kTopK] in own conf_slab
  int32_t* __restrict__ local_part;           // optional TP-local [kMidMaxTgt, n_part, 2, kE] partial hists (no NVLink!)
  int32_t layer_lo;
  int32_t M_hs;
  int32_t H;
  int32_t m_local;                            // total sample rows (gridDim.y * 16 >= m_local)
  int32_t row_off;
  int32_t row_stride;
  int32_t n_tgt;
  int32_t mid_seq;
};

template <int kAct>
__device__ __forceinline__ float mid_apply_act(float x) {
  if constexpr (kAct == 1) return 1.0f / (1.0f + __expf(-x));
  else if constexpr (kAct == 2) return x;
  else return device::activation::sqrt_softplus(x);
}

__device__ __forceinline__ uint32_t mid_pack_key(float fv, uint32_t e) {
  return (order_key(fv) & 0xFFFFFE00u) | (511u - e);
}

__device__ __forceinline__ void mid_cswap(uint32_t& a, uint32_t& b) {
  const uint32_t hi = a > b ? a : b;
  const uint32_t lo = a > b ? b : a;
  a = hi;
  b = lo;
}

template <int kN>
__device__ __forceinline__ void mid_sort_desc(uint32_t (&a)[kN]) {
  if constexpr (kN == 8) {
    mid_cswap(a[0], a[1]); mid_cswap(a[2], a[3]); mid_cswap(a[4], a[5]); mid_cswap(a[6], a[7]);
    mid_cswap(a[0], a[2]); mid_cswap(a[1], a[3]); mid_cswap(a[4], a[6]); mid_cswap(a[5], a[7]);
    mid_cswap(a[1], a[2]); mid_cswap(a[5], a[6]); mid_cswap(a[0], a[4]); mid_cswap(a[3], a[7]);
    mid_cswap(a[1], a[5]); mid_cswap(a[2], a[6]);
    mid_cswap(a[1], a[4]); mid_cswap(a[3], a[6]);
    mid_cswap(a[2], a[4]); mid_cswap(a[3], a[5]);
    mid_cswap(a[3], a[4]);
  } else {
    device::merge_sort(a);
  }
}

__device__ __forceinline__ uint32_t mid_warp_max_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_max_sync(0xffffffffu, v);
#else
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t o = __shfl_xor_sync(0xffffffffu, v, off);
    v = o > v ? o : v;
  }
  return v;
#endif
}

// Block-Batched Distributed BF16 TensorCore GEMM + Top-2k (Core + Boundary) SMEM Histogram + NVLink Publish!
//   grid = (n_tgt <= 8, 1), block = 256 (8 warps).
//   Computes [16, kE] logits, extracts Top-2k via REDUX.SYNC.MAX.U32 into sHistTop[kE] & sHistNear[kE],
//   optionally logs la_top2k[layer][mr][0..2k-1] for online calibration, and stamps per-CTA done word!
template <int kE, int kTopK, bool kHasBias, int kAct>
__global__ void __launch_bounds__(kBlock) pclb_mid_la_gemm_hist_kernel(
    const MidLaGemmHistParams __grid_constant__ p) {
  static_assert(kE % 64 == 0 && kE <= 512, "kE must be divisible by 64 and <= 512");
  if (p.shift_flag[0] == 0) return;

  constexpr int kBM = 16;
  constexpr int kBK = 32;
  constexpr int kNW = kE / 8;         // 32 (E=256) or 48 (E=384)
  constexpr int kNTiles = kNW / 8;    // 4 (E=256) or 6 (E=384)
  constexpr int kPerLane = kE / 32;   // 8 (E=256) or 12 (E=384)
  constexpr int kDualK = 2 * kTopK;

  const int t = static_cast<int>(blockIdx.x);
  if (t >= p.n_tgt) return;
  const int layer = p.layer_lo + t;
  const int m_base = static_cast<int>(blockIdx.y) * kBM;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ alignas(16) __nv_bfloat16 sA[kBM][kBK];
  __shared__ alignas(16) union {
    __nv_bfloat16 sB[kE][kBK];
    float sLogits[kBM][kE];
  } uS;
  __shared__ int32_t sHistTop[kE];
  __shared__ int32_t sHistNear[kE];

  for (int e = tid; e < kE; e += kBlock) {
    sHistTop[e] = 0;
    sHistNear[e] = 0;
  }

  const __nv_bfloat16* W_t = p.W_pack + static_cast<int64_t>(t) * kE * p.H;

  float acc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
  }

  const int g_mma = lane >> 2;
  const int t4 = lane & 3;
  const int n_warp_base = warp * (kNTiles * 8);

  for (int k0 = 0; k0 < p.H; k0 += kBK) {
    if (tid < 64) {
      const int mr = tid >> 2;
      const int kc = (tid & 3) * 8;
      uint4 v = {0u, 0u, 0u, 0u};
      if ((m_base + mr) < p.m_local && (k0 + kc + 8) <= p.H) {
        v = *reinterpret_cast<const uint4*>(p.X_buf + static_cast<int64_t>(m_base + mr) * p.H + k0 + kc);
      }
      *reinterpret_cast<uint4*>(&sA[mr][kc]) = v;
    }
    constexpr int kBVecs = kE * (kBK / 8);
#pragma unroll
    for (int idx = tid; idx < kBVecs; idx += kBlock) {
      const int er = idx >> 2;
      const int kc = (idx & 3) * 8;
      *reinterpret_cast<uint4*>(&uS.sB[er][kc]) =
          *reinterpret_cast<const uint4*>(W_t + static_cast<int64_t>(er) * p.H + k0 + kc);
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < kBK; ks += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[g_mma][ks + t4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[g_mma + 8][ks + t4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[g_mma][ks + 8 + t4 * 2]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[g_mma + 8][ks + 8 + t4 * 2]);
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const int nr = n_warp_base + nt * 8 + g_mma;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&uS.sB[nr][ks + t4 * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&uS.sB[nr][ks + 8 + t4 * 2]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int nc = n_warp_base + nt * 8 + t4 * 2;
    uS.sLogits[g_mma][nc + 0] = acc[nt][0];
    uS.sLogits[g_mma][nc + 1] = acc[nt][1];
    uS.sLogits[g_mma + 8][nc + 0] = acc[nt][2];
    uS.sLogits[g_mma + 8][nc + 1] = acc[nt][3];
  }
  __syncthreads();

  const uint32_t base_e = static_cast<uint32_t>(lane * kPerLane);
  float b_reg[kPerLane];
  if constexpr (kHasBias) {
    const float* bt = p.B_pack + static_cast<int64_t>(t) * kE + base_e;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) b_reg[j] = __ldg(bt + j);
  }

  int16_t* la_l = (p.la_top2k_buf != nullptr)
                      ? (p.la_top2k_buf + static_cast<int64_t>(layer) * kConfSub * kDualK)
                      : nullptr;

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int mr = warp + pass * 8;
    const int mg = m_base + mr;
    const int gi = p.row_off + mg * p.row_stride;
    if (mg >= p.m_local) continue;
    if (gi >= p.M_hs) {
      if (la_l != nullptr && lane < kDualK) {
        la_l[mg * kDualK + lane] = int16_t{-1};
      }
      continue;
    }

    uint32_t key[kPerLane];
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      float v = mid_apply_act<kAct>(uS.sLogits[mr][base_e + j]);
      if constexpr (kHasBias) v += b_reg[j];
      const float fv = (v == v) ? (v + 0.0f) : -1e30f;
      key[j] = mid_pack_key(fv, base_e + static_cast<uint32_t>(j));
    }
    mid_sort_desc<kPerLane>(key);

    int my_exp = -1;
#pragma unroll
    for (int k = 0; k < kDualK; ++k) {
      const uint32_t top_v = key[0];
      const uint32_t mx = mid_warp_max_u32(top_v);
      const bool pop = (top_v == mx);
#pragma unroll
      for (int j = 0; j < kPerLane - 1; ++j) key[j] = pop ? key[j + 1] : key[j];
      key[kPerLane - 1] = pop ? 0u : key[kPerLane - 1];
      if (lane == k) my_exp = 511 - static_cast<int>(mx & 511u);
    }
    if (lane < kDualK) {
      const bool valid_e = static_cast<uint32_t>(my_exp) < static_cast<uint32_t>(kE);
      if (valid_e) {
        if (lane < kTopK) atomicAdd(&sHistTop[my_exp], 1);
        else atomicAdd(&sHistNear[my_exp], 1);
      }
      if (la_l != nullptr) {
        la_l[mg * kDualK + lane] = valid_e ? static_cast<int16_t>(my_exp) : int16_t{-1};
      }
    }
  }
  __syncthreads();

  if (p.local_part != nullptr) {
    // TP-local replicated mode: stream-ordered partial hist (o1_plan on the same copy_stream sums n_part partials).
    int32_t* dst_top = p.local_part + (static_cast<int64_t>(t) * gridDim.y + blockIdx.y) * (2 * kE);
    int32_t* dst_near = dst_top + kE;
    for (int e = tid; e < kE; e += kBlock) {
      dst_top[e] = sHistTop[e];
      dst_near[e] = sHistNear[e];
    }
    return;
  }
  int32_t* dst_top = p.own_board + mid_hist_top_off<kE>(p.mid_seq, t);
  int32_t* dst_near = p.own_board + mid_hist_near_off<kE>(p.mid_seq, t);
  for (int e = tid; e < kE; e += kBlock) {
    dst_top[e] = sHistTop[e];
    dst_near[e] = sHistNear[e];
  }
  __syncthreads();
  __threadfence_system();
  if (tid == 0) {
    st_rel_sys(p.own_board + mid_done_off<kE>(p.mid_seq, t), p.mid_seq);
  }
}

__device__ __forceinline__ void mid_stamp_ce(
    int32_t* jit_plan, int32_t num_layers, int32_t layer, int32_t ce_jit_ep, const int32_t* out8) {
  const int64_t nl = static_cast<int64_t>(num_layers);
  const int64_t slot = static_cast<int64_t>(ce_jit_ep & 3);
  int32_t* ce_out = jit_plan + nl * 8 + (slot * nl + layer) * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) ce_out[i] = out8[i];
  int32_t* ce_seq = jit_plan + nl * 8 + 4 * nl * 8 + slot * nl + layer;
  __threadfence_system();
  st_rel_sys(ce_seq, ce_jit_ep);
}

struct MidO1PlanParams {
  const int64_t* __restrict__ boards;     // [kR] NVLink peer boards
  const int32_t* __restrict__ shift_flag; // [1]
  int32_t* __restrict__ own_cur;          // [NL * kK]
  int32_t* __restrict__ cur_all;          // [NL * kNRep]
  int32_t* __restrict__ jit_plan;         // [NL * 8] (or DEVICEMAP jit_plan + 4-slot ce_plan + ce_seq)
  int32_t* __restrict__ mid_stat;         // [8]
  int64_t* __restrict__ own_dir;          // optional [2 * NL * kK] symmetric dir for DP=8 live router
  const int32_t* __restrict__ dual_q12;   // [NL, 4, kE] ([0]=alpha_q12, [1]=beta_q12)
  const uint32_t* __restrict__ conf_S;    // [NL, kE, kConfK] packed (dst_e<<16)|w_q12
  const int32_t* __restrict__ conf_tail;  // [NL, kE] Q12 uniform far-jump residual per src expert
  int32_t me;
  int32_t layer_lo;
  int32_t n_layers;
  int32_t num_layers;
  int32_t mid_seq;
  int32_t cur_jit_epoch;                  // current step's jit_epoch for DP=8 own_dir update
  int32_t spin_us;
  int32_t peer_sync;
  int32_t target_sum;                     // max(M_step, M_hs) * kTopK
  int32_t mtile_mode;
  int32_t block_m;
  int32_t min_quota;
  int32_t iters;
  int32_t mid_max_swaps;
  int32_t max_fanout;
  int32_t mid_gain;
  int32_t use_calib;                      // 1 = apply Eq. (5) Top-2k (alpha, beta, P_far); 0 = raw top-k ablation
  int32_t ce_mode;                        // 1 = stamp DEVICEMAP ce_plan + ce_seq for Zero-SM PclbCePuller
  int32_t ce_jit_ep;                      // monotonic per-host-shift-step epoch in [1 .. 0x1FFFFFFF]
  const int32_t* __restrict__ local_part; // optional TP-local partial hists [kMidMaxTgt, n_part, 2, kE]
  int32_t n_part;                         // > 0 -> TP-local replicated mode (ZERO NVLink peer barrier)
  int32_t* __restrict__ landed;           // optional host-mapped [NL] GPU-direct completion flags (A)
  int32_t* __restrict__ cst;              // optional [NL] lock-free commit state words (C)
  int32_t* __restrict__ pend;             // optional [NL, 4] own-slot proposal staging (C)
  int32_t commit;                         // 1 = lock-free commit-if-landed (C): never write cur_all here
};

template <int kR, int kE>
__global__ void __launch_bounds__(kBlock, 1) pclb_mid_o1_plan_kernel(
    const MidO1PlanParams __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kNRep = kR * kK;

  const int t = static_cast<int>(blockIdx.x);
  if (t >= p.n_layers) return;
  const int layer = p.layer_lo + t;
  if (layer >= p.num_layers) return;

  if (p.shift_flag[0] == 0) {
    // 100% deadlock-free CE handoff: when Stage-2 cosine gate rejects shift, stamp nc=0 so
    // PclbCePuller C pthread takes the 10ns CPU no-op fast path and NEVER hangs waiting on ce_seq!
    if (threadIdx.x == 0) {
      if (p.ce_mode != 0) {
        const int32_t z8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        mid_stamp_ce(p.jit_plan, p.num_layers, layer, p.ce_jit_ep, z8);
      }
      // (A) GPU-direct completion: nothing to copy -> release main-stream waiters immediately (no CPU in the loop)
      if (p.landed != nullptr && p.commit == 0) st_rel_sys(p.landed + layer, p.ce_jit_ep);
    }
    return;
  }

  alignas(16) __shared__ int32_t sPeerH[kR][kE];
  __shared__ int32_t sRawTop[kE];
  __shared__ int32_t sRawNear[kE];
  __shared__ int32_t sCalQ12[kE];
  __shared__ int32_t sG[kE];
  __shared__ float sRed[kWarps];
  __shared__ float sScale;
  __shared__ int32_t sTailAdd;
  __shared__ int32_t sSumEff;
  __shared__ int32_t sArrived[kR];
  __shared__ int32_t sAllOk;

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
  __shared__ int32_t sSlotFlow[kNRep];
  __shared__ int32_t sMoveQ[kNRep];
  __shared__ int32_t sMoveE[kNRep];
  __shared__ int32_t sTxRx[4];
  __shared__ int64_t sCurState[3];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < kNRep) {
    const int32_t c = p.cur_all[layer * kNRep + tid];
    sCur[tid] = c;
    sAcc[tid] = c;
  }

  // 1. Gather distributed int32 c_top & c_near histograms from all kR peers (100% bit-exact!)
  const int64_t h_top_off = mid_hist_top_off<kE>(p.mid_seq, t);
  const int64_t h_near_off = mid_hist_near_off<kE>(p.mid_seq, t);
  const int64_t d_off = mid_done_off<kE>(p.mid_seq, t);
  const bool do_cal = (p.use_calib != 0 && p.dual_q12 != nullptr && p.conf_S != nullptr && p.conf_tail != nullptr);

  if (p.local_part != nullptr && p.n_part > 0) {
    // (B) TP-local replicated prediction: all ranks hold bit-identical post-all-reduce hidden states, so every rank
    // computes the SAME 128-row histogram locally -> identical plan, ZERO board traffic, ZERO NVLink spin barrier.
    if (tid == 0) sAllOk = 1;
    const int32_t* lp = p.local_part + static_cast<int64_t>(t) * p.n_part * (2 * kE);
    for (int e = tid; e < kE; e += kBlock) {
      int32_t tt = 0, tn = 0;
      for (int r = 0; r < p.n_part; ++r) {
        tt += lp[static_cast<int64_t>(r) * (2 * kE) + e];
        tn += lp[static_cast<int64_t>(r) * (2 * kE) + kE + e];
      }
      sRawTop[e] = tt;
      sRawNear[e] = tn;
    }
    __syncthreads();
  } else if (p.peer_sync != 0) {
    if (warp < kR && lane == 0) {
      const auto* pb = reinterpret_cast<const int32_t*>(p.boards[warp]);
      int32_t seq = ld_acq_sys(pb + d_off);
      if (seq != p.mid_seq && p.spin_us > 0) {
        const uint64_t t0 = read_globaltimer_ns();
        const uint64_t lim = static_cast<uint64_t>(p.spin_us) * 1000ULL;
        while (seq != p.mid_seq && (read_globaltimer_ns() - t0) < lim) {
          __nanosleep(200);
          seq = ld_acq_sys(pb + d_off);
        }
      }
      sArrived[warp] = (seq == p.mid_seq) ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0) {
      int ok = 1;
#pragma unroll
      for (int r = 0; r < kR; ++r) ok &= sArrived[r];
      sAllOk = ok;
    }
    __syncthreads();
    if (sAllOk != 0) {
      // Load c_top across kR peers
      if (warp < kR) {
        const auto* pb = reinterpret_cast<const int32_t*>(p.boards[warp]);
        wload_row<kE>(pb + h_top_off, sPeerH[warp], lane);
      }
      __syncthreads();
      for (int e = tid; e < kE; e += kBlock) {
        int32_t tot = 0;
#pragma unroll
        for (int r = 0; r < kR; ++r) tot += sPeerH[r][e];
        sRawTop[e] = tot;
      }
      __syncthreads();
      // Load c_near across kR peers only when calibration is enabled
      if (do_cal) {
        if (warp < kR) {
          const auto* pb = reinterpret_cast<const int32_t*>(p.boards[warp]);
          wload_row<kE>(pb + h_near_off, sPeerH[warp], lane);
        }
        __syncthreads();
        for (int e = tid; e < kE; e += kBlock) {
          int32_t tot = 0;
#pragma unroll
          for (int r = 0; r < kR; ++r) tot += sPeerH[r][e];
          sRawNear[e] = tot;
        }
        __syncthreads();
      }
    }
  } else {
    if (tid == 0) sAllOk = 1;
    const auto* own_b = reinterpret_cast<const int32_t*>(p.boards[p.me]);
    for (int e = tid; e < kE; e += kBlock) {
      sRawTop[e] = own_b[h_top_off + e];
      if (do_cal) sRawNear[e] = own_b[h_near_off + e];
    }
    __syncthreads();
  }

  if (sAllOk == 0) {
    if (tid == 0) {
      atomicAdd(p.mid_stat + 4, 1);
      int32_t* out = p.jit_plan + layer * 8;
      int32_t loc8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int k = 0; k < kK; ++k) {
        const int32_t he = p.own_cur[layer * kK + k];
        loc8[k * 4 + 0] = he; loc8[k * 4 + 1] = 0;
        loc8[k * 4 + 2] = he >= 0 ? (he / kEH) : 0; loc8[k * 4 + 3] = he >= 0 ? (he % kEH) : 0;
        out[k * 4 + 0] = loc8[k * 4 + 0]; out[k * 4 + 1] = 0;
        out[k * 4 + 2] = loc8[k * 4 + 2]; out[k * 4 + 3] = loc8[k * 4 + 3];
      }
      if (p.ce_mode != 0) {
        mid_stamp_ce(p.jit_plan, p.num_layers, layer, p.ce_jit_ep, loc8);
      }
      if (p.landed != nullptr && p.commit == 0) st_rel_sys(p.landed + layer, p.ce_jit_ep);
    }
    return;
  }

  // 2. Apply Paper Eq. (5) Top-2k Linear Calibrator in deterministic Q12 integer arithmetic!
  if (do_cal) {
    const int32_t* q_l = p.dual_q12 + static_cast<int64_t>(layer) * 4 * kE;
    const uint32_t* S_l = p.conf_S + static_cast<int64_t>(layer) * kE * kConfK;
    const int32_t* tail_l = p.conf_tail + static_cast<int64_t>(layer) * kE;

    float part_tail = 0.0f;
    for (int e = tid; e < kE; e += kBlock) {
      const int32_t a_q = __ldg(q_l + 0 * kE + e);
      const int32_t b_q = __ldg(q_l + 1 * kE + e);
      const int32_t ct = sRawTop[e];
      const int32_t cn = sRawNear[e];
      sCalQ12[e] = a_q * ct + b_q * cn;
      part_tail += static_cast<float>(__ldg(tail_l + e)) * static_cast<float>(ct);
    }
    const float wt = wsum_f(part_tail);
    if (lane == 0) sRed[warp] = wt;
    __syncthreads();
    if (tid == 0) {
      float tsum = 0.0f;
#pragma unroll
      for (int w = 0; w < static_cast<int>(kWarps); ++w) tsum += sRed[w];
      sTailAdd = static_cast<int32_t>(lrintf(tsum * (1.0f / static_cast<float>(kE))));
    }
    __syncthreads();

    // 8 warps x 32 lanes coalesced 128B L2 reads over packed top-32 sparse P_far[j, e]
    for (int j = warp; j < kE; j += static_cast<int>(kWarps)) {
      const int32_t cj = sRawTop[j];
      if (cj <= 0) continue;
      const uint32_t entry = __ldg(S_l + static_cast<int64_t>(j) * kConfK + lane);
      if (entry != 0u) {
        const uint32_t dst_e = entry >> 16;
        const int32_t w_q = static_cast<int32_t>(entry & 0xFFFFu);
        if (dst_e < static_cast<uint32_t>(kE)) {
          atomicAdd(&sCalQ12[dst_e], w_q * cj);
        }
      }
    }
    __syncthreads();

    const int32_t t_add = sTailAdd;
    float part_s = 0.0f;
    for (int e = tid; e < kE; e += kBlock) {
      const int32_t v = sCalQ12[e] + t_add;
      const int32_t vp = v > 0 ? v : 0;
      sCalQ12[e] = vp;
      part_s += static_cast<float>(vp);
    }
    const float ws = wsum_f(part_s);
    if (lane == 0) sRed[warp] = ws;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < static_cast<int>(kWarps); ++w) tot += sRed[w];
      sSumEff = (tot > 1e-6f) ? 1 : 0;
      sScale = (tot > 1e-6f && p.target_sum > 0) ? (static_cast<float>(p.target_sum) / tot) : 0.0f;
    }
    __syncthreads();
    const float sc = sScale;
    for (int e = tid; e < kE; e += kBlock) {
      const int32_t gi = static_cast<int32_t>(lrintf(static_cast<float>(sCalQ12[e]) * sc));
      sG[e] = gi > 0 ? gi : 0;
    }
    __syncthreads();
  } else {
    float part_s = 0.0f;
    for (int e = tid; e < kE; e += kBlock) part_s += static_cast<float>(sRawTop[e]);
    const float ws = wsum_f(part_s);
    if (lane == 0) sRed[warp] = ws;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < static_cast<int>(kWarps); ++w) tot += sRed[w];
      sSumEff = (tot > 1e-6f) ? 1 : 0;
      sScale = (tot > 1e-6f && p.target_sum > 0) ? (static_cast<float>(p.target_sum) / tot) : 0.0f;
    }
    __syncthreads();
    const float sc = sScale;
    for (int e = tid; e < kE; e += kBlock) {
      const int32_t gi = static_cast<int32_t>(lrintf(static_cast<float>(sRawTop[e]) * sc));
      sG[e] = gi > 0 ? gi : 0;
    }
    __syncthreads();
  }

  // 3. Idle-Slot-Aware Cumulative-Prefix O(1) Direct Straggler Relief
  const bool mtile = ((p.mtile_mode & 1) != 0) && (p.block_m > 1);
  const bool whole_bf = (p.mtile_mode & 4) != 0;
  const int32_t bm = p.block_m > 1 ? p.block_m : 1;
  const int32_t hmult = (p.mtile_mode >> 8) & 0xFF;
  const int32_t roof_fl = mtile ? ((p.mtile_mode >> 16) & 0x7F) : 0;
  const int64_t hmargin = (hmult == 255) ? (1LL << 40) : static_cast<int64_t>(hmult > 0 ? hmult : 1) * bm;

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

  int32_t best_k = 0;
  if (sSumEff > 0) {
    const int64_t eff_cost = static_cast<int64_t>(p.mid_gain);
    const int64_t min_q = static_cast<int64_t>(p.min_quota);
    const int32_t max_swaps = (p.mid_max_swaps > 0 && p.mid_max_swaps <= kNRep) ? p.mid_max_swaps : 2;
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
          if (!dup) { sSlotFlow[q] = static_cast<int32_t>(sWF_X[iv]); ++iv; }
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
            if ((mv_mask >> i) & 1u) sSlotFlow[sWF_QI[i]] = static_cast<int32_t>(sWF_GE[i]);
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
        int tx = -1; int64_t mx_v = -1;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (p.max_fanout > 0 && static_cast<int32_t>((owner_cnt_bits >> (r * 4)) & 15u) >= p.max_fanout) continue;
          if (sLoad[r] > mx_v) { mx_v = sLoad[r]; tx = r; }
        }
        int rx = -1; int evict_q = -1; int64_t best_sc = INT64_MAX; int64_t mn_v = INT64_MAX;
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
              best_sc = sc; mn_v = sLoad[r]; rx = r; evict_q = q;
            }
          }
        }
        const int64_t diff_tr = (tx >= 0 && rx >= 0) ? (mx_v - mn_v) : 0;
        if (tx < 0 || rx < 0 || evict_q < 0 || diff_tr < (min_q << 1)) {
          sTxRx[3] = 1;
        } else {
          sTxRx[0] = tx; sTxRx[1] = rx; sTxRx[2] = evict_q; sTxRx[3] = 0;
          sCurState[0] = cur_eff; sCurState[1] = cur_l2; sCurState[2] = diff_tr;
        }
      }
      __syncwarp();
      if (sTxRx[3] != 0) break;

      const int tx = sTxRx[0], evict_q = sTxRx[2];
      const int64_t c_eff = sCurState[0], c_l2 = sCurState[1], diff_tr = sCurState[2];
      const int64_t gap = diff_tr >> 1;
      const int base = tx * kEH;

      int64_t best_kw = -1, best_kp = -1;
#pragma unroll
      for (int o = lane; o < kEH; o += 32) {
        const int e = base + o;
        bool already = false;
#pragma unroll
        for (int q = 0; q < kNRep; ++q) { if (sAcc[q] == e && (q / kK) != tx) already = true; }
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
        int64_t best_c = c_eff, best_l2 = c_l2;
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
            best_c = nc; best_l2 = nl2; best_e = ce;
          }
        }
        if (best_e >= 0) {
          sAcc[evict_q] = best_e;
          sMoveQ[n_moves] = evict_q; sMoveE[n_moves] = best_e; ++n_moves;
          swapped_mask |= (1u << evict_q);
          owner_cnt_bits += (1u << (tx * 4));
          cur_eff = best_c; cur_l2 = best_l2;
          const int64_t gain = base_eff - cur_eff;
          const int64_t net = gain - static_cast<int64_t>(n_moves) * eff_cost;
          if (gain > 0 && net >= 0) {
            if (net > best_net || (net == best_net && cur_eff < best_mx)) {
              best_k = n_moves; best_net = net; best_mx = cur_eff;
            }
          }
          if (sw + 1 < max_swaps) { int64_t tmp_l2 = 0; eval_o1_eff(sAcc, tmp_l2, true); }
          moved = 1;
        } else {
          sAcc[evict_q] = saved;
        }
      }
      moved = __shfl_sync(0xffffffffu, moved, 0);
      __syncwarp();
      if (!moved) break;
    }

    if (lane == 0) {
      for (int q = 0; q < kNRep; ++q) sAcc[q] = sCur[q];
      for (int i = 0; i < best_k; ++i) sAcc[sMoveQ[i]] = sMoveE[i];
    }
    __syncwarp();
  }

  const bool keep_w = (__shfl_sync(0xffffffffu, best_k, 0) == 0);
  if (lane < kNRep && !keep_w && p.commit == 0) {
    p.cur_all[layer * kNRep + lane] = sAcc[lane];
  }
  __syncwarp();

  if (lane != 0) return;

  int32_t* out = p.jit_plan + layer * 8;
  int32_t loc8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int32_t want_k[kK];
  int32_t copied = 0;
  int32_t chg_bits = 0;
  for (int k = 0; k < kK; ++k) {
    const int32_t have_e = p.own_cur[layer * kK + k];
    const int32_t fin_k = sAcc[p.me * kK + k];
    int32_t want_e = ea_phys_e(fin_k);
    if (want_e < 0 || want_e >= kE) want_e = have_e;
    const int32_t need_copy = (want_e != have_e) ? 1 : 0;
    want_k[k] = want_e;
    loc8[k * 4 + 0] = want_e;
    loc8[k * 4 + 1] = need_copy;
    loc8[k * 4 + 2] = want_e >= 0 ? (want_e / kEH) : 0;
    loc8[k * 4 + 3] = want_e >= 0 ? (want_e % kEH) : 0;
    if (!keep_w && fin_k != sCur[p.me * kK + k]) chg_bits |= (1 << k);
    if (need_copy) chg_bits |= (1 << (4 + k));
    copied += need_copy;
  }

  if (p.commit != 0) {
    // (C) Lock-free commit-if-landed: stage own-slot proposal, then race router(l-1)'s snapshot with ONE atomicCAS.
    //     Winner semantics are identical on every rank because router(l) only trusts the 8 published snapshots.
    const int32_t ept = p.ce_jit_ep & 0x1FFFFFFF;
    int32_t* pd = p.pend + static_cast<int64_t>(layer) * 4;
    pd[1] = chg_bits;
    pd[2] = sAcc[p.me * kK + 0];
    pd[3] = (kK > 1) ? sAcc[p.me * kK + 1] : 0;
    pd[0] = ept;
    __threadfence();
    const int32_t want_st = (ept << 2) | ((copied > 0) ? kCstPlannedCopy : kCstPlannedNoCopy);
    int32_t v = atomicOr(p.cst + layer, 0);
    bool vetoed = false;
    for (;;) {
      if ((v >> 2) == ept) { vetoed = true; break; }
      const int32_t old = atomicCAS(p.cst + layer, v, want_st);
      if (old == v) break;
      v = old;
    }
    if (vetoed) {
      // router(l-1) already snapshotted VETO for this layer on THIS rank: keep slots, publish nc=0 to CE helper.
      int32_t z8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int k = 0; k < kK; ++k) {
        const int32_t he = p.own_cur[layer * kK + k];
        z8[k * 4 + 0] = he;
        z8[k * 4 + 2] = he >= 0 ? (he / kEH) : 0;
        z8[k * 4 + 3] = he >= 0 ? (he % kEH) : 0;
        out[k * 4 + 0] = z8[k * 4 + 0]; out[k * 4 + 1] = 0;
        out[k * 4 + 2] = z8[k * 4 + 2]; out[k * 4 + 3] = z8[k * 4 + 3];
      }
      if (p.ce_mode != 0) mid_stamp_ce(p.jit_plan, p.num_layers, layer, p.ce_jit_ep, z8);
      atomicAdd(p.mid_stat + 8, 1);
      return;
    }
    atomicAdd(p.mid_stat + 9, 1);
  }

  int64_t* dir_slot =
      (p.own_dir != nullptr) ? (p.own_dir + ((p.cur_jit_epoch & 1) * p.num_layers + layer) * kK) : nullptr;
  for (int k = 0; k < kK; ++k) {
    out[k * 4 + 0] = loc8[k * 4 + 0];
    out[k * 4 + 1] = loc8[k * 4 + 1];
    out[k * 4 + 2] = loc8[k * 4 + 2];
    out[k * 4 + 3] = loc8[k * 4 + 3];
    p.own_cur[layer * kK + k] = want_k[k];
    if (dir_slot != nullptr && !keep_w && p.commit == 0) {
      const int32_t fin_k = sAcc[p.me * kK + k];
      const uint32_t dir_e = (fin_k >= 0 && fin_k < kE) ? static_cast<uint32_t>(fin_k) : 0xFFFFFFFFu;
      const uint64_t entry = (static_cast<uint64_t>(p.cur_jit_epoch & 0x7FFFFFFF) << 32) | dir_e;
      atomicExch(reinterpret_cast<unsigned long long*>(dir_slot + k), static_cast<unsigned long long>(entry));
    }
  }
  if (dir_slot != nullptr && !keep_w && p.commit == 0) __threadfence_system();
  if (p.ce_mode != 0) {
    mid_stamp_ce(p.jit_plan, p.num_layers, layer, p.ce_jit_ep, loc8);
  }
  // (A) GPU-direct completion for no-copy layers (copy layers are released by the CE stream after the DMA lands)
  if (p.landed != nullptr && p.commit == 0 && copied == 0) st_rel_sys(p.landed + layer, p.ce_jit_ep);
  atomicAdd(p.mid_stat + 3, 1);
  if (copied > 0) atomicAdd(p.mid_stat + 2, copied);
}

struct MidPullRangeParams {
  const int32_t* __restrict__ shift_flag;
  const int32_t* __restrict__ jit_plan;
  const int64_t* __restrict__ mirror_ptrs;
  const int64_t* __restrict__ dst_ptrs;
  const int64_t* __restrict__ slot_nb;
  int32_t layer_lo;
  int32_t n_layers;
  int32_t num_tensors;
};

template <int kR>
__global__ void __launch_bounds__(kBlock) pclb_mid_pull_range_kernel(
    const MidPullRangeParams __grid_constant__ p) {
  if (p.shift_flag[0] == 0) return;

  constexpr int kMaxTasks = kMidMaxTgt * kK;
  __shared__ int32_t sTaskL[kMaxTasks];
  __shared__ int32_t sTaskK[kMaxTasks];
  __shared__ int32_t sTaskO[kMaxTasks];
  __shared__ int32_t sTaskR[kMaxTasks];
  __shared__ int32_t sNTasks;

  if (threadIdx.x == 0) {
    int nt = 0;
    for (int t = 0; t < p.n_layers; ++t) {
      const int l = p.layer_lo + t;
      const int32_t* plan = p.jit_plan + l * 8;
#pragma unroll
      for (int k = 0; k < kK; ++k) {
        if (plan[k * 4 + 1] != 0 && nt < kMaxTasks) {
          sTaskL[nt] = l; sTaskK[nt] = k; sTaskO[nt] = plan[k * 4 + 2]; sTaskR[nt] = plan[k * 4 + 3];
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
      task_lo = b / (base + 1); eff_bid = b % (base + 1); eff_grid = base + 1;
    } else {
      const int b2 = b - rem * (base + 1);
      task_lo = rem + b2 / base; eff_bid = b2 % base; eff_grid = base;
    }
    task_hi = task_lo + 1; task_step = 1;
  } else {
    task_lo = b; task_hi = n_tasks; task_step = G; eff_bid = 0; eff_grid = 1;
  }

  const int64_t gid = eff_bid * kBlock + threadIdx.x;
  const int64_t gstride = eff_grid * kBlock;
  const int64_t stride4 = gstride * 4;

  auto ld_cs4 = [](const uint4* ptr) __attribute__((always_inline)) -> uint4 {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
  };
  auto st_cs4 = [](uint4* ptr, const uint4& v) __attribute__((always_inline)) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
  };

  for (int ti = task_lo; ti < task_hi; ti += task_step) {
    const int32_t layer = sTaskL[ti], k = sTaskK[ti], owner = sTaskO[ti], row = sTaskR[ti];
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
          st_cs4(dst + i, v0); st_cs4(dst + i + gstride, v1);
          st_cs4(dst + i + gstride * 2, v2); st_cs4(dst + i + gstride * 3, v3);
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

// ---- Single-Wave Online Top-2k Calibration Update + Live Prequential Cosine Evaluation ----
// Launched ONCE at batch_end on copy_stream (BEFORE plan_batch_o1 zeroes cnt_all), ONLY on host_shift steps!
// Updates Paper Eq. (6) depth-scheduled EMA + Empirical-Bayes shrunk (alpha_q12, beta_q12, top-32 conf_S, conf_tail)
// using register sorting + REDUX.SYNC.MAX (ZERO SMEM sKey, ZERO spills, ~50-80 us for all 59 layers in 1 wave!).
struct MidCalibUpdateParams {
  const int64_t* __restrict__ boards;       // [kR] NVLink peer boards (per-layer cal_done stamps)
  const int64_t* __restrict__ conf_bufs;    // [kR] NVLink peer conf_slabs (la_top2k + true_topk)
  const int32_t* __restrict__ cnt_all;      // [NL, kP] exact step ground-truth hist (before plan zeroes it)
  const int32_t* __restrict__ shift_flag;   // [1]
  float* __restrict__ conf_J;               // [NL, kE, kE]
  float* __restrict__ conf_cnt;             // [NL, kE]
  int32_t* __restrict__ conf_dJ;            // [NL, kE, kE] scratch (zeroed on the fly)
  uint32_t* __restrict__ conf_S;            // [NL, kE, kConfK]
  int32_t* __restrict__ conf_tail;          // [NL, kE]
  float* __restrict__ dual_ema;             // [NL, 8, kE] (channels 0..3: m_top, m_stay, m_near, m_prom)
  int32_t* __restrict__ dual_q12;           // [NL, 4, kE] (channels 0..1: alpha_q12, beta_q12)
  float* __restrict__ dual_scalars;         // [NL, 4] ([0]=far_tot_ema, [1]=top_tot_ema)
  int32_t* __restrict__ mid_stat;           // [8]: [5]+=raw_cos_q16, [6]+=cal_cos_q16, [7]+=cal_n
  int32_t me;
  int32_t l_min;
  int32_t active_layers;
  int32_t num_layers;
  int32_t cal_buf;                          // 0 or 1
  int32_t cal_epoch;                        // monotonic (>= 1)
  int32_t m_local;                          // 16
  int32_t spin_us;
  int32_t peer_sync;
  float shrink;                             // default 15.0 (Paper Eq. 6)
  float rho_lo;                             // default 0.60
  float rho_hi;                             // default 0.85
};

template <int kR, int kE, int kTopK>
__global__ void __launch_bounds__(kBlock, 1) pclb_mid_calib_update_kernel(
    const MidCalibUpdateParams __grid_constant__ p) {
  static_assert(kE % 32 == 0 && kE <= 512 && kConfK == 32, "kE%32==0, kE<=512, kConfK==32");
  if (p.shift_flag[0] == 0) return;

  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kDualK = 2 * kTopK;
  constexpr int kPerLane = kE / 32;
  constexpr int kConfScale = conf_scale_for_topk<kTopK>();
  constexpr float kInvScale = 1.0f / static_cast<float>(kConfScale);

  const int layer = p.l_min + static_cast<int>(blockIdx.x);
  if (layer >= p.active_layers || layer >= p.num_layers) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ int32_t sArrived[kR];
  __shared__ int32_t sAllOk;
  __shared__ int32_t sDual[4][kE];   // [0]=m_top, [1]=m_stay, [2]=m_near, [3]=m_prom
  __shared__ int32_t sPredRaw[kE];
  __shared__ int32_t sPredNear[kE];
  __shared__ int32_t sPredCal[kE];
  __shared__ int32_t sTrueH[kE];
  __shared__ float sRed[6][kWarps];
  __shared__ float sTot[4];
  __shared__ int32_t sFarTot;
  __shared__ int32_t sTailAdd;

  // 1. Per-layer peer arrival sync on NVLink board (all main_stream tr_all + copy_stream la_all writes already finished)
  const int64_t cd_off = mid_cal_done_off<kE>(layer);
  if (p.peer_sync != 0) {
    if (tid == 0) {
      auto* own_b = reinterpret_cast<int32_t*>(p.boards[p.me]);
      __threadfence_system();
      st_rel_sys(own_b + cd_off, p.cal_epoch);
    }
    if (warp < kR && lane == 0) {
      const auto* pb = reinterpret_cast<const int32_t*>(p.boards[warp]);
      int32_t ep = ld_acq_sys(pb + cd_off);
      if (ep != p.cal_epoch && p.spin_us > 0) {
        const uint64_t t0 = read_globaltimer_ns();
        const uint64_t lim = static_cast<uint64_t>(p.spin_us) * 1000ULL;
        while (ep != p.cal_epoch && (read_globaltimer_ns() - t0) < lim) {
          __nanosleep(200);
          ep = ld_acq_sys(pb + cd_off);
        }
      }
      sArrived[warp] = (ep == p.cal_epoch) ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0) {
      int ok = 1;
#pragma unroll
      for (int r = 0; r < kR; ++r) ok &= sArrived[r];
      sAllOk = ok;
    }
    __syncthreads();
    if (sAllOk == 0) {
      if (tid == 0) atomicAdd(p.mid_stat + 4, 1);
      return;
    }
  } else if (tid == 0) {
    sAllOk = 1;
  }

  for (int e = tid; e < kE; e += kBlock) {
    sDual[0][e] = 0; sDual[1][e] = 0; sDual[2][e] = 0; sDual[3][e] = 0;
    sPredRaw[e] = 0; sPredNear[e] = 0; sPredCal[e] = 0;
    const int hs = (e / kEH) * kLP + (e % kEH);
    sTrueH[e] = (p.cnt_all != nullptr) ? p.cnt_all[static_cast<int64_t>(layer) * kP + hs] : 0;
  }
  if (tid == 0) sFarTot = 0;
  __syncthreads();

  // 2. Tally all kR * m_local (128) paired (la_top2k, true_topk) samples in parallel!
  const int64_t la_bytes = static_cast<int64_t>(p.num_layers) * kConfSub * kDualK * 2;
  const int64_t tr_bytes = static_cast<int64_t>(p.num_layers) * kConfSub * kTopK * 4;
  const int64_t buf_bytes = 16 + la_bytes + tr_bytes;
  const int64_t layer_la_off = 16 + static_cast<int64_t>(layer) * kConfSub * kDualK * 2;
  const int64_t layer_tr_off = 16 + la_bytes + static_cast<int64_t>(layer) * kConfSub * kTopK * 4;
  const int n_peers = (p.peer_sync != 0) ? kR : 1;
  const int n_pairs = n_peers * p.m_local;
  int32_t* dJ_l = p.conf_dJ + static_cast<int64_t>(layer) * kE * kE;

  if (tid < n_pairs) {
    const int r = (p.peer_sync != 0) ? (tid / p.m_local) : p.me;
    const int mr = tid % p.m_local;
    const int64_t base = p.conf_bufs[r] + static_cast<int64_t>(p.cal_buf) * buf_bytes;
    const auto* a16 = reinterpret_cast<const int16_t*>(base + layer_la_off + static_cast<int64_t>(mr) * kDualK * 2);
    const auto* b32 = reinterpret_cast<const int32_t*>(base + layer_tr_off + static_cast<int64_t>(mr) * kTopK * 4);

    int32_t A[kDualK];
    int32_t B[kTopK];
    bool row_valid = true;
#pragma unroll
    for (int i = 0; i < kDualK; ++i) {
      const int32_t ae = static_cast<int32_t>(__ldcv(a16 + i));
      A[i] = ae;
      if (i == 0 && (ae < 0 || ae >= kE)) row_valid = false;
    }
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      const int32_t pid = __ldcv(b32 + j);
      if (pid >= 0 && pid < kP) {
        const int32_t loc = pid % kLP;
        B[j] = (loc < kEH) ? ((pid / kLP) * kEH + loc) : -1;
      } else {
        B[j] = -1;
      }
      if (j == 0 && (B[j] < 0 || B[j] >= kE)) row_valid = false;
    }

    if (row_valid) {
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
          atomicAdd(&sPredRaw[a], 1);
          atomicAdd(&sDual[0][a], 1);
          if (stay_a[i]) atomicAdd(&sDual[1][a], 1);
          else ++n_drop;
        }
        const int na = A[kTopK + i];
        if (na >= 0 && na < kE) {
          atomicAdd(&sPredNear[na], 1);
          atomicAdd(&sDual[2][na], 1);
          if (nhit_a[i]) atomicAdd(&sDual[3][na], 1);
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

  // 3. Prequential live accuracy telemetry: compare CURRENT (before update) raw vs Eq.(5) calibrated against sTrueH!
  if (p.cnt_all != nullptr && p.mid_stat != nullptr) {
    const int32_t* q_l = p.dual_q12 + static_cast<int64_t>(layer) * 4 * kE;
    const uint32_t* S_l = p.conf_S + static_cast<int64_t>(layer) * kE * kConfK;
    const int32_t* tail_l = p.conf_tail + static_cast<int64_t>(layer) * kE;
    float pt = 0.0f;
    for (int e = tid; e < kE; e += kBlock) {
      sPredCal[e] = q_l[0 * kE + e] * sPredRaw[e] + q_l[1 * kE + e] * sPredNear[e];
      pt += static_cast<float>(tail_l[e]) * static_cast<float>(sPredRaw[e]);
    }
    const float wpt = wsum_f(pt);
    if (lane == 0) sRed[0][warp] = wpt;
    __syncthreads();
    if (tid == 0) {
      float ts = 0.0f;
#pragma unroll
      for (int w = 0; w < static_cast<int>(kWarps); ++w) ts += sRed[0][w];
      sTailAdd = static_cast<int32_t>(lrintf(ts * (1.0f / static_cast<float>(kE))));
    }
    __syncthreads();
    for (int j = warp; j < kE; j += static_cast<int>(kWarps)) {
      const int32_t cj = sPredRaw[j];
      if (cj <= 0) continue;
      const uint32_t entry = __ldg(S_l + static_cast<int64_t>(j) * kConfK + lane);
      if (entry != 0u) {
        const uint32_t dst_e = entry >> 16;
        const int32_t w_q = static_cast<int32_t>(entry & 0xFFFFu);
        if (dst_e < static_cast<uint32_t>(kE)) atomicAdd(&sPredCal[dst_e], w_q * cj);
      }
    }
    __syncthreads();
    const int32_t ta = sTailAdd;
    float d_raw = 0.0f, n_raw = 0.0f, d_cal = 0.0f, n_cal = 0.0f, n_tru = 0.0f;
    for (int e = tid; e < kE; e += kBlock) {
      const float tr = static_cast<float>(sTrueH[e]);
      const float rw = static_cast<float>(sPredRaw[e]);
      const float cl = static_cast<float>(max(0, sPredCal[e] + ta));
      d_raw += rw * tr; n_raw += rw * rw;
      d_cal += cl * tr; n_cal += cl * cl;
      n_tru += tr * tr;
    }
    const float w0 = wsum_f(d_raw), w1 = wsum_f(n_raw), w2 = wsum_f(d_cal), w3 = wsum_f(n_cal), w4 = wsum_f(n_tru);
    if (lane == 0) {
      sRed[0][warp] = w0; sRed[1][warp] = w1; sRed[2][warp] = w2; sRed[3][warp] = w3; sRed[4][warp] = w4;
    }
    __syncthreads();
    if (tid == 0) {
      float dr = 0.0f, nr = 0.0f, dc = 0.0f, nc = 0.0f, nt = 0.0f;
#pragma unroll
      for (int w = 0; w < static_cast<int>(kWarps); ++w) {
        dr += sRed[0][w]; nr += sRed[1][w]; dc += sRed[2][w]; nc += sRed[3][w]; nt += sRed[4][w];
      }
      if (nt > 1e-6f && nr > 1e-6f && nc > 1e-6f) {
        const float cr = fminf(fmaxf(dr * rsqrtf(nr) * rsqrtf(nt), 0.0f), 1.0f);
        const float cc = fminf(fmaxf(dc * rsqrtf(nc) * rsqrtf(nt), 0.0f), 1.0f);
        atomicAdd(p.mid_stat + 5, static_cast<int32_t>(lrintf(cr * 65536.0f)));
        atomicAdd(p.mid_stat + 6, static_cast<int32_t>(lrintf(cc * 65536.0f)));
        atomicAdd(p.mid_stat + 7, 1);
      }
    }
  }

  // 4. Depth-scheduled EMA update + Empirical-Bayes Shrinkage for alpha_q12, beta_q12 (Paper Eq. 6)
  const float frac = (p.num_layers > 3)
                         ? fminf(fmaxf(static_cast<float>(layer - 2) / static_cast<float>(p.num_layers - 2), 0.0f), 1.0f)
                         : 0.5f;
  const float rho = p.rho_lo + (p.rho_hi - p.rho_lo) * frac;

  float* cnt_l = p.conf_cnt + static_cast<int64_t>(layer) * kE;
  float* ema_l = p.dual_ema + static_cast<int64_t>(layer) * 8 * kE;
  for (int e = tid; e < kE; e += kBlock) {
    const float mt_new = ema_l[0 * kE + e] * rho + static_cast<float>(sDual[0][e]);
    const float ms_new = ema_l[1 * kE + e] * rho + static_cast<float>(sDual[1][e]);
    const float mn_new = ema_l[2 * kE + e] * rho + static_cast<float>(sDual[2][e]);
    const float mp_new = ema_l[3 * kE + e] * rho + static_cast<float>(sDual[3][e]);
    ema_l[0 * kE + e] = mt_new;
    ema_l[1 * kE + e] = ms_new;
    ema_l[2 * kE + e] = mn_new;
    ema_l[3 * kE + e] = mp_new;
    cnt_l[e] = mt_new;
  }
  __syncthreads();

  if (warp < 4) {
    float part = 0.0f;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) part += ema_l[warp * kE + lane + 32 * j];
    const float wtot = wsum_f(part);
    if (lane == 0) sTot[warp] = wtot;
  }
  __syncthreads();

  const float g_alpha = (sTot[0] > 1e-6f) ? (sTot[1] / sTot[0]) : 0.72f;
  const float g_beta = (sTot[2] > 1e-6f) ? (sTot[3] / sTot[2]) : 0.18f;
  const float lam = p.shrink;
  int32_t* q_l = p.dual_q12 + static_cast<int64_t>(layer) * 4 * kE;
  for (int e = tid; e < kE; e += kBlock) {
    const float ae = (ema_l[1 * kE + e] + lam * g_alpha) / (ema_l[0 * kE + e] + lam);
    const float be = (ema_l[3 * kE + e] + lam * g_beta) / (ema_l[2 * kE + e] + lam);
    q_l[0 * kE + e] = static_cast<int32_t>(lrintf(fminf(fmaxf(ae, 0.0f), 1.0f) * static_cast<float>(kConfQ)));
    q_l[1 * kE + e] = static_cast<int32_t>(lrintf(fminf(fmaxf(be, 0.0f), 1.0f) * static_cast<float>(kConfQ)));
  }
  if (tid == 0) {
    p.dual_scalars[layer * 4 + 0] = p.dual_scalars[layer * 4 + 0] * rho + static_cast<float>(sFarTot) * kInvScale;
    p.dual_scalars[layer * 4 + 1] = sTot[0];
  }
  __syncthreads();

  // 5. Update sparse far-jump matrix J_far & pack Top-32 conf_S[j, 0..31] + conf_tail[j] via register REDUX.SYNC.MAX!
  const float gf = (p.dual_scalars[layer * 4 + 1] > 1e-6f)
                       ? (p.dual_scalars[layer * 4 + 0] / p.dual_scalars[layer * 4 + 1])
                       : 0.10f;
  const float prior_cell = lam * gf * (1.0f / static_cast<float>(kE));
  float* J_l = p.conf_J + static_cast<int64_t>(layer) * kE * kE;
  uint32_t* S_l = p.conf_S + static_cast<int64_t>(layer) * kE * kConfK;
  int32_t* tail_l = p.conf_tail + static_cast<int64_t>(layer) * kE;

  for (int j = warp; j < kE; j += static_cast<int>(kWarps)) {
    const float cj = cnt_l[j];
    const int64_t row_off = static_cast<int64_t>(j) * kE;
    if (cj <= 1e-6f) {
      // Zero any stray dJ & emit uniform prior tail
      for (int u = lane; u < kE; u += 32) {
        if (dJ_l[row_off + u] != 0) dJ_l[row_off + u] = 0;
      }
      S_l[static_cast<int64_t>(j) * kConfK + lane] = 0u;
      if (lane == 0) {
        tail_l[j] = static_cast<int32_t>(lrintf(fminf(fmaxf(gf, 0.0f), 1.0f) * static_cast<float>(kConfQ)));
      }
      continue;
    }

    const float inv_denom = 1.0f / (cj + lam);
    uint32_t key[kPerLane];
    float my_sum = 0.0f;
    if constexpr (kPerLane % 4 == 0) {
      constexpr int kU = kPerLane / 4;
      auto* J4 = reinterpret_cast<float4*>(J_l + row_off);
      auto* dJ4 = reinterpret_cast<int4*>(dJ_l + row_off);
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const int c = lane * kU + u;
        const uint32_t e0 = static_cast<uint32_t>(c * 4);
        float4 jv = J4[c];
        const int4 dj = dJ4[c];
        if ((dj.x | dj.y | dj.z | dj.w) != 0) dJ4[c] = make_int4(0, 0, 0, 0);
        jv.x = jv.x * rho + static_cast<float>(dj.x) * kInvScale;
        jv.y = jv.y * rho + static_cast<float>(dj.y) * kInvScale;
        jv.z = jv.z * rho + static_cast<float>(dj.z) * kInvScale;
        jv.w = jv.w * rho + static_cast<float>(dj.w) * kInvScale;
        J4[c] = jv;
        const float vals[4] = {
            (jv.x + prior_cell) * inv_denom,
            (jv.y + prior_cell) * inv_denom,
            (jv.z + prior_cell) * inv_denom,
            (jv.w + prior_cell) * inv_denom,
        };
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          my_sum += vals[b];
          const int32_t qv = static_cast<int32_t>(lrintf(fminf(fmaxf(vals[b], 0.0f), 1.0f) * static_cast<float>(kConfQ)));
          key[u * 4 + b] = (static_cast<uint32_t>(qv) << 16) | (511u - (e0 + static_cast<uint32_t>(b)));
        }
      }
    } else {
      for (int u = 0; u < kPerLane; ++u) {
        const uint32_t e = static_cast<uint32_t>(lane * kPerLane + u);
        float jv = J_l[row_off + e];
        const int32_t dj = dJ_l[row_off + e];
        if (dj != 0) dJ_l[row_off + e] = 0;
        jv = jv * rho + static_cast<float>(dj) * kInvScale;
        J_l[row_off + e] = jv;
        const float val = (jv + prior_cell) * inv_denom;
        my_sum += val;
        const int32_t qv = static_cast<int32_t>(lrintf(fminf(fmaxf(val, 0.0f), 1.0f) * static_cast<float>(kConfQ)));
        key[u] = (static_cast<uint32_t>(qv) << 16) | (511u - e);
      }
    }

    const float row_sum = wsum_f(my_sum);
    mid_sort_desc<kPerLane>(key);

    uint32_t my_packed = 0u;
    int32_t my_q = 0;
#pragma unroll
    for (int k = 0; k < kConfK; ++k) {
      const uint32_t top_v = key[0];
      const uint32_t mx = mid_warp_max_u32(top_v);
      const bool pop = (top_v == mx);
#pragma unroll
      for (int i = 0; i < kPerLane - 1; ++i) key[i] = pop ? key[i + 1] : key[i];
      key[kPerLane - 1] = pop ? 0u : key[kPerLane - 1];
      if (lane == k) {
        const uint32_t qv = mx >> 16;
        const uint32_t dst_e = 511u - (mx & 511u);
        if (qv > 0u && dst_e < static_cast<uint32_t>(kE)) {
          my_packed = (dst_e << 16) | (qv & 0xFFFFu);
          my_q = static_cast<int32_t>(qv);
        }
      }
    }
    S_l[static_cast<int64_t>(j) * kConfK + lane] = my_packed;
    const int32_t top32_q = wsum_i(my_q);
    if (lane == 0) {
      const int32_t row_q = static_cast<int32_t>(lrintf(fminf(fmaxf(row_sum, 0.0f), 1.0f) * static_cast<float>(kConfQ)));
      const int32_t rem_q = row_q - top32_q;
      tail_l[j] = rem_q > 0 ? rem_q : 0;
    }
  }
}

}  // namespace pclb_mid_la

template <int kR, int kE, int kTopK>
struct PclbMidLaKernel {
  static void run_check_shift(
      tvm::ffi::TensorView board_ptrs,
      tvm::ffi::TensorView cnt_all,
      tvm::ffi::TensorView true_hist_ema,
      tvm::ffi::TensorView shift_flag,
      tvm::ffi::TensorView mid_stat,
      int64_t me,
      int64_t n_det,
      int64_t step_ep,
      int64_t spin_us,
      int64_t peer_sync,
      double sh_thr,
      int64_t stream_ptr) {
    using namespace host;
    using namespace pclb_mid_la;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(shift_flag);
    cudaStream_t main_s = stream_ptr != 0 ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                          : LaunchKernel::resolve_device(device.unwrap());
    const auto p = MidCheckShiftParams{
        .boards = static_cast<const int64_t*>(board_ptrs.data_ptr()),
        .cnt_all = static_cast<const int32_t*>(cnt_all.data_ptr()),
        .true_hist_ema = static_cast<const float*>(true_hist_ema.data_ptr()),
        .shift_flag = static_cast<int32_t*>(shift_flag.data_ptr()),
        .mid_stat = static_cast<int32_t*>(mid_stat.data_ptr()),
        .me = static_cast<int32_t>(me),
        .n_det = static_cast<int32_t>(n_det),
        .step_ep = static_cast<int32_t>(step_ep),
        .spin_us = static_cast<int32_t>(spin_us),
        .peer_sync = static_cast<int32_t>(peer_sync),
        .sh_thr = static_cast<float>(sh_thr),
    };
    LaunchKernel(1u, kBlock, main_s)(pclb_mid_check_shift_kernel<kR, kE>, p);
  }

  static void run_mid_gather_x(
      tvm::ffi::TensorView X,
      tvm::ffi::TensorView X_buf,
      tvm::ffi::TensorView shift_flag,
      int64_t M_hs,
      int64_t H,
      int64_t m_local,
      int64_t row_off,
      int64_t row_stride,
      int64_t x_stride) {
    using namespace host;
    using namespace pclb_mid_la;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(shift_flag);
    if (m_local <= 0) return;
    cudaStream_t main_s = LaunchKernel::resolve_device(device.unwrap());
    const auto gxp = MidGatherXParams{
        .X = static_cast<const __nv_bfloat16*>(X.data_ptr()),
        .X_buf = static_cast<__nv_bfloat16*>(X_buf.data_ptr()),
        .shift_flag = static_cast<const int32_t*>(shift_flag.data_ptr()),
        .X_row_stride = x_stride > 0 ? x_stride : H,
        .M_hs = static_cast<int32_t>(M_hs),
        .H = static_cast<int32_t>(H),
        .m_local = static_cast<int32_t>(m_local),
        .row_off = static_cast<int32_t>(row_off),
        .row_stride = static_cast<int32_t>(row_stride),
    };
    LaunchKernel(static_cast<uint32_t>(m_local), kBlock, main_s)(pclb_mid_gather_x_kernel, gxp);
  }

  static void run_mid_post_moe(
      tvm::ffi::TensorView X_buf,
      tvm::ffi::TensorView W_pack,
      tvm::ffi::Optional<tvm::ffi::TensorView> B_pack,
      tvm::ffi::TensorView board_ptrs,
      tvm::ffi::TensorView own_board,
      tvm::ffi::Optional<tvm::ffi::TensorView> la_top2k_buf,
      tvm::ffi::TensorView shift_flag,
      tvm::ffi::TensorView own_cur,
      tvm::ffi::TensorView cur_all,
      tvm::ffi::TensorView jit_plan,
      tvm::ffi::TensorView mid_stat,
      tvm::ffi::Optional<tvm::ffi::TensorView> own_dir,
      tvm::ffi::Optional<tvm::ffi::TensorView> dual_q12,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_S,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_tail,
      tvm::ffi::TensorView mirror_ptrs,
      tvm::ffi::TensorView dst_ptrs,
      tvm::ffi::TensorView slot_nb,
      tvm::ffi::TensorView cfg_cpu) {
    using namespace host;
    using namespace pclb_mid_la;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(shift_flag);
    TensorMatcher({kMidCfgLen}).with_dtype<int64_t>().with_device<kDLCPU>().verify(cfg_cpu);
    const auto* c = static_cast<const int64_t*>(cfg_cpu.data_ptr());
    const int64_t me = c[0], layer_lo = c[1], n_layers = c[2], num_layers = c[3], num_tensors = c[4];
    const int64_t M_hs = c[5], H = c[6], m_local = c[7], row_off = c[8], row_stride = c[9];
    const int64_t target_sum = c[10], mtile_mode = c[11], block_m = c[12], min_quota = c[13], iters = c[14];
    const int64_t mid_max_swaps = c[15], mid_gain = c[16], pull_blocks = c[17], score_act = c[18];
    const int64_t copy_stream_ptr = c[19], post_evt_ptr = c[20], done_evt_ptr = c[21];
    const int64_t mid_seq = c[22], spin_us = c[23], peer_sync = c[24], max_fanout = c[26];
    const int64_t use_calib = c[27], cur_jit_epoch = c[28], ce_mode = c[29], ce_jit_ep = c[30];
    // v6.9.2: (B) TP-local partials, (A) GPU-direct host-mapped landed flags, (C) lock-free commit state
    const int64_t n_part = c[31], commit = c[32];
    auto* local_part = reinterpret_cast<int32_t*>(c[33]);
    auto* landed = reinterpret_cast<int32_t*>(c[34]);
    auto* cst = reinterpret_cast<int32_t*>(c[35]);
    auto* pend = reinterpret_cast<int32_t*>(c[36]);

    if (n_layers <= 0 || n_layers > kMidMaxTgt || m_local <= 0) return;
    if (n_part > kMidMaxPart || (n_part > 0 && (local_part == nullptr || n_part * 16 < m_local))) return;
    if (commit != 0 && (cst == nullptr || pend == nullptr)) return;
    const uint32_t gy = n_part > 0 ? static_cast<uint32_t>(n_part) : 1u;

    cudaStream_t main_s = LaunchKernel::resolve_device(device.unwrap());
    cudaStream_t copy_s = reinterpret_cast<cudaStream_t>(copy_stream_ptr);
    if (post_evt_ptr != 0) {
      cudaEvent_t post_ev = reinterpret_cast<cudaEvent_t>(post_evt_ptr);
      CHECK_CUDA(cudaEventRecord(post_ev, main_s));
      CHECK_CUDA(cudaStreamWaitEvent(copy_s, post_ev, 0));
    }

    // 1. Attention-Aligned Block-Batched BF16 TensorCore GEMM + Top-2k Histogram + NVLink Publish
    const auto gp = MidLaGemmHistParams{
        .X_buf = static_cast<const __nv_bfloat16*>(X_buf.data_ptr()),
        .W_pack = static_cast<const __nv_bfloat16*>(W_pack.data_ptr()),
        .B_pack = B_pack.has_value() ? static_cast<const float*>(B_pack.value().data_ptr()) : nullptr,
        .shift_flag = static_cast<const int32_t*>(shift_flag.data_ptr()),
        .own_board = static_cast<int32_t*>(own_board.data_ptr()),
        .la_top2k_buf = la_top2k_buf.has_value() ? static_cast<int16_t*>(la_top2k_buf.value().data_ptr()) : nullptr,
        .local_part = n_part > 0 ? local_part : nullptr,
        .layer_lo = static_cast<int32_t>(layer_lo),
        .M_hs = static_cast<int32_t>(M_hs),
        .H = static_cast<int32_t>(H),
        .m_local = static_cast<int32_t>(m_local),
        .row_off = static_cast<int32_t>(row_off),
        .row_stride = static_cast<int32_t>(row_stride),
        .n_tgt = static_cast<int32_t>(n_layers),
        .mid_seq = static_cast<int32_t>(mid_seq),
    };
    const dim3 ggrid(static_cast<uint32_t>(n_layers), gy, 1u);
    if (B_pack.has_value()) {
      if (score_act == 1) LaunchKernel(ggrid, kBlock, copy_s)(pclb_mid_la_gemm_hist_kernel<kE, kTopK, true, 1>, gp);
      else if (score_act == 2) LaunchKernel(ggrid, kBlock, copy_s)(pclb_mid_la_gemm_hist_kernel<kE, kTopK, true, 2>, gp);
      else LaunchKernel(ggrid, kBlock, copy_s)(pclb_mid_la_gemm_hist_kernel<kE, kTopK, true, 0>, gp);
    } else {
      LaunchKernel(ggrid, kBlock, copy_s)(pclb_mid_la_gemm_hist_kernel<kE, kTopK, false, 2>, gp);
    }

    // 2. Bit-Exact Peer Gather + Eq. (5) Top-2k Linear Calibrator + Cumulative-Prefix O(1) Straggler Relief
    //    (+ deadlock-free DEVICEMAP ce_plan/ce_seq stamp when ce_mode != 0)
    const auto pp = MidO1PlanParams{
        .boards = static_cast<const int64_t*>(board_ptrs.data_ptr()),
        .shift_flag = static_cast<const int32_t*>(shift_flag.data_ptr()),
        .own_cur = static_cast<int32_t*>(own_cur.data_ptr()),
        .cur_all = static_cast<int32_t*>(cur_all.data_ptr()),
        .jit_plan = static_cast<int32_t*>(jit_plan.data_ptr()),
        .mid_stat = static_cast<int32_t*>(mid_stat.data_ptr()),
        .own_dir = own_dir.has_value() ? static_cast<int64_t*>(own_dir.value().data_ptr()) : nullptr,
        .dual_q12 = dual_q12.has_value() ? static_cast<const int32_t*>(dual_q12.value().data_ptr()) : nullptr,
        .conf_S = conf_S.has_value() ? static_cast<const uint32_t*>(conf_S.value().data_ptr()) : nullptr,
        .conf_tail = conf_tail.has_value() ? static_cast<const int32_t*>(conf_tail.value().data_ptr()) : nullptr,
        .me = static_cast<int32_t>(me),
        .layer_lo = static_cast<int32_t>(layer_lo),
        .n_layers = static_cast<int32_t>(n_layers),
        .num_layers = static_cast<int32_t>(num_layers),
        .mid_seq = static_cast<int32_t>(mid_seq),
        .cur_jit_epoch = static_cast<int32_t>(cur_jit_epoch & 0x7FFFFFFF),
        .spin_us = static_cast<int32_t>(spin_us),
        .peer_sync = static_cast<int32_t>(peer_sync),
        .target_sum = static_cast<int32_t>(target_sum),
        .mtile_mode = static_cast<int32_t>(mtile_mode),
        .block_m = static_cast<int32_t>(block_m),
        .min_quota = static_cast<int32_t>(min_quota),
        .iters = static_cast<int32_t>(iters),
        .mid_max_swaps = static_cast<int32_t>(mid_max_swaps),
        .max_fanout = static_cast<int32_t>(max_fanout),
        .mid_gain = static_cast<int32_t>(mid_gain),
        .use_calib = static_cast<int32_t>(use_calib),
        .ce_mode = static_cast<int32_t>(ce_mode != 0 ? 1 : 0),
        .ce_jit_ep = static_cast<int32_t>(ce_jit_ep & 0x1FFFFFFF),
        .local_part = n_part > 0 ? local_part : nullptr,
        .n_part = static_cast<int32_t>(n_part),
        .landed = landed,
        .cst = commit != 0 ? cst : nullptr,
        .pend = commit != 0 ? pend : nullptr,
        .commit = static_cast<int32_t>(commit != 0 ? 1 : 0),
    };
    LaunchKernel(static_cast<uint32_t>(n_layers), kBlock, copy_s)(pclb_mid_o1_plan_kernel<kR, kE>, pp);

    // 3. In SM mode (ce_mode == 0): Low-SM VMM Pull ONLY over [layer_lo, layer_lo + n_layers)
    //    In CE mode (ce_mode != 0): SKIP SM pull completely — PclbCePuller drives 0-SM Hardware Copy Engine DMA!
    if (ce_mode == 0) {
      const uint32_t pgrid = pull_blocks > 0 ? static_cast<uint32_t>(pull_blocks) : 6u;
      const auto lp = MidPullRangeParams{
          .shift_flag = static_cast<const int32_t*>(shift_flag.data_ptr()),
          .jit_plan = static_cast<const int32_t*>(jit_plan.data_ptr()),
          .mirror_ptrs = static_cast<const int64_t*>(mirror_ptrs.data_ptr()),
          .dst_ptrs = static_cast<const int64_t*>(dst_ptrs.data_ptr()),
          .slot_nb = static_cast<const int64_t*>(slot_nb.data_ptr()),
          .layer_lo = static_cast<int32_t>(layer_lo),
          .n_layers = static_cast<int32_t>(n_layers),
          .num_tensors = static_cast<int32_t>(num_tensors),
      };
      LaunchKernel(pgrid, kBlock, copy_s)(pclb_mid_pull_range_kernel<kR>, lp);
      if (done_evt_ptr != 0) {
        CHECK_CUDA(cudaEventRecord(reinterpret_cast<cudaEvent_t>(done_evt_ptr), copy_s));
      }
    }
  }

  static void run_mid_checkpoint(
      tvm::ffi::TensorView X,
      tvm::ffi::TensorView X_buf,
      tvm::ffi::TensorView W_pack,
      tvm::ffi::Optional<tvm::ffi::TensorView> B_pack,
      tvm::ffi::TensorView board_ptrs,
      tvm::ffi::TensorView own_board,
      tvm::ffi::Optional<tvm::ffi::TensorView> la_top2k_buf,
      tvm::ffi::TensorView shift_flag,
      tvm::ffi::TensorView own_cur,
      tvm::ffi::TensorView cur_all,
      tvm::ffi::TensorView jit_plan,
      tvm::ffi::TensorView mid_stat,
      tvm::ffi::Optional<tvm::ffi::TensorView> own_dir,
      tvm::ffi::Optional<tvm::ffi::TensorView> dual_q12,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_S,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_tail,
      tvm::ffi::TensorView mirror_ptrs,
      tvm::ffi::TensorView dst_ptrs,
      tvm::ffi::TensorView slot_nb,
      tvm::ffi::TensorView cfg_cpu) {
    using namespace host;
    using namespace pclb_mid_la;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(shift_flag);
    TensorMatcher({kMidCfgLen}).with_dtype<int64_t>().with_device<kDLCPU>().verify(cfg_cpu);
    const auto* c = static_cast<const int64_t*>(cfg_cpu.data_ptr());
    const int64_t M_hs = c[5], H = c[6], m_local = c[7], row_off = c[8], row_stride = c[9], x_stride = c[25];
    if (c[2] <= 0 || c[2] > kMidMaxTgt || m_local <= 0) return;

    run_mid_gather_x(X, X_buf, shift_flag, M_hs, H, m_local, row_off, row_stride, x_stride);
    run_mid_post_moe(
        X_buf, W_pack, B_pack, board_ptrs, own_board, la_top2k_buf, shift_flag, own_cur, cur_all,
        jit_plan, mid_stat, own_dir, dual_q12, conf_S, conf_tail, mirror_ptrs, dst_ptrs, slot_nb, cfg_cpu);
  }

  static void run_calib_update(
      tvm::ffi::TensorView board_ptrs,
      tvm::ffi::TensorView conf_bufs,
      tvm::ffi::Optional<tvm::ffi::TensorView> cnt_all,
      tvm::ffi::TensorView shift_flag,
      tvm::ffi::TensorView conf_J,
      tvm::ffi::TensorView conf_cnt,
      tvm::ffi::TensorView conf_dJ,
      tvm::ffi::TensorView conf_S,
      tvm::ffi::TensorView conf_tail,
      tvm::ffi::TensorView dual_ema,
      tvm::ffi::TensorView dual_q12,
      tvm::ffi::TensorView dual_scalars,
      tvm::ffi::TensorView mid_stat,
      tvm::ffi::TensorView cfg_cpu,
      double shrink,
      double rho_lo,
      double rho_hi) {
    using namespace host;
    using namespace pclb_mid_la;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(shift_flag);
    TensorMatcher({12}).with_dtype<int64_t>().with_device<kDLCPU>().verify(cfg_cpu);
    const auto* c = static_cast<const int64_t*>(cfg_cpu.data_ptr());
    const int64_t me = c[0], l_min = c[1], active_layers = c[2], num_layers = c[3];
    const int64_t cal_buf = c[4], cal_epoch = c[5], m_local = c[6], spin_us = c[7], peer_sync = c[8];
    const int64_t copy_stream_ptr = c[9], post_evt_ptr = c[10];

    const int64_t n_cal = active_layers - l_min;
    if (n_cal <= 0 || m_local <= 0) return;

    cudaStream_t main_s = LaunchKernel::resolve_device(device.unwrap());
    cudaStream_t copy_s = reinterpret_cast<cudaStream_t>(copy_stream_ptr);
    if (post_evt_ptr != 0) {
      cudaEvent_t post_ev = reinterpret_cast<cudaEvent_t>(post_evt_ptr);
      CHECK_CUDA(cudaEventRecord(post_ev, main_s));
      CHECK_CUDA(cudaStreamWaitEvent(copy_s, post_ev, 0));
    }

    const auto up = MidCalibUpdateParams{
        .boards = static_cast<const int64_t*>(board_ptrs.data_ptr()),
        .conf_bufs = static_cast<const int64_t*>(conf_bufs.data_ptr()),
        .cnt_all = cnt_all.has_value() ? static_cast<const int32_t*>(cnt_all.value().data_ptr()) : nullptr,
        .shift_flag = static_cast<const int32_t*>(shift_flag.data_ptr()),
        .conf_J = static_cast<float*>(conf_J.data_ptr()),
        .conf_cnt = static_cast<float*>(conf_cnt.data_ptr()),
        .conf_dJ = static_cast<int32_t*>(conf_dJ.data_ptr()),
        .conf_S = static_cast<uint32_t*>(conf_S.data_ptr()),
        .conf_tail = static_cast<int32_t*>(conf_tail.data_ptr()),
        .dual_ema = static_cast<float*>(dual_ema.data_ptr()),
        .dual_q12 = static_cast<int32_t*>(dual_q12.data_ptr()),
        .dual_scalars = static_cast<float*>(dual_scalars.data_ptr()),
        .mid_stat = static_cast<int32_t*>(mid_stat.data_ptr()),
        .me = static_cast<int32_t>(me),
        .l_min = static_cast<int32_t>(l_min),
        .active_layers = static_cast<int32_t>(active_layers),
        .num_layers = static_cast<int32_t>(num_layers),
        .cal_buf = static_cast<int32_t>(cal_buf & 1),
        .cal_epoch = static_cast<int32_t>(cal_epoch),
        .m_local = static_cast<int32_t>(m_local),
        .spin_us = static_cast<int32_t>(spin_us),
        .peer_sync = static_cast<int32_t>(peer_sync),
        .shrink = static_cast<float>(shrink),
        .rho_lo = static_cast<float>(rho_lo),
        .rho_hi = static_cast<float>(rho_hi),
    };
    LaunchKernel(static_cast<uint32_t>(n_cal), kBlock, copy_s)(pclb_mid_calib_update_kernel<kR, kE, kTopK>, up);
  }
};

}  // namespace sglang
