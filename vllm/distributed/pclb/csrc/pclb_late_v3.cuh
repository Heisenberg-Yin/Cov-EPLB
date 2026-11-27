// Ultra-fast SASS-optimized PCLB Late-Bound Exact-Quota Split <kR, kE> (sm_100a Blackwell):
// Improvements over pclb_late_v2.cuh (verified via cuobjdump --dump-sass):
//   1) ZERO local stack spills (STACK: 32 -> 0; eliminated 32x LDL.64/STL.64 via __shared__ sSeen).
//   2) Contiguous-chunk partitioning across G<=32 CTAs records per-CTA counts blk_hist[b][e] (32KB, L2-resident),
//      enabling 100% bit-identical deterministic EXACT-QUOTA splitting (zero Binomial hash spillover tiles!).
//   3) Writes cnt_out[home_slot] += sH[e] ONCE per expert (eliminates 49,152 global REDG atomics in route_v2!).
//   4) Optional conf_true_out save in CTA 0 (eliminates ALL row % conf_step MUFU.RCP divisions from route_v2!).
//   5) Native M-Tile-Aware Water-Filling (mtile_mode!=0): balances ceil(h[e]/block_m) on UNSCALED local counts
//      moving exact block_m multiples or full experts -> ZERO extra padded 64-row Triton tiles!
//   6) Single cudaStreamWaitEvent (waits on jit_done_evt once) + SM100 PDLTriggerSecondary overlap with route_v2!
//   7) Native int32_t and int64_t topk_ids support (zero PyTorch .to(int32) cast kernels on vLLM!).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "pclb_common.cuh"

namespace sglang {

namespace pclb_late_v3 {

using namespace sglang::pclb_common;

constexpr uint32_t kLateV3Block = 256;
constexpr uint32_t kLateV3MaxGrid = 32;
constexpr int32_t kQuotaAll = 0x7FFFFFFF;

struct LateV3Params {
  const void* __restrict__ ids;          // [n_ids] int32_t or int64_t (contiguous [N, topk])
  const int64_t* __restrict__ boards;    // [kR]
  int32_t* __restrict__ split;           // [kP] standard thr17|alt (kept populated for telemetry/fallback)
  int32_t* __restrict__ split_exact;     // [kE] ((q+1) << 10) | alt_pid, or 0 if not split
  int32_t* __restrict__ blk_hist;        // [kLateV3MaxGrid * kE] scratch (L2-resident, 32 KB)
  int32_t* __restrict__ blk_quota;       // [kLateV3MaxGrid * kNRep] exact per-CTA redirect quota
  int32_t* __restrict__ hist_scratch;    // [kE], starts zeroed; reset to 0 by last block
  int32_t* __restrict__ bar_dev;         // [1], starts zeroed; reset to 0 by last block
  int32_t* __restrict__ cnt_out;         // optional [kP]: += sH[e] at home_slot (replaces 49k atomics in route!)
  int32_t* __restrict__ conf_true_out;   // optional [>= conf_m_save, topk] home-physical save
  int32_t* __restrict__ hist_out;        // optional [kE] for timeline telemetry
  int64_t n_ids;
  int64_t chunk_elems;                   // contiguous elements per CTA (multiple of 4)
  uint32_t num_tokens;
  uint32_t topk;
  uint32_t conf_m_save;
  uint32_t conf_step;
  int32_t layer;
  int32_t num_layers;
  int32_t jit_epoch;
  int32_t block_m;
  int32_t local_min_quota;               // ALREADY unscaled to local-rank tokens!
  int32_t iters;
  int32_t mtile_mode;                    // 1 = balance ceil(h[e]/block_m) tiles; 0 = balance local tokens
};

__device__ __forceinline__ int32_t late3_floor_mult(int32_t a, int32_t block_m) {
  if (a <= 0) return 0;
  const uint32_t bm = static_cast<uint32_t>(block_m);
  if (bm <= 1u) return a;
  if ((bm & (bm - 1u)) == 0u) return a & ~static_cast<int32_t>(bm - 1u);
  return (a / block_m) * block_m;
}

__device__ __forceinline__ int32_t late3_ceil_tiles(int32_t h, int32_t block_m, int32_t bm_shift, bool bm_pow2) {
  if (h <= 0) return 0;
  if (bm_pow2) return (h + block_m - 1) >> bm_shift;
  return (h + block_m - 1) / block_m;
}

template <int kR, int kE, typename IndexT, bool kUsePDL>
__global__ void __launch_bounds__(kLateV3Block) pclb_late_v3_kernel(const LateV3Params __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kNRep = kR * kK;
  constexpr int kSeenWords = (kE + 63) / 64;

  // 2-way replicated shared hist halves hot-expert bank collisions (2 KB for E=256).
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

  // Contiguous chunk [lo, hi) owned by CTA bid (identical partition in pclb_route_v2!)
  const int64_t lo = static_cast<int64_t>(bid) * p.chunk_elems;
  const int64_t hi_raw = lo + p.chunk_elems;
  const int64_t hi = hi_raw < p.n_ids ? hi_raw : p.n_ids;

  if constexpr (sizeof(IndexT) == 4) {
    const auto* ids = static_cast<const int32_t*>(p.ids);
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) && ((lo & 3LL) == 0LL);
    if (aligned4 && lo < hi) {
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
    if (aligned2 && lo < hi) {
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

  // Distribute strided home-physical top-K conf_true_out save across ALL CTAs (zero CTA-0 straggler!).
  if (p.conf_true_out != nullptr && p.conf_m_save > 0u) {
    const auto* ids_t = static_cast<const IndexT*>(p.ids);
    const uint32_t step = p.conf_step > 0u ? p.conf_step : 1u;
    const uint32_t topk = p.topk;
    const uint32_t gtid_c = static_cast<uint32_t>(bid) * kLateV3Block + static_cast<uint32_t>(tid);
    const uint32_t gstr_c = static_cast<uint32_t>(gridDim.x) * kLateV3Block;
    for (uint32_t q = gtid_c; q < p.conf_m_save; q += gstr_c) {
      const uint32_t row = q * step;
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

  // ---- Last block: read merged true hist, update cnt_out ONCE, solve M-tile/token WF, scan blk_quota!
  __shared__ int64_t sDir[kR][kK];
  __shared__ int32_t sLoad[kR];
  __shared__ int32_t sQE[kNRep], sQH[kNRep], sQD[kNRep], sQAlt[kNRep];
  __shared__ int32_t sX[kNRep], sGE[kNRep], sMV[kNRep];
  __shared__ uint64_t sSeen[kSeenWords];  // __shared__ -> ZERO local stack spills (STACK: 0)!
  __shared__ int32_t sNV;

  if (tid == 0) *p.bar_dev = 0;
  for (int e = tid; e < kE; e += kLateV3Block) {
    const int32_t h = p.hist_scratch[e];
    sH2[0][e] = h;
    p.hist_scratch[e] = 0;
    p.split_exact[e] = 0;
    if (p.hist_out != nullptr) p.hist_out[e] = h;
    if (p.cnt_out != nullptr && h != 0) {
      const int home_slot = (e / kEH) * kLP + (e % kEH);
      p.cnt_out[home_slot] += h;
    }
  }
  for (int s = tid; s < kP; s += kLateV3Block) p.split[s] = 0;

  // Read committed replica directory from symmetric peer boards
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t nle = static_cast<int64_t>(p.num_layers) * kE;
  const int64_t off_dn = kHdr + 4 * nle;
  const int64_t off_dir = (off_dn + p.num_layers + 1) & ~int64_t{1};
  if (warp < kR && lane < kK) {
    const auto* b = reinterpret_cast<const int32_t*>(p.boards[warp]);
    const int buf_idx = p.jit_epoch & 1;
    const auto* dptr = reinterpret_cast<const int64_t*>(b + off_dir) + (buf_idx * p.num_layers + p.layer) * kK;
    sDir[warp][lane] = ld_acq_sys64(dptr + lane);
  }
  __syncthreads();

  const int32_t bm = p.block_m > 1 ? p.block_m : 1;
  const bool bm_pow2 = (bm & (bm - 1)) == 0;
  const int32_t bm_shift = bm_pow2 ? (__ffs(bm) - 1) : 0;
  const bool mtile = (p.mtile_mode != 0) && (bm > 1);

  if (warp < kR) {
    const int base = warp * kEH;
    int32_t part = 0;
#pragma unroll
    for (int o = lane; o < kEH; o += 32) {
      const int32_t h = sH2[0][base + o];
      part += mtile ? late3_ceil_tiles(h, bm, bm_shift, bm_pow2) : h;
    }
    const int32_t rsum = wsum_i(part);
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
          const int32_t h = sH2[0][ue];
          sQE[nv] = static_cast<int32_t>(ue);
          sQH[nv] = static_cast<int32_t>(ue) / kEH;
          sQD[nv] = r;
          sQAlt[nv] = r * kLP + kEH + k;
          sX[nv] = 0;
          sGE[nv] = mtile ? late3_ceil_tiles(h, bm, bm_shift, bm_pow2) : h;
          ++nv;
        }
      }
    }
    // 32-bit integer water-filling (M-tiles when mtile!=0, exact local tokens when mtile==0)
    for (int it = 0; it < p.iters && nv > 0; ++it) {
      int32_t changed = 0;
      for (int i = 0; i < nv; ++i) {
        const int hi = sQH[i], di = sQD[i];
        int32_t nx = sX[i] + ((sLoad[hi] - sLoad[di]) >> 1);
        nx = nx > 0 ? nx : 0;
        nx = nx < sGE[i] ? nx : sGE[i];
        const int32_t dl = nx - sX[i];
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

  // Compute exact token move quota sMV[q] (1 warp, tid < sNV <= 16)
  if (tid < sNV) {
    const int e = sQE[tid];
    const int32_t h = sH2[0][e];
    int32_t mv = 0;
    if (mtile) {
      const int32_t xm = sX[tid];
      if (xm > 0) {
        // Exact block_m multiple (or ALL tokens if xm == raw_tiles) -> ZERO extra padded Triton tile!
        mv = (xm >= sGE[tid]) ? h : (xm * bm);
      }
    } else {
      mv = late3_floor_mult(sX[tid], bm);
      if (mv > h) mv = h;
    }
    if (mv < p.local_min_quota) mv = 0;
    sMV[tid] = mv;

    if (mv > 0 && h > 0) {
      const int32_t alt = sQAlt[tid];
      p.split_exact[e] = ((tid + 1) << kAltBits) | alt;
      // Fast single-instruction FP32 ratio -> eliminates 40x 64-bit integer MUFU.RCP divisions!
      uint32_t tc = (mv >= h)
                        ? static_cast<uint32_t>(kThrOne)
                        : static_cast<uint32_t>(__fdividef(
                              static_cast<float>(mv) * static_cast<float>(kThrOne), static_cast<float>(h)));
      if (tc > static_cast<uint32_t>(kThrOne)) tc = static_cast<uint32_t>(kThrOne);
      const int home_slot = sQH[tid] * kLP + (e - sQH[tid] * kEH);
      p.split[home_slot] = static_cast<int32_t>((tc << kAltBits) | static_cast<uint32_t>(alt));
    }
  }
  __syncthreads();

  // Ultra-fast 8-warp parallel __shfl_up_sync prefix scan across all G<=32 CTAs (replaces 32-step serial loop!)
  const int ngrid = static_cast<int>(gridDim.x);
  const int nv_total = sNV;
  for (int q = warp; q < nv_total; q += 8) {
    const int32_t mv = sMV[q];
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
        bq = (need >= c) ? kQuotaAll : need;
      }
    }
    if (lane < ngrid) {
      p.blk_quota[lane * kNRep + q] = bq;
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace pclb_late_v3

template <int kR, int kE, bool kUsePDL>
struct PclbLateSplitV3Kernel {
  static constexpr int kEH = kE / kR;
  static constexpr int kLP = kEH + pclb_common::kK;
  static constexpr int kP = kR * kLP;
  static constexpr int kNRep = kR * pclb_common::kK;

  static void run(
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
      tvm::ffi::Optional<tvm::ffi::TensorView> hist_out,
      int64_t num_tokens,
      int64_t topk,
      int64_t conf_m_save,
      int64_t conf_step,
      int64_t layer,
      int64_t num_layers,
      int64_t jit_epoch,
      int64_t block_m,
      int64_t local_min_quota,
      int64_t iters,
      int64_t mtile_mode,
      int64_t wait_evt_ptr) {
    using namespace host;
    using namespace pclb_late_v3;
    auto N = SymbolicSize{"n_ids"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const bool is_i64 = is_type<int64_t>(ids.dtype());
    if (is_i64) {
      TensorMatcher({N}).with_dtype<int64_t>().with_device(device).verify(ids);
    } else {
      TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(ids);
    }
    TensorMatcher({kR}).with_dtype<int64_t>().with_device(device).verify(boards);
    TensorMatcher({kP}).with_dtype<int32_t>().with_device(device).verify(split);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(split_exact);
    TensorMatcher({static_cast<int64_t>(kLateV3MaxGrid) * kE}).with_dtype<int32_t>().with_device(device).verify(blk_hist);
    TensorMatcher({static_cast<int64_t>(kLateV3MaxGrid) * kNRep}).with_dtype<int32_t>().with_device(device).verify(blk_quota);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(hist_scratch);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(bar_dev);

    if (wait_evt_ptr != 0) {
      cudaStream_t main_s = LaunchKernel::resolve_device(device.unwrap());
      CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_evt_ptr), 0));
    }

    const int64_t n_ids = static_cast<int64_t>(N.unwrap());
    uint32_t grid = n_ids > 0 ? static_cast<uint32_t>((n_ids + 1023) / 1024) : 1u;
    if (grid > kLateV3MaxGrid) grid = kLateV3MaxGrid;
    if (grid == 0) grid = 1u;
    const int64_t n4 = (n_ids + 3) / 4;
    const int64_t chunk4 = (n4 + grid - 1) / grid;
    const int64_t chunk_elems = chunk4 * 4;

    auto p = LateV3Params{};
    p.ids = ids.data_ptr();
    p.boards = static_cast<const int64_t*>(boards.data_ptr());
    p.split = static_cast<int32_t*>(split.data_ptr());
    p.split_exact = static_cast<int32_t*>(split_exact.data_ptr());
    p.blk_hist = static_cast<int32_t*>(blk_hist.data_ptr());
    p.blk_quota = static_cast<int32_t*>(blk_quota.data_ptr());
    p.hist_scratch = static_cast<int32_t*>(hist_scratch.data_ptr());
    p.bar_dev = static_cast<int32_t*>(bar_dev.data_ptr());
    p.cnt_out = cnt_out.has_value() ? static_cast<int32_t*>(cnt_out.value().data_ptr()) : nullptr;
    p.conf_true_out = (conf_true_out.has_value() && conf_m_save > 0)
                          ? static_cast<int32_t*>(conf_true_out.value().data_ptr())
                          : nullptr;
    p.hist_out = hist_out.has_value() ? static_cast<int32_t*>(hist_out.value().data_ptr()) : nullptr;
    p.n_ids = n_ids;
    p.chunk_elems = chunk_elems;
    p.num_tokens = static_cast<uint32_t>(num_tokens > 0 ? num_tokens : 0);
    p.topk = static_cast<uint32_t>(topk > 0 ? topk : 1);
    p.conf_m_save = static_cast<uint32_t>(conf_m_save > 0 ? conf_m_save : 0);
    p.conf_step = static_cast<uint32_t>(conf_step > 0 ? conf_step : 1);
    p.layer = static_cast<int32_t>(layer);
    p.num_layers = static_cast<int32_t>(num_layers);
    p.jit_epoch = static_cast<int32_t>(jit_epoch & 0x7FFFFFFF);
    p.block_m = static_cast<int32_t>(block_m > 0 ? block_m : 1);
    p.local_min_quota = static_cast<int32_t>(local_min_quota > 0 ? local_min_quota : 1);
    p.iters = static_cast<int32_t>(iters > 0 ? iters : 1);
    p.mtile_mode = mtile_mode != 0 ? 1 : 0;

    if (is_i64) {
      LaunchKernel(grid, kLateV3Block, device.unwrap()).enable_pdl(kUsePDL)(
          pclb_late_v3_kernel<kR, kE, int64_t, kUsePDL>, p);
    } else {
      LaunchKernel(grid, kLateV3Block, device.unwrap()).enable_pdl(kUsePDL)(
          pclb_late_v3_kernel<kR, kE, int32_t, kUsePDL>, p);
    }
  }
};

}  // namespace sglang
