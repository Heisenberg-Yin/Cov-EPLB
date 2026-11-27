// Ultra-fast multi-block PCLB Late-Bound True-Count Split <kR, kE> (~5-6 us on B200).
// Replaces BOTH `la_mod.run(solve)` (16 us) AND the 1-block `pclb_late` (32 us) -> ~6 us total!
//
// How it works:
//  1) C++ waits on `wait_plan_evt` (zero GPU spin if plan already done) on main_stream.
//  2) `G = 32` blocks x 256 threads count `ids[0..n_ids-1]` into shared hist (int4 vectorized reads),
//     then atomically merge into `hist_scratch[0..kE-1]`.
//  3) Last block reaching `bar_dev` reads the LIVE committed global directory `sDir[r][k]` directly
//     from `boards[0..kR-1]` (identical to `pclb_la.cuh` lines 357-361, 100% fallback-safe!), runs
//     deterministic water-filling on the TRUE counts `sH[0..kE-1]`, writes `split[0..kP-1]`, optionally
//     copies `sH` to `hist_out`, and resets `hist_scratch` + `bar_dev` to 0 for the next layer!
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "pclb_common.cuh"

namespace sglang {

namespace pclb_late_v2 {

using namespace sglang::pclb_common;

constexpr uint32_t kLateV2Block = 256;
constexpr uint32_t kLateV2MaxGrid = 32;

struct LateV2Params {
  const int32_t* __restrict__ ids;
  const int64_t* __restrict__ boards;
  int32_t* __restrict__ split;
  int32_t* __restrict__ hist_scratch;  // [kE], must start zeroed; reset to 0 by last block!
  int32_t* __restrict__ bar_dev;       // [1], must start zeroed; reset to 0 by last block!
  int32_t* __restrict__ hist_out;      // optional [kE] for timeline telemetry
  int64_t n_ids;
  int32_t layer;
  int32_t num_layers;
  int32_t jit_epoch;
  int32_t rep_scale;
  int32_t block_m;
  int32_t min_quota;
  int32_t iters;
};

__device__ __forceinline__ int64_t late2_floor_mult(int64_t a, int32_t block_m) {
  if (a <= 0) return 0;
  const uint32_t bm = static_cast<uint32_t>(block_m);
  if (bm <= 1u) return a;
  if ((bm & (bm - 1u)) == 0u) return a & ~static_cast<int64_t>(bm - 1u);
  return (a / block_m) * block_m;
}

template <int kR, int kE>
__global__ void __launch_bounds__(kLateV2Block) pclb_late_v2_kernel(const LateV2Params __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kNRep = kR * kK;
  constexpr int kSeenWords = (kE + 63) / 64;

  // 2-way replicated shared hist halves hot-expert atomic bank collisions while staying tiny (2 KB for E=256).
  __shared__ int32_t sH2[2][kE];
  __shared__ int32_t sLast;

  const int tid = static_cast<int>(threadIdx.x);
  const int bank = (tid >> 5) & 1;
  for (int e = tid; e < kE; e += kLateV2Block) {
    sH2[0][e] = 0;
    sH2[1][e] = 0;
  }
  __syncthreads();

  const int64_t gtid = static_cast<int64_t>(blockIdx.x) * kLateV2Block + tid;
  const int64_t gstride = static_cast<int64_t>(gridDim.x) * kLateV2Block;
  const bool aligned4 = (reinterpret_cast<uintptr_t>(p.ids) & 15u) == 0u;
  if (aligned4) {
    const int64_t n4 = p.n_ids >> 2;
    const int4* __restrict__ ids4 = reinterpret_cast<const int4*>(p.ids);
    for (int64_t i = gtid; i < n4; i += gstride) {
      const int4 v = __ldg(ids4 + i);
      if (static_cast<uint32_t>(v.x) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.x], 1);
      if (static_cast<uint32_t>(v.y) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.y], 1);
      if (static_cast<uint32_t>(v.z) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.z], 1);
      if (static_cast<uint32_t>(v.w) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][v.w], 1);
    }
    const int64_t tail0 = n4 << 2;
    for (int64_t i = tail0 + gtid; i < p.n_ids; i += gstride) {
      const int32_t e = __ldg(p.ids + i);
      if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][e], 1);
    }
  } else {
    for (int64_t i = gtid; i < p.n_ids; i += gstride) {
      const int32_t e = __ldg(p.ids + i);
      if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE)) atomicAdd(&sH2[bank][e], 1);
    }
  }
  __syncthreads();

  for (int e = tid; e < kE; e += kLateV2Block) {
    const int32_t v = sH2[0][e] + sH2[1][e];
    if (v != 0) atomicAdd(p.hist_scratch + e, v);
  }
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    sLast = (atomicAdd(p.bar_dev, 1) + 1 == static_cast<int32_t>(gridDim.x)) ? 1 : 0;
  }
  __syncthreads();
  if (!sLast) return;

  // ---- Last block: read merged true histogram, clear scratch & barrier, read live dir, solve water-filling!
  __shared__ int64_t sDir[kR][kK];
  __shared__ int64_t sLoad[kR];
  __shared__ int32_t sQE[kNRep], sQD[kNRep], sQAlt[kNRep];
  __shared__ int64_t sX[kNRep], sGE[kNRep];
  __shared__ int32_t sNV;

  if (tid == 0) *p.bar_dev = 0;
  for (int e = tid; e < kE; e += kLateV2Block) {
    const int32_t h = p.hist_scratch[e];
    sH2[0][e] = h;
    p.hist_scratch[e] = 0;
    if (p.hist_out != nullptr) p.hist_out[e] = h;
  }
  for (int s = tid; s < kP; s += kLateV2Block) p.split[s] = 0;

  // Read committed replica directory directly from symmetric peer boards (same offset as pclb_la.cuh)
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

  if (warp < kR) {
    const int base = warp * kEH;
    int32_t part = 0;
#pragma unroll
    for (int o = lane; o < kEH; o += 32) part += sH2[0][base + o];
    const int32_t rsum = wsum_i(part);
    if (lane == 0) sLoad[warp] = static_cast<int64_t>(rsum) * p.rep_scale;
  }
  __syncthreads();

  if (tid == 0) {
    uint64_t seen[kSeenWords];
#pragma unroll
    for (int w = 0; w < kSeenWords; ++w) seen[w] = 0ULL;
    const int32_t want_ep = p.jit_epoch & 0x7FFFFFFF;
    int nv = 0;
    for (int r = 0; r < kR; ++r) {
      for (int k = 0; k < kK; ++k) {
        const int64_t entry = sDir[r][k];
        const int32_t ep = static_cast<int32_t>((entry >> 32) & 0x7FFFFFFF);
        const uint32_t ue = static_cast<uint32_t>(entry & 0xFFFFFFFFu);
        bool ok = (ep == want_ep) && (ue < static_cast<uint32_t>(kE)) && (static_cast<int>(ue) / kEH != r);
        if (ok) {
          const int word = ue >> 6;
          const uint64_t bit = uint64_t{1} << (ue & 63u);
          if (seen[word] & bit) ok = false;
          else seen[word] |= bit;
        }
        if (ok) {
          sQE[nv] = static_cast<int32_t>(ue);
          sQD[nv] = r;
          sQAlt[nv] = r * kLP + kEH + k;
          sX[nv] = 0;
          sGE[nv] = static_cast<int64_t>(sH2[0][ue]) * p.rep_scale;
          ++nv;
        }
      }
    }
    for (int it = 0; it < p.iters && nv > 0; ++it) {
      int64_t changed = 0;
      for (int i = 0; i < nv; ++i) {
        const int hi = sQE[i] / kEH, di = sQD[i];
        int64_t nx = sX[i] + (sLoad[hi] - sLoad[di]) / 2;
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

  if (tid < sNV) {
    const int64_t xq = late2_floor_mult(sX[tid], p.block_m);
    if (xq >= p.min_quota) {
      const uint64_t ge = sGE[tid] > 1 ? static_cast<uint64_t>(sGE[tid]) : 1ULL;
      uint64_t t = (static_cast<uint64_t>(xq) << kThrBits) / ge;
      if (t > static_cast<uint64_t>(kThrOne)) t = static_cast<uint64_t>(kThrOne);
      if (t > 0) {
        const int e = sQE[tid];
        const int slot = (e / kEH) * kLP + (e % kEH);
        p.split[slot] = static_cast<int32_t>((static_cast<int64_t>(t) << kAltBits) | sQAlt[tid]);
      }
    }
  }
}

}  // namespace pclb_late_v2

template <int kR, int kE>
struct PclbLateSplitV2Kernel {
  static constexpr int kEH = kE / kR;
  static constexpr int kLP = kEH + pclb_common::kK;
  static constexpr int kP = kR * kLP;

  static void run(
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView boards,
      tvm::ffi::TensorView split,
      tvm::ffi::TensorView hist_scratch,
      tvm::ffi::TensorView bar_dev,
      tvm::ffi::Optional<tvm::ffi::TensorView> hist_out,
      int64_t layer,
      int64_t num_layers,
      int64_t jit_epoch,
      int64_t rep_scale,
      int64_t block_m,
      int64_t min_quota,
      int64_t iters,
      int64_t wait_evt_ptr) {
    using namespace host;
    using namespace pclb_late_v2;
    auto N = SymbolicSize{"n_ids"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({kR}).with_dtype<int64_t>().with_device(device).verify(boards);
    TensorMatcher({kP}).with_dtype<int32_t>().with_device(device).verify(split);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(hist_scratch);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(bar_dev);
    if (wait_evt_ptr != 0) {
      cudaStream_t main_s = LaunchKernel::resolve_device(device.unwrap());
      CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_evt_ptr), 0));
    }
    auto p = LateV2Params{};
    p.ids = static_cast<const int32_t*>(ids.data_ptr());
    p.boards = static_cast<const int64_t*>(boards.data_ptr());
    p.split = static_cast<int32_t*>(split.data_ptr());
    p.hist_scratch = static_cast<int32_t*>(hist_scratch.data_ptr());
    p.bar_dev = static_cast<int32_t*>(bar_dev.data_ptr());
    p.hist_out = hist_out.has_value() ? static_cast<int32_t*>(hist_out.value().data_ptr()) : nullptr;
    p.n_ids = static_cast<int64_t>(N.unwrap());
    p.layer = static_cast<int32_t>(layer);
    p.num_layers = static_cast<int32_t>(num_layers);
    p.jit_epoch = static_cast<int32_t>(jit_epoch & 0x7FFFFFFF);
    p.rep_scale = static_cast<int32_t>(rep_scale > 0 ? rep_scale : 1);
    p.block_m = static_cast<int32_t>(block_m > 0 ? block_m : 1);
    p.min_quota = static_cast<int32_t>(min_quota > 0 ? min_quota : 0);
    p.iters = static_cast<int32_t>(iters > 0 ? iters : 1);
    uint32_t grid = p.n_ids > 0 ? static_cast<uint32_t>((p.n_ids + 1023) / 1024) : 1u;
    if (grid > kLateV2MaxGrid) grid = kLateV2MaxGrid;
    if (grid == 0) grid = 1u;
    LaunchKernel(grid, kLateV2Block, device.unwrap())(pclb_late_v2_kernel<kR, kE>, p);
  }
};

}  // namespace sglang
