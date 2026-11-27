// PCLB late-bound token split <kR, kE>.
// Replica PLACEMENT is decided one layer ahead from the lookahead prediction (so weights can be pulled in
// time), but the token SPLIT between home and replica slots is re-solved right before routing from the
// layer's TRUE routing histogram. With TP-replicated tokens every rank sees identical topk ids and the
// identical global replica directory (exp_dir, computed deterministically by every rank's plan kernel),
// so all ranks derive bit-identical split thresholds with zero communication.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "pclb_common.cuh"

namespace sglang {

namespace pclb_late {

using namespace sglang::pclb_common;

constexpr uint32_t kLateBlock = 1024;

struct LateParams {
  const int32_t* __restrict__ ids;
  const int32_t* __restrict__ exp_dir;
  int32_t* __restrict__ split;
  int32_t* __restrict__ hist_out;
  int64_t n_ids;
  int32_t rep_scale;
  int32_t block_m;
  int32_t min_quota;
  int32_t iters;
};

__device__ __forceinline__ int64_t late_floor_mult(int64_t a, int32_t block_m) {
  if (a <= 0) return 0;
  if (block_m <= 1) return a;
  return (a / block_m) * block_m;
}

template <int kR, int kE>
__global__ void __launch_bounds__(kLateBlock) pclb_late_split_kernel(const LateParams __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kNRep = kR * kK;
  __shared__ int32_t sH[kE];
  __shared__ int64_t sLoad[kR];
  __shared__ int32_t sQE[kNRep], sQH[kNRep], sQD[kNRep];
  __shared__ int64_t sX[kNRep], sGE[kNRep];
  __shared__ int32_t sNV;

  const int tid = static_cast<int>(threadIdx.x);
  const int nthr = static_cast<int>(blockDim.x);
  for (int e = tid; e < kE; e += nthr) sH[e] = 0;
  for (int s = tid; s < kP; s += nthr) p.split[s] = 0;
  __syncthreads();
  for (int64_t i = tid; i < p.n_ids; i += nthr) {
    const int32_t e = __ldg(p.ids + i);
    if (e >= 0 && e < kE) atomicAdd(&sH[e], 1);
  }
  __syncthreads();
  if (p.hist_out != nullptr) {
    for (int e = tid; e < kE; e += nthr) p.hist_out[e] = sH[e];
  }
  if (tid < kR) {
    int64_t s = 0;
    for (int o = 0; o < kEH; ++o) s += sH[tid * kEH + o];
    sLoad[tid] = s * p.rep_scale;
  }
  __syncthreads();
  if (tid == 0) {
    int nv = 0;
    for (int q = 0; q < kNRep; ++q) {
      const int32_t eq = p.exp_dir[q];
      bool ok = (eq >= 0) && (eq < kE) && ((eq / kEH) != (q / kK));
      for (int q2 = 0; ok && q2 < nv; ++q2) ok = (sQE[q2] != eq);
      if (ok) {
        sQE[nv] = eq;
        sQH[nv] = eq / kEH;
        sQD[nv] = q;
        sX[nv] = 0;
        sGE[nv] = static_cast<int64_t>(sH[eq]) * p.rep_scale;
        ++nv;
      }
    }
    for (int it = 0; it < p.iters && nv > 0; ++it) {
      int64_t changed = 0;
      for (int i = 0; i < nv; ++i) {
        const int hi = sQH[i], di = sQD[i] / kK;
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
    const int64_t xq = late_floor_mult(sX[tid], p.block_m);
    if (xq >= p.min_quota) {
      const uint64_t ge = sGE[tid] > 1 ? static_cast<uint64_t>(sGE[tid]) : 1ULL;
      uint64_t t = (static_cast<uint64_t>(xq) << kThrBits) / ge;
      if (t > static_cast<uint64_t>(kThrOne)) t = static_cast<uint64_t>(kThrOne);
      if (t > 0) {
        const int e = sQE[tid], q = sQD[tid];
        const int slot = (e / kEH) * kLP + (e % kEH);
        const int alt = (q / kK) * kLP + kEH + (q % kK);
        p.split[slot] = static_cast<int32_t>((static_cast<int64_t>(t) << kAltBits) | alt);
      }
    }
  }
}

}  // namespace pclb_late

template <int kR, int kE>
struct PclbLateSplitKernel {
  static constexpr int kEH = kE / kR;
  static constexpr int kLP = kEH + pclb_common::kK;
  static constexpr int kP = kR * kLP;
  static constexpr int kNRep = kR * pclb_common::kK;

  static void run(
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView exp_dir,
      tvm::ffi::TensorView split,
      tvm::ffi::Optional<tvm::ffi::TensorView> hist_out,
      int64_t rep_scale,
      int64_t block_m,
      int64_t min_quota,
      int64_t iters) {
    using namespace host;
    using namespace pclb_late;
    auto N = SymbolicSize{"n_ids"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({kNRep}).with_dtype<int32_t>().with_device(device).verify(exp_dir);
    TensorMatcher({kP}).with_dtype<int32_t>().with_device(device).verify(split);
    auto p = LateParams{};
    p.ids = static_cast<const int32_t*>(ids.data_ptr());
    p.exp_dir = static_cast<const int32_t*>(exp_dir.data_ptr());
    p.split = static_cast<int32_t*>(split.data_ptr());
    p.hist_out = hist_out.has_value() ? static_cast<int32_t*>(hist_out.value().data_ptr()) : nullptr;
    p.n_ids = static_cast<int64_t>(N.unwrap());
    p.rep_scale = static_cast<int32_t>(rep_scale > 0 ? rep_scale : 1);
    p.block_m = static_cast<int32_t>(block_m > 0 ? block_m : 1);
    p.min_quota = static_cast<int32_t>(min_quota > 0 ? min_quota : 0);
    p.iters = static_cast<int32_t>(iters > 0 ? iters : 1);
    LaunchKernel(1u, kLateBlock, device.unwrap())(pclb_late_split_kernel<kR, kE>, p);
  }
};

}  // namespace sglang
