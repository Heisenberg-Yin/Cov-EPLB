// Universal fused PCLB route kernel for SGLang (DeepEP/FusedMoE/InklingMoE/MegaMoE) AND vLLM:
// - Optionally waits on jit_done_evt in C++ (0 Python stream sync overhead).
// - Converts logical expert id [0..E-1] -> home physical slot ((e/num_home)*num_local + e%num_home)
//   when logical_input != 0 (or accepts pre-mapped home-physical ids directly).
// - Counts pre-split sends in cnt[pid]++, saves strided home-physical top-K into conf_true_out
//   for online DualBand/CONF calibration, and redirects hash(row, pid) < thr17 -> alt_phys!
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct PclbRouteParams {
  int32_t* __restrict__ ids;            // [N, topk] int32 rewritten in place to physical slots; -1 stays -1
  const int32_t* __restrict__ split;    // [P] (thr17 << 10) | alt_phys; 0 = stay home
  int32_t* __restrict__ cnt;            // [P] += rows per incoming home-physical id
  int32_t* __restrict__ err;            // [0] += out-of-range ids, [1] += incoming spare slot
  int32_t* __restrict__ conf_true_out;  // optional [>= conf_m_save, topk] home-physical save
  int64_t stride;
  uint32_t topk;
  uint32_t num_tokens;
  uint32_t num_phys;
  uint32_t num_local;
  uint32_t num_home;
  uint32_t num_logical;
  uint32_t conf_m_save;
  uint32_t conf_step;
  int32_t logical_input;
};

template <bool kUsePDL>
__global__ void pclb_route_fused_kernel(const PclbRouteParams __grid_constant__ p) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t row = tid / device::kWarpThreads;
  const uint32_t lane = tid % device::kWarpThreads;
  if (row >= p.num_tokens || lane >= p.topk) return;
  device::PDLWaitPrimary<kUsePDL>();
  int32_t* slot = p.ids + row * p.stride + lane;
  const int32_t raw = *slot;
  int32_t home_pid = raw;
  if (raw >= 0) {
    if (p.logical_input) {
      const auto ue = static_cast<uint32_t>(raw);
      if (ue >= p.num_logical) {
        atomicAdd(p.err, 1);
        home_pid = -1;
      } else {
        home_pid = static_cast<int32_t>((ue / p.num_home) * p.num_local + (ue % p.num_home));
      }
    }
    if (home_pid >= 0) {
      const auto upid = static_cast<uint32_t>(home_pid);
      if (upid >= p.num_phys) {
        atomicAdd(p.err, 1);
      } else {
        if (upid % p.num_local >= p.num_home) atomicAdd(p.err + 1, 1);
        atomicAdd(p.cnt + upid, 1);
        const auto s = static_cast<uint32_t>(__ldg(p.split + upid));
        const uint32_t h = ((row * 0x9E3779B1u) ^ (upid * 0x85EBCA6Bu)) >> 15;
        const int32_t final_pid = (h < (s >> 10)) ? static_cast<int32_t>(s & 1023u) : home_pid;
        *slot = final_pid;
      }
    }
  }
  if (p.conf_true_out != nullptr && p.conf_m_save > 0u) {
    const uint32_t step = p.conf_step > 0u ? p.conf_step : 1u;
    if ((row % step) == 0u) {
      const uint32_t q = row / step;
      if (q < p.conf_m_save) {
        p.conf_true_out[static_cast<int64_t>(q) * p.topk + lane] = home_pid;
      }
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct PclbRouteFusedKernel {
  static constexpr auto kernel = pclb_route_fused_kernel<kUsePDL>;

  static void run(
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView split,
      tvm::ffi::TensorView cnt,
      tvm::ffi::TensorView err,
      tvm::ffi::Optional<tvm::ffi::TensorView> conf_true_out,
      int64_t num_local,
      int64_t num_home,
      int64_t num_logical,
      int64_t logical_input,
      int64_t conf_m_save,
      int64_t conf_step,
      int64_t wait_evt_ptr) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto Kk = SymbolicSize{"topk"};
    auto D = SymbolicSize{"stride"};
    auto Pn = SymbolicSize{"num_phys"};
    auto En = SymbolicSize{"err"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, Kk}).with_strides({D, 1}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({Pn}).with_dtype<int32_t>().with_device(device).verify(split);
    TensorMatcher({Pn}).with_dtype<int32_t>().with_device(device).verify(cnt);
    TensorMatcher({En}).with_dtype<int32_t>().with_device(device).verify(err);
    RuntimeCheck(Kk.unwrap() <= device::kWarpThreads, "PclbRouteFused: topk <= 32");
    RuntimeCheck(En.unwrap() >= 2, "PclbRouteFused: err >= 2");
    RuntimeCheck(Pn.unwrap() <= 1024, "PclbRouteFused: num_phys <= 1024");

    if (wait_evt_ptr != 0) {
      cudaStream_t main_s = LaunchKernel::resolve_device(device.unwrap());
      CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_evt_ptr), 0));
    }

    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    if (num_tokens == 0) return;

    int32_t* ct_ptr = nullptr;
    if (conf_true_out.has_value() && conf_m_save > 0) {
      ct_ptr = static_cast<int32_t*>(conf_true_out.value().data_ptr());
    }

    const auto params = PclbRouteParams{
        .ids = static_cast<int32_t*>(ids.data_ptr()),
        .split = static_cast<const int32_t*>(split.data_ptr()),
        .cnt = static_cast<int32_t*>(cnt.data_ptr()),
        .err = static_cast<int32_t*>(err.data_ptr()),
        .conf_true_out = ct_ptr,
        .stride = static_cast<int64_t>(D.unwrap()),
        .topk = static_cast<uint32_t>(Kk.unwrap()),
        .num_tokens = num_tokens,
        .num_phys = static_cast<uint32_t>(Pn.unwrap()),
        .num_local = static_cast<uint32_t>(num_local),
        .num_home = static_cast<uint32_t>(num_home),
        .num_logical = static_cast<uint32_t>(num_logical),
        .conf_m_save = static_cast<uint32_t>(conf_m_save > 0 ? conf_m_save : 0),
        .conf_step = static_cast<uint32_t>(conf_step > 0 ? conf_step : 1),
        .logical_input = logical_input != 0 ? 1 : 0,
    };
    const auto kBlockSize = 128u;
    const auto kNumWarps = kBlockSize / device::kWarpThreads;
    const auto num_blocks = div_ceil(num_tokens, kNumWarps);
    LaunchKernel(num_blocks, kBlockSize, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
