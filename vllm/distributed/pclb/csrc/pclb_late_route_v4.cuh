// Fused SM100 PCLB Late-Bound Exact-Quota Split + Exact Route v4 (1 single C++ FFI launch per layer):
// Combines pclb_late_v3_kernel + optional cudaStreamWaitEvent + pclb_route_exact_v2_kernel into one host call,
// eliminating 63 Python->FFI round-trips, 63 .view(-1) tensor allocations, and 63 duplicate TensorMatcher checks/step
// while preserving bit-identical SM100 PDL overlap between late_v3 (PDLTriggerSecondary) and route_exact_v2 (PDLWaitPrimary).
#pragma once

#include "pclb_late_v3.cuh"
#include "pclb_route_v2.cuh"

namespace sglang {

template <int kR, int kE, bool kUsePDL>
struct PclbLateRouteV4Kernel {
  static constexpr int kEH = kE / kR;
  static constexpr int kLP = kEH + pclb_common::kK;
  static constexpr int kP = kR * kLP;
  static constexpr int kNRep = kR * pclb_common::kK;

  static void run_fused(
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
      tvm::ffi::Optional<tvm::ffi::TensorView> true_hist_ema,
      double true_ema_decay,
      int64_t conf_m_save,
      int64_t conf_step,
      int64_t conf_offset,
      int64_t layer,
      int64_t num_layers,
      int64_t jit_epoch,
      int64_t block_m,
      int64_t local_min_quota,
      int64_t iters,
      int64_t mtile_mode,
      int64_t wait_plan_evt_ptr,
      int64_t wait_pull_evt_ptr) {
    using namespace host;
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
    static_assert(kE <= kMaxExactE, "PclbLateRouteV4: kE <= 512");
    static_assert(kNRep <= kMaxExactNRep, "PclbLateRouteV4: kNRep <= 32");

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
    if (n_ids == 0) {
      if (wait_pull_evt_ptr != 0) {
        CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_pull_evt_ptr), 0));
      }
      return;
    }

    uint32_t grid = static_cast<uint32_t>((n_ids + 1023) / 1024);
    if (grid > kLateV3MaxGrid) grid = kLateV3MaxGrid;
    if (grid == 0) grid = 1u;
    const int64_t n4 = (n_ids + 3) / 4;
    const int64_t chunk_elems = ((n4 + grid - 1) / grid) * 4;

    auto pl = LateV3Params{};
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
    pl.hist_out = hist_out.has_value() ? static_cast<int32_t*>(hist_out.value().data_ptr()) : nullptr;
    pl.true_hist_ema = true_hist_ema.has_value() ? static_cast<float*>(true_hist_ema.value().data_ptr()) : nullptr;
    pl.true_ema_decay = static_cast<float>(true_ema_decay);
    pl.n_ids = n_ids;
    pl.chunk_elems = chunk_elems;
    pl.num_tokens = num_tokens;
    pl.topk = topk;
    pl.conf_m_save = static_cast<uint32_t>(conf_m_save > 0 ? conf_m_save : 0);
    pl.conf_step = static_cast<uint32_t>(conf_step > 0 ? conf_step : 1);
    pl.conf_offset = static_cast<uint32_t>(conf_offset > 0 ? conf_offset : 0);
    pl.layer = static_cast<int32_t>(layer);
    pl.num_layers = static_cast<int32_t>(num_layers);
    pl.jit_epoch = static_cast<int32_t>(jit_epoch & 0x7FFFFFFF);
    pl.block_m = static_cast<int32_t>(block_m > 0 ? block_m : 1);
    pl.local_min_quota = static_cast<int32_t>(local_min_quota > 0 ? local_min_quota : 1);
    pl.iters = static_cast<int32_t>(iters > 0 ? iters : 1);
    pl.mtile_mode = mtile_mode != 0 ? 1 : 0;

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
          pclb_late_v3_kernel<kR, kE, int64_t, kUsePDL>, pl);
      if (wait_pull_evt_ptr != 0) {
        CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_pull_evt_ptr), 0));
      }
      LaunchKernel(grid, kRouteBlock, dev).enable_pdl(kUsePDL)(
          pclb_route_exact_v2_kernel<int64_t, kUsePDL>, pr);
    } else {
      LaunchKernel(grid, kLateV3Block, dev).enable_pdl(kUsePDL)(
          pclb_late_v3_kernel<kR, kE, int32_t, kUsePDL>, pl);
      if (wait_pull_evt_ptr != 0) {
        CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_pull_evt_ptr), 0));
      }
      LaunchKernel(grid, kRouteBlock, dev).enable_pdl(kUsePDL)(
          pclb_route_exact_v2_kernel<int32_t, kUsePDL>, pr);
    }
  }

  // v5.8a Ultra-Low-Overhead Local-L2 Exact-Quota Route (zero cross-GPU NVLink ld_acq_sys64,
  // zero-replica 1-pass in-place rewrite, zero-move home-only fast rewrite, minimal FFI args):
  static void run_fused_local(
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView local_cur_all,
      tvm::ffi::TensorView split_exact,
      tvm::ffi::TensorView blk_hist,
      tvm::ffi::TensorView blk_quota,
      tvm::ffi::TensorView hist_scratch,
      tvm::ffi::TensorView bar_dev,
      tvm::ffi::TensorView route_mode,
      tvm::ffi::Optional<tvm::ffi::TensorView> cnt_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> true_hist_ema,
      double true_ema_decay,
      int64_t block_m,
      int64_t local_min_quota,
      int64_t iters,
      int64_t mtile_mode,
      int64_t wait_plan_evt_ptr) {
    using namespace host;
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
    TensorMatcher({kNRep}).with_dtype<int32_t>().with_device(device).verify(local_cur_all);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(split_exact);
    TensorMatcher({static_cast<int64_t>(kLateV3MaxGrid) * kE}).with_dtype<int32_t>().with_device(device).verify(blk_hist);
    TensorMatcher({static_cast<int64_t>(kLateV3MaxGrid) * kNRep}).with_dtype<int32_t>().with_device(device).verify(blk_quota);
    TensorMatcher({kE}).with_dtype<int32_t>().with_device(device).verify(hist_scratch);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(bar_dev);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(route_mode);
    static_assert(kE <= kMaxExactE, "PclbLateRouteV4: kE <= 512");
    static_assert(kNRep <= kMaxExactNRep, "PclbLateRouteV4: kNRep <= 32");

    const uint32_t num_tokens = static_cast<uint32_t>(N.unwrap());
    const uint32_t topk = static_cast<uint32_t>(Kk.unwrap());
    const int64_t n_ids = static_cast<int64_t>(num_tokens) * topk;

    const auto dev = device.unwrap();
    if (wait_plan_evt_ptr != 0) {
      cudaStream_t main_s = LaunchKernel::resolve_device(dev);
      CHECK_CUDA(cudaStreamWaitEvent(main_s, reinterpret_cast<cudaEvent_t>(wait_plan_evt_ptr), 0));
    }
    if (n_ids == 0) return;

    uint32_t grid = static_cast<uint32_t>((n_ids + 1023) / 1024);
    if (grid > kLateV3MaxGrid) grid = kLateV3MaxGrid;
    if (grid == 0) grid = 1u;
    const int64_t n4 = (n_ids + 3) / 4;
    const int64_t chunk_elems = ((n4 + grid - 1) / grid) * 4;

    auto pl = LateV3Params{};
    pl.ids = ids.data_ptr();
    pl.boards = nullptr;
    pl.split = nullptr;
    pl.split_exact = static_cast<int32_t*>(split_exact.data_ptr());
    pl.blk_hist = static_cast<int32_t*>(blk_hist.data_ptr());
    pl.blk_quota = static_cast<int32_t*>(blk_quota.data_ptr());
    pl.hist_scratch = static_cast<int32_t*>(hist_scratch.data_ptr());
    pl.bar_dev = static_cast<int32_t*>(bar_dev.data_ptr());
    pl.cnt_out = cnt_out.has_value() ? static_cast<int32_t*>(cnt_out.value().data_ptr()) : nullptr;
    pl.conf_true_out = nullptr;
    pl.hist_out = nullptr;
    pl.true_hist_ema = true_hist_ema.has_value() ? static_cast<float*>(true_hist_ema.value().data_ptr()) : nullptr;
    pl.local_cur_all = static_cast<const int32_t*>(local_cur_all.data_ptr());
    pl.route_mode = static_cast<int32_t*>(route_mode.data_ptr());
    pl.true_ema_decay = static_cast<float>(true_ema_decay);
    pl.n_ids = n_ids;
    pl.chunk_elems = chunk_elems;
    pl.num_tokens = num_tokens;
    pl.topk = topk;
    pl.block_m = static_cast<int32_t>(block_m > 0 ? block_m : 1);
    pl.local_min_quota = static_cast<int32_t>(local_min_quota > 0 ? local_min_quota : 1);
    pl.iters = static_cast<int32_t>(iters > 0 ? iters : 1);
    pl.mtile_mode = mtile_mode != 0 ? 1 : 0;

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
        .route_mode = static_cast<const int32_t*>(route_mode.data_ptr()),
    };

    if (is_i64) {
      LaunchKernel(grid, kLateV3Block, dev).enable_pdl(kUsePDL)(
          pclb_late_v3_kernel<kR, kE, int64_t, kUsePDL>, pl);
      LaunchKernel(grid, kRouteBlock, dev).enable_pdl(kUsePDL)(
          pclb_route_exact_v2_kernel<int64_t, kUsePDL>, pr);
    } else {
      LaunchKernel(grid, kLateV3Block, dev).enable_pdl(kUsePDL)(
          pclb_late_v3_kernel<kR, kE, int32_t, kUsePDL>, pl);
      LaunchKernel(grid, kRouteBlock, dev).enable_pdl(kUsePDL)(
          pclb_route_exact_v2_kernel<int32_t, kUsePDL>, pr);
    }
  }
};

}  // namespace sglang
