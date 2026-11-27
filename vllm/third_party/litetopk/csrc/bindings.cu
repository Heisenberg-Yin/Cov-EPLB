// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <tvm/ffi/function.h>

#if LITETOPK_KERNEL == 1
#include "litetopk_prefill/fp8_indexer.cuh"
using Kernel = sglang::Fp8IndexerKernel<LITETOPK_HEADS, 3, 2>;
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Kernel::run);
#elif LITETOPK_KERNEL == 2
#include "litetopk_prefill/fp4_indexer.cuh"
using Kernel = sglang::Fp4IndexerKernel<LITETOPK_HEADS,
                                      LITETOPK_HEADS == 32 ? 6 : 8,
                                      LITETOPK_HEADS == 32 ? 28 : 40>;
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Kernel::run);
#elif LITETOPK_KERNEL == 3
#include "litetopk_prefill/topk_candidates_fp32.cuh"
using Kernel = sglang::TopKCandidatesFP32Kernel<LITETOPK_K>;
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Kernel::run);
#elif LITETOPK_KERNEL == 4
#include "litetopk_prefill/topk_candidates_bf16.cuh"
using Kernel = sglang::TopKCandidatesBF16Kernel<LITETOPK_K>;
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Kernel::run);
#elif LITETOPK_KERNEL == 5
#include "litetopk_prefill/fp8_indexer.cuh"
using Kernel = sglang::Fp8IndexerKernel<LITETOPK_HEADS, 3, 2, true>;
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Kernel::run);
#elif LITETOPK_KERNEL == 6
#include "litetopk_prefill/fp4_indexer.cuh"
using Kernel = sglang::Fp4IndexerKernel<LITETOPK_HEADS,
                                      LITETOPK_HEADS == 32 ? 6 : 8,
                                      LITETOPK_HEADS == 32 ? 28 : 40, true>;
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Kernel::run);
#endif
