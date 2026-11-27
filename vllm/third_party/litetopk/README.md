# Fused LiteTopK Prefill

This directory contains one fused LiteTopK implementation: persistent
scoring/filtering, a separate per-row candidate selector, and GPU-only recovery.
It is adapted from [SGLang #47469](https://github.com/sgl-project/sglang/pull/47469),
pinned to `599923b6f48d638d2256abbd0550c8fde141f4f5`.

| Files | Role |
| --- | --- |
| `csrc/bindings.cu` | TVM FFI entrypoints for the three pipeline stages |
| `csrc/litetopk_prefill/fp8_indexer.cuh`, `fp4_indexer.cuh` | Candidate producers and masked dense recovery |
| `csrc/litetopk_prefill/topk_candidates_*.cuh` | Per-row histogram selectors |
| `csrc/litetopk_prefill/exact_topk.cuh` | Shared exact radix selection in the existing score dtype |
| `include/sgl_kernel/` | Required CUDA and TVM FFI utilities |

`vllm/kernels/litetopk.py` owns dispatch, JIT compilation and workspaces without
importing SGLang. The upstream kernels are extended with GPU-only recovery for
incomplete candidates and overflowing selector bins. Historical alternative
kernels and comparison adapters are not part of this implementation.

## Attribution

[LiteTopK](https://github.com/Heisenberg-Yin/LiteTopK)
([vLLM #48726](https://github.com/vllm-project/vllm/pull/48726))
introduced the fused indexer and sample-filter-select framework.
[vLLM #60618](https://github.com/vllm-project/vllm/pull/60618), by Roberto L.
Castro, developed a persistent implementation and the sampled-quantile gate
and linear-term scoring design. Ziyi Xu (DarkSharpness) independently developed
the persistent-kernel idea and the SGLang implementations
[#46434](https://github.com/sgl-project/sglang/pull/46434) and #47469.
The scoring design and utility code also build on
[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM).
Source notices are preserved; Apache-2.0 license copies remain in `LICENSE`
and `LICENSE.deepgemm`.

## Enable

LiteTopK is **disabled by default**. Existing vLLM input dtypes, weight
precision, cache settings and the original dense indexer remain unchanged.

Set `VLLM_OPT_USE_PREFILL_LITE_TOPK=1` to opt in. It is an environment switch,
not a new top-level CLI argument, and does not enable FP4 or convert FP32
weights to BF16.

There is a single serving switch. When enabled, all eligible shapes call
`fused_mqa_topk` in `vllm/kernels/litetopk.py`. There is no alternate LiteTopK
backend or backend-selection environment variable.

The name `fused` describes the unified operator and fused scoring/filtering,
not a single CUDA launch. The fixed pipeline submits candidate generation,
candidate top-k, and a GPU recovery kernel. Healthy rows do not materialize
dense logits; recovery can materialize the scores of failed query blocks in
a bounded scratch pool.

Supported geometry is 32/64 index heads, head dimension 128, top-512/1024/2048.
FP4 stores the 128-element head as 64 packed bytes plus four UE8M0 block scales.
FP8 keeps FP32 weights and scores. The original FP4 kernel requires weights
that are already BF16 and uses BF16 reduction, candidate scores and selection.
Like the original PR's dtype gate, dispatch rejects FP4/FP32 weights before
launch rather than rounding them. Native vLLM FP4 serving therefore retains
its existing FP32 dense arithmetic even with LiteTopK enabled. The original
FP4/BF16 kernel remains available for explicit low-level experiments.

LiteTopK requires SM100, contiguous aligned operands, nvcc >=13.4, and uses
`sm_100a`. Point `VLLM_LITETOPK_CUDA_HOME` to
that toolkit before starting Python to leave other extensions on their
existing CUDA toolchain. When unset it uses `CUDA_HOME`, `CUDA_PATH`, or
`nvcc` on PATH. Older toolkits retain the dense fallback for these
extensions; older nvcc versions miscompiled some upstream FP4 boundary cases.
These are coverage decisions before launch, not candidate-result fallbacks.

No external `deep_gemm` package or CUTLASS header path is needed for these
LiteTopK kernels. CUDA compilation uses TVM FFI already required by vLLM.
Compiled libraries are cached under `VLLM_CACHE_ROOT/litetopk`, with source
and transitive-header hashes, a build lock and atomic publication.
Each JIT build uses its own directory for nvcc temporary files, avoiding
dependence on free inodes in the shared `/tmp`.

Example after installing this checkout:

```bash
export VLLM_LITETOPK_CUDA_HOME=/path/to/cuda-13.4
VLLM_OPT_USE_PREFILL_LITE_TOPK=1 .venv/bin/vllm serve <model> <existing-options>
VLLM_OPT_USE_PREFILL_LITE_TOPK=0 .venv/bin/vllm serve <model> <existing-options>
```

Keep all existing model arguments unchanged. DeepSeek V3.2/V4 indexers use
FP8 by default on the supported CUDA path. The existing
`--attention-config '{"use_fp4_indexer_cache":true}'` option is independent
and is not required or enabled by LiteTopK; its native FP32 scoring remains
on the vLLM path. This is separate from the model's attention KV cache dtype.

These are prefill-indexer optimizations, not decode accelerators.

## Integration and Limits

- Serving dispatch requires at least `8 * topk` keys for FP8, or at least
  24576 gathered keys and existing BF16 weights for FP4. Calls with more
  than 1M gathered keys are not covered.
- When enabled for FP8, prefill metadata can group at least 1024 query rows even when
  the logits budget would split them earlier. Uncovered calls still
  sub-chunk by `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`; K workspace limits and
  request boundaries remain unchanged.
- Results have vLLM's request-relative index contract and `-1` padding.
  vLLM's attention backend continues to perform any page-table conversion.
- Candidate counts and overflow flags stay on the GPU. Recovery checks
  `count < min(row_length, topk)`, `count > 12288`, or a set overflow flag.
  Healthy query blocks exit immediately. Failed blocks reuse the same
  Tensor Core scoring arithmetic without sampling or candidate truncation,
  then apply exact radix top-k. Healthy rows' outputs are not changed.
- A selector pivot bin larger than 256 entries takes a device-side radix
  pass over its entire candidate row. It no longer drops values or emits
  holes merely because the pivot buffer is full. A slab already known to
  overflow is left to the following GPU rescan instead of being selected.
- Recovery is one CTA per query block, borrowing one of at most 32 scratch
  slots through a GPU semaphore. A slot owner is already resident, so
  waiting CTAs cannot prevent it from completing. The producer's zero-between-
  launches counter is reused for the semaphore and returned to zero.
  Recovered blocks do not re-enter the original warp pipeline in one CTA.
- Zero head weights take an exact all-equal shortcut on the GPU, without
  rescoring keys. For other rows, the first radix pass also detects
  constant scores and avoids unnecessary remaining passes.
- Recovery targets sparse failures. Widespread failures requiring a rescan
  can be substantially slower than native dense, even without host synchronization.
- An active recovery score pool is at most 64 MiB per input dtype/device/stream,
  not `rows * keys`. Slots are repartitioned for the current key length.
  Workspace growth is geometric; old graph-referenced workspaces are retained
  separately and can increase total memory beyond one active pool.
- CPU code always submits the same pipeline: no `.item()`, failed-row count
  readback, host-side conditional rerun, or device-to-host status transfer.
  First-use JIT compilation and allocation still require normal warmup.
- Workspaces are isolated by input/score dtype, device and CUDA stream. Profiling
  reserves the persistent scratch before sizing the KV cache. First use
  compiles kernels; exclude it from performance measurements.
- Decode, DCP, deterministic mode, unsupported layouts and vLLM stream
  capture retain the original path. Low-level FP8/FP4 ops support graph
  capture after warmup, including replay after workspace growth.
- The FP4 producer uses the original KV-stage/drain-slot configurations:
  6/28 for 32 heads and 8/40 for 64 heads. FP8 uses 3 KV and 2 Q stages.
- Recovery removes the candidate/selector truncation failure modes for valid
  finite inputs and logits. Selection is exact with respect to LiteTopK's computed
  scores, not bitwise DeepGEMM: FP8 retains the upstream linear-term
  decomposition, and FP4 retains BF16 arithmetic. Tie order is unspecified.
- Kernel tests and synthetic timings are not end-to-end model accuracy or
  serving-throughput evaluations.

## Validate

```bash
.venv/bin/python -m pytest tests/kernels/attention/test_litetopk.py -v
.venv/bin/python -m pytest tests/v1/attention/test_sparse_mla_backends.py \
    -k split_indexer_prefill_chunks -v
.venv/bin/python benchmarks/kernels/benchmark_litetopk.py \
    --rows 1024 --keys 65536 --rounds 20 --cold-l2
.venv/bin/python benchmarks/kernels/benchmark_litetopk.py \
    --rows 1024 --keys 65536 --tied-scores --rounds 20 --cold-l2
.venv/bin/python benchmarks/kernels/benchmark_litetopk.py \
    --rows 1024 --keys 65536 --constant-inputs --rounds 20 --cold-l2
.venv/bin/python benchmarks/kernels/benchmark_litetopk.py \
    --dtype fp4 --heads 64 --topk 512 --rows 1024 --keys 65536 \
    --fp4-bf16-weights --rounds 20 --cold-l2
```

The benchmark uses the sole implementation (`fused`) against
the actual vLLM DeepGEMM + CUDA top-k baseline, enforcing the same logits
budget. It checks representative rows against each backend's arithmetic
oracle: FP32 for dense/FP8 and
BF16 for FP4 LiteTopK. `--tied-scores` exercises overflow and the zero-weight
shortcut; `--constant-inputs` forces overflow with nonzero scores, requiring
a full GPU rescan. Candidate diagnostics are read outside timing only and
never participate in inference dispatch. The explicit
`--fp4-bf16-weights` experiment prepares BF16 input weights before timing
and does not represent native vLLM FP4 serving. It randomizes execution order
and reports GPU and wall-clock medians. FP4 comparisons are not same-precision
comparisons. For end-to-end
evaluation, compare flag-off/on runs with the same model, prompt lengths,
parallelism, cache settings and sampling parameters.
