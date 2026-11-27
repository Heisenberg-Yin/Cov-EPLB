"""Runtime Triton-3.6 compatibility patch for vLLM 0.33 (zero edits to /data01).

Fixes `_indexer_decode_metadata_kernel` in `vllm.v1.attention.ops.metadata` where
`triton.next_power_of_2(BLOCK_COLS)` inside `@triton.jit` fails Triton 3.6 AST cache-key validation.
Applied uniformly to ALL vLLM baselines (static, eplb, lplb, oracle, pclb).
"""
from __future__ import annotations


def install_triton_compat() -> None:
    try:
        import triton
        import triton.language as tl
        import vllm.v1.attention.ops.metadata as _md
    except Exception:
        return

    if getattr(_md, "_pclb_triton_compat_patched", False):
        return
    _md._pclb_triton_compat_patched = True

    _token_request = _md._token_request

    @triton.jit(
        do_not_specialize=[
            "num_reqs",
            "num_tokens",
            "capacity",
            "input_stride",
            "output_stride",
        ]
    )
    def _indexer_decode_metadata_kernel_fixed(
        query_start_loc,
        seq_lens,
        block_table,
        output_seq_lens,
        output_block_table,
        decode_lens,
        indices,
        per_req_lens,
        num_reqs,
        num_tokens,
        capacity,
        input_stride,
        output_stride,
        BLOCK_COLS: tl.constexpr,
        BLOCK_COLS_P2: tl.constexpr,
    ):
        token = tl.program_id(0)
        cols = tl.arange(0, BLOCK_COLS_P2)
        actual_tokens = tl.load(query_start_loc + num_reqs)
        if token < num_tokens:
            req = _token_request(query_start_loc, tl.full((1,), token, tl.int32), num_reqs)
            req = tl.sum(req, 0)
            valid = token < actual_tokens
            start = tl.load(query_start_loc + req)
            end = tl.load(query_start_loc + req + 1)
            seq = tl.load(seq_lens + req)
            length = tl.where(valid, seq - (end - start) + token - start + 1, 0)
            tl.store(output_seq_lens + token, length)
            tl.store(decode_lens + token, 1)
            tl.store(
                indices + token, tl.where(valid, req, num_reqs + token - actual_tokens)
            )
            blocks = tl.load(
                block_table + req.to(tl.int64) * input_stride + cols,
                valid & (cols < BLOCK_COLS),
                other=0,
            )
            tl.store(
                output_block_table + token.to(tl.int64) * output_stride + cols,
                blocks,
                cols < BLOCK_COLS,
            )
        else:
            tail = num_tokens + (token - num_tokens) * 256 + tl.arange(0, 256)
            tl.store(output_seq_lens + tail, 0, tail < capacity)
        if token < num_reqs:
            start = tl.load(query_start_loc + token)
            end = tl.load(query_start_loc + token + 1)
            tl.store(per_req_lens + token, end - start)

    class _IndexerKernelWrapper:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                if "BLOCK_COLS" in kwargs:
                    bc = int(kwargs["BLOCK_COLS"])
                    kwargs["BLOCK_COLS_P2"] = triton.next_power_of_2(max(1, bc))
                    return _indexer_decode_metadata_kernel_fixed[grid](*args, **kwargs)
                # Positional BLOCK_COLS is arg index 13
                bc = int(args[13])
                return _indexer_decode_metadata_kernel_fixed[grid](
                    *args, BLOCK_COLS_P2=triton.next_power_of_2(max(1, bc)), **kwargs
                )

            return _launch

    _md._indexer_decode_metadata_kernel = _IndexerKernelWrapper()
