# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused LiteTopK prefill indexer for SM100.

The single fused_mqa_topk entrypoint uses SGLang #47469-derived FP8/FP32 and
FP4/BF16 candidate pipelines, without changing weight precision.
Recovery stays on the GPU: wide selector bins use exact radix selection,
and a masked recovery launch rescans only blocks with incomplete candidates.
"""

import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import regex as re
import torch

_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "litetopk"
_CAP = 12288
_RECOVERY_BYTES = 64 * 1024 * 1024
_WORKSPACES: dict[tuple[str, int, int], dict[str, torch.Tensor]] = {}
# A graph may still reference tensors replaced by workspace growth.
_RETIRED: list[dict[str, torch.Tensor]] = []


@cache
def _cuda_home() -> Path:
    from vllm import envs

    configured = (
        envs.VLLM_LITETOPK_CUDA_HOME or os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH")
    )
    if configured:
        return Path(configured)
    nvcc = shutil.which("nvcc")
    return Path(nvcc).parent.parent if nvcc else Path("/usr/local/cuda")


@cache
def cuda_version() -> tuple[int, int]:
    try:
        result = subprocess.check_output(
            [str(_cuda_home() / "bin/nvcc"), "--version"], text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return (0, 0)
    match = re.search(r"release (\d+)\.(\d+)", result)
    return (int(match[1]), int(match[2])) if match else (0, 0)


def is_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) == (10, 0)
        and cuda_version() >= (13, 4)
    )


def _load_module(kind: int, heads: int, topk: int, device_index: int):
    # Producers receive k at runtime; selectors are independent of head count.
    # Loading duplicate producer DSOs can share GNU-unique initialization state.
    if kind in (1, 2, 5, 6):
        topk = 0
    elif kind in (3, 4):
        heads = 0
    return _build_module(kind, heads, topk, device_index)


@cache
def _build_module(kind: int, heads: int, topk: int, device_index: int):
    import tvm_ffi
    from filelock import FileLock
    from tvm_ffi.libinfo import (
        find_dlpack_include_path,
        find_include_path,
        find_libtvm_ffi,
    )

    from vllm import envs

    includes = [
        _ROOT / "include",
        Path(find_include_path()),
        Path(find_dlpack_include_path()),
    ]
    library = Path(find_libtvm_ffi())
    command = [
        str(_cuda_home() / "bin/nvcc"),
        "-std=c++20",
        "-O3",
        "-shared",
        "-Xcompiler=-fPIC",
        "-Xcompiler=-fno-gnu-unique",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-gencode=arch=compute_100a,code=sm_100a",
        "-DSGL_CUDA_ARCH=1000",
        f"-DLITETOPK_KERNEL={kind}",
        f"-DLITETOPK_HEADS={heads}",
        f"-DLITETOPK_K={topk}",
        *[f"-I{p}" for p in includes],
        str(_ROOT / "csrc/bindings.cu"),
        f"-L{library.parent}",
        "-Xlinker",
        f"-rpath,{library.parent}",
        f"-L{_cuda_home() / 'lib64/stubs'}",
        "-ltvm_ffi",
        "-lcuda",
    ]
    digest = hashlib.sha256(repr((command, cuda_version(), device_index)).encode())
    # Hash transitive headers too: editing a .cuh must invalidate a cached .so.
    for root in dict.fromkeys([_ROOT, *includes]):
        for path in sorted(root.rglob("*")):
            if path.suffix in (".cu", ".cuh", ".h", ".hpp", ".inc"):
                digest.update(str(path).encode())
                digest.update(path.read_bytes())
    directory = Path(envs.VLLM_CACHE_ROOT) / "litetopk" / digest.hexdigest()[:24]
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "kernel.so"
    with FileLock(str(directory / "build.lock")):
        if not output.exists():
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                compiled = Path(temporary) / "kernel.so"
                result = subprocess.run(
                    [*command, "-o", str(compiled)],
                    text=True,
                    capture_output=True,
                    check=False,
                    env={**os.environ, "TMPDIR": temporary},
                )
                if result.returncode:
                    raise RuntimeError(f"LiteTopK compilation failed:\n{result.stderr}")
                os.replace(compiled, output)
    # A device-specific module isolates the upstream launcher's static SM count.
    return tvm_ffi.load_module(str(output))


def _workspace(
    device: torch.device,
    rows: int,
    *,
    fp4: bool = False,
    keys: int = 0,
) -> dict[str, torch.Tensor]:
    if not 0 <= keys <= 2**20:
        raise ValueError("LiteTopK recovery supports at most 1M gathered keys")
    rows = (rows + 7) // 8 * 8
    score_dtype = torch.bfloat16 if fp4 else torch.float32
    name = "fused_fp4" if fp4 else "fused_fp8"
    index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    key = (name, index, torch.cuda.current_stream(device).cuda_stream)
    old = _WORKSPACES.get(key)
    if (
        old is not None
        and old["counts"].numel() >= rows
        and old["recovery_scores"].shape[1] >= keys
    ):
        return old
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up LiteTopK on this stream before CUDA graph capture.")
    if old is not None:
        previous_rows = old["counts"].numel()
        rows = max(rows, 2 * previous_rows) if rows > previous_rows else previous_rows
        previous_keys = old["recovery_scores"].shape[1]
        # Geometric growth bounds graph-retained pools as contexts get longer.
        keys = (
            min(2**20, max(keys, 2 * previous_keys))
            if keys > previous_keys
            else previous_keys
        )
    sms = torch.cuda.get_device_properties(device).multi_processor_count

    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    workspace = {
        "values": empty((rows, _CAP), score_dtype),
        "indices": empty((rows, _CAP), torch.int32),
        "counts": empty(rows, torch.int32),
        "thresholds": empty(rows, torch.float32),
        "overflow": empty(rows, torch.int32),
        "samples": empty(rows, torch.int32),
        "counter": torch.zeros(
            1 if fp4 else max(rows // 2, 4096), dtype=torch.int32, device=device
        ),
    }
    # Per-CTA dense scratch is reused across failed query blocks, not per row
    # of the batch. Supported key lengths keep this allocation within 64 MiB.
    block_rows = 4 if fp4 else 8
    slots = min(
        rows, sms * block_rows, _RECOVERY_BYTES // max(1, keys * (2 if fp4 else 4))
    )
    slots = max(block_rows, slots // block_rows * block_rows)
    workspace["recovery_scores"] = empty((slots, keys), score_dtype)
    if not fp4:
        workspace["codes"] = (
            old["codes"] if old else empty(sms * 32 * 2 * 256 * 2, torch.int32)
        )
    if old is not None:
        _RETIRED.append(old)
    _WORKSPACES[key] = workspace
    return workspace


def reserve_workspace(
    device: torch.device,
    rows: int,
    *,
    fp4: bool = False,
    heads: int = 32,
    topk: int = 2048,
    weights_dtype: torch.dtype = torch.float32,
    keys: int = 0,
) -> None:
    """Reserve the fused LiteTopK scratch before vLLM sizes its KV cache."""
    from vllm import envs

    if (
        not envs.VLLM_OPT_USE_PREFILL_LITE_TOPK
        or heads not in (32, 64)
        or topk not in (512, 1024, 2048)
        or not 0 < keys <= 2**20
    ):
        return
    if weights_dtype != (torch.bfloat16 if fp4 else torch.float32):
        return
    if rows > 0 and is_supported(device):
        _workspace(device, rows, fp4=fp4, keys=keys)


def _pick_tail_chunks(blocks: int, sms: int, tiles: int) -> int:
    cost = 10 / max(tiles, 1)

    def duration(chunks: int) -> float:
        grid = min(sms, blocks * chunks)
        tail = blocks % grid
        units = (tail * chunks + grid - 1) // grid
        return blocks // grid * (1 + cost) + (
            units / chunks + units * cost if tail else 0
        )

    return min((1, 2, 4, 8, 16, 32), key=duration)


def can_use_litetopk(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    out: torch.Tensor,
    *,
    q_scale: torch.Tensor | None = None,
    dcp_world_size: int = 1,
) -> bool:
    """Metadata-only coverage check; never copies row bounds to the host."""
    fp4 = q_scale is not None
    if (
        dcp_world_size != 1
        or torch.are_deterministic_algorithms_enabled()
        or q.ndim != 3
        or k.ndim != 2
        or out.ndim != 2
    ):
        return False
    rows, heads, dim = q.shape
    keys = k.shape[0]
    topk = out.shape[1]
    if (
        not 0 < rows <= (2**31 - 1) // max(heads, 1)
        or not 0 < keys <= 2**20
        or heads not in (32, 64)
        or dim != (64 if fp4 else 128)
        or k.shape[1] != dim
        or weights.shape != (rows, heads)
        or k_scale.shape != (keys,)
        or starts.shape != (rows,)
        or ends.shape != (rows,)
        or out.shape[0] != rows
        or topk not in (512, 1024, 2048)
        or out.dtype != torch.int32
        or starts.dtype != torch.int32
        or ends.dtype != torch.int32
    ):
        return False
    if q_scale is not None:
        if (
            q.dtype != torch.int8
            or k.dtype != torch.int8
            or weights.dtype != torch.bfloat16
            or k_scale.dtype != torch.int32
            or q_scale.dtype != torch.int32
            or q_scale.shape != (rows, heads)
            or keys % 4
        ):
            return False
    elif (
        q.dtype != torch.float8_e4m3fn
        or k.dtype != torch.float8_e4m3fn
        or weights.dtype != torch.float32
        or k_scale.dtype != torch.float32
    ):
        return False
    operands = [q, k, k_scale, weights, starts, ends, out]
    if q_scale is not None:
        operands.append(q_scale)
    if not all(t.device == q.device and t.is_contiguous() for t in operands):
        return False
    if any(t.data_ptr() % 16 for t in (q, k, k_scale, weights, out)):
        return False
    if q_scale is not None and q_scale.data_ptr() % 16:
        return False
    return is_supported(q.device)


def fused_mqa_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    out: torch.Tensor,
    q_scale: torch.Tensor | None = None,
) -> bool:
    """Fused LiteTopK MQA scoring/filtering plus top-k (SGLang PR #47469).

    Enqueues persistent scoring/filtering, per-row candidate selection, and
    GPU-conditional recovery as three fixed launches. Returns True once all
    GPU work is enqueued; it does not read completion status on the host.
    FP4 requires existing BF16 weights, matching the original PR's dtype gate.
    Candidate overflow/underflow is repaired by a GPU-only rescan. A bounded
    dense scratch pool is reused by recovery CTAs; healthy rows are skipped.
    """
    rows, heads = q.shape[:2]
    fp4 = q_scale is not None
    if fp4 and weights.dtype != torch.bfloat16:
        raise ValueError(
            "LiteTopK FP4 requires BF16 weights; implicit casts are disabled"
        )
    with torch.accelerator.device_index(q.device.index):
        workspace = _workspace(q.device, rows, fp4=fp4, keys=k.shape[0])
        values, indices, counts, thresholds, overflow = (
            workspace[name][:rows]
            for name in ("values", "indices", "counts", "thresholds", "overflow")
        )
        topk = out.shape[1]
        kind = 2 if fp4 else 1
        producer_args: tuple[object, ...]
        if fp4:
            producer_args = (
                q,
                q_scale,
                k,
                k_scale,
                weights,
                starts,
                ends,
                values,
                indices,
                counts,
                overflow,
                thresholds,
                workspace["samples"][:rows],
                workspace["counter"],
                topk,
                0,
            )
        else:
            sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            blocks = (rows + 256 // heads - 1) // (256 // heads)
            chunks = _pick_tail_chunks(blocks, sms, k.shape[0] // 256)
            producer_args = (
                q,
                weights,
                k,
                k_scale,
                starts,
                ends,
                workspace["counter"],
                workspace["codes"],
                values,
                indices,
                counts,
                thresholds,
                overflow,
                topk,
                topk,
                0,
                chunks,
            )
        _load_module(kind, heads, topk, q.device.index).run(*producer_args, None, None)
        _load_module(4 if fp4 else 3, heads, topk, q.device.index).run(
            values, indices, counts, thresholds, None, out
        )
        _load_module(6 if fp4 else 5, heads, topk, q.device.index).run(
            *producer_args, workspace["recovery_scores"], out
        )
    return True


def try_litetopk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    out: torch.Tensor,
    *,
    max_seq_len: int,
    q_scale: torch.Tensor | None = None,
    dcp_world_size: int = 1,
) -> bool:
    """Launch fused LiteTopK with device-side recovery and no host result reads."""
    from vllm import envs

    if not envs.VLLM_OPT_USE_PREFILL_LITE_TOPK:
        return False
    if q.ndim != 3 or out.ndim != 2:
        return False
    minimum_keys = 24576 if q_scale is not None else 8 * out.shape[1]
    if min(max_seq_len, k.shape[0]) < minimum_keys:
        return False
    if q_scale is None and k_scale.dtype == torch.int32:
        from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
            fused_mqa_topk_key_scales,
        )

        # SM100 FP8 caches pack each power-of-two key scale as UE8M0 bytes.
        k_scale = fused_mqa_topk_key_scales(k_scale)
    if not can_use_litetopk(
        q,
        k,
        k_scale,
        weights,
        starts,
        ends,
        out,
        q_scale=q_scale,
        dcp_world_size=dcp_world_size,
    ):
        return False
    with torch.accelerator.device_index(q.device.index):
        # Keep vLLM's capture path unchanged, including first-use allocation/JIT.
        if torch.cuda.is_current_stream_capturing():
            return False
        fused_mqa_topk(q, k, k_scale, weights, starts, ends, out, q_scale)
        return True
