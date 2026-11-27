"""Pure CUDA VMM (cuMemCreate / FABRIC / POSIX-FD / cuMemMap / cuMemSetAccess) peer memory
for PCLB across both vLLM and SGLang.

Replaces legacy `cudaDeviceEnablePeerAccess` + `cudaIpcOpenMemHandle` completely:
  - ZERO peer Primary CUDA Contexts (eliminates 7 x 618 MiB = 4.3 GiB VRAM overhead per GPU
    and eliminates the 8x8=64 duplicate process rows in `nvidia-smi`!).
  - 100% identical NVLink direct load/store (`uint4`, `ld.acquire.sys`, `st.release.sys`)
    bandwidth and latency.
  - Works regardless of `PYTORCH_CUDA_ALLOC_CONF` (`expandable_segments:False` or `True`):
    if a tensor is not already exportable VMM, migrates its storage in-place one layer at a
    time into a compact 1-slab-per-layer VMM allocation (zero extra steady-state VRAM).
"""
from __future__ import annotations

import atexit
import gc
import logging
import os
import time
from typing import Any, List, Tuple

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.utils.cuda_vmm_utils import (
    _get_cuda_driver,
    align_up,
    check_drv,
    exchange_shareable_handles,
    get_allocation_granularity,
    import_and_map_alloc,
    make_device_allocation_prop,
    make_rw_access_desc,
    tensor_from_pointer,
)

logger = logging.getLogger("pclb.vmm")

_TENSOR_ALIGN = 256


class _VmmLocalAlloc:
    """Owns one local CUDA VMM physical allocation + local VA mapping."""

    def __init__(self, device_id: int, nbytes: int):
        drv = _get_cuda_driver()
        self.device_id = int(device_id)
        self.prop = make_device_allocation_prop(self.device_id, handle_types="auto", gpu_direct_rdma=False)
        gran = get_allocation_granularity(self.prop)
        self.alloc_size = align_up(max(int(nbytes), 1), gran)
        self.handle = check_drv(drv.cuMemCreate(self.alloc_size, self.prop, 0), "cuMemCreate")
        self.va = int(check_drv(drv.cuMemAddressReserve(self.alloc_size, gran, 0, 0), "cuMemAddressReserve(local)"))
        check_drv(drv.cuMemMap(self.va, self.alloc_size, 0, self.handle, 0), "cuMemMap(local)")
        access = make_rw_access_desc(self.device_id)
        check_drv(drv.cuMemSetAccess(self.va, self.alloc_size, [access], 1), "cuMemSetAccess(local)")
        self._closed = False

    def as_u8_tensor(self, nbytes: int | None = None) -> torch.Tensor:
        nb = self.alloc_size if nbytes is None else int(nbytes)
        return tensor_from_pointer(self.va, nb, shape=(nb,), dtype=torch.uint8, device_id=self.device_id)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            drv = _get_cuda_driver()
            drv.cuMemUnmap(self.va, self.alloc_size)
            drv.cuMemAddressFree(self.va, self.alloc_size)
            drv.cuMemRelease(self.handle)
        except Exception:
            pass


class VmmSymmSlab:
    """Pure CUDA VMM symmetric buffer across EP ranks (zero peer CUDA contexts)."""

    def __init__(self, grp_cpu, dev: torch.device, nbytes: int, me: int, R: int):
        self.nbytes = int(nbytes)
        self.me = int(me)
        self.R = int(R)
        self.device_id = int(dev.index if dev.index is not None else torch.cuda.current_device())

        self._local_alloc = _VmmLocalAlloc(self.device_id, self.nbytes)
        self.local = self._local_alloc.as_u8_tensor(self.nbytes)
        self.local.zero_()
        torch.cuda.synchronize(dev)

        alloc_sizes = [None] * self.R
        dist.all_gather_object(alloc_sizes, int(self._local_alloc.alloc_size), group=grp_cpu)

        use_fabric, peer_handles = exchange_shareable_handles(
            [self._local_alloc.handle], grp_cpu, self.me, self.R
        )
        self._peer_vas: List[Tuple[int, int]] = []
        self.ptrs: List[int] = [0] * self.R
        try:
            for r in range(self.R):
                if r == self.me:
                    self.ptrs[r] = int(self._local_alloc.va)
                else:
                    h = peer_handles[(r, 0)]
                    va = import_and_map_alloc(
                        h if use_fabric else None,
                        None if use_fabric else h,
                        int(alloc_sizes[r]),
                        self.device_id,
                        use_fabric=use_fabric,
                        peer_rank=r,
                    )
                    self._peer_vas.append((va, int(alloc_sizes[r])))
                    self.ptrs[r] = va
        finally:
            if not use_fabric:
                for fd in peer_handles.values():
                    try:
                        os.close(fd)
                    except OSError:
                        pass

        self.slabs = [
            self.local
            if r == self.me
            else tensor_from_pointer(
                self.ptrs[r], self.nbytes, shape=(self.nbytes,), dtype=torch.uint8, device_id=self.device_id
            )
            for r in range(self.R)
        ]
        self._closed = False
        atexit.register(self.close)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            drv = _get_cuda_driver()
            for va, sz in self._peer_vas:
                drv.cuMemUnmap(va, sz)
                drv.cuMemAddressFree(va, sz)
        except Exception:
            pass
        self._peer_vas.clear()
        self._local_alloc.close()


class VmmPeerWeightsOwner:
    """Owns per-layer local VMM weight slabs and peer VMM mappings until process exit."""

    def __init__(self, local_allocs: List[_VmmLocalAlloc], peer_vas: List[Tuple[int, int]]):
        self._local_allocs = local_allocs
        self._peer_vas = peer_vas
        self._closed = False
        atexit.register(self.close)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            drv = _get_cuda_driver()
            for va, sz in self._peer_vas:
                drv.cuMemUnmap(va, sz)
                drv.cuMemAddressFree(va, sz)
        except Exception:
            pass
        self._peer_vas.clear()
        for alloc in self._local_allocs:
            alloc.close()
        self._local_allocs.clear()


def _is_dense_inner(t: torch.Tensor) -> bool:
    """True if t is non-overlapping and dense in some dimension order (row-major or MN-major)."""
    expect = 1
    for st, sz in sorted((st, sz) for st, sz in zip(t.stride(), t.shape) if sz > 1):
        if st != expect:
            return False
        expect *= sz
    return True


def collect_storage_aliases(
    primaries: List[torch.Tensor], roots: List[Any], max_depth: int = 4
) -> List[List[torch.Tensor]]:
    """Find all CUDA Tensor/Parameter aliases in `roots` sharing `untyped_storage()` with `primaries`."""
    stor_map: dict[int, List[int]] = {}
    primary_ids = {id(w) for w in primaries}
    for t, w in enumerate(primaries):
        if w.is_cuda:
            stor_map.setdefault(int(w.untyped_storage().data_ptr()), []).append(t)
    out: List[List[torch.Tensor]] = [[] for _ in primaries]
    seen_obj: set[int] = set()
    seen_al: List[set[int]] = [set() for _ in primaries]

    def _visit(obj: Any, depth: int) -> None:
        if obj is None or depth > max_depth:
            return
        oid = id(obj)
        if isinstance(obj, torch.Tensor):
            if oid in primary_ids:
                return
            if obj.is_cuda and obj.numel() > 0:
                sp = int(obj.untyped_storage().data_ptr())
                idxs = stor_map.get(sp)
                if idxs:
                    for t in idxs:
                        if oid not in seen_al[t]:
                            seen_al[t].add(oid)
                            out[t].append(obj)
            return
        if oid in seen_obj:
            return
        seen_obj.add(oid)
        if isinstance(obj, torch.nn.Module):
            for m in obj.modules():
                mid = id(m)
                if mid != oid and mid in seen_obj:
                    continue
                seen_obj.add(mid)
                for p in m._parameters.values():
                    if p is not None:
                        _visit(p, depth + 1)
                for b in m._buffers.values():
                    if b is not None:
                        _visit(b, depth + 1)
                for k, v in vars(m).items():
                    if k not in ("_parameters", "_buffers", "_modules"):
                        _visit(v, depth + 1)
        elif isinstance(obj, (list, tuple, set)):
            for x in obj:
                _visit(x, depth + 1)
        elif isinstance(obj, dict):
            for v in obj.values():
                _visit(v, depth + 1)

    for r in roots:
        _visit(r, 0)
    return out


def setup_vmm_peer_weights(
    grp_cpu,
    me: int,
    R: int,
    weight_lists: List[List[torch.Tensor]],
    keep_alive: list,
    *,
    dev: torch.device | None = None,
    routed_lp: int | None = None,
    extra_aliases: List[List[List[torch.Tensor]]] | None = None,
) -> Tuple[np.ndarray, List[List[torch.Tensor]]]:
    """Migrate each layer's MoE weight tensors in-place into one compact VMM slab per layer
    (zero steady-state extra VRAM, zero peer CUDA contexts!) and map all peers' slabs into
    this rank's VA space via CUDA VMM (FABRIC or POSIX-FD).

    Supports both row-major contiguous tensors and MN-major/UTCCP dense-slot tensors
    (preserves exact shape and strides). Optionally rebinds extra Python tensor views
    (`extra_aliases[l][t]`) that share storage with `weight_lists[l][t]`.

    Args:
        weight_lists: [NL][NT] list of live slot-major dense MoE weight tensors/Parameters `[LP_full, ...]`.
        routed_lp: optional routed slot count (<= LP_full) for `raw_views` when trailing slots are fused shared experts.
        extra_aliases: optional `[NL][NT]` list of extra Tensor objects aliasing each weight's storage.
    Returns:
        (m_ptrs, raw_views):
          - m_ptrs: int64 numpy array `[NL, R, NT]` of peer base pointers for slot 0.
          - raw_views: `[NL][NT]` updated uint8 `[LP_view, row_bytes]` views backed by VMM.
    """
    t0 = time.perf_counter()
    nl = len(weight_lists)
    nt = len(weight_lists[0])
    if dev is None:
        dev = weight_lists[0][0].device
    device_id = int(dev.index if dev.index is not None else torch.cuda.current_device())
    alloc_before = int(torch.cuda.memory_allocated(dev))
    vmm_total_bytes = 0
    n_aliases_rebound = 0

    local_allocs: List[_VmmLocalAlloc] = []
    layer_offsets: List[List[int]] = []
    raw_views: List[List[torch.Tensor]] = []

    for l in range(nl):
        w_l = weight_lists[l]
        offs: List[int] = []
        cursor = 0
        sizes: List[int] = []
        for t in range(nt):
            w = w_l[t]
            n_el0 = w[0].numel()
            assert w.stride(0) == n_el0 and _is_dense_inner(w[0]), (
                f"VMM peer weight l={l} t={t} not dense per slot: shape={tuple(w.shape)} stride={w.stride()}"
            )
            nb = w.numel() * w.element_size()
            offs.append(cursor)
            sizes.append(nb)
            cursor = align_up(cursor + nb, _TENSOR_ALIGN)

        l_alloc0 = int(torch.cuda.memory_allocated(dev))
        l_res0 = int(torch.cuda.memory_reserved(dev))
        l_free0 = int(torch.cuda.mem_get_info(dev)[0])
        alloc = _VmmLocalAlloc(device_id, cursor)
        vmm_total_bytes += int(alloc.alloc_size)
        slab_u8 = alloc.as_u8_tensor(cursor)
        slab_stor = slab_u8.untyped_storage()
        views_l: List[torch.Tensor] = []
        orig_stor_info: dict[int, Tuple[int, int, int]] = {}
        for t in range(nt):
            w = w_l[t]
            lp_full = int(w.shape[0])
            lp_view = lp_full if routed_lp is None else int(routed_lp)
            nb = sizes[t]
            row_nb = nb // lp_full
            off = offs[t]
            orig_base_byte_off = w.storage_offset() * w.element_size()
            orig_stor_ptr = int(w.untyped_storage().data_ptr())
            orig_stor_info[orig_stor_ptr] = (off, nb, orig_base_byte_off)
            dst_u8 = slab_u8[off : off + nb]
            src_u8 = torch.empty(0, dtype=torch.uint8, device=w.device)
            src_u8.set_(w.untyped_storage(), orig_base_byte_off, (nb,), (1,))
            dst_u8.copy_(src_u8)
            # Rebind parameter/tensor directly under torch.no_grad() (NEVER via w.data, which
            # creates a temporary TensorImpl and leaves `w` pinned to the old PyTorch storage!).
            with torch.no_grad():
                w.set_(
                    slab_stor,
                    off // w.element_size(),
                    tuple(w.shape),
                    tuple(w.stride()),
                )
            assert w.data_ptr() == alloc.va + off, (
                f"VMM rebind pointer mismatch l={l} t={t}: {w.data_ptr()} != {alloc.va + off}"
            )
            if extra_aliases is not None:
                for al in extra_aliases[l][t]:
                    if al is w or not al.is_cuda:
                        continue
                    if int(al.untyped_storage().data_ptr()) != orig_stor_ptr:
                        continue
                    rel_byte_off = al.storage_offset() * al.element_size() - orig_base_byte_off
                    if rel_byte_off < 0 or rel_byte_off >= nb or (off + rel_byte_off) % al.element_size() != 0:
                        continue
                    with torch.no_grad():
                        al.set_(
                            slab_stor,
                            (off + rel_byte_off) // al.element_size(),
                            tuple(al.shape),
                            tuple(al.stride()),
                        )
                    assert al.data_ptr() == alloc.va + off + rel_byte_off, (
                        f"VMM alias rebind mismatch l={l} t={t}: {al.data_ptr()} != {alloc.va + off + rel_byte_off}"
                    )
                    n_aliases_rebound += 1
            views_l.append(dst_u8[: lp_view * row_nb].view(lp_view, row_nb))

        local_allocs.append(alloc)
        layer_offsets.append(offs)
        raw_views.append(views_l)
        # Release old PyTorch caching-allocator blocks EVERY layer so peak extra VRAM is <= 1 layer!
        del src_u8, dst_u8, slab_u8
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()

        l_alloc1 = int(torch.cuda.memory_allocated(dev))
        n_healed = 0
        if cursor > (64 << 20) and l_alloc1 > l_alloc0 - (cursor // 2):
            # Auto-heal: scan process for any hidden Tensor alias still pinning old PyTorch storage!
            gc.collect()
            for obj in gc.get_objects():
                try:
                    if not isinstance(obj, torch.Tensor) or not obj.is_cuda or obj.numel() == 0:
                        continue
                    sp = int(obj.untyped_storage().data_ptr())
                    info = orig_stor_info.get(sp)
                    if info is None:
                        continue
                    off_i, nb_i, base_i = info
                    rel_i = obj.storage_offset() * obj.element_size() - base_i
                    if rel_i < 0 or rel_i >= nb_i or (off_i + rel_i) % obj.element_size() != 0:
                        continue
                    with torch.no_grad():
                        obj.set_(slab_stor, (off_i + rel_i) // obj.element_size(), tuple(obj.shape), tuple(obj.stride()))
                    n_healed += 1
                    n_aliases_rebound += 1
                except Exception:
                    continue
            del obj
            gc.collect()
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            l_alloc1 = int(torch.cuda.memory_allocated(dev))
        del slab_stor
        if me == 0 and (l == 0 or n_healed > 0):
            l_res1 = int(torch.cuda.memory_reserved(dev))
            l_free1 = int(torch.cuda.mem_get_info(dev)[0])
            print(
                f"PCLB Pure-VMM L{l}: slab={alloc.alloc_size/1e9:.2f}GB alloc={l_alloc0/1e9:.2f}->{l_alloc1/1e9:.2f}GB "
                f"res={l_res0/1e9:.2f}->{l_res1/1e9:.2f}GB drv_free={l_free0/1e9:.2f}->{l_free1/1e9:.2f}GB "
                f"healed={n_healed} conf=({os.environ.get('PYTORCH_CUDA_ALLOC_CONF','')}|{os.environ.get('PYTORCH_ALLOC_CONF','')})",
                flush=True,
            )

    alloc_after = int(torch.cuda.memory_allocated(dev))
    freed_gb = (alloc_before - alloc_after) / (1024.0**3)
    vmm_gb = vmm_total_bytes / (1024.0**3)

    # Exchange per-layer VMM slab sizes + offsets + shareable handles
    local_meta = [(int(a.alloc_size), list(layer_offsets[l])) for l, a in enumerate(local_allocs)]
    all_meta = [None] * R
    dist.all_gather_object(all_meta, local_meta, group=grp_cpu)

    use_fabric, peer_handles = exchange_shareable_handles(
        [a.handle for a in local_allocs], grp_cpu, me, R
    )

    m_ptrs = np.empty((nl, R, nt), dtype=np.int64)
    peer_vas: List[Tuple[int, int]] = []
    try:
        for r in range(R):
            meta_r = all_meta[r]
            if r == me:
                for l in range(nl):
                    va = local_allocs[l].va
                    offs = layer_offsets[l]
                    for t in range(nt):
                        m_ptrs[l, r, t] = va + offs[t]
            else:
                for l in range(nl):
                    alloc_sz, offs = meta_r[l]
                    h = peer_handles[(r, l)]
                    va = import_and_map_alloc(
                        h if use_fabric else None,
                        None if use_fabric else h,
                        int(alloc_sz),
                        device_id,
                        use_fabric=use_fabric,
                        peer_rank=r,
                    )
                    peer_vas.append((va, int(alloc_sz)))
                    for t in range(nt):
                        m_ptrs[l, r, t] = va + offs[t]
    finally:
        if not use_fabric:
            for fd in peer_handles.values():
                try:
                    os.close(fd)
                except OSError:
                    pass

    owner = VmmPeerWeightsOwner(local_allocs, peer_vas)
    keep_alive.append(owner)
    if me == 0:
        msg = (
            f"PCLB Pure-VMM peer weights ready: NL={nl} NT={nt} R={R} "
            f"transport={'FABRIC' if use_fabric else 'POSIX_FD'} aliases={n_aliases_rebound} "
            f"vmm={vmm_gb:.2f}GiB pt_alloc={alloc_before/(1024.0**3):.2f}->{alloc_after/(1024.0**3):.2f}GiB "
            f"(freed={freed_gb:.2f}GiB) (0 peer CUDA contexts!) in {time.perf_counter()-t0:.2f}s"
        )
        logger.info("%s", msg)
        print(msg, flush=True)
        if vmm_gb > 0.5 and freed_gb < 0.85 * vmm_gb:
            logger.warning(
                "PCLB Pure-VMM WARNING: only freed %.2fGiB of %.2fGiB old PyTorch weights — check dangling tensor aliases!",
                freed_gb, vmm_gb,
            )
    return m_ptrs, raw_views
