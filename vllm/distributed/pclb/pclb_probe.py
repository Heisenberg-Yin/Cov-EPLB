"""PCLB GPU-event stall probe (diagnostics only; enabled via VLLM_PCLB_STALL_PROBE=1).

Per prefill step it records two main-stream timing events (step span). On host-shift (triggered) steps
with mid-chunk lookahead it additionally records, all as CUDA timing events (zero host syncs in-step):
  * check_shift span on main stream (Stage-2 gate incl. 8-rank NVLink spin)
  * per checkpoint: post_moe(L_src) on main -> end of copy_stream lookahead work (GEMM + o1_plan [+ SM pull])
  * per target layer: main-stream arrival at the CE flag wait -> release (= true main-stream stall)
Results are harvested at the next step's begin (after vLLM's own per-step sync) and appended as CSV rows.
"""
from __future__ import annotations

import ctypes
import os
from typing import Any, Optional

import numpy as np
import torch


class PclbStallProbe:
    def __init__(self, rt: Any, out_dir: str) -> None:
        self.rt = rt
        nl = rt.NL
        n_ck = max(1, len(getattr(rt, "_mid_ckpts", [])))
        mk = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
        self.wa = [mk() for _ in range(nl)]
        self.wb = [mk() for _ in range(nl)]
        self.post = [mk() for _ in range(n_ck)]
        self.cdone = [mk() for _ in range(n_ck)]
        self.csa, self.csb = mk(), mk()
        self.s0, self.s1 = mk(), mk()
        self.active = False
        self.trig = False
        self.cs = False
        self.waited: list[int] = []
        self.ckpts: list[tuple[int, int, int]] = []
        self.meta: Optional[tuple] = None
        self.pending: Optional[tuple] = None
        self.step_buf: list[str] = []
        self.layer_buf: list[str] = []
        self._plan_view = None
        cp = getattr(rt, "ce_puller", None)
        if cp is not None and getattr(cp, "plan_host_addr", 0):
            self._plan_view = np.ctypeslib.as_array(
                (ctypes.c_int32 * cp.plan_total_i32).from_address(cp.plan_host_addr)
            )
            self._ce_plan_off = cp.ce_plan_off
        os.makedirs(out_dir, exist_ok=True)
        self.f_step = open(os.path.join(out_dir, f"steps_rank{rt.me}.csv"), "a", buffering=1 << 16)
        self.f_layer = open(os.path.join(out_dir, f"layers_rank{rt.me}.csv"), "a", buffering=1 << 16)
        if self.f_step.tell() == 0:
            self.f_step.write("n,tok,trig,gate,step_us,cs_us,n_wait,sum_wait_us,max_wait_us,n_copy_layers\n")
        if self.f_layer.tell() == 0:
            self.f_layer.write("n,layer,k,ckpt,nc,slack_us,wait_us,plan_us\n")
        self._n_harvest = 0

    # ---------------- in-step recording (no host sync) ----------------
    def begin(self, n: int, tok: int, trig: bool, ce_slot: int, main: torch.cuda.Stream) -> None:
        self.harvest()
        self.active = True
        self.trig = bool(trig)
        self.cs = False
        self.waited = []
        self.ckpts = []
        self.meta = (n, tok, int(trig), ce_slot)
        self.s0.record(main)

    def end(self, main: torch.cuda.Stream) -> None:
        if not self.active:
            return
        self.s1.record(main)
        self.pending = (self.meta, self.cs, list(self.waited), list(self.ckpts), self.trig)
        self.active = False

    # ---------------- harvest (after vLLM per-step sync) ----------------
    def harvest(self) -> None:
        p = self.pending
        if p is None:
            return
        self.pending = None
        (n, tok, trig, ce_slot), cs, waited, ckpts, trig_b = p
        try:
            self.s1.synchronize()
            step_us = self.s0.elapsed_time(self.s1) * 1e3
            cs_us = self.csa.elapsed_time(self.csb) * 1e3 if cs else -1.0
            gate = -1
            if trig_b and getattr(self.rt, "_mid_shift_flag", None) is not None and self.rt.mid_la:
                gate = int(self.rt._mid_shift_flag.item()) if self.rt.mid_sh_thr > 0.0 else 1
            l2ck = {}
            plan_us = {}
            for ck, l_lo, n_tgt in ckpts:
                plan_us[ck] = self.post[ck].elapsed_time(self.cdone[ck]) * 1e3
                for l in range(l_lo, l_lo + n_tgt):
                    l2ck[l] = (ck, l - l_lo)
            nl = self.rt.NL
            sum_w, max_w, n_copy = 0.0, 0.0, 0
            for l in waited:
                w = self.wa[l].elapsed_time(self.wb[l]) * 1e3
                ck, k = l2ck.get(l, (-1, -1))
                slack = self.post[ck].elapsed_time(self.wa[l]) * 1e3 if ck >= 0 else -1.0
                nc = -1
                if self._plan_view is not None:
                    base = self._ce_plan_off + (ce_slot * nl + l) * 8
                    nc = int(self._plan_view[base + 1] != 0) + int(self._plan_view[base + 5] != 0)
                    n_copy += int(nc > 0)
                sum_w += w
                max_w = max(max_w, w)
                self.layer_buf.append(
                    f"{n},{l},{k},{ck},{nc},{slack:.1f},{w:.1f},{plan_us.get(ck, -1.0):.1f}\n"
                )
            self.step_buf.append(
                f"{n},{tok},{trig},{gate},{step_us:.1f},{cs_us:.1f},{len(waited)},{sum_w:.1f},{max_w:.1f},{n_copy}\n"
            )
        except Exception as e:  # never break serving for a diagnostic
            self.step_buf.append(f"{n},{tok},{trig},-9,-1,-1,0,0,0,0  # probe_err {e!r}\n")
        self._n_harvest += 1
        if self._n_harvest % 50 == 0:
            self.flush()

    def flush(self) -> None:
        if self.step_buf:
            self.f_step.writelines(self.step_buf)
            self.step_buf.clear()
        if self.layer_buf:
            self.f_layer.writelines(self.layer_buf)
            self.layer_buf.clear()
        self.f_step.flush()
        self.f_layer.flush()
