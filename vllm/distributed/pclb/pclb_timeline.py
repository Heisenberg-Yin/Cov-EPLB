"""Zero-overhead optional multi-stream CUDA-Event timeline recorder for PCLB (SGLang & vLLM).

Records exact GPU timestamps (in microseconds relative to step start) across:
  - main_stream: board_step, Attention+AllReduce+Gate, plan_wait+la_solve, pull_stall,
                 route_kernel, LA/copy trigger gap, MoE Dispatch+GEMM+Combine
  - la_stream:   CUTLASS 2-SM lookahead GEMM, DualBand lookahead count (or main stream when LA is inline)
  - copy_stream: plan_kernel (incl. spin_us), NVLink weight pull (0/1/2 copies)

Static probe steps (env PCLB_TIMELINE_STEPS, default {8, 40, 120, 260}) fire on rank 0 only.
Dynamic probes can be armed at runtime via `arm()` (optionally on ALL ranks, with a tag) and can dump
per-layer logical routing histograms + physical slot counts for balance-quality analysis.
Zero allocation and zero synchronization on all non-probe steps.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

import torch


_DEFAULT_DIR = "/dev/shm/ziqi-megaflux-20261122/dsa_topk/bench_unified/timelines"


class PclbTimelineRecorder:
    def __init__(
        self,
        *,
        engine: str,
        rank: int,
        R: int,
        E: int,
        NL: int,
        early_pull: bool,
        rep_scale: int,
        pull_blocks: int,
        slot_bytes: int,
        dev: torch.device,
    ):
        self.rank = int(rank)
        self.NL = int(NL)
        self.dev = dev
        self.meta = dict(
            engine=engine,
            R=int(R),
            E=int(E),
            NL=int(NL),
            early_pull=bool(early_pull),
            rep_scale=int(rep_scale),
            pull_blocks=int(pull_blocks),
            slot_bytes=int(slot_bytes),
        )
        out_dir = os.environ.get("PCLB_TIMELINE_DIR", _DEFAULT_DIR).strip()
        steps_str = os.environ.get("PCLB_TIMELINE_STEPS", "8,40,120,260").strip()
        self.enabled = bool(out_dir)  # "off" only disables the static probe steps (dynamic arm() still works)
        self.out_dir = Path(out_dir) if self.enabled else None
        self.target_steps: set[int] = set()
        if self.enabled and self.rank == 0 and steps_str != "off":
            for s in steps_str.split(","):
                s = s.strip()
                if s.isdigit():
                    self.target_steps.add(int(s))
        self.dyn_steps: set[int] = set()
        self.dyn_tag = ""
        self.cfg_meta: dict = {}

        self.active = False
        self.cur_step = 0
        self.cur_tokens = 0
        self.cur_tag = ""
        self.stat_before: list[int] = [0] * 6
        self.m_hs_per_layer: list[int] = [0] * self.NL
        self.m_la_per_layer: list[int] = [0] * self.NL
        self.t_cpu_step0 = 0.0

        if not self.enabled:
            return

        mk = lambda: torch.cuda.Event(enable_timing=True)
        self.ev_step0 = mk()
        self.ev_begin_end = mk()
        self.m_pre_in = [mk() for _ in range(NL)]
        self.m_after_solve = [mk() for _ in range(NL)]
        self.m_after_wait = [mk() for _ in range(NL)]
        self.m_after_route = [mk() for _ in range(NL)]
        self.m_after_trig = [mk() for _ in range(NL)]
        self.m_post = [mk() for _ in range(NL)]

        self.la_s = [mk() for _ in range(NL)]
        self.la_g = [mk() for _ in range(NL)]
        self.la_e = [mk() for _ in range(NL)]
        self.la_rec = [False] * NL

        self.cp_s = [mk() for _ in range(NL)]
        self.cp_rec = [False] * NL
        self.rec_main = [False] * NL
        self.begin_rec = False

    def arm(self, steps: list[int], tag: str = "", all_ranks: bool = False) -> None:
        """Arm dynamic probe steps (absolute step indices). Non-zero ranks only arm if all_ranks."""
        if not self.enabled:
            return
        if self.rank != 0 and not all_ranks:
            self.dyn_steps = set()
            return
        self.dyn_steps = set(int(s) for s in steps)
        self.dyn_tag = str(tag or "")

    def maybe_start(self, step: int, num_tokens: int, jit_stat_dev: torch.Tensor, main_stream) -> bool:
        if not self.enabled:
            self.active = False
            return False
        is_dyn = step in self.dyn_steps
        if not is_dyn and step not in self.target_steps:
            self.active = False
            return False
        if is_dyn:
            self.dyn_steps.discard(step)
        self.cur_tag = self.dyn_tag if is_dyn else ""
        self.active = True
        self.cur_step = int(step)
        self.cur_tokens = int(num_tokens)
        self.t_cpu_step0 = time.perf_counter()
        self.stat_before = jit_stat_dev.cpu().tolist()[:6]
        for l in range(self.NL):
            self.la_rec[l] = False
            self.cp_rec[l] = False
            self.rec_main[l] = False
            self.m_hs_per_layer[l] = 0
            self.m_la_per_layer[l] = 0
        self.begin_rec = False
        self.ev_step0.record(main_stream)
        return True

    def mark_begin_end(self, main_stream) -> None:
        if not self.active:
            return
        self.ev_begin_end.record(main_stream)
        self.begin_rec = True

    def mark_pre_in(self, idx: int, m_hs: int, main_stream) -> None:
        if self.active:
            self.m_hs_per_layer[idx] = int(m_hs)
            self.m_pre_in[idx].record(main_stream)
            self.rec_main[idx] = True

    def mark_after_solve(self, idx: int, main_stream) -> None:
        if self.active:
            self.m_after_solve[idx].record(main_stream)

    def mark_after_wait(self, idx: int, main_stream) -> None:
        if self.active:
            self.m_after_wait[idx].record(main_stream)

    def mark_after_route(self, idx: int, main_stream) -> None:
        if self.active:
            self.m_after_route[idx].record(main_stream)

    def mark_all_pre(self, idx: int, m_hs: int, main_stream) -> None:
        """Static/oracle modes: record every pre-MoE main-stream mark at the same point."""
        if self.active:
            self.mark_pre_in(idx, m_hs, main_stream)
            self.m_after_solve[idx].record(main_stream)
            self.m_after_wait[idx].record(main_stream)
            self.m_after_route[idx].record(main_stream)
            self.m_after_trig[idx].record(main_stream)

    def mark_la_start(self, nxt: int, m_la: int, la_stream) -> None:
        if self.active:
            self.m_la_per_layer[nxt] = int(m_la)
            self.la_s[nxt].record(la_stream)
            self.la_rec[nxt] = True

    def mark_la_after_gemm(self, nxt: int, la_stream) -> None:
        if self.active:
            self.la_g[nxt].record(la_stream)

    def mark_la_end(self, nxt: int, la_stream) -> None:
        if self.active:
            self.la_e[nxt].record(la_stream)

    def mark_copy_start(self, nxt: int, copy_stream, post_evt=None, la_evt=None) -> None:
        if not self.active:
            return
        if post_evt is not None:
            copy_stream.wait_event(post_evt)
        if la_evt is not None:
            copy_stream.wait_event(la_evt)
        self.cp_s[nxt].record(copy_stream)
        self.cp_rec[nxt] = True

    def mark_after_trig(self, idx: int, main_stream) -> None:
        if self.active:
            self.m_after_trig[idx].record(main_stream)

    def mark_post(self, idx: int, main_stream) -> None:
        if self.active:
            self.m_post[idx].record(main_stream)

    def finish_and_dump(
        self,
        *,
        jit_plan_evt: list[torch.cuda.Event],
        jit_done_evt: list[torch.cuda.Event],
        jit_plan_dev: torch.Tensor,
        jit_stat_dev: torch.Tensor,
        hist_dev: Optional[torch.Tensor] = None,
        cnt_dev: Optional[torch.Tensor] = None,
        plan_valid: bool = True,
    ) -> Optional[str]:
        if not self.active:
            return None
        self.active = False
        try:
            torch.cuda.synchronize(self.dev)
            stat_after = jit_stat_dev.cpu().tolist()[:6]
            plan_cpu = jit_plan_dev.cpu().tolist() if plan_valid else []
            t0 = self.ev_step0
            us = lambda ev: round(float(t0.elapsed_time(ev)) * 1000.0, 2)

            layers = []
            for l in range(self.NL):
                if not self.rec_main[l]:
                    continue
                nc0 = int(plan_cpu[l * 8 + 1]) if (l * 8 + 1) < len(plan_cpu) else 0
                nc1 = int(plan_cpu[l * 8 + 5]) if (l * 8 + 5) < len(plan_cpu) else 0
                row = dict(
                    layer=l,
                    m_hs=self.m_hs_per_layer[l],
                    m_la=self.m_la_per_layer[l],
                    copies=nc0 + nc1,
                    m_pre_in=us(self.m_pre_in[l]),
                    m_after_solve=us(self.m_after_solve[l]),
                    m_after_wait=us(self.m_after_wait[l]),
                    m_after_route=us(self.m_after_route[l]),
                    m_after_trig=us(self.m_after_trig[l]),
                    m_post=us(self.m_post[l]),
                )
                if self.la_rec[l]:
                    row["la_start"] = us(self.la_s[l])
                    row["la_after_gemm"] = us(self.la_g[l])
                    row["la_end"] = us(self.la_e[l])
                if l == 0 and plan_valid and self.begin_rec:
                    row["cp_start"] = us(self.ev_begin_end)
                    row["cp_after_plan"] = us(jit_plan_evt[0])
                    row["cp_end"] = us(jit_done_evt[0])
                elif self.cp_rec[l]:
                    row["cp_start"] = us(self.cp_s[l])
                    row["cp_after_plan"] = us(jit_plan_evt[l])
                    row["cp_end"] = us(jit_done_evt[l])
                layers.append(row)

            payload = dict(
                meta=dict(self.meta, **self.cfg_meta),
                rank=self.rank,
                tag=self.cur_tag,
                step=self.cur_step,
                num_tokens=self.cur_tokens,
                begin_end_us=us(self.ev_begin_end) if self.begin_rec else (layers[0]["m_pre_in"] if layers else 0.0),
                step_total_us=layers[-1]["m_post"] if layers else 0.0,
                stat_delta=[stat_after[i] - self.stat_before[i] for i in range(6)],
                stat_total=stat_after,
                layers=layers,
            )
            if hist_dev is not None:
                payload["hist"] = hist_dev.cpu().tolist()
            if cnt_dev is not None:
                payload["cnt"] = cnt_dev.cpu().tolist()
            assert self.out_dir is not None
            self.out_dir.mkdir(parents=True, exist_ok=True)
            if self.cur_tag:
                fn = f"{self.meta['engine']}_{self.cur_tag}_r{self.rank}_step{self.cur_step}.json"
            else:
                fn = f"{self.meta['engine']}_R{self.meta['R']}_E{self.meta['E']}_ep{int(self.meta['early_pull'])}_step{self.cur_step}.json"
            out_p = self.out_dir / fn
            tmp_p = self.out_dir / (fn + ".tmp")
            tmp_p.write_text(json.dumps(payload, indent=1))
            os.replace(tmp_p, out_p)
            if self.rank == 0:
                print(
                    f"PCLB TIMELINE DUMPED: {out_p} (step={self.cur_step} tok={self.cur_tokens} "
                    f"total={payload['step_total_us']/1000:.2f}ms delta_stat={payload['stat_delta']})",
                    flush=True,
                )
            return str(out_p)
        except Exception as ex:
            print(f"PCLB TIMELINE DUMP WARN rank={self.rank}: {type(ex).__name__}: {ex}", flush=True)
            return None
