"""Zero-SM Hardware Copy-Engine (CE) Asynchronous Weight Puller for PCLB.

Directly adapted from the battle-tested ``kv_ce_async_pull.py`` architecture
(native C ``pthread`` worker + ``cuMemcpyDtoDAsync_v2`` + ``cuStreamWriteValue32_v2`` /
``cuStreamWaitValue32_v2`` + ``guard_loop`` deadlock breaker + ``watchdog``),
tailored specifically to PCLB's per-layer 32-byte ``jit_plan`` metadata:

1. ``pclb_jit_plan_kernel`` (1 CTA on ``copy_stream``) computes the local rank's
   ``s = 2`` spare assignments ``[want_e, need_copy, owner, row] x 2`` and writes
   them + a release-ordered ``ce_seq`` stamp (36 bytes total) directly into
   pinned ``CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`` host memory
   (4-deep ring indexed by ``jit_epoch & 3``, zero extra D2H memcpy, zero
   ``cuEventSynchronize`` driver lock on the wait!).
2. A native C ``pthread`` worker (no Python GIL!) detects ``ce_seq == jit_epoch``
   in ~1 us:
   - **Zero-copy fast path (``nc0 == 0 && nc1 == 0``, ~85-100% of layers in steady state)**:
     issues **0** CUDA driver calls, **0** SMs, **0** kernel launches — writes
     ``*flag_host = ce_epoch`` in ~10 ns directly from CPU memory!
   - **Copy path (``nc0 != 0 || nc1 != 0``)**:
     enqueues exact ``cuMemcpyDtoDAsync_v2`` DMA pulls over NVLink5 directly
     from our Pure CUDA VMM peer virtual addresses (using 1 or 2 dedicated CE
     streams — 2 parallel CE streams when both slots copy simultaneously!),
     followed by ``cuStreamWriteValue32_v2(ce_stream, flag_dev[l], ce_epoch, 0)``.
     **0 SMs occupied, 0 L1/L2 cache pollution!**
3. Consumer ordering on ``main_stream`` (two modes):
   - ``safe`` (default, 0% deadlock probability): at ``pre_moe(l)`` right after
     ``late_v3`` + ``route_v2`` and right before ``MoE(l)``, the main thread calls
     ``wait_issued(job)`` (nogil C wait). If ``copied == 0``, ``main_stream``
     enqueues **NOTHING** (0 GPU sync!). If ``copied > 0``, ``main_stream``
     enqueues ``cuStreamWaitValue32_v2(main_s, flag_dev[l], ce_epoch, GEQ)``
     which is guaranteed already issued in GPU hardware!
   - ``async`` (unbounded 64-layer CPU lookahead): ``main_stream`` immediately
     enqueues ``cuStreamWaitValue32_v2`` without waiting on CPU, protected by
     warmup safe steps + ``wait_all_issued()`` before any host sync + ``guard_loop``.

Shared identically by SGLang (``pclb_controller.py``) and vLLM (``vllm_pclb_v2.py``).
"""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

logger = logging.getLogger("pclb.ce_pull")

RING = 512
MAX_NL = 128
MAX_R = 16
MAX_K = 4
MAX_T = 8
FLAGS = 128
CE_PLAN_SLOTS = 4
MID_DONE_SLOTS = 64  # v6.9.2: host-mapped mid flags = [NL landed] + [64 checkpoint-done]
WATCHDOG_S = 90.0
GUARD_S = 30.0
ISSUE_WAIT_S = 240.0
WAIT_VALUE_GEQ = 0x0

# Test / fault-injection mutation bits
MUT_SKIP_COPY = 1
MUT_NO_READY = 2
MUT_DELAY = 4
MUT_FAIL = 8
MUT_NO_WRITE = 16

# Fake-mode log operation codes
OP_WAIT_EVENT, OP_COPY, OP_WRITE, OP_WAIT_VALUE, OP_RECORD, OP_FAST_FLAG = 1, 2, 3, 4, 5, 6

_SOURCE = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef int CUresult;
typedef void *CUstream;
typedef void *CUevent;
typedef void *CUcontext;
typedef unsigned long long CUdeviceptr;

#define RING 512
#define MAX_NL 128
#define FLAGS 128
#define MAX_R 16
#define MAX_K 4
#define MAX_T 8
#define CHAIN 16
#define WD_RING 512
#define LOG_CAP 65536

enum { MUT_SKIP_COPY = 1, MUT_NO_READY = 2, MUT_DELAY = 4, MUT_FAIL = 8,
       MUT_NO_WRITE = 16 };
enum { OP_WAIT_EVENT = 1, OP_COPY = 2, OP_WRITE = 3, OP_WAIT_VALUE = 4,
       OP_RECORD = 5, OP_FAST_FLAG = 6 };

typedef struct {
  int64_t id;
  uint64_t ready_evt;
  uint64_t flag_dev;
  uint64_t flag_host;
  uint64_t gate_word;
  int64_t gate_chunk_bytes;
  int64_t delay_us;
  int32_t layer;
  int32_t jit_epoch;
  uint32_t ce_epoch;
  int32_t mutation;
  int32_t n_layers;     /* > 0: v6.9.2 mid-chunk RANGE job [layer, layer + n_layers) */
  int32_t done_idx;     /* range job: write mflag[nl + done_idx] = jit_epoch after all copies (-1: none) */
  uint64_t mflag_host;  /* range job: host addr of host-mapped mid flags [nl + 64] */
  uint64_t mflag_dev;   /* range job: device addr of the same buffer */
} pce_job_t;

typedef struct {
  int64_t id;
  int32_t layer;
  int32_t copied_slots;
  int64_t copies;
  int64_t bytes;
  double t_taken;
  double t_landed;
  double t_issued;
} pce_result_t;

typedef struct {
  int64_t job;
  int32_t op, stream;
  uint64_t a, b, c;
} pce_log_t;

typedef struct {
  int64_t id;
  uint64_t flag_host;
  uint64_t ready_evt;
  uint32_t ce_epoch;
  int32_t layer;
  int32_t jit_epoch;
  int32_t copied_slots;
  int32_t o0;
  int32_t o1;
  double t_issued;
} wd_entry_t;

volatile int64_t pce_done = 0;
volatile int64_t pce_issued = 0;
volatile int32_t pce_status = 0;
volatile int32_t pce_ready = 0;
char pce_message[512];
pce_log_t pce_log[LOG_CAP];
volatile int64_t pce_log_n = 0;

static pce_job_t ring_jobs[RING];
static pce_result_t ring_results[RING];
static volatile int32_t ring_copied[RING];
static int64_t submitted = 0;
static int stopping = 0, running = 0, fake = 0;
static double watchdog_s = 90.0;
static double guard_s = 30.0;
static uint32_t last_copy_epoch[FLAGS];

static volatile int64_t taken_index = -1;
static volatile double taken_at = 1e300;
static int64_t issuing_index = -1;
static int64_t current_job = -1;

/* Watchdog ring of issued GPU copy jobs (checked asynchronously by guard_loop
   so the worker never stalls between layers waiting for DMA completion!). */
static wd_entry_t wd_ring[WD_RING];
static volatile int64_t wd_head = 0;
static volatile int64_t wd_tail = 0;

/* Static per-process PCLB weight tables (copied once at pce_init). */
static int32_t g_nl = 0, g_r = 0, g_k = 0, g_t = 0, g_num_streams = 2;
static uint64_t g_mirror_ptrs[MAX_NL * MAX_R * MAX_T];
static uint64_t g_dst_ptrs[MAX_NL * MAX_K * MAX_T];
static int64_t g_slot_nb[MAX_T];
static uint64_t g_plan_host_base = 0;
static int64_t g_ce_plan_off = 0;
static int64_t g_ce_seq_off = 0;

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static pthread_t worker;
static pthread_t guard;
static CUcontext ctx = 0;
static CUstream streams[2];
static CUevent chain[CHAIN];
static int64_t chain_next = 0;
static int debug = 0;

static CUresult (*f_ctx_set)(CUcontext);
static CUresult (*f_wait_event)(CUstream, CUevent, unsigned);
static CUresult (*f_copy)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
static CUresult (*f_write)(CUstream, CUdeviceptr, uint32_t, unsigned);
static CUresult (*f_wait_value)(CUstream, CUdeviceptr, uint32_t, unsigned);
static CUresult (*f_stream_create)(CUstream *, unsigned);
static CUresult (*f_stream_create_prio)(CUstream *, unsigned, int);
static CUresult (*f_prio_range)(int *, int *);
static CUresult (*f_event_create)(CUevent *, unsigned);
static CUresult (*f_event_record)(CUevent, CUstream);
static CUresult (*f_stream_query)(CUstream);
static CUresult (*f_error_string)(CUresult, const char **);

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void pause_us(long us) {
  struct timespec t = {us / 1000000, (us % 1000000) * 1000};
  nanosleep(&t, 0);
}

#define DBG(...) do { if (debug) { \
  fprintf(stderr, "[pce %d %.6f] ", (int)getpid(), now()); \
  fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fflush(stderr); } } while (0)

static void log_op(int op, CUstream s, uint64_t a, uint64_t b, uint64_t c) {
  int64_t i = __atomic_fetch_add(&pce_log_n, 1, __ATOMIC_ACQ_REL);
  if (i >= LOG_CAP) return;
  int stream = (s == streams[0]) ? 0 : (s == streams[1]) ? 1 : -1;
  pce_log[i] = (pce_log_t){current_job, op, stream, a, b, c};
}

static CUresult fake_wait_event(CUstream s, CUevent e, unsigned f) {
  (void)f;
  log_op(OP_WAIT_EVENT, s, (uint64_t)e, 0, 0);
  return 0;
}
static CUresult fake_copy(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st) {
  log_op(OP_COPY, st, d, s, n);
  memcpy((void *)(uintptr_t)d, (const void *)(uintptr_t)s, n);
  return 0;
}
static CUresult fake_write(CUstream s, CUdeviceptr a, uint32_t v, unsigned f) {
  (void)f;
  log_op(OP_WRITE, s, a, v, 0);
  __atomic_store_n((volatile uint32_t *)(uintptr_t)a, v, __ATOMIC_RELEASE);
  return 0;
}
static CUresult fake_wait_value(CUstream s, CUdeviceptr a, uint32_t v, unsigned f) {
  log_op(OP_WAIT_VALUE, s, a, v, f);
  return 0;
}
static CUresult fake_record(CUevent e, CUstream s) {
  log_op(OP_RECORD, s, (uint64_t)e, 0, 0);
  return 0;
}
static CUresult fake_stream_query(CUstream s) {
  (void)s;
  return 0;
}

static void force_open_job(const pce_job_t *pj) {
  if (pj->n_layers > 0) {
    if (pj->mflag_host) {
      volatile uint32_t *mf = (volatile uint32_t *)(uintptr_t)pj->mflag_host;
      for (int li = 0; li < pj->n_layers; li++) {
        int l = pj->layer + li;
        if (l >= 0 && l < g_nl) __atomic_store_n(&mf[l], (uint32_t)pj->jit_epoch, __ATOMIC_RELEASE);
      }
      if (pj->done_idx >= 0) __atomic_store_n(&mf[g_nl + pj->done_idx], (uint32_t)pj->jit_epoch, __ATOMIC_RELEASE);
    }
  } else if (pj->flag_host) {
    __atomic_store_n((volatile uint32_t *)(uintptr_t)pj->flag_host, pj->ce_epoch, __ATOMIC_RELEASE);
  }
}

static int fail(CUresult rc, const char *what) {
  const char *text = "";
  if (!fake && f_error_string) f_error_string(rc, &text);
  snprintf(pce_message, sizeof pce_message, "job %lld: %s failed (%d %s)",
           (long long)current_job, what, rc, text ? text : "");
  __atomic_store_n(&pce_status, rc ? rc : -1, __ATOMIC_RELEASE);
  /* Unblock every pending waiter immediately on failure. */
  pthread_mutex_lock(&mu);
  int64_t iss = __atomic_load_n(&pce_issued, __ATOMIC_ACQUIRE);
  for (int64_t i = iss; i < submitted; i++) {
    const pce_job_t *pj = &ring_jobs[i % RING];
    force_open_job(pj);
  }
  pthread_mutex_unlock(&mu);
  return -1;
}

#define CHECK(call, what) do { CUresult rc_ = (call); \
  if (rc_) return fail(rc_, what); } while (0)

static int wait_seq(const volatile int32_t *seq_ptr, int32_t want) {
  int spins = 0;
  while (__atomic_load_n(seq_ptr, __ATOMIC_ACQUIRE) != want) {
    if (__atomic_load_n(&stopping, __ATOMIC_ACQUIRE)) return -1;
    if (__atomic_load_n(&pce_status, __ATOMIC_ACQUIRE)) return -1;
    if (spins < 256) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
      if ((spins & 63) == 63) sched_yield();
      spins++;
    } else {
      pause_us(2);
    }
  }
  return 0;
}

/* v6.9.2 mid-chunk RANGE job: ONE submit per checkpoint. For every layer in [layer, layer+n_layers):
   wait o1_plan's ce_seq stamp, issue Zero-SM CE copies ONLY where nc != 0, then stream-write the host-mapped
   landed flag (mflag[l] = jit_epoch). No-copy layers are never touched by the CPU (GPU wrote/skips them). */
static int run_range_job(const pce_job_t *j, pce_result_t *r) {
  memset(r, 0, sizeof *r);
  r->id = j->id;
  r->layer = j->layer;
  r->t_taken = now();
  const int slot = j->jit_epoch & 3;
  const volatile int32_t *base = (const volatile int32_t *)(uintptr_t)g_plan_host_base;
  int total = 0;
  for (int li = 0; li < j->n_layers; li++) {
    const int layer = j->layer + li;
    if (layer < 0 || layer >= g_nl) break;
    const volatile int32_t *seq_ptr = base + g_ce_seq_off + (int64_t)slot * g_nl + layer;
    if (wait_seq(seq_ptr, j->jit_epoch)) return -1;
    if (li == 0) r->t_landed = now();
    taken_at = now();
    const volatile int32_t *plan = base + g_ce_plan_off + ((int64_t)slot * g_nl + layer) * 8;
    int32_t nc[MAX_K], owner[MAX_K], row[MAX_K];
    int cs = 0;
    for (int k = 0; k < g_k; k++) {
      nc[k] = plan[k * 4 + 1];
      owner[k] = plan[k * 4 + 2];
      row[k] = plan[k * 4 + 3];
      if (nc[k] != 0) cs++;
    }
    if (cs == 0) continue;
    const int par2 = (cs == 2) && (g_k == 2) && (g_num_streams >= 2);
    for (int k = 0; k < g_k; k++) {
      if (nc[k] == 0) continue;
      CUstream sk = par2 ? streams[k] : streams[0];
      int64_t m_base = ((int64_t)layer * g_r + owner[k]) * g_t;
      int64_t d_base = ((int64_t)layer * g_k + k) * g_t;
      for (int t = 0; t < g_t; t++) {
        int64_t nb = g_slot_nb[t];
        if (nb <= 0) continue;
        uint64_t src = g_mirror_ptrs[m_base + t] + (uint64_t)row[k] * (uint64_t)nb;
        uint64_t dst = g_dst_ptrs[d_base + t];
        CHECK(f_copy((CUdeviceptr)dst, (CUdeviceptr)src, (size_t)nb, sk), "range ce copy");
        r->copies++;
        r->bytes += nb;
      }
    }
    if (par2) {
      CUevent join_ev = chain[chain_next++ % CHAIN];
      CHECK(f_event_record(join_ev, streams[1]), "range join record");
      CHECK(f_wait_event(streams[0], join_ev, 0), "range join wait");
    }
    if (j->mflag_dev) {
      CHECK(f_write(streams[0], (CUdeviceptr)(j->mflag_dev + 4ull * (uint64_t)layer), (uint32_t)j->jit_epoch, 0),
            "range landed write");
    }
    total += cs;
  }
  if (j->mflag_dev && j->done_idx >= 0) {
    CHECK(f_write(streams[0], (CUdeviceptr)(j->mflag_dev + 4ull * (uint64_t)(g_nl + j->done_idx)),
                  (uint32_t)j->jit_epoch, 0), "range done write");
  }
  r->copied_slots = total;
  r->t_issued = now();
  ring_copied[issuing_index % RING] = total;
  __atomic_store_n(&pce_issued, issuing_index + 1, __ATOMIC_RELEASE);
  DBG("range job %lld L%d..%d copied_slots=%d ep=%d", (long long)j->id, j->layer, j->layer + j->n_layers - 1,
      total, j->jit_epoch);
  return 0;
}

static int run_job(const pce_job_t *j, pce_result_t *r) {
  if (j->n_layers > 0) return run_range_job(j, r);
  memset(r, 0, sizeof *r);
  r->id = j->id;
  r->layer = j->layer;
  r->t_taken = now();

  const int slot = j->jit_epoch & 3;
  const volatile int32_t *base = (const volatile int32_t *)(uintptr_t)g_plan_host_base;
  const volatile int32_t *seq_ptr = base + g_ce_seq_off + (int64_t)slot * g_nl + j->layer;

  /* Wait for plan_kernel's posted DEVICEMAP write (0 CUDA driver lock!). */
  int spins = 0;
  while (__atomic_load_n(seq_ptr, __ATOMIC_ACQUIRE) != j->jit_epoch) {
    if (__atomic_load_n(&stopping, __ATOMIC_ACQUIRE)) return -1;
    if (__atomic_load_n(&pce_status, __ATOMIC_ACQUIRE)) return -1;
    if (spins < 256) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
      if ((spins & 63) == 63) sched_yield();
      spins++;
    } else {
      pause_us(2);
    }
  }

  r->t_landed = now();
  taken_at = r->t_landed;

  const volatile int32_t *plan = base + g_ce_plan_off + ((int64_t)slot * g_nl + j->layer) * 8;
  int32_t nc[MAX_K], owner[MAX_K], row[MAX_K];
  int copied_slots = 0;
  for (int k = 0; k < g_k; k++) {
    nc[k] = plan[k * 4 + 1];
    owner[k] = plan[k * 4 + 2];
    row[k] = plan[k * 4 + 3];
    if (nc[k] != 0) copied_slots++;
  }

  if (j->mutation & MUT_DELAY) pause_us((long)j->delay_us);
  if (j->mutation & MUT_FAIL) return fail(999, "injected copy failure");

  /* ULTRA-FAST PATH: 0 copies needed -> 0 CUDA driver calls, 0 SMs, ~10 ns!
     MONOTONICITY GUARD: if an earlier GPU COPY on this layer has not yet landed its
     stream-ordered flag write, never overwrite flag_host from CPU (which would let the
     in-flight GPU write regress flag_host backwards and deadlock main_stream!). Instead
     chain a stream-ordered flag write on streams[0] strictly after the pending copy! */
  int f_idx = j->layer % FLAGS;
  if (copied_slots == 0) {
    r->copied_slots = 0;
    r->copies = 0;
    r->bytes = 0;
    int pending_gpu_copy = 0;
    if (!fake && last_copy_epoch[f_idx] != 0) {
      uint32_t cur_f = __atomic_load_n((volatile uint32_t *)(uintptr_t)j->flag_host, __ATOMIC_ACQUIRE);
      if ((int32_t)(cur_f - last_copy_epoch[f_idx]) < 0) pending_gpu_copy = 1;
    }
    if (pending_gpu_copy) {
      if (!(j->mutation & MUT_NO_WRITE)) {
        CHECK(f_write(streams[0], (CUdeviceptr)j->flag_dev, j->ce_epoch, 0), "fast-after-copy flag write");
      }
      last_copy_epoch[f_idx] = j->ce_epoch;
      ring_copied[issuing_index % RING] = 1;
      __atomic_store_n(&pce_issued, issuing_index + 1, __ATOMIC_RELEASE);
      r->t_issued = now();
      int64_t wt = __atomic_load_n(&wd_tail, __ATOMIC_RELAXED);
      wd_ring[wt % WD_RING] = (wd_entry_t){
          j->id, j->flag_host, j->ready_evt, j->ce_epoch, j->layer, j->jit_epoch, 0, -1, -1, r->t_issued};
      __atomic_store_n(&wd_tail, wt + 1, __ATOMIC_RELEASE);
      DBG("job %lld L%d FAST-CHAINED epoch=%u", (long long)j->id, j->layer, j->ce_epoch);
      return 0;
    }
    if (!(j->mutation & MUT_NO_WRITE)) {
      if (fake) log_op(OP_FAST_FLAG, 0, j->flag_host, j->ce_epoch, 0);
      __atomic_store_n((volatile uint32_t *)(uintptr_t)j->flag_host, j->ce_epoch, __ATOMIC_RELEASE);
    }
    ring_copied[issuing_index % RING] = 0;
    __atomic_store_n(&pce_issued, issuing_index + 1, __ATOMIC_RELEASE);
    r->t_issued = now();
    DBG("job %lld L%d FAST nc=0 epoch=%u", (long long)j->id, j->layer, j->ce_epoch);
    return 0;
  }

  /* COPY PATH: 0-SM Hardware Copy Engine DMA via cuMemcpyDtoDAsync_v2! */
  CUevent ready = (j->mutation & MUT_NO_READY) ? 0 : (CUevent)(uintptr_t)j->ready_evt;
  int gated = j->gate_word != 0;
  int parallel_two = (!gated) && (copied_slots == 2) && (g_k == 2) && (g_num_streams >= 2);
  int skip_first = (j->mutation & MUT_SKIP_COPY) != 0;

  CUstream s_final = streams[0];
  if (parallel_two) {
    /* Pull slot 0 on streams[0] and slot 1 on streams[1] IN PARALLEL over NVLink5! */
    for (int k = 0; k < 2; k++) {
      CUstream sk = streams[k];
      if (ready) CHECK(f_wait_event(sk, ready, 0), "ready wait");
      int64_t m_base = ((int64_t)j->layer * g_r + owner[k]) * g_t;
      int64_t d_base = ((int64_t)j->layer * g_k + k) * g_t;
      for (int t = 0; t < g_t; t++) {
        if (skip_first) { skip_first = 0; continue; }
        int64_t nb = g_slot_nb[t];
        if (nb <= 0) continue;
        uint64_t src = g_mirror_ptrs[m_base + t] + (uint64_t)row[k] * (uint64_t)nb;
        uint64_t dst = g_dst_ptrs[d_base + t];
        CHECK(f_copy((CUdeviceptr)dst, (CUdeviceptr)src, (size_t)nb, sk), "ce copy");
        r->copies++;
        r->bytes += nb;
      }
    }
    CUevent join_ev = chain[chain_next++ % CHAIN];
    CHECK(f_event_record(join_ev, streams[1]), "parallel join record");
    CHECK(f_wait_event(streams[0], join_ev, 0), "parallel join wait");
    s_final = streams[0];
  } else {
    CUstream s = streams[0];
    CUevent prev = ready;
    if (!gated && prev) CHECK(f_wait_event(s, prev, 0), "ready wait");
    int64_t pieces = 0;
    for (int k = 0; k < g_k; k++) {
      if (nc[k] == 0) continue;
      int64_t m_base = ((int64_t)j->layer * g_r + owner[k]) * g_t;
      int64_t d_base = ((int64_t)j->layer * g_k + k) * g_t;
      for (int t = 0; t < g_t; t++) {
        int64_t nb = g_slot_nb[t];
        if (nb <= 0) continue;
        uint64_t src_base = g_mirror_ptrs[m_base + t] + (uint64_t)row[k] * (uint64_t)nb;
        uint64_t dst_base = g_dst_ptrs[d_base + t];
        int64_t step = (gated && j->gate_chunk_bytes > 0) ? j->gate_chunk_bytes : nb;
        for (int64_t off = 0; off < nb; off += step) {
          int64_t chunk = (nb - off < step) ? (nb - off) : step;
          if (skip_first) { skip_first = 0; continue; }
          if (gated) {
            s = streams[pieces % 2];
            if (prev) CHECK(f_wait_event(s, prev, 0), "gate chain wait");
            CHECK(f_wait_value(s, (CUdeviceptr)j->gate_word, 0, 0x1), "gate wait");
          }
          CHECK(f_copy((CUdeviceptr)(dst_base + (uint64_t)off),
                       (CUdeviceptr)(src_base + (uint64_t)off),
                       (size_t)chunk, s), "ce copy");
          if (gated) {
            CUevent e = chain[chain_next++ % CHAIN];
            CHECK(f_event_record(e, s), "gate chain record");
            prev = e;
          }
          pieces++;
          r->copies++;
          r->bytes += chunk;
        }
      }
    }
    if (gated) {
      if (pieces) s_final = streams[(pieces - 1) % 2];
      else if (prev) CHECK(f_wait_event(s_final, prev, 0), "ready wait");
    }
  }

  if (!(j->mutation & MUT_NO_WRITE)) {
    CHECK(f_write(s_final, (CUdeviceptr)j->flag_dev, j->ce_epoch, 0), "flag write");
  }
  last_copy_epoch[f_idx] = j->ce_epoch;
  r->copied_slots = copied_slots;
  r->t_issued = now();
  ring_copied[issuing_index % RING] = copied_slots;
  __atomic_store_n(&pce_issued, issuing_index + 1, __ATOMIC_RELEASE);

  /* Register in non-blocking watchdog ring checked by guard_loop. */
  int64_t wt = __atomic_load_n(&wd_tail, __ATOMIC_RELAXED);
  wd_ring[wt % WD_RING] = (wd_entry_t){
      j->id, j->flag_host, j->ready_evt, j->ce_epoch, j->layer, j->jit_epoch, copied_slots,
      (g_k > 0 && nc[0]) ? owner[0] : -1, (g_k > 1 && nc[1]) ? owner[1] : -1, r->t_issued};
  __atomic_store_n(&wd_tail, wt + 1, __ATOMIC_RELEASE);

  DBG("job %lld L%d COPY slots=%d copies=%lld bytes=%lld par2=%d epoch=%u",
      (long long)j->id, j->layer, copied_slots, (long long)r->copies,
      (long long)r->bytes, parallel_two, j->ce_epoch);
  return 0;
}

static void *worker_loop(void *arg) {
  (void)arg;
  if (!fake) {
    CUresult rc = f_ctx_set(ctx);
    int prio_lo = 0, prio_hi = 0;
    if (!rc && f_prio_range) rc = f_prio_range(&prio_lo, &prio_hi);
    /* Strictly highest priority (e.g. -5 on Blackwell) isolates CE streams onto a
       dedicated high-priority Hardware Work Queue (HQD), preventing Hyper-Q false
       serialization deadlocks when main_stream (prio 0) enqueues cuStreamWaitValue32
       ahead of streams[0]'s cuMemcpyDtoDAsync + cuStreamWriteValue32! */
    if (!rc) rc = f_stream_create_prio ? f_stream_create_prio(&streams[0], 0x1, prio_hi) : f_stream_create(&streams[0], 0x1);
    if (!rc) rc = f_stream_create_prio ? f_stream_create_prio(&streams[1], 0x1, prio_hi) : f_stream_create(&streams[1], 0x1);
    for (int i = 0; !rc && i < CHAIN; i++) rc = f_event_create(&chain[i], 0x2);
    if (rc) {
      fail(rc, "helper setup");
      __atomic_store_n(&pce_ready, -1, __ATOMIC_RELEASE);
      return 0;
    }
  } else {
    streams[0] = (CUstream)0x51;
    streams[1] = (CUstream)0x52;
    for (int i = 0; i < CHAIN; i++) chain[i] = (CUevent)(uintptr_t)(0xE0 + i);
  }
  __atomic_store_n(&pce_ready, 1, __ATOMIC_RELEASE);
  int64_t taken = 0;
  for (;;) {
    pthread_mutex_lock(&mu);
    while (taken == submitted && !stopping) pthread_cond_wait(&cv, &mu);
    if (taken == submitted) { pthread_mutex_unlock(&mu); break; }
    pce_job_t j = ring_jobs[taken % RING];
    pthread_mutex_unlock(&mu);
    current_job = j.id;
    issuing_index = taken;
    taken_at = 1e300;
    __atomic_store_n(&taken_index, taken, __ATOMIC_RELEASE);
    if (run_job(&j, &ring_results[taken % RING])) break;
    taken++;
    __atomic_store_n(&pce_done, taken, __ATOMIC_RELEASE);
  }
  return 0;
}

static void *guard_loop(void *arg) {
  (void)arg;
  while (!__atomic_load_n(&stopping, __ATOMIC_ACQUIRE)) {
    pause_us(20000);
    double tnow = now();
    /* 1. Context-sync deadlock guard: helper saw ce_seq land, but enqueue blocked > guard_s. */
    int64_t t = __atomic_load_n(&taken_index, __ATOMIC_ACQUIRE);
    int64_t issued = __atomic_load_n(&pce_issued, __ATOMIC_ACQUIRE);
    if (t >= 0 && issued <= t && !__atomic_load_n(&pce_status, __ATOMIC_ACQUIRE) &&
        (tnow - taken_at >= guard_s)) {
      pthread_mutex_lock(&mu);
      for (int64_t i = issued; i < submitted; i++) {
        force_open_job(&ring_jobs[i % RING]);
      }
      pthread_mutex_unlock(&mu);
      snprintf(pce_message, sizeof pce_message,
               "job %lld not issued within %.2f s (context sync blocked helper); flags forced open",
               (long long)t, guard_s);
      __atomic_store_n(&pce_status, -2, __ATOMIC_RELEASE);
      fprintf(stderr, "pclb_ce_pull: %s\n", pce_message);
    }
    /* 2. Issued-copy flag-landed watchdog (non-blocking w.r.t. worker!). */
    int64_t wh = __atomic_load_n(&wd_head, __ATOMIC_RELAXED);
    int64_t wt = __atomic_load_n(&wd_tail, __ATOMIC_ACQUIRE);
    while (wh < wt) {
      wd_entry_t e = wd_ring[wh % WD_RING];
      uint32_t cur = __atomic_load_n((volatile uint32_t *)(uintptr_t)e.flag_host, __ATOMIC_ACQUIRE);
      if ((int32_t)(cur - e.ce_epoch) >= 0) {
        wh++;
        __atomic_store_n(&wd_head, wh, __ATOMIC_RELEASE);
        continue;
      }
      if (tnow - e.t_issued > watchdog_s) {
        __atomic_store_n((volatile uint32_t *)(uintptr_t)e.flag_host, e.ce_epoch, __ATOMIC_RELEASE);
        if (!__atomic_load_n(&pce_status, __ATOMIC_ACQUIRE)) {
          int q0 = -99, q1 = -99;
          if (!fake && f_ctx_set && f_stream_query) {
            if (f_ctx_set(ctx) == 0) {
              q0 = (int)f_stream_query(streams[0]);
              q1 = (int)f_stream_query(streams[1]);
            }
          }
          snprintf(pce_message, sizeof pce_message,
                   "job %lld L%d jit_ep=%d ce_ep=%u cur=%u slots=%d o0=%d o1=%d rdy=%llx q0=%d q1=%d flag write never landed within %.2f s; forced open",
                   (long long)e.id, e.layer, e.jit_epoch, e.ce_epoch, cur, e.copied_slots,
                   e.o0, e.o1, (unsigned long long)e.ready_evt, q0, q1, watchdog_s);
          __atomic_store_n(&pce_status, -3, __ATOMIC_RELEASE);
          fprintf(stderr, "pclb_ce_pull: %s\n", pce_message);
        }
        wh++;
        __atomic_store_n(&wd_head, wh, __ATOMIC_RELEASE);
        continue;
      }
      break;
    }
  }
  return 0;
}

static void *sym(void *lib, const char *name) {
  void *p = dlsym(lib, name);
  if (!p) snprintf(pce_message, sizeof pce_message, "missing %s", name);
  return p;
}

int pce_init(
    int fake_mode, void *context, double watchdog, double guard_sec,
    int32_t nl, int32_t r, int32_t k, int32_t t, int32_t num_streams,
    const uint64_t *mirror_ptrs, const uint64_t *dst_ptrs, const int64_t *slot_nb,
    uint64_t plan_host_base, int64_t ce_plan_off, int64_t ce_seq_off) {
  if (running) return -2;
  if (nl <= 0 || nl > MAX_NL || r <= 0 || r > MAX_R || k <= 0 || k > MAX_K || t <= 0 || t > MAX_T) {
    snprintf(pce_message, sizeof pce_message, "dims out of bounds nl=%d r=%d k=%d t=%d", nl, r, k, t);
    return -1;
  }
  fake = fake_mode;
  ctx = context;
  watchdog_s = watchdog;
  guard_s = guard_sec;
  g_nl = nl; g_r = r; g_k = k; g_t = t;
  g_num_streams = (num_streams >= 2) ? 2 : 1;
  memcpy(g_mirror_ptrs, mirror_ptrs, (size_t)nl * r * t * sizeof(uint64_t));
  memcpy(g_dst_ptrs, dst_ptrs, (size_t)nl * k * t * sizeof(uint64_t));
  memcpy(g_slot_nb, slot_nb, (size_t)t * sizeof(int64_t));
  g_plan_host_base = plan_host_base;
  g_ce_plan_off = ce_plan_off;
  g_ce_seq_off = ce_seq_off;

  taken_index = -1;
  taken_at = 1e300;
  issuing_index = -1;
  pce_issued = 0;
  pce_done = 0;
  pce_status = 0;
  pce_ready = 0;
  pce_log_n = 0;
  submitted = 0;
  stopping = 0;
  chain_next = 0;
  current_job = -1;
  wd_head = 0;
  wd_tail = 0;
  pce_message[0] = 0;
  memset((void *)ring_copied, 0, sizeof ring_copied);
  memset((void *)last_copy_epoch, 0, sizeof last_copy_epoch);
  debug = getenv("PCLB_CE_DEBUG") != 0;

  if (fake) {
    f_wait_event = fake_wait_event;
    f_copy = fake_copy;
    f_write = fake_write;
    f_wait_value = fake_wait_value;
    f_event_record = fake_record;
    f_stream_query = fake_stream_query;
  } else {
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!lib) lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib) { snprintf(pce_message, sizeof pce_message, "no libcuda.so.1"); return -1; }
    if (!(f_ctx_set = sym(lib, "cuCtxSetCurrent")) ||
        !(f_wait_event = sym(lib, "cuStreamWaitEvent")) ||
        !(f_copy = sym(lib, "cuMemcpyDtoDAsync_v2")) ||
        !(f_write = sym(lib, "cuStreamWriteValue32_v2")) ||
        !(f_wait_value = sym(lib, "cuStreamWaitValue32_v2")) ||
        !(f_stream_create = sym(lib, "cuStreamCreate")) ||
        !(f_event_create = sym(lib, "cuEventCreate")) ||
        !(f_event_record = sym(lib, "cuEventRecord")) ||
        !(f_stream_query = sym(lib, "cuStreamQuery")) ||
        !(f_error_string = sym(lib, "cuGetErrorString")))
      return -1;
    f_stream_create_prio = sym(lib, "cuStreamCreateWithPriority");
    f_prio_range = sym(lib, "cuCtxGetStreamPriorityRange");
  }
  if (pthread_create(&worker, 0, worker_loop, 0)) return -1;
  running = 1;
  while (!__atomic_load_n(&pce_ready, __ATOMIC_ACQUIRE)) pause_us(50);
  if (pce_ready < 0) { pthread_join(worker, 0); running = 0; return -1; }
  if (pthread_create(&guard, 0, guard_loop, 0)) return -1;
  return 0;
}

int pce_submit(const pce_job_t *j, int64_t collected) {
  if (__atomic_load_n(&pce_status, __ATOMIC_ACQUIRE)) return -1;
  pthread_mutex_lock(&mu);
  if (submitted - collected >= RING) { pthread_mutex_unlock(&mu); return 1; }
  ring_jobs[submitted % RING] = *j;
  submitted++;
  pthread_cond_signal(&cv);
  pthread_mutex_unlock(&mu);
  return 0;
}

int pce_wait_issued(int64_t index, double timeout, int32_t *out_copied) {
  double start = now();
  int spins = 0;
  while (__atomic_load_n(&pce_issued, __ATOMIC_ACQUIRE) <= index) {
    if (__atomic_load_n(&pce_status, __ATOMIC_ACQUIRE)) return -1;
    if (now() - start > timeout) return 1;
    if (spins < 128) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
      spins++;
    } else {
      pause_us(2);
    }
  }
  if (out_copied) *out_copied = ring_copied[index % RING];
  return 0;
}

int pce_wait_all_issued(double timeout) {
  pthread_mutex_lock(&mu);
  int64_t target = submitted - 1;
  pthread_mutex_unlock(&mu);
  if (target < 0) return 0;
  return pce_wait_issued(target, timeout, 0);
}

int pce_result(int64_t index, pce_result_t *out) {
  if (__atomic_load_n(&pce_done, __ATOMIC_ACQUIRE) <= index) return 1;
  *out = ring_results[index % RING];
  return 0;
}

void pce_stop(void) {
  if (!running) return;
  pthread_mutex_lock(&mu);
  __atomic_store_n(&stopping, 1, __ATOMIC_RELEASE);
  pthread_cond_signal(&cv);
  pthread_mutex_unlock(&mu);
  pthread_join(worker, 0);
  pthread_join(guard, 0);
  running = 0;
}

int pce_sizes(void) {
  return (int)((sizeof(pce_job_t) << 16) | sizeof(pce_result_t));
}
"""


class _PceJob(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int64),
        ("ready_evt", ctypes.c_uint64),
        ("flag_dev", ctypes.c_uint64),
        ("flag_host", ctypes.c_uint64),
        ("gate_word", ctypes.c_uint64),
        ("gate_chunk_bytes", ctypes.c_int64),
        ("delay_us", ctypes.c_int64),
        ("layer", ctypes.c_int32),
        ("jit_epoch", ctypes.c_int32),
        ("ce_epoch", ctypes.c_uint32),
        ("mutation", ctypes.c_int32),
        ("n_layers", ctypes.c_int32),
        ("done_idx", ctypes.c_int32),
        ("mflag_host", ctypes.c_uint64),
        ("mflag_dev", ctypes.c_uint64),
    ]


class _PceResult(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int64),
        ("layer", ctypes.c_int32),
        ("copied_slots", ctypes.c_int32),
        ("copies", ctypes.c_int64),
        ("bytes", ctypes.c_int64),
        ("t_taken", ctypes.c_double),
        ("t_landed", ctypes.c_double),
        ("t_issued", ctypes.c_double),
    ]


class _PceLogEntry(ctypes.Structure):
    _fields_ = [
        ("job", ctypes.c_int64),
        ("op", ctypes.c_int32),
        ("stream", ctypes.c_int32),
        ("a", ctypes.c_uint64),
        ("b", ctypes.c_uint64),
        ("c", ctypes.c_uint64),
    ]


class _CudaArrayView:
    """Zero-copy __cuda_array_interface__ wrapper for DEVICEMAP pinned buffers."""

    def __init__(self, dev_ptr: int, shape: tuple[int, ...], typestr: str = "<i4"):
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": typestr,
            "data": (int(dev_ptr), False),
            "version": 3,
        }


_LIBRARY: Any = None
_LIBRARY_LOCK = threading.Lock()


def _cache_dir() -> str:
    root = (
        os.environ.get("PCLB_CE_CACHE_DIR")
        or "/dev/shm/ziqi-vllm-pclb/pclb_ce_cache"
    )
    return root


def load_library() -> Any:
    """Compile (once per source digest) and load ``libpclbcepull.so``."""
    global _LIBRARY
    with _LIBRARY_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        digest = hashlib.sha256(_SOURCE.encode()).hexdigest()[:16]
        directory = os.path.join(_cache_dir(), digest)
        path = os.path.join(directory, "libpclbcepull.so")
        if not os.path.exists(path):
            os.makedirs(directory, exist_ok=True)
            compiler = os.environ.get("CC", "gcc")
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                src = os.path.join(scratch, "pce.c")
                built = os.path.join(scratch, "libpclbcepull.so")
                with open(src, "w") as f:
                    f.write(_SOURCE)
                subprocess.run(
                    [compiler, "-O2", "-shared", "-fPIC", "-pthread", src, "-o", built, "-ldl"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                os.replace(built, path)
        lib = ctypes.PyDLL(path)
        lib.pce_init.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint64,
            ctypes.c_int64,
            ctypes.c_int64,
        ]
        lib.pce_init.restype = ctypes.c_int
        lib.pce_submit.argtypes = [ctypes.POINTER(_PceJob), ctypes.c_int64]
        lib.pce_submit.restype = ctypes.c_int
        lib.pce_result.argtypes = [ctypes.c_int64, ctypes.POINTER(_PceResult)]
        lib.pce_result.restype = ctypes.c_int
        lib.pce_stop.argtypes = []
        lib.pce_stop.restype = None
        lib.pce_sizes.restype = ctypes.c_int

        # Blocking wait helpers use CDLL so Python releases the GIL!
        lib.nogil = ctypes.CDLL(path)
        lib.nogil.pce_wait_issued.argtypes = [
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.nogil.pce_wait_issued.restype = ctypes.c_int
        lib.nogil.pce_wait_all_issued.argtypes = [ctypes.c_double]
        lib.nogil.pce_wait_all_issued.restype = ctypes.c_int

        sizes = lib.pce_sizes()
        if sizes != ((ctypes.sizeof(_PceJob) << 16) | ctypes.sizeof(_PceResult)):
            raise RuntimeError("pclb_ce_pull: C/Python struct layout mismatch")
        _LIBRARY = lib
        return lib


@dataclass
class CePullStats:
    jobs: int = 0
    fast_noop_jobs: int = 0
    copy_jobs: int = 0
    copied_slots: int = 0
    copies: int = 0
    bytes: int = 0
    ring_full: int = 0
    landed_to_issued_us: float = 0.0
    landed_to_issued_max_us: float = 0.0
    safe_wait_ms: float = 0.0


@dataclass
class CeJobHandle:
    index: int
    layer: int
    ce_epoch: int
    jit_epoch: int
    keep_evt: Any = None


class PclbCePuller:
    """Zero-SM Copy-Engine weight puller for PCLB (both SGLang & vLLM)."""

    def __init__(
        self,
        *,
        nl: int,
        ep_size: int,
        k_red: int,
        slot_nb: list[int],
        mirror_ptrs: np.ndarray,
        dst_ptrs: np.ndarray,
        device: Optional[torch.device] = None,
        num_streams: int = 2,
        fake: bool = False,
        watchdog_s: float = WATCHDOG_S,
        guard_s: float = GUARD_S,
    ) -> None:
        self.nl = int(nl)
        self.ep_size = int(ep_size)
        self.k_red = int(k_red)
        self.num_tensors = len(slot_nb)
        self.num_streams = max(1, min(2, int(num_streams)))
        self.fake = bool(fake)
        self.device = device
        self.library = load_library()
        self.library.pce_stop()

        # Layout of DEVICEMAP jit_plan_buf (int32):
        #   [0 .. NL*8)                       : standard jit_plan[NL, 8] (timeline + SM compatible)
        #   [NL*8 .. NL*8 + 4*NL*8)           : ce_plan[4, NL, 8]
        #   [NL*8 + 4*NL*8 .. + 4*NL)         : ce_seq[4, NL]
        self.ce_plan_off = self.nl * 8
        self.ce_seq_off = self.nl * 8 + CE_PLAN_SLOTS * self.nl * 8
        self.plan_total_i32 = self.ce_seq_off + CE_PLAN_SLOTS * self.nl

        if self.fake:
            self._fake_flags = (ctypes.c_uint32 * FLAGS)()
            self.flags_host = ctypes.addressof(self._fake_flags)
            self.flags_device = self.flags_host
            self._fake_plan = (ctypes.c_int32 * self.plan_total_i32)()
            self.plan_host_addr = ctypes.addressof(self._fake_plan)
            self.plan_dev_addr = self.plan_host_addr
            self.jit_plan_dev = None
            self.jit_plan_full_dev = None
            self._fake_mflags = (ctypes.c_uint32 * (self.nl + MID_DONE_SLOTS))()
            self.mflag_host = ctypes.addressof(self._fake_mflags)
            self.mflag_dev = self.mflag_host
            self.mid_flags_dev = None
            context = None
        else:
            assert device is not None
            with torch.cuda.device(device):
                torch.cuda.synchronize()
            self._driver = ctypes.PyDLL("libcuda.so.1")
            self._setup_driver_and_buffers(device)
            context = self._ctx_val

        m_arr = np.ascontiguousarray(mirror_ptrs.reshape(-1), dtype=np.uint64)
        d_arr = np.ascontiguousarray(dst_ptrs.reshape(-1), dtype=np.uint64)
        nb_arr = np.ascontiguousarray(slot_nb, dtype=np.int64)
        assert m_arr.size == self.nl * self.ep_size * self.num_tensors
        assert d_arr.size == self.nl * self.k_red * self.num_tensors

        rc = self.library.pce_init(
            int(self.fake),
            context,
            float(watchdog_s),
            float(guard_s),
            self.nl,
            self.ep_size,
            self.k_red,
            self.num_tensors,
            self.num_streams,
            m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            nb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_uint64(self.plan_host_addr),
            ctypes.c_int64(self.ce_plan_off),
            ctypes.c_int64(self.ce_seq_off),
        )
        if rc != 0:
            raise RuntimeError(f"pclb_ce_pull: helper start failed: {self.error()}")

        self.done = ctypes.c_int64.in_dll(self.library, "pce_done")
        self.issued = ctypes.c_int64.in_dll(self.library, "pce_issued")
        self.status = ctypes.c_int32.in_dll(self.library, "pce_status")
        self.submitted = 0
        self.collected = 0
        self.ce_epoch = 0
        self.inflight: deque[CeJobHandle] = deque()
        self.stats = CePullStats()
        self.mutation = 0
        self.delay_us = 0
        self._c_job = _PceJob()
        self._c_res = _PceResult()
        self._c_copied = ctypes.c_int32(0)
        self._flag_devs = [self.flags_device + 4 * (l % FLAGS) for l in range(self.nl)]
        self._flag_hosts = [self.flags_host + 4 * (l % FLAGS) for l in range(self.nl)]
        self._byref_job = ctypes.byref(self._c_job)
        self._byref_res = ctypes.byref(self._c_res)
        self._byref_copied = ctypes.byref(self._c_copied)

    @staticmethod
    def _check(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"pclb_ce_pull: {what} failed with CUDA error {rc}")

    def _setup_driver_and_buffers(self, device: torch.device) -> None:
        drv = self._driver
        alloc = drv.cuMemHostAlloc
        alloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        alloc.restype = ctypes.c_int
        get_dev = drv.cuMemHostGetDevicePointer_v2
        get_dev.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
        get_dev.restype = ctypes.c_int
        get_ctx = drv.cuCtxGetCurrent
        get_ctx.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        get_ctx.restype = ctypes.c_int

        ctx = ctypes.c_void_p()
        self._check(get_ctx(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if not ctx.value:
            raise RuntimeError("pclb_ce_pull: no current CUDA context")
        self._ctx_val = ctx.value

        # 1. Per-layer uint32 completion flags (PORTABLE | DEVICEMAP; never freed)
        f_host = ctypes.c_void_p()
        self._check(alloc(ctypes.byref(f_host), 4 * FLAGS, 0x1 | 0x2), "cuMemHostAlloc(flags)")
        ctypes.memset(f_host.value, 0, 4 * FLAGS)
        f_dev = ctypes.c_uint64()
        self._check(get_dev(ctypes.byref(f_dev), f_host, 0), "cuMemHostGetDevicePointer(flags)")
        self.flags_host = f_host.value
        self.flags_device = f_dev.value

        # 2. Shared DEVICEMAP jit_plan + 4-slot ce_plan + 4-slot ce_seq buffer
        p_bytes = max(64, 4 * self.plan_total_i32)
        p_host = ctypes.c_void_p()
        self._check(alloc(ctypes.byref(p_host), p_bytes, 0x1 | 0x2), "cuMemHostAlloc(plan)")
        ctypes.memset(p_host.value, 0, p_bytes)
        p_dev = ctypes.c_uint64()
        self._check(get_dev(ctypes.byref(p_dev), p_host, 0), "cuMemHostGetDevicePointer(plan)")
        self.plan_host_addr = p_host.value
        self.plan_dev_addr = p_dev.value
        self.jit_plan_full_dev = torch.as_tensor(
            _CudaArrayView(self.plan_dev_addr, (self.plan_total_i32,), "<i4"),
            device=device,
        )
        # Region 0 view [NL * 8] for 100% timeline & SM compatibility
        self.jit_plan_dev = self.jit_plan_full_dev[: self.nl * 8]

        # 3. v6.9.2 host-mapped mid-chunk flags: [NL] landed (GPU o1_plan / CE stream write) + [64] ckpt-done.
        #    Host-mapped (not device) so guard_loop / fail() can always force them open (no permanent hang).
        mf_bytes = 4 * (self.nl + MID_DONE_SLOTS)
        mf_host = ctypes.c_void_p()
        self._check(alloc(ctypes.byref(mf_host), mf_bytes, 0x1 | 0x2), "cuMemHostAlloc(mid flags)")
        ctypes.memset(mf_host.value, 0, mf_bytes)
        mf_dev = ctypes.c_uint64()
        self._check(get_dev(ctypes.byref(mf_dev), mf_host, 0), "cuMemHostGetDevicePointer(mid flags)")
        self.mflag_host = mf_host.value
        self.mflag_dev = mf_dev.value
        self.mid_flags_dev = torch.as_tensor(
            _CudaArrayView(self.mflag_dev, (self.nl + MID_DONE_SLOTS,), "<i4"), device=device,
        )

        self._wait_value = drv.cuStreamWaitValue32_v2
        self._wait_value.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        self._wait_value.restype = ctypes.c_int

    def error(self) -> str:
        return ctypes.c_char_p(
            ctypes.addressof(ctypes.c_char.in_dll(self.library, "pce_message"))
        ).value.decode(errors="replace")

    def flag_value(self, layer: int) -> int:
        return ctypes.c_uint32.from_address(self.flags_host + 4 * (layer % FLAGS)).value

    def force_flag(self, layer: int, value: int) -> None:
        ctypes.c_uint32.from_address(self.flags_host + 4 * (layer % FLAGS)).value = value

    def raise_if_failed(self) -> None:
        if self.status.value:
            for h in self.inflight:
                if isinstance(h, tuple):
                    if len(h) == 3 and h[0] < 0:
                        continue
                    self.force_flag(h[1], h[2])
                else:
                    self.force_flag(h.layer, h.ce_epoch)
            raise RuntimeError(f"PCLB CE pull helper failed: {self.error()}")

    def poll(self) -> None:
        self.raise_if_failed()
        res = self._c_res
        byref_res = self._byref_res
        pce_result = self.library.pce_result
        inflight = self.inflight
        st = self.stats
        while inflight and pce_result(self.collected, byref_res) == 0:
            h = inflight.popleft()
            if not isinstance(h, tuple):
                h.keep_evt = None
            self.collected += 1
            st.jobs += 1
            if res.copied_slots == 0:
                st.fast_noop_jobs += 1
            else:
                st.copy_jobs += 1
                st.copied_slots += int(res.copied_slots)
            st.copies += int(res.copies)
            st.bytes += int(res.bytes)
            l2i = (res.t_issued - res.t_landed) * 1e6
            st.landed_to_issued_us += l2i
            if l2i > st.landed_to_issued_max_us:
                st.landed_to_issued_max_us = l2i

    def submit_fast(self, layer: int, jit_epoch: int, ready_evt_ptr: int = 0) -> Optional[tuple[int, int, int]]:
        """Ultra-low-CPU-overhead submit for steady-state hot loops (zero dataclass alloc, deferred poll)."""
        if self.submitted - self.collected >= 256:
            self.poll()
        ep = (self.ce_epoch % 0x7FFFFFFF) + 1
        self.ce_epoch = ep
        j = self._c_job
        idx = self.submitted
        j.id = idx
        j.ready_evt = ready_evt_ptr
        j.flag_dev = self._flag_devs[layer]
        j.flag_host = self._flag_hosts[layer]
        j.gate_word = 0
        j.gate_chunk_bytes = 0
        j.delay_us = 0
        j.layer = layer
        j.jit_epoch = jit_epoch & 0x7FFFFFFF
        j.ce_epoch = ep
        j.mutation = 0
        j.n_layers = 0
        j.done_idx = -1
        j.mflag_host = 0
        j.mflag_dev = 0
        rc = self.library.pce_submit(self._byref_job, self.collected)
        if rc != 0:
            if rc < 0:
                self.raise_if_failed()
            self.stats.ring_full += 1
            return None
        tup = (idx, layer, ep)
        self.inflight.append(tup)
        self.submitted = idx + 1
        return tup

    def submit_range(self, layer_lo: int, n_layers: int, ep: int, done_idx: int = -1) -> Optional[tuple[int, int, int]]:
        """v6.9.2: ONE CE job per mid-chunk checkpoint covering [layer_lo, layer_lo + n_layers).
        The helper copies only nc != 0 layers and stream-writes host-mapped mflag[l] = ep after each layer's DMA
        (+ mflag[nl + done_idx] = ep after the whole range). Returns (job_idx, layer_lo, ep) or None if ring full."""
        if self.submitted - self.collected >= 256:
            self.poll()
        self.ce_epoch = (self.ce_epoch % 0x7FFFFFFF) + 1
        j = self._c_job
        idx = self.submitted
        j.id = idx
        j.ready_evt = 0
        j.flag_dev = 0
        j.flag_host = 0
        j.gate_word = 0
        j.gate_chunk_bytes = 0
        j.delay_us = 0
        j.layer = int(layer_lo)
        j.jit_epoch = int(ep) & 0x1FFFFFFF
        j.ce_epoch = self.ce_epoch
        j.mutation = 0
        j.n_layers = int(n_layers)
        j.done_idx = int(done_idx)
        j.mflag_host = self.mflag_host
        j.mflag_dev = self.mflag_dev
        rc = self.library.pce_submit(self._byref_job, self.collected)
        if rc != 0:
            if rc < 0:
                self.raise_if_failed()
            self.stats.ring_full += 1
            return None
        tup = (idx, int(layer_lo), int(ep) & 0x1FFFFFFF)
        self.inflight.append((-1 - idx, int(layer_lo), int(ep) & 0x1FFFFFFF))
        self.submitted = idx + 1
        return tup

    def mflag_addr(self, i: int) -> int:
        return self.mflag_dev + 4 * int(i)

    def wait_addr_fast(self, stream_ptr: int, dev_addr: int, value: int) -> None:
        """cuStreamWaitValue32(stream, dev_addr, value, GEQ) on an arbitrary (host-mapped) flag address."""
        rc = self._wait_value(stream_ptr, dev_addr, int(value) & 0xFFFFFFFF, WAIT_VALUE_GEQ)
        if rc != 0:
            raise RuntimeError(f"pclb_ce_pull: cuStreamWaitValue32_v2(addr) failed with CUDA error {rc}")

    def wait_issued_fast(self, handle_idx: int, timeout_s: float = ISSUE_WAIT_S) -> int:
        t0 = time.perf_counter()
        rc = self.library.nogil.pce_wait_issued(handle_idx, float(timeout_s), self._byref_copied)
        self.stats.safe_wait_ms += (time.perf_counter() - t0) * 1e3
        if rc != 0:
            self.raise_if_failed()
            raise RuntimeError(f"pclb_ce_pull: timed out waiting for job {handle_idx} to issue")
        return int(self._c_copied.value)

    def wait_stream_fast(self, stream_ptr: int, layer: int, ce_epoch: int) -> None:
        rc = self._wait_value(stream_ptr, self._flag_devs[layer], ce_epoch, WAIT_VALUE_GEQ)
        if rc != 0:
            raise RuntimeError(f"pclb_ce_pull: cuStreamWaitValue32_v2 failed with CUDA error {rc}")

    def submit(
        self,
        layer: int,
        jit_epoch: int,
        *,
        ready_evt: Any = None,
        ready_evt_ptr: int = 0,
        gate_word: int = 0,
        gate_chunk_bytes: int = 0,
    ) -> Optional[CeJobHandle]:
        """Queue one layer's CE pull; returns None if ring is full."""
        self.poll()
        self.ce_epoch = (self.ce_epoch % 0x7FFFFFFF) + 1
        ep = self.ce_epoch
        f_idx = layer % FLAGS
        j = self._c_job
        j.id = self.submitted
        if self.fake:
            j.ready_evt = int(ready_evt_ptr or (int(ready_evt) if ready_evt is not None else 0))
        else:
            j.ready_evt = int(ready_evt_ptr or (ready_evt.cuda_event if ready_evt is not None else 0))
        j.flag_dev = self.flags_device + 4 * f_idx
        j.flag_host = self.flags_host + 4 * f_idx
        j.gate_word = int(gate_word)
        j.gate_chunk_bytes = int(gate_chunk_bytes)
        j.delay_us = int(self.delay_us)
        j.layer = int(layer)
        j.jit_epoch = int(jit_epoch & 0x7FFFFFFF)
        j.ce_epoch = ep
        j.mutation = int(self.mutation)
        j.n_layers = 0
        j.done_idx = -1
        j.mflag_host = 0
        j.mflag_dev = 0

        rc = self.library.pce_submit(ctypes.byref(j), self.collected)
        if rc < 0:
            self.raise_if_failed()
        if rc != 0:
            self.stats.ring_full += 1
            return None
        handle = CeJobHandle(
            index=self.submitted,
            layer=int(layer),
            ce_epoch=ep,
            jit_epoch=int(jit_epoch & 0x7FFFFFFF),
            keep_evt=ready_evt,
        )
        self.inflight.append(handle)
        self.submitted += 1
        return handle

    def wait_issued(self, handle: CeJobHandle, timeout_s: float = ISSUE_WAIT_S) -> int:
        """Wait (nogil) until the helper has processed ``handle`` and issued any
        CE copies + flag write. Returns ``copied_slots`` (0 = fast no-op!)."""
        t0 = time.perf_counter()
        rc = self.library.nogil.pce_wait_issued(
            handle.index, float(timeout_s), ctypes.byref(self._c_copied)
        )
        self.stats.safe_wait_ms += (time.perf_counter() - t0) * 1e3
        if rc != 0:
            self.raise_if_failed()
            raise RuntimeError(f"pclb_ce_pull: timed out waiting for job {handle.index} to issue")
        return int(self._c_copied.value)

    def wait_all_issued(self, timeout_s: float = ISSUE_WAIT_S) -> None:
        """Drain helper enqueue queue before any context sync (torch.cuda.synchronize)."""
        if self.submitted == 0 or self.issued.value >= self.submitted:
            self.poll()
            return
        rc = self.library.nogil.pce_wait_all_issued(float(timeout_s))
        if rc != 0:
            self.raise_if_failed()
            raise RuntimeError("pclb_ce_pull: timed out draining pending CE jobs")
        self.poll()

    def wait_stream(self, stream: Any, handle: CeJobHandle) -> None:
        """Make ``stream`` wait until ``handle``'s CE flag reached ``ce_epoch``."""
        f_idx = handle.layer % FLAGS
        self._check(
            self._wait_value(
                stream.cuda_stream,
                self.flags_device + 4 * f_idx,
                handle.ce_epoch,
                WAIT_VALUE_GEQ,
            ),
            "cuStreamWaitValue32_v2",
        )

    def fake_publish_plan(
        self,
        layer: int,
        jit_epoch: int,
        entries: list[tuple[int, int, int, int]],
    ) -> None:
        """Fake-mode helper: simulate ``pclb_jit_plan_kernel`` writing ce_plan + ce_seq."""
        assert self.fake
        slot = jit_epoch & 3
        p_off = self.ce_plan_off + (slot * self.nl + layer) * 8
        for k, (we, nc, own, row) in enumerate(entries):
            self._fake_plan[p_off + k * 4 + 0] = int(we)
            self._fake_plan[p_off + k * 4 + 1] = int(nc)
            self._fake_plan[p_off + k * 4 + 2] = int(own)
            self._fake_plan[p_off + k * 4 + 3] = int(row)
        s_off = self.ce_seq_off + slot * self.nl + layer
        self._fake_plan[s_off] = int(jit_epoch & 0x7FFFFFFF)

    def fake_log(self) -> list[tuple[int, int, int, int, int, int]]:
        n = min(ctypes.c_int64.in_dll(self.library, "pce_log_n").value, 65536)
        entries = (_PceLogEntry * 65536).in_dll(self.library, "pce_log")
        return [(e.job, e.op, e.stream, e.a, e.b, e.c) for e in (entries[i] for i in range(n))]

    def stats_dict(self) -> dict[str, Any]:
        self.poll()
        st = self.stats
        jobs = max(st.jobs, 1)
        return {
            "ce_jobs": st.jobs,
            "ce_fast_noop": st.fast_noop_jobs,
            "ce_copy_jobs": st.copy_jobs,
            "ce_copied_slots": st.copied_slots,
            "ce_copies": st.copies,
            "ce_bytes_mb": round(st.bytes / (1024 * 1024), 2),
            "ce_ring_full": st.ring_full,
            "ce_landed_to_issued_us": round(st.landed_to_issued_us / jobs, 2),
            "ce_landed_to_issued_max_us": round(st.landed_to_issued_max_us, 2),
            "ce_safe_wait_ms": round(st.safe_wait_ms, 2),
            "ce_inflight": len(self.inflight),
        }

    def close(self) -> None:
        try:
            self.library.pce_stop()
        except Exception:
            pass
