#!/usr/bin/env python3
"""Build 4 large open-source PD-disaggregated Batch Prefill & Sustained Batch Decode datasets.

Sources (100% real open-source corpora, zero synthetic filler):
  1. pd_code     : THUDM/LongBench-v2 (Code Repository Understanding, ~44.5M toks)
  2. pd_math     : open-r1/OpenR1-Math-220k (Olympiad problems + DeepSeek-R1 <think> CoT)
  3. pd_pg19     : emozilla/pg19 (Full Project Gutenberg books)
  4. pd_wildchat : allenai/WildChat-1M (Real production multi-turn GPT-4 conversations)

Output:
  /var/tmp/ziqi_pd_datasets/tokens/{pd_code,pd_math,pd_pg19,pd_wildchat}.u32le
  /var/tmp/ziqi_pd_datasets/manifest_pd_large.json  (100% compatible with bench_multimodel.py!)
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

DS_TOK_PATH = "/data01/home/ziqi.yin/models/DeepSeek-V4.1-Flash"
RAW_DIR = Path("/var/tmp/ziqi_pd_datasets/raw")
TOK_DIR = Path("/var/tmp/ziqi_pd_datasets/tokens")
LBV2_PATH = Path("/dev/shm/ziqi-megaflux-20261122/public_datasets/longbench_v2.json")
OUT_MANIFEST = Path("/var/tmp/ziqi_pd_datasets/manifest_pd_large.json")

TARGET_TOKS = {
    "pd_code": 40_000_000,      # 40M real code tokens
    "pd_math": 45_000_000,      # 45M real Olympiad math + R1 CoT tokens
    "pd_pg19": 45_000_000,      # 45M real PG-19 book tokens
    "pd_wildchat": 40_000_000,  # 40M real WildChat-1M multi-turn chat tokens
}


def encode_stream(tok, texts_iter, target_tokens: int, out_path: Path, name: str) -> int:
    t0 = time.perf_counter()
    chunks = []
    total = 0
    batch = []
    batch_chars = 0
    sep = tok.eos_token_id if tok.eos_token_id is not None else 1

    def flush():
        nonlocal total
        if not batch:
            return
        enc = tok(batch, add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        for ids in enc:
            if not ids:
                continue
            arr = np.empty(len(ids) + 1, dtype=np.uint32)
            arr[:-1] = ids
            arr[-1] = sep
            chunks.append(arr)
            total += len(arr)
            if total >= target_tokens:
                break
        batch.clear()

    for txt in texts_iter:
        if not txt or len(txt) < 64:
            continue
        # Split giant documents into ~64KB slices so fast tokenizer batches evenly without huge peak RAM
        for i in range(0, len(txt), 65536):
            batch.append(txt[i : i + 65536])
            batch_chars += min(65536, len(txt) - i)
            if batch_chars >= 2_000_000 or len(batch) >= 128:
                flush()
                batch_chars = 0
                if total >= target_tokens:
                    break
        if total >= target_tokens:
            break
    if total < target_tokens:
        flush()

    full = np.concatenate(chunks)[:target_tokens] if total >= target_tokens else np.concatenate(chunks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full.tofile(out_path)
    dt = time.perf_counter() - t0
    print(f"[{name}] Wrote {len(full)/1e6:.2f}M uint32 tokens ({out_path.stat().st_size/1e6:.1f} MB) in {dt:.1f}s", flush=True)
    return int(len(full))


def iter_lbv2_code():
    data = json.loads(LBV2_PATH.read_text())
    for item in data:
        if "Code" in item.get("domain", ""):
            yield item.get("context", "")
    # Include Structured Data & ICL only if pure Code falls short (Code alone is ~44.5M toks!)
    for item in data:
        if "Structured" in item.get("domain", ""):
            yield item.get("context", "")


def iter_openr1_math():
    pf = pq.ParquetFile(RAW_DIR / "openr1_math0.parquet")
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["problem", "solution", "generations"])
        probs = tbl["problem"].to_pylist()
        sols = tbl["solution"].to_pylist()
        gens = tbl["generations"].to_pylist()
        for p, s, g in zip(probs, sols, gens):
            parts = []
            if p:
                parts.append(f"Problem:\n{p}\n")
            if isinstance(g, list) and g and g[0]:
                parts.append(f"Reasoning:\n{g[0]}\n")
            elif s:
                parts.append(f"Solution:\n{s}\n")
            if parts:
                yield "\n".join(parts)


def iter_pg19():
    pf = pq.ParquetFile(RAW_DIR / "pg19_train0.parquet")
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["text"])
        for t in tbl["text"].to_pylist():
            if t:
                yield t


def iter_wildchat():
    pf = pq.ParquetFile(RAW_DIR / "wildchat0.parquet")
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["conversation"])
        for conv in tbl["conversation"].to_pylist():
            if not conv:
                continue
            lines = []
            for turn in conv:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if content:
                    lines.append(f"{role}: {content}")
            if lines:
                yield "\n\n".join(lines)


def slice_segments(src: str, src_len: int, cursor: int, req_len: int):
    """Return contiguous (or wrapped) segments totaling exact req_len tokens."""
    segs = []
    rem = req_len
    pos = cursor % src_len
    while rem > 0:
        take = min(rem, src_len - pos)
        segs.append({"src": src, "offset": int(pos), "length": int(take)})
        rem -= take
        pos = (pos + take) % src_len
    return segs, pos


def build_stationary_prefill(src: str, domain: str, src_len: int, n_reqs: int, req_len: int, desc: str, depth: int = 2):
    rqs = {str(r): [] for r in range(8)}
    cur = 0
    for i in range(n_reqs):
        rk = str(i % 8)
        segs, cur = slice_segments(src, src_len, cur, req_len)
        rqs[rk].append({
            "req_id": f"{domain}_p_{i}",
            "domain": domain,
            "wave": i // 8,
            "length": req_len,
            "segments": segs,
        })
    return {
        "description": desc,
        "mode": "prefill_stream",
        "max_new_tokens": 1,
        "pipeline_depth": depth,
        "rank_queues": rqs,
    }


def build_multidom_prefill(lengths_map: dict, phases: list, reqs_per_phase: int, req_len: int, desc: str):
    """8 macro phases (Code->Math->Chat->PG19 x2); each phase has reqs_per_phase*req_len tokens so EPLB adapts then shifts!"""
    rqs = {str(r): [] for r in range(8)}
    cursors = {k: 0 for k in lengths_map}
    idx = 0
    for ph_idx, (src, domain) in enumerate(phases):
        src_len = lengths_map[src]
        for j in range(reqs_per_phase):
            rk = str(j % 8)
            segs, cursors[src] = slice_segments(src, src_len, cursors[src], req_len)
            rqs[rk].append({
                "req_id": f"shift_ph{ph_idx}_{domain}_{idx}",
                "domain": domain,
                "wave": ph_idx,
                "length": req_len,
                "segments": segs,
            })
            idx += 1
    return {
        "description": desc,
        "mode": "prefill_stream",
        "max_new_tokens": 1,
        "pipeline_depth": 2,
        "rank_queues": rqs,
    }


def build_sustained_decode(
    phases: list, lengths_map: dict, batch_total: int, prompt_len: int, max_new: int, desc: str
):
    """Sustained PD D-node high-batch decode across multiple waves/phases (total decode steps = len(phases) * max_new!)."""
    assert batch_total % 8 == 0
    per_rank = batch_total // 8
    rqs = {str(r): [] for r in range(8)}
    cursors = {k: int(v * 0.6) for k, v in lengths_map.items()}  # start from distinct corpus region
    idx = 0
    for w_idx, (src, domain) in enumerate(phases):
        src_len = lengths_map[src]
        for j in range(batch_total):
            rk = str(j % 8)
            segs, cursors[src] = slice_segments(src, src_len, cursors[src], prompt_len)
            rqs[rk].append({
                "req_id": f"dec_w{w_idx}_{domain}_{idx}",
                "domain": domain,
                "wave": w_idx,
                "length": prompt_len,
                "segments": segs,
            })
            idx += 1
    return {
        "description": desc,
        "mode": "decode_stream",
        "max_new_tokens": max_new,
        "pipeline_depth": per_rank,
        "rank_queues": rqs,
    }


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    print("Loading DeepSeek-V4.1-Flash fast tokenizer ...", flush=True)
    tok = AutoTokenizer.from_pretrained(DS_TOK_PATH, trust_remote_code=True)

    sources = {}
    lens = {}
    builders = [
        ("pd_code", iter_lbv2_code),
        ("pd_math", iter_openr1_math),
        ("pd_pg19", iter_pg19),
        ("pd_wildchat", iter_wildchat),
    ]
    for name, fn in builders:
        out_p = TOK_DIR / f"{name}.u32le"
        if out_p.exists() and out_p.stat().st_size >= TARGET_TOKS[name] * 4 * 0.8:
            n = out_p.stat().st_size // 4
            print(f"[{name}] Reusing existing {n/1e6:.2f}M tokens at {out_p}", flush=True)
        else:
            n = encode_stream(tok, fn(), TARGET_TOKS[name], out_p, name)
        sources[name] = {"path": str(out_p), "dtype": "uint32"}
        lens[name] = n

    suites = {}
    # ---- 4 LARGE PD BATCH PREFILL SUITES (P-Cluster) ----
    # 1. CodeRepo: 256 x 128K = 33.55M tokens (~512 steps DP=8 / ~4096 steps DP=1)
    suites["PD_P1_CodeRepo_32M"] = build_stationary_prefill(
        "pd_code", "code", lens["pd_code"], n_reqs=256, req_len=131072,
        desc="PD P-Node Stationary Code Repo Batch Prefill: THUDM/LongBench-v2 Code (256 x 128K = 33.55M tokens)",
        depth=2,
    )
    # 2. MathCoT: 1024 x 32K = 33.55M tokens (~512 steps DP=8 / ~4096 steps DP=1)
    suites["PD_P2_MathCoT_32M"] = build_stationary_prefill(
        "pd_math", "math", lens["pd_math"], n_reqs=1024, req_len=32768,
        desc="PD P-Node Stationary Olympiad Math CoT Batch Prefill: open-r1/OpenR1-Math-220k (1024 x 32K = 33.55M tokens)",
        depth=4,
    )
    # 3. PG-19 Books: 512 x 64K = 33.55M tokens (~512 steps DP=8 / ~4096 steps DP=1)
    suites["PD_P3_PG19_32M"] = build_stationary_prefill(
        "pd_pg19", "book", lens["pd_pg19"], n_reqs=512, req_len=65536,
        desc="PD P-Node Stationary Long-Book Batch Prefill: emozilla/pg19 (512 x 64K = 33.55M tokens)",
        depth=2,
    )
    # 4. MultiDomShift: 8 macro phases x 8.39M tokens = 67.11M tokens (~1024 steps DP=8 / ~8192 steps DP=1)
    shift_phases_p = [
        ("pd_code", "code"), ("pd_math", "math"), ("pd_wildchat", "chat"), ("pd_pg19", "book"),
        ("pd_code", "code"), ("pd_math", "math"), ("pd_wildchat", "chat"), ("pd_pg19", "book"),
    ]
    suites["PD_P4_MultiDomShift_64M"] = build_multidom_prefill(
        lens, shift_phases_p, reqs_per_phase=128, req_len=65536,
        desc="PD P-Node 8-Phase Macro Domain-Shift Batch Prefill: Code->Math->WildChat->PG19 x2 (1024 x 64K = 67.11M tokens)",
    )

    # ---- 4 LARGE PD SUSTAINED BATCH DECODE SUITES (D-Cluster) ----
    # 5. CodeGen B=128 x 1024 x 3 waves = 3,072 continuous decode steps
    suites["PD_D1_CodeGen_B128_3k"] = build_sustained_decode(
        [("pd_code", "code")] * 3, lens, batch_total=128, prompt_len=4096, max_new=1024,
        desc="PD D-Node Sustained Code Generation Batch Decode: B=128, 4K ctx, 3 waves x 1024 = 3,072 decode steps",
    )
    # 6. MathCoT B=128 x 2048 x 2 waves = 4,096 continuous R1 CoT decode steps
    suites["PD_D2_MathCoT_B128_4k"] = build_sustained_decode(
        [("pd_math", "math")] * 2, lens, batch_total=128, prompt_len=2048, max_new=2048,
        desc="PD D-Node Long-CoT Math Reasoning Batch Decode: B=128, 2K ctx, 2 waves x 2048 = 4,096 decode steps",
    )
    # 7. PG-19 Long-KV B=64 x 1024 x 3 waves = 3,072 continuous 16K-KV decode steps
    suites["PD_D3_PG19_LongKV_B64_3k"] = build_sustained_decode(
        [("pd_pg19", "book")] * 3, lens, batch_total=64, prompt_len=16384, max_new=1024,
        desc="PD D-Node Long-Context KV Batch Decode: PG-19 B=64, 16K ctx, 3 waves x 1024 = 3,072 decode steps",
    )
    # 8. MultiDomShift B=128 x 1024 x 4 phases = 4,096 decode steps across 4 domain shifts
    suites["PD_D4_MultiDomShift_B128_4k"] = build_sustained_decode(
        [("pd_code", "code"), ("pd_math", "math"), ("pd_wildchat", "chat"), ("pd_pg19", "book")],
        lens, batch_total=128, prompt_len=4096, max_new=1024,
        desc="PD D-Node 4-Phase Macro Domain-Shift Batch Decode: Code->Math->WildChat->PG19, B=128, 4 x 1024 = 4,096 decode steps",
    )

    manifest = {"sources": sources, "suites": suites}
    OUT_MANIFEST.write_text(json.dumps(manifest))
    print(f"\n=== BUILT {OUT_MANIFEST} ({OUT_MANIFEST.stat().st_size/1e6:.2f} MB) ===", flush=True)
    for k, v in suites.items():
        nreq = sum(len(q) for q in v["rank_queues"].values())
        intok = sum(r["length"] for q in v["rank_queues"].values() for r in q)
        outtok = nreq * v["max_new_tokens"]
        print(f"  {k:30s} mode={v['mode']:14s} reqs={nreq:4d} in={intok/1e6:5.2f}M out={outtok/1e6:5.2f}M depth={v['pipeline_depth']}", flush=True)


if __name__ == "__main__":
    main()
