#!/usr/bin/env python3
"""Build the PCLB real-corpus natural-distribution single-document prefill benchmark suites (C1/C2/C3).

100% genuine single documents from public corpora — ZERO fake mid-document EOS,
ZERO cross-document concatenation, ZERO token repetition padding:

  Long-context domains (32K - 128K natural single documents):
    1. book      : emozilla/pg19 (Project Gutenberg books, pg19_train0.parquet)
    2. code      : THUDM/LongBench-v2 Code Repository Understanding
    3. single_qa : THUDM/LongBench-v2 Single-Document QA (Legal/Financial/Academic)
    4. multi_qa  : THUDM/LongBench-v2 Multi-Document QA (Reports/News/Papers)
    5. struct    : THUDM/LongBench-v2 Long Structured Data Understanding (Tables/JSON/CSV/Logs)
    6. icl       : THUDM/LongBench-v2 Long In-Context Learning
    7. dialogue  : THUDM/LongBench-v2 Long-dialogue History Understanding

  Short/medium production background domains (untouched natural length):
    8. math      : open-r1/OpenR1-Math-220k (4K - 24K natural math problem + R1 CoT)
    9. chat      : allenai/WildChat-1M (2K - 16K natural multi-turn conversation)

Generated suites in <out-dir>/manifest_pd_natural_v3.json (both 16M fast-ablation & 32M official):
  - C1_PG19_Long64K_{16M,32M}        : 256 / 512 unique PG-19 books x 64K (stationary anchor, depth=2)
  - C2_LongBench_NaturalMix_{16M,32M}: Natural-length (32K-128K) single docs across 7 domains (depth=2)
  - C3_ProdGateway_Shift_{16M,32M}   : ~75% tokens 48K-128K long docs + ~25% tokens 2K-20K Math/WildChat,
                                       with slow multi-tenant hotspot drift (depth=4)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

MAX_LEN = 131_072       # 128K cap (fits max_model_len=135168 with margin)
TARGET_16M = 16_777_216  # 16 Mi tokens
TARGET_32M = 33_554_432  # 32 Mi tokens

_W_PRIMARY_TOK = None
_W_SECONDARY_TOK = None


def _init_worker(primary_tok_path: str, secondary_tok_path: str | None) -> None:
    global _W_PRIMARY_TOK, _W_SECONDARY_TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _W_PRIMARY_TOK = AutoTokenizer.from_pretrained(primary_tok_path, trust_remote_code=True)
    if secondary_tok_path:
        _W_SECONDARY_TOK = AutoTokenizer.from_pretrained(secondary_tok_path, trust_remote_code=True)
    else:
        _W_SECONDARY_TOK = None


def _tok_one(args: tuple[int, str, int, int, int]):
    """Tokenize one unbroken raw document (single tokenizer or dual-tokenizer common-prefix alignment)."""
    idx, text, min_tok, max_tok, max_chars = args
    if not text:
        return None
    # Trim raw chars generously so worst-case ~2 chars/tok covers max_tok without wasting CPU on huge repos.
    s = text[:max_chars] if len(text) > max_chars else text

    if _W_SECONDARY_TOK is not None:
        sec_ids = _W_SECONDARY_TOK.encode(s, add_special_tokens=False)
        if len(sec_ids) < min_tok:
            return None
        prim_ids = _W_PRIMARY_TOK.encode(s, add_special_tokens=False)
        if len(prim_ids) < min_tok:
            return None
        # Common prefix length guarantees identical token counts across models without repetition padding.
        length = min(len(sec_ids), len(prim_ids), max_tok)
        if length < min_tok:
            return None
        return (
            idx,
            np.asarray(prim_ids[:length], dtype=np.uint32),
            np.asarray(sec_ids[:length], dtype=np.uint32),
        )

    prim_ids = _W_PRIMARY_TOK.encode(s, add_special_tokens=False)
    if len(prim_ids) < min_tok:
        return None
    length = min(len(prim_ids), max_tok)
    return (idx, np.asarray(prim_ids[:length], dtype=np.uint32), None)


def tokenize_corpus(
    name: str,
    texts: list[str],
    min_tok: int,
    max_tok: int,
    max_chars: int,
    tok_dir: Path,
    primary_tok_path: str,
    secondary_tok_path: str | None,
    num_workers: int,
) -> list[list[int]]:
    """Tokenize raw documents in parallel; emit uint32 little-endian binary token files + doc spans."""
    t0 = time.perf_counter()
    prim_path = tok_dir / f"v3_{name}_primary.u32le"
    sec_path = tok_dir / f"v3_{name}_secondary.u32le"
    idx_path = tok_dir / f"v3_{name}.docs.json"

    has_cache = prim_path.exists() and idx_path.exists() and (secondary_tok_path is None or sec_path.exists())
    if has_cache:
        docs = json.loads(idx_path.read_text())
        print(f"[reuse] {name:10s}: {len(docs):5d} docs, {sum(d[1] for d in docs) / 1e6:6.2f}M toks", flush=True)
        return docs

    tasks = [(i, txt, min_tok, max_tok, max_chars) for i, txt in enumerate(texts)]
    results = []
    chunksize = max(1, min(16, len(tasks) // max(1, num_workers * 2) + 1))
    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker,
        initargs=(primary_tok_path, secondary_tok_path),
    ) as ex:
        for res in ex.map(_tok_one, tasks, chunksize=chunksize):
            if res is not None:
                results.append(res)
    results.sort(key=lambda x: x[0])

    prim_chunks, sec_chunks, docs = [], [], []
    off = 0
    for _, prim_a, sec_a in results:
        length = len(prim_a)
        if sec_a is not None:
            assert length == len(sec_a)
            sec_chunks.append(sec_a)
        prim_chunks.append(prim_a)
        docs.append([off, length])
        off += length

    tok_dir.mkdir(parents=True, exist_ok=True)
    np.concatenate(prim_chunks).tofile(prim_path)
    if secondary_tok_path is not None:
        np.concatenate(sec_chunks).tofile(sec_path)
    idx_path.write_text(json.dumps(docs))

    lens = [d[1] for d in docs]
    dt = time.perf_counter() - t0
    print(
        f"[built] {name:10s}: {len(docs):5d} docs, {off / 1e6:6.2f}M toks "
        f"(min={min(lens) / 1000:.1f}K med={np.median(lens) / 1000:.1f}K max={max(lens) / 1000:.1f}K) in {dt:.1f}s",
        flush=True,
    )
    return docs


def load_raw_corpora(raw_dir: Path) -> dict[str, list[str]]:
    t0 = time.perf_counter()
    required = [
        "longbench_v2.json",
        "pg19_train0.parquet",
        "openr1_math0.parquet",
        "wildchat0.parquet",
    ]
    missing = [f for f in required if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw corpora in {raw_dir}: {', '.join(missing)}. "
            f"Run `python3 datasets/download_raw_corpora.py --raw-dir {raw_dir}` first."
        )

    raw: dict[str, list[str]] = {}

    # 1. LongBench-v2 (6 domains)
    lb = json.loads((raw_dir / "longbench_v2.json").read_text())
    lb_map = {
        "code": lambda d: "Code" in d,
        "single_qa": lambda d: "Single-Document" in d,
        "multi_qa": lambda d: "Multi-Document" in d,
        "struct": lambda d: "Structured" in d,
        "icl": lambda d: "In-context" in d,
        "dialogue": lambda d: "dialogue" in d.lower(),
    }
    for name, pred in lb_map.items():
        raw[name] = [
            x["context"]
            for x in lb
            if pred(x.get("domain", "")) and len(x.get("context", "")) >= 60_000
        ]

    # 2. PG-19 books (>= 100K chars -> >= ~24K-32K tokens)
    pf = pq.ParquetFile(raw_dir / "pg19_train0.parquet")
    pg_docs = []
    for rg in range(pf.num_row_groups):
        for t in pf.read_row_group(rg, columns=["text"])["text"].to_pylist():
            if t and len(t) >= 100_000:
                pg_docs.append(t)
    raw["book"] = pg_docs

    # 3. OpenR1-Math-220k problems + R1 CoT (>= 12K chars -> ~3.5K-20K tokens)
    pf = pq.ParquetFile(raw_dir / "openr1_math0.parquet")
    math_docs = []
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["problem", "generations", "solution"])
        for p, g, s in zip(
            tbl["problem"].to_pylist(),
            tbl["generations"].to_pylist(),
            tbl["solution"].to_pylist(),
        ):
            parts = []
            if p:
                parts.append(f"Problem:\n{p}\n")
            if isinstance(g, list) and g and g[0]:
                parts.append(f"Reasoning:\n{g[0]}\n")
            elif s:
                parts.append(f"Solution:\n{s}\n")
            txt = "\n".join(parts)
            if len(txt) >= 12_000:
                math_docs.append(txt)
    raw["math"] = math_docs

    # 4. WildChat-1M multi-turn conversations (>= 6K chars -> ~2K-14K tokens)
    pf = pq.ParquetFile(raw_dir / "wildchat0.parquet")
    chat_docs = []
    for rg in range(pf.num_row_groups):
        for conv in pf.read_row_group(rg, columns=["conversation"])["conversation"].to_pylist():
            if not conv:
                continue
            lines = []
            for turn in conv:
                c = turn.get("content", "")
                if c:
                    lines.append(f"{turn.get('role', 'user')}: {c}")
            txt = "\n\n".join(lines)
            if len(txt) >= 6_000:
                chat_docs.append(txt)
    raw["chat"] = chat_docs

    print(
        f"[raw] Loaded in {time.perf_counter() - t0:.1f}s: "
        + ", ".join(f"{k}={len(v)}" for k, v in raw.items()),
        flush=True,
    )
    return raw


def assign_balanced_queues(items: list[dict], depth: int, desc: str, num_ranks: int) -> dict:
    """Assign requests across `num_ranks` queues by smallest cumulative token count."""
    rqs = {str(r): [] for r in range(num_ranks)}
    rk_tot = [0] * num_ranks
    for idx, it in enumerate(items):
        rk = min(range(num_ranks), key=lambda r: rk_tot[r])
        req = dict(it)
        req["wave"] = idx // num_ranks
        rqs[str(rk)].append(req)
        rk_tot[rk] += req["length"]
    return {
        "description": desc,
        "mode": "prefill_stream",
        "max_new_tokens": 1,
        "pipeline_depth": depth,
        "rank_queues": rqs,
    }


def make_item(req_id: str, domain: str, src_key: str, off: int, length: int) -> dict:
    return {
        "req_id": req_id,
        "domain": domain,
        "length": int(length),
        "segments": [{"src": src_key, "offset": int(off), "length": int(length)}],
    }


def build_c1_pg19(book_docs: list[list[int]], target_toks: int, num_ranks: int) -> dict:
    """C1: Stationary long-context anchor — unique real PG-19 books, exact 65536 tokens each."""
    qual = [d for d in book_docs if d[1] >= 65536]
    n_req = target_toks // 65536
    assert len(qual) >= n_req, f"Need {n_req} >=64K PG-19 books, only have {len(qual)}"
    items = [
        make_item(f"c1_book_{i}", "book", "v3_book", qual[i][0], 65536)
        for i in range(n_req)
    ]
    return assign_balanced_queues(
        items,
        depth=2,
        desc=(
            f"C1 Stationary PG-19 Long64K ({n_req} unique real books x 64K = "
            f"{n_req * 65536 / 1e6:.2f}M toks, 0 fake EOS)"
        ),
        num_ranks=num_ranks,
    )


def build_c2_natural_mix(
    docs_by_dom: dict[str, list[list[int]]],
    target_toks: int,
    num_ranks: int,
    seed: int = 20261129,
) -> tuple[dict, Counter]:
    """C2: Natural-length (32K-128K) single docs from all 6 LongBench-v2 domains + PG-19."""
    rng = random.Random(seed)
    lb_doms = ["code", "single_qa", "multi_qa", "struct", "icl", "dialogue"]
    pool = []
    for dom in lb_doms:
        for i, (off, length) in enumerate(docs_by_dom[dom]):
            if length >= 32768:
                pool.append((dom, f"v3_{dom}", off, min(length, MAX_LEN), f"{dom}_{i}"))

    # Use tail PG-19 books starting at index 512 so C2 is disjoint from C1_32M.
    pg_extra = [d for d in docs_by_dom["book"][512:] if d[1] >= 32768]
    if len(pg_extra) < 60:
        pg_extra = [d for d in docs_by_dom["book"] if d[1] >= 32768][-80:]
    rng.shuffle(pg_extra)
    for i, (off, length) in enumerate(pg_extra[:65]):
        pool.append(("book", "v3_book", off, min(length, MAX_LEN), f"book_x{i}"))

    rng.shuffle(pool)
    full_seq = list(pool)
    cyc = 1
    while sum(x[3] for x in full_seq) < target_toks + 262144:
        extra = list(pool)
        rng.shuffle(extra)
        full_seq.extend([(d, s, o, l, f"{u}_r{cyc}") for d, s, o, l, u in extra])
        cyc += 1

    items = []
    tot = 0
    for idx, (dom, src_key, off, length, uid) in enumerate(full_seq):
        if tot >= target_toks:
            break
        rem = target_toks - tot
        use_l = length if length <= rem else max(32768, rem)
        if use_l > length:
            use_l = length
        items.append(make_item(f"c2_{idx}_{uid}", dom, src_key, off, use_l))
        tot += use_l

    dom_toks: Counter = Counter()
    for it in items:
        dom_toks[it["domain"]] += it["length"]
    mean_l = tot / len(items)
    desc = (
        f"C2 LongBench+PG19 Natural Single-Doc Mix ({len(items)} docs, 32K-128K natural len "
        f"avg={mean_l / 1000:.1f}K, {tot / 1e6:.2f}M toks, zero artificial waves)"
    )
    return assign_balanced_queues(items, depth=2, desc=desc, num_ranks=num_ranks), dom_toks


def build_c3_prod_gateway(
    docs_by_dom: dict[str, list[list[int]]],
    target_toks: int,
    num_ranks: int,
    seed: int = 20261131,
) -> tuple[dict, Counter]:
    """C3: Production API Gateway (~75% tokens 48K-128K long docs + ~25% tokens 2K-20K Math/WildChat)."""
    rng = random.Random(seed)
    long_doms = ["code", "single_qa", "multi_qa", "struct", "icl", "dialogue", "book"]
    short_doms = ["math", "chat"]

    queues = {}
    for dom in long_doms:
        src_docs = docs_by_dom[dom][512:] if dom == "book" and len(docs_by_dom[dom]) > 560 else docs_by_dom[dom]
        q = [(off, min(length, MAX_LEN)) for off, length in src_docs if length >= 49152]
        if not q:
            q = [(off, min(length, MAX_LEN)) for off, length in docs_by_dom[dom] if length >= 32768]
        rng.shuffle(q)
        queues[dom] = q
    for dom in short_doms:
        q = [(off, length) for off, length in docs_by_dom[dom]]
        rng.shuffle(q)
        queues[dom] = q

    cursors = {d: 0 for d in queues}

    def pop_doc(dom: str) -> tuple[int, int]:
        q = queues[dom]
        c = cursors[dom]
        if c >= len(q):
            rng.shuffle(q)
            c = 0
        cursors[dom] = c + 1
        return q[c]

    items = []
    tot = 0
    long_toks = 0
    short_toks = 0
    window_start = 0
    active_long = rng.sample(long_doms, 2)
    idx = 0
    while tot < target_toks:
        # Slow multi-tenant hotspot drift every ~2.1M tokens
        if tot - window_start >= 2_100_000:
            window_start = tot
            avail = [d for d in long_doms if d not in active_long]
            active_long = rng.sample(avail, 2)

        long_frac = long_toks / max(1, tot)
        pick_long = (tot == 0) or (long_frac < 0.75)
        if pick_long:
            dom = rng.choice(active_long) if rng.random() < 0.70 else rng.choice(long_doms)
            off, length = pop_doc(dom)
            long_toks += length
        else:
            dom = "math" if rng.random() < 0.55 else "chat"
            off, length = pop_doc(dom)
            short_toks += length

        items.append(make_item(f"c3_{idx}_{dom}", dom, f"v3_{dom}", off, length))
        tot += length
        idx += 1

    dom_toks: Counter = Counter()
    for it in items:
        dom_toks[it["domain"]] += it["length"]
    desc = (
        f"C3 ProdGateway Natural Multi-Tenant Mix ({len(items)} reqs, {long_toks / tot * 100:.1f}% long 48K-128K + "
        f"{short_toks / tot * 100:.1f}% real Math/WildChat 2K-20K, {tot / 1e6:.2f}M toks, depth=4)"
    )
    return assign_balanced_queues(items, depth=4, desc=desc, num_ranks=num_ranks), dom_toks


def write_secondary_tok_cache(
    suite_name: str,
    suite_obj: dict,
    sec_arrays: dict[str, np.ndarray],
    cache_dir: Path,
    num_ranks: int,
) -> None:
    """Write per-suite secondary tokenizer cache directly from raw-tokenized uint32 arrays."""
    out = {}
    for rk_str, items in suite_obj["rank_queues"].items():
        for i, it in enumerate(items):
            seg = it["segments"][0]
            arr = sec_arrays[seg["src"]]
            off, length = seg["offset"], seg["length"]
            out[f"{rk_str}:{i}"] = arr[off : off + length].tolist()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{suite_name}_dp{num_ranks}_ctx0.json"
    cache_path.write_text(json.dumps(out))
    print(
        f"[sec_cache] {suite_name:34s}: {len(out):4d} reqs -> {cache_path.name} "
        f"({cache_path.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )


def export_suite_jsonl(
    suite_name: str,
    suite_obj: dict,
    prim_arrays: dict[str, np.ndarray],
    jsonl_dir: Path,
) -> None:
    """Export flat request-order JSONL containing prompt_token_ids for generic serving harnesses."""
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    out_path = jsonl_dir / f"{suite_name}.jsonl"

    # Interleave rank queues back into wave order for sequential arrival replay.
    ranked = [suite_obj["rank_queues"][str(r)] for r in range(len(suite_obj["rank_queues"]))]
    max_len = max((len(q) for q in ranked), default=0)
    ordered = []
    for i in range(max_len):
        for q in ranked:
            if i < len(q):
                ordered.append(q[i])

    with open(out_path, "w", encoding="utf-8") as f:
        for it in ordered:
            seg = it["segments"][0]
            arr = prim_arrays[seg["src"]]
            off, length = seg["offset"], seg["length"]
            row = {
                "req_id": it["req_id"],
                "domain": it["domain"],
                "wave": it["wave"],
                "length": length,
                "prompt_token_ids": arr[off : off + length].tolist(),
            }
            f.write(json.dumps(row) + "\n")
    print(
        f"[jsonl]     {suite_name:34s}: {len(ordered):4d} reqs -> {out_path.name} "
        f"({out_path.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing downloaded raw corpora (default: data/raw).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/pclb_v3"),
        help="Output directory for tokenized binaries and suite manifests (default: data/pclb_v3).",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="Primary HuggingFace tokenizer ID or local model path (e.g., deepseek-ai/DeepSeek-V3).",
    )
    parser.add_argument(
        "--secondary-tokenizer",
        type=str,
        default=None,
        help=(
            "Optional second tokenizer ID or local path for dual-model common-prefix length alignment "
            "(writes aligned uint32 binaries and per-suite token caches)."
        ),
    )
    parser.add_argument(
        "--num-ranks",
        type=int,
        default=8,
        help="Number of balanced rank queues in the output manifest (default: 8).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(24, os.cpu_count() or 8),
        help="Number of parallel tokenization worker processes (default: min(24, cpu_count)).",
    )
    parser.add_argument(
        "--export-jsonl",
        action="store_true",
        help="Also export flat per-suite .jsonl files with prompt_token_ids for standalone serving clients.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_all = time.perf_counter()

    out_dir = args.out_dir
    tok_dir = out_dir / "tokens_v3"
    out_manifest = out_dir / "manifest_pd_natural_v3.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_corpora(args.raw_dir)

    specs = [
        ("book",      raw["book"],      32768, MAX_LEN, 750_000),
        ("code",      raw["code"],      32768, MAX_LEN, 700_000),
        ("single_qa", raw["single_qa"], 32768, MAX_LEN, 750_000),
        ("multi_qa",  raw["multi_qa"],  32768, MAX_LEN, 750_000),
        ("struct",    raw["struct"],    32768, MAX_LEN, 700_000),
        ("icl",       raw["icl"],       32768, MAX_LEN, 750_000),
        ("dialogue",  raw["dialogue"],  32768, MAX_LEN, 750_000),
        ("math",      raw["math"],       4096,  24576, 120_000),
        ("chat",      raw["chat"],       2048,  16384,  80_000),
    ]
    docs_by_dom = {}
    sources = {}
    for name, texts, mn, mx, mch in specs:
        docs_by_dom[name] = tokenize_corpus(
            name=name,
            texts=texts,
            min_tok=mn,
            max_tok=mx,
            max_chars=mch,
            tok_dir=tok_dir,
            primary_tok_path=args.tokenizer,
            secondary_tok_path=args.secondary_tokenizer,
            num_workers=args.num_workers,
        )
        sources[f"v3_{name}"] = {
            "path": str((tok_dir / f"v3_{name}_primary.u32le").resolve()),
            "dtype": "uint32",
        }

    # Build 6 suites (3 x 16M fast ablation + 3 x 32M official; 16M is an exact prefix of 32M)
    suites = {}
    suites["C1_PG19_Long64K_16M"] = build_c1_pg19(docs_by_dom["book"], TARGET_16M, args.num_ranks)
    suites["C1_PG19_Long64K_32M"] = build_c1_pg19(docs_by_dom["book"], TARGET_32M, args.num_ranks)

    c2_16, _ = build_c2_natural_mix(docs_by_dom, TARGET_16M, args.num_ranks, seed=20261129)
    c2_32, _ = build_c2_natural_mix(docs_by_dom, TARGET_32M, args.num_ranks, seed=20261129)
    suites["C2_LongBench_NaturalMix_16M"] = c2_16
    suites["C2_LongBench_NaturalMix_32M"] = c2_32

    c3_16, _ = build_c3_prod_gateway(docs_by_dom, TARGET_16M, args.num_ranks, seed=20261131)
    c3_32, _ = build_c3_prod_gateway(docs_by_dom, TARGET_32M, args.num_ranks, seed=20261131)
    suites["C3_ProdGateway_Shift_16M"] = c3_16
    suites["C3_ProdGateway_Shift_32M"] = c3_32

    manifest = {
        "tokenizer": args.tokenizer,
        "secondary_tokenizer": args.secondary_tokenizer,
        "sources": sources,
        "suites": suites,
    }
    out_manifest.write_text(json.dumps(manifest))
    print(f"\n[manifest] Wrote {out_manifest} ({out_manifest.stat().st_size / 1e6:.2f} MB)", flush=True)

    for sname, sobj in suites.items():
        all_items = [it for rk in sobj["rank_queues"].values() for it in rk]
        lens = [it["length"] for it in all_items]
        dc: Counter = Counter()
        for it in all_items:
            dc[it["domain"]] += it["length"]
        rk_t = [sum(it["length"] for it in sobj["rank_queues"][str(r)]) for r in range(args.num_ranks)]
        skew = (max(rk_t) - min(rk_t)) / (sum(rk_t) / args.num_ranks) * 100
        dom_str = " ".join(f"{k}:{v / 1e6:.1f}M" for k, v in dc.most_common())
        print(
            f"  {sname:30s}: n={len(lens):4d} tot={sum(lens) / 1e6:5.2f}M "
            f"len=[{min(lens) / 1000:.1f}K, med={np.median(lens) / 1000:.1f}K, "
            f"p90={np.percentile(lens, 90) / 1000:.1f}K, max={max(lens) / 1000:.1f}K] "
            f"dp_skew={skew:.2f}% | {dom_str}",
            flush=True,
        )

    if args.secondary_tokenizer:
        sec_arrays = {
            f"v3_{name}": np.memmap(tok_dir / f"v3_{name}_secondary.u32le", dtype=np.uint32, mode="r")
            for name, *_ in specs
        }
        cache_dir = out_dir / "tok_cache" / "secondary"
        for sname, sobj in suites.items():
            write_secondary_tok_cache(sname, sobj, sec_arrays, cache_dir, args.num_ranks)

    if args.export_jsonl:
        prim_arrays = {
            f"v3_{name}": np.memmap(tok_dir / f"v3_{name}_primary.u32le", dtype=np.uint32, mode="r")
            for name, *_ in specs
        }
        jsonl_dir = out_dir / "jsonl"
        for sname, sobj in suites.items():
            export_suite_jsonl(sname, sobj, prim_arrays, jsonl_dir)

    print(f"\n[DONE] Built all PCLB v3_natural suites in {time.perf_counter() - t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
