#!/usr/bin/env python3
"""
Unified Multi-Model & Multi-Engine (SGLang + vLLM) Prefill & Decode Benchmark Client.

Key features:
  1. Model-accurate tokenization: decodes real text from the DeepSeek-tokenized manifest
     sources (MRCR, Code, Chinese, arXiv, Gov, Book, Chat, Meeting, Wiki) once per model
     tokenizer and caches exact-length token IDs under `tok_cache/<model_tag>/` so every
     model family (DeepSeek, GLM-5.3, HY-4, Inkling, Mistral-Large-3) runs on REAL
     domain-authentic text with zero vocab-overflow bugs and zero runtime tokenizer overhead.
  2. Engine-agnostic:
       --engine sglang : uses /generate (with input_ids, routed_dp_rank) + /flush_cache
       --engine vllm   : uses /v1/completions (with prompt=input_ids, stream=True/False)
  3. Measures BOTH real Prefill E2E (wall_s, prefill_tok_s, TTFT p50/p95/p99) AND
     real Decode E2E (wall_s, decode_tok_s, TPOT/step_ms p50/p95, TTFT p50/p95)!
"""
import argparse
import asyncio
import json
import os
import statistics as st
import time
from collections import defaultdict
from pathlib import Path

import aiohttp
import numpy as np

DS_TOKENIZER_PATH = "/data01/home/ziqi.yin/models/DeepSeek-V4.1-Flash"
TOK_CACHE_ROOT = Path(
    os.environ.get("BENCH_TOK_CACHE_ROOT", "/dev/shm/ziqi-vllm-pclb/dsa_topk/bench_unified/tok_cache")
)
ADMIN_KEY = os.environ.get("ADMIN_API_KEY", "mf-local-admin")


class TokenStore:
    def __init__(self, sources):
        self.arrs = {}
        for k, v in sources.items():
            dt = np.uint32 if v["dtype"] == "uint32" else np.int32
            self.arrs[k] = np.memmap(v["path"], dtype=dt, mode="r")

    def materialize(self, segments):
        if len(segments) == 1:
            s = segments[0]
            return self.arrs[s["src"]][s["offset"] : s["offset"] + s["length"]].astype(np.int64).tolist()
        parts = [
            self.arrs[s["src"]][s["offset"] : s["offset"] + s["length"]].astype(np.int64)
            for s in segments
        ]
        return np.concatenate(parts).tolist()


def build_or_load_payloads(manifest, suite_name, model_path, model_tag, dp_size, max_ctx_len=0):
    """Return dict[(rk_str, idx)] -> list[int] tokenized for `model_path`."""
    suite = manifest["suites"][suite_name]
    is_ds_native = (
        not model_path
        or "DeepSeek-V4.1" in model_path
        or model_tag in ("dsv41", "deepseek")
    )
    cache_path = TOK_CACHE_ROOT / model_tag / f"{suite_name}_dp{dp_size}_ctx{max_ctx_len}.json"
    if not is_ds_native and cache_path.exists():
        raw = json.loads(cache_path.read_text())
        return {(k.split(":")[0], int(k.split(":")[1])): v for k, v in raw.items()}

    store = TokenStore(manifest["sources"])
    ds_payloads = {}
    for rk_str, items in suite["rank_queues"].items():
        if dp_size > 0 and int(rk_str) >= dp_size:
            continue
        for i, item in enumerate(items):
            ids = store.materialize(item["segments"])
            if max_ctx_len > 0 and len(ids) > max_ctx_len:
                ids = ids[:max_ctx_len]
            ds_payloads[(rk_str, i)] = ids

    if is_ds_native:
        return ds_payloads

    # Re-tokenize real text with target model's tokenizer and preserve exact target lengths!
    from transformers import AutoTokenizer

    print(f"[tok_cache] Building {model_tag} payloads for {suite_name} from {model_path} ...", flush=True)
    ds_tok = AutoTokenizer.from_pretrained(DS_TOKENIZER_PATH, trust_remote_code=True)
    tgt_tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    pad_tid = tgt_tok.eos_token_id or tgt_tok.bos_token_id or 1
    out = {}
    for key, ds_ids in ds_payloads.items():
        target_len = len(ds_ids)
        # Decode chunks of 32K for speed
        txt = ds_tok.decode(ds_ids, skip_special_tokens=True)
        ids = tgt_tok.encode(txt, add_special_tokens=False)
        if len(ids) == 0:
            ids = [pad_tid] * target_len
        elif len(ids) < target_len:
            # Repeat real domain tokens cleanly to match exact benchmark length
            reps = (target_len + len(ids) - 1) // len(ids)
            ids = (ids * reps)[:target_len]
        else:
            ids = ids[:target_len]
        out[key] = [int(x) for x in ids]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({f"{k[0]}:{k[1]}": v for k, v in out.items()}))
    print(f"[tok_cache] Saved {len(out)} prompts -> {cache_path}", flush=True)
    return out


async def flush_cache(session, base, engine):
    if engine == "vllm":
        try:
            async with session.post(base + "/reset_prefix_cache", timeout=aiohttp.ClientTimeout(total=30)) as r:
                await r.read()
        except Exception:
            pass
        await asyncio.sleep(0.2)
        return True
    hdrs = {"Authorization": f"Bearer {os.environ.get('SGLANG_ADMIN_API_KEY', 'mf-local-admin')}"}
    for _ in range(30):
        try:
            async with session.post(base + "/flush_cache", headers=hdrs, timeout=aiohttp.ClientTimeout(total=60)) as r:
                if r.status == 200:
                    await asyncio.sleep(0.3)
                    return True
        except Exception:
            pass
        await asyncio.sleep(0.5)
    print(f"[WARN] flush_cache failed on {base}", flush=True)
    return False


async def wait_idle(session, base, engine, timeout=300):
    if engine == "vllm":
        await asyncio.sleep(0.2)
        return 0.0
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            async with session.get(base + "/metrics", timeout=aiohttp.ClientTimeout(total=30)) as r:
                if r.status != 200:
                    return None
                txt = await r.text()
            run = q = 0.0
            for line in txt.splitlines():
                if line.startswith("sglang:num_running_reqs"):
                    run += float(line.split()[-1])
                elif line.startswith("sglang:num_queue_reqs"):
                    q += float(line.split()[-1])
            if run == 0 and q == 0:
                return round(time.time() - t0, 2)
        except Exception:
            return None
        await asyncio.sleep(0.3)
    return -1


async def send_req_sglang(session, base, item, ids, dp_rank, max_new_tokens, stream, rid, t_wave0, route_dp=True):
    sp = dict(max_new_tokens=int(max_new_tokens), temperature=0.0, ignore_eos=True)
    body = dict(
        input_ids=ids,
        sampling_params=sp,
        stream=bool(stream),
        rid=rid,
    )
    if route_dp:
        body["routed_dp_rank"] = int(dp_rank)
    t_send = time.perf_counter()
    t_first = None
    last_meta = {}
    try:
        async with session.post(
            base + "/generate", json=body, timeout=aiohttp.ClientTimeout(total=1800)
        ) as r:
            if r.status != 200:
                return dict(
                    req_id=item["req_id"], domain=item["domain"], wave=item["wave"],
                    dp_rank=dp_rank, length=len(ids), http=r.status, error=(await r.text())[:300],
                )
            if not stream:
                js = await r.json()
                t_done = time.perf_counter()
                meta = js.get("meta_info") or {}
                return dict(
                    req_id=item["req_id"], domain=item["domain"], wave=item["wave"],
                    dp_rank=dp_rank, length=len(ids), http=200,
                    t_send_rel=round(t_send - t_wave0, 5),
                    t_done_rel=round(t_done - t_wave0, 5),
                    ttft_s=round(t_done - t_send, 5),
                    wall_s=round(t_done - t_send, 5),
                    prompt_tokens=meta.get("prompt_tokens", len(ids)),
                    completion_tokens=meta.get("completion_tokens", max_new_tokens),
                )
            buf = b""
            async for chunk in r.content.iter_any():
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line or not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        continue
                    try:
                        js = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    meta = js.get("meta_info") or {}
                    if meta:
                        last_meta = meta
                    ct = meta.get("completion_tokens") or 0
                    if t_first is None and ct > 0:
                        t_first = time.perf_counter()
            t_done = time.perf_counter()
            if t_first is None:
                t_first = t_done
            ct = last_meta.get("completion_tokens") or max_new_tokens
            dec_s = max(t_done - t_first, 1e-6)
            return dict(
                req_id=item["req_id"], domain=item["domain"], wave=item["wave"],
                dp_rank=dp_rank, length=len(ids), http=200,
                t_send_rel=round(t_send - t_wave0, 5),
                t_first_rel=round(t_first - t_wave0, 5),
                t_done_rel=round(t_done - t_wave0, 5),
                ttft_s=round(t_first - t_send, 5),
                decode_s=round(dec_s, 5),
                wall_s=round(t_done - t_send, 5),
                step_ms=round(dec_s * 1000.0 / max(ct - 1, 1), 4),
                prompt_tokens=last_meta.get("prompt_tokens", len(ids)),
                completion_tokens=ct,
            )
    except Exception as e:
        return dict(
            req_id=item["req_id"], domain=item["domain"], wave=item["wave"],
            dp_rank=dp_rank, length=len(ids), http=None, error=repr(e),
        )


async def send_req_vllm(session, base, item, ids, dp_rank, max_new_tokens, stream, served_model, t_wave0):
    body = dict(
        model=served_model,
        prompt=ids,
        max_tokens=int(max_new_tokens),
        temperature=0.0,
        ignore_eos=True,
        stream=bool(stream),
    )
    if stream:
        body["stream_options"] = {"include_usage": True}
    for _attempt in range(2):
        t_send = time.perf_counter()
        t_first = None
        ct = 0
        try:
            async with session.post(
                base + "/v1/completions", json=body, timeout=aiohttp.ClientTimeout(total=1800)
            ) as r:
                if r.status != 200:
                    return dict(
                        req_id=item["req_id"], domain=item["domain"], wave=item["wave"],
                        dp_rank=dp_rank, length=len(ids), http=r.status, error=(await r.text())[:300],
                    )
                if not stream:
                    js = await r.json()
                    t_done = time.perf_counter()
                    usage = js.get("usage") or {}
                    return dict(
                        req_id=item["req_id"], domain=item["domain"], wave=item["wave"],
                        dp_rank=dp_rank, length=len(ids), http=200,
                        t_send_rel=round(t_send - t_wave0, 5),
                        t_done_rel=round(t_done - t_wave0, 5),
                        ttft_s=round(t_done - t_send, 5),
                        wall_s=round(t_done - t_send, 5),
                        prompt_tokens=usage.get("prompt_tokens", len(ids)),
                        completion_tokens=usage.get("completion_tokens", max_new_tokens),
                    )
                buf = b""
                usage = {}
                async for chunk in r.content.iter_any():
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        line = line.strip()
                        if not line or not line.startswith(b"data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == b"[DONE]":
                            continue
                        try:
                            js = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        if js.get("usage"):
                            usage = js["usage"]
                        choices = js.get("choices") or []
                        if choices and choices[0].get("text") is not None:
                            ct += 1
                            if t_first is None:
                                t_first = time.perf_counter()
                t_done = time.perf_counter()
                if t_first is None:
                    t_first = t_done
                comp_toks = usage.get("completion_tokens") or ct or max_new_tokens
                dec_s = max(t_done - t_first, 1e-6)
                return dict(
                    req_id=item["req_id"], domain=item["domain"], wave=item["wave"],
                    dp_rank=dp_rank, length=len(ids), http=200,
                    t_send_rel=round(t_send - t_wave0, 5),
                    t_first_rel=round(t_first - t_wave0, 5),
                    t_done_rel=round(t_done - t_wave0, 5),
                    ttft_s=round(t_first - t_send, 5),
                    decode_s=round(dec_s, 5),
                    wall_s=round(t_done - t_send, 5),
                    step_ms=round(dec_s * 1000.0 / max(comp_toks - 1, 1), 4),
                    prompt_tokens=usage.get("prompt_tokens", len(ids)),
                    completion_tokens=comp_toks,
                )
        except aiohttp.ServerDisconnectedError as e:
            if _attempt == 0 and ct == 0:
                await asyncio.sleep(0.05)
                continue
            return dict(
                req_id=item["req_id"], domain=item["domain"], wave=item["wave"],
                dp_rank=dp_rank, length=len(ids), http=None, error=repr(e),
            )
        except Exception as e:
            return dict(
                req_id=item["req_id"], domain=item["domain"], wave=item["wave"],
                dp_rank=dp_rank, length=len(ids), http=None, error=repr(e),
            )


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 5)


async def get_vllm_served_model(session, base):
    async with session.get(base + "/v1/models", timeout=aiohttp.ClientTimeout(total=30)) as r:
        js = await r.json()
        return js["data"][0]["id"]


async def run_one_rep(session, base, engine, suite_name, suite, payloads, rep_idx, tag, dp_size, served_model, route_dp):
    await flush_cache(session, base, engine)
    await wait_idle(session, base, engine)

    stream = suite["mode"] == "decode_stream"
    max_new = int(suite["max_new_tokens"])
    depth = int(suite.get("pipeline_depth", 2))
    t0 = time.perf_counter()

    async def rank_worker(rk_str):
        dp_rank = int(rk_str)
        items = suite["rank_queues"][rk_str]
        sem = asyncio.Semaphore(depth)
        results = [None] * len(items)

        async def _one(i, item):
            rid = f"{tag}_{suite_name}_rep{rep_idx}_r{dp_rank}_i{i}"
            try:
                if engine == "vllm":
                    results[i] = await send_req_vllm(
                        session, base, item, payloads[(rk_str, i)], dp_rank, max_new, stream, served_model, t0
                    )
                else:
                    results[i] = await send_req_sglang(
                        session, base, item, payloads[(rk_str, i)], dp_rank, max_new, stream, rid, t0, route_dp=route_dp
                    )
            finally:
                sem.release()

        tasks = []
        for i, item in enumerate(items):
            await sem.acquire()
            tasks.append(asyncio.create_task(_one(i, item)))
        await asyncio.gather(*tasks)
        return results

    rk_list = sorted(suite["rank_queues"].keys(), key=int)
    if dp_size > 0:
        rk_list = [rk for rk in rk_list if int(rk) < dp_size]
    all_rk = await asyncio.gather(*(rank_worker(rk) for rk in rk_list))
    t_end = time.perf_counter()

    flat = [x for sub in all_rk for x in sub]
    ok = [x for x in flat if x.get("http") == 200]
    wall_s = round(t_end - t0, 5)
    tot_prompt = sum(x["length"] for x in ok)
    tot_comp = sum((x.get("completion_tokens") or 0) for x in ok)
    ttfts = [x["ttft_s"] for x in ok]

    summary = dict(
        rep=rep_idx,
        n_total=len(flat),
        n_ok=len(ok),
        wall_s=wall_s,
        total_prompt_tokens=tot_prompt,
        total_completion_tokens=tot_comp,
        prefill_tok_per_s=round(tot_prompt / max(wall_s, 1e-6), 1),
        ttft_p50=pct(ttfts, 50),
        ttft_p95=pct(ttfts, 95),
        ttft_p99=pct(ttfts, 99),
    )
    if stream and ok:
        sms = [x["step_ms"] for x in ok if x.get("step_ms") is not None]
        dec_spans = [x["decode_s"] for x in ok if x.get("decode_s") is not None]
        summary["decode_step_ms_med"] = round(st.median(sms), 4) if sms else None
        summary["decode_step_ms_p95"] = pct(sms, 95) if sms else None
        dec_wall = max(dec_spans) if dec_spans else wall_s
        summary["decode_tok_per_s"] = round(tot_comp / max(dec_wall, 1e-6), 1)
    return dict(summary=summary, requests=flat)


async def main_async(args):
    manifest = json.loads(Path(args.manifest).read_text())
    suite = manifest["suites"][args.suite]
    payloads = build_or_load_payloads(
        manifest, args.suite, args.model_path, args.model_tag, args.dp_size, args.max_ctx_len
    )

    conn = aiohttp.TCPConnector(limit=512)
    async with aiohttp.ClientSession(connector=conn) as session:
        served_model = args.served_model
        if args.engine == "vllm" and not served_model:
            served_model = await get_vllm_served_model(session, args.base_url)

        runs = []
        for rep in range(args.reps):
            r = await run_one_rep(
                session, args.base_url, args.engine, args.suite, suite, payloads,
                rep, args.tag, args.dp_size, served_model, route_dp=not args.no_route_dp,
            )
            runs.append(r)
            s = r["summary"]
            extra = ""
            if s.get("decode_step_ms_med") is not None:
                extra = f" dec_tok/s={s.get('decode_tok_per_s'):.0f} step_ms_med={s['decode_step_ms_med']:.2f}"
            print(
                f"[{args.tag} | {args.suite} | rep={rep}] ok={s['n_ok']}/{s['n_total']} "
                f"wall={s['wall_s']:.4f}s prefill_tok/s={s['prefill_tok_per_s']:.0f} "
                f"ttft p50={s['ttft_p50']}s p95={s['ttft_p95']}s{extra}",
                flush=True,
            )

    ok_runs = [r for r in runs if r["summary"]["n_ok"] == r["summary"]["n_total"]]
    ss = ok_runs[1:] if len(ok_runs) > 1 else ok_runs
    ws = [r["summary"]["wall_s"] for r in ok_runs]
    ws_ss = [r["summary"]["wall_s"] for r in ss]
    agg = dict(
        tag=args.tag,
        engine=args.engine,
        model_tag=args.model_tag,
        suite=args.suite,
        reps=args.reps,
        wall_s_all=ws,
        wall_s_med1p=round(st.median(ws_ss), 5) if ws_ss else None,
        prefill_tok_s_med1p=round(st.median([r["summary"]["prefill_tok_per_s"] for r in ss]), 1) if ss else None,
        ttft_p50_med1p=round(st.median([r["summary"]["ttft_p50"] for r in ss]), 5) if ss else None,
        ttft_p95_med1p=round(st.median([r["summary"]["ttft_p95"] for r in ss]), 5) if ss else None,
    )
    if ss and ss[0]["summary"].get("decode_step_ms_med") is not None:
        agg["decode_step_ms_med1p"] = round(st.median([r["summary"]["decode_step_ms_med"] for r in ss]), 4)
        agg["decode_tok_s_med1p"] = round(st.median([r["summary"]["decode_tok_per_s"] for r in ss]), 1)
    out = dict(agg=agg, runs=runs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"AGG {args.tag} {args.suite}: {json.dumps(agg)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/dev/shm/ziqi-vllm-pclb/dsa_topk/bench_unified/manifest.json")
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--engine", choices=["sglang", "vllm"], default="sglang")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--model-tag", default="dsv41")
    ap.add_argument("--served-model", default="")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dp-size", type=int, default=0)
    ap.add_argument("--max-ctx-len", type=int, default=0)
    ap.add_argument("--no-route-dp", action="store_true")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
