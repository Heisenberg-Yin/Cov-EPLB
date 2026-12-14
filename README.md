<div align="center">

# Cov-EPLB

### Covariance-Aware Expert-Parallel Load Balancing for MoE LLM

[![vLLM PR #73053](https://img.shields.io/badge/vLLM-PR%20%2373053%20(Init%20Disperse)-blueviolet?style=flat-square)](https://github.com/vllm-project/vllm/pull/73053)
[![vLLM PR #73582](https://img.shields.io/badge/vLLM-PR%20%2373582%20(Cov--EPLB)-blue?style=flat-square)](https://github.com/vllm-project/vllm/pull/73582)
[![vLLM PR #71797](https://img.shields.io/badge/vLLM-PR%20%2371797%20(Original)-lightgrey?style=flat-square)](https://github.com/vllm-project/vllm/pull/71797)

</div>

---

> **Latest Code:** All Cov-EPLB runtime, 0-SM packed migration, tests, and vLLM integration have moved upstream to **[vllm-project/vllm#73053](https://github.com/vllm-project/vllm/pull/73053)** (PR1: zero-data load-time dispersion) and **[vllm-project/vllm#73582](https://github.com/vllm-project/vllm/pull/73582)** (PR2: online covariance-aware dynamic swapping), split from **[#71797](https://github.com/vllm-project/vllm/pull/71797)**.
>
> This repository hosts the reproducible **benchmark dataset generation pipeline** for both the real-corpus long-context **Prefill suites (`C1`, `C2`, `C3`)** and the **high-concurrency PD-disaggregated Decode suites (`H1`, `H2`, `H3`)**.

## Generating the Benchmark Datasets

All Prefill (`C1–C3`) and High-Concurrency Decode (`H1–H3`) suites are constructed from **100% genuine single documents** drawn from four public HuggingFace corpora—with zero fake mid-document EOS tokens, zero cross-document concatenation, and zero token repetition padding.

### 1. Install Dependencies

```bash
pip install numpy pyarrow transformers huggingface_hub
```

### 2. Download Public Source Corpora

```bash
# allenai/WildChat-1M is gated on HuggingFace: accept its terms first and export HF_TOKEN.
export HF_TOKEN=<your_huggingface_token>

python3 datasets/download_raw_corpora.py --raw-dir ./data/raw
```

This fetches the exact four source shards (~725 MB total):

| Local File | HuggingFace Dataset | Domains | Natural Length |
| :--- | :--- | :--- | :---: |
| `pg19_train0.parquet` | [`emozilla/pg19`](https://huggingface.co/datasets/emozilla/pg19) | `book` (Project Gutenberg) | `32K – 128K` |
| `longbench_v2.json` | [`THUDM/LongBench-v2`](https://huggingface.co/datasets/THUDM/LongBench-v2) | `code`, `single_qa`, `multi_qa`, `struct`, `icl`, `dialogue` | `32K – 128K` |
| `openr1_math0.parquet` | [`open-r1/OpenR1-Math-220k`](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) | `math` (problem + CoT) | `4K – 24K` |
| `wildchat0.parquet` | [`allenai/WildChat-1M`](https://huggingface.co/datasets/allenai/WildChat-1M) | `chat` (multi-turn) | `2K – 16K` |

### 3. Build Tokenized Prefill Suites (`C1` / `C2` / `C3`)

**Single-tokenizer build** (emits `uint32` token binaries + `manifest_pd_natural_v3.json`):

```bash
python3 datasets/build_pclb_datasets.py \
  --raw-dir ./data/raw \
  --out-dir ./data/pclb_v3 \
  --tokenizer /path/to/primary-model-or-hf-id \
  --export-jsonl
```

**Dual-tokenizer common-prefix build** (keeps identical per-request token lengths across two models without repetition padding, e.g., DeepSeek-V4.1-Flash + Inkling-FP8):

```bash
python3 datasets/build_pclb_datasets.py \
  --raw-dir ./data/raw \
  --out-dir ./data/pclb_v3 \
  --tokenizer /path/to/primary-model \
  --secondary-tokenizer /path/to/secondary-model \
  --num-ranks 8 \
  --export-jsonl
```

### 4. Build High-Concurrency Pure-Decode Suites (`H1` / `H2` / `H3`)

Reuses the exact `tokens_v3/` shards produced in Step 3—**no extra download or re-tokenization required** (fixed seed `20261213`):

```bash
python3 datasets/build_highb_decode.py \
  --data-dir ./data/pclb_v3 \
  --num-ranks 8 \
  --export-jsonl
```

All **9,216 requests** across `H1 / H2 / H3` are strictly **non-overlapping single-document passages** (`4,096–8,192` prompt tokens, `1,024` generated tokens per request), length-balanced across `num-ranks` DP ranks (`B / num-ranks` requests per rank per wave) with an identical 2-regime domain-shift schedule so batch concurrency `B` is the sole controlled scaling variable:

- **Waves 0–2 (Regime 0, 3 waves):** `100%` mathematical reasoning (`math` from `OpenR1-Math-220k`)
- **Waves 3–5 (Regime 1, 3 waves):** Natural 8-domain non-math shift (`book 35%`, `chat 20%`, `code 15%`, `single_qa 12%`, `multi_qa 8%`, `icl 5%`, `struct 3%`, `dialogue 2%`)

### 5. Generated Suites & Output Layout

#### Long-Context Prefill Suites (`manifest_pd_natural_v3.json`)

Each run deterministically produces both **16M** (fast ablation, exact prefix of 32M) and **32M** (official evaluation) suites using fixed seeds (`20261129` for `C2`, `20261131` for `C3`):

| Suite | Scale | Requests | Prompt Length (`min / med / max`) | Domains | Pipeline Depth |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C1_PG19_Long64K` | 16M / 32M | 256 / 512 | `64K / 64K / 64K` | 1 (`book`, unique books) | 2 |
| `C2_LongBench_NaturalMix` | 16M / 32M | ~161 / ~328 | `32K / ~120K / 128K` | 7 (LongBench-v2 + disjoint PG-19) | 2 |
| `C3_ProdGateway_Shift` | 16M / 32M | ~794 / ~1582 | `2K / ~6K / 128K` | 9 (~75% long + ~25% Math/Chat, 2.1M-tok drift) | 4 |

#### High-Concurrency Pure-Decode Suites (`manifest_pd_decode_highB_v1.json`)

Deterministic build across all 3 concurrency tiers (`seed = 20261213`, `max_new_tokens = 1024`, zero token-span overlap across all 9,216 requests):

| Suite | Concurrency (`B`, per DP rank) | Waves × Output | Requests | Prompt Length (`min / med / max`) | Domain Shift |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `H1_Shift_B256_4k8k` | `256` (`32/rank`) | `6 × 1,024` | 1,536 | `4,096 / ~5,401 / 8,186` | `w0–2` Math → `w3–5` 8-domain mix |
| `H2_Shift_B512_4k8k` | `512` (`64/rank`) | `6 × 1,024` | 3,072 | `4,096 / ~5,363 / 8,192` | `w0–2` Math → `w3–5` 8-domain mix |
| `H3_Shift_B768_4k8k` | `768` (`96/rank`) | `6 × 1,024` | 4,608 | `4,096 / ~5,398 / 8,191` | `w0–2` Math → `w3–5` 8-domain mix |

#### Output Layout under `--out-dir` / `--data-dir`

```text
data/pclb_v3/
├── manifest_pd_natural_v3.json       # Rank-balanced Prefill manifests (C1–C3, 16M & 32M)
├── manifest_pd_decode_highB_v1.json  # Rank-balanced High-B Decode manifests (H1–H3, B=256/512/768)
├── tokens_v3/                        # Packed uint32 little-endian token arrays + .docs.json spans
├── tok_cache/secondary/              # (Optional) Per-suite secondary-tokenizer caches
└── jsonl/                            # (Optional, --export-jsonl) Flat prompt_token_ids JSONL per suite
```

### 6. Evaluating High-Concurrency Pure Decode (PD-Disaggregated Wave-Barrier Protocol)

To measure **pure D-node decode** on `H1 / H2 / H3` without prefill/decode step interleaving:

1. **Wave barrier:** For each wave (`w = 0..5`), prefill all `B` prompts and park each request right after its first token; once all `B` requests across all DP ranks have completed prefill, release the full batch simultaneously into pure decode (`1,023` decode tokens per request, `ignore_eos=True`).
2. **Straggler-free steady-state metrics:** Under greedy speculative decoding (e.g., Native MTP `K=3`), a single late-finishing request can inflate raw P100 wave wall time. Report **Full-Batch Body `tok/s`** (decode tokens delivered before the earliest request finishes), **Wave P90 completion time**, and **Pure/Request TPOT (mean & median)** alongside raw `decode_tok/s`.
