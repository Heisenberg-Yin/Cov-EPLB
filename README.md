<div align="center">

# vLLM-PCLB

### Predict-and-Correct Dynamic Expert-Parallel Load Balancing for MoE LLM

[![vLLM](https://img.shields.io/badge/vLLM-PR%20%2371797-blueviolet?style=flat-square)](https://github.com/vllm-project/vllm/pull/71797)

</div>

---

> **Latest Code:** All PCLB runtime, CUDA kernels, tests, and vLLM integration have moved upstream to **[vllm-project/vllm#71797](https://github.com/vllm-project/vllm/pull/71797)** (with companion prefill-token-aware DP load balancing in **[vllm-project/vllm#72218](https://github.com/vllm-project/vllm/pull/72218)**).
>
> This repository hosts only the reproducible **benchmark dataset generation pipeline** for the real-corpus long-context prefill suites (`C1`, `C2`, `C3`).

## Generating the Benchmark Datasets

All three suites (`C1`, `C2`, `C3`) are constructed from **100% genuine single documents** drawn from four public HuggingFace corpora—with zero fake mid-document EOS tokens, zero cross-document concatenation, and zero token repetition padding.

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

### 3. Build Tokenized `C1` / `C2` / `C3` Suites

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

### 4. Generated Suites & Output Layout

Each run deterministically produces both **16M** (fast ablation, exact prefix of 32M) and **32M** (official evaluation) suites using fixed seeds (`20261129` for `C2`, `20261131` for `C3`):

| Suite | Scale | Requests | Prompt Length (`min / med / max`) | Domains | Pipeline Depth |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C1_PG19_Long64K` | 16M / 32M | 256 / 512 | `64K / 64K / 64K` | 1 (`book`, unique books) | 2 |
| `C2_LongBench_NaturalMix` | 16M / 32M | ~161 / ~328 | `32K / ~120K / 128K` | 7 (LongBench-v2 + disjoint PG-19) | 2 |
| `C3_ProdGateway_Shift` | 16M / 32M | ~794 / ~1582 | `2K / ~6K / 128K` | 9 (~75% long + ~25% Math/Chat, 2.1M-tok drift) | 4 |

Output structure under `--out-dir`:

```text
data/pclb_v3/
├── manifest_pd_natural_v3.json   # Rank-balanced request manifests for all 6 suites
├── tokens_v3/                    # Packed uint32 little-endian token arrays + .docs.json spans
├── tok_cache/secondary/          # (Optional) Per-suite secondary-tokenizer caches
└── jsonl/                        # (Optional, --export-jsonl) Flat prompt_token_ids JSONL per suite
```
