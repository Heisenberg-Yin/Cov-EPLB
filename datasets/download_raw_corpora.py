#!/usr/bin/env python3
"""Download the four public HuggingFace source shards for the PCLB C1/C2/C3 prefill suites.

Downloaded files (under --raw-dir, default: ./data/raw):
  1. longbench_v2.json    <- THUDM/LongBench-v2        (data.json)
  2. pg19_train0.parquet  <- emozilla/pg19             (data/train-00000-of-00023-5263dc4323e881d2.parquet)
  3. openr1_math0.parquet <- open-r1/OpenR1-Math-220k  (data/train-00000-of-00010.parquet)
  4. wildchat0.parquet    <- allenai/WildChat-1M       (data/train-00000-of-00014.parquet)

Note: allenai/WildChat-1M is a gated dataset on HuggingFace. Accept its terms on
https://huggingface.co/datasets/allenai/WildChat-1M and export HF_TOKEN before running.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

CORPORA: list[tuple[str, str, str]] = [
    (
        "longbench_v2.json",
        "THUDM/LongBench-v2",
        "data.json",
    ),
    (
        "pg19_train0.parquet",
        "emozilla/pg19",
        "data/train-00000-of-00023-5263dc4323e881d2.parquet",
    ),
    (
        "openr1_math0.parquet",
        "open-r1/OpenR1-Math-220k",
        "data/train-00000-of-00010.parquet",
    ),
    (
        "wildchat0.parquet",
        "allenai/WildChat-1M",
        "data/train-00000-of-00014.parquet",
    ),
]


def _download_with_hf_hub(repo_id: str, filename: str, dest: Path, token: str | None) -> bool:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False

    cached = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        token=token,
    )
    shutil.copy2(cached, dest)
    return True


def _download_with_urllib(repo_id: str, filename: str, dest: Path, token: str | None) -> None:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/datasets/{repo_id}/resolve/main/{filename}"
    headers = {"User-Agent": "vllm-pclb-dataset-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f, length=1024 * 1024)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def download_all(raw_dir: Path, force: bool = False) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    for local_name, repo_id, remote_path in CORPORA:
        dest = raw_dir / local_name
        if dest.exists() and dest.stat().st_size > 0 and not force:
            print(f"[skip] {local_name:22s} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
            continue

        print(f"[fetch] {repo_id}:{remote_path} -> {dest}", flush=True)
        try:
            used_hub = _download_with_hf_hub(repo_id, remote_path, dest, token)
            if not used_hub:
                _download_with_urllib(repo_id, remote_path, dest, token)
        except Exception as exc:
            msg = str(exc)
            if "401" in msg or "403" in msg or isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403):
                print(
                    f"[error] Auth required for {repo_id}. Accept its dataset license on HuggingFace "
                    f"and set HF_TOKEN, then re-run.",
                    file=sys.stderr,
                )
            else:
                print(f"[error] Failed to download {repo_id}:{remote_path}: {exc}", file=sys.stderr)
            sys.exit(1)

        print(f"[done]  {local_name:22s} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Destination directory for downloaded source files (default: data/raw).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_all(args.raw_dir, force=args.force)


if __name__ == "__main__":
    main()
