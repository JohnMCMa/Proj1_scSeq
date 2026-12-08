#!/usr/bin/env python3
"""Fetch a dataset from its manifest URL, verify against the locked checksum,
and optionally lock the checksum on first download.

This is the "download -> verify -> lock" one-command flow for datasets recorded
in data/manifests/datasets.lock.yaml. It reads the dataset's URL from the
manifest, downloads it to data/raw/ (or a custom directory), and:

  * if the manifest already has a locked sha256: verifies the download matches
    (hard error on mismatch — AGENTS.md policy 3);
  * if the manifest has no locked sha256 yet: computes it and (with --lock)
    writes it back, completing the provenance record.

Usage:
    # download + verify (or lock on first fetch)
    python scripts/fetch_dataset.py --dataset car_t_gse151511
    python scripts/fetch_dataset.py --dataset hao2021_pbmc_multimodal --lock

    # verify an already-downloaded file against its lock (no download)
    python scripts/fetch_dataset.py --dataset car_t_gse151511 --verify-only

    # custom download directory
    python scripts/fetch_dataset.py --dataset cellxgene_indonesia_pbmc --raw-dir /path/to/data
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scseqfm.data import DatasetManifest, sha256_file  # noqa: E402


def _filename_from_url(url: str) -> str:
    from urllib.parse import unquote

    clean = url.split("?")[0].split("#")[0].rstrip("/")
    name = clean.rsplit("/", 1)[-1]
    # GEO URLs escape underscores/dots (%5F, %2E); decode for a clean filename
    name = unquote(name)
    return name or "download.bin"


def _download(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    """Stream a URL to dest, showing progress every ~64 MB."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url) as resp:
            total = resp.headers.get("Content-Length")
            total = int(total) if total else None
            downloaded = 0
            with open(tmp, "wb") as fh:
                while True:
                    buf = resp.read(chunk)
                    if not buf:
                        break
                    fh.write(buf)
                    downloaded += len(buf)
                    if total:
                        pct = 100.0 * downloaded / total
                        print(f"\r  {downloaded / 1e6:.1f} MB / {total / 1e6:.1f} MB ({pct:.1f}%)",
                              end="", file=sys.stderr, flush=True)
                    else:
                        print(f"\r  {downloaded / 1e6:.1f} MB", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(description="Fetch + verify + lock a dataset from the manifest")
    parser.add_argument("--dataset", required=True, help="dataset name (must exist in manifest)")
    parser.add_argument("--manifest", default=str(ROOT / "data/manifests/datasets.lock.yaml"))
    parser.add_argument("--raw-dir", default=str(ROOT / "data/raw"), help="download directory")
    parser.add_argument("--lock", action="store_true",
                        help="write the computed sha256 back to the manifest (for first fetch)")
    parser.add_argument("--verify-only", action="store_true",
                        help="verify an existing file against the lock; do not download")
    parser.add_argument("--force", action="store_true", help="re-download even if the file exists")
    args = parser.parse_args()

    manifest = DatasetManifest.load(args.manifest, root=ROOT)
    if args.dataset not in manifest.entries:
        print(f"ERROR: dataset {args.dataset!r} not in manifest; known: {manifest.names()}", file=sys.stderr)
        sys.exit(1)

    entry = manifest.get(args.dataset)
    raw_dir = Path(args.raw_dir)

    if args.verify_only:
        # verify an existing file (path from manifest local_path or raw_dir/filename)
        if entry.local_path:
            path = ROOT / entry.local_path
        else:
            path = raw_dir / _filename_from_url(entry.url) if entry.url else None
        if path is None or not path.exists():
            print(f"ERROR: no file to verify at {path}", file=sys.stderr)
            sys.exit(1)
        if not entry.sha256:
            print(f"WARN: {args.dataset} has no locked sha256 — cannot verify. "
                  f"Run with --lock to lock it.", file=sys.stderr)
            sys.exit(1)
        actual = sha256_file(path)
        if actual == entry.sha256:
            print(f"OK: {args.dataset} verified ({actual[:16]}...)")
            sys.exit(0)
        else:
            print(f"ERROR: checksum mismatch for {args.dataset}\n"
                  f"  expected: {entry.sha256}\n  actual:   {actual}", file=sys.stderr)
            sys.exit(1)

    if not entry.url:
        print(f"ERROR: dataset {args.dataset!r} has no URL in the manifest", file=sys.stderr)
        sys.exit(1)

    filename = _filename_from_url(entry.url)
    dest = raw_dir / filename
    if dest.exists() and not args.force:
        print(f"File already exists: {dest} (use --force to re-download)")
    else:
        print(f"Downloading {entry.url}\n  -> {dest}")
        _download(entry.url, dest)
        print(f"Downloaded {dest.stat().st_size / 1e6:.1f} MB")

    # verify against lock if present
    if entry.sha256:
        actual = sha256_file(dest)
        if actual != entry.sha256:
            print(f"ERROR: checksum mismatch for {args.dataset}\n"
                  f"  expected: {entry.sha256}\n  actual:   {actual}", file=sys.stderr)
            sys.exit(1)
        print(f"OK: checksum verified ({actual[:16]}...)")
    elif args.lock:
        digest = sha256_file(dest)
        entry.sha256 = digest
        entry.bytes = dest.stat().st_size
        entry.local_filename = dest.name  # record on-disk filename for verify()
        manifest.save(args.manifest)
        print(f"Locked {args.dataset}: sha256={digest[:16]}... bytes={entry.bytes} "
              f"file={dest.name}")
    else:
        print(f"WARN: {args.dataset} has no locked sha256 and --lock was not given; "
              f"run with --lock to lock it.", file=sys.stderr)


if __name__ == "__main__":
    main()