#!/usr/bin/env python3
"""Lock a dataset's checksum into the manifest.

Usage:
    python scripts/lock_dataset.py --dataset hao2021_pbmc_multimodal --path data/raw/hao2021_pbmc_multimodal.h5ad
    python scripts/lock_dataset.py --dataset car_t_gse151511 --path data/raw/car_t_gse151511.h5ad --bytes 123456789
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from scseqfm.data import DatasetManifest, sha256_file  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Lock a dataset checksum into the manifest")
    parser.add_argument("--dataset", required=True, help="dataset name (must exist in manifest)")
    parser.add_argument("--path", required=True, help="path to the downloaded file")
    parser.add_argument("--bytes", type=int, default=0, help="file size in bytes (optional)")
    parser.add_argument("--manifest", default=str(ROOT / "data/manifests/datasets.lock.yaml"))
    args = parser.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f"ERROR: {path} not found", file=sys.stderr)
        sys.exit(1)

    manifest = DatasetManifest.load(args.manifest, root=ROOT)
    if args.dataset not in manifest.entries:
        print(f"ERROR: dataset {args.dataset!r} not in manifest; known: {manifest.names()}", file=sys.stderr)
        sys.exit(1)

    entry = manifest.entries[args.dataset]
    digest = sha256_file(path)
    entry.sha256 = digest
    if args.bytes:
        entry.bytes = args.bytes
    else:
        entry.bytes = path.stat().st_size

    # write back
    manifest.save(args.manifest)
    print(f"Locked {args.dataset}: sha256={digest[:16]}... bytes={entry.bytes}")


if __name__ == "__main__":
    main()