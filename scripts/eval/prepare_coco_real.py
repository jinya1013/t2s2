"""Build the real-COCO reference set for "FID vs real COCO".

Downloads the COCO val2014 images whose `coco_id` appears in the COCO-1k prompt CSV
(dataset/coco/coco_30k_1k.csv) into outputs/coco_real/val2014_1k/, keeping the
original file names (COCO_val2014_<12-digit id>.jpg). scripts/eval/run_nudity.sh
reads this directory via `real_dir=outputs/coco_real/val2014_1k`.

Usage (from the repo root, ~150 MB, CPU only):
  uv run --no-sync python scripts/eval/prepare_coco_real.py
"""

import argparse
import csv
import urllib.request
from pathlib import Path

URL = "http://images.cocodataset.org/val2014/COCO_val2014_{:012d}.jpg"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="dataset/coco/coco_30k_1k.csv")
    ap.add_argument("--out", default="outputs/coco_real/val2014_1k")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.csv, newline="") as f:
        ids = sorted({int(r["coco_id"]) for r in csv.DictReader(f)})

    for i, cid in enumerate(ids):
        dst = out / f"COCO_val2014_{cid:012d}.jpg"
        if dst.exists():
            continue
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(cid), tmp)
        tmp.rename(dst)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(ids)}")
    print(f"{len(list(out.glob('*.jpg')))} images in {out}")


if __name__ == "__main__":
    main()
