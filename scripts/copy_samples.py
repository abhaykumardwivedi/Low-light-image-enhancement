"""Copy a few labelled night images into app/samples/ for the demo (PID 9.10).

The datasets' licences do not allow sharing their images, so the samples are NOT stored in Git
(app/samples/ is ignored). Run this wherever the data is (Colab, or a laptop with the data):

    python scripts/copy_samples.py --dataset acdc_night --split val --n 6

Each sample is saved as <id>.png (the photo) and <id>_gt.png (its trainId label), so the demo can
also show accuracy for it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lowlight.config import REPO_ROOT, load_config
from lowlight.datasets import build_dataset, write_image, write_label


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="acdc_night", help="acdc_night, nightcity, darkzurich ...")
    p.add_argument("--split", default="val")
    p.add_argument("--n", type=int, default=6, help="number of images")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "app" / "samples")
    p.add_argument("--config", type=Path, default=None)
    args = p.parse_args(argv)

    cfg = load_config(args.config, {"limit": args.n})  # a fixed subset, same seed every time
    dataset = build_dataset(cfg, args.dataset, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    for img, label, sample in dataset:
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in sample.image_id)
        write_image(args.out / f"{name}.png", img)
        if label is not None:
            write_label(args.out / f"{name}_gt.png", label)
        print(f"Copied {name}")
    print(f"{len(dataset)} samples in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
