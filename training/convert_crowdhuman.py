"""Convert CrowdHuman .odgt annotations into an Ultralytics YOLO dataset.

CrowdHuman is distributed for non-commercial research only; download it yourself
from https://www.crowdhuman.org/ and keep it out of Git (training/datasets/ is ignored).

Example:
    python -m training.convert_crowdhuman \\
        --images /data/CrowdHuman/Images \\
        --train-odgt /data/CrowdHuman/annotation_train.odgt \\
        --val-odgt /data/CrowdHuman/annotation_val.odgt \\
        --box head --out training/datasets/crowdhuman-head
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Literal

BoxKind = Literal["full", "visible", "head"]
_FIELD = {"full": "fbox", "visible": "vbox", "head": "hbox"}


def iter_records(odgt_path: Path) -> Iterator[dict[str, Any]]:
    with odgt_path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _ignored(box: dict[str, Any], kind: BoxKind) -> bool:
    if box.get("tag") != "person":
        return True  # "mask" regions are crowds/reflections, not countable people
    if box.get("extra", {}).get("ignore", 0):
        return True
    return kind == "head" and bool(box.get("head_attr", {}).get("ignore", 0))


def yolo_lines(
    gtboxes: Iterable[dict[str, Any]], kind: BoxKind, width: int, height: int, min_px: float = 2.0
) -> list[str]:
    """Return normalised `class cx cy w h` rows, clipped to the image."""
    rows = []
    for box in gtboxes:
        if _ignored(box, kind) or _FIELD[kind] not in box:
            continue
        x, y, w, h = (float(v) for v in box[_FIELD[kind]])
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(width), x + w), min(float(height), y + h)
        if x1 - x0 < min_px or y1 - y0 < min_px:
            continue
        cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
        rows.append(f"0 {cx:.6f} {cy:.6f} {(x1 - x0) / width:.6f} {(y1 - y0) / height:.6f}")
    return rows


def convert_split(
    odgt: Path, images: Path, out: Path, split: str, kind: BoxKind, limit: int | None = None
) -> int:
    from PIL import Image

    image_dir, label_dir = out / "images" / split, out / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for record in iter_records(odgt):
        if limit is not None and written >= limit:
            break
        source = images / f"{record['ID']}.jpg"
        if not source.exists():
            continue
        with Image.open(source) as image:
            width, height = image.size
        rows = yolo_lines(record.get("gtboxes", []), kind, width, height)
        link = image_dir / source.name
        if not link.exists():
            link.symlink_to(source.resolve())  # avoid duplicating ~12 GB of images
        (label_dir / f"{record['ID']}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        written += 1
    return written


def write_dataset_yaml(out: Path, kind: BoxKind) -> Path:
    name = "head" if kind == "head" else "person"
    path = out / "data.yaml"
    path.write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: {name}\n"
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--train-odgt", type=Path, required=True)
    parser.add_argument("--val-odgt", type=Path, required=True)
    parser.add_argument("--box", choices=list(_FIELD), default="head")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Convert only N images per split (smoke test)")
    args = parser.parse_args()
    for split, odgt in (("train", args.train_odgt), ("val", args.val_odgt)):
        count = convert_split(odgt, args.images, args.out, split, args.box, args.limit)
        print(f"{split}: {count} images")
    print(f"Dataset config: {write_dataset_yaml(args.out, args.box)}")


if __name__ == "__main__":
    main()
