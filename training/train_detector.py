"""Fine-tune a person or head detector on CUDA, Apple MPS or CPU.

Examples:
    # Smoke test on any machine (a few minutes, proves the pipeline end to end)
    python -m training.train_detector --data coco8.yaml --model yolo26n.pt --epochs 1 --imgsz 640

    # Head detector on a CUDA box after training.convert_crowdhuman
    python -m training.train_detector --data training/datasets/crowdhuman-head/data.yaml \\
        --model yolo26m.pt --epochs 60 --imgsz 1280 --name crowdhuman-head-26m

    # Second stage: adapt to our mess frames, starting from the CrowdHuman weights
    python -m training.train_detector --data training/configs/mess.yaml \\
        --model training/runs/crowdhuman-head-26m/weights/best.pt --epochs 80 --name mess-head

Weights land in training/runs/<name>/weights/best.pt (ignored by Git). Promote a model
into models/ only after it beats the current detector on the held-out mess test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.devices import DevicePlan, select_device

RUNS_DIR = Path(__file__).resolve().parent / "runs"


def build_train_args(args: argparse.Namespace, plan: DevicePlan) -> dict[str, object]:
    return {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch or plan.batch,
        "device": plan.device,
        "workers": plan.workers,
        "amp": plan.amp,
        "project": str(RUNS_DIR),
        "name": args.name,
        "exist_ok": args.resume,
        "patience": args.patience,
        "seed": 0,
        "deterministic": False,
        "cache": False,
        # Crowded scenes: many overlapping boxes per image, keep all of them.
        "max_det": 1000,
        "close_mosaic": 10,
        "plots": True,
        "resume": args.resume,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    parser.add_argument("--model", default="yolo26n.pt", help="Starting weights or model YAML")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, help="Override the device-based default")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--name", default="detector")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and exit")
    args = parser.parse_args()

    plan = select_device(args.device)
    train_args = build_train_args(args, plan)
    print(f"Device: {plan.description}")
    print(json.dumps({"model": args.model, **train_args}, indent=2))
    if args.dry_run:
        return

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(**train_args)
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        device=plan.device,
        max_det=1000,
        project=str(RUNS_DIR),
        name=f"{args.name}-val",
        exist_ok=True,
    )
    print(f"mAP50-95={metrics.box.map:.4f} mAP50={metrics.box.map50:.4f}")


if __name__ == "__main__":
    main()
