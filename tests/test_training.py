from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from training.convert_crowdhuman import convert_split, write_dataset_yaml, yolo_lines
from training.devices import select_device
from training.train_detector import build_train_args


def fake_torch(cuda: int = 0, mps: bool = False, vram_gb: float = 16):
    props = SimpleNamespace(total_memory=vram_gb * 1e9)
    return SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: cuda > 0,
            device_count=lambda: cuda,
            get_device_name=lambda i: f"GPU{i}",
            get_device_properties=lambda i: props,
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


def test_auto_prefers_cuda_then_mps_then_cpu():
    assert select_device("auto", fake_torch(cuda=2, mps=True)).device == "0,1"
    assert select_device("auto", fake_torch(mps=True)).device == "mps"
    assert select_device("auto", fake_torch()).device == "cpu"


def test_cuda_batch_scales_with_vram_and_gpu_count():
    assert select_device("cuda", fake_torch(cuda=1, vram_gb=8)).batch == 4
    assert select_device("cuda", fake_torch(cuda=2, vram_gb=24)).batch == 32


def test_explicit_unavailable_device_is_an_error():
    with pytest.raises(RuntimeError):
        select_device("cuda", fake_torch(mps=True))
    with pytest.raises(ValueError):
        select_device("tpu", fake_torch())


def test_build_train_args_uses_plan_defaults_and_overrides():
    plan = select_device("mps", fake_torch(mps=True))
    ns = argparse.Namespace(
        data="d.yaml", epochs=3, imgsz=640, batch=None, name="x", resume=False, patience=5
    )
    args = build_train_args(ns, plan)
    assert args["device"] == "mps" and args["batch"] == 4 and args["amp"] is False
    ns.batch = 16
    assert build_train_args(ns, plan)["batch"] == 16


def test_yolo_lines_clip_and_skip_ignored_boxes():
    boxes = [
        {"tag": "person", "fbox": [-10, 0, 60, 100], "hbox": [10, 0, 20, 20], "vbox": [0, 0, 1, 1]},
        {"tag": "mask", "fbox": [0, 0, 50, 50], "hbox": [0, 0, 5, 5]},
        {"tag": "person", "extra": {"ignore": 1}, "fbox": [0, 0, 50, 50], "hbox": [0, 0, 5, 5]},
        {
            "tag": "person",
            "head_attr": {"ignore": 1},
            "fbox": [50, 0, 50, 50],
            "hbox": [60, 0, 9, 9],
        },
    ]
    full = yolo_lines(boxes, "full", 100, 100)
    assert full[0] == "0 0.250000 0.500000 0.500000 1.000000"  # clipped to x=0..50
    assert len(full) == 2
    assert yolo_lines(boxes, "head", 100, 100) == ["0 0.200000 0.100000 0.200000 0.200000"]
    assert yolo_lines(boxes, "visible", 100, 100) == []  # 1-px visible box is too small


def test_convert_split_writes_labels_and_symlinks(tmp_path):
    images = tmp_path / "Images"
    images.mkdir()
    Image.new("RGB", (200, 100)).save(images / "a.jpg")
    odgt = tmp_path / "train.odgt"
    record = {
        "ID": "a",
        "gtboxes": [{"tag": "person", "hbox": [0, 0, 20, 10], "fbox": [0, 0, 1, 1]}],
    }
    missing = {"ID": "missing", "gtboxes": []}
    odgt.write_text(json.dumps(record) + "\n" + json.dumps(missing) + "\n")
    out = tmp_path / "out"
    assert convert_split(odgt, images, out, "train", "head") == 1
    assert (out / "images/train/a.jpg").is_symlink()
    assert (out / "labels/train/a.txt").read_text().startswith("0 0.050000 0.050000")
    assert "0: head" in write_dataset_yaml(out, "head").read_text()
