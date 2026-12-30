# MQM roadmap: from report to live campus demo

Written 2026-12-05 after a full review of the repository at `main` = `5e69651`
(identical on `the-robotronics-club/MQM` and `arywk40-hue/MQM`).

## 1. Where the project stands

| Area | State |
|---|---|
| Code | API (FastAPI + Redis + InfluxDB), inference package, Streamlit dashboard, Pi edge capture, research estimator, Render/Docker deploy files. All present on `main`. |
| Detector in production | YOLOv8n at 1280 px (ONNX copy for the free cloud tier). |
| Posture | MobileNetV2 seated / queue crop classifiers (`models/*.pt`). |
| Queue logic | Distance grouping with bounded "rescue" (`inference/distance_queue.py`). |
| Labels | 61 photos, **image-level counts only** (sitting / standing), no boxes, no head points. |
| Accuracy (60 photos) | Headcount MAE ≈ 5.8, sitting ≈ 5.2, standing ≈ 3.8. yolo11m: 5.65; yolo26m: 6.0; sliced yolo11m: 4.8. |
| Failure mode | Dense, far, occluded crowds: 78 real vs 43 predicted; 45 vs 12 on phone screenshots. |

The bottleneck is **not** the model choice: the three detectors finish within about one
person of each other. The bottleneck is that (a) COCO "person" boxes fail under heavy
occlusion and (b) there is no box- or point-level training data from our messes.

## 2. Model strategy (ranked by expected gain per hour)

1. **Head detection instead of full-body detection.** Heads stay visible in packed queues.
   Fine-tune YOLO26-s/m (or RF-DETR-S) on CrowdHuman head boxes, then on our own frames.
   Count = number of heads; posture still comes from the body crop or pose model.
2. **Fine-tune a person detector on CrowdHuman + our frames.** CrowdHuman is built for
   occlusion (avg. ~23 people per image). Candidates: YOLO26-m (AGPL, Ultralytics),
   RF-DETR-S/M (Apache-2.0; stronger in fixed-camera surveillance studies, but needs a CUDA GPU with 8 GB or more for training).
3. **Density / point counting as a crowd fallback.** When the detector reports more than ~25 people,
   switch to a point-based counter (P2PNet / APGCC family, pretrained on ShanghaiTech B or
   JHU-Crowd++). This gives a better total but no per-person boxes.
4. **Pose model for sit/stand.** Replace the crop classifier with YOLO26-pose / RTMPose
   keypoints + a tiny hip-knee-angle classifier. This makes posture explainable and is easy to retrain.
5. **SAM 3 as an auto-labeller, not a runtime model.** Prompt "person" / "head" to
   pre-label our frames, then fix them by hand in CVAT or Label Studio. This cuts labelling time.

Licensing note: the repo is public, so Ultralytics AGPL-3.0 is fine for a college demo.
Use RF-DETR (Apache-2.0) if this ever becomes a closed product.

## 3. Data plan (the real blocker)

| Set | Source | Label | Size target |
|---|---|---|---|
| Pretrain | CrowdHuman (full + head boxes) | boxes | public, ~15k train |
| Pretrain (counting) | ShanghaiTech B, JHU-Crowd++ | head points | public |
| **Ours: train** | Pi camera / phone, 3 to 5 sessions per mess, different times of day | head points + person boxes + sit/stand tag | 300 to 500 frames |
| **Ours: test** | Separate days, never used for tuning | same | 100 frames |

Rules already established in `docs/evaluation/*`: the existing 60 photos are
**diagnostic only**. They have been looked at too often to serve as a held-out test.
Split by capture session, never by frame. Keep raw photos out of Git (`data/samples/local/`,
`drive-download-*` are already ignored).

## 4. Compute

- Local machine: MacBook Air M1, 8 GB unified memory, about 18 GB disk free. This is fine for
  inference, ONNX export, and fine-tuning nano/small models at low batch size (MPS).
  It is too small for m-size, RF-DETR, or CrowdHuman-scale training.
- For real training, use a CUDA GPU with 8 GB VRAM or more: a college lab GPU, Kaggle (free
  2×T4, 30 h/week), or Colab. A training script should run unchanged on `cuda`, `mps` and `cpu`.

## 5. Folder layout (done in week 1)

```text
MQM/
├── api/  inference/  dashboard/  edge/  research/   # runtime packages
├── training/            # detector fine-tuning: devices.py, train_detector.py,
│   ├── configs/         #   convert_crowdhuman.py, dataset YAMLs
│   ├── datasets/        #   IGNORED: converted public datasets
│   └── runs/            #   IGNORED: training outputs
├── tools/               # evaluation + ops scripts
├── data/
│   ├── samples/         # tracked demo images
│   ├── raw/             # IGNORED: mess-photos-2026-10/ and new captures
│   ├── labels/          # IGNORED: dataset_labels.json, CVAT exports
│   └── outputs/         # IGNORED: generated results
├── models/              # weights (only the two classifiers are tracked)
├── docs/
│   ├── report/          # submitted report + figures
│   └── evaluation/  reviews/  ROADMAP.md
└── Dockerfile*, compose*.yml, render*.yaml   # kept at root: Render and Compose expect them there
```

## 6. Features for the campus demo

Must-have (demo day):
- **Live board**: every mess/canteen card shows queue length, estimated wait (queue ÷
  service rate), seats free, and a colour status. Big-screen "kiosk" mode with auto-refresh.
- **Best time to go**: hourly heatmap per mess from InfluxDB history.
- **Try it yourself**: upload a photo or point a phone camera at the crowd and see boxes and counts live
  (already built: `tools/serve_phone.py`, dashboard upload).
- **Honest confidence**: show "±N" from the validation residuals next to each count.

Nice-to-have:
- Wait-time forecast for the next 30 min (simple seasonal baseline from history).
- Push or Telegram alert: "Queue at North Mess under 5".
- Admin page: per-camera zone editor (wrap `tools/draw_zones.py`), camera health, model version.
- Menu-of-the-day next to queue status.
- Privacy: blur faces in any stored or displayed frame; store counts only.

## 7. Milestones

| Week | Deliverable |
|---|---|
| 1 | Repo cleanup PR (layout above), `make test` green, demo runs from one command |
| 1 | Capture protocol + start collecting frames from at least 2 messes |
| 2 | Label 300 frames (SAM 3 pre-labels, then human fixes); CrowdHuman head fine-tune on GPU |
| 3 | Evaluate head-detector vs YOLOv8n on our held-out set; promote only if MAE drops |
| 3 | Dashboard: kiosk view, wait estimate, best-time heatmap |
| 4 | Deploy (Render or campus server), Pi cameras live, dry-run demo |
