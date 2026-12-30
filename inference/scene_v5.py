"""Seated / standing / queue scene engine ("v5"), for FRAME_METRICS_MODE=distance.

Selected with SCENE_ENGINE=v5 (default is the older, lighter `legacy` engine in scene.py).
It adds, on top of the repo's detector + seated classifier:
  * duplicate / part-of-person box merging (an upper-body box and a legs-only box become one person)
  * a legs rule from a pose model (visible, bent legs => seated, so front-row bench students are not "standing")
  * chair, cup and dining-table cues; a dining-scene check; a "no sign of seating" check for counter photos
  * far-away people found on enlarged tiles; big foreground people cut by the bottom edge are kept
  * queue grouping with the queue classifier, line-shape check, RANSAC line fit and optional zones

Heavy: it runs a detector (default yolo11x), a pose model (default yolo11m-pose) and two MobileNetV2 classifiers.
Use a GPU or a large enough server, or set V5_YOLO_WEIGHTS / V5_POSE_WEIGHTS to smaller files.
Nothing here saves an image. Every number is a tunable constant below; tune them on hand-counted photos only.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import threading

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from .classifiers import INPUT_SIZE, QUEUE_WEIGHTS, SEATED_WEIGHTS, _load_mobilenet_v2
from .model import resolve_weights

YOLO_WEIGHTS = os.environ.get("V5_YOLO_WEIGHTS", "yolo11x.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
logger = logging.getLogger(__name__)
_LOCK = threading.RLock()  # ultralytics predictors are not thread-safe
_state: dict = {}

_transform = transforms.Compose(
    [
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def _yolo():
    if "yolo" not in _state:
        _state["yolo"] = YOLO(resolve_weights(YOLO_WEIGHTS))
    return _state["yolo"]


def _classifiers():
    if "cls" not in _state:
        _state["cls"] = (
            _load_mobilenet_v2(QUEUE_WEIGHTS).to(device),
            _load_mobilenet_v2(SEATED_WEIGHTS).to(device),
        )
    return _state["cls"]


DEFAULT_CONF = 0.15
DEFAULT_IMGSZ = int(os.environ.get("V5_IMGSZ", "1280"))

# ---- posture (seated vs standing) ----
SEAT_THRESHOLD = 0.50  # final label: seat_score >= this -> "seated"
SEAT_HARD = 0.85  # >= this: surely seated, can NOT join a queue. Unsure ones still can.
USE_FLIP_TTA = True  # average each classifier over the image + its mirror (steadier)
USE_HEIGHT_CUE = True  # seated people look shorter than standing people at the same image depth
HEIGHT_WEIGHT = 1.0  # strength of that cue (logit units); 0 = off
USE_CHAIR_CUE = True  # YOLO "chair" boxes behind a person's lower body -> more likely seated
CHAIR_WEIGHT = 0.8
CHAIR_MIN_CONF = 0.30  # ignore weak chair boxes

# ---- table cues ----
USE_CUP_CUE = True  # a tumbler / glass in front of a person's chest => seated at a table
CUP_MIN_CONF = 0.30
CUP_SEATED_SCORE = 0.90  # above SEAT_HARD: an eater can not be in the queue
COUNTER_RESCUE_FRACTION = 0.2  # no sign of seating in the photo (serving area): a crowd needs only this share looking 'queue'
FRAGMENT_KEEP_CONF = 0.50  # ...but a box this confident ...
FRAGMENT_KEEP_REL_H = 0.30  # ... and this tall (share of photo height) is a real person (front-row student cut by the photo edge)
DROP_HAND_FRAGMENTS = True  # a box that starts in the lower part of the photo and runs off the bottom is a hand / arm, not a person
USE_SCENE_CHECK = True  # no tumbler, chair or bent legs anywhere => do not trust "seated" from the classifier alone
NO_EVIDENCE_P = 0.995  # ...unless it is at least this sure
# ---- what kind of view is this? ----
SCENE = os.environ.get(
    "V5_SCENE", "auto"
)  # "auto" | "dining" (tables: people are seated unless their legs show standing)
# | "mixed" (never assume it; use this when a queue stands among the tables)
DINING_TABLE_AREA = 0.05  # auto: a detected dining table covering this share of the photo ...
DINING_SEATED_MIN = float(
    os.environ.get("V5_DINING_SEATED_MIN", "0.7")
)  # ... and at least this share of people already look seated => dining view

# ---- far-away people ----
USE_TILES = True  # also run YOLO on 6 enlarged, overlapping pieces of the photo to find small people at the back
TILE_CONF = 0.30
TILE_MAX_H = (
    0.30  # only ADD people shorter than this share of the photo (big ones are found already)
)

# For a FIXED camera (draw with show_grid). Polygons in pixels:
TABLE_ZONES = []  # [[(x,y),...], ...] bench / seating areas: head-and-chest centre inside => seated
SERVING_ZONE = None  # [(x,y),...] serving counter: nobody there is seated

# ---- duplicate boxes ----
DEDUPE_IOA = 0.85  # drop a box if >85% of it lies inside a bigger box
DEDUPE_PART_IOA = (
    0.60  # ...or >60% of it, when it is also lined up with that bigger box (a body part)
)
DEDUPE_ALIGN = (
    0.25  # "lined up" = centres and tops differ by less than this share of the bigger box
)

# ---- legs rule: seated people whose legs are VISIBLE must not be called standing ----
USE_POSE_CUE = True
POSE_WEIGHTS = os.environ.get(
    "V5_POSE_WEIGHTS", "yolo11m-pose.pt"
)  # downloads automatically. The small yolo11n-pose misses most legs; compare sizes with
#   compare_configs(..., {"pose n": {"pose_weights": "yolo11n-pose.pt"}, ...})
POSE_CONF = 0.25  # detection confidence for the pose model
POSE_KP_CONF = 0.50  # a hip / knee / ankle point must be this sure to count as "visible"
POSE_MATCH_IOU = 0.50  # pose person <-> detected person overlap needed to pair them
POSE_SEATED_RATIO = (
    0.50  # knee drops < this share of the torso length below the hip => thigh is flat
)
#   or pointing at the camera => SEATED (standing is about 0.8, seated near 0-0.3)
POSE_STANDING_RATIO = (
    0.70  # knee drops > this AND the ankle is clearly below the knee => legs straight
)
POSE_SEATED_MIN_SCORE = (
    0.80  # legs say "seated": seat_score is raised to at least this (0 = rule off).
)
#   KEEP BELOW SEAT_HARD, or legs-seated people can never join a queue
POSE_STAND_WEIGHT = (
    0.0  # optional pull towards standing when legs are visible and straight (0 = off)
)
POSE_ANKLE_CONF = 0.50  # ankle points must be this sure for the ankle-span rule
POSE_SPAN_SEATED = (
    1.45  # (ankle y - hip y) / torso: standing ~1.8, seated with feet on the floor ~1.0-1.4
)
POSE_SPAN_STANDING = 1.60  # above this the legs are straight and long => standing
POSE_SOLO_MIN_P = (
    0.15  # ONE leg says seated and nothing else agrees: still believe it if the classifier
)
#   gives at least this seated probability (a stepping person has ~0)

# ---- row-mates: people sitting side by side have their heads at the same level ----
USE_ROW_CUE = False  # OFF: on a real photo it tagged standing men next to seated people as seated. Try it per call:
#   compare_configs(..., {"row cue on": {"row_cue": True}})
ROW_SOURCE_MIN = 0.95  # a neighbour only counts as a sure-seated source if the classifier is this sure (or has chair/legs proof)
ROW_MAX_GAP = 1.6  # neighbour's centre within this many widths
ROW_HEAD_TOL = 0.20  # head tops within this share of the shorter box's height
ROW_SCORE = 0.70  # seat_score is raised to this (below SEAT_HARD: can still join a queue if everything else says so)

# ---- hidden people in a queue: weak head-sized boxes beside queue members ----
RECOVER_HIDDEN = False  # EXPERIMENTAL, off. On the faces-only queue photo it found nothing: the head boxes sit on people
# who are already counted, and geometry alone can not tell them apart. A head detector is the real fix.
WEAK_CONF = 0.05  # YOLO is asked for boxes down to this confidence
WEAK_MIN_REL_H = 0.12  # recovered box height, as a share of the median queue member's height
WEAK_MAX_REL_H = 0.50
WEAK_MAX_ABS = 6  # never recover more than this many per photo ...
WEAK_MAX_FRAC = 0.5  # ... or more than this share of the queue size

# ---- cut-off boxes and staff ----
EDGE_DAMP = 1.0  # 1 = off. 0.5 pulls cut-off boxes (touching the photo edge) towards 'unsure'. It helped a cut-off standing man at a
# counter but turned a cut-off SEATED girl into a queue candidate, so it is off until a test set says otherwise
STAFF_ZONE = None  # polygon [(x,y),...] behind the counter. Box centre inside => server, removed from all counts

# ---- queue ----
QUEUE_DIST_THRESHOLD = 1.6  # link people closer than this many body heights
QUEUE_MAX_HEIGHT_RATIO = 1.6  # ...and only if their heights are similar (same depth)
QUEUE_MIN_GROUP_SIZE = 3
QUEUE_MIN_ELONGATION = 2.0  # a group this line-shaped is accepted on shape alone
QUEUE_RESCUE_PROB = 0.60  # a person "looks queue" to the classifier above this
QUEUE_RESCUE_FRACTION = 0.50  # a blob (not line-shaped) is still a queue if this share looks queue
QUEUE_CORRIDOR = 0.6  # blob fallback: people within this many body heights of the fitted line
QUEUE_ZONE = None  # optional pixel polygon around the serving area
QUEUE_ZONE_MIN_FRACTION = 0.5
QUEUE_MIN_GROUP_SIZE_IN_ZONE = 2
QUEUE_CLASSIFIER_FRACTION = None  # optional HARD requirement (old behaviour); None = off


# ---------------- geometry helpers ----------------
def foot_point(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, y2)


def box_height(bbox):
    return max(bbox[3] - bbox[1], 1)


def pair_distance(a, b, normalize=True):
    ax, ay = foot_point(a["bbox"])
    bx, by = foot_point(b["bbox"])
    d = math.hypot(ax - bx, ay - by)
    return d / ((box_height(a["bbox"]) + box_height(b["bbox"])) / 2) if normalize else d


def point_in_polygon(pt, polygon):
    x, y = pt
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            if x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
    return inside


def group_elongation(points):
    """~1 for a round blob, large for a line (spread along main axis / spread across it)."""
    p = np.asarray(points, float)
    if len(p) < 3:
        return 1.0
    ev = np.linalg.eigvalsh(np.cov(p.T, bias=True))  # ascending
    return float(math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))


def _logit(p):
    p = min(max(p, 0.01), 0.99)
    return math.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


def _iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


# ---------------- detection + dedupe ----------------
def dedupe_people(dets, ioa=DEDUPE_IOA, part_ioa=DEDUPE_PART_IOA, align=DEDUPE_ALIGN):
    """Biggest boxes first. Drop a box if it lies almost entirely inside a kept box, or mostly inside AND
    lined up with it (an arm / torso fragment of the same person)."""
    keep = []
    for d in sorted(
        dets, key=lambda d: -((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
    ):
        x1, y1, x2, y2 = d["bbox"]
        w, h = max(x2 - x1, 1), max(y2 - y1, 1)
        area = w * h
        dup = False
        for k in keep:
            a1, b1, a2, b2 = k["bbox"]
            kw, kh = max(a2 - a1, 1), max(b2 - b1, 1)
            iw = min(x2, a2) - max(x1, a1)
            ih = min(y2, b2) - max(y1, b1)
            if iw <= 0 or ih <= 0:
                continue
            frac = iw * ih / area
            lined_up = (abs((x1 + x2) / 2 - (a1 + a2) / 2) <= align * kw) and (
                abs(y1 - b1) <= align * kh
            )
            if frac > ioa or (frac > part_ioa and lined_up):
                dup = True
                break
        if not dup:
            keep.append(d)
    return _merge_stacked(keep)


def _merge_stacked(keep):
    """One seated person is often found as TWO boxes: an upper-body box and a legs-only box directly below it.
    At the same depth two people can not be stacked vertically, so a box of similar width, centred under another,
    starting well below that box's top, is the legs of the same person. The upper-body box is kept (that is
    what the seated classifier was trained on)."""
    out = []
    for d in keep:
        x1, y1, x2, y2 = d["bbox"]
        w, h = max(x2 - x1, 1), max(y2 - y1, 1)
        frag = False
        for k in keep:
            if k is d:
                continue
            a1, b1, a2, b2 = k["bbox"]
            aw, ah = max(a2 - a1, 1), max(b2 - b1, 1)
            if (
                0.7 <= w / aw <= 1.3
                and abs((x1 + x2) / 2 - (a1 + a2) / 2) <= 0.25 * max(w, aw)
                and b1 + 0.6 * ah <= y1 <= b2 + 0.6 * ah
                and h <= 1.2 * ah
            ):
                frag = True
                break
        if not frag:
            out.append(d)
    return out


def detect(image_path, conf, imgsz, dedupe=True, weak_conf=None):
    """People (class 0), chairs (56) and glasses / cups (40, 41) in one YOLO pass.
    Returns (people, chairs, boxes_merged, weak). `weak` = person boxes between weak_conf and conf."""
    low = conf if weak_conf is None else min(conf, weak_conf)
    r = _yolo()(
        image_path, conf=low, iou=0.5, imgsz=imgsz, classes=[0, 40, 41, 56, 60], verbose=False
    )[0]
    people, chairs, weak = [], [], []
    for b in r.boxes:
        item = {"bbox": b.xyxy[0].tolist(), "confidence": round(float(b.conf[0]), 3)}
        if int(b.cls[0]) == 0:
            (people if item["confidence"] >= conf else weak).append(item)
        elif int(b.cls[0]) == 60:
            a1, b1, a2, b2 = item["bbox"]
            chairs.append(
                dict(item, table=(a2 - a1) * (b2 - b1) / (r.orig_shape[0] * r.orig_shape[1]))
            )
        elif int(b.cls[0]) == 56:
            if item["confidence"] >= CHAIR_MIN_CONF:
                chairs.append(item)
        elif item["confidence"] >= CUP_MIN_CONF:
            chairs.append(dict(item, cup=True))  # kept in the same list, flagged
    kept = dedupe_people(people) if dedupe else people
    dropped = [p for p in people if not any(p is k for k in kept)]
    return kept, chairs, dropped, weak


# ---------------- legs rule (pose) ----------------
_pose_cache = {}


def _get_pose(name):
    if name not in _pose_cache:
        try:
            _pose_cache[name] = YOLO(resolve_weights(name))
        except Exception as e:
            logger.warning("pose model %r could not be loaded (%s); the legs rule is OFF", name, e)
            _pose_cache[name] = None
    return _pose_cache[name]


def detect_pose(image_path, imgsz, weights=None):
    """Person boxes + 17 body keypoints (x, y, confidence). [] if the pose model is not loaded."""
    m = _get_pose(weights or POSE_WEIGHTS)
    if m is None:
        return []
    r = m(image_path, conf=POSE_CONF, iou=0.5, imgsz=imgsz, verbose=False)[0]
    if r.keypoints is None or r.boxes is None:
        return []
    kps = r.keypoints.data.cpu().numpy()
    boxes = r.boxes.xyxy.cpu().numpy()
    return [{"bbox": b.tolist(), "kp": k} for b, k in zip(boxes, kps)]


def leg_cue(
    kp, kp_conf=POSE_KP_CONF, seated_ratio=POSE_SEATED_RATIO, standing_ratio=POSE_STANDING_RATIO
):
    """Look at the shoulders, hips, knees and ankles of ONE person (COCO keypoints).
    Returns (cue, ratio, votes). cue is "seated_legs", "standing_legs" or None (hidden / unclear).
    Two measurements, both divided by the torso length (so camera distance cancels out):
      knee drop  = (knee y - hip y)      small => thigh flat => seated
      ankle span = (ankle y - hip y)     standing ~1.8; seated, feet on the floor ~1.0-1.4
    votes = how many measurements say seated (the ankle span counts double: it is the stronger one)."""

    def pt(i, c=kp_conf):
        x, y, cf = kp[i]
        return (float(x), float(y)) if cf >= c else None

    shoulders = [p for p in (pt(5), pt(6)) if p]
    hips = [p for p in (pt(11), pt(12)) if p]
    if not shoulders or not hips:
        return None, None, 0
    sx, sy = np.mean(shoulders, axis=0)
    hx, hy = np.mean(hips, axis=0)
    torso = math.hypot(sx - hx, sy - hy)
    if torso < 1:
        return None, None, 0
    seated_votes = standing_votes = 0
    ratios = []
    for hip_i, knee_i, ankle_i in ((11, 13, 15), (12, 14, 16)):
        hip, knee, ankle = pt(hip_i), pt(knee_i), pt(ankle_i)
        if hip is None or knee is None:
            continue
        drop = (knee[1] - hip[1]) / torso
        ratios.append(drop)
        if drop < seated_ratio:
            seated_votes += 1
        elif drop > standing_ratio and ankle is not None and (ankle[1] - knee[1]) / torso > 0.5:
            standing_votes += 1
    ankles = [p for p in (pt(15, POSE_ANKLE_CONF), pt(16, POSE_ANKLE_CONF)) if p]
    if ankles:
        span = (float(np.mean([a[1] for a in ankles])) - hy) / torso
        if span < POSE_SPAN_SEATED:
            seated_votes += 2
        elif span > POSE_SPAN_STANDING:
            standing_votes += 1
    if not ratios and not ankles:
        return None, None, 0
    ratio = float(np.mean(ratios)) if ratios else None
    if seated_votes and not standing_votes:
        return "seated_legs", ratio, seated_votes
    if standing_votes and not seated_votes:
        return "standing_legs", ratio, 0
    return None, ratio, 0


def _match_pose(bbox, pose):
    best, best_iou = None, POSE_MATCH_IOU
    for p in pose:
        v = _iou(bbox, p["bbox"])
        if v >= best_iou:
            best, best_iou = p["kp"], v
    return best


# ---------------- classifiers (batched, flip-averaged) ----------------
def _probs(model, crops, tta=USE_FLIP_TTA, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), bs):
            pils = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops[i : i + bs]]
            x = torch.stack([_transform(p) for p in pils]).to(device)
            p = torch.softmax(model(x), 1)
            if tta:
                p = (p + torch.softmax(model(torch.flip(x, dims=[3])), 1)) / 2
            out.append(p.cpu())
    return torch.cat(out).numpy()


def score_people(img, dets, chairs=(), pose=(), row_cue=None):
    """Adds to each det: p_seated, queue_p, h_ratio, seat_score, seated, leg_cue, thigh_ratio, legs_flipped."""
    H, W = img.shape[:2]
    crops, idx = [], []
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = map(int, d["bbox"])
        c = img[
            max(0, y1) : min(H, y2), max(0, x1) : min(W, x2)
        ]  # no padding = same as training crops
        d.update(
            p_seated=0.0,
            queue_p=0.0,
            h_ratio=None,
            seat_score=0.0,
            seated=False,
            leg_cue=None,
            thigh_ratio=None,
            legs_flipped=False,
        )
        if c.size:
            crops.append(c)
            idx.append(i)
    if crops:
        queue_model, seated_model = _classifiers()
        ps = _probs(seated_model, crops)[:, 0]  # seated=0
        pq = _probs(queue_model, crops)[:, 1]  # queue=1
        for j, i in enumerate(idx):
            dets[i]["p_seated"], dets[i]["queue_p"] = float(ps[j]), float(pq[j])

    # cue 1: height vs. what a STANDING person at that image depth should measure
    ratio = _height_ratio(dets, H) if (USE_HEIGHT_CUE and HEIGHT_WEIGHT > 0) else {}
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = d["bbox"]
        truncated = x1 <= 3 or y1 <= 3 or x2 >= W - 3 or y2 >= H - 3
        d["truncated"] = bool(truncated)
        s = _logit(d["p_seated"])
        if truncated:
            s *= EDGE_DAMP  # cut-off crop: the classifier is guessing
        support, chair_hit = [], False  # independent hints that the person is seated
        if i in ratio:
            d["h_ratio"] = round(ratio[i], 2)
            s += HEIGHT_WEIGHT * float(np.clip((0.85 - ratio[i]) / 0.25, -1, 1))
            if ratio[i] < 0.85:
                support.append("short")
        # cue 2: a chair box sitting behind the lower body
        if USE_CHAIR_CUE and chairs:
            for c in chairs:
                if c.get("cup") or "table" in c:
                    continue
                cx, cy = (c["bbox"][0] + c["bbox"][2]) / 2, (c["bbox"][1] + c["bbox"][3]) / 2
                if x1 <= cx <= x2 and y1 + 0.45 * (y2 - y1) <= cy <= y2:
                    s += CHAIR_WEIGHT
                    support.append("chair")
                    chair_hit = True
                    break
        # cue 3: the LEGS. Visible and bent => seated, but a single leg needs backing
        cue, thigh, n_legs = None, None, 0
        if pose:
            kp = _match_pose(d["bbox"], pose)
            if kp is not None:
                cue, thigh, n_legs = leg_cue(kp)
        if cue == "standing_legs":
            s -= POSE_STAND_WEIGHT
        score = _sigmoid(s)
        before = score
        legs_lock = bool(
            cue == "seated_legs" and (n_legs >= 2 or support or d["p_seated"] >= POSE_SOLO_MIN_P)
        )
        if legs_lock:
            score = max(score, POSE_SEATED_MIN_SCORE)
            support.append("legs")
        d["seat_score"] = score
        d["seat_cues"] = support
        d["seat_evidence"] = bool(
            chair_hit or legs_lock
        )  # hard proof: this person can not be in the queue
        # cue 4: a tumbler on the table in front of the chest
        if USE_CUP_CUE and _cup_in_front(
            d["bbox"], chairs, _match_pose(d["bbox"], pose) if pose else None
        ):
            score = max(score, CUP_SEATED_SCORE)
            d["seat_score"] = score
            support.append("cup")
            d["seat_evidence"] = True
        d["seated"] = score >= SEAT_THRESHOLD
        d["leg_cue"] = cue
        d["thigh_ratio"] = None if thigh is None else round(thigh, 2)
        d["legs_flipped"] = bool(cue == "seated_legs" and before < SEAT_THRESHOLD <= score)
    if USE_ROW_CUE if row_cue is None else row_cue:
        _row_mates(dets)
    if USE_SCENE_CHECK and not any(d["seat_evidence"] for d in dets):
        for d in dets:
            if d["seated"] and d["p_seated"] < NO_EVIDENCE_P:
                d["seated"], d["seat_score"] = False, 0.40
                d["seat_cues"] = d["seat_cues"] + ["unproven"]
    if _is_dining(dets, chairs):
        for d in dets:
            standing = (
                d["leg_cue"] == "standing_legs"
                and d["p_seated"] < 0.5
                and "cup" not in d["seat_cues"]
            )
            if not standing:
                d.update(seated=True, seat_score=max(d["seat_score"], 0.90), seat_evidence=True)
                d["seat_cues"] = [c for c in d["seat_cues"] if c != "unproven"] + ["dining"]
    for d in dets:  # hand-drawn zones have the last word
        x1, y1, x2, y2 = d["bbox"]
        chest = ((x1 + x2) / 2, y1 + 0.35 * (y2 - y1))
        if any(point_in_polygon(chest, z) for z in TABLE_ZONES):
            d.update(seated=True, seat_score=1.0, seat_evidence=True)
        elif SERVING_ZONE and point_in_polygon(chest, SERVING_ZONE):
            d.update(seated=False, seat_score=0.0, seat_evidence=False)
    return dets


def _is_dining(dets, objects):
    if SCENE != "auto":
        return SCENE == "dining"
    if not dets or not any(c.get("table", 0) >= DINING_TABLE_AREA for c in objects):
        return False
    looks = sum(
        d["p_seated"] >= 0.5 or "cup" in d["seat_cues"] or "legs" in d["seat_cues"] for d in dets
    )
    return looks / len(dets) >= DINING_SEATED_MIN


def _cup_in_front(bbox, objects, kp):
    """True if a cup sits in front of this person's chest / lap, at a believable size for that depth."""
    x1, y1, x2, y2 = bbox
    h = max(y2 - y1, 1)
    top, unit, lo, hi = y1, h, 0.25, 1.25  # no pose: measure with the box
    if kp is not None:
        sh = [kp[i][1] for i in (5, 6) if kp[i][2] >= 0.5]
        hp = [kp[i][1] for i in (11, 12) if kp[i][2] >= 0.3]
        if sh and hp and np.mean(hp) - np.mean(sh) > 0.15 * h:
            top, unit, lo, hi = float(np.mean(sh)), float(np.mean(hp) - np.mean(sh)), 0.2, 1.6
    for c in objects:
        if not c.get("cup"):
            continue
        a1, b1, a2, b2 = c["bbox"]
        cx, cy = (a1 + a2) / 2, (b1 + b2) / 2
        if x1 <= cx <= x2 and lo <= (cy - top) / unit <= hi and 0.08 <= (b2 - b1) / unit <= 0.8:
            return True
    return False


def _row_mates(dets):
    """People sitting side by side at a bench have their heads at the same level. A tall box (legs showing)
    next to a sure-seated person, with the SAME head level, is seated too. A standing person beside a seated
    one has a clearly higher head, so is not touched. Sources must be very sure (classifier >= ROW_SOURCE_MIN,
    or chair/legs proof) so a counter scene where the classifier is wrong does not spread the mistake."""
    src = [
        j for j, d in enumerate(dets) if d["seat_score"] >= ROW_SOURCE_MIN or d.get("seat_evidence")
    ]
    for i, d in enumerate(dets):
        if d["seat_score"] >= ROW_SCORE:
            continue
        x1, y1, x2, y2 = d["bbox"]
        w, h = max(x2 - x1, 1), max(y2 - y1, 1)
        hits = []
        for j in src:
            if j == i:
                continue
            a1, b1, a2, b2 = dets[j]["bbox"]
            aw, ah = max(a2 - a1, 1), max(b2 - b1, 1)
            if abs((x1 + x2) / 2 - (a1 + a2) / 2) > ROW_MAX_GAP * max(w, aw):
                continue
            if not 0.5 <= w / aw <= 2.0:
                continue
            if abs(y1 - b1) > ROW_HEAD_TOL * min(h, ah):
                continue
            hits.append(j)
        if hits:
            d["seat_score"] = ROW_SCORE
            d["seated"] = True
            d["seat_cues"] = list(d.get("seat_cues", [])) + ["row"]
            # a single classifier-only neighbour is not proof; proof or two neighbours is
            if any(dets[j].get("seat_evidence") for j in hits) or len(hits) >= 2:
                d["seat_evidence"] = True


def _height_ratio(dets, img_h):
    """Robust line fit  height = a*foot_y + b  over people the classifier calls standing.
    Returns {index: height / expected_standing_height}. Empty if the scene can't support a fit."""
    pts = [
        (i, foot_point(d["bbox"])[1], box_height(d["bbox"]))
        for i, d in enumerate(dets)
        if d["p_seated"] < 0.5
    ]
    if len(pts) < 6:
        return {}
    y = np.array([p[1] for p in pts])
    h = np.array([p[2] for p in pts])
    if np.ptp(y) < 0.15 * img_h:
        return {}  # all at one depth: slope unknowable
    a, b = np.polyfit(y, h, 1)
    for _ in range(2):  # drop outliers (seated people the classifier missed)
        res = h - (a * y + b)
        mad = np.median(np.abs(res)) + 1e-6
        m = np.abs(res) < 2.5 * 1.48 * mad
        if m.sum() < 5:
            return {}
        a, b = np.polyfit(y[m], h[m], 1)
    if a <= 0:
        return {}  # perspective says lower in image = bigger; else fit is junk
    pred = a * y + b
    ss_res = float(((h - pred) ** 2).sum())
    ss_tot = float(((h - h.mean()) ** 2).sum()) + 1e-9
    if 1 - ss_res / ss_tot < 0.4:
        return {}
    return {
        i: box_height(d["bbox"]) / max(a * foot_point(d["bbox"])[1] + b, 1)
        for i, d in enumerate(dets)
    }


# ---------------- queue grouping ----------------
def assign_queue_by_distance(
    detections,
    dist_threshold=QUEUE_DIST_THRESHOLD,
    min_group_size=QUEUE_MIN_GROUP_SIZE,
    normalize=True,
    min_elongation=QUEUE_MIN_ELONGATION,
    queue_zone=QUEUE_ZONE,
    zone_min_fraction=QUEUE_ZONE_MIN_FRACTION,
    min_group_size_in_zone=QUEUE_MIN_GROUP_SIZE_IN_ZONE,
    min_classifier_fraction=QUEUE_CLASSIFIER_FRACTION,
    seat_hard=SEAT_HARD,
    max_height_ratio=QUEUE_MAX_HEIGHT_RATIO,
    rescue_prob=QUEUE_RESCUE_PROB,
    rescue_fraction=QUEUE_RESCUE_FRACTION,
    corridor=QUEUE_CORRIDOR,
):
    """
    1. Candidates = everyone NOT surely seated (seat_score < seat_hard). An unsure person can still
       join a queue, so one wrong 'seated' call no longer breaks a line.
    2. Link candidates whose feet are within dist_threshold body-heights AND whose heights are similar.
    3. Judge each linked group:
         - fewer than min_group_size            -> too_small
         - line-shaped (elongation >= min)      -> queue
         - round blob, but >= rescue_fraction of it looks 'queue' to the classifier -> queue
         - round blob otherwise: keep only the people along its main axis (a line hidden inside
           the crowd); if that line is big enough it is the queue, the rest is 'blob'
       With a queue_zone: >= zone_min_fraction inside the zone and >= min_group_size_in_zone people.
    Fills in place: in_queue, queue_group, queue_reject. Returns (n_groups, rejected).
    """
    for d in detections:
        d["in_queue"], d["queue_group"], d["queue_reject"] = False, None, None
    cand = [
        i
        for i, d in enumerate(detections)
        if d.get("seat_score", 1.0 if d.get("seated") else 0.0) < seat_hard
        and not d.get("seat_evidence", False)
    ]
    parent = {i: i for i in cand}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in range(len(cand)):
        for b in range(a + 1, len(cand)):
            i, j = cand[a], cand[b]
            hi, hj = box_height(detections[i]["bbox"]), box_height(detections[j]["bbox"])
            if max(hi, hj) / min(hi, hj) > max_height_ratio:
                continue
            if pair_distance(detections[i], detections[j], normalize) <= dist_threshold:
                parent[find(i)] = find(j)
    groups = {}
    for i in cand:
        groups.setdefault(find(i), []).append(i)

    n_groups, rejected = 0, []

    def accept(members):
        nonlocal n_groups
        for i in members:
            (
                detections[i]["in_queue"],
                detections[i]["queue_group"],
                detections[i]["queue_reject"],
            ) = True, n_groups, None
        n_groups += 1

    def share(members):
        return sum(detections[i].get("queue_p", 0.0) >= rescue_prob for i in members) / len(members)

    for members in groups.values():
        size = len(members)
        pts = [foot_point(detections[i]["bbox"]) for i in members]
        reason = None
        if queue_zone is not None:
            if sum(point_in_polygon(p, queue_zone) for p in pts) / size < zone_min_fraction:
                reason = "outside_zone"
            elif size < min_group_size_in_zone:
                reason = "too_small"
        elif size < min_group_size:
            reason = "too_small"
        else:
            line_ok = min_elongation is None or group_elongation(pts) >= min_elongation
            if not line_ok and share(members) < rescue_fraction:
                sub = _main_axis_members(detections, members, corridor)
                if len(sub) >= min_group_size and (
                    min_elongation is None
                    or group_elongation([foot_point(detections[i]["bbox"]) for i in sub])
                    >= min_elongation
                ):
                    accept(sub)
                    for i in set(members) - set(sub):
                        detections[i]["queue_reject"] = "blob"
                    if size - len(sub) >= 2:
                        rejected.append({"size": size - len(sub), "reason": "blob"})
                    continue
                reason = "blob"
        if (
            reason is None
            and min_classifier_fraction is not None
            and share(members) < min_classifier_fraction
        ):
            reason = "classifier"
        if reason is None:
            accept(members)
        else:
            for i in members:
                detections[i]["queue_reject"] = reason
            if size >= 2:
                rejected.append({"size": size, "reason": reason})
    return n_groups, rejected


def _main_axis_members(dets, members, corridor, iters=80, seed=0):
    """Robust line fit (RANSAC) through the group's foot points. Returns the members lying within
    `corridor` body-heights of the best line: the queue hidden inside a crowd."""
    p = np.array([foot_point(dets[i]["bbox"]) for i in members], float)
    mh = float(np.mean([box_height(dets[i]["bbox"]) for i in members]))
    tol, rng, n, best = corridor * mh, np.random.default_rng(seed), len(members), []
    for _ in range(iters):
        a, b = rng.choice(n, 2, replace=False)
        v = p[b] - p[a]
        L = float(np.hypot(*v))
        if L < 0.5 * mh:
            continue  # two almost-identical points make an unstable line
        nrm = np.array([-v[1], v[0]]) / L
        inl = [members[k] for k in range(n) if abs((p[k] - p[a]) @ nrm) <= tol]
        if len(inl) > len(best):
            best = inl
    return best


# ---------------- settings + pipeline ----------------
def current_queue_cfg():
    return dict(
        dist_threshold=QUEUE_DIST_THRESHOLD,
        min_group_size=QUEUE_MIN_GROUP_SIZE,
        min_elongation=QUEUE_MIN_ELONGATION,
        queue_zone=QUEUE_ZONE,
        zone_min_fraction=QUEUE_ZONE_MIN_FRACTION,
        min_group_size_in_zone=QUEUE_MIN_GROUP_SIZE_IN_ZONE,
        min_classifier_fraction=QUEUE_CLASSIFIER_FRACTION,
        seat_hard=SEAT_HARD,
        max_height_ratio=QUEUE_MAX_HEIGHT_RATIO,
        rescue_prob=QUEUE_RESCUE_PROB,
        rescue_fraction=QUEUE_RESCUE_FRACTION,
        corridor=QUEUE_CORRIDOR,
    )


def recover_hidden(dets, weak):
    """People standing in a queue with only their head showing get a weak, head-sized YOLO box (conf 0.05-0.15).
    Accept such a box if: it is head-sized, it is NOT the head of a person already counted, and it sits right
    beside a queue member. Capped, and flagged `recovered` so you can see exactly what was added."""
    members = [d for d in dets if d["in_queue"]]
    if len(members) < 2 or not weak:
        return []
    mh = float(np.median([box_height(d["bbox"]) for d in members]))
    cap = min(WEAK_MAX_ABS, max(1, int(WEAK_MAX_FRAC * len(members))))
    out = []
    for w in sorted(weak, key=lambda w: -w["confidence"]):
        x1, y1, x2, y2 = w["bbox"]
        ww, wh = max(x2 - x1, 1), max(y2 - y1, 1)
        if not (WEAK_MIN_REL_H * mh <= wh <= WEAK_MAX_REL_H * mh) or not (0.4 <= ww / wh <= 1.4):
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        own_head = False
        for d in dets + out:
            a1, b1, a2, b2 = d["bbox"]
            aw, ah = max(a2 - a1, 1), max(b2 - b1, 1)
            iw, ih = min(x2, a2) - max(x1, a1), min(y2, b2) - max(y1, b1)
            if (
                iw > 0
                and ih > 0
                and iw * ih / (ww * wh) > 0.5
                and abs(cx - (a1 + a2) / 2) <= 0.3 * aw
                and abs(y1 - b1) <= 0.15 * ah
            ):
                own_head = True
                break
        if own_head:
            continue
        near = [
            d
            for d in members
            if math.hypot(
                cx - (d["bbox"][0] + d["bbox"][2]) / 2, cy - (d["bbox"][1] + d["bbox"][3]) / 2
            )
            <= 1.0 * box_height(d["bbox"])
        ]
        if not near:
            continue
        out.append(
            {
                "bbox": w["bbox"],
                "confidence": w["confidence"],
                "p_seated": 0.0,
                "queue_p": 0.0,
                "h_ratio": None,
                "seat_score": 0.0,
                "seated": False,
                "leg_cue": None,
                "thigh_ratio": None,
                "legs_flipped": False,
                "truncated": False,
                "seat_cues": [],
                "seat_evidence": False,
                "in_queue": True,
                "queue_group": near[0]["queue_group"],
                "queue_reject": None,
                "recovered": True,
            }
        )
        if len(out) >= cap:
            break
    return out


def _merge_same_sides(dets, tol=0.08):
    """Two boxes with the same left and right edges that overlap a lot are one person boxed twice."""
    out = []
    for d in sorted(dets, key=lambda d: -d["confidence"]):
        x1, y1, x2, y2 = d["bbox"]
        for k in out:
            a1, b1, a2, b2 = k["bbox"]
            w = min(x2 - x1, a2 - a1)
            if (
                abs(x1 - a1) <= tol * w
                and abs(x2 - a2) <= tol * w
                and min(y2, b2) - max(y1, b1) >= 0.5 * min(y2 - y1, b2 - b1)
            ):
                pass  # keep the more confident box as it is
                break
        else:
            out.append(dict(d))
    return out


def _restore_people(kept, dropped, pose, min_iou=0.6, min_gap=0.3):
    """Bring back a box the duplicate filter removed if the pose model sees a separate body there.
    "Separate" = its shoulders are clearly away from the shoulders of every body already counted
    (an upper-body box and a full-body box of one person share their shoulders)."""

    def body(box):
        scores = [_iou(box, p["bbox"]) for p in pose]
        i = int(np.argmax(scores)) if scores else -1
        if i < 0 or scores[i] < min_iou:
            return None
        kp = pose[i]["kp"]
        return (kp[5][:2] + kp[6][:2]) / 2, box[2] - box[0]

    taken = [b for b in (body(d["bbox"]) for d in kept) if b]
    loose = [
        d["bbox"] for d in kept if not body(d["bbox"])
    ]  # kept boxes with no skeleton to compare with

    def inside(a, k):
        iw = min(a[2], k[2]) - max(a[0], k[0])
        ih = min(a[3], k[3]) - max(a[1], k[1])
        return max(iw, 0) * max(ih, 0) / max((a[2] - a[0]) * (a[3] - a[1]), 1)

    def same_head(a, k):  # tops level and centres close: the same person, not someone behind
        return abs(a[1] - k[1]) <= 0.15 * min(a[3] - a[1], k[3] - k[1]) and abs(
            (a[0] + a[2]) - (k[0] + k[2])
        ) / 2 <= 0.25 * (k[2] - k[0])

    dropped = [
        d
        for d in dropped
        if not any(inside(d["bbox"], k) >= 0.6 and same_head(d["bbox"], k) for k in loose)
    ]
    back = []
    for d in sorted(dropped, key=lambda d: -d["confidence"]):
        b = body(d["bbox"])
        if b and all(math.hypot(*(b[0] - t[0])) > min_gap * min(b[1], t[1]) for t in taken):
            taken.append(b)
            back.append(d)
    return back


def _far_people(img, have, conf=TILE_CONF, max_h=TILE_MAX_H):
    """Small people at the back: detect again on a 3x2 grid of overlapping, enlarged pieces of the photo."""
    H, W = img.shape[:2]
    tw, th = int(W * 0.4), int(H * 0.6)
    found = []
    for y0 in (0, H - th):
        for x0 in (0, (W - tw) // 2, W - tw):
            r = _yolo()(
                img[y0 : y0 + th, x0 : x0 + tw],
                conf=conf,
                iou=0.5,
                imgsz=960,
                classes=[0],
                verbose=False,
            )[0]
            for b in r.boxes:
                a1, b1, a2, b2 = b.xyxy[0].tolist()
                if (
                    (a1 <= 3 and x0 > 0)
                    or (a2 >= tw - 3 and x0 + tw < W)
                    or (b1 <= 3 and y0 > 0)
                    or (b2 >= th - 3 and y0 + th < H)
                ):
                    continue  # cut by the edge of the piece
                box = [a1 + x0, b1 + y0, a2 + x0, b2 + y0]
                if (
                    box[3] - box[1] <= max_h * H and box[1] < 0.6 * H
                ):  # lower down it is legs, not a far person
                    found.append(
                        {"bbox": box, "confidence": round(float(b.conf[0]), 3), "far": True}
                    )
    out = []
    for d in sorted(found, key=lambda d: -d["confidence"]):
        x1, y1, x2, y2 = d["bbox"]
        area = max((x2 - x1) * (y2 - y1), 1)

        def same(k):
            a1, b1, a2, b2 = k["bbox"]
            iw, ih = min(x2, a2) - max(x1, a1), min(y2, b2) - max(y1, b1)
            if iw <= 0 or ih <= 0:
                return False
            if _iou(d["bbox"], k["bbox"]) > 0.4:
                return True
            # mostly inside a box of similar size, or the head of a bigger one
            head = abs(y1 - b1) <= 0.15 * (y2 - y1) and abs((x1 + x2) - (a1 + a2)) / 2 <= 0.25 * (
                a2 - a1
            )
            return iw * ih / area > 0.6 and (head or (b2 - b1) < 2 * (y2 - y1))

        if not any(same(k) for k in have + out):
            out.append(d)
    return out


def analyze(
    image_path,
    conf=None,
    imgsz=None,
    dedupe=True,
    use_pose=None,
    staff_zone="default",
    pose_weights=None,
):
    """The slow part (YOLO + pose). Run once per photo; finish() can then be repeated with other settings."""
    conf = DEFAULT_CONF if conf is None else conf
    imgsz = DEFAULT_IMGSZ if imgsz is None else imgsz
    img = image_path if isinstance(image_path, np.ndarray) else cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    detections, chairs, dropped, weak = detect(
        image_path, conf, imgsz, dedupe=dedupe, weak_conf=WEAK_CONF if RECOVER_HIDDEN else None
    )
    want_pose = USE_POSE_CUE if use_pose is None else use_pose
    pose = detect_pose(image_path, imgsz, pose_weights) if want_pose else []
    if dedupe:
        merged = _merge_same_sides(detections)
        extra, detections = len(detections) - len(merged), merged
    else:
        extra = 0
    back = _restore_people(
        detections, dropped, pose
    )  # overlapping people in a queue are not duplicates
    detections = detections + back
    removed = len(dropped) - len(back) + extra
    if DROP_HAND_FRAGMENTS:
        H = img.shape[0]

        def _fragment(
            d,
        ):  # starts low, runs off the bottom edge ... and is NOT a big, confident person
            x1, y1, x2, y2 = d["bbox"]
            if not (y1 > 0.45 * H and y2 >= H - 8):
                return False
            big_person = (
                d["confidence"] >= FRAGMENT_KEEP_CONF and (y2 - y1) >= FRAGMENT_KEEP_REL_H * H
            )
            return not big_person

        whole = [d for d in detections if not _fragment(d)]
        removed += len(detections) - len(whole)
        detections = whole
    hall = SCENE == "dining" or any(c.get("table", 0) >= DINING_TABLE_AREA for c in chairs)
    if (
        USE_TILES and hall
    ):  # only in views with tables: at a counter it mostly adds hands and clutter
        detections = detections + _far_people(img, detections)
    zone = STAFF_ZONE if (isinstance(staff_zone, str) and staff_zone == "default") else staff_zone
    staff_removed = 0
    if zone is not None:
        kept = []
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            if point_in_polygon(((x1 + x2) / 2, (y1 + y2) / 2), zone):
                staff_removed += 1
            else:
                kept.append(d)
        detections = kept
        weak = [
            w
            for w in weak
            if not point_in_polygon(
                ((w["bbox"][0] + w["bbox"][2]) / 2, (w["bbox"][1] + w["bbox"][3]) / 2), zone
            )
        ]
    return {
        "img": img,
        "detections": detections,
        "chairs": chairs,
        "pose": pose,
        "removed": removed,
        "weak": weak,
        "staff_removed": staff_removed,
        "conf": conf,
        "imgsz": imgsz,
    }


def finish(a, queue_mode="distance", row_cue=None, **overrides):
    """The fast part: classifiers, posture cues, queue grouping, counts."""
    cfg = current_queue_cfg()
    bad = set(overrides) - set(cfg)
    if bad:
        raise TypeError(f"Unknown setting(s): {sorted(bad)}. Valid: {sorted(cfg)}")
    cfg.update(overrides)
    detections = copy.deepcopy(a["detections"])
    score_people(a["img"], detections, a["chairs"], a["pose"], row_cue=row_cue)
    n_groups, rejected = 0, []
    if queue_mode == "distance":
        if "rescue_fraction" not in overrides and not any(
            d.get("seat_evidence") for d in detections
        ):
            cfg["rescue_fraction"] = min(cfg["rescue_fraction"], COUNTER_RESCUE_FRACTION)
        n_groups, rejected = assign_queue_by_distance(detections, **cfg)
    elif queue_mode == "classifier":
        for d in detections:
            d["in_queue"], d["queue_group"], d["queue_reject"] = d["queue_p"] >= 0.5, None, None
    else:
        raise ValueError("queue_mode must be 'distance' or 'classifier'")
    for d in detections:
        if d["in_queue"]:
            d["seated"] = False  # buckets stay mutually exclusive
    recovered = (
        recover_hidden(detections, a.get("weak", []))
        if (RECOVER_HIDDEN and queue_mode == "distance")
        else []
    )
    detections.extend(recovered)
    q = sum(d["in_queue"] for d in detections)
    s = sum(d["seated"] for d in detections)
    total = len(detections)
    return {
        "headcount": total,
        "queue_count": q,
        "queue_groups": n_groups,
        "rejected_groups": rejected,
        "seated_count": s,
        "standing_other_count": total - q - s,
        "settings": cfg,
        "conf": a["conf"],
        "imgsz": a["imgsz"],
        "dedupe_removed": a["removed"],
        "staff_removed": a["staff_removed"],
        "recovered": len(recovered),
        "legs_flipped": sum(d["legs_flipped"] for d in detections),
        "detections": detections,
    }


def analyze_frame(image_bgr: np.ndarray, **overrides) -> dict:
    """One BGR frame in, counts out. Same keys the legacy engine returns, plus the per-person details."""
    with _LOCK:
        result = finish(analyze(image_bgr), queue_mode="distance", **overrides)
    people = [
        {
            k: d[k]
            for k in ("bbox", "confidence", "seated", "in_queue", "seat_score", "queue_p")
            if k in d
        }
        for d in result["detections"]
    ]
    return {
        "headcount": result["headcount"],
        "queue_count": result["queue_count"],
        "sitting": result["seated_count"],
        "standing": result["queue_count"] + result["standing_other_count"],
        "standing_other_count": result["standing_other_count"],
        "queue_groups": result["queue_groups"],
        "rejected_groups": result["rejected_groups"],
        "rescued_count": 0,
        "people": people,
        "method": "distance",
    }
