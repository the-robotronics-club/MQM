"""Weight-free tests of the v5 scene engine: merging, legs rule, queue grouping, wiring."""

import numpy as np
import pytest

from inference import pipeline, scene_v5
from inference.scene_v5 import (
    _merge_stacked,
    assign_queue_by_distance,
    dedupe_people,
    leg_cue,
)


def box(x1, y1, x2, y2, conf=0.9):
    return {"bbox": [x1, y1, x2, y2], "confidence": conf}


def keypoints(**points):
    """17 COCO keypoints, all hidden, then set the named ones: ls rs lh rh lk rk la ra."""
    index = {"ls": 5, "rs": 6, "lh": 11, "rh": 12, "lk": 13, "rk": 14, "la": 15, "ra": 16}
    kp = np.zeros((17, 3))
    for name, (x, y) in points.items():
        kp[index[name]] = (x, y, 0.95)
    return kp


def test_box_inside_a_bigger_aligned_box_is_a_duplicate():
    big, part = box(100, 100, 200, 400), box(110, 105, 190, 250, 0.6)
    assert len(dedupe_people([big, part])) == 1


def test_two_separate_people_are_both_kept():
    assert len(dedupe_people([box(0, 100, 100, 400), box(300, 100, 400, 400)])) == 2


def test_legs_only_box_below_an_upper_body_box_is_merged():
    upper, legs = box(100, 100, 200, 300), box(105, 300, 195, 420, 0.5)
    merged = _merge_stacked([upper, legs])
    assert [d["bbox"] for d in merged] == [upper["bbox"]]


def test_bent_legs_with_feet_close_to_the_hips_read_as_seated():
    kp = keypoints(
        ls=(90, 100),
        rs=(110, 100),
        lh=(92, 200),
        rh=(108, 200),
        lk=(80, 215),
        rk=(120, 215),
        la=(80, 270),
        ra=(120, 270),
    )
    assert leg_cue(kp)[0] == "seated_legs"


def test_straight_long_legs_read_as_standing():
    kp = keypoints(
        ls=(90, 100),
        rs=(110, 100),
        lh=(92, 200),
        rh=(108, 200),
        lk=(92, 300),
        rk=(108, 300),
        la=(92, 400),
        ra=(108, 400),
    )
    assert leg_cue(kp)[0] == "standing_legs"


def test_hidden_legs_give_no_cue():
    kp = keypoints(ls=(90, 100), rs=(110, 100), lh=(92, 200), rh=(108, 200))
    assert leg_cue(kp)[0] is None


def standing(x, top=100, bottom=300):
    return {"bbox": [x, top, x + 40, bottom], "seated": False, "seat_score": 0.1, "queue_p": 0.9}


def test_a_line_of_standing_people_is_a_queue():
    people = [standing(x) for x in (0, 70, 140, 210)]
    groups, _ = assign_queue_by_distance(people)
    assert groups == 1 and all(p["in_queue"] for p in people)


def test_surely_seated_people_never_join_a_queue():
    people = [standing(x) for x in (0, 70, 140, 210)]
    people[1].update(seated=True, seat_score=0.99)
    assign_queue_by_distance(people)
    assert not people[1]["in_queue"]


def test_two_people_are_not_a_queue():
    people = [standing(0), standing(70)]
    assign_queue_by_distance(people)
    assert not any(p["in_queue"] for p in people)


@pytest.fixture
def fake_detect(monkeypatch):
    """Skip YOLO: detect() returns the given people, no pose, no tiles."""

    def install(people):
        monkeypatch.setattr(scene_v5, "detect", lambda *a, **k: (people, [], [], []))
        monkeypatch.setattr(scene_v5, "detect_pose", lambda *a, **k: [])
        monkeypatch.setattr(scene_v5, "_far_people", lambda *a, **k: [])

    return install


def kept_boxes(analysis):
    return [d["bbox"] for d in analysis["detections"]]


def test_big_confident_person_cut_by_the_bottom_edge_is_kept(fake_detect):
    student = box(988, 405, 1310, 792, 0.82)  # front-row student, 48% of a 800 px photo
    fake_detect([student])
    assert student["bbox"] in kept_boxes(scene_v5.analyze(np.zeros((800, 1575, 3), np.uint8)))


def test_small_or_weak_box_on_the_bottom_edge_is_dropped_as_a_hand(fake_detect):
    hand, arm = box(700, 700, 800, 800, 0.6), box(300, 480, 380, 800, 0.3)
    fake_detect([hand, arm])
    assert kept_boxes(scene_v5.analyze(np.zeros((800, 1575, 3), np.uint8))) == []


def test_pipeline_uses_the_v5_engine_only_when_asked(monkeypatch):
    import cv2

    ok, jpg = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))
    scene = {"headcount": 5, "queue_count": 2, "sitting": 3, "standing_other_count": 0}
    monkeypatch.setattr(scene_v5, "analyze_frame", lambda image, **k: scene)
    monkeypatch.setenv("FRAME_METRICS_MODE", "distance")
    monkeypatch.setenv("SCENE_ENGINE", "v5")
    out = pipeline.process_frame(jpg.tobytes(), "mess_main")
    assert (out["headcount"], out["queue_count"], out["sitting"]) == (5, 2, 3)
    assert out["seats_total"] is None and out["scene_method"] == "distance"


def test_unknown_scene_engine_is_rejected(monkeypatch):
    import cv2

    ok, jpg = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))
    monkeypatch.setenv("FRAME_METRICS_MODE", "distance")
    monkeypatch.setenv("SCENE_ENGINE", "bogus")
    with pytest.raises(ValueError, match="SCENE_ENGINE"):
        pipeline.process_frame(jpg.tobytes(), "mess_main")


def test_dining_rule_needs_most_people_to_look_seated_by_default():
    # 0.3 turned every counter-plus-tables photo into "everyone seated" (benchmark: 3 queued of 25).
    assert scene_v5.DINING_SEATED_MIN >= 0.7
