from __future__ import annotations

from pathlib import Path

import requests
from streamlit.testing.v1 import AppTest

from dashboard.messes import get_all_facilities

APP = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def run_app(monkeypatch, base_url: str, get):
    monkeypatch.setenv("READ_API_BASE_URL", base_url)
    monkeypatch.setenv("DASHBOARD_DEFAULT_MODE", "Live cameras")
    monkeypatch.setenv("DASHBOARD_SNAPSHOT_ONLY", "false")
    monkeypatch.delenv("DASHBOARD_DEMO_DATA", raising=False)
    monkeypatch.setattr(requests, "get", get)
    app = AppTest.from_file(APP).run(timeout=20)
    return app.segmented_control(key="dashboard_mode").set_value("Live cameras").run(timeout=20)


def metric_pairs(app) -> list[tuple[str, str]]:
    return [(m.label, m.value) for m in app.metric]


def test_upload_mode_does_not_require_api(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Photo upload must not request live camera status")

    monkeypatch.setattr(requests, "get", fail)
    monkeypatch.setenv("DASHBOARD_DEFAULT_MODE", "Upload image")
    monkeypatch.setenv("DASHBOARD_SNAPSHOT_ONLY", "false")
    app = AppTest.from_file(APP).run(timeout=20)
    assert not app.exception
    assert len(app.get("file_uploader")) == 1
    assert any(s.label == "Or choose a local test image" for s in app.selectbox)
    assert next(b for b in app.button if b.label == "Analyze image").disabled
    assert not app.error


def test_dashboard_renders_offline_camera_without_invented_counts(monkeypatch):
    requested = []

    def get(url, timeout):
        requested.append(url)
        if url.endswith("/status"):
            return Response(
                {
                    "cameras": {
                        "mess_main": {"camera_id": "mess_main", "online": False, "metrics": None}
                    }
                }
            )
        return Response({"points": []})

    app = run_app(monkeypatch, "http://offline-api", get)
    assert not app.exception
    assert requested[0] == "http://offline-api/status"
    assert "MQM" in app.title[0].value
    assert "Tulsi Mess" in app.subheader[0].value
    assert not app.metric
    assert "Camera offline" in app.error[0].value


def test_dashboard_renders_metrics_and_history_chart(monkeypatch):
    metrics = {
        "camera_id": "mess_main",
        "timestamp": "2026-08-27T12:00:00Z",
        "headcount": 12,
        "queue_count": 3,
        "seats_total": 64,
        "seats_occupied": 8,
        "seat_occupancy_pct": 12.5,
        "crowd_level": "amber",
        "zone_counts": {},
        "detections_raw": 12,
        "detections_counted": 12,
    }

    def get(url, timeout):
        if url == "http://online-api/status":
            return Response(
                {
                    "cameras": {
                        "mess_main": {"camera_id": "mess_main", "online": True, "metrics": metrics}
                    }
                }
            )
        assert url == "http://online-api/history/mess_main?minutes=60"
        return Response({"points": [metrics]})

    app = run_app(monkeypatch, "http://online-api", get)
    assert not app.exception
    assert metric_pairs(app) == [
        ("Est. wait time", "4 min"),
        ("Queue count", "3 people"),
        ("Total in venue", "12 people"),
        ("Seat occupancy", "12%"),
    ]
    assert len(app.get("plotly_chart")) == 1
    assert any("Moderate Crowd" in element.value for element in app.markdown)
    assert not any("Simulated" in element.value for element in app.markdown)


def test_dashboard_surfaces_read_api_failure(monkeypatch):
    def get(*_args, **_kwargs):
        raise requests.ConnectionError("offline")

    app = run_app(monkeypatch, "http://broken-api", get)
    assert not app.exception
    assert any("Read API request failed" in e.value for e in app.error)
    assert not app.metric


def test_hosted_default_view_shows_snapshot_counts_without_occupancy(monkeypatch):
    monkeypatch.setenv("DASHBOARD_DEFAULT_MODE", "Live cameras")
    monkeypatch.setenv("READ_API_BASE_URL", "http://snapshot-api")
    monkeypatch.setenv("DASHBOARD_SNAPSHOT_ONLY", "true")
    monkeypatch.delenv("DASHBOARD_DEMO_DATA", raising=False)
    metrics = {
        "camera_id": "mess_main",
        "timestamp": "2026-10-22T12:00:00Z",
        "scene_method": "distance",
        "headcount": 39,
        "queue_count": 25,
        "sitting": 13,
        "standing_other_count": 1,
        "seats_total": None,
        "seats_occupied": None,
        "seat_occupancy_pct": None,
    }

    def get(url, timeout):
        if url.endswith("/status"):
            return Response({"cameras": {"mess_main": {"online": True, "metrics": metrics}}})
        return Response({"points": []})

    monkeypatch.setattr(requests, "get", get)
    app = AppTest.from_file(APP).run(timeout=20)
    assert not app.exception
    assert metric_pairs(app) == [
        ("Est. wait time", "30 min"),
        ("Queue count", "25 people"),
        ("Total in venue", "39 people"),
        ("Sitting", "13 people"),
    ]
    # Snapshot readings carry no calibrated crowd level, so none is claimed.
    assert any("not calibrated" in element.value for element in app.markdown)
    assert not any("Low Crowd" in element.value for element in app.markdown)


def test_render_dashboard_uses_private_api_host(monkeypatch):
    from dashboard.app import api_base_url

    monkeypatch.delenv("READ_API_BASE_URL", raising=False)
    monkeypatch.setenv("READ_API_HOST", "api.internal")
    monkeypatch.setenv("READ_API_PORT", "10000")
    assert api_base_url() == "http://api.internal:10000"


def test_photo_results_show_distance_queue_and_color_legend(monkeypatch):
    from io import BytesIO

    from PIL import Image

    monkeypatch.setenv("DASHBOARD_DEFAULT_MODE", "Upload image")
    monkeypatch.setenv("DASHBOARD_SNAPSHOT_ONLY", "false")
    output = BytesIO()
    Image.new("RGB", (100, 80)).save(output, format="PNG")
    app = AppTest.from_file(APP).run(timeout=20)
    app.session_state["photo_selection"] = (None, None, 0)
    app.session_state["photo_result"] = {
        "name": "test.png",
        "headcount": 6,
        "queue_count": 4,
        "sitting": 1,
        "standing_other_count": 1,
        "scene": {"method": "distance"},
        "posture_error": None,
        "width": 100,
        "height": 80,
        "metrics": None,
        "image": output.getvalue(),
    }
    app.run(timeout=20)
    assert not app.exception
    assert metric_pairs(app) == [
        ("People detected", "6"),
        ("Queue estimate", "4"),
        ("Sitting estimate", "1"),
        ("Other standing", "1"),
    ]
    assert any("Blue Q" in caption.value for caption in app.caption)


def comparison_app(monkeypatch, demo_data: bool):
    monkeypatch.setenv("DASHBOARD_SNAPSHOT_ONLY", "true")
    monkeypatch.setenv("DASHBOARD_DEFAULT_MODE", "All messes comparison")
    monkeypatch.setenv("READ_API_BASE_URL", "http://comparison-api")
    monkeypatch.setenv("DASHBOARD_DEMO_DATA", "true" if demo_data else "false")
    monkeypatch.setattr(
        requests,
        "get",
        lambda *a, **kw: Response(
            {
                "cameras": {
                    "mess_main": {
                        "online": False,
                        "metrics": {"headcount": 999, "queue_count": 500},
                    }
                }
            }
        ),
    )
    return AppTest.from_file(APP).run(timeout=20)


def test_hosted_comparison_marks_offline_and_ignores_stale_counts(monkeypatch):
    app = comparison_app(monkeypatch, demo_data=False)
    assert not app.exception
    assert not app.metric
    assert len(app.warning) == len(get_all_facilities())
    assert any("No cameras are reporting" in i.value for i in app.info)
    assert list(app.segmented_control(key="dashboard_mode").options) == [
        "Live cameras",
        "All messes comparison",
    ]
    next(b for b in app.button if b.key == "select_btn_pine").click().run()
    assert not app.exception
    assert app.segmented_control(key="dashboard_mode").value == "Live cameras"
    assert app.segmented_control(key="selected_dining_hall").value == "pine"
    assert "Camera offline" in app.error[0].value


def test_demo_data_is_opt_in_and_labelled_simulated(monkeypatch):
    app = comparison_app(monkeypatch, demo_data=True)
    assert not app.exception
    assert app.metric
    assert not app.warning
    assert any("Simulated" in element.value for element in app.markdown)


def test_demo_profile_selects_assigned_mess(monkeypatch):
    monkeypatch.setenv("DASHBOARD_SNAPSHOT_ONLY", "true")
    monkeypatch.setenv("DASHBOARD_DEFAULT_MODE", "Live cameras")
    monkeypatch.setenv("READ_API_BASE_URL", "http://demo-profile-api")
    monkeypatch.setattr(requests, "get", lambda *a, **kw: Response({"cameras": {}}))
    app = AppTest.from_file(APP).run(timeout=20)
    next(b for b in app.button if b.key == "demo_btn_B25201").click().run()
    assert not app.exception
    assert app.segmented_control(key="selected_dining_hall").value == "pine"
    assert "Pine Mess" in app.subheader[0].value


def test_demo_account_rejects_wrong_pin(monkeypatch):
    from dashboard.student_auth import login_with_email

    state: dict = {}
    monkeypatch.setattr("dashboard.student_auth.st.session_state", state)
    ok, _ = login_with_email("b25201@students.iitmandi.ac.in", "9999")
    assert not ok
    assert state["student_profile"] is None
    assert not state["is_authenticated"]
