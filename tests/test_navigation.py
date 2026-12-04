import asyncio
from app.events import EventHub
from app.state import AppState
from app.vision.navigation import choose_guidance, horizontal_region
from app.vision.tracking import GreedyTracker

FRAME_TIME = "2026-01-01T00:00:00+00:00"


def test_horizontal_regions_have_defined_boundaries():
    assert horizontal_region(10, 100) == "left"
    assert horizontal_region(50, 100) == "center"
    assert horizontal_region(90, 100) == "right"
    assert horizontal_region(10, 0) == "unknown"


def test_search_missing_target_is_explicit():
    assert choose_guidance([], "ghế")["state"] == "not_found"


def test_search_waits_for_second_detection_before_guidance():
    tracker = GreedyTracker(confirm_hits=2)
    first = tracker.update([{"label":"chair","bbox":[40,0,60,30],"confidence":0.9}])
    assert not first[0]["confirmed"]
    assert choose_guidance([{**first[0],"label_vi":"ghế","region":"center"}],"ghế")["state"] == "confirming"
    second = tracker.update([{"label":"chair","bbox":[41,0,61,30],"confidence":0.92}])
    assert second[0]["track_id"] == first[0]["track_id"]
    assert second[0]["confirmed"]
    result = choose_guidance([{**second[0],"label_vi":"ghế","region":"center"}],"ghế")
    assert result["direction"] == "stop_and_check"


def test_tracker_assigns_new_id_after_large_displacement():
    tracker = GreedyTracker(confirm_hits=1)
    first = tracker.update([{"label":"person","bbox":[0,0,20,20],"confidence":0.8}])[0]
    second = tracker.update([{"label":"person","bbox":[90,90,100,100],"confidence":0.8}])[0]
    assert first["track_id"] != second["track_id"]


def test_sse_event_history_supports_resume_cursor():
    async def exercise():
        hub = EventHub(history_size=3)
        for n in range(1, 5): await hub.publish("frame", {"n": n})
        return hub.read_after(2)
    assert [e["id"] for e in asyncio.run(exercise())] == [3, 4]


def test_active_search_guidance_updates_with_frames():
    state = AppState()
    state.begin_search("ghế")
    result = state.set_latest_frame({"timestamp": FRAME_TIME, "detections":[{"label":"chair","label_vi":"ghế","bbox":[40,0,60,20],
        "region":"center","track_id":1,"confidence":0.9,"confirmed":True}]})
    assert result["search"]["guidance"]["direction"] == "stop_and_check"


def test_search_drops_direction_after_target_is_lost():
    state = AppState()
    state.begin_search("ghế")
    seen = state.set_latest_frame({"timestamp": FRAME_TIME, "detections":[{"label":"chair","label_vi":"ghế","bbox":[40,0,60,20],
        "region":"right","track_id":7,"confidence":0.9,"confirmed":True}]})
    assert seen["search"]["guidance"]["direction"] == "look_right"
    result = state.set_latest_frame({"timestamp": FRAME_TIME, "detections":[]})
    guidance = result["search"]["guidance"]
    assert guidance["state"] == "not_found"
    assert "track_id" not in guidance
    assert "direction" not in guidance
