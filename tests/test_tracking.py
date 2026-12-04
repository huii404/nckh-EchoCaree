from app.vision.navigation import choose_guidance, horizontal_region
from app.vision.tracking import GreedyTracker


def test_search_ignores_polite_words_and_diacritics():
    detection = {"label":"chair", "label_vi":"ghế", "bbox":[10,0,40,50], "region":"right",
                 "track_id":1, "confidence":0.9, "confirmed":True}
    assert choose_guidance([detection], "Tìm giúp tôi cái ghế")["state"] == "found"
    assert choose_guidance([detection], "ghe")["state"] == "found"


def test_tracker_confirms_same_object_across_nearby_frames():
    tracker = GreedyTracker(confirm_hits=2)
    first = tracker.update([{"label":"chair","bbox":[10,10,30,40],"confidence":0.8}])[0]
    second = tracker.update([{"label":"chair","bbox":[11,10,31,40],"confidence":0.9}])[0]
    assert first["track_id"] == second["track_id"]
    assert first["confirmed"] is False and second["confirmed"] is True


def test_tracker_reacquisition_requires_new_consecutive_confirmation():
    tracker = GreedyTracker(confirm_hits=2)
    first = tracker.update([{"label":"chair", "bbox":[10,10,30,30], "confidence":0.8}])[0]
    tracker.update([])
    returned = tracker.update([{"label":"chair", "bbox":[10,10,30,30], "confidence":0.8}])[0]
    assert returned["track_id"] == first["track_id"]
    assert returned["confirmed"] is False
    next_frame = tracker.update([{"label":"chair", "bbox":[11,10,31,30], "confidence":0.8}])[0]
    assert next_frame["confirmed"] is True


def test_different_class_does_not_reuse_track():
    tracker = GreedyTracker(confirm_hits=1)
    person = tracker.update([{"label":"person","bbox":[0,0,50,80],"confidence":0.9}])[0]
    chair = tracker.update([{"label":"chair","bbox":[0,0,50,80],"confidence":0.9}])[0]
    assert person["track_id"] != chair["track_id"]


def test_direction_uses_frame_horizontal_zone():
    assert horizontal_region(10,100)=="left"
    assert horizontal_region(50,100)=="center"
    assert horizontal_region(90,100)=="right"


def test_tracker_smooths_box_while_preserving_raw_detection():
    tracker = GreedyTracker(confirm_hits=1, ema_alpha=0.5)
    tracker.update([{"label":"chair", "bbox":[10,10,30,30], "confidence":0.8}])
    result = tracker.update([{"label":"chair", "bbox":[14,10,34,30], "confidence":0.8}])[0]
    assert result["bbox_raw"] == [14.0, 10.0, 34.0, 30.0]
    assert result["bbox"] == [12.0, 10.0, 32.0, 30.0]


def test_tracker_does_not_emit_boxes_during_occlusion():
    tracker = GreedyTracker(confirm_hits=1)
    tracker.update([{"label":"person", "bbox":[10,10,30,40], "confidence":0.9}])
    tracker.update([{"label":"person", "bbox":[14,10,34,40], "confidence":0.9}])
    assert tracker.update([]) == []


def test_tracker_reacquires_object_after_short_occlusion():
    tracker = GreedyTracker(confirm_hits=1)
    first = tracker.update([{"label":"person", "bbox":[10,10,30,40], "confidence":0.9}])[0]
    tracker.update([{"label":"person", "bbox":[14,10,34,40], "confidence":0.9}])
    tracker.update([])
    returned = tracker.update([{"label":"person", "bbox":[20,10,40,40], "confidence":0.9}])[0]
    assert returned["track_id"] == first["track_id"]
