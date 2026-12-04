from unittest.mock import patch

from app.vision.obstacles import ObstaclePolicy


SIZE = {"width": 1000, "height": 600}


def detection(label="chair", box=(120, 405, 460, 560), track_id=1, **flags):
    return {"label": label, "label_vi": label, "bbox": box, "track_id": track_id,
            "confirmed": True, **flags}


def test_low_off_center_chair_can_warn():
    result = ObstaclePolicy().evaluate([detection()], SIZE)
    assert result["state"] == "critical"
    assert result["alert"]["label"] == "chair"


def test_far_and_predicted_objects_do_not_speak():
    policy = ObstaclePolicy()
    warning = policy.evaluate([detection(box=(300, 100, 700, 450))], SIZE)
    assert warning["state"] == "warning"
    assert warning["alert"] is None
    assert policy.evaluate([detection(predicted=True)], SIZE)["alert"] is None
    assert policy.evaluate([detection(label="banana")], SIZE)["alert"] is None


def test_limits_speech_across_track_label_and_short_dropout_changes():
    policy = ObstaclePolicy()
    with patch("app.vision.obstacles.monotonic") as now:
        now.return_value = 0
        assert policy.evaluate([detection(label="person")], SIZE)["alert"]
        now.return_value = 1
        assert policy.evaluate([], SIZE)["state"] == "uncertain"
        assert policy.evaluate([], SIZE)["alert"] is None
        now.return_value = 2
        assert policy.evaluate([detection(track_id=2)], SIZE)["alert"] is None
        for second in range(3, 30):
            now.return_value = second
            assert bool(policy.evaluate([detection(track_id=second)], SIZE)["alert"]) == (second == 4)
        now.return_value = 33
        assert policy.evaluate([], SIZE)["state"] == "clear"
        assert policy.evaluate([detection(track_id=100)], SIZE)["alert"]
