import numpy as np

from app.vision.depth_estimation import RelativeDepthEstimator


def test_depth_samples_center_of_bbox_and_assigns_relative_levels():
    depth = np.tile(np.linspace(0, 1, 100, dtype=np.float32), (40, 1))
    detections = [
        {"bbox": [2, 5, 18, 35], "proximity": {"level": "warning"}},
        {"bbox": [40, 5, 60, 35], "proximity": {"level": "critical"}},
        {"bbox": [82, 5, 98, 35], "proximity": {"level": "warning"}},
    ]

    RelativeDepthEstimator.attach(depth, detections, (100, 40))

    assert detections[0]["distance"]["level"] == "far"
    assert detections[1]["distance"]["level"] == "medium"
    assert detections[2]["distance"]["level"] == "near"
    assert detections[2]["distance"]["unit"] == "relative_depth"
    assert detections[2]["proximity"]["depth_level"] == "near"
    assert detections[2]["proximity"]["level"] == "warning"


def test_flat_depth_map_does_not_claim_a_proximity_bucket():
    detections = [{"bbox": [0, 0, 100, 40]}]
    RelativeDepthEstimator.attach(np.ones((20, 50), dtype=np.float32), detections, (100, 40))
    assert detections[0]["distance"]["level"] == "unknown"
