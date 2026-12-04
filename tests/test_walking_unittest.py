import unittest

import numpy as np

from app.vision.walking import WalkingGuidance


class WalkingGuidanceTests(unittest.TestCase):
    def test_small_changes_accumulate_against_fixed_anchor(self):
        guidance = WalkingGuidance()
        frame = np.random.default_rng(5).integers(20, 210, (64, 96, 3), dtype=np.uint8)
        self.assertEqual([guidance.observe(frame + offset) for offset in (0, 2, 4, 6, 8)],
                         [False, False, True, True, False])
        self.assertEqual(guidance.hits, 0)

    def test_side_objects_cannot_mask_flat_center(self):
        depth = np.full((40, 60), 3, dtype=np.float32)
        depth[:, :20] = depth[:, 40:] = 10
        self.assertEqual(WalkingGuidance._decision(depth, "clear"), "checking")

    def test_visible_floor_requires_three_depth_samples(self):
        depth = np.broadcast_to(np.linspace(0, 1, 40, dtype=np.float32)[:, None], (40, 60)).copy()
        depth[:, :20] = depth[:, 40:] = 2
        guidance = WalkingGuidance()
        self.assertEqual([guidance.confirm(depth, "clear") for _ in range(3)],
                         ["checking", "checking", "continue"])
        self.assertEqual(guidance.confirm(None, "critical"), "checking")
