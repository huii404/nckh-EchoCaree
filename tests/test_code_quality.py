"""Kiểm tra các bất biến chất lượng đơn giản, không cần tải model AI."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))


class TestCodeQuality(unittest.TestCase):
    def test_python_sources_parse(self):
        """Bắt lỗi cú pháp ở mã nguồn Python của dự án."""
        excluded = {".venv", "runs", "build", "dist", "__pycache__"}
        sources = [
            path
            for path in ROOT.rglob("*.py")
            if not any(part in excluded for part in path.relative_to(ROOT).parts)
        ]
        self.assertGreater(len(sources), 0)
        for path in sources:
            with self.subTest(path=path.relative_to(ROOT)):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_sensor_payload_rejects_invalid_and_accepts_valid(self):
        from lifestyle_tracker.step_counter import validate_sensor_payload

        clean, error = validate_sensor_payload({"ax": "not-a-number", "ay": 0, "az": 9.8})
        self.assertIsNone(clean)
        self.assertIsNotNone(error)

        clean, error = validate_sensor_payload({"ax": 0.1, "ay": 0.2, "az": 9.8})
        self.assertIsNone(error)
        self.assertIsNotNone(clean)

    def test_vision_engine_empty_frame_has_no_detections(self):
        import numpy as np
        from context_brain.unified_vision_engine import UnifiedVisionEngine

        engine = UnifiedVisionEngine(load_models=False)
        result = engine.process_frame_auto(np.full((96, 128, 3), 240, dtype=np.uint8))
        self.assertEqual(result.get("boxes"), [])
        self.assertFalse(result.get("danger_proximity"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
