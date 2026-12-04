import unittest
from app.state import AppState


class SearchCancellationTests(unittest.TestCase):
    def test_old_completion_does_not_cancel_new_search(self):
        state = AppState()
        current = state.begin_search("người")
        self.assertFalse(state.cancel_search("old-search")["cancelled"])
        self.assertEqual(state.snapshot(model="ready")["search"]["search_id"], current["search_id"])
        self.assertTrue(state.cancel_search(current["search_id"])["cancelled"])
        self.assertIsNone(state.snapshot(model="ready")["search"])


if __name__ == "__main__":
    unittest.main()
