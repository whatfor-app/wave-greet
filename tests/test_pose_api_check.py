"""pose_api_check: regression test for the 2026-12-22 live crash where
mediapipe>=0.10.30 (no mp.solutions) was pulled by a range pin."""
import sys
import types
import unittest
from unittest import mock

from watcher.frames import pose_api_check


def fake_mediapipe(with_solutions: bool):
    mp = types.ModuleType("mediapipe")
    mp.__version__ = "0.10.21" if with_solutions else "0.10.35"
    if with_solutions:
        mp.solutions = types.SimpleNamespace(
            pose=types.SimpleNamespace(Pose=object))
    return mp


class PoseApiCheckTest(unittest.TestCase):
    def test_ok_when_solutions_present(self):
        with mock.patch.dict(sys.modules,
                             {"mediapipe": fake_mediapipe(True)}):
            self.assertEqual(pose_api_check(), "0.10.21")

    def test_raises_when_solutions_removed(self):
        with mock.patch.dict(sys.modules,
                             {"mediapipe": fake_mediapipe(False)}):
            with self.assertRaises(RuntimeError):
                pose_api_check()


if __name__ == "__main__":
    unittest.main()
