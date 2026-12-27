"""Kiểm tra cách chia dữ liệu: nơi quay dùng để kiểm tra không được lọt vào phần huấn luyện."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from experiments import make_folds  # noqa: E402
from falldet.dataset import Video  # noqa: E402


def videos():
    groups = ("home1", "home2", "coffee1", "coffee2", "urfall", "cauca")
    return [Video(f"{g}-{i}", g, [[]] * 30, 30.0, (0.2, 0.5) if i % 2 else None) for g in groups for i in range(10)]


class SplitTests(unittest.TestCase):
    def test_same_place_never_appears_on_both_sides(self):
        folds = make_folds(videos(), "room")
        self.assertEqual(len(folds), 4)  # nhà, phòng cà phê, UR Fall, CAUCAFall
        for rest, test in folds:
            self.assertFalse({v.place for v in rest} & {v.place for v in test})

    def test_every_video_is_tested_exactly_once(self):
        for split in ("room", "video"):
            folds = make_folds(videos(), split)
            self.assertEqual(sorted(v.name for _, test in folds for v in test), sorted(v.name for v in videos()))
            for rest, test in folds:
                self.assertEqual(len(rest) + len(test), len(videos()))
                self.assertFalse({v.name for v in rest} & {v.name for v in test})


if __name__ == "__main__":
    unittest.main()
