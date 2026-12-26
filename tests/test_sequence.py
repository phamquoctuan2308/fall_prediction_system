"""Kiểm tra cửa sổ dữ liệu và detector dùng mô hình chuỗi (với mạng giả)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from falldet.dataset import Video  # noqa: E402
from falldet.rules import Event, State  # noqa: E402
from falldet.metrics import score  # noqa: E402
from falldet.sequence import N_COMPACT, N_FEATURES, STEPS, SequenceDetector, build, compact, flip, make_window  # noqa: E402
from falldet.train import label  # noqa: E402
from test_rules import LIE, STAND, move, person, run  # noqa: E402


def samples(poses, fps=30, shift=0.0, scale=1.0):
    out = []
    for i, pose in enumerate(poses):
        p = person(*pose)
        k = p.kpts.copy()
        k[:, :2] = k[:, :2] * scale + shift
        out.append((i / fps, k, p.box * scale + shift))
    return out


class LowHip(torch.nn.Module):
    """Mạng giả: báo ngã khi hông thấp hơn đầu cửa sổ quá 0,25 thân người."""

    def forward(self, x):
        return (x[:, -1, 11 * 2 + 1] - 0.25) * 100


class Vanished(torch.nn.Module):
    """Mạng giả: báo ngã khi bước cuối cửa sổ không còn thấy người."""

    def forward(self, x):
        return (0.5 - x[:, -1, -1]) * 100


class SequenceTests(unittest.TestCase):
    def test_window_ignores_position_and_distance(self):
        poses = [STAND] * 40 + move(STAND, LIE, 0.7)
        t = (len(poses) - 1) / 30
        a, b = make_window(samples(poses), t), make_window(samples(poses, shift=80, scale=0.5), t)
        self.assertEqual(a.shape, (STEPS, N_FEATURES))
        np.testing.assert_allclose(a, b, atol=1e-4)

    def test_window_is_similar_across_frame_rates(self):
        def poses(fps):  # cùng một cú ngã từ giây 1,4 đến 2,1, quay ở hai tốc độ khác nhau
            done = [min(max((i / fps - 1.4) / 0.7, 0), 1) for i in range(2 * fps + 1)]
            return [tuple(np.add(STAND, np.subtract(LIE, STAND) * d)) for d in done]
        a = make_window(samples(poses(30), 30), 2.0)
        b = make_window(samples(poses(15), 15), 2.0)
        np.testing.assert_allclose(a, b, atol=1e-4)

    def test_too_little_data_gives_no_window(self):
        self.assertIsNone(make_window(samples([STAND] * 3), 0.1))

    def test_missing_frames_are_masked(self):
        s = samples([STAND] * 60)
        w = make_window([x for x in s if not 0.8 < x[0] < 1.4], s[-1][0])
        self.assertTrue(0 < (w[:, -1] == 0).sum() < STEPS)
        self.assertTrue((w[w[:, -1] == 0] == 0).all())

    def test_flip_twice_restores_window(self):
        x = torch.randn(4, STEPS, N_FEATURES)
        torch.testing.assert_close(flip(flip(x)), x)

    def test_compact_features_do_not_change_when_mirrored(self):
        poses = [STAND] * 40 + move(STAND, LIE, 0.7)
        x = torch.from_numpy(make_window(samples(poses), 2.0))[None]
        self.assertEqual(compact(x).shape, (1, STEPS, N_COMPACT))
        torch.testing.assert_close(compact(flip(x)), compact(x))

    def test_detector_reports_fall_even_if_person_vanishes(self):
        for tail in ([LIE] * 90, [LIE] * 3 + [None] * 90):
            states, _ = run([STAND] * 45 + move(STAND, LIE, 0.6) + tail, detector=SequenceDetector(LowHip()))
            self.assertEqual(states, [State.SUSPECT, State.FALLEN])

    def test_fall_first_suspected_after_person_vanished_is_confirmed(self):
        # Mất dấu giữa lúc ngã, mạng chỉ nhận ra cú ngã sau đó. Thời gian đứng trước khi
        # ngã không được tính là "đã đứng dậy", và track phải sống đủ lâu để xác nhận.
        for last_seen in ([], [LIE] * 3):
            poses = [STAND] * 45 + move(STAND, LIE, 0.6)[:9] + last_seen + [None] * 90
            states, det = run(poses, detector=SequenceDetector(Vanished(), need_lying=True))
            self.assertEqual(states, [State.SUSPECT, State.FALLEN])
            self.assertIs(det.alarm(), State.FALLEN)

    def test_detector_ignores_standing(self):
        self.assertEqual(run([STAND] * 120, detector=SequenceDetector(LowHip()))[0], [])

    def test_combined_detector_needs_lying_posture(self):
        crouch = (10, 0.2)  # hông hạ thấp nhưng thân vẫn thẳng
        poses = [STAND] * 45 + move(STAND, crouch, 0.6) + [crouch] * 60
        self.assertEqual(run(poses, detector=SequenceDetector(LowHip()))[0][0], State.SUSPECT)
        self.assertEqual(run(poses, detector=SequenceDetector(LowHip(), need_lying=True))[0], [])

    def test_saved_model_loads_back(self):
        model = build("gru").eval()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.pt"
            torch.save({"kind": "gru", "threshold": 0.7, "need_lying": True, "state": model.state_dict()}, path)
            det = SequenceDetector.load(path)
        x = torch.rand(2, STEPS, N_FEATURES)
        torch.testing.assert_close(det.model(x), model(x))
        self.assertEqual(det.threshold, 0.7)

    def test_labels_and_scoring(self):
        fall = Video("a", "g", [[]] * 300, 30.0, (4.0, 5.0))
        adl = Video("b", "g", [[]] * 300, 30.0, None)
        self.assertEqual([label(fall, t) for t in (3, 4.2, 5.2, 6.5, 8)], [0, -1, 1, -1, 0])
        s = score([(fall, [Event(2.0, 1, State.SUSPECT), Event(4.8, 1, State.SUSPECT)]), (adl, [])])
        self.assertEqual((s.tp, s.fn, s.fp, s.tn, s.alarms), (1, 0, 0, 1, 1))
        s = score([(fall, [Event(8.0, 1, State.SUSPECT)]), (adl, [Event(1.0, 1, State.SUSPECT)])])
        self.assertEqual((s.tp, s.fn, s.fp, s.tn, s.alarms), (0, 1, 1, 0, 2))


if __name__ == "__main__":
    unittest.main()
