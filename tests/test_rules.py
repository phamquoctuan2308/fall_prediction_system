"""Kiểm tra bộ luật bằng khung xương giả lập, không cần GPU hay video."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from falldet.alerts import AlertFilter  # noqa: E402
from falldet.pose import Person  # noqa: E402
from falldet.rules import Event, FallDetector, State  # noqa: E402

FPS, BODY, FLOOR = 30, 200.0, 400.0


def person(tilt: float, hip_height: float = 0.5, pid: int = 1) -> Person:
    """Người nghiêng `tilt` độ, hông cao `hip_height` lần chiều dài cơ thể."""
    a = np.radians(tilt)
    hip = np.array([300.0, FLOOR - hip_height * BODY])
    shoulder = hip + 0.3 * BODY * np.array([np.sin(a), -np.cos(a)])
    head = hip + 0.5 * BODY * np.array([np.sin(a), -np.cos(a)])
    feet = np.array([hip[0] - 0.5 * BODY * np.sin(a), FLOOR])
    kpts = np.zeros((17, 3), np.float32)
    kpts[[5, 6]] = [*shoulder, 0.9]
    kpts[[11, 12]] = [*hip, 0.9]
    pts = np.array([hip, shoulder, head, feet])
    box = np.concatenate([pts.min(0) - 15, pts.max(0) + 15])
    return Person(pid, box, 0.9, kpts)


def shift(p: Person, dx: float) -> Person:
    """Cùng tư thế nhưng ở vị trí khác."""
    kpts, box = p.kpts.copy(), p.box.copy()
    kpts[kpts[:, 2] > 0, 0] += dx
    box[[0, 2]] += dx
    return Person(p.id, box, p.conf, kpts)


def move(start, end, seconds):
    """Chuyển đều từ (nghiêng, độ cao hông) này sang tư thế khác."""
    n = max(int(seconds * FPS), 1)
    return [tuple(np.add(start, np.subtract(end, start) * i / n)) for i in range(1, n + 1)]


STAND, LIE, SIT = (0, 0.5), (90, 0.08), (5, 0.27)


def run(poses, ids=None, detector=None):
    det = detector or FallDetector()
    events = []
    for i, pose in enumerate(poses):
        if pose is None:
            events += det.update([], i / FPS)
        else:
            events += det.update([person(*pose, pid=ids[i] if ids else 1)], i / FPS)
    return [e.state for e in events], det


class RuleTests(unittest.TestCase):
    def test_fall_is_suspected_then_confirmed(self):
        states, _ = run([STAND] * 30 + move(STAND, LIE, 0.6) + [LIE] * 90)
        self.assertEqual(states, [State.SUSPECT, State.FALLEN])

    def test_slow_lying_down_is_ignored(self):
        self.assertEqual(run([STAND] * 30 + move(STAND, LIE, 4) + [LIE] * 90)[0], [])

    def test_quick_sitting_is_ignored(self):
        self.assertEqual(run([STAND] * 30 + move(STAND, SIT, 0.5) + [SIT] * 90)[0], [])

    def test_bending_over_is_ignored(self):
        bent = (80, 0.48)
        poses = [STAND] * 30 + move(STAND, bent, 0.7) + [bent] * 30 + move(bent, STAND, 0.7)
        self.assertEqual(run(poses)[0], [])

    def test_getting_up_quickly_is_not_confirmed(self):
        poses = [STAND] * 30 + move(STAND, LIE, 0.6) + [LIE] * 15 + move(LIE, STAND, 0.5) + [STAND] * 90
        states, det = run(poses)
        self.assertEqual(states, [State.SUSPECT])
        self.assertEqual(det.state(1), State.NORMAL)

    def test_id_switch_and_missing_frames_during_fall(self):
        poses = [STAND] * 30 + move(STAND, LIE, 0.6) + [LIE] * 90
        ids = [1] * 40 + [7] * (len(poses) - 40)
        poses[38:44] = [None] * 6
        self.assertEqual(run(poses, ids)[0], [State.SUSPECT, State.FALLEN])

    def test_person_lost_after_fall_is_still_confirmed(self):
        states, det = run([STAND] * 30 + move(STAND, LIE, 0.6) + [LIE] * 5 + [None] * 90)
        self.assertEqual(states, [State.SUSPECT, State.FALLEN])
        self.assertIs(det.alarm(), State.FALLEN)

    def test_person_lost_while_still_falling_is_confirmed(self):
        # Mất dấu ngay sau khi nghi té, trước khi thấy rõ tư thế nằm
        det = FallDetector()
        states, _ = run([STAND] * 30 + move(STAND, LIE, 0.6), detector=det)
        self.assertEqual(states, [State.SUSPECT])
        more = [e.state for i in range(48, 140) for e in det.update([], i / FPS)]
        self.assertEqual(more, [State.FALLEN])

    def test_person_who_stood_up_then_left_is_not_confirmed(self):
        poses = [STAND] * 30 + move(STAND, LIE, 0.6) + [LIE] * 6 + move(LIE, STAND, 0.3) + [STAND] * 24 + [None] * 90
        self.assertEqual(run(poses)[0], [State.SUSPECT])

    def test_another_person_standing_nearby_does_not_cancel_alarm(self):
        # Người ngã bị mất dấu, người khác (số mới) đứng gần đó trước và sau khi xác nhận
        helper = shift(person(*STAND, pid=2), 0.75 * BODY)
        for lying_frames in (10, 75):
            det, events = FallDetector(), []
            frames = [[person(*p)] for p in [STAND] * 30 + move(STAND, LIE, 0.6) + [LIE] * lying_frames]
            for i, persons in enumerate(frames + [[]] * 15 + [[helper]] * 75):
                events += det.update(persons, i / FPS)
            self.assertEqual([e.state for e in events], [State.SUSPECT, State.FALLEN])
            self.assertIs(det.alarm(), State.FALLEN)

    def test_standing_person_leaving_view_is_ignored(self):
        self.assertEqual(run([STAND] * 30 + [None] * 120)[0], [])

    def test_second_fall_is_reported_again(self):
        fall = move(STAND, LIE, 0.6) + [LIE] * 90
        poses = [STAND] * 30 + fall + move(LIE, STAND, 2) + [STAND] * 60 + fall
        self.assertEqual(run(poses)[0], [State.SUSPECT, State.FALLEN] * 2)


class AlertTests(unittest.TestCase):
    def test_same_fall_is_reported_once(self):
        s, f = State.SUSPECT, State.FALLEN
        alerts = AlertFilter()
        raw = [(6.2, 1, s), (6.5, 4, s), (8.2, 1, f), (8.5, 6, f), (9.0, 6, s), (20.0, 6, s), (22.0, 6, f)]
        kept = [e for r in raw for e in alerts([Event(*r)])]
        self.assertEqual([(e.time, e.state) for e in kept], [(6.2, s), (8.2, f), (20.0, s), (22.0, f)])


if __name__ == "__main__":
    unittest.main()
