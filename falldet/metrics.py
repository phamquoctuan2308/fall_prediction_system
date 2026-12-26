"""Chấm điểm theo sự kiện, dùng chung cho bộ luật và mô hình chuỗi."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from .dataset import Video
from .rules import Event, FallDetector, State

GRACE = 2.0  # báo trễ tối đa từng này giây sau khi chạm sàn vẫn tính là đúng


def detect(video: Video, detector: FallDetector) -> list[Event]:
    return [e for i, persons in enumerate(video.frames) for e in detector.update(persons, i / video.fps)]


@dataclass
class Score:
    tp: int = 0  # ca té bắt được
    fn: int = 0
    fp: int = 0  # video sinh hoạt có báo động
    tn: int = 0
    extra: int = 0  # báo động sai trong video có té (trước khi ngã hoặc quá trễ)
    alarms: int = 0  # tổng số báo động sai
    hours: float = 0.0
    delays: list[float] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    false: list[str] = field(default_factory=list)

    @property
    def recall(self):
        return self.tp / max(self.tp + self.fn, 1)

    @property
    def specificity(self):
        return self.tn / max(self.tn + self.fp, 1)

    @property
    def precision(self):
        return self.tp / max(self.tp + self.fp, 1)

    @property
    def f1(self):
        return 2 * self.tp / max(2 * self.tp + self.fp + self.fn, 1)

    @property
    def delay(self):
        return float(np.median(self.delays)) if self.delays else float("nan")

    def row(self) -> dict:
        return dict(tp=self.tp, fn=self.fn, fp=self.fp, tn=self.tn, extra=self.extra, alarms=self.alarms,
                    recall=self.recall, specificity=self.specificity, precision=self.precision, f1=self.f1,
                    alarms_per_hour=self.alarms / max(self.hours, 1e-9), delay=self.delay)


def score(results: Iterable[tuple[Video, list[Event]]], level: State = State.SUSPECT) -> Score:
    """Một video té đúng khi có báo động trong [bắt đầu ngã, chạm sàn + GRACE]."""
    s = Score()
    grace = GRACE + (2.5 if level is State.FALLEN else 0)  # mức FALLEN luôn trễ thêm 2 giây xác nhận
    for v, events in results:
        times = [e.time for e in events if e.state is level]
        s.hours += v.duration / 3600
        if v.fall:
            hits = [t for t in times if v.fall[0] <= t <= v.fall[1] + grace]
            s.extra += len(times) > len(hits)
            s.alarms += len(times) - len(hits)
            if hits:
                s.tp += 1
                s.delays.append(hits[0] - v.fall[0])
            else:
                s.fn += 1
                s.missed.append(v.name)
        else:
            s.alarms += len(times)
            s.fp += bool(times)
            s.tn += not times
            if times:
                s.false.append(v.name)
    return s


def evaluate(videos: list[Video], make: Callable[[], FallDetector], level: State = State.SUSPECT) -> Score:
    return score(((v, detect(v, make())) for v in videos), level)
