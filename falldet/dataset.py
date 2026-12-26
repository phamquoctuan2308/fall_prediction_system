"""Đọc điểm khớp đã trích cùng nhãn té ngã của UR Fall và Le2i."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .pose import ROOT, Person

# Ba video này có người té nhưng file nhãn thiếu mốc thời gian, nên không dùng
UNLABELED = {"coffee1-26", "coffee2-50", "coffee2-52"}

KEYPOINTS, URFALL, LE2I = (ROOT / "data" / d for d in ("keypoints", "urfall", "le2i"))


@dataclass
class Video:
    name: str
    group: str  # "urfall" hoặc tên phòng Le2i; dùng để chia train/test
    frames: list[list[Person]]
    fps: float
    fall: tuple[float, float] | None  # giây bắt đầu và kết thúc cú ngã

    @property
    def duration(self) -> float:
        return len(self.frames) / self.fps


def _urfall_falls() -> dict[str, tuple[int, int]]:
    """Khung bắt đầu ngã (nhãn 0 đầu tiên) và chạm sàn (nhãn 1 đầu tiên), đếm từ 0."""
    start, end = {}, {}
    with open(URFALL / "urfall-cam0-falls.csv", newline="") as f:
        for name, frame, label, *_ in csv.reader(f):
            if label == "0":
                start.setdefault(name, int(frame) - 1)
            elif label == "1":
                end.setdefault(name, int(frame) - 1)
    return {n: (start[n], end[n]) for n in start}


def _le2i_fall(name: str) -> tuple[int, int] | None:
    """Hai dòng đầu là khung bắt đầu/kết thúc ngã; video không té ghi 0."""
    lines = (LE2I / f"{name}.txt").read_text().split()
    if "," in lines[0] or "," in lines[1]:
        raise ValueError(f"{name}: file nhãn thiếu mốc bắt đầu/kết thúc ngã")
    a, b = int(lines[0]), int(lines[1])
    return (a - 1, b - 1) if 0 < a < b else None


def load_all() -> list[Video]:
    paths = sorted(KEYPOINTS.glob("*.npz"))
    if not paths:
        raise SystemExit("Chưa có điểm khớp. Chạy scripts/extract_keypoints.py trước.")
    ur, videos = _urfall_falls(), []
    for path in paths:
        name = path.stem
        if name in UNLABELED:
            continue
        d = np.load(path)
        prefix = name.split("-")[0]
        is_ur = prefix in ("fall", "adl")
        frames: list[list[Person]] = [[] for _ in range(int(d["n_frames"]))]
        for f, i, b, c, k in zip(d["frame"], d["id"], d["box"], d["conf"], d["kpts"]):
            frames[f].append(Person(int(i), b, float(c), k))
        fps = float(d["fps"])
        fall = ur.get(name) if is_ur else _le2i_fall(name)
        videos.append(Video(name, "urfall" if is_ur else prefix, frames, fps,
                            tuple(x / fps for x in fall) if fall else None))
    return videos
