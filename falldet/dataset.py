"""Đọc điểm khớp đã trích cùng nhãn té ngã.

load_all() đọc UR Fall, Le2i và CAUCAFall, dùng để huấn luyện và kiểm tra chéo. GMDCSA-24
chỉ dùng để kiểm tra lần cuối nên nằm ở thư mục riêng và phải gọi load_external().
"""

import csv
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .pose import ROOT, Person

# Ba video này có người té nhưng file nhãn thiếu mốc thời gian, nên không dùng
UNLABELED = {"coffee1-26", "coffee2-50", "coffee2-52"}

# Le2i chia mỗi nơi quay thành hai thư mục "phòng", nhưng thật ra là cùng một phòng, cùng
# vị trí camera. Khi chia theo phòng phải giữ chúng chung một bên, nếu không mô hình đã
# thấy trước căn phòng dùng để kiểm tra.
PLACES = {"home1": "home", "home2": "home", "coffee1": "coffee", "coffee2": "coffee"}

KEYPOINTS, URFALL, LE2I, CAUCA, GMDCSA = (
    ROOT / "data" / d for d in ("keypoints", "urfall", "le2i", "caucafall", "gmdcsa24")
)
EXTERNAL = KEYPOINTS / "gmdcsa24"


@dataclass
class Video:
    name: str
    group: str  # "urfall", "cauca", "gmdcsa24" hoặc thư mục của Le2i ("home1", "coffee2"...)
    frames: list[list[Person]]
    fps: float
    fall: tuple[float, float] | None  # giây bắt đầu và kết thúc cú ngã

    @property
    def duration(self) -> float:
        return len(self.frames) / self.fps

    @property
    def place(self) -> str:
        """Nơi quay, dùng để chia train/test theo phòng."""
        return PLACES.get(self.group, self.group)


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


def _omnifall(path: Path) -> dict[str, tuple[float, float] | None]:
    """Nhãn OmniFall: đường dẫn video -> giây bắt đầu và kết thúc ngã, None nếu không té."""
    falls = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            falls.setdefault(r["path"], None)
            if r["label"] == "1":
                falls[r["path"]] = float(r["start"]), float(r["end"])
    return falls


def _read(path: Path) -> tuple[list[list[Person]], float]:
    d = np.load(path)
    frames: list[list[Person]] = [[] for _ in range(int(d["n_frames"]))]
    for f, i, b, c, k in zip(d["frame"], d["id"], d["box"], d["conf"], d["kpts"]):
        frames[f].append(Person(int(i), b, float(c), k))
    return frames, float(d["fps"])


def load_all(skip: Collection[str] = ()) -> list[Video]:
    """Mọi video để huấn luyện và kiểm tra chéo, trừ các nhóm trong skip."""
    paths = [p for p in sorted(KEYPOINTS.glob("*.npz")) if p.stem not in UNLABELED]
    if not paths:
        raise SystemExit("Chưa có điểm khớp. Chạy scripts/extract_keypoints.py trước.")
    ur, videos = _urfall_falls(), []
    labels = CAUCA / "labels.csv"  # chưa tải CAUCAFall thì vẫn dùng được các bộ còn lại
    cauca = {p.split("/")[-1]: fall for p, fall in _omnifall(labels).items()} if labels.exists() else {}
    for path in paths:
        prefix = path.stem.split("-")[0]
        group = "urfall" if prefix in ("fall", "adl") else prefix
        if group in skip:
            continue
        frames, fps = _read(path)
        if group == "cauca":
            fall = cauca[path.stem.removeprefix("cauca-")]
        else:
            span = ur.get(path.stem) if group == "urfall" else _le2i_fall(path.stem)
            fall = tuple(x / fps for x in span) if span else None
        videos.append(Video(path.stem, group, frames, fps, fall))
    return videos


def load_external() -> list[Video]:
    """GMDCSA-24. Không dùng để huấn luyện, chọn ngưỡng hay chọn phương pháp."""
    videos = []
    for path, fall in sorted(_omnifall(GMDCSA / "labels.csv").items()):
        subject, kind, number = path.split("/")
        if kind == "Fall" and fall is None:
            continue  # nằm trong thư mục té ngã nhưng nhãn không ghi nhận cú ngã nào
        name = f"s{subject[-1]}-{kind.lower()}-{number}"
        frames, fps = _read(EXTERNAL / f"{name}.npz")
        videos.append(Video(name, "gmdcsa24", frames, fps, fall))
    return videos
