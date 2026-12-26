"""Bọc YOLO-pose + tracking, trả về danh sách người trong từng khung hình."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "weights" / "yolo11s-pose.pt"

# Chỉ số điểm khớp theo chuẩn COCO
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6),
]


@dataclass
class Person:
    id: int
    box: np.ndarray  # x1, y1, x2, y2 (pixel)
    conf: float
    kpts: np.ndarray  # (17, 3): x, y, độ tin cậy


class PoseTracker:
    def __init__(self, weights=DEFAULT_WEIGHTS, conf: float = 0.3, imgsz: int = 640):
        from ultralytics import YOLO  # import chậm, chỉ nạp khi cần

        self.model = YOLO(str(weights))
        self.conf = conf
        self.imgsz = imgsz

    def reset(self) -> None:
        """Quên các track cũ. Gọi khi chuyển sang video khác."""
        self.model.predictor = None

    def __call__(self, frame: np.ndarray) -> list[Person]:
        r = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml",
            conf=self.conf, imgsz=self.imgsz, verbose=False,
        )[0]
        if r.boxes is None or r.boxes.id is None:
            return []
        ids = r.boxes.id.int().tolist()
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.tolist()
        kpts = r.keypoints.data.cpu().numpy()
        return [Person(i, b, c, k) for i, b, c, k in zip(ids, boxes, confs, kpts)]
