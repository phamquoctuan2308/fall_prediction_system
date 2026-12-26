"""Đổi khung xương của một người thành vài số đo tư thế dễ hiểu."""

import math
from dataclasses import dataclass

import numpy as np

from .pose import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, Person

KPT_CONF = 0.3  # dưới ngưỡng này coi như không thấy điểm khớp


@dataclass
class Posture:
    angle: float  # góc thân người so với phương thẳng đứng (0 = đứng, 90 = nằm), nan nếu không rõ
    aspect: float  # rộng / cao của khung bao
    torso_y: float  # tung độ giữa thân (pixel, hướng xuống), nan nếu không rõ
    center_x: float
    center_y: float  # tâm khung bao
    length: float  # cạnh dài của khung bao, xấp xỉ chiều dài cơ thể kể cả khi nằm


def _midpoint(kpts: np.ndarray, a: int, b: int) -> np.ndarray | None:
    pts = [kpts[i, :2] for i in (a, b) if kpts[i, 2] >= KPT_CONF]
    return np.mean(pts, axis=0) if pts else None


def posture(p: Person) -> Posture:
    x1, y1, x2, y2 = map(float, p.box)
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    shoulder = _midpoint(p.kpts, L_SHOULDER, R_SHOULDER)
    hip = _midpoint(p.kpts, L_HIP, R_HIP)
    angle = torso_y = math.nan
    if shoulder is not None and hip is not None:
        dx, dy = hip - shoulder
        angle = math.degrees(math.atan2(abs(dx), dy))  # > 90 khi đầu thấp hơn hông
        torso_y = float(shoulder[1] + hip[1]) / 2
    return Posture(angle, w / h, torso_y, (x1 + x2) / 2, (y1 + y2) / 2, max(w, h))
