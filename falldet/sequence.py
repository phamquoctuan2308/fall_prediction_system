"""Mô hình chuỗi (GRU/LSTM/TCN) nhận biết cú ngã từ khung xương.

Mô hình chỉ thay phần "có phải vừa ngã không?" của bộ luật. Phần theo dõi người,
xác nhận còn nằm và hồi phục vẫn dùng chung với FallDetector.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import KPT_CONF
from .rules import FallDetector, RuleConfig

RATE = 15  # số mẫu mỗi giây sau khi lấy mẫu lại, để không phụ thuộc FPS camera
STEPS = 30  # cửa sổ 2 giây
TOLERANCE = 0.06  # lệch tối đa giữa mốc thời gian và khung hình gần nhất (giây)
UNSEEN_LIMIT = 0.8  # vẫn xét người vừa mất dấu trong khoảng này (giây)
MIN_VISIBLE = 8  # cần thấy người ở ít nhất từng này bước
N_FEATURES = 17 * 3 + 4 + 1
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]  # đổi trái/phải


def make_window(samples, t: float, steps: int = STEPS) -> np.ndarray | None:
    """Đổi chuỗi (t, kpts, box) thành mảng (steps, N_FEATURES), hoặc None nếu quá ít dữ liệu.

    Tọa độ lấy theo vị trí người ở đầu cửa sổ và chia cho chiều dài cơ thể, nên giữ
    được chuyển động rơi nhưng không phụ thuộc người đứng ở đâu, xa hay gần.
    """
    times = np.array([s[0] for s in samples])
    grid = t - np.arange(steps - 1, -1, -1) / RATE
    idx = np.clip(np.searchsorted(times, grid), 1, len(times) - 1) if len(times) > 1 else np.zeros(steps, int)
    if len(times) > 1:
        idx -= grid - times[idx - 1] < times[idx] - grid
    seen = np.abs(times[idx] - grid) <= TOLERANCE
    if seen.sum() < min(MIN_VISIBLE, steps):
        return None
    kpts = np.stack([samples[i][1] for i in idx]).astype(np.float32)
    box = np.stack([samples[i][2] for i in idx]).astype(np.float32)
    center = (box[:, :2] + box[:, 2:]) / 2
    wh = box[:, 2:] - box[:, :2]
    body = max(float(np.percentile(wh[seen].max(1), 80)), 1.0)
    origin = center[seen][0]
    xy = (kpts[..., :2] - origin) / body
    conf = kpts[..., 2:]
    xy = np.where(conf >= KPT_CONF, xy, ((center - origin) / body)[:, None])  # khớp không rõ: về tâm người
    out = np.concatenate(
        [xy.reshape(steps, -1), conf.reshape(steps, -1), (center - origin) / body, wh / body, np.ones((steps, 1))], 1
    )
    out[~seen] = 0
    return out.astype(np.float32)


def flip(x: torch.Tensor) -> torch.Tensor:
    """Lật ngang một lô cửa sổ (B, steps, N_FEATURES)."""
    b, s, _ = x.shape
    xy = x[..., :34].reshape(b, s, 17, 2)[:, :, FLIP] * x.new_tensor([-1.0, 1.0])
    conf = x[..., 34:51][..., FLIP]
    return torch.cat([xy.reshape(b, s, 34), conf, -x[..., 51:52], x[..., 52:]], -1)


N_COMPACT = 23


def compact(x: torch.Tensor) -> torch.Tensor:
    """Rút cửa sổ (B, steps, N_FEATURES) thành 23 số đo mỗi bước.

    10 số đo tư thế, tốc độ thay đổi của chúng, độ tin cậy vai/hông và cờ có thấy người.
    Dữ liệu té ngã ít nên đầu vào gọn giúp mô hình bớt học thuộc.
    """
    xy = x[..., :34].reshape(*x.shape[:2], 17, 2)
    conf, box, seen = x[..., 34:51], x[..., 51:55], x[..., 55:]
    shoulder, hip, knee = (xy[:, :, [a, a + 1]].mean(2) for a in (5, 11, 13))
    torso = hip - shoulder
    w, h = box[..., 2], box[..., 3]
    pose = torch.stack([
        torch.atan2(torso[..., 0].abs(), torso[..., 1]) / 1.57, torso.norm(dim=-1),
        shoulder[..., 1], hip[..., 1], knee[..., 1], xy[:, :, 0, 1], box[..., 1],
        w, h, torch.log((w + 0.05) / (h + 0.05)),
    ], -1) * seen
    lag = 4  # khoảng 0,27 giây
    speed = torch.zeros_like(pose)
    speed[:, lag:] = (pose[:, lag:] - pose[:, :-lag]) * seen[:, lag:] * seen[:, :-lag]
    trust = torch.stack([conf[..., [5, 6]].mean(-1), conf[..., [11, 12]].mean(-1)], -1)
    return torch.cat([pose, speed, trust, seen], -1)


class Recurrent(nn.Module):
    def __init__(self, kind: str, hidden: int = 32):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_COMPACT, hidden), nn.ReLU(), nn.Dropout(0.3))
        self.rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[kind](hidden, hidden, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.out(self.rnn(self.inp(compact(x)))[0][:, -1]).squeeze(-1)


class TCN(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        layers, ch = [], N_COMPACT
        for d in (1, 2, 4):
            layers += [nn.Conv1d(ch, hidden, 3, padding=d, dilation=d), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.3)]
            ch = hidden
        self.net = nn.Sequential(*layers)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        h = self.net(compact(x).transpose(1, 2))
        return self.out(torch.cat([h.mean(-1), h.amax(-1)], 1)).squeeze(-1)


def build(kind: str) -> nn.Module:
    return TCN() if kind == "tcn" else Recurrent(kind)


class SequenceDetector(FallDetector):
    """FallDetector dùng mô hình chuỗi thay cho luật "hạ nhanh rồi nằm"."""

    def __init__(self, model: nn.Module, threshold: float = 0.5, patience: int = 2, need_lying: bool = False,
                 config: RuleConfig | None = None, device: str = "cpu"):
        super().__init__(config)
        self.model, self.device = model.to(device).eval(), device
        self.threshold, self.patience = threshold, patience
        self.need_lying = need_lying  # chỉ báo khi người còn đang nằm hoặc vừa mất dấu
        self.scores: dict[int, float] = {}
        self._hits: dict[int, int] = {}  # số lần liên tiếp vượt ngưỡng
        self._last_run = -1.0

    @classmethod
    def load(cls, path: str | Path, **kwargs) -> "SequenceDetector":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = build(ckpt["kind"])
        model.load_state_dict(ckpt["state"])
        return cls(model, ckpt["threshold"], need_lying=ckpt["need_lying"], **kwargs)

    def windows(self, t: float) -> dict[int, np.ndarray]:
        out = {}
        for i, tr in self.tracks.items():
            if tr.samples and t - tr.samples[-1][0] <= UNSEEN_LIMIT:
                if (w := make_window(tr.samples, t)) is not None:
                    out[i] = w
        return out

    def _score(self, windows: dict[int, np.ndarray], t: float) -> dict[int, float]:
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(list(windows.values()))).to(self.device)
            return dict(zip(windows, torch.sigmoid(self.model(x)).tolist()))

    def _prepare(self, t: float) -> None:
        if t - self._last_run < 1 / RATE - 1e-3:  # chỉ cần chạy mạng 15 lần mỗi giây
            return
        self._last_run = t
        windows = self.windows(t)
        self.scores = self._score(windows, t) if windows else {}
        self._hits = {i: self._hits.get(i, 0) + 1 for i, s in self.scores.items() if s >= self.threshold}

    def _triggered(self, pid, tr, lying, t) -> bool:
        return (lying or not self.need_lying) and self._hits.get(pid, 0) >= self.patience
