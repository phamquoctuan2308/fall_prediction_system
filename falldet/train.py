"""Tạo cửa sổ huấn luyện và huấn luyện mô hình chuỗi."""

import random

import numpy as np
import torch
from torch import nn

from .dataset import Video
from .metrics import Score, detect, score
from .rules import FallDetector
from .sequence import RATE, STEPS, SequenceDetector, build, flip

THRESHOLDS = np.arange(0.2, 0.96, 0.05)


class _Collector(SequenceDetector):
    """Chạy đúng phần theo dõi của detector thật, chỉ ghi lại các cửa sổ."""

    def __init__(self, steps: int = STEPS):
        FallDetector.__init__(self)
        self._last_run, self._hits, self.scores, self.steps = -1.0, {}, {}, steps
        self.collected: list[tuple[float, int, np.ndarray, int]] = []

    def _prepare(self, t):
        if t - self._last_run < 1 / RATE - 1e-3:
            return
        self._last_run = t
        self.collected += [(t, i, w, len(self.tracks[i].samples)) for i, w in self.windows(t).items()]

    def _triggered(self, *_):
        return False


def label(video: Video, t: float) -> int:
    """1 = vừa ngã, 0 = không ngã, -1 = nhập nhằng nên bỏ khi huấn luyện."""
    if video.fall is None:
        return 0
    start, end = video.fall
    if start + 0.6 * (end - start) <= t <= end + 0.7:
        return 1
    return -1 if start <= t <= end + 2.0 else 0


class Windows:
    """Mọi cửa sổ của mọi video, kèm nhãn và vị trí để tra lại."""

    def __init__(self, videos: list[Video], device: str):
        xs, ys, self.index = [], [], {}
        self.owner = []
        for v in videos:
            col = _Collector()
            detect(v, col)
            main = {}  # chỉ gán nhãn ngã cho người được theo dõi lâu nhất lúc đó
            for t, i, _, n in col.collected:
                if n > main.get(t, (0, 0))[0]:
                    main[t] = (n, i)
            for t, i, w, _ in col.collected:
                y = label(v, t)
                self.index[v.name, round(t * 1000), i] = len(xs)
                xs.append(w)
                ys.append(-1 if y == 1 and main[t][1] != i else y)
                self.owner.append(v.name)
        self.x = torch.from_numpy(np.stack(xs)).to(device)
        self.y = torch.tensor(ys, device=device)
        self.owner = np.array(self.owner)

    def rows(self, videos: list[Video]) -> torch.Tensor:
        keep = np.isin(self.owner, [v.name for v in videos])
        return torch.from_numpy(np.flatnonzero(keep)).to(self.x.device)


def fit(kind: str, data: Windows, videos: list[Video], seed: int, epochs: int = 12) -> nn.Module:
    torch.manual_seed(seed)
    model = build(kind).to(data.x.device).train()
    rows = data.rows(videos)
    pos, neg = rows[data.y[rows] == 1], rows[data.y[rows] == 0]
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
    batch, steps = 256, max(len(neg) // 192, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * steps)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs * steps):  # mỗi lô: 1/4 cửa sổ ngã, 3/4 không ngã
        idx = torch.cat([pos[torch.randint(len(pos), (batch // 4,), device=pos.device)],
                         neg[torch.randint(len(neg), (batch * 3 // 4,), device=neg.device)]])
        x, y = data.x[idx], data.y[idx].float()
        turn = torch.rand(len(x), device=x.device) < 0.5
        x = torch.where(turn[:, None, None], flip(x), x)
        seen = x[..., -1:]
        noise = torch.zeros_like(x)
        noise[..., :34] = 0.02 * torch.randn_like(x[..., :34])
        drop = (torch.rand(len(x), x.shape[1], 1, device=x.device) > 0.1).float()  # giả lập mất dấu
        x = (x * (0.9 + 0.2 * torch.rand(len(x), 1, 1, device=x.device)) + noise) * seen * drop
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model.eval()


class _Cached(SequenceDetector):
    """Tra điểm đã tính sẵn trên GPU thay vì chạy lại mạng, để dò ngưỡng nhanh."""

    def __init__(self, table: dict, name: str, threshold: float, need_lying: bool):
        FallDetector.__init__(self)
        self.need_lying = need_lying
        self.table, self.name, self.threshold, self.patience = table, name, threshold, 2
        self.scores, self._hits, self._last_run = {}, {}, -1.0

    def _prepare(self, t):
        if t - self._last_run < 1 / RATE - 1e-3:
            return
        self._last_run = t
        key = round(t * 1000)
        self.scores = {i: s for i in self.tracks if (s := self.table.get((self.name, key, i))) is not None}
        self._hits = {i: self._hits.get(i, 0) + 1 for i, s in self.scores.items() if s >= self.threshold}


def table_of(model: nn.Module, data: Windows) -> dict:
    with torch.inference_mode():
        s = torch.cat([torch.sigmoid(model(b)) for b in data.x.split(8192)]).tolist()
    return {k: s[i] for k, i in data.index.items()}


def evaluate_cached(table: dict, videos: list[Video], threshold: float, need_lying: bool) -> Score:
    return score((v, detect(v, _Cached(table, v.name, threshold, need_lying))) for v in videos)


def pick_threshold(table: dict, videos: list[Video], need_lying: bool) -> float:
    """Ngưỡng cho F1 cao nhất; nếu nhiều ngưỡng bằng nhau thì lấy ngưỡng ở giữa."""
    f1 = [round(evaluate_cached(table, videos, th, need_lying).f1, 6) for th in THRESHOLDS]
    best = [th for th, f in zip(THRESHOLDS, f1) if f == max(f1)]
    return float(best[len(best) // 2])


def split_validation(videos: list[Video], seed: int, ratio: float = 0.2) -> tuple[list[Video], list[Video]]:
    """Tách 20% video làm tập chọn ngưỡng, giữ tỷ lệ té/không té trong từng phòng."""
    rng, train, val = random.Random(seed), [], []
    strata: dict[tuple, list[Video]] = {}
    for v in videos:
        strata.setdefault((v.group, v.fall is not None), []).append(v)
    for group in strata.values():
        rng.shuffle(group)
        n = round(ratio * len(group))
        val += group[:n]
        train += group[n:]
    return train, val
