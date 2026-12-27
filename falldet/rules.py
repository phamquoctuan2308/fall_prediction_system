"""Phát hiện té ngã bằng luật. Đây là mốc so sánh cho mô hình LSTM/GRU sau này.

Mỗi người đi qua các trạng thái:

    NORMAL --rơi nhanh rồi nằm--> SUSPECT --còn nằm đủ lâu--> FALLEN
       ^                             |                          |
       +----------đứng dậy-----------+--------------------------+

YOLO hay mất dấu người nằm, nên nếu mất dấu khi đang SUSPECT thì coi như vẫn còn
nằm và vẫn xác nhận: thà báo nhầm còn hơn bỏ sót.

Mọi khoảng thời gian tính bằng giây nên không phụ thuộc FPS.
"""

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from .features import Posture, posture
from .pose import Person


SAMPLE_SECONDS = 3.5  # giữ điểm khớp thô trong khoảng này


class State(Enum):
    NORMAL = "Binh thuong"
    SUSPECT = "NGHI TE"
    FALLEN = "TE NGA"


@dataclass
class RuleConfig:
    lying_angle: float = 55.0  # thân nghiêng quá mức này (độ) thì coi là nằm
    lying_aspect: float = 1.2  # hoặc khung bao rộng hơn cao từng này lần
    drop_window: float = 0.8  # xét độ hạ thấp trong khoảng này (giây)
    min_drop: float = 0.35  # hạ ít nhất từng này lần chiều dài cơ thể
    drop_memory: float = 1.5  # nằm trong vòng từng này giây sau cú rơi mới tính là té
    confirm_time: float = 2.0  # nằm bao lâu thì xác nhận
    confirm_ratio: float = 0.7  # tỷ lệ khung hình phải ở tư thế nằm
    confirm_lost: float = 1.0  # hoặc mất dấu bao lâu thì cũng xác nhận
    recover_time: float = 1.0  # đứng/ngồi dậy bao lâu thì về bình thường
    lost_time: float = 2.0  # mất dấu quá lâu thì xóa track
    fallen_lost_time: float = 10.0  # riêng người đã xác nhận té thì giữ cảnh báo lâu hơn


@dataclass
class Event:
    time: float
    person_id: int
    state: State  # SUSPECT hoặc FALLEN


@dataclass
class _Track:
    history: deque = field(default_factory=deque)  # (t, Posture, đang nằm?)
    samples: deque = field(default_factory=deque)  # (t, điểm khớp, khung bao) cho mô hình chuỗi
    state: State = State.NORMAL
    last_seen: float = -math.inf
    last_drop: float = -math.inf  # lúc gần nhất thấy rơi nhanh
    state_since: float = 0.0
    upright_since: float | None = None
    drop: float = 0.0


class FallDetector:
    def __init__(self, config: RuleConfig | None = None):
        self.cfg = config or RuleConfig()
        self.tracks: dict[int, _Track] = {}

    def update(self, persons: list[Person], t: float) -> list[Event]:
        """Nhận mọi người trong khung hình tại thời điểm t, trả về sự kiện mới."""
        poses = {p.id: posture(p) for p in persons}
        current, events = set(poses), []
        for p in persons:
            pose = poses[p.id]
            track = self.tracks.get(p.id) or self._adopt(p.id, pose, t, current)
            track.samples.append((t, p.kpts, p.box))
            while t - track.samples[0][0] > SAMPLE_SECONDS:
                track.samples.popleft()
        self._prepare(t)
        for p in persons:
            pose, track = poses[p.id], self.tracks[p.id]
            if event := self._step(p.id, track, pose, t):
                events.append(event)
        for i, tr in list(self.tracks.items()):
            if i in current:
                continue
            if tr.state is State.NORMAL and tr.history and self._triggered(i, tr, True, t):
                tr.state, tr.state_since = State.SUSPECT, t
                events.append(Event(t, i, State.SUSPECT))
            elif self._confirmed(tr, t):
                tr.state, tr.state_since = State.FALLEN, t
                events.append(Event(t, i, State.FALLEN))
            elif self._expired(tr, t):
                del self.tracks[i]
        return events

    def state(self, person_id: int) -> State:
        track = self.tracks.get(person_id)
        return track.state if track else State.NORMAL

    def alarm(self) -> State:
        """Mức cảnh báo cao nhất hiện tại, kể cả của người vừa mất dấu."""
        states = {tr.state for tr in self.tracks.values()}
        return next((s for s in (State.FALLEN, State.SUSPECT) if s in states), State.NORMAL)

    def _prepare(self, t: float) -> None:
        """Chỗ để lớp con tính trước cho mọi track (ví dụ chạy mạng nơ-ron theo lô)."""

    def _triggered(self, pid: int, tr: _Track, lying: bool, t: float) -> bool:
        """Có phải vừa ngã không? Bộ luật: đang nằm và mới hạ nhanh gần đây."""
        return tr.last_seen == t and lying and t - tr.last_drop <= self.cfg.drop_memory

    def _expired(self, tr: _Track, t: float) -> bool:
        if tr.state is State.SUSPECT and t - tr.state_since < self.cfg.confirm_time:
            return False  # có thể nghi té sau khi đã mất dấu, nên phải chờ xác nhận xong
        limit = self.cfg.fallen_lost_time if tr.state is State.FALLEN else self.cfg.lost_time
        return t - tr.last_seen > limit

    def _confirmed(self, tr: _Track, t: float) -> bool:
        if tr.state is not State.SUSPECT or t - tr.state_since < self.cfg.confirm_time:
            return False
        if t - tr.last_seen >= self.cfg.confirm_lost:
            # Mất dấu sau cú ngã: coi như còn nằm, trừ khi đã thấy người đó đứng dậy.
            # Chỉ tính thời gian đứng sau lúc nghi té, không tính lúc đứng trước khi ngã.
            if tr.upright_since is None:
                return True
            return tr.last_seen - max(tr.upright_since, tr.state_since) < self.cfg.confirm_lost / 2
        flags = [lying for ts, _, lying in tr.history if ts >= tr.state_since]
        return bool(flags) and sum(flags) / len(flags) >= self.cfg.confirm_ratio

    def _adopt(self, new_id: int, pose: Posture, t: float, current: set[int]) -> _Track:
        """Tracker hay đổi ID khi người ngã. Nếu có track vừa mất ở gần đó thì nối tiếp.

        Track đang có cảnh báo chỉ được nối cho người cũng đang nằm. Người đang đứng có thể
        là người khác đi tới; nối nhầm thì cảnh báo sẽ bị hủy khi người ngã còn trên sàn.
        """
        best, best_dist, lying = None, 1.0, self._is_lying(pose)
        for i, tr in self.tracks.items():
            if i in current or self._expired(tr, t) or (tr.state is not State.NORMAL and not lying):
                continue
            old = tr.history[-1][1]
            dist = math.hypot(pose.center_x - old.center_x, pose.center_y - old.center_y)
            dist /= max(pose.length, old.length)
            if dist < best_dist:
                best, best_dist = i, dist
        self.tracks[new_id] = self.tracks.pop(best) if best is not None else _Track()
        return self.tracks[new_id]

    def _is_lying(self, pose: Posture) -> bool:
        return pose.angle > self.cfg.lying_angle or pose.aspect > self.cfg.lying_aspect

    def _drop(self, tr: _Track, t: float) -> float:
        """Thân người đã hạ xuống bao nhiêu trong drop_window, tính theo chiều dài cơ thể."""
        now = tr.history[-1][1]
        lengths = sorted(p.length for _, p, _ in tr.history)
        body = lengths[int(0.8 * (len(lengths) - 1))]
        recent = [p for ts, p, _ in tr.history if t - ts <= self.cfg.drop_window]
        torso = [p.torso_y for p in recent if not math.isnan(p.torso_y)]
        if torso and not math.isnan(now.torso_y):
            return (now.torso_y - min(torso)) / body
        return (now.center_y - min(p.center_y for p in recent)) / body

    def _step(self, pid: int, tr: _Track, pose: Posture, t: float) -> Event | None:
        cfg = self.cfg
        lying = self._is_lying(pose)
        tr.last_seen = t
        tr.history.append((t, pose, lying))
        keep = max(3.0, cfg.confirm_time, cfg.drop_window)
        while t - tr.history[0][0] > keep:
            tr.history.popleft()

        tr.drop = self._drop(tr, t)
        if tr.drop >= cfg.min_drop:
            tr.last_drop = t

        if lying:
            tr.upright_since = None
        elif tr.upright_since is None:
            tr.upright_since = t

        if tr.state is State.NORMAL:
            if self._triggered(pid, tr, lying, t):
                tr.state, tr.state_since = State.SUSPECT, t
                return Event(t, pid, State.SUSPECT)
        elif tr.upright_since is not None and t - tr.upright_since >= cfg.recover_time:
            tr.state, tr.last_drop = State.NORMAL, -math.inf
        elif self._confirmed(tr, t):
            tr.state, tr.state_since = State.FALLEN, t
            return Event(t, pid, State.FALLEN)
        return None
