"""Gộp các cảnh báo của cùng một cú ngã trước khi hiển thị và lưu."""

from .rules import Event, State

MERGE_SECONDS = 5.0
LEVEL = {State.SUSPECT: 1, State.FALLEN: 2}


class AlertFilter:
    """Người ngã hay bị tracker đổi số nên một cú ngã có thể sinh nhiều sự kiện.

    Bỏ qua sự kiện nếu trong MERGE_SECONDS vừa qua đã báo mức bằng hoặc cao hơn. Chỉ dùng
    ở giao diện; phần chấm điểm vẫn tính mọi sự kiện gốc của detector.
    """

    def __init__(self, seconds: float = MERGE_SECONDS):
        self.seconds = seconds
        self.last: dict[int, float] = {}  # mức -> lần báo gần nhất

    def __call__(self, events: list[Event]) -> list[Event]:
        kept = []
        for e in events:
            recent = [level for level, t in self.last.items() if e.time - t < self.seconds]
            if LEVEL[e.state] > max(recent, default=0):
                self.last[LEVEL[e.state]] = e.time
                kept.append(e)
        return kept
