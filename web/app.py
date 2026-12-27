"""Web giám sát té ngã.

    python web/app.py            # rồi mở http://127.0.0.1:8000

Chỉ lắng nghe trên máy này (127.0.0.1) vì trang không có đăng nhập.
"""

import argparse
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from demo import draw  # noqa: E402
from falldet.alerts import AlertFilter  # noqa: E402
from falldet.phone import Phone, fall_message  # noqa: E402
from falldet.pose import PoseTracker  # noqa: E402
from falldet.rules import FallDetector, State  # noqa: E402
from falldet.sequence import SequenceDetector  # noqa: E402
from falldet.video import open_video  # noqa: E402

DATA = Path(os.environ.get("FALLDET_DATA", ROOT / "outputs" / "web"))
SHOTS, UPLOADS, DB = DATA / "snapshots", DATA / "uploads", DATA / "events.db"
MODEL = ROOT / "weights" / "fall_model.pt"
MAX_UPLOAD = 500 * 1024 * 1024
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con


def init_storage() -> None:
    for d in (SHOTS, UPLOADS):
        d.mkdir(parents=True, exist_ok=True)
    with closing(db()) as con, con:
        con.execute("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY, created TEXT, source TEXT, video_time REAL,
            person INTEGER, level TEXT, snapshot TEXT, handled INTEGER DEFAULT 0)""")


class Monitor:
    """Một luồng nền đọc camera hoặc video, phát hiện té ngã và giữ khung hình mới nhất."""

    def __init__(self):
        self.lock = threading.Lock()  # chỉ cho một lần start/stop tại một thời điểm
        self.thread: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.jpeg: bytes | None = None
        self.frame_id = 0
        self.tracker: PoseTracker | None = None
        self.info = dict(running=False, source=None, state=State.NORMAL.name, fps=0.0, error=None, method=None)

    def start(self, source: int | Path, name: str, method: str, privacy: bool) -> None:
        with self.lock:
            self._stop()
            self.stop_flag.clear()
            self.jpeg = None
            self.info = dict(running=True, source=name, state=State.NORMAL.name, fps=0.0, error=None, method=method)
            self.thread = threading.Thread(target=self._run, args=(source, name, method, privacy), daemon=True)
            self.thread.start()

    def stop(self) -> None:
        with self.lock:
            self._stop()

    def _stop(self) -> None:
        if self.thread and self.thread.is_alive():
            self.stop_flag.set()
            self.thread.join(timeout=30)

    def _run(self, source, name, method, privacy) -> None:
        cap = None
        try:
            cap = open_video(source)
            if not cap.isOpened():
                raise RuntimeError("Không mở được camera hoặc video.")
            self.tracker = self.tracker or PoseTracker()
            self.tracker.reset()
            detector = SequenceDetector.load(MODEL) if method == "model" else FallDetector()
            self._loop(cap, isinstance(source, int), name, detector, privacy)
        except Exception as e:  # luồng nền: phải đưa lỗi lên giao diện thay vì chết im lặng
            self.info["error"] = str(e)
        finally:
            if cap is not None:
                cap.release()
            if isinstance(source, Path):
                source.unlink(missing_ok=True)  # không giữ lại video người dùng tải lên
            self.info["running"] = False

    def _loop(self, cap, live: bool, name: str, detector: FallDetector, privacy: bool) -> None:
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        alerts, start, index, fps = AlertFilter(), time.perf_counter(), 0, 0.0
        while not self.stop_flag.is_set():
            tick = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                if live:
                    raise RuntimeError("Mất tín hiệu camera.")
                return
            t = time.perf_counter() - start if live else index / video_fps
            persons = self.tracker(frame)
            events = alerts(detector.update(persons, t))
            view = draw(np.zeros_like(frame) if privacy else frame, persons, detector, fps)
            jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            for e in events:
                if e.state is State.FALLEN:  # mức nghi té còn hay báo nhầm nên không nhắn
                    phone.notify(fall_message(live), jpeg)
                self._save(e, jpeg, name)
            self.info["state"], self.info["fps"] = detector.alarm().name, round(fps, 1)
            self.jpeg, self.frame_id = jpeg, self.frame_id + 1
            index += 1
            if not live:  # phát video đúng tốc độ thật
                self.stop_flag.wait(max(0.0, start + index / video_fps - time.perf_counter()))
            speed = 1 / max(time.perf_counter() - tick, 1e-6)
            fps = speed if fps == 0 else 0.9 * fps + 0.1 * speed

    def _save(self, event, jpeg: bytes, name: str) -> None:
        shot = f"{uuid.uuid4().hex}.jpg"
        (SHOTS / shot).write_bytes(jpeg)
        with closing(db()) as con, con:
            con.execute(
                "INSERT INTO events (created, source, video_time, person, level, snapshot) VALUES (?,?,?,?,?,?)",
                (f"{datetime.now():%Y-%m-%d %H:%M:%S}", name, round(event.time, 2), event.person_id, event.state.name, shot),
            )


init_storage()
monitor, phone = Monitor(), Phone()
app = FastAPI(title="Giám sát té ngã")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


def check_method(method: str) -> None:
    if method not in ("rules", "model"):
        raise HTTPException(400, "Phương pháp không hợp lệ.")
    if method == "model" and not MODEL.exists():
        raise HTTPException(400, "Chưa có mô hình. Chạy scripts/train_final.py trước.")


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    """Chặn trang web khác trong trình duyệt gọi lệnh bật camera hay xóa dữ liệu."""
    origin = request.headers.get("origin")
    if request.method != "GET" and origin and origin.split("://")[-1] != request.headers.get("host"):
        return JSONResponse({"detail": "Nguồn gọi không hợp lệ."}, 403)
    return await call_next(request)


@app.get("/")
def home():
    # no-cache: trình duyệt phải hỏi lại máy chủ, nếu không có thể hiện trang cũ sau khi cập nhật
    return FileResponse(ROOT / "web" / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/status")
def status():
    return monitor.info | {"has_model": MODEL.exists(), "phone": phone.status()}


@app.post("/api/camera")
def start_camera(index: int = 0, method: str = "model", privacy: bool = False):
    check_method(method)
    if not 0 <= index <= 9:
        raise HTTPException(400, "Số camera phải từ 0 đến 9.")
    monitor.start(index, f"Camera {index}", method, privacy)
    return {"ok": True}


@app.post("/api/video")
async def start_video(request: Request, name: str, method: str = "model", privacy: bool = False):
    """Nhận nội dung file video ở thân request."""
    check_method(method)
    ext = Path(name).suffix.lower()
    if ext not in VIDEO_TYPES:
        raise HTTPException(400, f"Chỉ nhận video: {', '.join(sorted(VIDEO_TYPES))}")
    dest, size = UPLOADS / f"{uuid.uuid4().hex}{ext}", 0
    try:
        with open(dest, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "Video vượt quá 500 MB.")
                f.write(chunk)
        if size == 0:
            raise HTTPException(400, "File rỗng.")
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    await run_in_threadpool(monitor.start, dest, Path(name).name, method, privacy)
    return {"ok": True}


@app.post("/api/stop")
def stop():
    monitor.stop()
    return {"ok": True}


@app.post("/api/phone/test")
def test_phone():
    if not phone.status()["people"]:
        raise HTTPException(400, "Chưa cài gửi tin Zalo. Chạy scripts/setup_zalo.py trước.")
    phone.test()
    if error := phone.status()["error"]:
        raise HTTPException(502, f"Lỗi gửi tin Zalo. {error}")
    return {"ok": True}


@app.get("/api/stream")
def stream():
    def frames():
        last = -1
        while monitor.info["running"]:
            if monitor.jpeg is not None and monitor.frame_id != last:
                last = monitor.frame_id
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + monitor.jpeg + b"\r\n"
            else:
                time.sleep(0.01)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/events")
def events(limit: int = 50):
    with closing(db()) as con:
        rows = con.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (min(max(limit, 1), 500),)).fetchall()
        waiting = con.execute("SELECT COUNT(*) FROM events WHERE level='FALLEN' AND handled=0").fetchone()[0]
    return {"events": [dict(r) for r in rows], "waiting": waiting}


@app.post("/api/events/{event_id}/handled")
def mark_handled(event_id: int):
    with closing(db()) as con, con:
        if con.execute("UPDATE events SET handled=1 WHERE id=?", (event_id,)).rowcount == 0:
            raise HTTPException(404, "Không có sự kiện này.")
    return {"ok": True}


@app.delete("/api/events")
def clear_events():
    with closing(db()) as con, con:
        shots = [r[0] for r in con.execute("SELECT snapshot FROM events")]
        con.execute("DELETE FROM events")
    for s in shots:
        (SHOTS / s).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/snapshots/{name}")
def snapshot(name: str):
    if not re.fullmatch(r"[0-9a-f]{32}\.jpg", name) or not (SHOTS / name).exists():
        raise HTTPException(404, "Không có ảnh này.")
    return FileResponse(SHOTS / name)


app.mount("/static", StaticFiles(directory=ROOT / "web" / "static"), name="static")


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    uvicorn.run(app, host="127.0.0.1", port=ap.parse_args().port)
