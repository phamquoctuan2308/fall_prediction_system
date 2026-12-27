"""Kiểm tra trang web với bộ theo dõi giả, không cần camera hay GPU."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "web")]
TEMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["FALLDET_DATA"] = TEMP.name  # phải đặt trước khi nạp app để không đụng dữ liệu thật
import app as web  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from test_rules import LIE, STAND, move, person  # noqa: E402

POSES = [STAND] * 30 + move(STAND, LIE, 0.6) + [LIE] * 75


class FakeTracker:
    """Trả về tư thế soạn sẵn, bỏ qua hình ảnh. Đổi số người ở giữa cú ngã."""

    def reset(self):
        self.index = -1

    def __call__(self, frame):
        self.index += 1
        return [person(*POSES[self.index], pid=1 if self.index < 40 else 2)]


def fake_video() -> bytes:
    path = Path(TEMP.name) / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    for _ in POSES:
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()
    return path.read_bytes()


class FakePhone:
    def __init__(self):
        self.sent, self.people, self.error = [], 1, None

    def status(self):
        return {"people": self.people, "error": self.error}

    def notify(self, text, photo):
        self.sent.append(text)
        self.photo = photo

    def test(self):
        self.sent.append("thử")


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(web.app, base_url="http://127.0.0.1")
        web.monitor.tracker = FakeTracker()
        web.phone = self.phone = FakePhone()  # không bao giờ nhắn tin thật khi kiểm thử
        web.monitor.stop_flag.wait = lambda *_: None  # không cần phát video đúng tốc độ thật

    def test_uploaded_fall_is_saved_once_and_can_be_handled(self):
        r = self.client.post("/api/video?name=te.mp4&method=rules&privacy=true", content=fake_video())
        self.assertEqual(r.status_code, 200, r.text)
        deadline = time.time() + 20
        while self.client.get("/api/status").json()["running"] and time.time() < deadline:
            time.sleep(0.02)
        self.assertIsNone(self.client.get("/api/status").json()["error"])
        data = self.client.get("/api/events").json()
        self.assertEqual([e["level"] for e in data["events"]], ["FALLEN", "SUSPECT"])  # mới nhất ở trên
        self.assertEqual(data["waiting"], 1)
        self.assertEqual(len(self.phone.sent), 1)  # chỉ nhắn ở mức té ngã, không nhắn ở mức nghi té
        self.assertIn("CHẠY THỬ", self.phone.sent[0])
        self.assertTrue(self.phone.photo.startswith(b"\xff\xd8"))  # ảnh JPEG
        self.assertEqual(list(web.UPLOADS.iterdir()), [])  # không giữ lại video người dùng tải lên

        fallen = data["events"][0]
        shot = self.client.get(f"/api/snapshots/{fallen['snapshot']}")
        self.assertEqual((shot.status_code, shot.headers["content-type"]), (200, "image/jpeg"))
        self.assertEqual(self.client.post(f"/api/events/{fallen['id']}/handled").status_code, 200)
        self.assertEqual(self.client.get("/api/events").json()["waiting"], 0)
        self.assertEqual(self.client.delete("/api/events").status_code, 200)
        self.assertEqual(self.client.get("/api/events").json()["events"], [])
        self.assertEqual(list(web.SHOTS.iterdir()), [])

    def test_bad_requests_are_refused(self):
        post, get = self.client.post, self.client.get
        self.assertEqual(post("/api/video?name=virus.exe&method=rules", content=b"x").status_code, 400)
        self.assertEqual(post("/api/video?name=a.mp4&method=rules", content=b"").status_code, 400)
        self.assertEqual(post("/api/camera?index=99&method=rules").status_code, 400)
        self.assertEqual(post("/api/events/12345/handled").status_code, 404)
        self.assertEqual(get("/api/snapshots/..%5Cevents.db").status_code, 404)

    def test_phone_test_button_reports_problems(self):
        self.assertEqual(self.client.post("/api/phone/test").status_code, 200)
        self.phone.error = "Con gái: hết hạn mức tin nhắn trong tháng"
        self.assertEqual(self.client.post("/api/phone/test").status_code, 502)
        self.phone.people = 0
        self.assertEqual(self.client.post("/api/phone/test").status_code, 400)

    def test_browser_does_not_keep_an_old_page(self):
        r = self.client.get("/")
        self.assertEqual((r.status_code, r.headers["cache-control"]), (200, "no-cache"))

    def test_other_websites_cannot_send_commands(self):
        self.assertEqual(self.client.post("/api/stop", headers={"Origin": "http://evil.example"}).status_code, 403)
        self.assertEqual(self.client.get("/api/status", headers={"Host": "evil.example"}).status_code, 400)
        self.assertEqual(self.client.post("/api/stop", headers={"Origin": "http://127.0.0.1"}).status_code, 200)


if __name__ == "__main__":
    unittest.main()
