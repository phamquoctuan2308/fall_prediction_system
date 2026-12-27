"""Kiểm tra phần gửi tin Zalo bằng máy chủ giả, không gửi tin thật."""

import json
import sys
import tempfile
import threading
import unittest
from email import message_from_bytes
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from falldet import phone as module  # noqa: E402
from falldet.phone import Phone, fall_message  # noqa: E402

OK = {"ok": True, "result": {"message_id": "1"}}


class PhoneTests(unittest.TestCase):
    def setUp(self):
        test = self
        self.requests, self.replies = [], []

        class Zalo(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                if self.headers.get_content_type() == "multipart/form-data":
                    head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
                    parts = message_from_bytes(head + raw, policy=HTTP).iter_parts()
                    body = {p.get_param("name", header="Content-Disposition"): p.get_payload(decode=True) for p in parts}
                else:
                    body = json.loads(raw)
                test.requests.append((self.path, body))
                data = json.dumps(test.replies.pop(0) if test.replies else OK).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        server = HTTPServer(("127.0.0.1", 0), Zalo)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.config = Path(temp.name) / "zalo.json"
        self.config.write_text(json.dumps({"token": "1:bimat", "people": [{"id": "a", "name": "Con gái"}]}), encoding="utf-8")
        for name, value in (("API", f"http://127.0.0.1:{server.server_port}"), ("RETRY_WAITS", (0, 0))):
            patch = mock.patch.object(module, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.phone = Phone(self.config)

    def send(self, photo=None):
        for t in self.phone.notify("té ngã", photo):
            t.join(10)

    def test_message_reaches_the_right_person(self):
        self.send()
        self.assertEqual(self.requests, [("/bot1:bimat/sendMessage", {"chat_id": "a", "text": "té ngã"})])
        self.assertEqual(self.phone.status(), {"people": 1, "error": None})

    def test_photo_is_uploaded_with_the_message(self):
        photo = bytes(range(256)) * 20
        self.send(photo)
        self.assertEqual(self.requests, [("/bot1:bimat/sendPhoto", {"chat_id": b"a", "caption": "té ngã".encode(), "photo": photo})])
        self.assertIsNone(self.phone.status()["error"])

    def test_text_is_still_sent_when_the_photo_fails(self):
        self.replies = [{"ok": False, "error_code": 424}]
        self.send(b"anh hong")
        self.assertEqual([path for path, _ in self.requests], ["/bot1:bimat/sendPhoto", "/bot1:bimat/sendMessage"])
        self.assertIn("đã gửi tin chữ", self.phone.status()["error"])

    def test_temporary_error_is_retried(self):
        self.replies = [{"ok": False, "error_code": 503}]
        self.send()
        self.assertEqual(len(self.requests), 2)
        self.assertIsNone(self.phone.status()["error"])

    def test_permanent_error_is_shown_and_not_retried(self):
        self.replies = [{"ok": False, "error_code": 429}] * 3
        self.send()
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.phone.status()["error"], "Con gái: hết hạn mức tin nhắn trong tháng")

    def test_lost_connection_is_shown_without_the_secret(self):
        with mock.patch.object(module, "API", "http://127.0.0.1:1"):
            self.send()
        self.assertEqual(self.phone.status()["error"], "Con gái: không kết nối được tới Zalo")

    def test_nothing_is_sent_when_not_set_up_or_broken(self):
        self.assertEqual(Phone(self.config.with_name("khong-co.json")).notify("x"), [])
        self.config.write_text("{hỏng", encoding="utf-8")
        self.assertEqual(self.phone.notify("x"), [])
        self.assertIn("bị hỏng", self.phone.status()["error"])
        self.assertEqual(self.requests, [])

    def test_a_recorded_video_is_not_mistaken_for_a_real_fall(self):
        self.assertTrue(fall_message(live=True).startswith("CẢNH BÁO"))
        self.assertTrue(fall_message(live=False).startswith("[CHẠY THỬ]"))


if __name__ == "__main__":
    unittest.main()
