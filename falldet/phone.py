"""Gửi tin nhắn Zalo cho người nhà khi có té ngã.

Cài đặt một lần bằng scripts/setup_zalo.py. Tin kèm ảnh lúc cảnh báo; ảnh được tải thẳng lên Zalo.
Tài liệu API: https://bot.zaloplatforms.com/docs
"""

import json
import threading
import time
import uuid
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

API = "https://bot-api.zaloplatforms.com"
CONFIG = Path(__file__).resolve().parent.parent / "zalo.json"  # chứa mã bí mật của bot, không đưa lên git
RETRY_WAITS = (2, 5, 15, 30)  # giây chờ trước mỗi lần gửi lại
ERRORS = {401: "mã bot sai hoặc đã hết hạn", 410: "người nhận không hợp lệ", 422: "bot không được phép nhắn cho người này",
          423: "nội dung bị Zalo từ chối", 424: "ảnh không hợp lệ", 429: "hết hạn mức tin nhắn trong tháng"}
PERMANENT = {400, 404, *ERRORS}  # gửi lại cũng không được


class ZaloError(Exception):
    def __init__(self, code: int = 0):
        # Không đưa lỗi gốc ra ngoài vì địa chỉ gọi có chứa mã bí mật của bot
        super().__init__(ERRORS.get(code, f"Zalo báo lỗi {code}" if code else "không kết nối được tới Zalo"))
        self.code = code


def multipart(params: dict, photo: bytes) -> tuple[bytes, str]:
    mark = uuid.uuid4().hex
    parts = [f'--{mark}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in params.items()]
    parts.append(f'--{mark}\r\nContent-Disposition: form-data; name="photo"; filename="te-nga.jpg"\r\n'
                 "Content-Type: image/jpeg\r\n\r\n".encode() + photo + f"\r\n--{mark}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={mark}"


def call(token: str, method: str, timeout: float = 15, photo: bytes | None = None, **params):
    body, kind = multipart(params, photo) if photo else (json.dumps(params).encode(), "application/json")
    request = Request(f"{API}/bot{quote(token, safe=':')}/{method}", body, {"Content-Type": kind})
    try:
        with urlopen(request, timeout=timeout) as r:
            data = json.load(r)
    except HTTPError as e:
        raise ZaloError(e.code) from None
    except (OSError, HTTPException, ValueError):
        raise ZaloError() from None
    if not data.get("ok"):  # Zalo trả HTTP 200 cả khi có lỗi
        raise ZaloError(data.get("error_code") or 500)
    return data.get("result")


def fall_message(live: bool) -> str:
    now = f"{datetime.now():%H:%M:%S ngày %d/%m/%Y}"
    if live:
        return f"CẢNH BÁO: camera phát hiện có người té ngã lúc {now}. Hãy gọi điện hoặc đến kiểm tra ngay."
    return f"[CHẠY THỬ] Phát hiện té ngã trong một video có sẵn, lúc {now}. Không phải camera trực tiếp."


class Phone:
    """Đọc lại file cài đặt mỗi lần dùng, nên cài xong không phải khởi động lại trang web."""

    def __init__(self, config: Path = CONFIG):
        self.config = config
        self.errors: dict[str, str] = {}  # người nhận -> lỗi của lần gửi gần nhất

    def load(self) -> tuple[str, list[dict]]:
        """Mã bot và danh sách người nhận; danh sách rỗng nếu chưa cài."""
        try:
            data = json.loads(self.config.read_text(encoding="utf-8"))
            return data["token"], [{"id": p["id"], "name": p["name"]} for p in data["people"]]
        except FileNotFoundError:
            return "", []
        except (OSError, ValueError, KeyError, TypeError):
            self.errors["zalo.json"] = "file cài đặt bị hỏng, hãy chạy lại scripts/setup_zalo.py"
            return "", []

    def status(self) -> dict:
        people = self.load()[1]
        return {"people": len(people), "error": "; ".join(f"{n}: {e}" for n, e in list(self.errors.items())) or None}

    def notify(self, text: str, photo: bytes | None = None) -> list[threading.Thread]:
        """Gửi ở luồng riêng để không làm chậm việc phát hiện; tự gửi lại nếu lỗi tạm thời."""
        token, people = self.load()
        threads = [threading.Thread(target=self._send, args=(token, p, text, photo, RETRY_WAITS)) for p in people]
        for t in threads:
            t.start()
        return threads

    def test(self) -> None:
        """Gửi thử một lần cho mọi người nhận, chờ kết quả. Lỗi nằm trong self.errors."""
        self.errors.clear()
        token, people = self.load()
        for p in people:
            self._send(token, p, "Tin nhắn thử từ hệ thống giám sát té ngã. Không có ai bị ngã.", None, ())

    def _send(self, token: str, person: dict, text: str, photo: bytes | None, waits: tuple) -> None:
        for wait in (*waits, None):
            problem = None
            if photo:
                try:
                    call(token, "sendPhoto", 30, photo, chat_id=person["id"], caption=text)
                    self.errors.pop(person["name"], None)
                    return
                except ZaloError as e:  # ảnh lỗi thì gửi ngay tin chữ, cảnh báo quan trọng hơn ảnh
                    problem = f"đã gửi tin chữ nhưng không gửi được ảnh ({e})"
            try:
                call(token, "sendMessage", chat_id=person["id"], text=text)
                self.errors.pop(person["name"], None)
                if problem:
                    self.errors[person["name"]] = problem
                return
            except ZaloError as e:
                self.errors[person["name"]] = str(e)
                if wait is None or e.code in PERMANENT:
                    return
            time.sleep(wait)
