"""Cài đặt gửi tin nhắn Zalo khi có té ngã. Chạy một lần, chạy lại để đổi người nhận.

    python scripts/setup_zalo.py

Tạo bot trước: mở Zalo, tìm OA "Zalo Bot Manager", chọn "Tạo bot". Zalo gửi mã bot (Bot Token) qua tin nhắn.
"""

import getpass
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from falldet.phone import CONFIG, Phone, ZaloError, call  # noqa: E402


def yes(question: str) -> bool:
    return input(f"{question} (c/k): ").strip().lower() in ("c", "có", "co", "y")


def wait_for_sender(token: str) -> dict:
    """Chờ một người nhắn cho bot, vì chỉ khi đó mới biết mã người nhận."""
    while True:
        try:
            update = call(token, "getUpdates", timeout=40)
        except ZaloError as e:
            if e.code == 408:  # chưa có ai nhắn
                continue
            raise
        message = (update or {}).get("message") or {}
        if message.get("chat"):
            return {"id": message["chat"]["id"], "name": message.get("from", {}).get("display_name") or "Không tên"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    token = getpass.getpass("Dán mã bot rồi nhấn Enter (màn hình không hiện chữ): ").strip()
    bot = call(token, "getMe")
    print(f"Đã kết nối bot {bot.get('account_name', '')}.")
    people: list[dict] = []
    while True:
        print("Từ điện thoại của người nhận, nhắn một tin bất kỳ cho bot. Đang chờ, Ctrl+C để thoát...")
        person = wait_for_sender(token)
        if any(p["id"] == person["id"] for p in people):
            continue
        if yes(f'"{person["name"]}" vừa nhắn. Gửi cảnh báo cho người này?'):
            people.append(person)
        if people and not yes("Thêm người nhận khác?"):
            break
    CONFIG.write_text(json.dumps({"token": token, "people": people}, ensure_ascii=False, indent=2), encoding="utf-8")
    phone = Phone()
    phone.test()
    error = phone.status()["error"]
    print(f"Đã lưu, nhưng gửi thử bị lỗi: {error}" if error else f"Xong. Đã gửi tin thử cho {len(people)} người, hãy xem điện thoại.")


if __name__ == "__main__":
    try:
        main()
    except ZaloError as e:
        raise SystemExit(f"Không cài được: {e}.")
    except KeyboardInterrupt:
        raise SystemExit("\nĐã thoát, chưa lưu gì.")
