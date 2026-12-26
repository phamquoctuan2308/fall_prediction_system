"""Tải bộ dữ liệu UR Fall (video camera 0 + file CSV) vào data/urfall/.

    python scripts/download_urfall.py

Khoảng 100 MB. File đã tải đủ sẽ được bỏ qua, nên có thể chạy lại khi mất mạng.

Giấy phép: CC BY-NC-SA 4.0. Khi dùng cần trích dẫn:
Kwolek, Kepski, "Human fall detection on embedded platform using depth maps and
wireless accelerometer", Computer Methods and Programs in Biomedicine, 2014.
"""

import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://fenix.ur.edu.pl/~mkepski/ds/data/"
OUT = Path(__file__).resolve().parent.parent / "data" / "urfall"

SEQUENCES = [f"fall-{i:02d}" for i in range(1, 31)] + [f"adl-{i:02d}" for i in range(1, 41)]
FILES = ["urfall-cam0-falls.csv", "urfall-cam0-adls.csv"]
FILES += [f"{s}-cam0.mp4" for s in SEQUENCES] + [f"{s}-data.csv" for s in SEQUENCES]


def download(name: str) -> str | None:
    """Trả về None nếu thành công, hoặc thông báo lỗi."""
    dest = OUT / name
    if dest.exists():
        return None
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(BASE + name, timeout=60) as r:
            expected = r.headers.get("Content-Length")
            data = r.read()
        if expected and len(data) != int(expected):
            return f"{name}: tải thiếu ({len(data)}/{expected} byte)"
        tmp.write_bytes(data)
        tmp.replace(dest)  # chỉ đặt tên thật khi đã tải đủ
        return None
    except OSError as e:
        return f"{name}: {e}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # tránh lỗi tiếng Việt trên Windows
    sys.stderr.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        errors = [e for e in pool.map(download, FILES) if e]
    print(f"Có {len(FILES) - len(errors)}/{len(FILES)} file trong {OUT}")
    for e in errors:
        print("LỖI", e)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
