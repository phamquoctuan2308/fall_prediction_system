"""Tải bộ dữ liệu Le2i (4 phòng có nhãn, 130 video) vào data/le2i/.

    python scripts/download_le2i.py

Trang gốc của Le2i đã ngừng cho tải, nên script dùng bản sao trên Kaggle
(tuyenldvn/falldataset-imvia). Bản AVI gốc nặng khoảng 9 GB; mỗi video được nén
sang mp4 ngay sau khi tải rồi xóa bản AVI. Chạy lại sẽ bỏ qua video đã có.

Bản sao này không ghi giấy phép: chỉ nên dùng cho học tập và không phát tán lại.
Trích dẫn: Charfi và cộng sự, "Optimized spatio-temporal descriptors for real-time
fall detection", Journal of Electronic Imaging 22(4), 2013.
"""

import shutil
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from falldet.video import open_video  # noqa: E402

BASE = "https://www.kaggle.com/api/v1/datasets/download/tuyenldvn/falldataset-imvia/"
OUT = Path(__file__).resolve().parent.parent / "data" / "le2i"
# tên ngắn: (thư mục trên Kaggle, thư mục nhãn, số thứ tự video đầu và cuối)
ROOMS = {
    "home1": ("Home_01/Home_01", "Annotation_files", 1, 30),
    "home2": ("Home_02/Home_02", "Annotation_files", 31, 60),
    "coffee1": ("Coffee_room_01/Coffee_room_01", "Annotation_files", 1, 48),
    "coffee2": ("Coffee_room_02/Coffee_room_02", "Annotations_files", 49, 70),
}


CONVERT = threading.Lock()  # nén lần lượt từng video cho chắc


def fetch(remote: str, dest: Path) -> None:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(BASE + urllib.parse.quote(remote, safe=""), timeout=60) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def convert(src: Path, dest: Path) -> int:
    cap = open_video(src)
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        n += 1
    cap.release()
    writer.release()
    return n


def get(job: tuple[str, int]) -> str | None:
    room, number = job
    folder, labels, *_ = ROOMS[room]
    name = f"{room}-{number:02d}"
    video, label = OUT / f"{name}.mp4", OUT / f"{name}.txt"
    try:
        if not label.exists():
            fetch(f"{folder}/{labels}/video ({number}).txt", label.with_suffix(".part"))
            label.with_suffix(".part").replace(label)
        if not video.exists():
            with tempfile.TemporaryDirectory(dir=OUT) as tmp:
                raw = Path(tmp) / "raw"
                fetch(f"{folder}/Videos/video ({number}).avi", raw)
                avi = Path(tmp) / "video.avi"
                if zipfile.is_zipfile(raw):  # Kaggle nén file lớn thành zip
                    with zipfile.ZipFile(raw) as z, z.open(z.namelist()[0]) as src, open(avi, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                else:
                    raw.replace(avi)
                with CONVERT:
                    frames = convert(avi, Path(tmp) / "out.mp4")
                if frames == 0:
                    return f"{name}: không đọc được khung hình nào"
                (Path(tmp) / "out.mp4").replace(video)
        print("xong", name, flush=True)
        return None
    except (OSError, zipfile.BadZipFile) as e:
        return f"{name}: {e}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(room, n) for room, (_, _, a, b) in ROOMS.items() for n in range(a, b + 1)]
    with ThreadPoolExecutor(8) as pool:
        errors = [e for e in pool.map(get, jobs) if e]
    print(f"Có {len(jobs) - len(errors)}/{len(jobs)} video trong {OUT}")
    for e in errors:
        print("LỖI", e)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
