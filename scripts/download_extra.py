"""Tải hai bộ dữ liệu bổ sung, khoảng 1,2 GB.

    python scripts/download_extra.py

- CAUCAFall -> data/caucafall/: 100 video, 10 người. Dùng thêm khi huấn luyện.
- GMDCSA-24 -> data/gmdcsa24/: 160 video, 4 người, quay trong nhà thật. Chỉ dùng để kiểm
  tra lần cuối (experiments.py --split external), không huấn luyện hay chọn ngưỡng trên bộ này.

Trang gốc của CAUCAFall (Mendeley Data) không cho chương trình tự động tải, nên script dùng
bản sao trên Kaggle. Mốc thời gian của cú ngã lấy từ nhãn OmniFall. File đã tải đủ sẽ được
bỏ qua, nên có thể chạy lại khi mất mạng.

Giấy phép: video của cả hai bộ là CC BY 4.0, nhãn OmniFall là CC BY-NC 4.0. Trích dẫn:
Eraso Guerrero và cộng sự, "Dataset for human fall recognition in an uncontrolled
environment", Data in Brief 45, 2022; Alam và cộng sự, "GMDCSA-24: A dataset for human
fall detection in videos", Data in Brief 57, 2024; Schneider và cộng sự, "OmniFall",
arXiv:2505.19889, 2025.
"""

import shutil
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
LABELS = "https://huggingface.co/datasets/simplexsigil2/omnifall/resolve/main/labels/"
CAUCA = "https://www.kaggle.com/api/v1/datasets/download/thanhtung09t2/caucafall/"
GMDCSA = "https://raw.githubusercontent.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/v2.1/"
# tên thư mục động tác trong CAUCAFall: phần đầu tên file
ACTIONS = {
    "Fall backwards": "FallBackwards", "Fall forward": "FallForward", "Fall left": "FallLeft",
    "Fall right": "FallRight", "Fall sitting": "FallSitting", "Hop": "Hop", "Kneel": "Kneel",
    "Pick up object": "Pickupobject", "Sit down": "SitDown", "Walk": "Walk",
}


def fetch(job: tuple[str, Path]) -> str | None:
    """Trả về None nếu thành công, hoặc thông báo lỗi."""
    url, dest = job
    if dest.exists():
        return None
    tmp, error = dest.with_name(dest.name + ".part"), None
    for _ in range(12):  # kết nối tới Hugging Face có thể bị ngắt nhiều lần liền
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
                expected = r.headers.get("Content-Length")
            if expected and tmp.stat().st_size != int(expected):
                raise OSError(f"tải thiếu ({tmp.stat().st_size}/{expected} byte)")
            tmp.replace(dest)  # chỉ đặt tên thật khi đã tải đủ
            return None
        except OSError as e:
            error = e
            time.sleep(3)
    return f"{dest.name}: {error}"


def cauca_jobs() -> list[tuple[str, Path]]:
    jobs = []
    for n in range(1, 11):
        for folder, stem in ACTIONS.items():
            name = f"{stem}S{n}.avi"
            remote = f"Dataset CAUCAFall/CAUCAFall/Subject.{n}/{folder}/{name}"
            jobs.append((CAUCA + urllib.parse.quote(remote, safe=""), DATA / "caucafall" / name))
    return jobs


def gmdcsa_jobs() -> list[tuple[str, Path]]:
    """Danh sách lấy từ file nhãn. Tên trên đĩa: s1-fall-01.mp4, s1-adl-01.mp4..."""
    lines = (DATA / "gmdcsa24" / "labels.csv").read_text(encoding="utf-8").splitlines()[1:]
    jobs = []
    for path in sorted({line.split(",")[0] for line in lines}):
        subject, kind, number = path.split("/")
        remote = f"{subject.replace('_', ' ')}/{kind}/{number}.mp4"
        name = f"s{subject[-1]}-{kind.lower()}-{number}.mp4"
        jobs.append((GMDCSA + urllib.parse.quote(remote), DATA / "gmdcsa24" / name))
    return jobs


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # tránh lỗi tiếng Việt trên Windows
    sys.stderr.reconfigure(encoding="utf-8")
    labels = [(LABELS + "caucafall.csv", DATA / "caucafall" / "labels.csv"),
              (LABELS + "GMDCSA24.csv", DATA / "gmdcsa24" / "labels.csv")]
    for _, dest in labels:
        dest.parent.mkdir(parents=True, exist_ok=True)
    errors = [e for e in map(fetch, labels) if e]
    if errors:
        raise SystemExit(f"Không tải được nhãn: {errors}")
    jobs = cauca_jobs() + gmdcsa_jobs()
    with ThreadPoolExecutor(8) as pool:
        errors = [e for e in pool.map(fetch, jobs) if e]
    print(f"Có {len(jobs) - len(errors)}/{len(jobs)} video")
    for e in errors:
        print("LỖI", e)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
