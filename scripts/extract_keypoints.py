"""Chạy YOLO-pose trên mọi video đã tải, lưu điểm khớp ra data/keypoints/<tên>.npz.

    python scripts/extract_keypoints.py [--shard 0/2]

Mỗi file có các mảng cùng độ dài M (mỗi dòng là một người trong một khung hình):
frame, id, box (M,4), conf, kpts (M,17,3); kèm n_frames, fps, size (rộng, cao).
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from falldet.dataset import CAUCA, EXTERNAL, GMDCSA, KEYPOINTS, LE2I, URFALL  # noqa: E402
from falldet.pose import PoseTracker  # noqa: E402
from falldet.video import open_video  # noqa: E402


def rgb_half(frame: np.ndarray) -> np.ndarray:
    """Video UR Fall ghép ảnh độ sâu (trái) và RGB (phải); chỉ lấy phần RGB."""
    return frame[:, frame.shape[1] // 2:].copy()


def target(path: Path) -> Path:
    if path.parent == GMDCSA:
        return EXTERNAL / f"{path.stem}.npz"  # để riêng cho lần kiểm tra cuối
    prefix = "cauca-" if path.parent == CAUCA else ""
    return KEYPOINTS / f"{prefix}{path.stem.removesuffix('-cam0')}.npz"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # tránh lỗi tiếng Việt trên Windows
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1", help="i/n: chỉ xử lý phần i trong n phần")
    ap.add_argument("--force", action="store_true", help="trích lại cả file đã có")
    args = ap.parse_args()
    i, n = map(int, args.shard.split("/"))

    videos = sorted([*URFALL.glob("*-cam0.mp4"), *LE2I.glob("*.mp4"), *CAUCA.glob("*.avi"), *GMDCSA.glob("*.mp4")])
    videos = [v for v in videos if args.force or not target(v).exists()][i::n]
    if not videos:
        raise SystemExit("Không còn video nào cần trích. Nếu chưa tải thì chạy các script download_*.py trước.")
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    tracker = PoseTracker()

    for path in videos:
        dest = target(path)
        tracker.reset()
        cap = open_video(path)
        fps, rows, t, size = cap.get(cv2.CAP_PROP_FPS), [], 0, (0, 0)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if path.parent == URFALL:
                frame = rgb_half(frame)
            size = (frame.shape[1], frame.shape[0])
            rows += [(t, p) for p in tracker(frame)]
            t += 1
        cap.release()
        np.savez_compressed(
            dest,
            frame=np.array([f for f, _ in rows], int),
            id=np.array([p.id for _, p in rows], int),
            box=np.array([p.box for _, p in rows], np.float32).reshape(-1, 4),
            conf=np.array([p.conf for _, p in rows], np.float32),
            kpts=np.array([p.kpts for _, p in rows], np.float32).reshape(-1, 17, 3),
            n_frames=t, fps=fps, size=size,
        )
        print(f"{dest.stem}: {t} khung, có người ở {len({f for f, _ in rows})} khung", flush=True)


if __name__ == "__main__":
    main()
