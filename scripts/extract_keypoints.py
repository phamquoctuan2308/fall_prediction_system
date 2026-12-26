"""Chạy YOLO-pose trên UR Fall và Le2i, lưu điểm khớp ra data/keypoints/<tên>.npz.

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
from falldet.dataset import KEYPOINTS, LE2I, URFALL  # noqa: E402
from falldet.pose import PoseTracker  # noqa: E402
from falldet.video import open_video  # noqa: E402


def rgb_half(frame: np.ndarray) -> np.ndarray:
    """Video UR Fall ghép ảnh độ sâu (trái) và RGB (phải); chỉ lấy phần RGB."""
    return frame[:, frame.shape[1] // 2:].copy()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # tránh lỗi tiếng Việt trên Windows
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1", help="i/n: chỉ xử lý phần i trong n phần")
    ap.add_argument("--force", action="store_true", help="trích lại cả file đã có")
    args = ap.parse_args()
    i, n = map(int, args.shard.split("/"))

    videos = sorted([*URFALL.glob("*-cam0.mp4"), *LE2I.glob("*.mp4")])[i::n]
    if not videos:
        raise SystemExit("Chưa có video. Chạy scripts/download_urfall.py và download_le2i.py trước.")
    KEYPOINTS.mkdir(parents=True, exist_ok=True)
    tracker = PoseTracker()

    for path in videos:
        dest = KEYPOINTS / (path.stem.removesuffix("-cam0") + ".npz")
        if dest.exists() and not args.force:
            continue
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
