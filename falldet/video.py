"""Mở video hoặc webcam bằng OpenCV."""

import sys
from pathlib import Path

import cv2


def open_video(source: str | int | Path) -> cv2.VideoCapture:
    # FFmpeg trong OpenCV 5.1 làm sập chương trình khi đọc AVI không nén (như Le2i),
    # nên trên Windows đọc file .avi bằng Media Foundation.
    if sys.platform == "win32" and str(source).lower().endswith(".avi"):
        cap = cv2.VideoCapture(str(source), cv2.CAP_MSMF)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(source if isinstance(source, int) else str(source))
