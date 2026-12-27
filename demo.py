"""Demo phát hiện té ngã từ webcam hoặc file video.

    python demo.py                              # webcam, nhấn q để thoát
    python demo.py --source video.mp4
    python demo.py --privacy                    # chỉ hiện khung xương, che hình thật
    python demo.py --source data/urfall/fall-01-cam0.mp4 --urfall --save outputs/fall-01.mp4

Sự kiện được ghi vào outputs/events.csv, ảnh chụp lúc cảnh báo vào outputs/snapshots/.
Nếu đã chạy scripts/setup_zalo.py, mỗi ca té ngã được nhắn qua Zalo kèm ảnh.
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from falldet.alerts import AlertFilter  # noqa: E402
from falldet.features import KPT_CONF  # noqa: E402
from falldet.phone import Phone, fall_message  # noqa: E402
from falldet.pose import DEFAULT_WEIGHTS, SKELETON, PoseTracker  # noqa: E402
from falldet.rules import FallDetector, State  # noqa: E402
from falldet.video import open_video  # noqa: E402

OUT = ROOT / "outputs"
COLORS = {State.NORMAL: (80, 200, 80), State.SUSPECT: (0, 165, 255), State.FALLEN: (0, 0, 255)}
FONT = cv2.FONT_HERSHEY_SIMPLEX  # phông của OpenCV không có dấu tiếng Việt


def draw(frame, persons, detector, fps):
    for p in persons:
        state = detector.state(p.id)
        color = COLORS[state]
        x1, y1, x2, y2 = map(int, p.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"#{p.id}" if state is State.NORMAL else f"#{p.id} {state.value}"
        cv2.putText(frame, text, (x1, max(y1 - 6, 14)), FONT, 0.5, color, 2)
        for a, b in SKELETON:
            if min(p.kpts[a, 2], p.kpts[b, 2]) >= KPT_CONF:
                pa, pb = (tuple(map(int, p.kpts[i, :2])) for i in (a, b))
                cv2.line(frame, pa, pb, color, 2)
    w, worst = frame.shape[1], detector.alarm()  # dải cảnh báo ở trên để không che người nằm
    if worst is not State.NORMAL:
        cv2.rectangle(frame, (0, 0), (w, 28), COLORS[worst], -1)
        text = "CANH BAO: CO NGUOI TE NGA" if worst is State.FALLEN else "Nghi co nguoi te..."
        cv2.putText(frame, text, (8, 19), FONT, 0.5, (255, 255, 255), 2)
    cv2.putText(frame, f"{fps:.0f} FPS", (w - 62, frame.shape[0] - 8), FONT, 0.45, (255, 255, 255), 1)
    return frame


def beep() -> None:
    try:
        import winsound
        winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)
    except (ImportError, RuntimeError):
        print("\a", end="")


def record(event, frame, source) -> None:
    now = datetime.now()
    shots = OUT / "snapshots"
    shots.mkdir(parents=True, exist_ok=True)
    name = f"{now:%Y%m%d-%H%M%S-%f}-{event.state.name.lower()}.jpg"
    # imencode + write_bytes vì cv2.imwrite lỗi khi đường dẫn có dấu tiếng Việt
    (shots / name).write_bytes(cv2.imencode(".jpg", frame)[1].tobytes())
    log = OUT / "events.csv"
    is_new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["thoi_diem", "nguon", "giay_trong_video", "nguoi", "muc", "anh"])
        writer.writerow([f"{now:%Y-%m-%d %H:%M:%S}", source, f"{event.time:.2f}",
                         event.person_id, event.state.name, name])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Phát hiện té ngã từ webcam hoặc video")
    ap.add_argument("--source", default="0", help="số webcam hoặc đường dẫn video")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--method", choices=["rules", "model"], default="model",
                    help="mô hình chuỗi (weights/fall_model.pt) hoặc bộ luật")
    ap.add_argument("--privacy", action="store_true", help="chỉ hiện khung xương trên nền đen")
    ap.add_argument("--save", type=Path, help="lưu video kết quả (.mp4)")
    ap.add_argument("--no-show", action="store_true", help="không mở cửa sổ")
    ap.add_argument("--urfall", action="store_true", help="video UR Fall: chỉ lấy nửa phải (RGB)")
    args = ap.parse_args()

    live = args.source.isdigit()
    cap = open_video(int(args.source) if live else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn: {args.source}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker, detector = PoseTracker(args.weights), FallDetector()
    if args.method == "model":
        from falldet.sequence import SequenceDetector
        model = ROOT / "weights" / "fall_model.pt"
        if not model.exists():
            raise SystemExit("Chưa có mô hình. Chạy scripts/train_final.py hoặc thêm --method rules.")
        detector = SequenceDetector.load(model)
    alerts, phone, sending = AlertFilter(), Phone(), []
    if not phone.status()["people"]:
        print("Chưa cài gửi tin Zalo, sẽ không nhắn về điện thoại (xem scripts/setup_zalo.py).")
    writer, index, fps, start = None, 0, 0.0, time.perf_counter()
    try:
        while True:
            tick = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                if live:
                    print("Mất tín hiệu webcam.")
                break
            if args.urfall:
                frame = frame[:, frame.shape[1] // 2:].copy()
            # Webcam dùng đồng hồ thật, video dùng thời gian trong video
            t = time.perf_counter() - start if live else index / video_fps
            persons = tracker(frame)
            events = alerts(detector.update(persons, t))
            view = draw(np.zeros_like(frame) if args.privacy else frame, persons, detector, fps)
            for e in events:
                print(f"[{t:7.2f}s] người #{e.person_id}: {e.state.name}", flush=True)
                if e.state is State.FALLEN:
                    sending += phone.notify(fall_message(live), cv2.imencode(".jpg", view)[1].tobytes())
                record(e, view, args.source)
                if e.state is State.FALLEN and not args.no_show:
                    beep()
            if args.save:
                if writer is None:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    size = (view.shape[1], view.shape[0])
                    writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), video_fps, size)
                writer.write(view)
            if not args.no_show:
                cv2.imshow("Phat hien te nga (q: thoat)", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            index += 1
            speed = 1 / max(time.perf_counter() - tick, 1e-6)
            fps = speed if fps == 0 else 0.9 * fps + 0.1 * speed
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    for thread in sending:
        thread.join()
    if error := phone.status()["error"]:
        print(f"Lỗi gửi tin Zalo. {error}")
    print(f"Đã xử lý {index} khung hình, tốc độ khoảng {fps:.0f} FPS.")


if __name__ == "__main__":
    main()
