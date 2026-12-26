# Phát hiện té ngã ở người già

Camera → YOLO11s-pose + ByteTrack → mạng TCN trên chuỗi khung xương → cảnh báo hai mức:

- **Nghi té (SUSPECT):** mạng nhận ra cú ngã và người đang ở tư thế nằm.
- **Té ngã (FALLEN):** vẫn nằm, hoặc bị mất dấu, 2 giây sau đó.

Báo cáo đầy đủ: `report/bao-cao.docx` (bản PDF cùng thư mục).

## Cài đặt

Cần Python 3.12 và [uv](https://docs.astral.sh/uv/).

```powershell
uv venv
uv pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt
.venv\Scripts\activate
```

Trọng số YOLO tự tải về `weights/` ở lần chạy đầu.

## Chạy

```powershell
python web/app.py                 # trang web: http://127.0.0.1:8000
python demo.py                    # cửa sổ webcam, nhấn q để thoát
python demo.py --privacy          # chỉ hiện khung xương
python demo.py --source video.mp4 --save outputs/ketqua.mp4
python demo.py --method rules     # dùng bộ luật thay cho mạng TCN
```

Mỗi cảnh báo được lưu kèm ảnh chụp trong `outputs/`. Ảnh có hình người thật nếu không
bật chế độ khung xương.

## Chạy lại thí nghiệm

```powershell
python scripts/download_urfall.py      # khoảng 100 MB
python scripts/download_le2i.py        # tải khoảng 9 GB, chỉ giữ lại bản nén nhỏ
python scripts/extract_keypoints.py
python scripts/experiments.py                       # phòng lạ
python scripts/experiments.py --kinds rules tcn --split video   # phòng đã biết
python scripts/make_figures.py         # in bảng kết quả, vẽ biểu đồ
python scripts/train_final.py          # tạo weights/fall_model.pt
python -m unittest discover -s tests
```

`experiments.py` chạy bằng CPU. Có thể chạy song song nhiều tiến trình, mỗi tiến trình
một `--kinds` và một `--seeds`.

## Kết quả (197 video, mức "nghi té")

| Cách chia | Phương pháp | Độ nhạy | Độ đặc hiệu | F1 |
|---|---|---|---|---|
| Phòng lạ | Bộ luật, dò ngưỡng | 85,7% | 84,5% | 0,882 |
| Phòng lạ | TCN + đang nằm | 92,6% | 78,4% | 0,905 |
| Phòng đã biết | Bộ luật, dò ngưỡng | 87,3% | 84,5% | 0,891 |
| Phòng đã biết | **TCN + đang nằm** | **92,9%** | **95,8%** | **0,951** |

Dữ liệu do diễn viên đóng, chưa thử trên người già thật. Đây là bài tập lớn, không phải
thiết bị y tế.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `falldet/pose.py`, `video.py` | YOLO-pose, tracking, mở video |
| `falldet/features.py`, `rules.py` | Số đo tư thế, bộ luật, các mức cảnh báo |
| `falldet/sequence.py`, `train.py` | Mạng GRU/LSTM/TCN và phần huấn luyện |
| `falldet/dataset.py`, `metrics.py` | Đọc nhãn, chấm điểm |
| `demo.py`, `web/` | Chương trình cửa sổ và trang web |
| `scripts/`, `results/`, `tests/` | Thí nghiệm, kết quả, kiểm thử |

## Dữ liệu

- **UR Fall:** Kwolek, Kepski, *Computer Methods and Programs in Biomedicine* 117(3), 2014. CC BY-NC-SA 4.0.
- **Le2i:** Charfi và cộng sự, *Journal of Electronic Imaging* 22(4), 2013. Tải từ bản sao trên
  Kaggle không ghi giấy phép, nên chỉ dùng cho học tập và không phát tán lại.
