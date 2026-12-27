# Phát hiện té ngã ở người già

Camera → YOLO11s-pose + ByteTrack → mạng TCN trên chuỗi khung xương → cảnh báo hai mức:

- **Nghi té (SUSPECT):** mạng nhận ra cú ngã và người đang ở tư thế nằm.
- **Té ngã (FALLEN):** vẫn nằm, hoặc bị mất dấu, 2 giây sau đó.

![Sơ đồ hệ thống](report/figures/so-do.png)

Báo cáo đầy đủ: `report/bao-cao.docx` (bản PDF cùng thư mục).
Giải thích bằng hình khi nào mô hình báo té ngã: `report/cach-mo-hinh-nhan-biet-te-nga.pdf`.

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

### Nhắn tin về điện thoại qua Zalo

1. Mở Zalo, tìm OA **Zalo Bot Manager**, chọn **Tạo bot**. Zalo gửi lại mã bot (Bot Token).
2. Chạy `python scripts/setup_zalo.py`, dán mã bot, rồi dùng điện thoại của người nhận nhắn một tin cho bot.

Sau đó trang web và `demo.py` tự nhắn cho những người đã chọn khi có cảnh báo mức **té ngã**. Trên trang web
có nút **Gửi tin thử**. Máy phải có mạng. Tin kèm ảnh lúc cảnh báo, được tải lên máy chủ
Zalo: ảnh có hình người thật nếu không bật chế độ khung xương. Mã bot nằm trong `zalo.json`: không
gửi file này cho ai, git đã bỏ qua nó.

Mỗi cảnh báo được lưu kèm ảnh chụp trong `outputs/`. Ảnh có hình người thật nếu không
bật chế độ khung xương.

## Kiểm thử

```powershell
python -m unittest discover -s tests
```

Các bài kiểm thử không cần tải dữ liệu và không cần GPU.

## Chạy lại thí nghiệm

```powershell
python scripts/download_urfall.py      # khoảng 100 MB
python scripts/download_le2i.py        # tải khoảng 9 GB, chỉ giữ lại bản nén nhỏ
python scripts/download_extra.py       # CAUCAFall và GMDCSA-24, khoảng 1,2 GB
python scripts/extract_keypoints.py
python scripts/experiments.py                                   # phòng lạ
python scripts/experiments.py --kinds rules tcn --split video   # phòng đã biết
python scripts/experiments.py --split external                  # bộ độc lập, chạy sau cùng
python scripts/experiments.py --kinds rules tcn --skip cauca    # thử bỏ CAUCAFall khỏi dữ liệu huấn luyện
python scripts/make_figures.py         # in bảng kết quả, tên video bị sai, vẽ biểu đồ
python scripts/significance.py         # khoảng tin cậy, kiểm định
python scripts/train_final.py          # tạo weights/fall_model.pt
```

`experiments.py` chạy bằng CPU. Có thể chạy song song nhiều tiến trình, mỗi tiến trình
một `--kinds` và một `--seeds`.

## Kết quả (mức "nghi té")

| Cách kiểm tra | Phương pháp | Độ nhạy | Độ đặc hiệu | F1 |
|---|---|---|---|---|
| Phòng đã biết | Bộ luật, dò ngưỡng | 87,5% | 81,8% | 0,875 |
| Phòng đã biết | **TCN + đang nằm** | **94,3%** | **92,3%** | **0,945** |
| Phòng lạ | Bộ luật, dò ngưỡng | 83,0% | 87,6% | 0,866 |
| Phòng lạ | **TCN + đang nằm** | **88,1%** | **88,2%** | **0,898** |
| Bộ độc lập | Bộ luật, dò ngưỡng | 87,2% | 84,0% | 0,855 |
| Bộ độc lập | **TCN + đang nằm** | **94,9%** | **78,2%** | **0,872** |

- **Phòng đã biết:** 297 video của UR Fall, Le2i và CAUCAFall, chia 5 phần theo video.
- **Phòng lạ:** cùng dữ liệu trên, lần lượt bỏ ra một nơi quay để kiểm tra. Hai "phòng cà
  phê" của Le2i là một phòng, Nhà 1 và Nhà 2 là một nhà, nên được giữ chung một bên.
- **Bộ độc lập:** 159 video của GMDCSA-24, không dùng để huấn luyện, chọn ngưỡng hay chọn
  phương pháp.

Dữ liệu do diễn viên đóng, chưa thử trên người già thật. Đây là bài tập lớn, không phải
thiết bị y tế.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `falldet/pose.py`, `video.py` | YOLO-pose, tracking, mở video |
| `falldet/features.py`, `rules.py` | Số đo tư thế, bộ luật, các mức cảnh báo |
| `falldet/sequence.py`, `train.py` | Mạng GRU/LSTM/TCN và phần huấn luyện |
| `falldet/alerts.py` | Gộp các cảnh báo lặp lại trước khi hiển thị |
| `falldet/phone.py` | Nhắn tin Zalo khi có té ngã |
| `falldet/dataset.py`, `metrics.py` | Đọc nhãn, chấm điểm |
| `demo.py`, `web/` | Chương trình cửa sổ và trang web |
| `scripts/`, `results/`, `tests/` | Thí nghiệm, kết quả, kiểm thử |

## Dữ liệu

- **UR Fall:** Kwolek, Kepski, *Computer Methods and Programs in Biomedicine* 117(3), 2014. CC BY-NC-SA 4.0.
- **Le2i:** Charfi và cộng sự, *Journal of Electronic Imaging* 22(4), 2013. Tải từ bản sao trên
  Kaggle không ghi giấy phép, nên chỉ dùng cho học tập và không phát tán lại.
- **CAUCAFall:** Eraso Guerrero và cộng sự, *Data in Brief* 45, 2022. CC BY 4.0. Tải từ bản sao trên Kaggle.
- **GMDCSA-24:** Alam và cộng sự, *Data in Brief* 57, 2024. CC BY 4.0.
- **Mốc thời gian ngã của CAUCAFall và GMDCSA-24:** nhãn OmniFall, Schneider và cộng sự, arXiv:2505.19889. CC BY-NC 4.0.
