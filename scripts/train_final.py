"""Huấn luyện mô hình dùng cho demo và web, lưu vào weights/fall_model.pt.

    python scripts/train_final.py --kind tcn

Dùng 80% video của mọi nơi quay (trừ GMDCSA-24) để huấn luyện, 20% để chọn ngưỡng. Bản này không còn
dữ liệu lạ để chấm; số liệu để báo cáo lấy từ scripts/experiments.py.
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from falldet.dataset import load_all  # noqa: E402
from falldet.train import Windows, evaluate_cached, fit, pick_threshold, split_validation, table_of  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["gru", "lstm", "tcn"], default="tcn")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    videos = load_all()
    data = Windows(videos, "cpu")
    train, val = split_validation(videos, args.seed)
    model = fit(args.kind, data, train, args.seed)
    table = table_of(model, data)
    th = pick_threshold(table, val, need_lying=True)
    out = ROOT / "weights" / "fall_model.pt"
    torch.save({"kind": args.kind, "threshold": th, "need_lying": True, "state": model.cpu().state_dict()}, out)
    print(f"Đã lưu {out} ({args.kind}, ngưỡng {th:.2f}, F1 trên tập chọn ngưỡng {evaluate_cached(table, val, th, True).f1:.3f})")


if __name__ == "__main__":
    main()
