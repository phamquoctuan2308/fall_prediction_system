"""So sánh bộ luật với GRU, LSTM, TCN theo ba cách chia dữ liệu.

    python scripts/experiments.py --kinds rules gru lstm tcn --seeds 0 1 2 --split room

- room (phòng lạ): lần lượt giữ lại một nơi quay để kiểm tra, huấn luyện và chọn ngưỡng
  trên các nơi còn lại. Mọi video đều được chấm bởi mô hình chưa từng thấy nơi đó.
- video (phòng đã biết): chia 5 phần theo video.
- external (bộ độc lập): dùng toàn bộ dữ liệu trên để huấn luyện, kiểm tra trên GMDCSA-24.
  Chỉ chạy sau khi đã chốt phương pháp, không dùng kết quả này để chỉnh gì thêm.

Mỗi mạng được chấm hai kiểu: đứng một mình, và kết hợp với điều kiện "đang nằm" của bộ
luật (tên có đuôi _lying). Kết quả ghi vào results/<cách chia>/. Thêm --skip cauca để bỏ
CAUCAFall khỏi dữ liệu huấn luyện, kết quả ghi vào results/<cách chia>-no-cauca/.
"""

import argparse
import itertools
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from falldet.dataset import load_all, load_external  # noqa: E402
from falldet.metrics import detect, score  # noqa: E402
from falldet.rules import FallDetector, RuleConfig, State  # noqa: E402
from falldet.sequence import SequenceDetector  # noqa: E402
from falldet.train import Windows, fit, pick_threshold, split_validation, table_of  # noqa: E402

OUT = ROOT / "results"
# Lưới dò ngưỡng của bộ luật: khoảng thời gian (giây) và độ hạ thấp tối thiểu (lần chiều dài cơ thể)
GRID = list(itertools.product((0.2, 0.3, 0.4, 0.6, 0.8, 1.0), (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)))


def make_folds(videos, split: str) -> list[tuple[list, list]]:
    """Danh sách (phần để huấn luyện và chọn ngưỡng, phần để kiểm tra)."""
    if split == "external":
        return [(videos, load_external())]
    if split == "room":
        tests = [[v for v in videos if v.place == p] for p in sorted({v.place for v in videos})]
    else:  # 5 phần, giữ tỷ lệ té/không té của từng nhóm
        tests, i, rng = [[] for _ in range(5)], 0, random.Random(0)
        for key in sorted({(v.group, v.fall is None) for v in videos}):
            stratum = [v for v in videos if (v.group, v.fall is None) == key]
            rng.shuffle(stratum)
            for v in stratum:
                tests[i % 5].append(v)
                i += 1
    folds = []
    for test in tests:
        names = {v.name for v in test}
        folds.append(([v for v in videos if v.name not in names], test))
    return folds


def summarize(results, folds, extra) -> dict:
    """results: tên video -> sự kiện."""
    videos = [v for _, test in folds for v in test]
    pick = lambda vs, level: score(((v, results[v.name]) for v in vs), level)  # noqa: E731
    suspect = pick(videos, State.SUSPECT)
    # Mức FALLEN cần 2 giây nằm yên, nên bỏ các video té hết quá sớm sau khi chạm sàn
    long_enough = [v for v in videos if v.fall is None or v.duration - v.fall[1] >= 2.5]
    confirmed = pick(long_enough, State.FALLEN)
    return dict(
        overall=suspect.row(), confirmed=confirmed.row(),
        places={p: pick([v for v in videos if v.place == p], State.SUSPECT).row() for p in sorted({v.place for v in videos})},
        missed=suspect.missed, false=suspect.false,
        confirmed_missed=confirmed.missed, confirmed_false=confirmed.false, **extra,
    )


def run_rules(folds) -> list[dict]:
    videos = {v.name: v for rest, test in folds for v in rest + test}.values()
    cache = {c: {v.name: detect(v, FallDetector(RuleConfig(drop_window=c[0], min_drop=c[1]))) for v in videos} for c in GRID}
    default = cache[RuleConfig.drop_window, RuleConfig.min_drop]
    tuned, chosen = {}, []
    for rest, test in folds:
        best = max(GRID, key=lambda c: score((v, cache[c][v.name]) for v in rest).f1)
        chosen.append(best)
        tuned |= {v.name: cache[best][v.name] for v in test}
    return [summarize(default, folds, dict(name="rules_default")),
            summarize(tuned, folds, dict(name="rules", chosen=chosen))]


def run_model(kind, folds, data, seed) -> list[dict]:
    results, thresholds = {False: {}, True: {}}, {False: [], True: []}
    for rest, test in folds:
        train, val = split_validation(rest, seed)
        model = fit(kind, data, train, seed)
        table = table_of(model, data)
        model = model.cpu()
        # Chấm bằng đúng detector dùng trong demo, không dùng bản tra bảng
        for lying in (False, True):
            th = pick_threshold(table, val, lying)
            thresholds[lying].append(th)
            results[lying] |= {v.name: detect(v, SequenceDetector(model, th, need_lying=lying)) for v in test}
    return [summarize(results[ly], folds, dict(name=kind + "_lying" * ly, seed=seed, thresholds=thresholds[ly]))
            for ly in (False, True)]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["rules", "gru", "lstm", "tcn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--split", choices=["room", "video", "external"], default="room")
    ap.add_argument("--skip", nargs="+", default=[], help="nhóm dữ liệu không dùng, ví dụ cauca")
    args = ap.parse_args()
    torch.set_num_threads(1)
    device = "cpu"  # mạng rất nhỏ: CPU đủ nhanh và chạy được nhiều tiến trình cùng lúc
    videos = load_all(args.skip)
    count = defaultdict(lambda: [0, 0])
    for v in videos:
        count[v.group][v.fall is None] += 1
    print("Video (té, không té):", dict(count), flush=True)
    data = None
    folds = make_folds(videos, args.split)
    out = OUT / "-no-".join([args.split, *args.skip])
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(k, s) for k in args.kinds for s in (args.seeds if k != "rules" else [None])]
    for kind, seed in jobs:
        t0 = time.time()
        if kind == "rules":
            runs = run_rules(folds)
        else:
            data = data or Windows(videos, device)
            runs = run_model(kind, folds, data, seed)
        (out / (kind if seed is None else f"{kind}-{seed}")).with_suffix(".json").write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
        for r in runs:
            o, c = r["overall"], r["confirmed"]
            print(f"{r['name']:14s} nhạy {o['recall']:.3f}  đặc hiệu {o['specificity']:.3f}  F1 {o['f1']:.3f}  "
                  f"sai {o['alarms']:3d} | xác nhận: nhạy {c['recall']:.3f} F1 {c['f1']:.3f} sai {c['alarms']}", flush=True)
        print(f"  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
