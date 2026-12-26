"""So sánh bộ luật với GRU, LSTM, TCN theo cách "bỏ ra một phòng".

    python scripts/experiments.py --kinds rules gru lstm tcn --seeds 0 1 2

Lần lượt giữ lại một phòng (hoặc cả bộ UR Fall) để kiểm tra và dùng các phòng còn
lại để huấn luyện, chọn ngưỡng. Nhờ vậy mọi video đều được chấm bởi mô hình chưa
từng thấy căn phòng đó. Mỗi mạng được chấm hai kiểu: đứng một mình, và kết hợp với
điều kiện "đang nằm" của bộ luật (tên có đuôi _lying). Kết quả ghi vào
results/room/. Thêm --split video để chia 5 phần theo video (results/video/).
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
from falldet.dataset import load_all  # noqa: E402
from falldet.metrics import detect, score  # noqa: E402
from falldet.rules import FallDetector, RuleConfig, State  # noqa: E402
from falldet.sequence import SequenceDetector  # noqa: E402
from falldet.train import Windows, fit, pick_threshold, split_validation, table_of  # noqa: E402

OUT = ROOT / "results"
GRID = list(itertools.product((0.6, 0.8, 1.0), (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)))


def make_folds(videos, split: str) -> list[list]:
    """room: mỗi phần là một phòng. video: 5 phần, giữ tỷ lệ té/không té của từng phòng."""
    if split == "room":
        return [[v for v in videos if v.group == g] for g in sorted({v.group for v in videos})]
    folds, i, rng = [[] for _ in range(5)], 0, random.Random(0)
    for key in sorted({(v.group, v.fall is None) for v in videos}):
        stratum = [v for v in videos if (v.group, v.fall is None) == key]
        rng.shuffle(stratum)
        for v in stratum:
            folds[i % 5].append(v)
            i += 1
    return folds


def summarize(results, videos, extra) -> dict:
    """results: tên video -> sự kiện."""
    groups = sorted({v.group for v in videos})
    pick = lambda vs, level: score(((v, results[v.name]) for v in vs), level)  # noqa: E731
    suspect = pick(videos, State.SUSPECT)
    # Mức FALLEN cần 2 giây nằm yên, nên bỏ các video té hết quá sớm sau khi chạm sàn
    long_enough = [v for v in videos if v.fall is None or v.duration - v.fall[1] >= 2.5]
    return dict(
        overall=suspect.row(), confirmed=pick(long_enough, State.FALLEN).row(),
        groups={g: pick([v for v in videos if v.group == g], State.SUSPECT).row() for g in groups},
        missed=suspect.missed, false=suspect.false, **extra,
    )


def run_rules(videos, folds) -> list[dict]:
    cache = {c: {v.name: detect(v, FallDetector(RuleConfig(drop_window=c[0], min_drop=c[1]))) for v in videos} for c in GRID}
    default = (RuleConfig.drop_window, RuleConfig.min_drop)
    tuned, chosen = {}, []
    for test in folds:
        names = {v.name for v in test}
        train = [v for v in videos if v.name not in names]
        best = max(GRID, key=lambda c: score((v, cache[c][v.name]) for v in train).f1)
        chosen.append(best)
        tuned |= {n: cache[best][n] for n in names}
    return [summarize(cache[default], videos, dict(name="rules_default")),
            summarize(tuned, videos, dict(name="rules", chosen=chosen))]


def run_model(kind, videos, folds, data, seed) -> list[dict]:
    results, thresholds = {False: {}, True: {}}, {False: [], True: []}
    for test in folds:
        names = {v.name for v in test}
        rest = [v for v in videos if v.name not in names]
        train, val = split_validation(rest, seed)
        model = fit(kind, data, train, seed)
        table = table_of(model, data)
        model = model.cpu()
        # Chấm bằng đúng detector dùng trong demo, không dùng bản tra bảng
        for lying in (False, True):
            th = pick_threshold(table, val, lying)
            thresholds[lying].append(th)
            results[lying] |= {v.name: detect(v, SequenceDetector(model, th, need_lying=lying)) for v in test}
    return [summarize(results[ly], videos, dict(name=kind + "_lying" * ly, seed=seed, thresholds=thresholds[ly]))
            for ly in (False, True)]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["rules", "gru", "lstm", "tcn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--split", choices=["room", "video"], default="room",
                    help="room: phòng lạ; video: phòng đã có trong dữ liệu huấn luyện")
    args = ap.parse_args()
    torch.set_num_threads(1)
    device = "cpu"  # mạng rất nhỏ: CPU đủ nhanh và chạy được nhiều tiến trình cùng lúc
    videos = load_all()
    count = defaultdict(lambda: [0, 0])
    for v in videos:
        count[v.group][v.fall is None] += 1
    print("Video (té, không té):", dict(count), flush=True)
    data = None
    folds = make_folds(videos, args.split)
    out = OUT / args.split
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(k, s) for k in args.kinds for s in (args.seeds if k != "rules" else [None])]
    for kind, seed in jobs:
        t0 = time.time()
        if kind == "rules":
            runs = run_rules(videos, folds)
        else:
            data = data or Windows(videos, device)
            runs = run_model(kind, videos, folds, data, seed)
        (out / (kind if seed is None else f"{kind}-{seed}")).with_suffix(".json").write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
        for r in runs:
            o, c = r["overall"], r["confirmed"]
            print(f"{r['name']:14s} nhạy {o['recall']:.3f}  đặc hiệu {o['specificity']:.3f}  F1 {o['f1']:.3f}  "
                  f"sai {o['alarms']:3d} | xác nhận: nhạy {c['recall']:.3f} F1 {c['f1']:.3f} sai {c['alarms']}", flush=True)
        print(f"  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
