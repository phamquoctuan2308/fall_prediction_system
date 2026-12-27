"""Khoảng tin cậy và kiểm định thống kê cho kết quả trong results/.

    python scripts/significance.py

So sánh "TCN + đang nằm" với GRU, LSTM (cũng kết hợp "đang nằm") và với bộ luật dò ngưỡng,
trên cùng các video:
- khoảng tin cậy 95% bằng bootstrap theo video (mạng lấy trung bình các lần huấn luyện);
- kiểm định McNemar cho từng lần huấn luyện (hai mạng thì ghép theo cùng hạt giống).
Cả hai coi mỗi video là một mẫu độc lập. Thực tế nhiều video chung người diễn và chung
phòng, nên khoảng tin cậy thật có thể rộng hơn.
"""

import json
import sys
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SPLITS = {"video": "Phòng đã biết", "room": "Phòng lạ", "external": "Bộ độc lập GMDCSA-24"}
METRICS = {"recall": "độ nhạy", "specificity": "độ đặc hiệu", "precision": "precision", "accuracy": "accuracy", "f1": "F1"}
OTHERS = {"gru_lying": "GRU + đang nằm", "lstm_lying": "LSTM + đang nằm", "rules": "bộ luật dò ngưỡng"}


def load(split: str, name: str) -> list[dict]:
    files = sorted((ROOT / "results" / split).glob("*.json"))
    return [r for f in files for r in json.loads(f.read_text(encoding="utf-8")) if r["name"] == name]


def correct(runs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Hai bảng (lần chạy, video) đúng/sai: video té và video sinh hoạt.

    Chỉ những video có ít nhất một lần chạy làm sai mới cần tên; số còn lại đều đúng.
    """
    tables = []
    for wrong, total in (("missed", runs[0]["overall"]["tp"] + runs[0]["overall"]["fn"]),
                         ("false", runs[0]["overall"]["fp"] + runs[0]["overall"]["tn"])):
        names = sorted({n for r in runs for n in r[wrong]})
        ok = np.ones((len(runs), total), bool)
        for i, r in enumerate(runs):
            for n in r[wrong]:
                ok[i, names.index(n)] = False
        tables.append(ok)
    return tables[0], tables[1]


def metrics(falls: np.ndarray, others: np.ndarray) -> dict[str, np.ndarray]:
    tp, fp = falls.sum(-1), (~others).sum(-1)
    n, m = falls.shape[-1], others.shape[-1]
    return {"recall": tp / n, "specificity": 1 - fp / m, "precision": tp / np.maximum(tp + fp, 1),
            "accuracy": (tp + m - fp) / (n + m), "f1": 2 * tp / (tp + fp + n)}


def mcnemar(a: np.ndarray, b: np.ndarray) -> float:
    """Trị p hai phía (tính chính xác) cho hai dãy đúng/sai trên cùng các video."""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0


def compare(net: list[dict], base: list[dict], rounds: int = 10000) -> dict:
    """Chênh lệch net - base; mỗi bên là các lần huấn luyện của một phương pháp (bộ luật chỉ có một)."""
    falls, others = correct([*base, *net])
    k = len(base)
    rng = np.random.default_rng(0)
    pick_f = rng.integers(0, falls.shape[1], (rounds, falls.shape[1]))
    pick_o = rng.integers(0, others.shape[1], (rounds, others.shape[1]))
    boot = [metrics(f[pick_f], o[pick_o]) for f, o in zip(falls, others)]
    real = metrics(falls, others)
    out = {}
    for key in METRICS:
        bases, nets = (np.mean([b[key] for b in part], 0) for part in (boot[:k], boot[k:]))
        out[key] = {"net": real[key][k:].mean(), "base": real[key][:k].mean(),
                    "net_ci": np.percentile(nets, [2.5, 97.5]).tolist(),
                    "base_ci": np.percentile(bases, [2.5, 97.5]).tolist(),
                    "diff_ci": np.percentile(nets - bases, [2.5, 97.5]).tolist()}
    both = np.concatenate([falls, others], 1)
    out["mcnemar"] = [mcnemar(both[k + i], both[i % k]) for i in range(len(net))]
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for split, title in SPLITS.items():
        net = load(split, "tcn_lying")
        for name, label_base in OTHERS.items():
            base = load(split, name)
            if not net or not base:
                continue
            result = compare(net, base)
            print(f"{title}: TCN + đang nằm so với {label_base}")
            for key, label in METRICS.items():
                m = result[key]
                print(f"  {label:12s} TCN {m['net']:.3f} [{m['net_ci'][0]:.3f}; {m['net_ci'][1]:.3f}]   "
                      f"đối chiếu {m['base']:.3f} [{m['base_ci'][0]:.3f}; {m['base_ci'][1]:.3f}]   "
                      f"chênh {m['net'] - m['base']:+.3f} [{m['diff_ci'][0]:+.3f}; {m['diff_ci'][1]:+.3f}]")
            print("  McNemar p =", ", ".join(f"{p:.4f}" for p in result["mcnemar"]))


if __name__ == "__main__":
    main()
