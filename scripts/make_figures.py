"""Vẽ biểu đồ cho báo cáo từ results/*.json, lưu vào report/figures/.

    python scripts/make_figures.py
"""

import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NAMES = {"rules_default": "Luật, ngưỡng gốc", "rules": "Luật, dò ngưỡng", "gru": "GRU", "lstm": "LSTM", "tcn": "TCN",
         "gru_lying": "GRU + đang nằm", "lstm_lying": "LSTM + đang nằm", "tcn_lying": "TCN + đang nằm"}
ROOMS = {"home1": "Nhà 1", "home2": "Nhà 2", "coffee1": "Phòng cà phê 1", "coffee2": "Phòng cà phê 2", "urfall": "UR Fall"}


def load(split: str) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for f in sorted((ROOT / "results" / split).glob("*.json")):
        for r in json.loads(f.read_text(encoding="utf-8")):
            runs.setdefault(r["name"], []).append(r)
    return {n: runs[n] for n in NAMES if n in runs}


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b5b5b5")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def overview(runs):
    """Độ nhạy và độ đặc hiệu, mỗi chấm mờ là một lần chạy, chấm đậm là trung bình."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), sharey=True)
    names = list(runs)[::-1]
    for ax, key, title, color in ((axes[0], "recall", "Độ nhạy (bắt được ca té)", BLUE),
                                  (axes[1], "specificity", "Độ đặc hiệu (không báo nhầm)", ORANGE)):
        for y, n in enumerate(names):
            values = [r["overall"][key] * 100 for r in runs[n]]
            ax.plot([min(values), max(values)], [y, y], color=color, alpha=0.35, linewidth=2)
            if len(values) > 1:
                ax.scatter(values, [y] * len(values), s=22, color=color, alpha=0.35, linewidth=0)
            ax.scatter(mean(values), y, s=70, color=color, edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(f"{mean(values):.0f}%", (mean(values), y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlim(50, 102)
        ax.set_ylim(-0.6, len(names) - 0.3)
        ax.xaxis.set_major_formatter("{x:.0f}%")
        style(ax)
    axes[0].set_yticks(range(len(names)), [NAMES[n] for n in names], color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "tong-quan.png", dpi=200)


def by_room(runs, shown):
    """Độ nhạy theo từng phòng."""
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    rooms = list(ROOMS)[::-1]
    h = 0.25
    for j, (n, color) in enumerate(zip(shown, (BLUE, ORANGE, AQUA))):
        ys = [i + (1 - j) * (h + 0.02) for i in range(len(rooms))]
        xs = [mean(r["groups"][g]["recall"] for r in runs[n]) * 100 for g in rooms]
        ax.barh(ys, xs, height=h, color=color, label=NAMES[n])
        for x, y in zip(xs, ys):
            ax.annotate(f"{x:.0f}%", (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    first = runs[shown[0]][0]["groups"]
    ax.set_yticks(range(len(rooms)), [f"{ROOMS[g]} ({first[g]['tp'] + first[g]['fn']} ca té)" for g in rooms], color=INK)
    ax.set_xlim(0, 108)
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1), fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "theo-phong.png", dpi=200)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load("room")
    overview(runs)
    nets = [n for n in runs if n.endswith("_lying")]
    best = max(nets, key=lambda n: mean(r["overall"]["f1"] for r in runs[n]))
    by_room(runs, ["rules", best.removesuffix("_lying"), best])
    table("Phòng lạ (bỏ ra một phòng)", runs)
    table("Phòng đã biết (5 phần theo video)", load("video"))


def table(title, runs):
    print(title)
    print(f"{'':20s} nhạy   đặc hiệu  F1    sai/giờ trễ  | té ngã: nhạy  video báo nhầm")
    for n, rs in runs.items():
        m = lambda part, key: mean(r[part][key] for r in rs)  # noqa: E731
        print(f"{NAMES[n]:20s} {m('overall', 'recall'):.3f}  {m('overall', 'specificity'):.3f}   {m('overall', 'f1'):.3f} "
              f"{m('overall', 'alarms_per_hour'):7.1f}  {m('overall', 'delay'):.2f} |  {m('confirmed', 'recall'):.3f}  {m('confirmed', 'fp'):.1f}")


if __name__ == "__main__":
    main()
