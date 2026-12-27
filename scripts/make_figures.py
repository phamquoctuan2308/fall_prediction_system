"""Vẽ sơ đồ và biểu đồ cho báo cáo từ results/, lưu vào report/figures/, in các bảng số và tên video bị sai.

    python scripts/make_figures.py
"""

import json
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, VIOLET, GOOD, WARNING, CRITICAL = "#257de0", "#f47230", "#6a4ce2", "#0aac23", "#fbb315", "#dc3c3d"
NAMES = {"rules_default": "Luật, ngưỡng gốc", "rules": "Luật, dò ngưỡng", "gru": "GRU", "lstm": "LSTM", "tcn": "TCN",
         "gru_lying": "GRU + đang nằm", "lstm_lying": "LSTM + đang nằm", "tcn_lying": "TCN + đang nằm"}
PLACES = {"home": "Nhà (Le2i)", "coffee": "Phòng cà phê (Le2i)", "urfall": "UR Fall", "cauca": "CAUCAFall",
          "gmdcsa24": "GMDCSA-24"}
# Các mạng được so sánh trong báo cáo, đều kết hợp điều kiện "đang nằm" nên hình chỉ ghi tên mạng
NETS = {"gru_lying": VIOLET, "lstm_lying": ORANGE, "tcn_lying": BLUE}
SHORT = {"gru_lying": "GRU", "lstm_lying": "LSTM", "tcn_lying": "TCN"}


def load(split: str) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for f in sorted((ROOT / "results" / split).glob("*.json")):
        for r in json.loads(f.read_text(encoding="utf-8")):
            runs.setdefault(r["name"], []).append(r)
    return {n: runs[n] for n in NAMES if n in runs}


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def system():
    """Sơ đồ hệ thống. Đơn vị tọa độ là 1/100 inch, đúng bằng cỡ in trong báo cáo."""
    fig = plt.figure(figsize=(6.3, 4.05))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 630), ylim=(0, 405))
    ax.axis("off")

    def box(x, y, w, h, color, title, sub="", number=None):
        shape = dict(boxstyle="round,pad=0,rounding_size=7")
        ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor=color, alpha=0.2, linewidth=0, **shape))
        ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor="none", edgecolor=color, linewidth=1.6, **shape))
        ax.text(x + w / 2, y + h - 15 if sub else y + h / 2, title, ha="center", va="center", fontsize=9.5, weight="bold", color=INK)
        if sub:
            ax.text(x + w / 2, y + (h - 22) / 2, sub, ha="center", va="center", fontsize=8, color=INK, linespacing=1.25)
        if number:
            ax.text(x + 2, y + h, str(number), ha="center", va="center", fontsize=7.5, weight="bold", color="white",
                    bbox=dict(boxstyle="circle,pad=0.25", facecolor=INK, linewidth=0))

    def arrow(*points):
        xs, ys = zip(*points)
        ax.plot(xs[:-1], ys[:-1], color=INK, linewidth=1.2, solid_capstyle="butt")
        ax.annotate("", points[-1], points[-2], arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.2, shrinkA=0, shrinkB=0))

    def note(x, y, text, **kw):
        ax.text(x, y, text, fontsize=8, color=INK, linespacing=1.25, **{"ha": "center", "va": "center", **kw})

    ax.text(15, 390, "Nghi té được báo ngay khi ngã, té ngã được báo khi 2 giây sau vẫn nằm", fontsize=10.5, weight="bold", color=INK, va="center")
    steps = [("#8a8a8a", "Camera, video", "từng khung hình"), (BLUE, "YOLO11s-pose", "khung bao và 17 điểm\nkhớp của từng người"),
             (BLUE, "ByteTrack", "gắn số thứ tự để\ntheo dõi từng người"), (VIOLET, "Mạng TCN", "chấm điểm 2 giây gần\nnhất, 15 lần mỗi giây")]
    for i, (color, title, sub) in enumerate(steps):
        x = 15 + i * 156
        box(x, 298, 132, 62, color, title, sub, i + 1)
        if i:
            arrow((x - 24, 329), (x, 329))

    ax.add_patch(FancyBboxPatch((15, 78), 600, 178, boxstyle="round,pad=0,rounding_size=7", facecolor="#f6f6f6", edgecolor="#c2c2c2", linewidth=1))
    ax.text(27, 242, "Trạng thái của từng người", fontsize=8.5, weight="bold", color=INK, va="center")
    arrow((549, 298), (549, 276), (214, 276), (214, 219))
    ax.text(381, 285, "điểm vượt ngưỡng hai lần liền: vừa ngã", fontsize=8, color=INK, ha="center", va="center")
    for x, color, title, sub in ((30, GOOD, "BÌNH THƯỜNG", "không báo"), (262, WARNING, "NGHI TÉ", "cảnh báo mức 1"),
                                 (478, CRITICAL, "TÉ NGÃ", "cảnh báo mức 2")):
        box(x, 152, 122, 48, color, title, sub)
    arrow((152, 176), (262, 176))
    note(207, 199, "vừa ngã và\nđang nằm (a)")
    arrow((384, 176), (478, 176))
    note(431, 199, "2 giây sau\nvẫn nằm (b)")
    ax.plot([539, 539], [152, 118], color=INK, linewidth=1.2)
    ax.plot([323, 323], [152, 118], color=INK, linewidth=1.2)
    arrow((539, 118), (91, 118), (91, 152))
    note(207, 107, "đã dậy liên tục 1 giây: hủy cảnh báo")

    note(15, 62, "(a) Thân nghiêng quá 55°, hoặc khung bao rộng hơn 1,2 lần cao, hoặc vừa mất dấu chưa quá 0,8 giây.", ha="left")
    note(15, 46, "(b) Nằm trong ít nhất 70% số khung hình, hoặc mất dấu từ 1 giây mà chưa thấy đứng dậy.", ha="left")
    x = 15
    for color, text in (("#8a8a8a", "đầu vào"), (BLUE, "tìm và theo dõi người"), (VIOLET, "nhận ra cú ngã (hoặc dùng bộ luật)"),
                        (GOOD, "chưa thấy ngã"), (WARNING, "cần chú ý"), (CRITICAL, "cần giúp")):
        ax.add_patch(Rectangle((x, 16), 9, 9, facecolor=color, alpha=0.45, edgecolor=color, linewidth=1))
        label = ax.text(x + 13, 20, text, fontsize=7.5, color=MUTED, va="center")
        x = label.get_window_extent(fig.canvas.get_renderer()).x1 / fig.dpi * 100 + 12
    fig.savefig(OUT / "so-do.png", dpi=300)


def overview(runs):
    """Độ nhạy và độ đặc hiệu, mỗi chấm mờ là một lần chạy, chấm đậm là trung bình."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.3), sharey=True)
    names = list(NETS)[::-1]
    for ax, key, title, color in ((axes[0], "recall", "Độ nhạy (bắt được ca té)", BLUE),
                                  (axes[1], "specificity", "Độ đặc hiệu (không báo nhầm)", ORANGE)):
        for y, n in enumerate(names):
            values = [r["overall"][key] * 100 for r in runs[n]]
            ax.plot([min(values), max(values)], [y, y], color=color, alpha=0.35, linewidth=2)
            if len(values) > 1:
                ax.scatter(values, [y] * len(values), s=22, color=color, alpha=0.35, linewidth=0)
            ax.scatter(mean(values), y, s=70, color=color, edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(f"{mean(values):.1f}%".replace(".", ","), (mean(values), y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlim(75, 100)
        ax.set_ylim(-0.5, len(names) - 0.4)
        ax.xaxis.set_major_formatter("{x:.0f}%")
        style(ax)
    axes[0].set_yticks(range(len(names)), [SHORT[n] for n in names], color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "tong-quan.png", dpi=200)


def by_place(room, external, shown=tuple(NETS)):
    """Từng nơi lạ, kể cả bộ độc lập: tỷ lệ bắt được ca té và tỷ lệ video sinh hoạt không báo nhầm."""
    rows = [(p, room) for p in PLACES if p in room[shown[0]][0]["places"]] + [("gmdcsa24", external)] * bool(external)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 0.78 * len(rows) + 0.9), sharey=True)
    for ax, key, title, (a, b) in ((axes[0], "recall", "Độ nhạy (bắt được ca té)", ("tp", "fn")),
                                   (axes[1], "specificity", "Độ đặc hiệu (không báo nhầm)", ("tn", "fp"))):
        for i, (place, runs) in enumerate(rows[::-1]):
            for n, y in zip(shown, (i + 0.27, i, i - 0.27)):
                cells = [r["places"][place] for r in runs[n]]
                x = mean(c[key] for c in cells) * 100
                ax.barh(y, x, height=0.24, color=NETS[n], label=SHORT[n] if i == 0 else None)
                hit = f"{mean(c[a] for c in cells):.1f}".removesuffix(".0").replace(".", ",")
                ax.annotate(f"{x:.0f}% ({hit}/{cells[0][a] + cells[0][b]})", (x, y), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlim(0, 132)
        ax.set_xticks(range(0, 101, 25))
        ax.xaxis.set_major_formatter("{x:.0f}%")
        style(ax)
    axes[0].set_yticks(range(len(rows)), [PLACES[p] for p, _ in rows[::-1]], color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "theo-phong.png", dpi=200)


def confusion(splits):
    """Ma trận nhầm lẫn của ba mạng (cột) ở ba cách kiểm tra (hàng), trung bình các lần huấn luyện."""
    rows = {"video": "Phòng đã biết", "room": "Phòng lạ", "external": "Bộ độc lập"}
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.6))
    for i, (split, title) in enumerate(rows.items()):
        for j, n in enumerate(NETS):
            ax, cells = axes[i, j], [r["overall"] for r in splits[split][n]]
            for y, (keys, label) in enumerate(((("tp", "fn"), "Té"), (("fp", "tn"), "Không té"))):
                total = sum(cells[0][k] for k in keys)
                for x, k in enumerate(keys):
                    value = mean(c[k] for c in cells)
                    color = BLUE if k in ("tp", "tn") else ORANGE  # xanh: đúng, cam: sai
                    ax.add_patch(Rectangle((x, 1 - y), 1, 1, facecolor=color, alpha=0.12 + 0.5 * value / total, linewidth=0))
                    count = f"{value:.1f}".removesuffix(".0").replace(".", ",")
                    ax.text(x + 0.5, 1.58 - y, count, ha="center", va="center", fontsize=13, weight="bold", color=INK)
                    share = f"{100 * value / total:.1f}%".replace(".", ",")
                    ax.text(x + 0.5, 1.26 - y, f"{k.upper()} · {share}", ha="center", va="center", fontsize=8, color=INK)
            ax.axhline(1, color="white", linewidth=2)
            ax.axvline(1, color="white", linewidth=2)
            ax.set(xlim=(0, 2), ylim=(0, 2))
            ax.set_xticks([0.5, 1.5], ["Báo té", "Không báo"] if i == 2 else ["", ""], color=INK, fontsize=9)
            ax.set_yticks([1.5, 0.5], ["Té", "Không té"] if j == 0 else ["", ""], color=INK, fontsize=9)
            ax.tick_params(length=0)
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(SHORT[n], fontsize=10.5, weight="bold", color=INK, pad=8)
            if j == 0:
                ax.set_ylabel(title, fontsize=10.5, weight="bold", color=INK, labelpad=8)
    fig.supxlabel("Kết quả của hệ thống", fontsize=9.5, color=MUTED)
    fig.supylabel("Thực tế", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "ma-tran-nham-lan.png", dpi=200)


def table(title, runs):
    print(title)
    print(f"{'':18s} {'nhạy':>12s} {'đặc hiệu':>12s} {'precision':>12s} {'accuracy':>12s} {'F1':>15s} {'sai/giờ':>8s} {'trễ':>5s} | té ngã: nhạy, video báo nhầm, trễ")
    for n, rs in runs.items():
        for r in rs:
            for part in (r["overall"], r["confirmed"]):
                part["accuracy"] = (part["tp"] + part["tn"]) / sum(part[k] for k in ("tp", "fn", "fp", "tn"))

        def cell(part, key, scale=100, digits=1):
            v = [r[part][key] * scale for r in rs]
            return f"{mean(v):.{digits}f}" + (f" ± {stdev(v):.{digits}f}" if len(v) > 1 else "")
        print(f"{NAMES[n]:18s} {cell('overall', 'recall'):>12s} {cell('overall', 'specificity'):>12s} "
              f"{cell('overall', 'precision'):>12s} {cell('overall', 'accuracy'):>12s} {cell('overall', 'f1', 1, 3):>15s} "
              f"{mean(r['overall']['alarms_per_hour'] for r in rs):8.1f} {mean(r['overall']['delay'] for r in rs):5.2f} |  "
              f"{cell('confirmed', 'recall'):>12s}  {cell('confirmed', 'fp', 1)}/{rs[0]['confirmed']['fp'] + rs[0]['confirmed']['tn']}  "
              f"{mean(r['confirmed']['delay'] for r in rs):.1f}")


def repeated_errors(title, runs):
    """Những video mà lần huấn luyện nào cũng làm sai ở mức "nghi té" (mục 2.6.8 của báo cáo)."""
    for key, label in (("missed", "bỏ sót"), ("false", "báo nhầm")):
        names = sorted(set.intersection(*(set(r[key]) for r in runs)))
        print(f"{title}, {label} cả {len(runs)} lần ({len(names)}): {', '.join(names)}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    OUT.mkdir(parents=True, exist_ok=True)
    system()
    splits = {s: load(s) for s in ("room", "video", "external", "room-no-cauca", "external-no-cauca")}
    if splits["room"]:
        overview(splits["room"])
        by_place(splits["room"], splits["external"])
    if all(n in splits[s] for s in ("video", "room", "external") for n in NETS):
        confusion(splits)
    for split, title in (("room", "Phòng lạ (bỏ ra một nơi)"), ("video", "Phòng đã biết (5 phần theo video)"),
                         ("external", "Bộ độc lập GMDCSA-24"), ("room-no-cauca", "Phòng lạ, không dùng CAUCAFall"),
                         ("external-no-cauca", "GMDCSA-24, không huấn luyện với CAUCAFall")):
        if splits[split]:
            table(title, splits[split])
    print("TCN + đang nằm, video sai ở mọi lần huấn luyện")
    for split, title in (("video", "Phòng đã biết"), ("room", "Phòng lạ"), ("external", "Bộ độc lập")):
        if "tcn_lying" in splits[split]:
            repeated_errors(title, splits[split]["tcn_lying"])


if __name__ == "__main__":
    main()
