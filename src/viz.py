"""Style biểu đồ thống nhất cho toàn bộ báo cáo."""
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# bảng màu phân loại (thứ tự cố định) và màu chữ
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE = SERIES[0], SERIES[1]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = "Blues"


def setup():
    sns.set_theme(style="whitegrid", rc={
        "figure.dpi": 110, "savefig.dpi": 200, "figure.figsize": (9, 4.5),
        "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT2, "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.titlecolor": TEXT, "axes.labelsize": 10,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "font.family": "DejaVu Sans", "lines.linewidth": 2,
    })
    sns.set_palette(SERIES)


def save(fig, name: str):
    """Lưu hình vào reports/figures/<name>.png"""
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")


def thousands(ax, axis="y"):
    """Định dạng trục số kiểu 1.000.000"""
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    f = FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", "."))
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_formatter(f)
    if axis == "x":  # trục ngang hẹp -> ít mốc để nhãn không chồng nhau
        a.set_major_locator(MaxNLocator(4))
