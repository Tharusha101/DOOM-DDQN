"""Render the training-reward curve from the per-epoch CSV log.

Usage:
    python plot.py            # reads C.LOG_PATH, writes light + dark PNGs
    python plot.py --dark     # dark theme only

Called automatically at the end of train.py, but also standalone so you can
re-plot mid-run (the CSV is appended every epoch, so a partial log still plots).
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: never needs a display
import matplotlib.pyplot as plt

import config as C

# --- validated, colorblind-safe palette (dataviz skill reference instance) ---
THEMES = {
    "light": {
        "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e",
        "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7",
        "test": "#2a78d6", "train": "#eb6834", "loss": "#4a3aa7",
    },
    "dark": {
        "surface": "#1a1a19", "ink": "#ffffff", "ink2": "#c3c2b7",
        "muted": "#898781", "grid": "#2c2c2a", "axis": "#383835",
        "test": "#3987e5", "train": "#d95926", "loss": "#9085e9",
    },
}


def _read_log(csv_path: Path):
    """Return parallel lists of epoch, train reward, test reward, loss."""
    epochs, train, test, loss = [], [], [], []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            train.append(float(row["train_reward"]))
            test.append(float(row["test_reward"]))
            loss.append(float(row["loss"]))
    return epochs, train, test, loss


def plot_training_curve(
    csv_path: Path | None = None,
    out_path: Path | None = None,
    theme: str = "light",
) -> Path:
    """Render a two-panel reward/loss curve from the CSV log. Returns the PNG path."""
    csv_path = csv_path or C.LOG_PATH
    out_path = out_path or C.CURVE_PATH
    t = THEMES[theme]

    epochs, train, test, loss = _read_log(csv_path)

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "figure.facecolor": t["surface"],
        "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"],
    })

    fig, (ax_r, ax_l) = plt.subplots(
        2, 1, figsize=(8, 6.2), sharex=True,
        gridspec_kw={"height_ratios": [3, 2], "hspace": 0.16},
    )

    # -- reward panel: two series (test = headline, train = exploration on) --
    ax_r.plot(epochs, train, color=t["train"], lw=2, marker="o", ms=4,
              alpha=0.8, label="train (exploration on)")
    ax_r.plot(epochs, test, color=t["test"], lw=2.4, marker="o", ms=5,
              label="test (greedy)")
    # one selective direct label on the final greedy score — the headline number
    ax_r.annotate(
        f"{test[-1]:+.0f}",
        xy=(epochs[-1], test[-1]),
        xytext=(6, 0), textcoords="offset points",
        va="center", ha="left", color=t["test"], fontsize=11, fontweight="bold",
    )
    ax_r.set_ylabel("episode reward", color=t["ink2"], fontsize=10)
    ax_r.set_title(
        f"DQN on ViZDoom «{C.SCENARIO}» — learning to play from raw pixels",
        color=t["ink"], fontsize=13, fontweight="bold", loc="left", pad=12,
    )
    leg = ax_r.legend(
        loc="lower right", frameon=False, fontsize=9,
        labelcolor=t["ink2"], handlelength=1.6,
    )

    # -- loss panel: single series --
    ax_l.plot(epochs, loss, color=t["loss"], lw=2, marker="o", ms=4)
    ax_l.set_ylabel("TD loss (Huber)", color=t["ink2"], fontsize=10)
    ax_l.set_xlabel("epoch", color=t["ink2"], fontsize=10)

    # -- shared chrome: recessive grid, no top/right spines --
    for ax in (ax_r, ax_l):
        ax.grid(axis="y", color=t["grid"], lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["axis"])
        ax.tick_params(colors=t["muted"], labelsize=9)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(t["ink2"])

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(theme: str) -> None:
    themes = [theme] if theme else ["light", "dark"]
    for th in themes:
        out = C.CURVE_PATH if th == "light" else C.CURVE_PATH.with_name(
            C.CURVE_PATH.stem + "_dark" + C.CURVE_PATH.suffix
        )
        path = plot_training_curve(out_path=out, theme=th)
        print(f"{th:>5} curve -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dark", action="store_true", help="dark theme only")
    parser.add_argument("--light", action="store_true", help="light theme only")
    args = parser.parse_args()
    theme = "dark" if args.dark else "light" if args.light else ""
    main(theme)
