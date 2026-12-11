"""figures4papers-compatible plotting helpers for this project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "gray": "#767676",
    "dark": "#272727",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}

METHOD_COLORS = {
    "Fixed-Time": PALETTE["neutral"],
    "Dueling-DQN": PALETTE["red_strong"],
    "IPPO": PALETTE["red_2"],
    "QMIX": PALETTE["green_3"],
    "MAPPO": PALETTE["blue_secondary"],
    "BetterMAPPO": PALETTE["blue_main"],
    "BetterMAPPO (Full)": PALETTE["blue_main"],
    "BetterMAPPO w/o Priority": PALETTE["green_2"],
    "BetterMAPPO w/o DQN": PALETTE["red_2"],
    "MAPPO (Baseline)": PALETTE["neutral"],
}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 10
    axes_linewidth: float = 1.2
    use_tex: bool = False


def apply_publication_style(style: FigureStyle | None = None) -> None:
    style = style or FigureStyle()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial", "Helvetica", "Noto Sans CJK SC", "DejaVu Sans"
            ],
            "font.size": style.font_size,
            "axes.linewidth": style.axes_linewidth,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": PALETTE["dark"],
            "xtick.color": PALETTE["dark"],
            "ytick.color": PALETTE["dark"],
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.usetex": style.use_tex,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel_label(ax, label: str) -> None:
    ax.text(-0.13, 1.08, label, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", ha="left")


def finalize_figure(fig, output_base: Path, dpi: int = 300) -> list[Path]:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.2)
    outputs = []
    for suffix in ("pdf", "png"):
        path = output_base.with_suffix(f".{suffix}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
        outputs.append(path)
    plt.close(fig)
    return outputs


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) < 2:
        return values.copy()
    window = min(window, len(values))
    kernel = np.ones(window) / window
    smoothed = np.convolve(values, kernel, mode="valid")
    prefix = np.full(window - 1, np.nan)
    return np.concatenate([prefix, smoothed])
