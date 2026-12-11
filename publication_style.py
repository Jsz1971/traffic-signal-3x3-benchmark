"""Publication plotting style used by the release evaluation scripts."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib as mpl


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "dark": "#272727",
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
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Noto Sans CJK SC", "DejaVu Sans"],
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
    })
