"""Rebuild Fig. 1 at final column size from the committed event-study table.

The wide two-panel source figure is legible on screen but its labels fall to
about 5 pt when scaled into a 3.4 in column. This version keeps the pace panel
(the series the text discusses), draws it at the printed size, and leaves the
spin estimates to Table IV.

Usage:
    python paper/make_fig1.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EVENTS = ROOT / "models" / "pitch_dynamics" / "wear_new_ball_event.csv"
OUTPUT = Path(__file__).resolve().parent / "figures" / "fig1_new_ball.png"

CENTRES = {
    "72_73": 73,
    "74_75": 75,
    "76_77": 77,
    "80_81": 81,
    "82_83": 83,
    "84_85": 85,
    "86_87": 87,
}


def main() -> None:
    table = pd.read_csv(EVENTS)
    table = table[
        table["outcome"].eq("dot")
        & table["style"].eq("pace")
        & table["term"].ne("wickets_before")
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
        }
    )
    figure, axis = plt.subplots(figsize=(3.45, 2.35), dpi=600)

    for sample, colour, marker, label in (
        ("all_deliveries", "#8c8c8c", "s", "All deliveries"),
        ("within_bowler", "#1f4e79", "o", "Same bowler, same innings"),
    ):
        subset = table[table["sample"].eq(sample)]
        xs, ys, lows, highs = [79.0], [0.0], [0.0], [0.0]
        for _, row in subset.iterrows():
            xs.append(CENTRES[row["term"]])
            ys.append(row["coefficient"])
            lows.append(row["coefficient"] - 1.96 * row["std_error"])
            highs.append(row["coefficient"] + 1.96 * row["std_error"])
        order = np.argsort(xs)
        xs = np.asarray(xs)[order]
        ys = np.asarray(ys)[order]
        axis.plot(
            xs,
            ys,
            marker=marker,
            markersize=4,
            linewidth=1.2,
            color=colour,
            label=label,
        )
        axis.fill_between(
            xs,
            np.asarray(lows)[order],
            np.asarray(highs)[order],
            color=colour,
            alpha=0.18,
            linewidth=0,
        )

    axis.axvline(80, color="#b22222", linestyle="--", linewidth=1.0)
    axis.axhline(0, color="black", linewidth=0.6)
    axis.set_xlim(71.5, 87.5)
    axis.set_ylim(-0.09, 0.055)
    axis.set_xticks([72, 76, 80, 84, 88])
    axis.set_yticks([-0.08, -0.04, 0.00, 0.04])
    axis.set_xlabel("Over")
    axis.set_ylabel("Change in dot share\nvs overs 78-79")
    axis.grid(alpha=0.25, linewidth=0.5)
    axis.legend(
        frameon=False,
        loc="lower left",
        fontsize=6.5,
        handlelength=1.8,
        borderpad=0.2,
        labelspacing=0.3,
    )
    figure.tight_layout(pad=0.3)
    figure.savefig(OUTPUT, dpi=600, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
