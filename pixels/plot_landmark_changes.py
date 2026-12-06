"""Draw per-landmark changes and time-clustered resampling intervals."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(summary, destination):
    with summary.open(newline="") as source:
        rows = {r["metric"]: r for r in csv.DictReader(source)
                if r["condition"] == "palm_mask" and r["reference"] == "unaltered"}
    names = [("six_landmark_mean", "Six-point mean"), ("wrist", "Wrist"),
             ("thumb_tip", "Thumb tip"), ("index_tip", "Index tip"),
             ("middle_tip", "Middle tip"), ("ring_tip", "Ring tip"), ("little_tip", "Little tip")]
    with plt.rc_context({"font.size": 8.2, "font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, (table, forest) = plt.subplots(1, 2, figsize=(6.35, 1.93),
            gridspec_kw={"width_ratios": [1.03, 1.0]}, sharey=True)
        fig.subplots_adjust(left=.01, right=.985, top=.86, bottom=.24, wspace=.05)
        for k, label in [(0, "Statistic"), (.59, "Original"), (.87, "Masked")]:
            table.text(k, 7.2, label, ha="left" if k == 0 else "center",
                       weight="bold", va="center")
        for j, (key, label) in enumerate(names):
            y = 6-j
            r = rows[key]
            weight = "bold" if j == 0 else "normal"
            color = "#24665d" if key == "six_landmark_mean" else "#343b43"
            table.text(0, y, label, va="center", fontweight=weight)
            for x, column in [(.59,"median_reference_px"), (.87,"median_condition_px")]:
                table.text(x, y, f"{float(r[column]):.1f}", ha="center", va="center")
            diff = float(r["difference_px"])
            low, high = float(r["lower95_block1_px"]), float(r["upper95_block1_px"])
            forest.errorbar(diff, y, xerr=[[diff-low], [high-diff]], fmt="o",
                            color=color, lw=1.2, ms=3.4, capsize=1.8)
        forest.axvline(0, lw=.8, color="#555b62", ls=":")
        forest.set_xlim(-16, 3.8)
        forest.set_xticks([-15,-10,-5,0])
        forest.set_ylim(-.5,6.7)
        forest.set_yticks([])
        forest.set_title("Masked minus original", loc="center", fontsize=8.2, fontweight="bold")
        forest.set_xlabel("Change in crop pixels", fontsize=8)
        forest.tick_params(axis="x", length=2.5, labelsize=7.8)
        for side in ("top","right","left"):
            forest.spines[side].set_visible(False)
        forest.spines["bottom"].set_color("#a9b0b4")
        table.set_xlim(0,1)
        table.set_axis_off()
        fig.savefig(destination, dpi=220, bbox_inches="tight", pad_inches=.035)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(args.summary, args.destination)
