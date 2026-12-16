"""One square per paired event. Color encodes which model recovered the identity."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def main():
    folder = Path(__file__).parent / "evidence"
    with (folder / "events.csv").open() as f:
        events = [
            r
            for r in csv.DictReader(f)
            if r["scoreable"] == "1" and "not_tracked_before" not in (r["SAM3"], r["SAM3.1"])
        ]
    # Preserve the event order of the ledger; don't suggest these are independent draws.
    labels = ["Both kept the ID", "Only SAM 3", "Only SAM 3.1", "Neither"]
    colors = ["#627d9c", "#4ae2b5", "#ffad58", "#d8e2ec"]
    codes = [2 * (r["SAM3"] != "kept") + (r["SAM3.1"] != "kept") for r in events]
    fig = plt.figure(figsize=(11, 4.1), facecolor="#101d30")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 110), ylim=(0, 41))
    ax.axis("off")
    ax.text(4, 36, "MOTS20    /    PEDESTRIAN TRACKING", color="#4ae2b5", fontsize=10, weight="bold")
    ax.text(4, 30, "Who kept the same ID after occlusion?", color="white", fontsize=21, weight="bold")
    for i, code in enumerate(codes):
        x, y = i % 29, i // 29
        ax.add_patch(
            FancyBboxPatch(
                (4 + 2.33 * x, 24 - 2.33 * y),
                1.82,
                1.82,
                boxstyle="round,pad=0,rounding_size=0.35",
                linewidth=0,
                facecolor=colors[code],
            )
        )
    for i, label in enumerate(labels):
        y = 24.8 - 4 * i
        ax.text(
            80, y, str(codes.count(i)), color=colors[i], va="center", ha="right", fontsize=15, weight="bold"
        )
        ax.text(82, y, label, color="white", va="center", fontsize=12)
    ax.text(
        4,
        6.7,
        f"{len(events)} occlusions  ·  one square per event tracked beforehand by both models",
        color="white",
        fontsize=12,
    )
    ax.text(
        4,
        3,
        "Four videos   /   Ground-truth masks available before and after each occlusion",
        color="#a8bdd3",
        fontsize=10,
    )
    fig.savefig(folder / "paired.png", dpi=160)


if __name__ == "__main__":
    main()
