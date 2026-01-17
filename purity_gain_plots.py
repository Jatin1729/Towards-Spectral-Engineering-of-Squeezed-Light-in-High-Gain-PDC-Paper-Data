# -*- coding: utf-8 -*-
"""
Plot spectral purity vs gain(dB) for three dispersion configurations
(θ = 0°, 45°, -11°) plus an inset zoom for θ = 0° and 45°.

Expects text files of the form:

    Power P=...: Max J2 = ... : Gain = ... : Photon_Numbers = ... : Purity = ...

as written by the simulation code.

Directory layout and file names below are examples and should be adapted
to match your actual data on disk.
"""

import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns

# =========================================================
# 1. PATHS TO YOUR DATA FILES (EDIT THESE)
# =========================================================
# Example repo-relative paths; replace with your actual filenames.
file_angle0_elp   = "data/purity/angle_0_elp_MAXJSA_values.txt"
file_angle45_elp  = "data/purity/angle_45_elp_MAXJSA_values.txt"
file_anglem11_elp = "data/purity/angle_-11_elp_MAXJSA_values.txt"

# List used for broad-pump plot (0°, 45°, -11°)
FILES = [file_angle0_elp, file_angle45_elp, file_anglem11_elp]

# Labels for legend
ANGLE_LABELS = ["0", "45", "-11"]

# Colors, markers, linestyles
COLORS     = ["b", "g", "r"]
MARKERS    = ["o", "s", "^"]       # circle, square, triangle
LINESTYLES = ["-", "--", ":"]      # solid, dashed, dotted


# =========================================================
# 2. UTILITIES: read data + gain in dB
# =========================================================
def read_data(file_name):
    """
    Read a MAXJSA_values.txt-style file and extract:
        - power
        - gain   (linear, dimensionless G)
        - photon_numbers
        - purity
    """
    power, gain, photon_numbers, purity = [], [], [], []
    pattern = re.compile(
        r"Power P=([\d.eE+-]+):.*?Gain = ([\d.eE+-]+).*?Photon_Numbers = ([\d.eE+-]+).*?Purity = ([\d.eE+-]+)"
    )
    with open(file_name, "r") as f:
        for line in f:
            m = pattern.search(line)
            if not m:
                continue
            try:
                power.append(float(m.group(1)))
                gain.append(float(m.group(2)))
                photon_numbers.append(float(m.group(3)))
                purity.append(float(m.group(4)))
            except ValueError:
                # Skip malformed lines
                print(f"Skipping line due to conversion error: {line.strip()}")

    return np.array(power), np.array(gain), np.array(photon_numbers), np.array(purity)


def gaindb(G):
    """
    Convert dimensionless gain G to dB via

        G_dB = -10 log10(e^{-2G}) ≈ 8.6859 * G
    """
    G = np.asarray(G)
    return -10.0 * np.log10(np.exp(-2.0 * G))


# =========================================================
# 3. MAIN PLOT
# =========================================================
def main():
    # --- Plot style ---
    sns.set_style("white")          # clean background
    plt.rcParams["axes.facecolor"] = "white"

    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)

    # --- Main curves: purity vs gain(dB) for θ = 0,45,-11 ---
    for i, file in enumerate(FILES):
        _, gain, _, purity = read_data(file)
        gain_db = gaindb(gain)

        # Apply gain threshold
        mask = gain_db <= 170
        gain_db = gain_db[mask]
        purity = purity[mask]

        # Sort by gain
        sort_idx = np.argsort(gain_db)
        gain_db = gain_db[sort_idx]
        purity = purity[sort_idx]

        # Line
        ax.plot(
            gain_db,
            purity,
            color=COLORS[i],
            lw=1.4,
            linestyle=LINESTYLES[i],
            label=fr"$\theta = {ANGLE_LABELS[i]}^\circ$",
            zorder=1,
        )

        # Markers
        ax.scatter(
            gain_db,
            purity,
            color=COLORS[i],
            marker=MARKERS[i],
            s=30,
            edgecolor="w",
            linewidth=0.2,
            zorder=1,
        )

    # --- Custom legend with distinct marker+line style for each curve ---
    custom_legend = [
        Line2D(
            [0],
            [0],
            color=COLORS[i],
            lw=1.4,
            linestyle=LINESTYLES[i],
            marker=MARKERS[i],
            label=fr"$\theta = {ANGLE_LABELS[i]}^\circ$",
        )
        for i in range(3)
    ]

    # --- Axes, ticks, labels ---
    ax.set_xticks(np.arange(0, 170, 20))
    ax.set_yticks(np.arange(0.3, 1.01, 0.1))

    ax.set_xlabel("Gain (dB)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Purity", fontsize=10, fontweight="bold")

    ax.tick_params(
        axis="both",
        which="both",
        length=4,
        width=1,
        direction="out",
        bottom=True,
        left=True,
        labelsize=9,
    )

    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)

    ax.legend(
        title="Broad pump",
        handles=custom_legend,
        fontsize=10,
        title_fontsize=12,
        loc="center left",
        bbox_to_anchor=(0.7, 0.75),
        frameon=True,
    )

    # =====================================================
    # 4. INSET: zoom 18–33 dB for θ = 0° and 45°
    # =====================================================
    ax_inset = fig.add_axes([0.58, 0.16, 0.3, 0.3])  # [left, bottom, width, height]

    # only first two files: angles 0 and 45
    for i, file in enumerate(FILES[:2]):
        _, gain, _, purity = read_data(file)
        gain_db = gaindb(gain)

        # Restrict to 18–33 dB
        mask = (gain_db >= 18) & (gain_db <= 33)
        gain_db = gain_db[mask]
        purity = purity[mask]

        # Sort again
        sort_idx = np.argsort(gain_db)
        gain_db = gain_db[sort_idx]
        purity = purity[sort_idx]

        ax_inset.plot(
            gain_db,
            purity,
            color=COLORS[i],
            lw=1.4,
            linestyle=LINESTYLES[i],
            zorder=1,
        )
        ax_inset.scatter(
            gain_db,
            purity,
            color=COLORS[i],
            marker=MARKERS[i],
            s=30,
            edgecolor="w",
            linewidth=0.2,
            zorder=1,
        )

    ax_inset.tick_params(
        axis="both",
        which="both",
        length=4,
        width=1,
        direction="inout",
        bottom=True,
        left=True,
        labelsize=8,
    )
    ax_inset.set_xticks(np.arange(18, 35, 5))

    # Optional explicit limits for inset (uncomment if you like)
    # ax_inset.set_xlim(18, 33)
    # ax_inset.set_ylim(0.3, 1.0)

    # =====================================================
    # 5. SHOW OR SAVE
    # =====================================================
    # Example for saving:
    # fig.savefig("figures/purity_vs_gain_sinc.png", dpi=300, bbox_inches="tight")
    # fig.savefig("figures/purity_vs_gain_sinc.svg", dpi=300, bbox_inches="tight")

    plt.show()


if __name__ == "__main__":
    main()
