# -*- coding: utf-8 -*-
"""
Plot squeezing parameters r^{(ℓ)} vs gain (dB) for several dispersion
configurations in high-gain PDC.

- Loads JSA matrices J(ω_s, ω_i) from .npy / .npz files
- Computes squeezing parameters via SVD
- Computes overall gain G and converts to dB
- Plots the first few r^{(ℓ)} vs gain using a custom 3-piece x-axis scale

This script is intended as a companion to the manuscript:
"Toward Spectral Engineering of Squeezed Light in High-Gain PDC".

Directory layout (relative to this script):

    data/
        sinc/
            angle_0/
            angle_45/
            angle_-11/
        gaussian/
            angle_0/
            angle_45/
    figures/
        (output PNG/SVG files)

File naming convention (examples):

    Angle_0_elp_omega_p_10000_time_10274_200_JSA_matrix_TM_pump_TE_sig_TM_id_10.0.npy
    Angle_45_gaussian_elp_omega_p_10000_time_10274_200_JSA_matrix_TM_pump_TE_sig_TM_id_50.0.npy

Only the angle and power value are extracted from the filename; all other
details are ignored by the regex.
"""

import os
import re
import glob

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.scale import ScaleBase, register_scale
from matplotlib.transforms import Transform
from matplotlib.ticker import FixedLocator, FixedFormatter

# =========================================================
# 0. GLOBAL PLOTTING STYLE (PRA-like)
# =========================================================

plt.rcParams.update({
    # --- fonts ---
    "font.size": 8,             # base size (ticks, legend, etc.)
    "axes.labelsize": 9,        # axis labels
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.family": "sans-serif",

    # --- lines / axes ---
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.0,

    # --- figure layout ---
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})

# =========================================================
# 1. FILENAME PATTERNS
# =========================================================

SINC_REGEX = re.compile(
    r"Angle_(-?\d+)_elp_omega_p_\d+_time_\d+_\d+_JSA_matrix_TM_pump_TE_sig_TM_id_(\d*\.?\d+)\.(npy|npz)$"
)

GAUSS_REGEX = re.compile(
    r"Angle_(-?\d+)_gaussian_elp_omega_p_\d+_time_\d+_\d+_JSA_matrix_TM_pump_TE_sig_TM_id_(\d*\.?\d+)\.(npy|npz)$"
)

# =========================================================
# 2. CONFIGURATION (RELATIVE PATHS FOR REPO)
# =========================================================

SINC_CONFIG = [
    {
        "angle": 0,
        "dirs": ["data/sinc/angle_0"],
        "regex": SINC_REGEX,
        "scale": 100 * np.pi**2 / (16 * 9),
        "power_min": None,
        "power_max": 100.0,
        "title": r"$\theta = 0^\circ$",
    },
    {
        "angle": 45,
        "dirs": ["data/sinc/angle_45"],
        "regex": SINC_REGEX,
        "scale": 100 / (4 * 9),
        "power_min": None,
        "power_max": 200.0,
        "title": r"$\theta = 45^\circ$",
    },
    {
        "angle": -11,
        "dirs": ["data/sinc/angle_-11"],
        "regex": SINC_REGEX,
        "scale": 100 * np.pi**2 / (16 * 9),
        "power_min": None,
        "power_max": 100.0,
        "title": r"$\theta = -11^\circ$",
    },
]

GAUSS_CONFIG = [
    {
        "angle": 0,
        "dirs": ["data/gaussian/angle_0"],
        "regex": GAUSS_REGEX,
        "scale": 100 * np.pi**2 / (16 * 9),
        "power_min": None,
        "power_max": 100.0,
        "title": r"$\theta = 0^\circ$",
    },
    {
        "angle": 45,
        "dirs": ["data/gaussian/angle_45"],
        "regex": GAUSS_REGEX,
        "scale": 100 / (4 * 9),
        "power_min": None,
        "power_max": 200.0,
        "title": r"$\theta = 45^\circ$",
    },
]

# =========================================================
# 3. HELPERS: COLLECT + LOAD FILES
# =========================================================

def collect_files(dir_list, regex, angle_expected):
    """
    Scan a list of directories for .npy / .npz files whose base name matches
    the given regex.

    The regex must capture:
        group(1): the phase-matching angle (int)
        group(2): a numeric identifier (e.g. pump power)

    Only files with angle == angle_expected are kept.
    Returns a list of (id_val, filepath) sorted by id_val.
    """
    files = []
    for d in dir_list:
        files.extend(glob.glob(os.path.join(d, "*.npy")))
        files.extend(glob.glob(os.path.join(d, "*.npz")))

    out = []
    for f in files:
        m = regex.search(os.path.basename(f))
        if not m:
            continue
        angle = int(m.group(1))
        if angle != angle_expected:
            continue
        id_val = float(m.group(2))
        out.append((id_val, f))

    out.sort(key=lambda x: x[0])
    return out


def load_jsa(path):
    """
    Load a JSA matrix from either .npy or .npz.

    For .npz, this expects an array under the key 'jsa'.
    For .npy, the file is expected to contain a single 2D array.
    """
    if path.lower().endswith(".npz"):
        with np.load(path) as z:
            return z["jsa"]
    return np.load(path)


# =========================================================
# 4. METRICS: GAIN, PHOTONS, PURITY
# =========================================================

def metrics_gain_purity_photons(M):
    """
    Given a JSA matrix M, compute:

      - squeezing parameters r^{(ℓ)} from its singular values,
      - total photon number (∑ sinh^2 r^{(ℓ)}),
      - spectral purity P = ∑ sinh^4(r^{(ℓ)}) / (∑ sinh^2(r^{(ℓ)}))^2,
      - overall gain G = sqrt(∑ (r^{(ℓ)})^2).

    Returns (gain, photons, purity).
    """
    _, S, _ = np.linalg.svd(M, full_matrices=False)
    r = 0.5 * np.arcsinh(2.0 * S)  # standard relation JSA → r^{(ℓ)}

    n_l = np.sinh(r) ** 2
    n2_l = np.sinh(r) ** 4

    photons = float(np.sum(n_l))
    purity = float(np.sum(n2_l) / (np.sum(n_l) ** 2))
    gain = float(np.sqrt(np.sum(r ** 2)))

    return gain, photons, purity


def gaindb(G):
    """
    Convert dimensionless gain G to dB using

        G_dB = -10 log10(e^{-2G}) ≈ 8.6859 * G
    """
    return -10.0 * np.log10(np.exp(-2.0 * G))


# =========================================================
# 5. CUSTOM 3-PIECE GAIN SCALE FOR X-AXIS
# =========================================================

class ThreePieceGainScale(ScaleBase):
    """
    Custom x-axis scale that compresses low and intermediate gain regions
    into smaller visual widths while keeping high gain closer to linear.

    Regions:
      x <= b1:          slope = stretch1
      b1 < x <= b2:     slope = stretch2
      x  > b2:          slope = 1
    """
    name = "threepiece_gain"

    def __init__(self, axis, b1=1.0, b2=5.0, stretch1=1.0, stretch2=0.1):
        super().__init__(axis)
        self.b1 = b1
        self.b2 = b2
        self.s1 = stretch1
        self.s2 = stretch2

    def get_transform(self):
        return self.ThreePieceTransform(self.b1, self.b2, self.s1, self.s2)

    def set_default_locators_and_formatters(self, axis):
        ticks = [0, 0.5, 1, 10, 20, 30, 40, 50, 60, 70]
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))

    class ThreePieceTransform(Transform):
        input_dims = output_dims = 1
        is_separable = True

        def __init__(self, b1, b2, s1, s2):
            Transform.__init__(self)
            self.b1 = b1
            self.b2 = b2
            self.s1 = s1
            self.s2 = s2
            self.t1 = self.b1 * self.s1
            self.t2 = self.t1 + (self.b2 - self.b1) * self.s2

        def transform_non_affine(self, x):
            x = np.asarray(x)
            y = np.empty_like(x, dtype=float)

            m1 = (x <= self.b1)
            m2 = (x > self.b1) & (x <= self.b2)
            m3 = (x > self.b2)

            y[m1] = x[m1] * self.s1
            y[m2] = self.t1 + (x[m2] - self.b1) * self.s2
            y[m3] = self.t2 + (x[m3] - self.b2) * 1.0

            return y

        def inverted(self):
            return ThreePieceGainScale.InvertedThreePieceTransform(
                self.b1, self.b2, self.s1, self.s2
            )

    class InvertedThreePieceTransform(Transform):
        input_dims = output_dims = 1
        is_separable = True

        def __init__(self, b1, b2, s1, s2):
            Transform.__init__(self)
            self.b1 = b1
            self.b2 = b2
            self.s1 = s1
            self.s2 = s2
            self.t1 = self.b1 * self.s1
            self.t2 = self.t1 + (self.b2 - self.b1) * self.s2

        def transform_non_affine(self, y):
            y = np.asarray(y)
            x = np.empty_like(y, dtype=float)

            m1 = (y <= self.t1)
            m2 = (y > self.t1) & (y <= self.t2)
            m3 = (y > self.t2)

            x[m1] = y[m1] / self.s1
            x[m2] = self.b1 + (y[m2] - self.t1) / self.s2
            x[m3] = self.b2 + (y[m3] - self.t2) / 1.0

            return x

# register the custom scale
register_scale(ThreePieceGainScale)

# =========================================================
# 6. COMPUTE gain(dB) + r^{(ℓ)} FOR EACH FILE
# =========================================================

def compute_gain_and_pk_for_files(file_list, power_min=None, power_max=None):
    """
    Given a list of (id_val, filepath), load each JSA, compute:
       - gain in dB,
       - squeezing parameters r^{(ℓ)},
    and assemble a matrix p_mat[m, n] of r^{(m)}(gain_n).

    Returns (gains_db, p_mat) sorted by gain.
    """
    gains_db = []
    r_cols = []
    k_max = 0

    for id_val, f in file_list:
        if (power_min is not None and id_val < power_min) or \
           (power_max is not None and id_val > power_max):
            continue

        J = load_jsa(f)

        gain_lin, _, _ = metrics_gain_purity_photons(J)
        gdb = gaindb(gain_lin)

        # SVD → squeezing parameters r^{(ℓ)}
        _, S, _ = np.linalg.svd(J, full_matrices=False)
        r = 0.5 * np.arcsinh(2.0 * S)

        gains_db.append(gdb)
        r_cols.append(r)
        k_max = max(k_max, r.shape[0])

    if not gains_db:
        return np.array([]), np.zeros((0, 0))

    # Pad all r vectors to the same length
    padded = []
    for r in r_cols:
        if r.shape[0] < k_max:
            r = np.concatenate([r, np.zeros(k_max - r.shape[0])], axis=0)
        padded.append(r)

    gains_db = np.array(gains_db)
    p_mat = np.stack(padded, axis=1)  # shape (modes, samples)

    # Sort by gain
    order = np.argsort(gains_db)
    gains_db = gains_db[order]
    p_mat = p_mat[:, order]

    return gains_db, p_mat

# =========================================================
# 7. SINGLE-PANEL PLOTTER
# =========================================================

def plot_panel_pk_vs_threepiece_gain(
    ax,
    gains_db,
    p_mat,
    modes_to_show=3,
    title="",
    x_max=70,
    legend_loc="upper left",
    legend_anchor=(0.02, 0.95),
):
    """
    Plot the first modes_to_show squeezing parameters r^{(ℓ)} vs gain (dB)
    using the custom 'threepiece_gain' x-axis scale.
    """
    if gains_db.size == 0:
        ax.set_title(title + " (no data)")
        return

    # Chosen colors: blue, red, green
    colors = ["#0c0786", "#d62728", "#2ca02c"]

    for m_idx in range(modes_to_show):
        ax.plot(
            gains_db,
            p_mat[m_idx, :],
            marker="o",
            ms=3.0,
            lw=1.0,
            color=colors[m_idx],
            label=rf"Mode {m_idx+1}",
        )

    ax.set_xscale(
        "threepiece_gain",
        b1=1.0,
        b2=5.0,
        stretch1=18.0,
        stretch2=1.8,
    )
    ax.set_xlim(-0.1, x_max)

    ax.set_xlabel(r"Gain (dB)")
    ax.set_ylabel(r"Squeezing parameter $r^{(\ell)}$")
    ax.set_title(title)

    ax.tick_params(axis="both", which="both", direction="out", top=False, right=False)
    ax.grid(True, which="both", ls="--", alpha=0.4)

    if legend_anchor is not None:
        ax.legend(
            loc=legend_loc,
            bbox_to_anchor=legend_anchor,
            frameon=True,
            borderaxespad=0.2,
        )
    else:
        ax.legend(loc=legend_loc, frameon=True)


# =========================================================
# 8. MAIN SCRIPT ENTRY POINT
# =========================================================

def main():
    # Output directory for figures
    outdir = "figures"
    os.makedirs(outdir, exist_ok=True)

    # Single-column PRA-friendly figure size
    figsize_single = (3.4, 2.6)   # inches
    dpi_preview = 600
    margins = dict(left=0.20, right=0.98, bottom=0.22, top=0.88)
    ylim = (-0.5, 8.0)
    x_max = 70.0

    # --- Unapodized (sinc) ---
    for cfg in SINC_CONFIG:
        files = collect_files(cfg["dirs"], cfg["regex"], cfg["angle"])
        gains_db, p_mat = compute_gain_and_pk_for_files(
            files,
            power_min=cfg["power_min"],
            power_max=cfg["power_max"],
        )

        fig, ax = plt.subplots(figsize=figsize_single)
        fig.dpi = dpi_preview

        plot_panel_pk_vs_threepiece_gain(
            ax,
            gains_db,
            p_mat,
            modes_to_show=3,
            title=cfg["title"],
            x_max=x_max,
            legend_loc="upper left",
            legend_anchor=(0.02, 0.95),
        )

        ax.set_ylim(*ylim)
        ax.spines["left"].set_visible(True)

        fig.subplots_adjust(**margins)

        angle = cfg["angle"]
        fname_png = os.path.join(outdir, f"squeezing_vs_gain_angle_{angle}_sinc.png")
        fname_svg = os.path.join(outdir, f"squeezing_vs_gain_angle_{angle}_sinc.svg")

        fig.savefig(fname_png, dpi=600, bbox_inches="tight")
        fig.savefig(fname_svg, dpi=600, bbox_inches="tight")
        plt.close(fig)

    # --- Apodized (Gaussian) ---
    for cfg in GAUSS_CONFIG:
        files = collect_files(cfg["dirs"], cfg["regex"], cfg["angle"])
        gains_db, p_mat = compute_gain_and_pk_for_files(
            files,
            power_min=cfg["power_min"],
            power_max=cfg["power_max"],
        )

        fig, ax = plt.subplots(figsize=figsize_single)
        fig.dpi = dpi_preview

        plot_panel_pk_vs_threepiece_gain(
            ax,
            gains_db,
            p_mat,
            modes_to_show=3,
            title=cfg["title"],
            x_max=x_max,
            legend_loc="upper left",
            legend_anchor=(0.02, 0.95),
        )

        ax.set_ylim(*ylim)
        ax.spines["left"].set_visible(True)

        fig.subplots_adjust(**margins)

        angle = cfg["angle"]
        fname_png = os.path.join(outdir, f"squeezing_vs_gain_angle_{angle}_gauss.png")
        fname_svg = os.path.join(outdir, f"squeezing_vs_gain_angle_{angle}_gauss.svg")

        fig.savefig(fname_png, dpi=600, bbox_inches="tight")
        fig.savefig(fname_svg, dpi=600, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
