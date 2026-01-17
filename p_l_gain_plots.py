# -*- coding: utf-8 -*-
"""
Plot modal weights p_ℓ vs gain (dB) for several dispersion configurations
in high-gain PDC.

This script:
  - loads JSA matrices J(ω_s, ω_i) from .npy / .npz files,
  - computes squeezing parameters r^{(ℓ)} via SVD,
  - computes modal weights p_ℓ = sinh²(r^{(ℓ)}) / Σ sinh²(r^{(ℓ)}),
  - computes overall gain G and converts to dB,
  - plots p_ℓ vs gain with custom x- and y-scales.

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

This script is intended as a companion to the manuscript
"Toward Spectral Engineering of Squeezed Light in High-Gain PDC".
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
# 0. GLOBAL PRA-STYLE CONFIG
#    single, consistent style for ALL figures
# =========================================================

plt.rcParams.update({
    # --- fonts ---
    "font.size": 8,             # base size (ticks, legend, text)
    "axes.labelsize": 9,        # axis labels = base + 1 pt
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

    # --- figure layout / output ---
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})

# =========================================================
# 1. FILE NAME PATTERNS & CONFIG
# =========================================================

SINC_REGEX = re.compile(
    r"Angle_(-?\d+)_elp_omega_p_\d+_time_\d+_\d+_JSA_matrix_TM_pump_TE_sig_TM_id_(\d*\.?\d+)\.(npy|npz)$"
)
GAUSS_REGEX = re.compile(
    r"Angle_(-?\d+)_gaussian_elp_omega_p_\d+_time_\d+_\d+_JSA_matrix_TM_pump_TE_sig_TM_id_(\d*\.?\d+)\.(npy|npz)$"
)

# Use repo-relative directories instead of machine-specific paths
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
# 2. helpers: collect + load
# =========================================================

def collect_files(dir_list, regex, angle_expected):
    """
    Scan the given list of directories for .npy/.npz files matching the
    specified regex, and with the desired angle.

    The regex must capture:
        group(1): angle (int)
        group(2): numeric identifier (e.g. pump power)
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

    return sorted(out, key=lambda x: x[0])


def load_jsa(path):
    """
    Load a JSA matrix from either .npy or .npz.

    For .npz, expects an array stored under the key 'jsa'.
    For .npy, assumes the file is a single 2D array.
    """
    if path.lower().endswith(".npz"):
        with np.load(path) as z:
            return z["jsa"]
    return np.load(path)


# =========================================================
# 3. metrics: gain, photons, purity
# =========================================================

def metrics_gain_purity_photons(M):
    """
    Given a JSA matrix M, compute:

        - r^{(ℓ)} from its singular values,
        - total photon number: N = Σ sinh² r^{(ℓ)},
        - spectral purity: P = Σ sinh⁴ r^{(ℓ)} / (Σ sinh² r^{(ℓ)})²,
        - overall gain G = sqrt(Σ (r^{(ℓ)})²).

    Returns (gain, photons, purity).
    """
    _, S, _ = np.linalg.svd(M, full_matrices=False)
    r = 0.5 * np.arcsinh(2.0 * S)

    n_l = np.sinh(r) ** 2
    n2_l = np.sinh(r) ** 4

    photons = float(np.sum(n_l))
    purity = float(np.sum(n2_l) / (np.sum(n_l) ** 2))
    gain = float(np.sqrt(np.sum(r ** 2)))

    return gain, photons, purity


def gaindb(G):
    """
    Convert dimensionless gain G to dB via

        G_dB = -10 log10(e^{-2G}) ≈ 8.6859 * G
    """
    return -10.0 * np.log10(np.exp(-2.0 * G))


def compute_gain_and_pk_for_files(file_list, power_min=None, power_max=None):
    """
    For each (id_val, filepath) in file_list, load the JSA, compute gain(dB)
    and modal weights p_ℓ, and assemble them into arrays:

        gains_db[n]      = gain (in dB) for the nth file,
        p_mat[m, n]      = p_m (gain_n).

    p_ℓ = sinh²(r^{(ℓ)}) / Σ sinh²(r^{(ℓ)}).
    """
    gains_db = []
    p_cols = []
    k_max = 0

    for id_val, f in file_list:
        if (power_min is not None and id_val < power_min) or \
           (power_max is not None and id_val > power_max):
            continue

        J = load_jsa(f)

        gain_lin, _, _ = metrics_gain_purity_photons(J)
        gdb = gaindb(gain_lin)

        # SVD → r^{(ℓ)} → p_ℓ
        _, S, _ = np.linalg.svd(J, full_matrices=False)
        r = 0.5 * np.arcsinh(2.0 * S)

        n_l = np.sinh(r) ** 2
        denom = np.sum(n_l)
        if denom <= 0:
            p = np.zeros_like(n_l)
        else:
            p = n_l / denom

        gains_db.append(gdb)
        p_cols.append(p)
        k_max = max(k_max, p.shape[0])

    if not gains_db:
        return np.array([]), np.zeros((0, 0))

    # Pad to equal length along mode axis
    padded = []
    for p in p_cols:
        if p.shape[0] < k_max:
            p = np.concatenate([p, np.zeros(k_max - p.shape[0])], axis=0)
        padded.append(p)

    gains_db = np.array(gains_db)
    p_mat = np.stack(padded, axis=1)  # shape (modes, samples)

    # Sort by gain
    order = np.argsort(gains_db)
    gains_db = gains_db[order]
    p_mat = p_mat[:, order]

    return gains_db, p_mat


# =========================================================
# 4a. custom 3-piece X scale (gain axis)
# =========================================================

class ThreePieceGainScale(ScaleBase):
    """
    Custom x-axis scale to compress low and intermediate gain regions
    while keeping high gain closer to linear.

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

# register the x-scale
register_scale(ThreePieceGainScale)


# =========================================================
# 4b. custom 3-piece Y scale for p_ℓ
# =========================================================

class ThreePiecePScale(ScaleBase):
    """
    Custom y-axis scale for modal weights p_ℓ, to zoom near 0 and 1
    while compressing the middle region.
    """
    name = "threepiece_pmode"

    def __init__(self, axis, b1=0.2, b2=0.8, stretch1=1.5, stretch2=0.1):
        """
        b1, b2: y-break points
        stretch1: scaling factor for [0, b1]
        stretch2: scaling factor for [b1, b2]
        last segment [b2, 1] keeps scale = 1.0
        """
        super().__init__(axis)
        self.b1 = b1
        self.b2 = b2
        self.s1 = stretch1
        self.s2 = stretch2

    def get_transform(self):
        return self.ThreePieceTransform(self.b1, self.b2, self.s1, self.s2)

    def set_default_locators_and_formatters(self, axis):
        # Emphasize values where modes live (near 0 and near 1)
        ticks = [0.0, 0.02, 0.04, 0.94, 0.97, 1.0]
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

        def transform_non_affine(self, y):
            y = np.asarray(y)
            out = np.empty_like(y, dtype=float)

            m1 = (y <= self.b1)
            m2 = (y > self.b1) & (y <= self.b2)
            m3 = (y > self.b2)

            out[m1] = y[m1] * self.s1
            out[m2] = self.t1 + (y[m2] - self.b1) * self.s2
            out[m3] = self.t2 + (y[m3] - self.b2) * 1.0
            return out

        def inverted(self):
            return ThreePiecePScale.InvertedThreePieceTransform(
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

        def transform_non_affine(self, yy):
            yy = np.asarray(yy)
            x = np.empty_like(yy, dtype=float)

            m1 = (yy <= self.t1)
            m2 = (yy > self.t1) & (yy <= self.t2)
            m3 = (yy > self.t2)

            x[m1] = yy[m1] / self.s1
            x[m2] = self.b1 + (yy[m2] - self.t1) / self.s2
            x[m3] = self.b2 + (yy[m3] - self.t2) / 1.0
            return x

# register the y-scale
register_scale(ThreePiecePScale)


# =========================================================
# 5. PLOTTER: p_ℓ vs gain(dB)
# =========================================================

def plot_panel_pk_vs_threepiece_gain(
    ax,
    gains_db,
    p_mat,
    modes_to_show=3,
    title="",
    show_ylabel=True,
    x_max=70,
    legend_loc="upper left",
    legend_anchor=(0.62, 0.85),
):
    """
    Plot the first 'modes_to_show' modal weights p_ℓ vs gain(dB) using
    the custom 3-piece x-scale.

    p_mat[m, n] = p_m(gain_n).
    """
    if gains_db.size == 0:
        ax.set_title(title + " (no data)")
        return

    colors = ["#0c0786", "#d62728", "#2ca02c"]  # blue, red, green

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

    # three-piece gain scale on x
    ax.set_xscale(
        "threepiece_gain",
        b1=1.0,
        b2=5.0,
        stretch1=18.0,
        stretch2=1.8,
    )
    ax.set_xlim(-0.1, x_max)

    ax.set_xlabel(r"Gain (dB)")
    if show_ylabel:
        ax.set_ylabel(r"Modal weight $p_\ell$")
    else:
        ax.set_ylabel("")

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
# 6. MAIN: generate all panels & save
# =========================================================

def main():
    outdir = "figures"
    os.makedirs(outdir, exist_ok=True)

    figsize_single = (3.4, 2.6)
    dpi_preview = 600
    margins = dict(left=0.20, right=0.98, bottom=0.22, top=0.88)

    # -----------------------------
    # 6a. SINC CONFIG (unapodized)
    # -----------------------------
    for i, cfg in enumerate(SINC_CONFIG):
        files = collect_files(cfg["dirs"], cfg["regex"], cfg["angle"])
        gains_db, p_mat = compute_gain_and_pk_for_files(
            files,
            power_min=cfg["power_min"],
            power_max=cfg["power_max"],
        )

        fig, ax = plt.subplots(figsize=figsize_single)
        fig.dpi = dpi_preview

        kwargs = {}
        if i == 0:
            kwargs = dict(legend_loc="upper left", legend_anchor=(0.62, 0.85))

        plot_panel_pk_vs_threepiece_gain(
            ax,
            gains_db,
            p_mat,
            modes_to_show=3,
            title=cfg["title"],
            show_ylabel=(i == 0),
            x_max=70,
            **kwargs,
        )

        # Y behaviour:
        if cfg["angle"] == 0:
            # For θ=0, use special p-scale on y to zoom near 0 and 1.
            ax.set_yscale(
                "threepiece_pmode",
                b1=0.04,
                b2=0.94,
                stretch1=1.5,
                stretch2=0.05,
            )
            ax.margins(y=0.1)
        else:
            # Other angles: standard linear 0..1
            ax.set_ylim(-0.1, 1.1)

        if i > 0:
            ax.tick_params(axis="y", which="both", left=True, labelleft=True)
            ax.spines["left"].set_visible(True)

        fig.subplots_adjust(**margins)
        angle = cfg["angle"]

        fname_png = os.path.join(outdir, f"pl_vs_gain_angle_{angle}_sinc.png")
        fname_svg = os.path.join(outdir, f"pl_vs_gain_angle_{angle}_sinc.svg")
        fig.savefig(fname_png, dpi=600, bbox_inches="tight")
        fig.savefig(fname_svg, dpi=600, bbox_inches="tight")

        plt.close(fig)

    # ----------------------------------
    # 6b. GAUSS CONFIG (apodized)
    # ----------------------------------
    legend_cfg = [
        dict(legend_loc="upper left", legend_anchor=(0.65, 0.85)),  # panel (a)
        dict(legend_loc="upper left", legend_anchor=(0.65, 0.85)),  # panel (b)
    ]

    for i, cfg in enumerate(GAUSS_CONFIG):
        files = collect_files(cfg["dirs"], cfg["regex"], cfg["angle"])
        gains_db, p_mat = compute_gain_and_pk_for_files(
            files,
            power_min=cfg["power_min"],
            power_max=cfg["power_max"],
        )

        fig, ax = plt.subplots(figsize=figsize_single)
        fig.dpi = dpi_preview

        kwargs = legend_cfg[i] if i < len(legend_cfg) else {}

        plot_panel_pk_vs_threepiece_gain(
            ax,
            gains_db,
            p_mat,
            modes_to_show=3,
            title=cfg["title"],
            show_ylabel=True,   # keep y-axis for both panels
            x_max=70,
            **kwargs,
        )

        if cfg["angle"] == 0:
            ax.set_yscale(
                "threepiece_pmode",
                b1=0.04,
                b2=0.94,
                stretch1=1.5,
                stretch2=0.05,
            )
            ax.margins(y=0.1)
        else:
            ax.set_ylim(-0.1, 1.1)

        fig.subplots_adjust(**margins)
        angle = cfg["angle"]

        fname_png = os.path.join(outdir, f"pl_vs_gain_angle_{angle}_gauss.png")
        fname_svg = os.path.join(outdir, f"pl_vs_gain_angle_{angle}_gauss.svg")
        fig.savefig(fname_png, dpi=600, bbox_inches="tight")
        fig.savefig(fname_svg, dpi=600, bbox_inches="tight")

        plt.close(fig)


if __name__ == "__main__":
    main()
