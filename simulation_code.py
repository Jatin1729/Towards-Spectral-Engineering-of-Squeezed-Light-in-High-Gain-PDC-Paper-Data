# -*- coding: utf-8 -*-
"""
High-gain PDC simulation script (angle-specific, broadband pump).

This script computes the second-order moment (J2), the JSA matrix,
and related quantities (purity, gain, photon numbers) for a given
pump peak power.

Original developer: J. Kumar
"""

import numpy as np
import argparse
from numba import jit, prange
from numba import float64, complex128
import time
import sys
import os
import matplotlib.pyplot as plt

sys.stdout.flush()

# -----------------------------
# 1. Command-line arguments
# -----------------------------
parser = argparse.ArgumentParser(description="High-gain PDC simulation")
parser.add_argument(
    "--power",
    type=float,
    required=True,
    help="Peak pump power P (in W)",
)
parser.add_argument(
    "--theta",
    type=float,
    default=45.0,
    help="Dispersion angle theta (in degrees) used in filenames (default: 45)",
)
parser.add_argument(
    "--outdir",
    type=str,
    default="results/angle_45_elp",
    help="Output directory for data and figures (default: results/angle_45_elp)",
)
args = parser.parse_args()

P = args.power
theta = args.theta
output_folder = args.outdir

# create output directory if it does not exist
os.makedirs(output_folder, exist_ok=True)

print("Starting high-gain PDC simulation...")
print(f"  Power P = {P} W")
print(f"  Theta   = {theta} deg")
print(f"  Output  = {output_folder}")

# -----------------------------
# 2. Physical / model parameters
# -----------------------------
# Effective indices / group indices
neff_p = 2.168259639351995
neff_s = 1.917377606744793
neff_i = 1.909865112692641
ng_p   = 2.445997664503612
ng_s   = 2.459120152717124
ng_i   = 2.432875176290100

c = 3.0e8
L0 = 5.0e6 / 775.0
L  = L0 * 0.5 / 1.5

sigma_p = 0.003
print(f"sigma_p = {sigma_p}")

M  = 5.917848216749654e-05
N_p = 1.5188715674069129
N_s = 1.9634515948308437
N_i = 2.1669359085313395

a1 = M / np.sqrt(N_p * N_s * N_i)
print(f"a1 = {a1}")

# -----------------------------
# 3. Numba-accelerated functions
# -----------------------------
@jit(complex128[:, :](float64[:, :]), nopython=True)
def Phasematching(x):
    # sinc(x/pi) = sin(x) / x
    return L * np.sinc(x / np.pi) * np.exp(1j * x)


@jit(
    float64[:, :](
        float64[:, :],
        float64[:, :],
        float64,
        float64,
        float64,
        float64,
    ),
    nopython=True,
)
def deltak(omega_s, omega_i, omega_p, Neff_s, Neff_i, Neff_p):
    return Neff_p * omega_p - Neff_s * omega_s - Neff_i * omega_i


@jit(float64(float64), nopython=True)
def alpha1(omega_p):
    return np.exp(-((omega_p - 1.0) ** 2) / (2.0 * sigma_p**2))


@jit(parallel=True, nopython=True)
def compute_s1(X, Y, omega_p, t):
    s1 = np.zeros(X.shape, dtype=np.complex128)
    for i in prange(len(omega_p)):
        s1 += (
            np.exp(1j * (X + Y - omega_p[i]) * t)
            * Phasematching(
                deltak(X, Y, omega_p[i], Neff_s, Neff_i, Neff_p)
                * L
                * 0.5
                * np.pi
                * 2.0
            )
            * alpha1(omega_p[i])
        )
    return s1


def G1(X, Y, omega_p, t, C1):
    s1 = compute_s1(X, Y, omega_p, t)
    h = omega_p[1] - omega_p[0]
    m = (
        -1.0
        * C1
        * np.sqrt(X * Y * ng_s * ng_i / (4.0 * np.pi * sigma_p * sigma_p))
        * s1
        * h
    )
    return m


def NRK20(X, Y, omega_p, t, C1):
    n = len(t)
    h1 = omega_s[1] - omega_s[0]
    h2 = omega_i[1] - omega_i[0]

    A = np.identity(X.shape[0], dtype=np.complex128) / h1
    D = np.zeros(X.shape, dtype=np.complex128)
    for i in range(n - 1):
        h = t[i + 1] - t[i]
        G11 = G1(X, Y, omega_p, t[i], C1)
        k01 = -1j * h1 * (np.matmul(G11, np.conjugate(A)))
        D += h * k01
        k11 = -1j * h2 * (np.matmul(np.transpose(G11), np.conjugate(D)))
        A += h * k11

    return D, A


# -----------------------------
# 4. Analysis utilities
# -----------------------------
def calculate_purity(jsa_matrix):
    """
    Calculate the purity, effective gain, and total photon number
    from the JSA / second-moment matrix.
    """
    _, S, _ = np.linalg.svd(jsa_matrix)
    r_values = np.arcsinh(2.0 * S) / 2.0
    n_ph = np.sinh(r_values) ** 2
    n_ph2 = np.sinh(r_values) ** 4
    purity = np.sum(n_ph2) / (np.sum(n_ph) ** 2)
    photon_numbers = np.sum(n_ph)
    gain = np.max(r_values)
    return purity, gain, photon_numbers


def plot_J2(J2, output_folder, P, omega_s, omega_i, steps_omega, steps_time, matrix_size, theta):
    plt.figure(figsize=(8, 6))
    plt.imshow(
        np.abs(J2),
        extent=(omega_s.min(), omega_s.max(), omega_i.min(), omega_i.max()),
        origin="lower",
        aspect="auto",
    )
    plt.colorbar(label="|J2|")
    plt.xlabel(r"$\tilde{\omega}_s$")
    plt.ylabel(r"$\tilde{\omega}_i$")
    plt.title(f"Max |J2|: {np.max(np.abs(J2)):.3e}")
    fname = (
        f"Angle_{theta}_elp_omega_p_{steps_omega}_time_{steps_time}_"
        f"{matrix_size}_JSA_TM_pump_TE_sig_TM_id_{P}.png"
    )
    plt.savefig(os.path.join(output_folder, fname), dpi=300, bbox_inches="tight")
    plt.close()


def write_max_J2_to_file(
    output_folder,
    P,
    maxjsa,
    gain,
    purity,
    photon_numbers,
    steps_omega,
    steps_time,
    matrix_size,
    theta,
):
    fname = (
        f"Angle_{theta}_elp_omega_p_{steps_omega}_time_{steps_time}_"
        f"{matrix_size}_MAXJSA_values.txt"
    )
    path = os.path.join(output_folder, fname)
    with open(path, "a") as f:
        f.write(
            f"Power P = {P}: Max J2 = {maxjsa:.6e} : "
            f"Gain = {gain:.6e} : Photon_Numbers = {photon_numbers:.6e} : "
            f"Purity = {purity:.6e}\n"
        )


# -----------------------------
# 5. Main execution
# -----------------------------
# Discretization settings
steps_omega = 10000
steps_time = 10274
matrix_size = 200

# frequency grids
omega_s = np.linspace(0.48, 0.52, matrix_size)
omega_i = np.linspace(0.48, 0.52, matrix_size)
X1, Y1 = np.meshgrid(omega_s, omega_i)

# indices for this angle (theta = 45 deg case here)
Neff_s = 2.4266541660113488
Neff_i = neff_i
Neff_p = neff_p

omega_p = np.linspace(0.976, 1.024, steps_omega)

eps0 = 8.8541878128e-12
t_linear = np.linspace(-2800.0, 15.5 * L, steps_time)
t = t_linear.copy()

a2 = np.sqrt(P / (eps0 * c))
C1 = a1 * a2 / 6.0

start_time = time.time()
D, A = NRK20(X1, Y1, omega_p, t, C1)
end_time = time.time()

print(f"Simulation time: {end_time - start_time:.2f} s")

h = omega_s[1] - omega_s[0]
J2 = h * h * np.transpose(np.matmul(A, np.transpose(D)))

maxjsa = np.max(np.abs(J2))
purity, gain, photon_numbers = calculate_purity(J2)

# save arrays
np.save(
    os.path.join(
        output_folder,
        f"Angle_{theta}_elp_omega_p_{steps_omega}_time_{steps_time}_"
        f"{matrix_size}_TM_pump_TE_sig_TM_id_{P}_D.npy",
    ),
    D,
)
np.save(
    os.path.join(
        output_folder,
        f"Angle_{theta}_elp_omega_p_{steps_omega}_time_{steps_time}_"
        f"{matrix_size}_TM_pump_TE_sig_TM_id_{P}_A.npy",
    ),
    A,
)
np.save(
    os.path.join(
        output_folder,
        f"Angle_{theta}_elp_omega_p_{steps_omega}_time_{steps_time}_"
        f"{matrix_size}_JSA_matrix_TM_pump_TE_sig_TM_id_{P}.npy",
    ),
    J2,
)

# plot and log
plot_J2(J2, output_folder, P, omega_s, omega_i, steps_omega, steps_time, matrix_size, theta)
write_max_J2_to_file(
    output_folder,
    P,
    maxjsa,
    gain,
    purity,
    photon_numbers,
    steps_omega,
    steps_time,
    matrix_size,
    theta,
)

print(f"Done. P = {P}, max |J2| = {maxjsa:.3e}, purity = {purity:.3e}, gain = {gain:.3e}")
