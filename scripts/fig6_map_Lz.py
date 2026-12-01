"""
2D map of the transmitted orbital polarization envelope L_z^max in the
(energy, rotation angle) plane for the Rotated2D junction.

Axis convention (this version):
    x-axis = energy E
    y-axis = rotation angle theta/pi

The junction depends only on theta, so each angle is built once and all
energies are scanned on it; joblib parallelizes over angles.

The plot overlays the analytic sub-band edges of the square leads (from
the orbital-resolved dispersions). With energy on the x-axis these are
theta-independent VERTICAL lines:
- a py or px channel closing removes one coherence pair A_p from the sum;
- if at some (theta, E) *either* all py or all px channels are closed,
  L_z^max = 0 identically (nothing for Lz to couple).

Requires the orbfilter package. Failed pixels are stored as NaN (not 0),
so they cannot be mistaken for zero polarization.
"""

import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

from orbfilter.rotated_2d import Rotated2D

mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.linewidth": 0.6,
})


# =======================================================================
# Lead sub-band edges (analytic, from the appendix dispersions)
# =======================================================================
def lead_subband_edges(params):
    """
    Band edges of every (orbital, transverse channel) mode of the square
    lead:  E_edge = eps + 2*t_perp*cos(q_p) -/+ 2*|t_x|  (bottom/top).
    Returns a list of (E_bottom, E_top, label) --- theta-independent,
    they appear as VERTICAL lines on the (E, theta) map.
    """
    e = params["onsite_energy"]
    v1, v2 = params["Vpi"], params["Vsigma"]
    W = params["width"]

    edges = []
    for p in range(1, W + 1):
        cq = np.cos(p * np.pi / (W + 1))
        for label, tx, tp in (("pz", v1, v1),
                              ("py", v1, v2),
                              ("px", v2, v1)):
            center = e + 2 * tp * cq
            edges.append((center - 2 * abs(tx),
                          center + 2 * abs(tx),
                          f"{label},p={p}"))
    return edges


# =======================================================================
# The 2D scan
# =======================================================================
def _one_row(params, theta, energies):
    """One angle: build the junction once, then scan all energies.
    The system depends only on theta, so rebuilding it per pixel is wasted work."""
    wire = Rotated2D(**dict(params, theta=theta))
    wire.build()
    row = np.empty(len(energies))
    for k, energy in enumerate(energies):
        try:
            row[k] = wire.transmitted_Lz_envelope(energy=energy)
        except Exception:
            # A closed lead already gives 0.0 inside transmitted_Lz_envelope;
            # anything raised here is a real failure -> NaN, reported below.
            row[k] = np.nan
    return row


def map_Lz_energy_theta(params, energies, thetas, n_jobs=-1, verbose=5):
    """
    Returns Lz_map with shape (len(thetas), len(energies)) ---
    row = angle, column = energy, ready for
    pcolormesh(energies, thetas, Lz_map).
    Parallel over angles; each job builds its system once.
    """
    rows = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_one_row)(params, th, energies) for th in thetas)
    Lz_map = np.array(rows, dtype=float)
    n_bad = int(np.isnan(Lz_map).sum())
    if n_bad:
        print(f"WARNING: {n_bad} of {Lz_map.size} pixels failed (stored as NaN), "
              f"W = {params['width']}")
    return Lz_map


# =======================================================================
# Plotting
# =======================================================================
def plot_Lz_map(energies, thetas, Lz_map, params,
                show_edges=False, save_path=None):
    fig, ax = plt.subplots(figsize=(7, 5.1))

    pcm = ax.pcolormesh(energies, thetas / np.pi, Lz_map,
                        cmap="magma_r", shading="auto",
                        vmin=0.0, vmax=max(np.nanmax(Lz_map), 1e-12))
    cbar = fig.colorbar(pcm, ax=ax, pad=0.02)
    cbar.set_label(r"$L_z^{\max}$", fontsize=17)
    cbar.ax.tick_params(labelsize=16)

    if show_edges:
        drawn = set()
        for (Eb, Et, label) in lead_subband_edges(params):
            for E in (Eb, Et):
                if energies.min() <= E <= energies.max():
                    key = round(E, 9)
                    if key in drawn:        # degenerate edges: draw once
                        continue
                    drawn.add(key)
                    ax.axvline(E, color="cyan", lw=0.7, ls="--", alpha=0.7)

    ax.set_xlabel(r"$E$", fontsize=17)
    ax.tick_params(axis='both', labelsize=17)
    ax.set_ylabel(r"Rotation angle $\theta/\pi$", fontsize=17)
    ax.set_title(
        f"Transmitted orbital polarization, "
        f"W = {params['width']}, L = {params['L_central']}",
        fontsize=17)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=500)
#        fig.savefig(save_path.replace(".png", ".pdf"), bbox_inches="tight", dpi=500)
    return fig, ax

def plot_Lz_phase_diagram(energies, thetas, Lz_map, params,
                 save_path=None):
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    pd = Lz_map > 1e-6

    pcm = ax.pcolormesh(energies, thetas / np.pi, pd.astype(float),
                        cmap="inferno", shading="auto",
                        vmin=0.0, vmax=max(np.nanmax(Lz_map), 1e-12))

    cbar = fig.colorbar(pcm, ax=ax, pad=0.02)
    cbar.set_label(r"$L_z^{\max}$", fontsize=15)


    ax.set_xlabel(r"$E$", fontsize=15)
    ax.set_ylabel(r"Rotation angle $\theta/\pi$", fontsize=15)
    ax.set_title(
        f"Transmitted orbital polarization, "
        f"W = {params['width']}, L2 = {params['L_central']}",
        fontsize=15)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=500)
    return fig, ax

# =======================================================================
# Fig. 6: W = 4, L_central = 400
# =======================================================================
if __name__ == "__main__":
    params = dict(
        onsite_energy=0.0,
        Vpi=-0.3,
        Vsigma=1.0,
        L=440,             # 2*20 buffer + 400 central
        L_central=400,
        width=4,
        a=1.0,
        coupling=0.5,
        interface_cutoff=1.2,   # r_c in units of a (None = nearest bond only)
        theta=0.0,
    )

    thetas = np.linspace(0.0, np.pi / 2, 401)
    energies = np.linspace(-1.5, 1.5, 401)

    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    Lz_map = map_Lz_energy_theta(params, energies, thetas, n_jobs=-1)

    np.savez(f"data/Lz_map_w{params['width']}_L{params['L_central']}.npz",
             thetas=thetas, energies=energies, Lz_map=Lz_map,
             axes="rows=thetas, cols=energies",
             params=np.array(str(params)))

    plot_Lz_map(energies, thetas, Lz_map, params,
                save_path=f"figures/fig6_Lz_map_w{params['width']}.png")
    plt.show()