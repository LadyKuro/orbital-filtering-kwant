"""
Width scaling of the transmitted orbital polarization (new figure, Sec. III.D).

For each lead width W and a few rotation angles theta, the transmitted
orbital state is computed on an energy window and decomposed as

    L_z^max = f * s_perp_mix

    f            share of transmitted density in channels where both
                 (py, c) and (px, c) are open (kinematic dilution)
    s_perp_mix   density-weighted transverse pseudospin of those channels
                 for the unpolarized mixture of all injected modes
    s_perp_pure  the same average over single injected modes (no dephasing
                 between inputs)
    L_z^rms      sqrt(1/2 sum_c a_c^2), a_c = 2|D_xy|/Tr D: typical value of
                 <L_z>(x) along the lead, independent of the precession phases

Reading the result:
    s_perp_pure flat, s_perp_mix ~ W^-1/2  -> large-W quenching is
                                             depolarization by averaging
    s_perp_pure falls too                  -> conversion itself weakens
    f falls                                -> kinematic / density-weighting effect

Single (E, theta) points fluctuate strongly with W (sub-band openings,
Fabry-Perot resonances), so every quantity is averaged over the energy
window; insulating energies (T < T_MIN) are excluded and counted.

Each width is saved as soon as it finishes (data/width_scaling_w{W}.npz),
so an interrupted run only needs the missing widths.

Run from the repository root:  python scripts/fig9_width_scaling.py
Quick test (small grid):        python scripts/fig9_width_scaling.py --quick
"""

import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from joblib import Parallel, delayed, cpu_count

from orbfilter.rotated_2d import Rotated2D

# =======================================================================
# Configuration
# =======================================================================
WIDTHS = [2, 3, 4, 6, 10, 15, 20, 30, 50]          # add 100 if affordable

BASE_PARAMS = dict(                                  # as in fig7_compute_widths.py
    onsite_energy=0.0, Vpi=-0.3, Vsigma=1.0,
    L=440, L_central=400, a=1.0,
    coupling=0.5, interface_cutoff=1.2, theta=0.0,
)

THETAS = {                                           # label -> angle
    r"$\theta=0.17\pi$": 0.17 * np.pi,
    r"$\theta=0.29\pi$": 0.29 * np.pi,
    r"$\theta=0.41\pi$": 0.41 * np.pi,
    r"$\tan\theta=1/2$": np.arctan(0.5),             # commensurate
}
ENERGIES = np.linspace(0.2, 0.9, 30)                 # window avoids E = 0
T_MIN = 1e-6                                         # below: insulating, excluded

QUANTITIES = ("T", "Lz_max", "f", "s_perp_mix", "s_perp_pure",
              "purity_mix", "Lz_rms")

DATA_DIR = "data"
FIG_DIR = "figures"
N_JOBS = -1

if "--quick" in sys.argv:                            # smoke test, minutes
    WIDTHS = [2, 3, 4, 6]
    BASE_PARAMS.update(L=60, L_central=40)
    ENERGIES = np.linspace(0.2, 0.9, 6)
    DATA_DIR = "data/quick"


# =======================================================================
# Per-pixel quantities
# =======================================================================
def pure_state_s_perp(state):
    """Density-weighted mean of s_perp over single injected modes j and
    output channels c (Eq. app:pure), i.e. without dephasing between inputs."""
    A, orb, chan = state["A"], state["orb_out"], state["chan_out"]
    num = den = 0.0
    for c in state["channels"]:
        ny = np.flatnonzero((orb == 1) & (chan == c))[0]
        nx = np.flatnonzero((orb == 2) & (chan == c))[0]
        ay, ax = A[ny], A[nx]                          # arrays over inputs j
        w = np.abs(ay) ** 2 + np.abs(ax) ** 2
        num += np.sum(2 * np.abs(ay * ax))             # = sum_j w_j s_perp_j
        den += np.sum(w)
    return num / den if den > 0 else np.nan


def pixel(wire, energy):
    s = wire.transmitted_orbital_state(energy)
    a_c = s["w"] * s["s_perp"] / s["trD"] if s["trD"] > 0 else np.zeros(0)
    return dict(
        T=s["T"],
        Lz_max=s["Lz_max"],
        f=s["f"],
        s_perp_mix=s["s_perp_mean"],
        s_perp_pure=pure_state_s_perp(s) if len(s["channels"]) else np.nan,
        purity_mix=s["purity_mean"],
        Lz_rms=np.sqrt(0.5 * np.sum(a_c ** 2)),
    )


def one_angle(width, theta, energies):
    """Build the junction once for (W, theta) and scan the energy window."""
    wire = Rotated2D(**dict(BASE_PARAMS, width=width, theta=theta))
    wire.build()
    out = {q: np.full(len(energies), np.nan) for q in QUANTITIES}
    for k, E in enumerate(energies):
        try:
            for q, v in pixel(wire, E).items():
                out[q][k] = v
        except Exception as err:                       # leave NaN, report
            print(f"  W={width} theta={theta:.4f} E={E:.4f} failed: {err}")
    return out


# =======================================================================
# Batch run
# =======================================================================
def run_width(width):
    path = os.path.join(DATA_DIR, f"width_scaling_w{width}.npz")
    if os.path.exists(path):
        print(f"[W={width}] found {path}, skipping")
        return
    t0 = time.time()
    # jobs = angles x energy chunks, so all cores are busy (each job builds once)
    n_chunks = max(1, -(-cpu_count() // len(THETAS)))
    chunks = np.array_split(ENERGIES, min(n_chunks, len(ENERGIES)))
    parts = Parallel(n_jobs=N_JOBS)(
        delayed(one_angle)(width, th, ch) for th in THETAS.values() for ch in chunks)
    rows = [parts[i * len(chunks):(i + 1) * len(chunks)] for i in range(len(THETAS))]
    data = {q: np.array([np.concatenate([p[q] for p in r]) for r in rows])
            for q in QUANTITIES}                                     # (theta, E)
    np.savez_compressed(path, thetas=np.array(list(THETAS.values())),
                        theta_labels=np.array(list(THETAS)), energies=ENERGIES,
                        params=np.array(str(dict(BASE_PARAMS, width=width))),
                        **data)
    print(f"[W={width}] done in {(time.time() - t0) / 60:.1f} min")


def energy_average(width):
    """Mean and standard error over conducting energies, shape (n_theta,)."""
    d = np.load(os.path.join(DATA_DIR, f"width_scaling_w{width}.npz"))
    ok = d["T"] > T_MIN
    res = {"n_insulating": (~ok).sum(axis=1)}
    for q in QUANTITIES:
        x = np.where(ok, d[q], np.nan)
        n = np.sum(np.isfinite(x), axis=1)
        res[q] = np.nanmean(x, axis=1)
        res[q + "_err"] = np.nanstd(x, axis=1) / np.sqrt(np.maximum(n, 1))
    return res


# =======================================================================
# Plot
# =======================================================================
def plot_scaling(save_path):
    W = np.array(WIDTHS, dtype=float)
    avg = [energy_average(w) for w in WIDTHS]
    get = lambda q: np.array([a[q] for a in avg])                    # (W, theta)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(THETAS)))

    for i, (label, col) in enumerate(zip(THETAS, colors)):
        ax = axes[0]
        ax.errorbar(W, get("s_perp_pure")[:, i], get("s_perp_pure_err")[:, i],
                    color=col, marker="o", ms=4, lw=1, capsize=2)
        ax.errorbar(W, get("s_perp_mix")[:, i], get("s_perp_mix_err")[:, i],
                    color=col, marker="s", ms=4, lw=1, ls="--", capsize=2,
                    label=label)
        ax = axes[1]
        ax.errorbar(W, get("Lz_max")[:, i], get("Lz_max_err")[:, i],
                    color=col, marker="o", ms=4, lw=1, capsize=2, label=label)
        ax.plot(W, get("f")[:, i], color=col, marker="^", ms=4, lw=1, ls=":")
        ax.plot(W, get("Lz_rms")[:, i], color=col, marker="v", ms=4, lw=1, ls="-.")

    guide = W ** -0.5 * np.nanmax(get("s_perp_mix")[0]) * np.sqrt(W[0])
    axes[0].plot(W, guide, color="0.5", lw=1)
    for ax in axes:
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(WIDTHS)
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(r"width $W$")
    axes[0].text(W[-1], guide[-1], r"  $W^{-1/2}$", color="0.4", va="center")
    axes[0].set_ylabel(r"$\overline{s_\perp}$  (solid: single inputs, dashed: mixture)")
    axes[1].set_ylabel(r"$L_z^{\max}$ (solid), $f$ (dotted), $L_z^{\rm rms}$ (dash-dot)")
    axes[0].legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    n_ins = get("n_insulating")
    if n_ins.any():
        print("insulating energies excluded, rows = W, cols = theta:\n", n_ins)
    return fig


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    for w in WIDTHS:
        run_width(w)
    name = "fig9_width_scaling_quick.png" if "--quick" in sys.argv else "fig9_width_scaling.png"
    plot_scaling(os.path.join(FIG_DIR, name))
    print("figure written to", os.path.join(FIG_DIR, name))


if __name__ == "__main__":
    main()
