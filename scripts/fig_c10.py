"""Figure for claim C10: can some omega <= 1 always make the sweep converge?
Left: distribution of min over omega (0.05..1.0) of rho(M_omega) for random complex kernels with zero
diagonal blocks scaled to rho(K) = 1.3 (same generator and seed as check_wutong_claim.py), 2 and 6 atoms.
Right: rho(K) and rho(M_0.9) of the 12 MsSpec kernels (msspec_standard/spectra/spectra_summary.csv).
Output: article/figures/fig_c10.pdf, .png, .csv (plotted values) and scripts/fig_c10.json (numbers for make_numbers.py).
"""
import csv, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve_triangular

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE.parent / "figures"

def sor(K, w, nb, b):
    n = K.shape[0]
    Kf = np.zeros_like(K)
    for i in range(nb):
        Kf[i * b:(i + 1) * b, :i * b] = K[i * b:(i + 1) * b, :i * b]
    return np.eye(n) - solve_triangular(np.eye(n) / w - Kf, np.eye(n) - K, lower=True)

rho = lambda M: max(abs(np.linalg.eigvals(M)))
rng = np.random.default_rng(0)
ws = np.round(np.arange(0.05, 1.001, 0.05), 2)
b = 4
best = {}
for nb, ntest in ((2, 200), (6, 100)):
    vals = []
    for _ in range(ntest):
        K = rng.normal(size=(nb * b, nb * b)) + 1j * rng.normal(size=(nb * b, nb * b))
        for i in range(nb):
            K[i * b:(i + 1) * b, i * b:(i + 1) * b] = 0
        K *= 1.3 / rho(K)
        vals.append(min(rho(sor(K, w, nb, b)) for w in ws))
    best[nb] = np.array(vals)
    print(f"{nb} atoms: {np.sum(best[nb] >= 1)}/{ntest} with min_w rho(M_w) >= 1; median {np.median(best[nb]):.3f}")

rows = list(csv.DictReader(open(ROOT / "msspec_standard/spectra/spectra_summary.csv")))
print("spectra_summary.csv columns:", list(rows[0].keys()))
phys = [(r["name"], float(r["rho_K"]), float(r["rho_M"])) for r in rows if float(r["omega"]) == 0.9]
print(f"{len(phys)} physical kernels at omega 0.9; max rho(M_0.9) = {max(p[2] for p in phys):.3f}")

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 1.0, "xtick.direction": "out", "ytick.direction": "out"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
top = max(best[2].max(), best[6].max())
bins = np.concatenate([np.arange(0, 1.0, 0.025), np.arange(1.0, top + 0.0251, 0.025)])  # one edge exactly at 1
a1.hist(best[2], bins=bins, alpha=0.6, color="#C0392B", label="random, 2 atoms (200)")
a1.hist(best[6], bins=bins, alpha=0.6, color="#1F77B4", label="random, 6 atoms (100)")
a1.axvline(1, color="k", ls="--", lw=1)
a1.text(0.985, a1.get_ylim()[1] * 0.95, r"$\rho=1$", ha="right", va="top", fontsize=8)
a1.set_xlabel(r"best $\rho(\mathbf{M}_\omega)$ over $\omega\in[0.05,1]$")
a1.set_ylabel("number of kernels")
a1.legend(frameon=False, fontsize=7, loc="upper left")
x = np.array([p[1] for p in phys]); y = np.array([p[2] for p in phys])
a2.scatter(x, y, s=18, color="#138A72", zorder=3, label="Physical scattering kernel")
a2.axhline(1, color="k", ls="--", lw=1); a2.axvline(1, color="0.6", ls=":", lw=1)
a2.text(2.15, 1.03, r"$\mathbf{M}_{0.9}$ diverges above", ha="right", va="bottom", fontsize=7)
a2.text(1.02, 0.05, "Watson diverges", ha="left", va="bottom", fontsize=7, color="0.4")
a2.set_xlabel(r"$\rho(\mathbf{K})$ (Watson)")
a2.set_ylabel(r"$\rho(\mathbf{M}_{0.9})$ (forward–backward)")
a2.set_ylim(0, 1.2)
for ax, lab in ((a1, "(a)"), (a2, "(b)")):
    ax.text(-0.16, 1.04, lab, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "fig_c10.pdf"); fig.savefig(OUT / "fig_c10.png", dpi=150)
with open(OUT / "fig_c10.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["panel", "label", "rho_K", "best_or_rho_M"])
    for nb in (2, 6):
        for v in best[nb]: wr.writerow(["a", f"random_{nb}atoms", 1.3, f"{v:.6g}"])
    for nm, rk, rm in phys: wr.writerow(["b", nm, rk, rm])
import json
(HERE / "fig_c10.json").write_text(json.dumps({"median2": float(np.median(best[2])), "median6": float(np.median(best[6])),
    "nfail2": int(np.sum(best[2] >= 1)), "nfail6": int(np.sum(best[6] >= 1)), "nphys": len(phys),
    "max_rhoM09": max(p[2] for p in phys), "max_rhoK": max(p[1] for p in phys)}, indent=1))
print("wrote", OUT / "fig_c10.pdf", "and .csv")
