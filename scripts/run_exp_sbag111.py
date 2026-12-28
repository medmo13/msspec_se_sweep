"""Run pure MS_SWEEP_MF (outward, MP GPU) on Cruguel et al. (1997) Sb/Ag(111) Sb 4d
(hv = 80 eV, ke = 47 eV, N = 20,096, 6.02 GiB dense, rho(K) = 2.59) and compare
against digitized experiment, exact LU (curves.npz), and factorised series (order 6).
"""
import csv, json, math, os, pathlib, shutil, subprocess, time
import numpy as np
from ase import Atoms
from ase.build import fcc111

ROOT = pathlib.Path("/home/mohammed/Desktop/REAL-WORK/msspec_sweep_se_gpu")
WORK = ROOT / "work" / "exp_sbag111"
WORK.mkdir(parents=True, exist_ok=True)
SRC = str(ROOT / "code" / "src")
PY = "/home/mohammed/Desktop/REAL-WORK/msspec_SE_SWEEP/msspec_standard/_venv/bin/python"
EXP_CSV = pathlib.Path("/home/mohammed/Desktop/REAL-WORK/Conv_EYE/results/exp_sbag111/exp_cruguel1997_digitized.csv")
CURVES_NPZ = pathlib.Path("/home/mohammed/Desktop/REAL-WORK/Conv_EYE/results/exp_sbag111/curves.npz")

def build_sbag_cluster(radius=13.0, a=4.0853):
    slab = fcc111("Ag", size=(17, 17, 7), a=a)
    pos = slab.get_positions()
    ztop = pos[:, 2].max()
    cands = np.where(np.abs(pos[:, 2] - ztop) < 0.05)[0]
    cx, cy = pos[:, 0].mean(), pos[:, 1].mean()
    ei = cands[int(np.argmin(np.hypot(pos[cands, 0] - cx, pos[cands, 1] - cy)))]
    rel = pos - pos[ei]
    l2 = np.where((rel[:, 2] < -1.5) & (rel[:, 2] > -3.0))[0]
    j0 = l2[int(np.argmin(np.hypot(rel[l2, 0], rel[l2, 1])))]
    ang = math.atan2(rel[j0, 1], rel[j0, 0])
    ca, sa = math.cos(-ang), math.sin(-ang)
    R = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    rel = rel @ R.T
    keep = np.linalg.norm(rel, axis=1) <= radius
    s_pos = rel[keep].copy()
    ai = int(np.argmin(np.linalg.norm(s_pos, axis=1)))
    s_pos -= s_pos[ai]
    syms = ["Ag"] * len(s_pos)
    syms[ai] = "Sb"
    return syms, s_pos, ai

def fold_c3v(cs_half):
    left = 0.5 * (cs_half + cs_half[::-1])
    out = np.empty(81, dtype=float)
    out[:41] = left
    out[40:] = left
    return out

def norm01(a):
    return (a - np.min(a)) / max(float(np.max(a) - np.min(a)), 1e-30)

def metrics_exp(sim, exp):
    s, e = norm01(sim), norm01(exp)
    ra = float(np.sum((s - e) ** 2) / np.sum(s ** 2 + e ** 2))
    r = float(np.corrcoef(s, e)[0, 1]) if np.std(s) > 0 else 0.0
    return ra, r

CHILD = WORK / "sbag_child.py"
CHILD.write_text(r'''
import json, pathlib, resource, shutil, sys, time
import numpy as np
from ase import Atoms
from msspec.calculator import MSSPEC

cl_j, hv_s, ke_s, algo, ord_s, out_j, wdir = sys.argv[1:8]
shutil.rmtree(wdir, ignore_errors=True)
cld = json.loads(pathlib.Path(cl_j).read_text())
cl = Atoms(symbols=cld["syms"], positions=cld["pos"], pbc=False)
cl.absorber = int(cld["abs"])

t0 = time.perf_counter()
c = MSSPEC(spectroscopy="PED", algorithm=algo, polarization="linear_qOz", folder=wdir, nthreads=4)
c.source_parameters.set_parameter("energy", float(hv_s))
c.source_parameters.set_parameter("theta", 45.0)
c.source_parameters.set_parameter("phi", 0.0)
c.muffintin_parameters.set_parameter("interstitial_potential", 20.0)
c.calculation_parameters.set_parameter("vibrational_damping", None)
if algo.startswith("expansion"):
    c.calculation_parameters.set_parameter("RA_cutoff", 4)
    c.calculation_parameters.set_parameter("scattering_order", int(ord_s))
c.set_atoms(cl)
phi_grid = np.linspace(0.0, 120.0, 41)
d = c.get_phi_scan(level="4d", kinetic_energy=float(ke_s), theta=40.0, phi=phi_grid)
dt = time.perf_counter() - t0
ds = d.get_last_dset()
hwm_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
c.shutdown()
pathlib.Path(out_j).write_text(json.dumps({
    "nat": len(cl), "dt_s": dt, "hwm_mib": hwm_mib,
    "phi": np.asarray(ds.phi, float).tolist(),
    "cs": np.asarray(ds.cross_section, float).tolist(),
}))
''')

def parse_log(txt):
    info = {"n": None, "orders": None, "res": None, "conv": None, "solve_s": None, "vram_mib": None, "stop96": False}
    for ln in txt.splitlines():
        s = ln.strip()
        if "STOP 96" in s: info["stop96"] = True
        if s.startswith("MSSPEC_SWEEP_MF unknowns,atoms,rhs ="):
            info["n"] = int(s.split("=")[1].split()[0])
        elif s.startswith("MSSPEC_SWEEP_GPU_MP vram_mib,solve_s"):
            p = s.split("=")[1].split()
            info["vram_mib"], info["solve_s"] = float(p[0]), float(p[1])
        elif s.startswith("MSSPEC_SWEEP_STATUS je,converged,orders,res,omega ="):
            p = s.split("=")[1].split()
            info["conv"], info["orders"], info["res"] = int(p[1]), int(p[2]), float(p[3].replace("D", "E"))
    return info

def main():
    syms, pos, ai = build_sbag_cluster()
    cl_j = WORK / "sbag_cfg1.json"
    cl_j.write_text(json.dumps({"syms": syms, "pos": pos.tolist(), "abs": int(ai)}))
    z = np.load(CURVES_NPZ)
    phi_exp = z["phi_exp"]
    i80_exp, i90_exp = z["I80_exp"], z["I90_exp"]
    lu80, se80 = z["hv80_cfg1_lu20t"], z["hv80_cfg1_se_ra4_n6"]
    print(f"Loaded Sb/Ag(111): nat={len(syms)}, lu80 vs exp: Ra={metrics_exp(lu80, i80_exp)[0]:.4f} r={metrics_exp(lu80, i80_exp)[1]:.4f}")

    results = {"meta": {"nat": len(syms), "hv": 80.0, "ke": 47.0, "v0": 20.0}, "runs": {}}
    # Run pure MS_SWEEP_MF (outward, MP GPU) at omega=0.70, 0.75, 0.65 (rho=2.59 is very stiff!)
    for om in [0.75, 0.65, 0.55]:
        tag = f"sw80_out_om{int(round(om*100))}"
        out_j, out_l, wdir = WORK / f"{tag}.json", WORK / f"{tag}.log", WORK / f"w_{tag}"
        if out_j.exists(): out_j.unlink()
        env = os.environ.copy()
        env.update({
            "TMPDIR": str(WORK), "MPLCONFIGDIR": str(WORK), "PYTHONPATH": SRC,
            "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
            "MSSPEC_TREE_ACTION_THREADS": "4", "MSSPEC_TREE_ACTION_AXIAL": "1",
            "MSSPEC_TREE_GEOMETRY_CACHE": "0",
            "MSSPEC_TEST_SWEEP_SERIES": "2", "MSSPEC_CPEB_FAST_ACTION": "1",
            "MSSPEC_SWEEP_CONVERGE": "1", "MSSPEC_SWEEP_ORDER": "3",
            "MSSPEC_SWEEP_MAXORDER": "60", "MSSPEC_SWEEP_RTOL": "1e-3",
            "MSSPEC_SWEEP_OMEGA": str(om),
            "MSSPEC_SWEEP_BOND_CACHE": "1", "MSSPEC_SWEEP_BOND_MAXMB": "256",
            "MSSPEC_SWEEP_GPU": "1", "MSSPEC_SWEEP_ORDERING": "outward",
            "MSSPEC_SWEEP_GPU_GRAPH": "1", "MSSPEC_SWEEP_GPU_FAST_CHECK": "1",
            "MSSPEC_SWEEP_GPU_TILES": "16",
        })
        with out_l.open("w") as lf:
            p = subprocess.run([PY, str(CHILD), str(cl_j), "80.0", "47.0", "inversion_cpu", "0", str(out_j), str(wdir)],
                               env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=180)
        info = parse_log(out_l.read_text(errors="replace"))
        if p.returncode != 0 or not out_j.exists():
            print(f"{tag}: FAIL rc={p.returncode} info={info}", flush=True)
            results["runs"][tag] = {"status": "STOP_96" if info["stop96"] else "FAIL", "rc": p.returncode, **info}
            continue
        d = json.loads(out_j.read_text())
        cs81 = fold_c3v(np.asarray(d["cs"], float))
        ra_e, r_e = metrics_exp(cs81, i80_exp)
        rel_lu = float(np.linalg.norm(cs81 - lu80) / np.linalg.norm(lu80))
        r_lu = float(np.corrcoef(cs81, lu80)[0, 1])
        print(f"{tag}: PASS N={info['n']} it={info['orders']} solve={info['solve_s']:.3f}s dt={d['dt_s']:.3f}s "
              f"vram={info['vram_mib']:.1f}MiB hwm={d['hwm_mib']:.1f}MiB res={info['res']:.2e} | "
              f"vs EXP: Ra={ra_e:.4f} r={r_e:.4f} | vs LU: relL2={rel_lu:.2e} r={r_lu:.6f}", flush=True)
        results["runs"][tag] = {
            "status": "PASS", "omega": om, **info, "dt_s": d["dt_s"], "hwm_mib": d["hwm_mib"],
            "ra_exp": ra_e, "r_exp": r_e, "rel_l2_lu": rel_lu, "r_lu": r_lu,
            "cs81": cs81.tolist(),
        }
        break  # Stop once first omega converges cleanly!

    # Also run factorised series order 6 on same stack
    tag = "se80_o6"
    out_j, out_l, wdir = WORK / f"{tag}.json", WORK / f"{tag}.log", WORK / f"w_{tag}"
    env = os.environ.copy()
    env.update({"TMPDIR": str(WORK), "MPLCONFIGDIR": str(WORK), "PYTHONPATH": SRC, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"})
    with out_l.open("w") as lf:
        p = subprocess.run([PY, str(CHILD), str(cl_j), "80.0", "47.0", "expansion_factorised_gpu", "6", str(out_j), str(wdir)],
                           env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=120)
    if p.returncode == 0 and out_j.exists():
        d = json.loads(out_j.read_text())
        cs81 = fold_c3v(np.asarray(d["cs"], float))
        ra_e, r_e = metrics_exp(cs81, i80_exp)
        print(f"{tag}: PASS dt={d['dt_s']:.3f}s | vs EXP: Ra={ra_e:.4f} r={r_e:.4f}", flush=True)
        results["runs"][tag] = {"status": "PASS", "dt_s": d["dt_s"], "ra_exp": ra_e, "r_exp": r_e, "cs81": cs81.tolist()}

    results["exp"] = {"phi": phi_exp.tolist(), "i80": i80_exp.tolist(), "lu80": lu80.tolist(), "se80_ref": se80.tolist()}
    (WORK / "sbag111_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Saved sbag111_results.json", flush=True)

if __name__ == "__main__":
    main()
