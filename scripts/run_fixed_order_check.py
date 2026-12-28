"""Verify fixed-order mode (MSSPEC_SWEEP_CONVERGE=0, MSSPEC_SWEEP_ORDER=m)
on all 7 crossover cases + Sb/Ag(111) with outward ordering and MP GPU backend.
Zero /tmp writes.
"""
import json, math, os, pathlib, re, subprocess
import numpy as np

ROOT = pathlib.Path("/home/mohammed/Desktop/REAL-WORK/msspec_sweep_se_gpu")
WORK = ROOT / "work" / "fixed_order_check"
WORK.mkdir(parents=True, exist_ok=True)
SRC = str(ROOT / "code" / "src")
PY = "/home/mohammed/Desktop/REAL-WORK/msspec_SE_SWEEP/msspec_standard/_venv/bin/python"
RSI_CHILD = ROOT / "work" / "rsi_lab" / "rsi_child.py"
SBAG_CHILD = ROOT / "work" / "exp_sbag111" / "sbag_child.py"
SBAG_CL = ROOT / "work" / "exp_sbag111" / "sbag_cfg1.json"
CURVES_NPZ = pathlib.Path("/home/mohammed/Desktop/REAL-WORK/Conv_EYE/results/exp_sbag111/curves.npz")
OUT_JSON = ROOT / "work" / "fixed_order_results.json"

SPECS = [
    ("au_30_polar", 15),
    ("mgo_30_polar", 14),
    ("cu_500_polar", 8),
    ("cu_200_polar", 15),
    ("cu_800_polar", 8),
    ("gaas_707_20", 14),
    ("cu_335_80", 22),
    ("sbag111", 26),
]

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

def parse_log(txt):
    info = {"n": None, "orders": None, "res": None, "vram_mib": None, "solve_s": None, "nchk": None, "inv_s": None}
    for ln in txt.splitlines():
        s = ln.strip()
        if s.startswith("MSSPEC_SWEEP_MF unknowns,atoms,rhs ="):
            info["n"] = int(s.split("=")[1].split()[0])
        elif s.startswith("MSSPEC_INV_MAT_MS seconds je ="):
            info["inv_s"] = float(s.split()[-1].replace("D", "E"))
        elif s.startswith("MSSPEC_SWEEP_GPU_MP vram_mib,solve_s"):
            p = s.split("=")[1].split()
            info["vram_mib"] = float(p[0])
            info["solve_s"] = float(p[1])
            if len(p) >= 6:
                info["nchk"] = int(p[5])
        elif s.startswith("MSSPEC_SWEEP_STATUS je,converged,orders,res,omega ="):
            p = s.split("=")[1].split()
            info["orders"] = int(p[2])
            info["res"] = float(p[3].replace("D", "E"))
    return info

def main():
    z = np.load(CURVES_NPZ)
    i80_exp, lu80 = z["I80_exp"], z["hv80_cfg1_lu20t"]
    out = {"mode": "fixed_order (MSSPEC_SWEEP_CONVERGE=0, outward, MP GPU, omega=0.75)", "cases": {}}
    for case, m in SPECS:
        out_j = WORK / f"{case}.json"
        out_l = WORK / f"{case}.log"
        wdir = WORK / f"w_{case}"
        if out_j.exists():
            out_j.unlink()
        env = os.environ.copy()
        env.update({
            "TMPDIR": str(WORK), "MPLCONFIGDIR": str(WORK), "PYTHONPATH": SRC,
            "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
            "MSSPEC_TREE_ACTION_THREADS": "4", "MSSPEC_TREE_ACTION_AXIAL": "1",
            "MSSPEC_TREE_GEOMETRY_CACHE": "0",
            "MSSPEC_TEST_SWEEP_SERIES": "2", "MSSPEC_CPEB_FAST_ACTION": "1",
            "MSSPEC_SWEEP_CONVERGE": "0", "MSSPEC_SWEEP_ORDER": str(m),
            "MSSPEC_SWEEP_MAXORDER": str(m), "MSSPEC_SWEEP_RTOL": "1e-3",
            "MSSPEC_SWEEP_OMEGA": "0.75",
            "MSSPEC_SWEEP_BOND_CACHE": "1", "MSSPEC_SWEEP_BOND_MAXMB": "256",
            "MSSPEC_SWEEP_GPU": "1", "MSSPEC_SWEEP_ORDERING": "outward",
            "MSSPEC_SWEEP_GPU_GRAPH": "1", "MSSPEC_SWEEP_GPU_FAST_CHECK": "1",
            "MSSPEC_SWEEP_GPU_TILES": "16",
        })
        if case == "sbag111":
            cmd = [PY, str(SBAG_CHILD), str(SBAG_CL), "80.0", "47.0", "inversion_cpu", "0", str(out_j), str(wdir)]
        else:
            cmd = [PY, str(RSI_CHILD), case, "inversion_cpu", str(out_j), str(wdir)]
        with out_l.open("w") as lf:
            p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=180)
        info = parse_log(out_l.read_text(errors="replace"))
        if p.returncode != 0 or not out_j.exists():
            print(f"{case} (m={m}): FAIL rc={p.returncode} info={info}", flush=True)
            out["cases"][case] = {"status": "FAIL", "m": m, "rc": p.returncode, **info}
            continue
        d = json.loads(out_j.read_text())
        rec = {"status": "PASS", "m": m, **info, "dt_s": d["dt_s"], "hwm_mib": d["hwm_mib"]}
        if case == "sbag111":
            cs81 = fold_c3v(np.asarray(d["cs"], float))
            ra_e, r_e = metrics_exp(cs81, i80_exp)
            rec["ra_exp"] = ra_e
            rec["r_exp"] = r_e
            rec["rel_l2_lu"] = float(np.linalg.norm(cs81 - lu80) / np.linalg.norm(lu80))
            rec["one_minus_r_lu"] = float(1.0 - np.corrcoef(cs81, lu80)[0, 1])
        out["cases"][case] = rec
        print(f"{case:14s} m={m:2d} orders={info['orders']} nchk={info['nchk']} solve={info['solve_s']:.4f}s dt={d['dt_s']:.3f}s vram={info['vram_mib']:.1f}MiB res={info['res']:.3e}" +
              (f" Ra={rec['ra_exp']:.4f} r={rec['r_exp']:.4f} relLU={rec['rel_l2_lu']:.2e}" if case == "sbag111" else ""), flush=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
