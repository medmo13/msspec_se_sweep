"""Verification example: Au(001) low-energy polar PED scan (30 eV, Au 4f).

Compares exact dense matrix inversion (LU) against the matrix-free
forward-backward multiple-scattering series (K = K_f + K_b) with radial
outward atom ordering and damping omega = 0.75.

Usage:
    python3 examples/run_forward_backward_example.py [--gpu] [--outdir DIR]
"""
import argparse
import csv
import os
import pathlib
import shutil
import subprocess
import sys
import time
import numpy as np


def _worker(mode, outdir, gpu, omega, rtol, max_order):
    env_mode = os.environ.copy()
    if mode == "fb":
        env_mode["MSSPEC_TEST_SWEEP_SERIES"] = "2"
        env_mode["MSSPEC_SWEEP_ORDERING"] = "outward"
        env_mode["MSSPEC_SWEEP_OMEGA"] = str(omega)
        env_mode["MSSPEC_SWEEP_CONVERGE"] = "1"
        env_mode["MSSPEC_SWEEP_ORDER"] = "3"
        env_mode["MSSPEC_SWEEP_MAXORDER"] = str(max_order)
        env_mode["MSSPEC_SWEEP_RTOL"] = str(rtol)
        env_mode["MSSPEC_SWEEP_GPU"] = "1" if gpu else "0"
        if gpu:
            env_mode["MSSPEC_CPEB_FAST_ACTION"] = "1"
    else:
        env_mode["MSSPEC_TEST_SWEEP_SERIES"] = "0"
        env_mode["MSSPEC_SWEEP_GPU"] = "0"

    code = f"""
import csv, pathlib, shutil, time
from ase.build import bulk
from msspec.calculator import MSSPEC
from msspec.utils import hemispherical_cluster, get_atom_index

out = pathlib.Path({str(outdir)!r})
calc_dir = out / 'calc_{mode}'
shutil.rmtree(calc_dir, ignore_errors=True)
t0 = time.time()
cl = hemispherical_cluster(bulk('Au', crystalstructure='fcc', a=4.078), planes=3, emitter_plane=2)
cl.absorber = get_atom_index(cl, 0, 0, 0)
calc = MSSPEC(spectroscopy='PED', algorithm='inversion', folder=str(calc_dir))
calc.set_atoms(cl)
data = calc.get_theta_scan(level='4f', kinetic_energy=30.0).get_last_dset()
csv_path = out / '{mode}.csv'
with open(csv_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['theta_deg', 'intensity'])
    w.writerows(zip(data.theta, data.cross_section))
print(f'RESULT {mode} atoms={{len(cl)}} npts={{len(data.theta)}} wall_s={{time.time()-t0:.2f}}')
calc.shutdown()
shutil.rmtree(calc_dir, ignore_errors=True)
"""
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env_mode,
        text=True,
        capture_output=True,
    )
    elapsed = time.time() - t0
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        sys.exit(f"ERROR: {mode} run failed with exit code {proc.returncode}")
    return proc.stdout + proc.stderr, elapsed


def _load_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    theta = np.array([float(r[0]) for r in rows])
    val = np.array([float(r[1]) for r in rows])
    return theta, val


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", action="store_true", help="Enable mixed-precision CUDA backend")
    ap.add_argument("--outdir", default="./.verify_tmp/example_out", help="Output directory")
    ap.add_argument("--omega", type=float, default=0.75, help="Damping factor omega")
    ap.add_argument("--rtol", type=float, default=1e-3, help="Residual tolerance")
    ap.add_argument("--max-order", type=int, default=40, help="Maximum scattering order")
    ap.add_argument("--tol-l2", type=float, default=1e-2, help="Pass threshold on relative L2 error")
    args = ap.parse_args()

    out = pathlib.Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TMPDIR", str(out))
    os.environ.setdefault("MPLCONFIGDIR", str(out / "mplconfig"))

    lu_log, lu_s = _worker("lu", out, False, args.omega, args.rtol, args.max_order)
    fb_log, fb_s = _worker("fb", out, args.gpu, args.omega, args.rtol, args.max_order)

    for line in (lu_log + "\n" + fb_log).splitlines():
        if any(k in line for k in ("RESULT ", "MSSPEC_SWEEP_STATUS", "MSSPEC_SWEEP_GPU_MP", "MSSPEC_SWEEP_ORDERING")):
            print(line)

    if args.gpu and "MSSPEC_SWEEP_GPU_MP" not in fb_log:
        sys.exit("ERROR: --gpu was requested, but MSSPEC_SWEEP_GPU_MP did not execute!")
    if "MSSPEC_SWEEP_STATUS" not in fb_log:
        sys.exit("ERROR: forward-backward series did not report MSSPEC_SWEEP_STATUS!")

    theta_lu, i_lu = _load_csv(out / "lu.csv")
    theta_fb, i_fb = _load_csv(out / "fb.csv")
    if len(theta_lu) != len(theta_fb) or not np.allclose(theta_lu, theta_fb, atol=1e-6):
        sys.exit("ERROR: angle grids do not match between LU and forward-backward runs.")

    rel_l2 = float(np.linalg.norm(i_fb - i_lu) / np.linalg.norm(i_lu))
    corr = float(np.corrcoef(i_fb, i_lu)[0, 1])
    print(f"Comparison: rel_L2 = {rel_l2:.3e}, Pearson r = {corr:.6f}, wall(LU) = {lu_s:.2f} s, wall(FB) = {fb_s:.2f} s")
    if rel_l2 >= args.tol_l2:
        sys.exit(f"ERROR: rel_L2 {rel_l2:.3e} >= threshold {args.tol_l2:.3e}")
    print(f"Verification PASSED (rel_L2 = {rel_l2:.3e} < {args.tol_l2:.3e}, backend = {'GPU' if args.gpu else 'CPU'}).")


if __name__ == "__main__":
    main()
