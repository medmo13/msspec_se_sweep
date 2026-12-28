# msspec_se_sweep

Complete, standalone, buildable **MsSpec** codebase integrating the matrix-free **forward–backward regrouped multiple-scattering series** ($\mathbf{K} = \mathbf{K}_{\mathrm{f}} + \mathbf{K}_{\mathrm{b}}$) for photoelectron diffraction (PED), with radial outward atom ordering, distinct-bond caching, OpenMP CPU execution, and mixed-precision CUDA acceleration.

## Overview

Quantitative PED solves the finite-cluster multiple-scattering linear system

$$(\mathbf{I} - \mathbf{K})\,\boldsymbol{\tau} = \mathbf{b}, \qquad \mathbf{K} = \mathbf{G}_0\mathbf{T},$$

where $\mathbf{G}_0$ is the free-electron propagator, $\mathbf{T}$ collects the single-site atomic scattering matrices, and $\mathbf{b}$ is the dipole-excited core-hole source. Direct dense matrix inversion requires $O(N^2)$ storage, while the standard Watson path series diverges whenever the spectral radius satisfies $\rho(\mathbf{K}) \ge 1$ (common at low kinetic energies $E_k \lesssim 100\text{ eV}$ and for strongly scattering crystals).

Ordering atomic sites radially outward from the emitting core hole splits the kernel into outgoing ($\mathbf{K}_{\mathrm{f}}$, $i > j$) and backscattering ($\mathbf{K}_{\mathrm{b}}$, $i < j$) parts. At fixed scattering order $m$ and damping $\omega \in (0, 1]$, the partial sum is

$$\boldsymbol{\tau}^{(m)} = \sum_{q=0}^{m-1} \mathbf{M}_\omega^{\,q}\mathbf{c}_\omega, \qquad \mathbf{M}_\omega = (\mathbf{I} - \omega\mathbf{K}_{\mathrm{f}})^{-1}\!\left[(1 - \omega)\mathbf{I} + \omega\mathbf{K}_{\mathrm{b}}\right], \qquad \mathbf{c}_\omega = \omega(\mathbf{I} - \omega\mathbf{K}_{\mathrm{f}})^{-1}\mathbf{b}.$$

Each scattering order performs one streamed matrix-free pass storing only vectors of length $N$ per dipole-allowed source column.

## Features

- **Complete runnable MsSpec package:** Full Fortran, Python, and C++/CUDA build tree (`code/`) including `PHAGEN`, matrix inversion, factorised Rehr–Albers series expansion, and the matrix-free forward–backward series.
- **Fixed-order and residual-checked modes:** Supports fixed scattering order $m$ (`MSSPEC_SWEEP_CONVERGE=0`) with a single post-order residual diagnostic, and optional residual-checked stopping (`MSSPEC_SWEEP_CONVERGE=1`).
- **Radial outward ordering and bond caching:** Orders atoms outward from the emitter and caches distinct Wigner-$D$ rotations and axial translation factors up to a configurable memory cap.
- **CPU (OpenMP) and CUDA GPU backends:** Builds cleanly on CPU with `gfortran`/`OpenMP` and on NVIDIA GPUs with `CUDA=1` (single-precision inner contractions with double-precision state vectors and residuals).
- **Self-contained verification:** Includes `./install.sh --test` (Au(001) `4f` at `30 eV` vs. dense LU) and algebraic verification scripts in `scripts/`.

## Repository Structure

```text
msspec_se_sweep/
├── code/                    # Complete MsSpec source tree (Python, Fortran, C++/CUDA, docs)
│   └── src/msspec/spec/fortran/
│       ├── phd_mi_noso_nosp_nosym/
│       │   ├── axb_mat_ms_la.f        # Solver dispatch & environment-variable controls
│       │   ├── ms_sweep_mf.f          # Matrix-free OpenMP CPU forward–backward series
│       │   └── ms_sweep_gpu_stub.f    # CPU-only stub when SWEEP_CUDA=0
│       └── gpu/
│           └── ms_sweep_gpu.cu        # Mixed-precision CUDA forward–backward backend
├── examples/                # Runnable verification example (LU vs. forward–backward series)
├── scripts/                 # Algebraic checks and figure/validation scripts
├── install.sh               # Automated build, optional pip install, and verification script
├── CITATION.cff             # Citation metadata
├── .zenodo.json             # Zenodo archive metadata
└── LICENSE                  # GNU General Public License v3.0
```

## Installation

### Prerequisites

- Linux with `gfortran`, `make`, `LAPACK`/`BLAS`, and `OpenMP`
- Python $\ge 3.5$ with `numpy`, `scipy`, and `ase` (plus `meson` and `ninja` on Python $\ge 3.12$)
- Optional: NVIDIA CUDA Toolkit (`nvcc`) for `--cuda` GPU acceleration

### Build and Verify (CPU)

```bash
git clone https://github.com/medmo13/msspec_se_sweep.git
cd msspec_se_sweep
./install.sh --test
```

### Build and Verify (CPU + CUDA GPU)

```bash
./install.sh --cuda --test
```

Pass `--pip` to install `msspec` directly into the active Python environment (`./install.sh --pip --cuda --test`), or override `PYTHON=/path/to/python`, `CUDA_ARCH=sm_86`, or `SWEEP_CUDA_ARCH=sm_86`.

## Quickstart

```bash
export PYTHONPATH="$PWD/code/src:${PYTHONPATH:-}"
export MSSPEC_TEST_SWEEP_SERIES=2
export MSSPEC_SWEEP_ORDERING=outward
export MSSPEC_SWEEP_OMEGA=0.75
export MSSPEC_SWEEP_CONVERGE=0
export MSSPEC_SWEEP_ORDER=15
export MSSPEC_CPEB_FAST_ACTION=1 # required for bond-cache / GPU backend
export MSSPEC_SWEEP_GPU=0        # set to 1 when built with --cuda
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

python3 examples/run_forward_backward_example.py
```

Add `--gpu` when built with `./install.sh --cuda` to exercise the mixed-precision CUDA backend.

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `MSSPEC_TEST_SWEEP_SERIES` | `0` | Set to `2` to enable the matrix-free forward–backward series |
| `MSSPEC_SWEEP_CONVERGE` | `1` | `0`: fixed scattering order $m$; `1`: residual-checked order selection |
| `MSSPEC_SWEEP_ORDER` | `3` | Fixed order $m$ (`CONVERGE=0`) or minimum checked order (`CONVERGE=1`) |
| `MSSPEC_SWEEP_MAXORDER` | `40` | Maximum scattering order when `CONVERGE=1` |
| `MSSPEC_SWEEP_RTOL` | `1e-3` | Relative truncation-residual tolerance $\varepsilon$ |
| `MSSPEC_SWEEP_OMEGA` | `0.75` | Real damping parameter $\omega \in (0, 1]$ |
| `MSSPEC_SWEEP_ORDERING` | `file` | Atom ordering: `outward`, `file`, or `shell` |
| `MSSPEC_SWEEP_SHELL_TOL` | `0.05` | Radial shell width (Å) when `ORDERING=shell` |
| `MSSPEC_SWEEP_BOND_CACHE` | `1` | Enable distinct-bond Wigner-$D$ and shell caching ($10^{-5}$ Å tolerance) |
| `MSSPEC_SWEEP_BOND_MAXMB` | `256` | Cache memory cap (MiB) |
| `MSSPEC_CPEB_FAST_ACTION` | `0` | Set to `1` to enable fast axial bond-cache path (required for GPU backend) |
| `MSSPEC_SWEEP_GPU` | `0` | Set to `1` to enable the mixed-precision CUDA backend |
| `MSSPEC_SWEEP_GPU_GRAPH` | `1` | Enable CUDA graph capture per scattering order |
| `MSSPEC_SWEEP_GPU_TILES` | `0` (`auto`) | Source-atom tile count (`0` selects automatically) |
| `MSSPEC_SWEEP_GPU_FAST_CHECK` | `1` | Zero-atomic FP64 residual check trigger when `CONVERGE=1` |

## Verification

Run the standalone algebraic checks with:

```bash
python3 scripts/check_paths.py
python3 scripts/check_sor_identities.py
python3 scripts/check_wutong_claim.py
```

Additional drivers in `scripts/` reproduce the fixed-order checks (`run_fixed_order_check.py`), experimental Sb/Ag(111) comparison (`run_exp_sbag111.py`), and spectral-radius figure (`fig_c10.py`). Scripts referencing external digitized experimental data accept paths via environment variables or local placement.

## Acknowledgements

This work builds on the MsSpec package provided by Didier Sébilleau. Code development and optimization were assisted using Google Antigravity for Science (Google DeepMind).

## Citation

If you use this software in published work, please cite it using [`CITATION.cff`](CITATION.cff) together with the MsSpec reference:

- D. Sébilleau, C. R. Natoli, G. M. Gavaza, H. Zhao, F. Da Pieve, and K. Hatada, *Computer Physics Communications* **182**, 2567–2579 (2011).

## License

Distributed under the GNU General Public License v3.0 (`GPL-3.0-or-later`). See [`LICENSE`](LICENSE).
