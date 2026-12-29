<p align="center">
  <img src="docs/assets/msspec_se_sweep_banner.svg" alt="msspec_se_sweep banner" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/medmo13/msspec_se_sweep/actions/workflows/ci.yml"><img src="https://github.com/medmo13/msspec_se_sweep/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://github.com/medmo13/msspec_se_sweep/releases/tag/v0.0.1"><img src="https://img.shields.io/badge/release-v0.0.1-blue.svg" alt="Release v0.0.1"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPLv3-green.svg" alt="License: GPL-3.0"/></a>
  <img src="https://img.shields.io/badge/Fortran%20%7C%20OpenMP-CUDA-0ea5e9.svg" alt="Fortran OpenMP CUDA"/>
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB.svg" alt="Python 3.8+"/>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#key-capabilities">Capabilities</a> ·
  <a href="#results-preview">Results Preview</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#environment-variables">Environment Variables</a> ·
  <a href="#verification">Verification</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Overview

`msspec_se_sweep` provides the complete, standalone, buildable **MsSpec** codebase integrating a matrix-free **forward–backward regrouped multiple-scattering series** ($\mathbf{K} = \mathbf{K}_{\mathrm{f}} + \mathbf{K}_{\mathrm{b}}$) for photoelectron diffraction (PED), with radial outward atom ordering, distinct-bond caching, OpenMP CPU execution, and mixed-precision CUDA acceleration.

Quantitative PED solves the finite-cluster multiple-scattering equation

$$(\mathbf{I} - \mathbf{K})\,\boldsymbol{\tau} = \mathbf{b}, \qquad \mathbf{K} = \mathbf{G}_0\mathbf{T},$$

where $\mathbf{G}_0$ is the free-electron propagator, $\mathbf{T}$ collects the single-site atomic scattering matrices, and $\mathbf{b}$ is the dipole-excited core-hole source. Ordering atomic sites radially outward from the emitting core hole splits $\mathbf{K} = \mathbf{K}_{\mathrm{f}} + \mathbf{K}_{\mathrm{b}}$ into outgoing ($i > j$) and backscattering ($i < j$) blocks. At fixed scattering order $m$ and damping $\omega \in (0, 1]$, the partial sum is

$$\boldsymbol{\tau}^{(m)} = \sum_{q=0}^{m-1} \mathbf{M}_\omega^{\,q}\mathbf{c}_\omega, \qquad \mathbf{M}_\omega = (\mathbf{I} - \omega\mathbf{K}_{\mathrm{f}})^{-1}\!\left[(1 - \omega)\mathbf{I} + \omega\mathbf{K}_{\mathrm{b}}\right], \qquad \mathbf{c}_\omega = \omega(\mathbf{I} - \omega\mathbf{K}_{\mathrm{f}})^{-1}\mathbf{b}.$$

Each scattering order performs one streamed matrix-free pass storing only vectors of length $N$ per dipole-allowed source column, enabling converged calculations both at low kinetic energies ($\rho(\mathbf{K}) \ge 1$) and on clusters exceeding dense matrix-inversion memory.

## Key Capabilities

| Component | Physical & Numerical Features |
| --- | --- |
| **Complete MsSpec tree (`code/`)** | Full Python, Fortran, and C++/CUDA build including `PHAGEN`, dense matrix inversion, factorised Rehr–Albers series, and the forward–backward series |
| **Matrix-free CPU solver (`ms_sweep_mf.f`)** | OpenMP-parallel forward–backward series supporting fixed-order ($m$) and residual-checked modes with radial outward ordering |
| **Mixed-precision CUDA backend (`ms_sweep_gpu.cu`)** | Single-precision inner propagator contractions with double-precision state vectors, residuals, and CUDA graph capture |
| **Distinct-bond caching** | Deduplicates equivalent Wigner-$D$ rotations and axial translation factors within $10^{-5}$ Å up to a configurable memory cap |
| **Automated verification (`./install.sh --test`)** | Self-contained Au(001) `30 eV` polar PED check vs. exact dense matrix inversion (`LU`) on both CPU and CUDA GPUs |

## Results Preview

1D polar ($\theta$) scans comparing exact **Matrix Inversion (LU)**, the outward **Forward–Backward series** ($\omega = 0.75$), and the **Standard Rehr–Albers series** (order 6) across divergent ($\rho(\mathbf{K}) \ge 1$) and convergent ($\rho(\mathbf{K}) < 1$) regimes:

<p align="center">
  <img src="docs/assets/fig_theta_materials.png" alt="1D polar scans vs LU and standard series" width="92%"/>
</p>

Full-hemisphere 2D stereographic projection maps (`4,369` directions, $r = \tan(\theta/2)$) comparing **Matrix Inversion (LU)**, **Forward–Backward series**, and signed residual $\Delta I / I_{\max}$:

<p align="center">
  <img src="docs/assets/fig_stereo_materials.png" alt="2D stereographic projection maps vs LU" width="90%"/>
</p>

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
├── docs/assets/             # Hero banner and verification plots
├── examples/                # Runnable verification example (LU vs. forward–backward series)
├── scripts/                 # Algebraic checks and validation scripts
├── .github/                 # CI workflow and issue templates
├── install.sh               # Automated build, optional pip install, and verification script
├── CHANGELOG.md             # Release notes (starting at v0.0.1)
├── CONTRIBUTING.md          # Contribution guide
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

Pass `--pip` to install `msspec` into the active Python environment (`./install.sh --pip --cuda --test`), or override `PYTHON=/path/to/python`, `CUDA_ARCH=...`, or `SWEEP_CUDA_ARCH=...`.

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

Run the automated build test and standalone algebraic checks:

```bash
./install.sh --test
python3 scripts/check_paths.py
python3 scripts/check_sor_identities.py
python3 scripts/check_wutong_claim.py
```

## Acknowledgements

This work builds on the MsSpec package provided by Didier Sébilleau. Code development and optimization were assisted using Google Antigravity for Science (Google DeepMind).

## Citation

If you use this software in published work, please cite [`CITATION.cff`](CITATION.cff) together with the MsSpec reference:

```bibtex
@software{benaissa_msspec_se_sweep_2026,
  author  = {Benaissa, Mohammed},
  title   = {msspec\_se\_sweep: Matrix-Free Forward--Backward Multiple-Scattering Series for MsSpec},
  version = {0.0.1},
  year    = {2026},
  url     = {https://github.com/medmo13/msspec_se_sweep},
  license = {GPL-3.0-or-later}
}
```

- D. Sébilleau, C. R. Natoli, G. M. Gavaza, H. Zhao, F. Da Pieve, and K. Hatada, *Computer Physics Communications* **182**, 2567–2579 (2011).

## License

Distributed under the GNU General Public License v3.0 (`GPL-3.0-or-later`). See [`LICENSE`](LICENSE).
