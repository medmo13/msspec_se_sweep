# msspec_se_sweep

Matrix-free **forward–backward regrouped multiple-scattering series** module (`K = K_f + K_b`) for photoelectron diffraction (PED) inside MsSpec, supporting fixed scattering order `m`, outward-from-emitter radial ordering, distinct-bond axial caching, and an optional mixed-precision CUDA backend (FP32 inner contractions, FP64 outer state vectors and truncation diagnostics).

> **Status:** Research companion repository released under the GNU General Public License v3.0 (GPLv3). No unpublished manuscripts are included in this repository.

## Overview

For a finite cluster of $N_{\mathrm{at}}$ atoms and total angular-momentum dimension $N = \sum_a (\ell_{\max,a} + 1)^2$, the scattering path operator satisfies

$$(\mathbf{I} - \mathbf{K})\boldsymbol{\tau} = \mathbf{b}, \qquad \mathbf{K} = \mathbf{G}_0\mathbf{T}.$$

Ordering atoms radially outward from the emitting core hole splits $\mathbf{K} = \mathbf{K}_{\mathrm{f}} + \mathbf{K}_{\mathrm{b}}$ into forward ($i > j$) and backward ($i < j$) hops. At unit damping ($\omega = 1$), the order-$m$ partial sum

$$\boldsymbol{\tau}^{(m)} = \sum_{q=0}^{m-1} \bigl[(\mathbf{I}-\mathbf{K}_{\mathrm{f}})^{-1}\mathbf{K}_{\mathrm{b}}\bigr]^q (\mathbf{I}-\mathbf{K}_{\mathrm{f}})^{-1}\mathbf{b}$$

collects all forward chains of arbitrary length and every path with at most $m-1$ backward hops. Damping ($\omega \in (0, 1]$) yields the reweighted series $\boldsymbol{\tau}^{(m)} = \sum_{q=0}^{m-1} \mathbf{M}_\omega^q \mathbf{c}_\omega$, with $\mathbf{M}_\omega = (\mathbf{I}-\omega\mathbf{K}_{\mathrm{f}})^{-1}[(1-\omega)\mathbf{I}+\omega\mathbf{K}_{\mathrm{b}}]$ and $\mathbf{c}_\omega = \omega(\mathbf{I}-\omega\mathbf{K}_{\mathrm{f}})^{-1}\mathbf{b}$.

Each scattering order requires a single streamed matrix-free pass and $O(N n_c)$ vector storage (plus a bounded optional bond cache), enabling full multiple-scattering calculations when dense LU exceeds host RAM or GPU VRAM and when the Watson path series diverges ($\rho(\mathbf{K}) \ge 1$).

## Repository Layout

```text
src/
  fortran/
    axb_mat_ms_la.f      # Driver hook inside MsSpec INV_MAT_MS
    ms_sweep_mf.f        # Matrix-free forward-backward series & distinct-bond cache
  gpu/
    ms_sweep_gpu.cu      # Mixed-precision CUDA backend (FP32 inner / FP64 outer)
scripts/
  check_paths.py         # Explicit backward-hop path enumeration verification
  check_sor_identities.py# Algebraic identity verification (Wu & Tong 1999)
  check_wutong_claim.py  # Random-kernel spectral radius tests
  fig_c10.py             # Spectral comparison script
  run_fixed_order_check.py # Fixed-order GPU verification driver
  run_exp_sbag111.py     # Substitutional Sb/Ag(111) Sb 4d validation driver
LICENSE                  # GNU General Public License v3.0
```

## Integration & Build

Drop the files under `src/fortran/` and `src/gpu/` into a matching MsSpec `phd_mi_noso_nosp_nosym` build tree and compile with OpenMP (and CUDA when enabling the GPU backend):

```bash
make phd_mi MI_CUDA=0 SWEEP_CUDA=1
```

## Key Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `MSSPEC_TEST_SWEEP_SERIES` | `0` | Set to `2` to enable the matrix-free forward–backward series |
| `MSSPEC_SWEEP_CONVERGE` | `1` | `0`: fixed scattering order `m`; `1`: optional residual-checked order selection |
| `MSSPEC_SWEEP_ORDER` | `3` | Fixed order `m` (when `CONVERGE=0`) or minimum checked order |
| `MSSPEC_SWEEP_MAXORDER` | `40` | Maximum order when `CONVERGE=1` |
| `MSSPEC_SWEEP_RTOL` | `1e-3` | Relative truncation-residual tolerance |
| `MSSPEC_SWEEP_OMEGA` | `0.75` | Damping factor $\omega \in (0, 1]$ |
| `MSSPEC_SWEEP_ORDERING` | `file` | Atom ordering: `outward` (recommended), `file`, or `shell` |
| `MSSPEC_SWEEP_SHELL_TOL` | `0.05` | Radial shell width (Å) when `ORDERING=shell` |
| `MSSPEC_SWEEP_BOND_CACHE` | `1` | Enable distinct-bond Wigner-$D$ and shell caching (`1e-5` Å dedup) |
| `MSSPEC_SWEEP_BOND_MAXMB` | `256` | Cache memory cap (MiB) |
| `MSSPEC_SWEEP_GPU` | `0` | Set to `1` to enable mixed-precision CUDA backend |
| `MSSPEC_SWEEP_GPU_GRAPH` | `1` | Enable CUDA Graph capture per scattering order |
| `MSSPEC_SWEEP_GPU_TILES` | auto | Source-atom tile count (`16` for $N_{\mathrm{at}} \ge 128$) |

When `MSSPEC_SWEEP_CONVERGE=1` and a run does not meet the target residual within `MAXORDER` (or diverges), it exits explicitly with status `STOP 96` rather than falling back silently to dense LU.

## Verification

Run the standalone algebraic checks with NumPy/SciPy:

```bash
python3 scripts/check_paths.py
python3 scripts/check_sor_identities.py
python3 scripts/check_wutong_claim.py
```

## Author & Acknowledgements

- **Author:** Mohammed Benaissa — Abou Bekr Belkaid University of Tlemcen, Tlemcen, Algeria  
  Email: `med.benaissa.dz@gmail.com` · ORCID: [0000-0003-4727-3658](https://orcid.org/0000-0003-4727-3658)
- **Acknowledgements:** Didier Sébilleau for inspiring this research, useful discussions, and providing the MsSpec codebase. Development and optimization were assisted through the Google Antigravity for Science program (Google DeepMind).

## License

Distributed under the **GNU General Public License v3.0 (GPLv3)**. See [LICENSE](LICENSE).
