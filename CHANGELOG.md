# Changelog

All notable changes to `msspec_se_sweep` are documented in this file.

## [0.0.1] - 2026-12-29

### Added
- Complete, standalone, buildable `MsSpec` codebase integrating the matrix-free forward–backward regrouped multiple-scattering series (`K = K_f + K_b`, radial outward atom ordering, damping `omega`, fixed-order and residual-checked modes).
- OpenMP CPU solver (`ms_sweep_mf.f`) and mixed-precision CUDA backend (`ms_sweep_gpu.cu`) with distinct-bond Wigner-$D$ caching.
- Portable `./install.sh` build and verification script supporting CPU-only (`--test`), CUDA (`--cuda --test`), and `--pip` installation, including matching `ms_sweep_gpu_solve` CPU stub and multi-CUDA `libcudart` detection.
- Self-contained `examples/run_forward_backward_example.py` verifying low-energy Au(001) `30 eV` polar PED against exact dense matrix inversion (`LU`).
- Standalone algebraic verification scripts (`check_paths.py`, `check_sor_identities.py`, `check_wutong_claim.py`), custom SVG banner, GitHub Actions CI, issue templates, `CITATION.cff`, and `.zenodo.json`.
