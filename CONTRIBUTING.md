# Contributing to `msspec_se_sweep`

Contributions improving numerical accuracy, portability, documentation, or test coverage are welcome.

## Development Workflow

1. Fork the repository and create a topic branch.
2. Build and verify locally on CPU (and GPU if CUDA hardware is available):
   ```bash
   ./install.sh --test
   python3 scripts/check_paths.py
   python3 scripts/check_sor_identities.py
   python3 scripts/check_wutong_claim.py
   ```
3. Keep compiled artifacts (`.so`, `.o`, `.mod`) and scratch directories out of Git commits.
4. Open a pull request describing the physical/numerical motivation and verification output.

## Reporting Issues

Use the GitHub issue templates to report build failures, unexpected convergence behavior, or feature requests. Include your OS, compiler (`gfortran --version`, `nvcc --version`), Python version, and minimal reproduction command.
