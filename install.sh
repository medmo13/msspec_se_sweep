#!/usr/bin/env bash
# Build and optionally pip-install + verify MsSpec with the matrix-free
# forward-backward multiple-scattering series (K = K_f + K_b).
# Usage:
#   ./install.sh [--pip] [--cuda] [--test]
#   PYTHON=/path/to/python ./install.sh [--pip] [--cuda] [--test]

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DO_PIP=0
DO_TEST=0
CUDA="${CUDA:-0}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --pip)
            DO_PIP=1
            ;;
        --test)
            DO_TEST=1
            ;;
        --cuda)
            CUDA=1
            ;;
        -h|--help)
            cat <<'EOF'
Usage: ./install.sh [--pip] [--test] [--cuda]

Options:
  --pip    Install code/src into the target Python environment via pip
           (--no-build-isolation --no-deps).
  --cuda   Build CUDA=1 GPU-accelerated extensions (including ms_sweep_gpu.cu).
  --test   Run examples/run_forward_backward_example.py and verify agreement
           between the forward-backward series and dense matrix inversion (LU).

Environment:
  PYTHON           Python executable to build and test against (default: python3).
  CUDA             Set CUDA=1 to build GPU kernels (or pass --cuda).
  CUDA_ARCH        nvcc target architecture (default: native).
  SWEEP_CUDA_ARCH  nvcc target architecture for ms_sweep_gpu.cu (default: native).
EOF
            exit 0
            ;;
        *)
            echo "ERROR: unknown option '$1' (see --help)" >&2
            exit 2
            ;;
    esac
    shift
done

if [ -n "${PYTHON:-}" ]; then
    PY="$PYTHON"
elif command -v python3 >/dev/null 2>&1; then
    PY="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    PY="$(command -v python)"
else
    echo "ERROR: could not find python3 or python; set PYTHON=/path/to/python." >&2
    exit 1
fi

if ! command -v "$PY" >/dev/null 2>&1; then
    echo "ERROR: Python executable '$PY' not found." >&2
    exit 1
fi
PY="$(command -v "$PY")"
export PATH="$(dirname "$PY"):$PATH"

for tool in gfortran make; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "ERROR: required build tool '$tool' not found on PATH." >&2
        exit 1
    fi
done

"$PY" - <<'PYEOF'
import shutil
import sys

if sys.version_info < (3, 5):
    sys.exit(f"ERROR: Python >= 3.5 required, found {sys.version.split()[0]}.")

missing = []
for pkg in ("numpy", "scipy", "ase"):
    try:
        __import__(pkg)
    except ImportError:
        missing.append(pkg)

if missing:
    sys.exit(
        f"ERROR: missing required Python package(s): {', '.join(missing)}. "
        "Install dependencies from code/src/pip.freeze (or pip install numpy scipy ase)."
    )

try:
    import numpy.f2py  # noqa: F401
except Exception as exc:
    sys.exit(f"ERROR: numpy.f2py failed to import: {exc}")

if sys.version_info >= (3, 12):
    has_meson = shutil.which("meson") is not None
    has_ninja = shutil.which("ninja") is not None
    if not (has_meson and has_ninja):
        print(
            "WARNING: Python >= 3.12 detected and 'meson'/'ninja' not both found on PATH.\n"
            "         numpy.f2py requires meson + ninja on Python >= 3.12.\n"
            "         If the build fails, install them with: pip install meson ninja",
            file=sys.stderr,
        )
PYEOF

echo "Building MsSpec extensions with $PY (CUDA=$CUDA, SWEEP_CUDA=$CUDA) ..."
make -C "$ROOT/code" pybinding NO_VENV=1 CUDA="$CUDA" SWEEP_CUDA="$CUDA" PYTHON="$PY"

mkdir -p "$ROOT/code/src/msspec/_native/cpu"
ln -sf ../../spec/fortran/build/msspec_mode_cpu/_phd_mi_noso_nosp_nosym.so \
    "$ROOT/code/src/msspec/_native/cpu/_phd_mi_noso_nosp_nosym.so"

if [ "$DO_PIP" -eq 1 ]; then
    echo "Installing msspec into $PY via pip ..."
    "$PY" -m pip install --no-build-isolation --no-deps "$ROOT/code/src"
fi

if [ "$DO_TEST" -eq 1 ]; then
    VERIFY_DIR="$ROOT/.verify_tmp"
    rm -rf "$VERIFY_DIR"
    mkdir -p "$VERIFY_DIR/mplconfig" "$VERIFY_DIR/out"
    cleanup() {
        rm -rf "$VERIFY_DIR"
    }
    trap cleanup EXIT

    export TMPDIR="$VERIFY_DIR"
    export MPLCONFIGDIR="$VERIFY_DIR/mplconfig"

    echo "Running forward-backward series vs. dense LU verification test (CUDA=$CUDA) ..."
    TEST_ARGS=("--outdir" "$VERIFY_DIR/out")
    if [ "$CUDA" -eq 1 ]; then
        TEST_ARGS+=("--gpu")
    fi
    if [ "$DO_PIP" -eq 1 ]; then
        env -u PYTHONPATH OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
            "$PY" "$ROOT/examples/run_forward_backward_example.py" "${TEST_ARGS[@]}"
    else
        PYTHONPATH="$ROOT/code/src" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
            "$PY" "$ROOT/examples/run_forward_backward_example.py" "${TEST_ARGS[@]}"
    fi
fi

cat <<EOF

Build complete. Enable the matrix-free forward-backward series with:
EOF
if [ "$DO_PIP" -eq 0 ]; then
    echo "  export PYTHONPATH=\"$ROOT/code/src:\${PYTHONPATH:-}\""
fi
cat <<'EOF'
  export MSSPEC_TEST_SWEEP_SERIES=2
  export MSSPEC_SWEEP_ORDERING=outward
  export MSSPEC_SWEEP_OMEGA=0.75
  export MSSPEC_SWEEP_CONVERGE=0
  export MSSPEC_SWEEP_ORDER=15
  export MSSPEC_CPEB_FAST_ACTION=1  # required for bond-cache / GPU backend
  export MSSPEC_SWEEP_GPU=0         # set to 1 when built with --cuda
  export OMP_NUM_THREADS=4
  export OPENBLAS_NUM_THREADS=1
EOF
