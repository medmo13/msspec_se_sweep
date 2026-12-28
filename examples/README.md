# Examples

Run the self-contained low-energy Au(001) `4f` polar PED scan (`30 eV`) comparing exact dense LU inversion against the matrix-free forward–backward series (`K = K_f + K_b`, radial outward ordering, `ω = 0.75`):

```bash
# CPU (Fortran/OpenMP)
PYTHONPATH=code/src python3 examples/run_forward_backward_example.py

# CUDA GPU (mixed precision, after building with ./install.sh --cuda)
PYTHONPATH=code/src python3 examples/run_forward_backward_example.py --gpu
```
