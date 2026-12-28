"""Two checks used in the article (Sec. 2):
(1) The MsSpec sweep matrix M_w = I - (w^-1 I - K_f)^-1 (I - K) equals Wu-Tong's Eq. (11),
    M' = (I - w K_f)^-1 [(1-w) I + w K_b], with L = K_f (forward, block lower) and U = K_b.
(2) For two atoms (two blocks, zero diagonal blocks), rho(M_1) = rho(K)^2.
Random complex kernels with zero diagonal blocks; prints the largest deviation found.
"""
import numpy as np
from scipy.linalg import solve_triangular

rng = np.random.default_rng(3)

def split(K, nb, b):
    Kf = np.zeros_like(K)
    for i in range(nb):
        Kf[i * b:(i + 1) * b, :i * b] = K[i * b:(i + 1) * b, :i * b]
    return Kf, K - Kf

def kernel(nb, b):
    K = rng.normal(size=(nb * b, nb * b)) + 1j * rng.normal(size=(nb * b, nb * b))
    for i in range(nb):
        K[i * b:(i + 1) * b, i * b:(i + 1) * b] = 0
    return K

rho = lambda M: max(abs(np.linalg.eigvals(M)))
dev1 = 0.0
for _ in range(50):
    nb, b, w = 5, 4, rng.uniform(0.3, 1.2)
    K = kernel(nb, b); Kf, Kb = split(K, nb, b); I = np.eye(nb * b)
    M = I - solve_triangular(I / w - Kf, I - K, lower=True)
    Mp = solve_triangular(I - w * Kf, (1 - w) * I + w * Kb, lower=True)
    dev1 = max(dev1, np.abs(M - Mp).max() / np.abs(M).max())
print(f"(1) max relative difference M_w vs Wu-Tong M' over 50 kernels: {dev1:.2e}")
dev2 = 0.0
for _ in range(50):
    K = kernel(2, 4); Kf, _ = split(K, 2, 4); I = np.eye(8)
    M1 = I - solve_triangular(I - Kf, I - K, lower=True)
    dev2 = max(dev2, abs(rho(M1) - rho(K) ** 2) / rho(K) ** 2)
print(f"(2) max relative difference rho(M_1) vs rho(K)^2, two atoms, 50 kernels: {dev2:.2e}")
import json, pathlib
(pathlib.Path(__file__).with_suffix(".json")).write_text(json.dumps({"dev_eq11": dev1, "dev_rho2": dev2}, indent=1))
