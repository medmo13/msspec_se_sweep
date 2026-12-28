"""Test the claim of Wu and Tong, PRB 59, 1657 (1999), after their Eq. (11):
"by choosing 0 < w < 1, the largest eigenvalue of M' is less than unity even when |lambda_M| > 1".
M' is the SOR iteration matrix for A = I - K (identity diagonal blocks, K_ii = 0).
For random complex kernels scaled to rho(K) = 1.3, count how many have rho(M_w) >= 1 for every w on a grid 0.05..1.0.
Random kernels are not physical: this only shows the claim cannot hold for every kernel.
"""
import numpy as np
from scipy.linalg import solve_triangular

def sor(K, w, nb, b):
    n = K.shape[0]
    Kf = np.zeros_like(K)
    for i in range(nb):
        Kf[i * b:(i + 1) * b, :i * b] = K[i * b:(i + 1) * b, :i * b]
    return np.eye(n) - solve_triangular(np.eye(n) / w - Kf, np.eye(n) - K, lower=True)

def rho(M):
    return max(abs(np.linalg.eigvals(M)))

rng = np.random.default_rng(0)
ws = np.round(np.arange(0.05, 1.001, 0.05), 2)
b = 4
res = {}
for nb, ntest in ((2, 200), (6, 100)):
    nfail = 0
    for _ in range(ntest):
        K = rng.normal(size=(nb * b, nb * b)) + 1j * rng.normal(size=(nb * b, nb * b))
        for i in range(nb):
            K[i * b:(i + 1) * b, i * b:(i + 1) * b] = 0
        K *= 1.3 / rho(K)
        nfail += min(rho(sor(K, w, nb, b)) for w in ws) >= 1
    res[nb] = dict(nfail=int(nfail), ntest=ntest)
    print(f"{nb}-atom random kernels (block size {b}), rho(K)=1.3: {nfail}/{ntest} have rho(M_w) >= 1 for every w in {ws[0]}..{ws[-1]}")
import json, pathlib
(pathlib.Path(__file__).with_suffix(".json")).write_text(json.dumps({"rhoK": 1.3, "w_min": float(ws[0]), "w_max": float(ws[-1]), "block": b, **{f"atoms{k}": v for k, v in res.items()}}, indent=1))
