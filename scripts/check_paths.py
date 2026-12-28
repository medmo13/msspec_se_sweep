"""E0: order-m sweep partial sum == explicit sum over all scattering paths with at most m-1 backward hops.

Toy kernel: 5 atoms, scalar blocks (one channel per atom), K_ii = 0 (no self-scattering), rho(K) > 1.
A path j0 -> j1 -> ... -> jL contributes K[jL,jL-1] ... K[j1,j0] b[j0]; a hop j -> i is forward if i > j.
Paths with at most m-1 backward hops have length <= m*(n-1) + (m-1), so the explicit sum is finite.
"""
import itertools, numpy as np
rng = np.random.default_rng(1)
n = 5
K = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); np.fill_diagonal(K, 0)
K *= 1.25 / np.max(np.abs(np.linalg.eigvals(K)))         # rho(K) = 1.25: Watson series diverges
b = rng.normal(size=n) + 1j * rng.normal(size=n)
Kf, Kb = np.tril(K, -1), np.triu(K, 1)
Linv = np.linalg.inv(np.eye(n) - Kf)
def sweep(m):
    x = np.zeros(n, complex)
    for _ in range(m):
        x = x + Linv @ (b - (np.eye(n) - K) @ x)
    return x
def paths(m):
    total = np.zeros(n, complex)
    # dynamic enumeration over (current atom, backward hops used) with explicit path extension
    frontier = [((j,), b[j], 0) for j in range(n)]
    while frontier:
        new = []
        for p, amp, nb in frontier:
            total[p[-1]] += amp
            for i in range(n):
                if i == p[-1]: continue
                nb2 = nb + (i < p[-1])
                if nb2 <= m - 1: new.append((p + (i,), K[i, p[-1]] * amp, nb2))
        frontier = new
    return total
for m in (1, 2, 3):
    xs, xp = sweep(m), paths(m)
    print(f"m={m}: max |sweep - explicit path sum| = {np.max(np.abs(xs - xp)):.2e}  (|x| ~ {np.max(np.abs(xs)):.2f})")
w = [np.linalg.norm(sum(np.linalg.matrix_power(K, k) @ b for k in range(N))) for N in (5, 10, 20)]
print("rho(K) =", round(float(np.max(np.abs(np.linalg.eigvals(K)))), 3), " Watson partial-sum norms (5,10,20 terms):", [round(v, 1) for v in w])
M = np.eye(n) - Linv @ (np.eye(n) - K)
print("rho(sweep operator) =", round(float(np.max(np.abs(np.linalg.eigvals(M)))), 3))
