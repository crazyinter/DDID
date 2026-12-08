"""
内存友好的 Gram 干预 NOTEARS —— 可扩展到全转录组

显式存储每列加权 Gram A[k] 的内存是 O(d^3)，5000 维约 1TB，不可行。
利用 A[k] = G0 - X[Ik]^T X[Ik]，只存基础 Gram G0（O(d^2)）和固定的 b[k]，
每次函数评估时
    A[k] W[:,k] = G0 W[:,k] - X[Ik]^T (X[Ik] W[:,k])
G0@W 对所有列只算一次，干预修正总量约 n_int*d，与显式版本数值等价。
"""
import numpy as np
import scipy.optimize as sopt


def _precompute(X, D):
    n, d = X.shape
    X = X - X.mean(0, keepdims=True)
    G0 = X.T @ X
    int_cells = {}
    for i, j in enumerate(D):
        if j >= 0:
            int_cells.setdefault(int(j), []).append(i)
    b = np.zeros((d, d))
    for k in range(d):
        Ik = int_cells.get(k, [])
        if len(Ik):
            b[k] = G0[:, k] - X[Ik].T @ X[Ik, k]
        else:
            b[k] = G0[:, k]
    return X, G0, b, int_cells, n, d


def notears_gram_lowmem(X, D, lambda1=0.1, max_iter=60, inner_max=100,
                        h_tol=1e-8, rho_max=1e14, w_threshold=0.05, verbose=False):
    X, G0, b, int_cells, n, d = _precompute(X, D)

    def _h(W):
        M = np.eye(d) + W * W / d
        E = np.linalg.matrix_power(M, d - 1)
        return (E.T * M).sum() - d, E.T * W * 2

    def _adj(w):
        return (w[:d * d] - w[d * d:]).reshape([d, d])

    def _quad_grad(W):
        # G0@W 一次，再按列减干预外积
        grad = G0 @ W / n
        for k in range(d):
            Ik = int_cells.get(k)
            if Ik:
                grad[:, k] -= X[Ik].T @ (X[Ik] @ W[:, k]) / n
        return grad

    def _func(w):
        W = _adj(w)
        grad = _quad_grad(W) - b.T / n
        loss = float((W * (grad * n)).sum() - (b * W.T).sum()) / n
        h, G_h = _h(W)
        obj = 0.5 * loss + 0.5 * rho * h * h + alpha * h + lambda1 * w.sum()
        Gc = grad + (rho * h + alpha) * G_h
        return obj, np.concatenate([Gc + lambda1, -Gc + lambda1], axis=None)

    bnds = [(0, 0) if i == j else (0, None)
            for _ in range(2) for i in range(d) for j in range(d)]
    w, rho, alpha, h = np.zeros(2 * d * d), 1.0, 0.0, np.inf
    for it in range(max_iter):
        while rho < rho_max:
            sol = sopt.minimize(_func, w, method="L-BFGS-B", jac=True,
                                bounds=bnds, options={"maxiter": inner_max})
            w = sol.x
            h_new, _ = _h(_adj(w))
            if h_new > 0.25 * h:
                rho *= 10
            else:
                break
        h = h_new
        alpha += rho * h
        if verbose:
            print(f"  iter{it} h={h:.2e} rho={rho:.0e}")
        if h <= h_tol or rho >= rho_max:
            break

    W = _adj(w)
    if w_threshold > 0:
        W[np.abs(W) < w_threshold] = 0
    return W, w
