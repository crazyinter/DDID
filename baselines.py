"""观测基线（仅用对照细胞）的纯 NumPy/sklearn 实现，全部返回连续权重矩阵。

  golem      等方差高斯似然 + log-det 项，无环软约束（Ng et al., 2020）；
  genie3     额外树回归的逐节点特征重要性（Huynh-Thu et al., 2010）；
  mutual     逐节点互信息回归；
  pearson    相关系数绝对值（对称输出，方向 N/A）。

这些方法不做阈值化，连续 AUPRC 直接在返回的原始权重上计算。
"""
import numpy as np
import scipy.optimize as sopt
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import mutual_info_regression


def _h(W, d):
    M = np.eye(d) + W * W / d
    E = np.linalg.matrix_power(M, d - 1)
    return (E.T * M).sum() - d, E.T * W * 2.0


def golem(X, lambda1=0.1, max_iter=60, inner_max=100,
          h_tol=1e-8, rho_max=1e14, random_state=0):
    """等方差似然 GOLEM：0.5/n||X-XW||^2 - log|det(I-W)| + lambda1||W||1。"""
    n, d = X.shape
    X = X - X.mean(0, keepdims=True)

    def adj(w):
        return (w[:d * d] - w[d * d:]).reshape([d, d])

    def func(w):
        W = adj(w)
        R = X - X @ W
        A = np.eye(d) - W
        sign, logdet = np.linalg.slogdet(A)
        loss = 0.5 / n * (R ** 2).sum() - logdet
        G = -1.0 / n * X.T @ R + np.linalg.inv(A).T
        h, G_h = _h(W, d)
        obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * w.sum()
        Gc = G + (rho * h + alpha) * G_h
        return obj, np.concatenate([Gc + lambda1, -Gc + lambda1], axis=None)

    # Both split parts are constrained non-negative off-diagonal so w_plus + w_minus
    # is a real L1 penalty; free signs would let the objective drift to -infinity
    # along a direction that leaves W = w_plus - w_minus unchanged.
    bnds = [(0, 0) if i == j else (0, None)
            for _ in range(2) for i in range(d) for j in range(d)]
    w, rho, alpha, h = np.zeros(2 * d * d), 1.0, 0.0, np.inf
    for _ in range(max_iter):
        while rho < rho_max:
            sol = sopt.minimize(func, w, method="L-BFGS-B", jac=True,
                                bounds=bnds, options={"maxiter": inner_max})
            w = sol.x
            h_new, _ = _h(adj(w), d)
            if h_new > 0.25 * h:
                rho *= 10
            else:
                break
        h = h_new
        alpha += rho * h
        if h <= h_tol or rho >= rho_max:
            break
    return adj(w)


def genie3(X, n_estimators=100, random_state=0, n_jobs=-1):
    """额外树特征重要性，W[j,k] = 特征 j 对目标 k 的重要性。"""
    n, d = X.shape
    X = X - X.mean(0, keepdims=True)
    W = np.zeros((d, d))
    for k in range(d):
        feat = np.delete(np.arange(d), k)
        rf = ExtraTreesRegressor(n_estimators=n_estimators,
                                 random_state=random_state + k, n_jobs=n_jobs)
        rf.fit(X[:, feat], X[:, k])
        W[feat, k] = rf.feature_importances_
    return W


def mutual(X, random_state=0):
    """逐节点互信息。"""
    n, d = X.shape
    X = X - X.mean(0, keepdims=True)
    W = np.zeros((d, d))
    for k in range(d):
        feat = np.delete(np.arange(d), k)
        mi = mutual_info_regression(X[:, feat], X[:, k],
                                   random_state=random_state)
        W[feat, k] = mi
    return W


def pearson(X):
    """相关系数绝对值，对称。"""
    X = X - X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True)
    C = X.T @ X / len(X)
    C = C / (sd.T @ sd)
    np.fill_diagonal(C, 0)
    return np.abs(C)
