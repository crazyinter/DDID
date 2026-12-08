"""
Intervention-aware NOTEARS —— DDID 的正式结构求解器，支持 profiled 与 equal
两个方差模式，分别对应正文式 (3) 与式 (4)。

对节点 k，列掩码 C[i,k] 在干预该节点的细胞上为 0，
其余为 1；参与计数、残差平方和与闭式方差分别为

    n_k    = sum_i C[i,k]
    sse_k  = sum_i C[i,k] R[i,k]^2
    sigma_k^2 = sse_k / n_k,   R = X - C * (X W)

把 sigma 剖面化（解析解代回）后，数据损失及其对 W[:,k] 的梯度为

    L(W)   = 1/2 sum_k [1 + log(sse_k / n_k)]
    G[:,k] = (A_k W[:,k] - b_k) / sse_k

其中 A_k、b_k 是节点 k 在 C[:,k]=1 细胞上的 Gram 与交叉项。本模块给出三个
数值等价的后端：
    "raw"     直接由残差累加，便于核验；
    "gram"    显式缓存每节点 A_k（O(d^3) 内存，小规模最快）；
    "lowmem"  只存基础 Gram G0 与固定项，求值时重建干预修正（O(d^2) 内存）。

同时返回阈值化前的连续权重 W_raw 与阈值化后的 W，AUPRC 等无阈值指标必须在
W_raw 上计算。无环约束 h(W) = tr(M^d) - d，M = I + (W*W)/d。
"""
import numpy as np
import scipy.optimize as sopt


def column_mask(D, d):
    """由一维干预目标 D 构造列掩码 C（n x d），对照细胞整行为 1。"""
    C = np.ones((len(D), d))
    idx = np.where(D >= 0)[0]
    C[idx, D[D >= 0]] = 0.0
    return C


def h_and_grad(W, d):
    """无环函数 h = tr(M^d) - d 及其梯度 2 E^T * W，E = M^(d-1)。"""
    M = np.eye(d) + W * W / d
    E = np.linalg.matrix_power(M, d - 1)
    h = (E.T * M).sum() - d
    return h, E.T * W * 2.0


# --------------------------------------------------------------------------
# 后端一：原始残差，直接核验 sigma_k^2 = sse_k / n_k
# --------------------------------------------------------------------------
def _raw_precompute(X, C, Mobs=None):
    n, d = X.shape
    if Mobs is None:
        Mobs = np.ones((n, d))
    Wt = Mobs * C
    nk = Wt.sum(axis=0)
    return X, Wt, nk


def _raw_value(W, X, Wt, nk):
    pred = X @ W
    R = X - Wt * pred          # 权重为 0 的位置残差退化为 X，但不进入 sse
    sse = (Wt * R ** 2).sum(axis=0)
    # 未归一化梯度 g_raw = A_k w_k - b_k = -X^T (Wt R)；归一化在主函数按方差模式做
    g_raw = -(X.T @ (Wt * R))
    return sse, g_raw


# --------------------------------------------------------------------------
# 共享的 Gram 预计算
# --------------------------------------------------------------------------
def _gram_terms(X, C):
    """返回显式 A（d x d x d）、b（d x d）、c（d）、nk（d）。"""
    n, d = X.shape
    G0 = X.T @ X
    # 干预细胞按目标节点归集
    target = np.where(C == 0)
    groups = {}
    for i, k in zip(target[0], target[1]):
        groups.setdefault(int(k), []).append(i)
    A = np.zeros((d, d, d))
    b = np.zeros((d, d))
    c = np.zeros(d)
    nk = np.full(d, float(n))
    for k in range(d):
        Ik = groups.get(k, [])
        if Ik:
            Xk = X[Ik]
            A[k] = G0 - Xk.T @ Xk
            b[k] = G0[:, k] - Xk.T @ Xk[:, k]
            c[k] = G0[k, k] - (Xk[:, k] ** 2).sum()
            nk[k] = n - len(Ik)
        else:
            A[k] = G0
            b[k] = G0[:, k]
            c[k] = G0[k, k]
    return A, b, c, nk, groups


def _gram_value(W, A, b, c):
    d = W.shape[0]
    sse = np.zeros(d)
    g_raw = np.zeros((d, d))
    for k in range(d):
        Aw = A[k] @ W[:, k]
        sse[k] = c[k] - 2.0 * b[k] @ W[:, k] + W[:, k] @ Aw
        g_raw[:, k] = Aw - b[k]
    return sse, g_raw


# --------------------------------------------------------------------------
# 后端三：低内存，只存 G0 与固定项
# --------------------------------------------------------------------------
def _lowmem_precompute(X, C):
    n, d = X.shape
    G0 = X.T @ X
    target = np.where(C == 0)
    groups = {}
    for i, k in zip(target[0], target[1]):
        groups.setdefault(int(k), []).append(i)
    b = np.zeros((d, d))
    c = np.zeros(d)
    nk = np.full(d, float(n))
    for k in range(d):
        Ik = groups.get(k, [])
        if Ik:
            Xk = X[Ik]
            b[k] = G0[:, k] - Xk.T @ Xk[:, k]
            c[k] = G0[k, k] - (Xk[:, k] ** 2).sum()
            nk[k] = n - len(Ik)
        else:
            b[k] = G0[:, k]
            c[k] = G0[k, k]
    return X, G0, b, c, nk, groups


def _lowmem_value(W, X, G0, b, c, nk, groups):
    d = W.shape[0]
    base = G0 @ W                       # 所有列共享
    sse = np.zeros(d)
    g_raw = np.zeros((d, d))
    for k in range(d):
        Aw = base[:, k].copy()
        Ik = groups.get(k)
        if Ik:
            Aw -= X[Ik].T @ (X[Ik] @ W[:, k])
        sse[k] = c[k] - 2.0 * b[k] @ W[:, k] + W[:, k] @ Aw
        g_raw[:, k] = Aw - b[k]
    return sse, g_raw


# --------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------
def profiled_notears(X, D, Mobs=None, lambda1=0.1, max_iter=60, inner_max=100,
                     h_tol=1e-8, rho_max=1e14, w_threshold=0.3,
                     backend="lowmem", variance="profiled", verbose=False):
    """variance='profiled' gives the per-node heteroscedastic profiled objective;
    variance='equal' gives the homoscedastic shared-variance squared loss. The two are
    alternative supported modes sharing the same Gram precomputation; neither is
    designated as the default."""
    n, d = X.shape
    X = X - X.mean(0, keepdims=True)
    C = column_mask(D, d)
    if variance not in ("profiled", "equal"):
        raise ValueError(f"unknown variance {variance}")
    if Mobs is not None and backend != "raw" and not np.all(np.asarray(Mobs) == 1):
        raise ValueError("non-trivial Mobs is only handled by backend='raw'; "
                         "the gram/lowmem paths use the column mask alone")
    # Count the cells that actually enter each node's likelihood: the column mask
    # times the observation mask Mobs (raw backend), so a fully missing response is
    # caught before a divide-by-zero instead of being counted against the column.
    eff_weight = np.asarray(Mobs, float) * C if Mobs is not None else C
    if np.any(nk_check := (eff_weight.sum(axis=0) <= 0)):
        raise ValueError("each node needs at least one unmasked cell; "
                         "nodes with n_k=0: %s" % np.where(nk_check)[0])

    if backend == "raw":
        pre = _raw_precompute(X, C, Mobs)
        nk = pre[2]

        def value(W):
            return _raw_value(W, *pre)
    elif backend == "gram":
        A, b, c, nk, _ = _gram_terms(X, C)

        def value(W):
            return _gram_value(W, A, b, c)
    elif backend == "lowmem":
        Xc, G0, b, c, nk, groups = _lowmem_precompute(X, C)

        def value(W):
            return _lowmem_value(W, Xc, G0, b, c, nk, groups)
    else:
        raise ValueError(f"unknown backend {backend}")

    def adj(w):
        return (w[:d * d] - w[d * d:]).reshape([d, d])

    SSE_EPS = 1e-12

    def func(w):
        W = adj(w)
        sse, g_raw = value(W)
        h, G_h = h_and_grad(W, d)
        if variance == "profiled":
            # The floor enters as an additive epsilon inside the log, so the analytic
            # derivative g_raw/(sse+eps) matches the objective on both sides of the
            # floor instead of treating a clamped node as a constant with nonzero grad.
            sse_eps = sse + SSE_EPS
            loss = 0.5 * (1.0 + np.log(sse_eps / nk)).sum()
            G = g_raw / sse_eps
        else:
            # Equal mode is a plain squared loss with no log or reciprocal. A clearly
            # negative sse means the Gram precomputation is numerically inconsistent,
            # so fail loudly instead of clamping it away; only roundoff-level negative
            # values are treated as zero.
            neg_tol = SSE_EPS * max(1.0, float(np.abs(sse).max()))
            if np.any(sse < -neg_tol):
                raise FloatingPointError(
                    "negative residual sse in equal mode (min=%.3e); the Gram "
                    "precomputation is numerically inconsistent" % float(sse.min()))
            sse_pos = np.maximum(sse, 0.0)
            loss = 0.5 / n * sse_pos.sum()
            G = g_raw / n
        obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * w.sum()
        Gc = G + (rho * h + alpha) * G_h
        return obj, np.concatenate([Gc + lambda1, -Gc + lambda1], axis=None)

    bnds = [(0, 0) if i == j else (0, None)
            for _ in range(2) for i in range(d) for j in range(d)]
    w, rho, alpha, h = np.zeros(2 * d * d), 1.0, 0.0, np.inf
    last_status = {"success": None, "message": None}
    exit_reason = "max_iter"
    n_outer = 0
    for it in range(max_iter):
        while rho < rho_max:
            sol = sopt.minimize(func, w, method="L-BFGS-B", jac=True,
                                bounds=bnds, options={"maxiter": inner_max})
            w = sol.x
            last_status = {"success": bool(sol.success), "message": str(sol.message)}
            h_new, _gh = h_and_grad(adj(w), d)
            if h_new > 0.25 * h:
                rho *= 10
            else:
                break
        h = h_new
        n_outer = it + 1
        alpha += rho * h
        if verbose:
            print(f"  iter {it} h={h:.2e} rho={rho:.1e}")
        if h <= h_tol:
            # Acyclicity feasibility is separate from whether the last L-BFGS-B call
            # reported success; both are recorded in diag rather than merged into one
            # "converged" flag.
            exit_reason = "acyclic_feasible"
            break
        if rho >= rho_max:
            exit_reason = "rho_max"
            break

    W_raw = adj(w)
    W = W_raw.copy()
    if w_threshold > 0:
        W[np.abs(W) < w_threshold] = 0
    sse, _graw = value(W_raw)
    diag = {"sse": sse, "sigma2": sse / nk, "nk": nk,
            "h": h, "acyclicity_feasible": bool(h <= h_tol),
            "backend": backend, "variance": variance,
            "exit_reason": exit_reason, "optimizer_success": last_status["success"],
            "optimizer_message": last_status["message"], "n_outer_iter": n_outer}
    return W, W_raw, diag
