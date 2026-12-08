"""Self-built low-rank linear comparator (rank-m factor DAG), pure NumPy.

This is not the official DCD-FG training stack. It factorizes a signed real matrix
    W = U @ V,  U [d x m], V [m x d]
and applies the NOTEARS acyclicity h(W) and L1 on the factors, with the same
augmented-Lagrangian mechanism as the main solver. The data term is the node
Gaussian likelihood under the intervention mask, evaluated through the low-memory
Gram path (O(d^2) memory); the explicit per-node Gram tensor is never allocated.
Factor gradients follow the matrix chain rule
    dL/dU = G_W V^T,  dL/dV = U^T G_W
where G_W is the loss gradient with respect to W. Path contributions can cancel in
the real product and there is no explicit zero-diagonal parameterization, so this is
a self-implemented low-rank comparator rather than a faithful factor-graph DCD-FG.

variance='profiled' uses the per-node log-likelihood; variance='equal' uses the
shared-scale squared loss. The same stabilized definitions as profiled_solver are
used, so the returned analytic gradient matches the objective. Returns continuous
W_raw, thresholded W and a diag dict carrying the same status fields as the solver.
"""
import numpy as np
import scipy.optimize as sopt

import profiled_solver as ps

SSE_EPS = 1e-12


def factor_dag(X, D, m=16, lambda1=0.1, max_iter=60, inner_max=100,
               h_tol=1e-8, rho_max=1e14, w_threshold=0.3,
               variance="profiled", seed=0, verbose=False):
    if variance not in ("profiled", "equal"):
        raise ValueError(f"unknown variance {variance}")
    n, d = X.shape
    Xc = X - X.mean(0, keepdims=True)
    C = ps.column_mask(D, d)
    # Low-memory precomputation: only the base Gram and per-node fixed terms, no
    # d x d x d tensor, so memory stays O(d^2) at any dimension.
    pre = ps._lowmem_precompute(Xc, C)
    _X, _G0, _b, _c, nk, _groups = pre

    rng = np.random.default_rng(seed)
    U = rng.normal(scale=0.1, size=(d, m))
    V = rng.normal(scale=0.1, size=(m, d))
    z = np.concatenate([U.flatten(), V.flatten()])

    def unpack(q):
        u = q[:d * m].reshape(d, m)
        v = q[d * m:].reshape(m, d)
        return u, v

    def func(q):
        u, v = unpack(q)
        with np.errstate(over="ignore", invalid="ignore"):
            W = u @ v
            sse, g_raw = ps._lowmem_value(W, *pre)
            h, Gh = ps.h_and_grad(W, d)
            mult = rho * h + alpha
            if variance == "profiled":
                sse_eps = sse + SSE_EPS
                loss = 0.5 * (1.0 + np.log(sse_eps / nk)).sum()
                Gw = g_raw / sse_eps
            else:
                sse_pos = np.maximum(sse, 0.0)
                loss = 0.5 / n * sse_pos.sum()
                Gw = g_raw / n
            reg = lambda1 * (np.abs(u).sum() + np.abs(v).sum())
            obj = loss + 0.5 * rho * h * h + alpha * h + reg
            g_u = (Gw + mult * Gh) @ v.T + lambda1 * np.sign(u)
            g_v = u.T @ (Gw + mult * Gh) + lambda1 * np.sign(v)
            grad = np.concatenate([g_u.flatten(), g_v.flatten()])
        # Non-finite values (overflow under large rho): return a finite penalty so
        # L-BFGS does not step into that point.
        if not (np.isfinite(obj) and np.isfinite(grad).all()):
            return 1e12 + 0.5 * (q * q).sum(), q + 1e-6
        return obj, grad

    rho, alpha, h = 1.0, 0.0, np.inf
    last_status = {"success": None, "message": None}
    exit_reason = "max_iter"
    for it in range(max_iter):
        while rho < rho_max:
            sol = sopt.minimize(func, z, method="L-BFGS-B", jac=True,
                                options={"maxiter": inner_max})
            z = sol.x
            last_status = {"success": bool(sol.success), "message": str(sol.message)}
            h_new, _ = ps.h_and_grad(unpack(z)[0] @ unpack(z)[1], d)
            if h_new > 0.25 * h:
                rho *= 10
            else:
                break
        h = h_new
        alpha += rho * h
        if verbose:
            print(f"  iter {it} h={h:.2e} rho={rho:.1e}")
        if h <= h_tol:
            exit_reason = "acyclic_feasible"
            break
        if rho >= rho_max:
            exit_reason = "rho_max"
            break

    u, v = unpack(z)
    W_raw = u @ v
    W = W_raw.copy()
    if w_threshold > 0:
        W[np.abs(W) < w_threshold] = 0
    diag = {"h": h, "m": m, "variance": variance,
            "n_edges_raw": int((W_raw != 0).sum()),
            "acyclicity_feasible": bool(h <= h_tol),
            "exit_reason": exit_reason,
            "optimizer_success": last_status["success"],
            "optimizer_message": last_status["message"]}
    return W, W_raw, diag
