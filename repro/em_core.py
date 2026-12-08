"""
高斯随机缺失插补：conditional-mean（soft）与完整 ML-EM 两个版本。

两个版本共用同一套 E 步条件均值，唯一区别是完整 EM 在二阶矩里额外累加缺失块的
条件协方差
    V_mm = Sigma_mm - Sigma_mo Sigma_oo^-1 Sigma_om
而 soft 版只累加条件均值外积。各组（对照/各干预目标）用各自均值、共享协方差。

M 步在原始坐标上累加一阶矩 m1、二阶矩 m2，再统一中心化，避免均值更新带来的
中心化错位：
    mu_g = m1_g / n_g
    Sigma = (m2 - sum_g n_g mu_g mu_g^T) / n
"""
import numpy as np


def _initial(Xobs, obs, group, groups, reg):
    n, d = Xobs.shape
    mu = {}
    for g in groups:
        idx = group == g
        m = np.zeros(d)
        for k in range(d):
            v = Xobs[idx & obs[:, k], k]
            m[k] = v.mean() if len(v) else 0.0
        mu[g] = m
    Xf = np.zeros((n, d))
    for i in range(n):
        Xf[i] = np.where(obs[i], Xobs[i], mu[group[i]])
    Sigma = np.cov(Xf, rowvar=False)
    Sigma = Sigma + reg * np.eye(d)
    return mu, Sigma


def _observed_loglik(Xobs, obs, mu, Sigma, group):
    """观测块上的高斯对数似然，用于检验 EM 单调上升。"""
    ll = 0.0
    for i in range(len(Xobs)):
        io = np.where(obs[i])[0]
        g = group[i]
        So = Sigma[np.ix_(io, io)]
        r = Xobs[i, io] - mu[g][io]
        sign, logdet = np.linalg.slogdet(So)
        ll += -0.5 * (len(io) * np.log(2 * np.pi) + logdet
                      + r @ np.linalg.solve(So, r))
    return ll


def em_fit(Xobs, M, group=None, n_it=60, reg=1e-3, shrink=0.0,
           add_variance=False, track_ll=False):
    """返回插补完整矩阵 Xf，并附带 mu、Sigma、loglik 历史。"""
    n, d = Xobs.shape
    if group is None:
        group = np.zeros(n, int)
    groups = np.unique(group)
    obs = M.astype(bool)
    mu, Sigma = _initial(Xobs, obs, group, groups, reg)
    Xf = Xobs.copy()
    hist = []

    for it in range(n_it):
        m1 = {g: np.zeros(d) for g in groups}
        n_g = {g: 0 for g in groups}
        m2 = np.zeros((d, d))

        for i in range(n):
            g = group[i]
            o = obs[i]
            miss = ~o
            Vfull = np.zeros((d, d))
            if miss.any():
                io = np.where(o)[0]
                im = np.where(miss)[0]
                So = Sigma[np.ix_(io, io)]
                cross = Sigma[np.ix_(im, io)]          # Sigma_mo
                beta = np.linalg.solve(So, cross.T).T  # Sigma_mo Sigma_oo^-1
                fill = mu[g][im] + beta @ (Xobs[i, io] - mu[g][io])
                xi = Xobs[i].copy()
                xi[im] = fill
                if add_variance:
                    Vmm = Sigma[np.ix_(im, im)] - beta @ cross.T
                    Vfull[np.ix_(im, im)] = Vmm
            else:
                xi = Xobs[i]
            Xf[i] = xi
            m1[g] += xi
            n_g[g] += 1
            m2 += np.outer(xi, xi) + Vfull

        # M 步：均值与共享协方差
        new_mu = {g: m1[g] / n_g[g] for g in groups}
        centered = m2.copy()
        for g in groups:
            centered -= n_g[g] * np.outer(new_mu[g], new_mu[g])
        new_Sigma = centered / n
        if shrink > 0:
            new_Sigma = (1 - shrink) * new_Sigma + shrink * np.diag(np.diag(new_Sigma))
        new_Sigma = new_Sigma + reg * np.eye(d)
        mu, Sigma = new_mu, new_Sigma

        if track_ll:
            hist.append(float(_observed_loglik(Xobs, obs, mu, Sigma, group)))

    # 用收敛参数做最后一次条件期望插补
    for i in range(n):
        miss = ~obs[i]
        if miss.any():
            io = np.where(obs[i])[0]
            im = np.where(miss)[0]
            beta = np.linalg.solve(Sigma[np.ix_(io, io)],
                                   Sigma[np.ix_(im, io)].T).T
            Xf[i, im] = mu[group[i]][im] + beta @ (Xobs[i, io] - mu[group[i]][io])

    return {"Xf": Xf, "mu": mu, "Sigma": Sigma, "loglik": hist}
