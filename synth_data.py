"""合成 Perturb-seq 数据：已知 DAG + 隐因子 + dropout + 单基因干预。"""
import numpy as np


def make_synth(d=40, n_ctrl=2000, n_int=4000, K=3, sparsity=0.08,
               dropout=0.3, confound_strength=1.0, seed=0, standardize=True):
    rng = np.random.default_rng(seed)

    # 1. 随机 DAG：按拓扑序，边只能从低序指向高序
    W = np.zeros((d, d))
    for j in range(d):
        for k in range(j + 1, d):
            if rng.random() < sparsity:
                W[j, k] = rng.normal(0.8, 0.3) * rng.choice([-1, 1])
    IminW = np.linalg.inv(np.eye(d) - W.T)

    # 2. 隐因子载荷
    L = rng.normal(0, 1, (d, K)) * confound_strength

    def sample_obs(n):
        F = rng.normal(0, 1, (n, K))
        noise = rng.normal(0, 0.5, (n, d))
        return (IminW @ (F @ L.T + noise).T).T

    # 对照
    X = [sample_obs(n_ctrl)]
    D = [np.full(n_ctrl, -1)]  # 一维目标索引，对照=-1
    labels = ["non-targeting"] * n_ctrl

    # 干预细胞：随机选目标基因 do
    targets = rng.integers(0, d, n_int)
    Xint = np.zeros((n_int, d))
    for i, j in enumerate(targets):
        f = rng.normal(0, 1, K)
        base = L @ f + rng.normal(0, 0.5, d)
        # 去掉 j 的入边，j 固定为低值
        Wp = W.copy()
        Wp[:, j] = 0
        base[j] = rng.normal(-1.5, 0.2)
        x = np.linalg.solve(np.eye(d) - Wp.T, base)
        Xint[i] = x
        labels.append(str(j))
    X = np.vstack([X[0], Xint])
    D = np.concatenate([D[0], targets.astype(np.int64)])

    # 3. dropout：随机技术零
    M = (rng.random(X.shape) > dropout).astype(np.float32)
    Xobs = X * M

    # 4. 可选标准化（零均值单位方差）。合成实验默认在原始尺度运行，
    #    因为连续 AUPRC 依赖系数幅度的跨边排序，逐列缩放会改变该排序。
    if standardize:
        mu, sd = Xobs.mean(0), Xobs.std(0) + 1e-8
        Xout = (Xobs - mu) / sd
    else:
        Xout = Xobs
    return Xout.astype(np.float32), M.astype(np.float32), D.astype(np.int64), \
        labels, W
