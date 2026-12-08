"""把 CausalBench 兼容 npz 适配成 DDID 输入（X, M, D, ctrl, var_names）。"""
import numpy as np


def load_real(npz_path, treat_zero_missing=False):
    z = np.load(npz_path, allow_pickle=True)
    X = z["expression_matrix"].astype(float)
    vn = list(z["var_names"])
    iv = z["interventions"].astype(str)
    name2idx = {g: i for i, g in enumerate(vn)}

    # 只用对照 + 核心基因干预细胞，排除 excluded
    keep = iv != "excluded"
    X = X[keep]
    iv = iv[keep]

    ctrl = iv == "non-targeting"
    D = np.full(len(iv), -1)
    for i, g in enumerate(iv):
        if g in name2idx:
            D[i] = name2idx[g]

    if treat_zero_missing:
        M = (X != 0).astype(float)
    else:
        M = np.ones_like(X)
    return X, M, D, ctrl, np.array(vn)


if __name__ == "__main__":
    X, M, D, ctrl, vn = load_real("data/dataset_k562.npz")
    print("细胞数", len(X), "基因数", len(vn))
    print("对照", ctrl.sum(), "干预", (D >= 0).sum())
    print("零比例", (X == 0).mean())
