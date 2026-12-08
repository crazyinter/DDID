"""结构指标：有向 AUPRC/AUROC，以及无向去重 top-K 对齐后的 F1/SHD/orientation。

口径与正文/补充 S1.1 一致：
  * 连续指标只在非对角的原始连续权重上计算，对角线不是因果边候选；
  * 结构指标先对每个无向节点对取两个方向绝对权重的最大值并确定主导方向，
    再在无向对之间排序，恰好选出 K 个不同的无向对；
  * 所有完全平局（同分数的无向对、等权重的两个方向）都由 tie_seed 控制的
    随机数决定，可重复且与真图的编号方向无关，而不是隐式偏好低编号节点。
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _edge_sets(W):
    """返回有向边集合与无向边（frozenset 对）集合。"""
    d = W.shape[0]
    directed = set()
    undirected = set()
    for a in range(d):
        for b in range(d):
            if a == b:
                continue
            if W[a, b] != 0:
                directed.add((a, b))
                undirected.add(frozenset((a, b)))
    return directed, undirected


def continuous_metrics(W_true, W_pred):
    """无阈值 AUPRC/AUROC：只取非对角位置，调用方须传入原始连续权重。"""
    d = W_true.shape[0]
    off = ~np.eye(d, dtype=bool)
    y = (W_true[off] != 0).astype(float)
    score = np.abs(W_pred[off])
    return average_precision_score(y, score), roc_auc_score(y, score)


def structure_metrics(W_true, W_pred, K=None, tie_seed=0, return_counts=False):
    d = W_true.shape[0]
    true_dir, true_und = _edge_sets(W_true)
    if K is None:
        K = len(true_dir)
    rng = np.random.default_rng(tie_seed)

    # 每个无向对：最大绝对权重、主导方向；等权重方向随机决定
    pairs = []
    for a in range(d):
        for b in range(a + 1, d):
            sa = abs(W_pred[a, b])
            sb = abs(W_pred[b, a])
            if sa > sb:
                score, edge = sa, (a, b)
            elif sb > sa:
                score, edge = sb, (b, a)
            elif rng.random() < 0.5:
                score, edge = sa, (a, b)
            else:
                score, edge = sa, (b, a)
            pairs.append({"score": score, "edge": edge,
                          "a": a, "b": b, "rk": rng.random()})

    # 分数降序，同分数无向对按随机键，保证恰好 K 个不同无向对
    pairs.sort(key=lambda p: (-p["score"], p["rk"]))
    top = pairs[:K]

    tp = rev = fp = 0
    pred_und = set()
    for p in top:
        da, db = p["edge"]
        pred_und.add(frozenset((p["a"], p["b"])))
        if (da, db) in true_dir:
            tp += 1
        elif (db, da) in true_dir:
            rev += 1
        else:
            fp += 1
    fn = len(true_und - pred_und)
    skeleton = tp + rev
    f1 = skeleton / K
    shd = 2 * rev + fp + fn
    orient = tp / (tp + rev) if (tp + rev) > 0 else 0.0
    out = {"f1": f1, "shd": shd, "orientation": orient,
           "tp": tp, "rev": rev, "fp": fp, "fn": fn,
           "n_pred_pairs": len(pred_und), "n_true": len(true_dir)}
    if return_counts:
        return out
    return f1, shd, orient
