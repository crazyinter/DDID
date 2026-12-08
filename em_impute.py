"""
EM 高斯插补：多元正态下处理随机缺失（MCAR），借变量间协方差借信息。

这是 repro.em_core.em_fit 的薄封装，默认做 conditional-mean（soft）插补；
full=True 时在二阶矩里额外累加缺失块的条件协方差，即完整 ML-EM。所有数值
路径统一到 em_fit，不再保留第二套实现。
"""
import numpy as np

from repro.em_core import em_fit


def em_impute(Xobs, M, group=None, n_it=60, reg=1e-3, full=False,
              track_ll=False):
    """返回插补后的完整矩阵 Xf。group 为每细胞组标签（None 则全局一组）。"""
    out = em_fit(np.asarray(Xobs, float), M, group=group, n_it=n_it,
                 reg=reg, add_variance=full, track_ll=track_ll)
    return out["Xf"]
