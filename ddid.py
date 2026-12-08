"""
DDID —— 小样本、高维、隐混杂下的稳健因果发现（正式 pipeline）

两阶段：
  1. EM 高斯插补：在多元正态模型下处理随机缺失（MCAR），借变量间协方差借信息，
     把缺失补全，避免把技术零当真实值造成的偏差。
  2. 剖面化干预感知连续 NOTEARS：单基因干预 do(j) 断开 j 的入边，被干预节点外生，
     其对下游的变异类似工具变量。结构求解最小化正文式 (3) 的节点平衡剖面化损失
       1/2 sum_k [1 + log(sse_k / n_k)] + lambda1 ||W||_1
     在连续无环约束 h(W) = 0 下，把所有干预细胞的外生信息整合到一张稀疏有向图，
     不做 partition，CPU 可扩展。

variance="equal" 时改用普通等方差平方损失（0.5/n 残差平方和）。profiled 与 equal
是两个平等支持的方差模式，共用同一套 Gram 预计算，不区分主次或默认。
front_end="soft" 用条件均值插补，"full" 用完整 ML-EM（额外累加缺失块条件协方差）。

输入约定：
  X    [n,d] 表达矩阵（含 dropout 零）
  M    [n,d] 观测掩码，1=观测到，0=缺失
  D    [n]   一维干预目标，-1=对照，否则为被干预基因索引
输出：W [d,d]，W[j,k] 表示有向边 j -> k。
"""
import numpy as np

from em_impute import em_impute
from profiled_solver import profiled_notears


class DDID:
    def __init__(self, lambda1=0.1, em_it=60, w_threshold=0.3,
                 seed=0, max_iter=60, inner_max=100,
                 variance="profiled", front_end="soft",
                 backend="lowmem", verbose=True):
        self.lambda1 = lambda1
        self.em_it = em_it
        self.w_threshold = w_threshold
        self.seed = seed
        self.max_iter = max_iter
        self.inner_max = inner_max
        self.variance = variance          # "profiled" 或 "equal"，两个平等模式
        self.front_end = front_end        # "soft" 条件均值或 "full" 完整 ML-EM
        self.backend = backend
        self.verbose = verbose

    def fit(self, X, M, D, ctrl=None):
        np.random.seed(self.seed)
        X = np.asarray(X, float)
        M = np.asarray(M, float)
        D = np.asarray(D)
        # 组标签：对照=0，干预 j=j+1，供 EM 用组特定均值、共享协方差
        group = np.where(D >= 0, D + 1, 0)

        # 1. EM 高斯插补：soft 条件均值或 full 完整 ML-EM
        Xf = em_impute(X, M, group, n_it=self.em_it,
                       full=(self.front_end == "full"))

        # 2. 结构求解：profiled 与 equal 两个模式共用同一 Gram 求解器
        W, W_raw, diag = profiled_notears(
            Xf, D, lambda1=self.lambda1, w_threshold=self.w_threshold,
            max_iter=self.max_iter, inner_max=self.inner_max,
            backend=self.backend, variance=self.variance)

        if self.verbose:
            print(f"DDID（{self.variance}）：插补后 {Xf.shape}，"
                  f"阈值化有向边 {(W != 0).sum()}")
        self.W = W
        self.W_raw = W_raw
        self.diag = diag
        return W

    def edges(self, W=None, names=None):
        if W is None:
            W = self.W
        idx = np.argwhere(W != 0)
        if names is not None:
            return [(names[a], names[b]) for a, b in idx]
        return [(a, b) for a, b in idx]
