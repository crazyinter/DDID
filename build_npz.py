"""
把 GEARS 版 Replogle h5ad 转成 CausalBench 兼容的 npz。
输出: dataset_<name>.npz，含 expression_matrix / var_names / interventions。
- 核心基因集 = 干预基因 ∩ h5ad 的 5000 个高变基因列，按 var 原顺序
- 对照细胞 condition='ctrl' -> 'non-targeting'
- 扰动细胞 'GENE+ctrl'，GENE 在核心集 -> GENE，否则 -> 'excluded'
"""
import os
import numpy as np
import anndata as ad

os.makedirs("data", exist_ok=True)
JOBS = {
    "k562": os.path.join("data", "replogle_k562_essential", "perturb_processed.h5ad"),
    "rpe1": os.path.join("data", "replogle_rpe1_essential", "perturb_processed.h5ad"),
}

for name, path in JOBS.items():
    print(f"===== {name} =====")
    a = ad.read_h5ad(path, backed="r")

    # 基因名去重（TBCE 重复），保留首次出现
    var_gene = a.var["gene_name"].astype(str)
    keep_var_mask = ~var_gene.duplicated(keep="first").values
    var_gene_u = var_gene[keep_var_mask]
    col_index = {g: i for i, g in enumerate(var_gene_u.values)}

    # 干预基因集合
    conds = a.obs["condition"].astype(str)
    pert_genes = {c.split("+")[0] for c in conds.unique()} - {"ctrl"}

    # 核心基因：干预基因 ∩ 列，按 var 原顺序
    core_genes = [g for g in var_gene_u.values if g in pert_genes]
    core_pos_global = [col_index[g] for g in core_genes]
    print(f"干预基因 {len(pert_genes)}，核心交集基因 {len(core_genes)}")

    # 原始 var 中保留列的全局位置（需映射回未去重前的列号）
    kept_global_positions = np.where(keep_var_mask)[0]
    select_cols = kept_global_positions[core_pos_global]

    # 提取表达矩阵并转密集
    X = a.X[:, select_cols].toarray().astype(np.float32)
    print(f"expression_matrix: {X.shape}, 内存 {X.nbytes/1e6:.0f} MB")

    # 干预标签
    is_ctrl = a.obs["control"].values == 1
    labels = np.empty(X.shape[0], dtype=object)
    raw_pert = np.array([c.split("+")[0] for c in conds.values])
    core_set = set(core_genes)
    for i in range(X.shape[0]):
        if is_ctrl[i]:
            labels[i] = "non-targeting"
        elif raw_pert[i] in core_set:
            labels[i] = raw_pert[i]
        else:
            labels[i] = "excluded"

    out = os.path.join("data", f"dataset_{name}.npz")
    np.savez(out, expression_matrix=X, var_names=np.array(core_genes),
             interventions=labels)
    uniq, cnt = np.unique(labels, return_counts=True)
    print(f"保存 {out}; non-targeting={int((labels=='non-targeting').sum())}, "
          f"有效干预组={len(core_genes)}, excluded={int((labels=='excluded').sum())}")
    a.file.close()
