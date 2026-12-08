"""提取全部 5000 高变基因，生成全图端到端 npz（非 excluded 细胞）。"""
import os
import numpy as np
import anndata as ad

os.makedirs("data", exist_ok=True)
JOBS = {
    "k562": os.path.join("data", "replogle_k562_essential", "perturb_processed.h5ad"),
    "rpe1": os.path.join("data", "replogle_rpe1_essential", "perturb_processed.h5ad"),
}

for name, path in JOBS.items():
    print(f"===== {name} =====", flush=True)
    a = ad.read_h5ad(path, backed="r")

    var_gene = a.var["gene_name"].astype(str)
    keep_mask = ~var_gene.duplicated(keep="first").values
    all_genes = var_gene[keep_mask].values
    global_pos = np.where(keep_mask)[0]
    name2col = {g: i for i, g in enumerate(all_genes)}
    print(f"全基因 {len(all_genes)}", flush=True)

    conds = a.obs["condition"].astype(str).values
    is_ctrl = a.obs["control"].values == 1
    raw_pert = np.array([c.split("+")[0] for c in conds])

    # 细胞标签：ctrl / 扰动基因（在全基因集）/ excluded
    labels = np.empty(a.shape[0], dtype=object)
    for i in range(a.shape[0]):
        if is_ctrl[i]:
            labels[i] = "non-targeting"
        elif raw_pert[i] in name2col:
            labels[i] = raw_pert[i]
        else:
            labels[i] = "excluded"

    keep_cell = labels != "excluded"
    print(f"保留细胞 {keep_cell.sum()} / {a.shape[0]}", flush=True)

    X = a.X[np.where(keep_cell)[0]][:, global_pos].toarray().astype(np.float32)
    lab = labels[keep_cell]
    print(f"X {X.shape} {X.nbytes/1e9:.2f} GB", flush=True)

    out = os.path.join("data", f"full_{name}.npz")
    np.savez(out, expression_matrix=X, var_names=np.array(all_genes),
             interventions=lab)
    print(f"保存 {out}", flush=True)
    a.file.close()
