"""Explicit fixed-budget comparison operators on a shared embedding space."""
import math
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage


def baseline(name: str, page, budget: int):
    v = page.astype(np.float32)
    if name == "full":
        return page
    if name == "mean_single":
        return v.mean(axis=0,keepdims=True).astype(np.float16)
    if name == "norm_topk":
        ids = np.argsort(-np.linalg.norm(v,axis=1),kind="stable")[:budget]
        return page[ids]
    if name == "uniform_windows":
        # Nearest-to-square row strips. Split remaining columns evenly in each strip.
        nrows = max(1,round(math.sqrt(budget)))
        grid = v[:1024].reshape(32,32,128)
        vectors = []
        for i,rows in enumerate(np.array_split(grid,nrows,axis=0)):
            ncols = budget//nrows + int(i < budget%nrows)
            vectors.extend(w.mean(axis=(0,1)) for w in np.array_split(rows,ncols,axis=1))
        return np.asarray(vectors,dtype=np.float16)
    if name == "hierarchical_ward":
        tree = linkage(v,method="ward",metric="euclidean")
        group = cut_tree(tree,n_clusters=[budget]).ravel()
        centers = np.stack([v[group==i].mean(axis=0) for i in range(budget)])
        return centers.astype(np.float16)
    raise ValueError(f"unknown baseline {name!r}")
