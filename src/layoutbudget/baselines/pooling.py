"""Explicit fixed-budget comparison operators on a shared embedding space."""

import math

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist


def baseline(name: str, page, budget: int, trees=None):
    v = page.astype(np.float32)
    if name == "hierarchical_engine":
        import torch
        from colpali_engine.compression.token_pooling import HierarchicalTokenPooler

        factor = len(v) // budget
        if factor < 1 or len(v) // factor != budget:
            raise ValueError("the official integer pooling factor cannot express this budget")
        pooled = HierarchicalTokenPooler().pool_embeddings(
            [torch.from_numpy(page)], pool_factor=factor, num_workers=1, return_dict=False
        )[0]
        if len(pooled) != budget:
            raise ValueError("official pooler produced fewer clusters than the target")
        return pooled.cpu().numpy()
    if name == "full":
        return page
    if name == "mean_single":
        return v.mean(axis=0, keepdims=True).astype(np.float16)
    if name == "norm_topk":
        ids = np.argsort(-np.linalg.norm(v, axis=1), kind="stable")[:budget]
        return page[ids]
    if name == "uniform_windows":
        # Nearest-to-square row strips. Split remaining columns evenly in each strip.
        nrows = max(1, round(math.sqrt(budget)))
        grid = v[:1024].reshape(32, 32, 128)
        vectors = []
        for i, rows in enumerate(np.array_split(grid, nrows, axis=0)):
            ncols = budget // nrows + int(i < budget % nrows)
            vectors.extend(w.mean(axis=(0, 1)) for w in np.array_split(rows, ncols, axis=1))
        return np.asarray(vectors, dtype=np.float16)
    if name in ("hierarchical_ward", "visual_cosine_pool"):
        trees = {} if trees is None else trees
        visual_only = name == "visual_cosine_pool"
        candidates = v[:1024] if visual_only else v
        if name not in trees:
            if visual_only:
                distances = pdist(candidates, metric="cosine")
                # A zero vector carries no direction and has zero similarity to others.
                distances = np.nan_to_num(distances, nan=1.0).clip(0, 2)
                trees[name] = linkage(distances, method="average")
            else:
                # Ward distances between rows of (1 - V V^T) equal distances
                # between V (V^T V)^(1/2) rows. Reduce the feature width to 128.
                values, basis = np.linalg.eigh(v.T.astype(float) @ v)
                coordinates = (v @ basis) * np.sqrt(np.maximum(values, 0))
                trees[name] = linkage(coordinates, method="ward")
        count = budget - 6 if visual_only else budget
        group = cut_tree(trees[name], n_clusters=[count]).ravel()
        centers = np.stack([candidates[group == i].mean(axis=0) for i in range(count)])
        if visual_only:
            centers = np.vstack((centers, v[1024:]))
        else:
            centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
        return centers.astype(np.float16)
    raise ValueError(f"unknown baseline {name!r}")
