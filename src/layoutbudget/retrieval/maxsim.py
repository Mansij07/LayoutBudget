"""Exact, unnormalized late interaction and stable exhaustive rankings."""

import numpy as np


def matrix(value):
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[1] != 128 or not len(array) or array.dtype.kind != "f":
        raise ValueError("expected nonempty floating-point matrix with 128 columns")
    array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("nonfinite embedding")
    return array


def maxsim(query, document) -> float:
    return float((matrix(query) @ matrix(document).T).max(axis=1).sum(dtype=np.float64))


class SearchIndex:
    """Resident float32 scoring view. Page blocks bound temporary scores."""

    def __init__(self, documents):
        self.ids = sorted(documents)
        if not self.ids:
            raise ValueError("empty index")
        self.blocks = []
        for start in range(0, len(self.ids), 32):
            ids = self.ids[start : start + 32]
            docs = [matrix(documents[i]) for i in ids]
            arrays = np.stack(docs) if len({len(d) for d in docs}) == 1 else docs
            self.blocks.append((ids, arrays))

    def rank(self, query):
        q = matrix(query)
        scores = []
        for ids, docs in self.blocks:
            if isinstance(docs, np.ndarray):
                block = (q @ docs.transpose(0, 2, 1)).max(axis=2).sum(axis=1, dtype=np.float64)
            else:
                block = [(q @ d.T).max(axis=1).sum(dtype=np.float64) for d in docs]
            scores.extend(zip(ids, map(float, block), strict=True))
        return sorted(scores, key=lambda item: (-item[1], item[0]))

    def rank_batch(self, queries):
        return [self.rank(query) for query in queries]
