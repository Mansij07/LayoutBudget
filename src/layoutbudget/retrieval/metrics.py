"""Graded nDCG and fractional Recall@1 for multiple relevant pages."""

import math


def metrics(ranking, qrels):
    if not qrels or any(not math.isfinite(v) or v < 0 for v in qrels.values()):
        raise ValueError("qrels must contain finite nonnegative relevance grades")
    positives = sum(v > 0 for v in qrels.values())
    if not positives:
        raise ValueError("query needs a positive judgment")

    def dcg(grades):
        return sum((2**v - 1) / math.log2(n + 2) for n, v in enumerate(grades))

    ideal = dcg(sorted(qrels.values(), reverse=True)[:5])
    actual = dcg(qrels.get(i, 0) for i in ranking[:5])
    return actual / ideal, float(qrels.get(ranking[0], 0) > 0) / positives
