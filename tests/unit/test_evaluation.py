from dataclasses import replace

import numpy as np
import pytest
from scipy.cluster.hierarchy import cut_tree, linkage

from layoutbudget.baselines.pooling import baseline
from layoutbudget.config import BUDGETS, Config
from layoutbudget.evaluation.benchmark import ABLATIONS
from layoutbudget.evaluation.bootstrap import paired_bootstrap
from layoutbudget.models.colpali_adapter import canonicalize
from layoutbudget.retrieval.maxsim import SearchIndex
from layoutbudget.retrieval.metrics import metrics


def test_graded_metrics_and_multiple_relevant():
    gain, recall = metrics(["b", "a"], {"a": 2, "b": 1})
    expected = (1 + 3 / np.log2(3)) / (3 + 1 / np.log2(3))
    assert gain == pytest.approx(expected)
    assert recall == 0.5
    with pytest.raises(ValueError):
        metrics(["a"], {"b": 0})


def test_paired_bootstrap_macro_weight_and_reproducibility():
    a = np.array([0.2, 0.3, 0.6, 0.8])
    b = np.array([0.1, 0.2, 0.5, 0.4])
    info = paired_bootstrap(a, b, ["x", "x", "x", "y"])
    assert info["delta"] == pytest.approx(0.25)
    assert info["ci_low"] == pytest.approx(0.25)
    assert info["ci_high"] == pytest.approx(0.25)
    assert info["p_one_sided"] < 0.001
    assert info == paired_bootstrap(a, b, ["x", "x", "x", "y"])
    null = paired_bootstrap(a, a, ["x"] * 4)
    assert null["p_one_sided"] == 1


def test_switch_independence():
    base = Config()
    for changes in ABLATIONS.values():
        new = replace(base, **changes)
        assert sum(getattr(new, k) != v for k, v in vars(base).items()) == 1


def test_checkpoint_layout_with_interleaving_and_padding():
    ids = np.array([2] + [99] * 1024 + [3, 4, 5, 6, 7, 0])
    v = np.repeat(np.arange(1031, dtype=np.float16)[:, None], 128, axis=1)
    out, text = canonicalize(v, ids, ids != 0, 99)
    assert out.shape == (1030, 128) and text == [2, 3, 4, 5, 6, 7]
    assert out[0, 0] == 1 and out[1024, 0] == 0
    with pytest.raises(ValueError, match="incompatible"):
        canonicalize(v, ids, ids != 0, 123)


@pytest.mark.parametrize("b", BUDGETS)
def test_uniform_partition_covers_constant_page(b):
    v = np.ones((1030, 128), np.float16)
    assert baseline("uniform_windows", v, b).shape == (b, 128)
    np.testing.assert_equal(baseline("uniform_windows", v, b), 1)


def test_ward_profile_equivalence():
    rng = np.random.default_rng(7)
    v = rng.normal(size=(22, 128)).astype(np.float16)
    x = v.astype(float)
    labels = cut_tree(linkage(1 - x @ x.T, method="ward"), n_clusters=[4]).ravel()
    centers = np.stack([x[labels == i].mean(axis=0) for i in range(4)])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    measured = baseline("hierarchical_ward", v, 4).astype(float)
    np.testing.assert_allclose((measured @ centers.T).max(axis=1), 1, atol=0.0003)


def test_batched_negative_scores():
    v = np.zeros((3, 128), np.float32)
    v[:, 0] = [-2, -1, -3]
    q = np.zeros((2, 128), np.float32)
    q[:, 0] = 1
    result = SearchIndex({"a": v, "b": 2 * v[:1]}).rank(q)
    assert result == [("a", -2), ("b", -8)]
