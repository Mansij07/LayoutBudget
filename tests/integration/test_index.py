import numpy as np
import pytest

from layoutbudget.compression.pipeline import compress, compress_batch
from layoutbudget.config import BUDGETS, Config
from layoutbudget.indexing.compressed_index import load_index, save_index
from layoutbudget.indexing.serialization import PackedPage
from layoutbudget.retrieval.maxsim import maxsim


def fixture():
    pixels = np.full((448, 448), 255, np.uint8)
    pixels[::14] = pixels[:, ::14] = 0
    v = np.random.default_rng(44).normal(0, 0.1, (1030, 128)).astype(np.float16)
    return pixels, v


@pytest.mark.parametrize("budget", BUDGETS)
def test_roundtrip(budget):
    im, v = fixture()
    p = compress(im, v, Config(budget=budget))
    wire = p.dumps()
    copy = PackedPage.loads(wire)
    assert copy.vectors().shape == (budget, 128)
    np.testing.assert_equal(copy.vectors(), p.vectors())
    assert copy.metadata == PackedPage.loads(copy.dumps()).metadata
    s = p.storage()
    assert (
        len(wire)
        == s["total_bytes"]
        == sum(s[k] for k in ("payload_bytes", "header_bytes", "metadata_bytes"))
    )
    assert s["int4_bytes"] == 4 * 68
    with pytest.raises(ValueError):
        PackedPage.loads(wire[:-1])


def test_index_atomicity_ties_and_scores(tmp_path):
    im, v = fixture()
    path = tmp_path / "pages.zip"
    save_index(path, compress_batch([("b", im, v), ("a", im, v)]))
    index = load_index(path)
    q = v[:3]
    rank = index.rank_batch([q])[0]
    assert [i for i, _ in rank] == ["a", "b"]
    assert rank[0][1] == pytest.approx(maxsim(q, compress(im, v).vectors()))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="unique"):
        save_index(path, compress_batch([("b", im, v), ("b", im, v)]))
    assert path.read_bytes() == before
    d = np.eye(2, 128, dtype=np.float32)
    assert maxsim(d, d) == 2 and maxsim(d, -d) == 0


def test_bad_inputs():
    im, v = fixture()
    with pytest.raises(ValueError, match="capacity"):
        compress(np.full_like(im, 255), v)
    with pytest.raises(ValueError, match="float16"):
        compress(im, v.astype(float))
    v[0, 0] = np.nan
    with pytest.raises(ValueError):
        compress(im, v)
