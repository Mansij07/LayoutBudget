from pathlib import Path

import numpy as np
import pytest

from layoutbudget.evaluation.benchmark import external_docs
from layoutbudget.io import new_output, write


def test_failed_publication_can_be_retried(tmp_path):
    destination = tmp_path / "batch"
    with pytest.raises(ValueError):
        with new_output(destination) as staging:
            (staging / "first.npy").write_bytes(b"partial")
            raise ValueError("a later page failed validation")
    assert not destination.exists()
    with new_output(destination) as staging:
        (staging / "manifest.json").write_text("{}")
    assert [p.name for p in destination.iterdir()] == ["manifest.json"]
    with pytest.raises(ValueError, match="fresh"):
        with new_output(destination):
            pytest.fail("existing output was replaced")


def test_compatible_external_comparator_and_query_space(tmp_path: Path):
    raw = np.zeros((128, 128), np.float16)
    np.save(tmp_path / "one.npy", raw)
    info = {"checkpoint": "fixture", "revision": "unit-test"}
    export = {
        **info,
        "source": "test fixture",
        "version": "1",
        "configuration": {"budget": 128},
        "budgets": {"128": {"one": "one.npy"}},
    }
    write(tmp_path / "export.json", export)
    desc = {"manifest": "export.json"}
    pages = [{"id": "one"}]
    np.testing.assert_equal(external_docs(desc, pages, info, 128, tmp_path)["one"], raw)
    with pytest.raises(ValueError, match="encoder"):
        external_docs(desc, pages, {**info, "revision": "mismatch"}, 128, tmp_path)
    with pytest.raises(ValueError, match="page IDs"):
        external_docs(desc, [{"id": "missing"}], info, 128, tmp_path)
