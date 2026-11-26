import numpy as np
import pytest

from layoutbudget.analysis.sobel_entropy import analyze
from layoutbudget.compression.orthogonal_selection import select
from layoutbudget.compression.quantization import decode, encode
from layoutbudget.config import Config, LayoutRules


def test_figure_and_text_features_and_connected_provenance():
    im = np.full((448, 448, 3), 255, np.uint8)
    im[:140, :140] = [180, 20, 190]
    im[280:420, 280:420] = [180, 20, 190]
    layout = analyze(im)
    comps = [r for r in layout.regions if r.label == "figure_chart"]
    assert len(comps) == 2
    for region in layout.regions:
        assert np.all(layout.assignment.ravel()[region.patches] == region.id)
    assert sum(len(r.patches) for r in layout.regions) == 1024
    im.fill(200)
    assert np.all(analyze(im).labels == 2)
    im.fill(255)
    im.reshape(32, 14, 32, 14, 3)[:, 1:4, :, 1:4, :] = 0
    assert np.any(analyze(im).labels == 4)
    assert np.any(analyze(im, LayoutRules(heading_ink=0)).labels == 2)


def test_signed_similarity_and_zero_weights():
    v = np.zeros((3, 128), np.float32)
    v[:, 0] = [1, -1, 0]
    h = np.array([1, 0.5, 0], np.float32)
    _, anchor, group = select(v, h, h, 1, Config(tau=0.78))
    assert anchor == [0] and group == [[0]]
    out, anchors, _ = select(0 * v, 0 * h, 0 * h, 2, Config())
    assert len(set(anchors)) == 2 and np.isfinite(out).all()
    _, _, strict = select(v, h, h, 1, Config(tau=1))
    assert strict == [[0]]


def test_float16_header_range_and_constant():
    for bits in (4, 8):
        v = np.linspace(-65504, 65504, 128, dtype=np.float32)
        assert np.isfinite(decode(encode(v, bits), bits)).all()
    with pytest.raises(ValueError):
        encode(np.full(128, np.nan), 4)
    with pytest.raises(ValueError):
        Config(tau=1.1)
