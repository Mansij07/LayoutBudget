import numpy as np
import pytest

from layoutbudget.allocation.water_filling import allocate
from layoutbudget.analysis.density import density
from layoutbudget.analysis.sobel_entropy import Region, analyze, gradient_entropy
from layoutbudget.compression.orthogonal_selection import select
from layoutbudget.compression.quantization import decode, encode
from layoutbudget.config import BUDGETS, Config
from layoutbudget.registers.global_register_pool import register_pool


@pytest.mark.parametrize(
    "caps,weights,budget,answer",
    [
        ([], [], 0, []),
        ([0, 7], [80, 1], 5, [0, 5]),
        ([7], [0], 7, [7]),
        ([100, 100, 100], [1, 1, 1], 5, [2, 2, 1]),
        ([1, 1, 90], [40, 40, 1], 60, [1, 1, 58]),
        ([1, 1, 9], [1, 1, 0], 3, [1, 1, 1]),
        ([1, 1, 8], [1.8, 1.8, 0.4], 4, [1, 1, 2]),
        ([100, 1], [1e308, 1e-308], 80, [80, 0]),
        ([0, 0], [0, 0], 0, [0, 0]),
    ],
)
def test_water_filling(caps, weights, budget, answer):
    np.testing.assert_array_equal(allocate(caps, weights, budget), answer)


@pytest.mark.parametrize("budget", BUDGETS)
def test_random_conservation(budget):
    rng = np.random.default_rng(9)
    for _ in range(50):
        cap = rng.multinomial(1024, np.ones(21) / 21)
        weight = rng.choice([0, 1, 1e-6, 1e20], 21)
        k = allocate(cap, weight, budget - 4)
        assert k.sum() == budget - 4 and np.all((0 <= k) & (k <= cap))


@pytest.mark.parametrize(
    "caps,weights,b",
    [
        ([1], [1], 2),
        ([1], [-2], 1),
        ([1], [np.nan], 1),
        ([1.5], [1], 1),
        ([], [], 1),
        ([2], [1], -1),
    ],
)
def test_invalid_allocation(caps, weights, b):
    with pytest.raises(ValueError):
        allocate(caps, weights, b)


def test_blank_and_grid():
    image = np.full((448, 448, 3), 255, np.uint8)
    blank = analyze(image)
    assert np.all(blank.labels == 0) and np.all(blank.entropy == 0)
    image[::14, :, :] = 0
    image[:, ::14, :] = 0
    layout = analyze(image)
    assert np.all(layout.labels == 1)
    assert np.all(layout.assignment == layout.regions[0].id)
    assert layout.regions[0].bbox == (0, 0, 32, 32)
    assert (layout.entropy > 0).all() and layout.entropy.max() <= 1
    assert layout.saliency.max() == 1


def test_entropy_and_density():
    m = np.zeros((448, 448), np.float32)
    m.reshape(32, 14, 448)[:, :7, :] = 800
    np.testing.assert_allclose(gradient_entropy(m), 0.25)
    r = Region(1, "table", np.arange(9), (0, 0, 3, 3), 0.2, 0.8)
    assert density(r) == pytest.approx(0.5 * 9**0.6 * 2.35)
    assert density(r, 1, False) == 4.5
    r.patches = np.array([])
    assert density(r) == 0


@pytest.mark.parametrize("ids", [[], [0, 1], [513, 519], list(range(1024))])
def test_registers(ids):
    page = np.repeat(np.arange(1030, dtype=np.float32)[:, None], 128, axis=1)
    mask = np.zeros(1024, bool)
    mask[ids] = True
    regs = register_pool(page, mask)
    assert len(regs) == 4
    for v, meta in regs:
        np.testing.assert_allclose(v, page[meta["members"]].mean(axis=0))
    assert regs[2][0][0] == 1025 and regs[3][0][0] == 1028
    assert regs[0][1]["source"] == (
        "blank_half" if 0 in ids else "all_blanks" if ids else "visual_half"
    )


def test_diversity_and_cell_consolidation():
    v = np.eye(3, 128, dtype=np.float32)[[0, 0, 1, 2]]
    v[1, 3] = 0.1
    features = np.array([1, 0.99, 0.9, 0.1], np.float32)
    out, a, members = select(v, features, features, 2, Config())
    assert a == [0, 2] and members == [[0, 1], [2]]
    assert 0 < out[0, 3] < 0.1
    _, _, guarded = select(v, features, features, 2, Config(), np.arange(4))
    assert guarded == [[0], [2]]
    _, _, raw = select(v, features, features, 2, Config(consolidate=False))
    assert raw == [[0], [2]]


@pytest.mark.parametrize("bits,size", [(4, 68), (8, 132), (16, 256)])
def test_quantization(bits, size):
    v = np.linspace(-2, 3, 128, dtype=np.float32)
    b = encode(v, bits)
    assert len(b) == size
    assert np.max(np.abs(decode(b, bits) - v)) < (5 / (2**bits - 1) / 2 + 0.003)
    np.testing.assert_equal(decode(encode(np.ones(128), bits), bits), 1)
    with pytest.raises(ValueError):
        decode(b[:-1], bits)


def test_nibble_order():
    v = np.tile(np.arange(16, dtype=np.float32), 8)
    assert encode(v, 4)[4:7] == bytes([0x10, 0x32, 0x54])
    np.testing.assert_equal(decode(encode(v, 4), 4), v)
