"""Page-only compression. Queries enter the system exclusively during evaluation."""

import numpy as np

from layoutbudget.allocation.water_filling import allocate
from layoutbudget.analysis.density import density
from layoutbudget.analysis.sobel_entropy import analyze
from layoutbudget.compression.orthogonal_selection import select
from layoutbudget.compression.quantization import decode, encode
from layoutbudget.config import Config
from layoutbudget.indexing.serialization import PackedPage
from layoutbudget.registers.global_register_pool import register_pool


def validate_page(embeddings):
    v = np.asarray(embeddings)
    if v.shape != (1030, 128) or v.dtype != np.float16 or not np.isfinite(v).all():
        raise ValueError("expected finite canonical float16 embeddings [1030,128]")
    return v


def compress(
    image, embeddings, config: Config = Config(), *, cell_ids=None, metadata=None
) -> PackedPage:
    return compress_layout(
        analyze(image, config.rules), embeddings, config, cell_ids=cell_ids, metadata=metadata
    )


def compress_layout(
    layout, embeddings, config: Config = Config(), *, cell_ids=None, metadata=None
) -> PackedPage:
    """Reuse the exact same pixel analysis across independent evaluations of a page."""
    page = validate_page(embeddings).astype(np.float32)
    if cell_ids is not None:
        cell_ids = np.asarray(cell_ids)
        if cell_ids.shape != (1024,) or cell_ids.dtype.kind not in "iu":
            raise ValueError("cell_ids must contain 1024 integer cell labels")
    regions = [r for r in layout.regions if r.label != "blank_margin"]
    weights = [density(r, config.gamma, config.priors) for r in regions]
    allocations = allocate(
        [len(r.patches) for r in regions], weights, config.budget - 4 * config.registers
    )
    rows, provenance, precision, stats = [], [], [], []
    for r, w, k in zip(regions, weights, allocations, strict=True):
        ids = r.patches
        out, anchors, members = select(
            page[ids],
            layout.entropy[ids],
            layout.saliency[ids],
            int(k),
            config,
            None if cell_ids is None else cell_ids[ids],
        )
        stats.append(
            {
                "region": r.id,
                "label": r.label,
                "bbox": r.bbox,
                "area": len(ids),
                "density": w,
                "entropy": r.entropy,
                "saliency": r.saliency,
                "allocated": int(k),
            }
        )
        for row, a, group in zip(out, anchors, members, strict=True):
            rows.append(row)
            provenance.append(
                {
                    "kind": "content",
                    "region": r.id,
                    "anchor": int(ids[a]),
                    "members": ids[group].tolist(),
                }
            )
            precision.append(4 if r.label == "heading_cap" else 8)
    if config.registers:
        for row, origin in register_pool(page, layout.labels == 0):
            rows.append(row)
            provenance.append(origin)
            precision.append(4)
    if not config.mixed_precision:
        precision = [16] * len(rows)
    records = [encode(v, b) for v, b in zip(rows, precision, strict=True)]
    restored = np.stack([decode(r, b) for r, b in zip(records, precision, strict=True)])
    rmse = float(np.sqrt(np.mean(np.square(restored - np.stack(rows)), dtype=np.float64)))
    return PackedPage(
        records,
        precision,
        {
            "vectors": provenance,
            "regions": stats,
            "quantization_rmse": rmse,
            "page_metadata": metadata or {},
        },
    )


def compress_batch(pages, config: Config = Config()):
    """Stream (page ID, image, FP16 array) triples with bounded memory."""
    for identifier, image, embeddings in pages:
        yield identifier, compress(image, embeddings, config)
