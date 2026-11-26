# LayoutBudget-Pro

LayoutBudget-Pro compresses a ColPali document page into a fixed number of vectors while keeping provenance for each stored vector. It accepts original page images plus pre-extracted FP16 embeddings. An optional adapter renders PDFs and runs the public ColPali checkpoint on pages and text queries.

**Independent 400-page result at 128 vectors/page.** The compressed index occupied **21.05 KiB/page**, including provenance, and retained **92.51%** of full ColPali macro nDCG@5. This run met the 10× storage objective. Its quality retention fell short of the 95% research target. The original paper reports a different result on an undocumented sample. [Measured CSV](results/study/benchmark/metrics.csv) · [Published reference values](docs/PAPER_REFERENCE.md) · [Reproducibility report](docs/REPRODUCIBILITY.md)

## Why the layout matters

A 448×448 ColPali page yields 1,024 spatial patch vectors and six instruction vectors. A single vector can encode a particular cell value, line of text or chart label. Averaging adjacent cells weakens a query token's match to either cell. Blank margins can also carry global information. LayoutBudget-Pro allocates more tokens to information-rich regions, selects distinct patch directions and reserves four vectors for page-wide context. It requires no training, OCR or neural layout detector.

![LayoutBudget-Pro compression and retrieval](results/study/plots/01-architecture.svg)

## Installation and first run

Use Python 3.11 or newer. Install in a fresh virtual environment, then run the CPU tests:

```sh
python -m pip install -e ".[test]"
python scripts/verify_installation.py
python -m pytest -v
```

**With pre-extracted embeddings**, start here. The input directory contains a manifest, page images and aligned [1030,128] FP16 NPY files. Queries use the same checkpoint.

```sh
python scripts/compress.py --input data/embeddings --output results/compressed --budget 128
python scripts/build_index.py --input results/compressed --output results/index
python scripts/run_retrieval.py --index results/index --queries data/embeddings/queries.json
```

**With PDFs or public benchmark pages**, install the model extras and use the extraction workflow. It checks image-token positions, live prompt count, vision geometry and projection dimensions. Synthetic embeddings are confined to algorithm tests. [Exact commands for all workflows](docs/QUICKSTART.md) · [Data format](docs/DATASET_GUIDE.md) · [Pinned checkpoint](https://huggingface.co/vidore/colpali-v1.3-hf/tree/133a9eb02947310513f52f8f0d39d622e0eab8dc)

## Compression and retrieval

1. Measure Sobel-gradient entropy and saliency over 14×14 pixel tiles. Classify connected components using morphology, ink density, color and texture.
2. Score each region by its mean normalized entropy and saliency, scaled by area^0.60. The final-paper profile also applies the four semantic priors from Eq. 5.
3. Allocate the content budget with capacity-bounded water filling and largest remainders. Reject impossible allocations.
4. Pool blank patches from two spatial halves and two groups of three instruction tokens into four global registers.
5. Select original anchors by visual importance and maximum absolute cosine overlap. Merge only same-region siblings with signed cosine above 0.78. Optional cell IDs add a hard cell boundary.
6. Encode dense-region vectors in INT8 and headings/registers in packed INT4. Every quantized vector stores its own FP16 scale and offset. The index preserves anchor IDs and source membership.
7. Dequantize into a resident search index. For each query token, take the highest document-vector dot product, then sum across query tokens. Ties sort by page ID.

The [implementation specification](docs/IMPLEMENTATION_SPEC.md) was committed before the code. It resolves differences between the task brief and final paper. [Mathematics](docs/MATHEMATICAL_DETAILS.md) · [Architecture](docs/ARCHITECTURE.md) · [Python API](docs/API_REFERENCE.md)

## Measured results

The evaluation ranks all 400 real pages for each of 320 public source queries. The four dataset revisions and the selected row IDs are recorded. The minimum-content eligibility rule permits a paired comparison at all eight budgets and biases this sample toward content-rich pages. The numbers below are local measurements.

| Representation | Macro nDCG@5 | Recall@1 | Vector records | Serialized index | CPU ranking |
|---|---:|---:|---:|---:|---:|
| Full ColPali | 81.56% | 75.31% | 257.50 KiB/page | 257.74 KiB/page | 68.88 ms/query |
| LayoutBudget-Pro, B=128 | 75.45% | 67.50% | 15.82 KiB/page | 21.05 KiB/page | 7.21 ms/query |

The 128-vector system gained 6.28 macro nDCG points over uniform spatial pooling (paired 95% interval +3.15 to +9.51). The budget-matched Ward comparator scored 79.74%. None of the eight measured LayoutBudget-Pro budgets met both research targets when charging full index bytes. [Paired comparisons](results/study/benchmark/bootstrap.csv) · [Domain scores](results/study/benchmark/domains.csv) · [Selected sample](results/study/sample.csv)

![Storage versus retrieval quality](results/study/plots/05-rate-distortion.svg)

The benchmark includes uncompressed retrieval, a single mean, norm pruning, fixed spatial windows, hierarchical Ward pooling and a training-free cosine-clustering comparator. An optional adapter runs the official hierarchical pooler at supported factors. ColParse and other compatible external exports can enter the same evaluator. Six independent ablations vary register preservation, visual importance, diversity, consolidation, precision and area scaling. [Baseline definitions and statistics](docs/EXPERIMENT_PROTOCOL.md) · [Ablation results](results/study/ablations/metrics.csv) · [All figures](results/study/plots/) · [Limitations](docs/LIMITATIONS.md)

## Reproduce or extend

The source lives under `src/layoutbudget/`. The `configs/` directory fixes the research protocols, `scripts/` exposes file-based commands, `examples/` contains runnable workflows, and `tests/` checks mathematical invariants and integration. The repository includes CSV measurements and SVG figures. Licensed images, checkpoints, embeddings and binary indexes stay in local data/output directories.

[Full directory tree](docs/DIRECTORY_TREE.md) · [Installation, experiment and publishing commands](docs/QUICKSTART.md) · [Final verification](docs/VERIFICATION.md)

## Citation and license

Cite Mansij Jain, *LayoutBudget-Pro: Content-Adaptive Multi-Vector Compression for Late-Interaction Visual Document Retrieval*, and identify the code revision used for your experiments. Software is distributed under the MIT license. The upstream datasets and ColPali checkpoint retain their own terms. [Citation metadata](CITATION.cff) · [License](LICENSE)
