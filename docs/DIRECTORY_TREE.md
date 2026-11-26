# Repository directory tree

All distributable files are listed below. Local caches, environment directories and regenerated binary data are excluded.

```text
layoutbudget-pro/
├── .github/
│   └── workflows/
│       └── tests.yml
├── configs/
│   ├── ablations.yaml
│   ├── benchmark.yaml
│   ├── default.yaml
│   ├── official_pooling.yaml
│   ├── small.yaml
│   └── vidore_revisions.json
├── data/
│   └── README.md
├── docs/
│   ├── API_REFERENCE.md
│   ├── ARCHITECTURE.md
│   ├── DATASET_GUIDE.md
│   ├── DIRECTORY_TREE.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── IMPLEMENTATION_SPEC.md
│   ├── LIMITATIONS.md
│   ├── MATHEMATICAL_DETAILS.md
│   ├── PAPER_REFERENCE.md
│   ├── QUICKSTART.md
│   ├── REPRODUCIBILITY.md
│   └── VERIFICATION.md
├── examples/
│   ├── basic_compression.py
│   ├── real_colpali_workflow.py
│   └── retrieval_example.py
├── results/
│   ├── study/
│   │   ├── ablations/
│   │   │   ├── analysis_time.csv
│   │   │   ├── bootstrap.csv
│   │   │   ├── domains.csv
│   │   │   ├── metrics.csv
│   │   │   ├── queries.csv
│   │   │   ├── regions.csv
│   │   │   └── run.json
│   │   ├── benchmark/
│   │   │   ├── analysis_time.csv
│   │   │   ├── bootstrap.csv
│   │   │   ├── domains.csv
│   │   │   ├── metrics.csv
│   │   │   ├── queries.csv
│   │   │   ├── regions.csv
│   │   │   └── run.json
│   │   ├── official_pooling/
│   │   │   └── benchmark/
│   │   │       ├── analysis_time.csv
│   │   │       ├── bootstrap.csv
│   │   │       ├── domains.csv
│   │   │       ├── metrics.csv
│   │   │       ├── queries.csv
│   │   │       ├── regions.csv
│   │   │       └── run.json
│   │   ├── plots/
│   │   │   ├── 01-architecture.svg
│   │   │   ├── 02-count.svg
│   │   │   ├── 03-density.svg
│   │   │   ├── 04-allocation.svg
│   │   │   ├── 05-rate-distortion.svg
│   │   │   ├── 06-budget.svg
│   │   │   ├── 07-domains.svg
│   │   │   ├── 08-ablations.svg
│   │   │   ├── 09-quantization.svg
│   │   │   ├── 10-storage.svg
│   │   │   └── 11-latency.svg
│   │   └── sample.csv
│   └── README.md
├── scripts/
│   ├── build_index.py
│   ├── compress.py
│   ├── extract_embeddings.py
│   ├── generate_plots.py
│   ├── prepare_vidore.py
│   ├── run_ablations.py
│   ├── run_benchmarks.py
│   ├── run_retrieval.py
│   └── verify_installation.py
├── src/
│   └── layoutbudget/
│       ├── allocation/
│       │   └── water_filling.py
│       ├── analysis/
│       │   ├── density.py
│       │   └── sobel_entropy.py
│       ├── baselines/
│       │   └── pooling.py
│       ├── compression/
│       │   ├── orthogonal_selection.py
│       │   ├── pipeline.py
│       │   └── quantization.py
│       ├── evaluation/
│       │   ├── benchmark.py
│       │   ├── bootstrap.py
│       │   ├── plots.py
│       │   └── protocol.py
│       ├── indexing/
│       │   ├── compressed_index.py
│       │   └── serialization.py
│       ├── models/
│       │   └── colpali_adapter.py
│       ├── preprocessing/
│       │   ├── image_loader.py
│       │   └── pdf_renderer.py
│       ├── registers/
│       │   └── global_register_pool.py
│       ├── retrieval/
│       │   ├── maxsim.py
│       │   └── metrics.py
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       └── io.py
├── tests/
│   ├── integration/
│   │   ├── test_cli.py
│   │   ├── test_index.py
│   │   └── test_manifests.py
│   └── unit/
│       ├── test_algorithms.py
│       ├── test_evaluation.py
│       └── test_layout.py
├── .gitignore
├── CITATION.cff
├── environment.yml
├── LICENSE
├── pyproject.toml
├── README.md
├── requirements-colpali.txt
└── requirements.txt
```
