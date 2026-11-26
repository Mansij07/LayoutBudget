# Commands from the repository root

## Install and verify the CPU workflow

```sh
python -m venv .venv
```

On Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1`. On Linux or macOS use `source .venv/bin/activate`. Then run:

```sh
python -m pip install -e ".[test]"
python scripts/verify_installation.py
python -m pytest -v
```

The algorithm tests generate controlled vectors in memory and temporary files. For a quick real-data example, install the research dependencies and prepare a smaller source manifest. The commands below select 16 real pages and 12 source queries.

```sh
python -m pip install -r requirements-colpali.txt
python scripts/prepare_vidore.py --output data/local-source --revisions configs/vidore_revisions.json
python scripts/extract_embeddings.py --input data/local-source/source.json --output data/embeddings
python examples/basic_compression.py --input data/embeddings
python scripts/compress.py --input data/embeddings --output results/compressed --budget 128
python scripts/build_index.py --input results/compressed --output results/index
python scripts/run_retrieval.py --index results/index --queries data/embeddings/queries.json
python examples/retrieval_example.py results/index/pages.lbi data/embeddings/queries.json
python scripts/run_benchmarks.py --config configs/small.yaml
python scripts/run_ablations.py --config configs/small.yaml
python scripts/generate_plots.py --input results/small --output results/small/plots
```

The extraction and compression commands publish to fresh directories. An existing complete destination is protected against accidental replacement. Choose a new path for another run. To bring your own extracted embeddings, start at the compression step and follow the [manifest schema](DATASET_GUIDE.md).

## Rebuild the independent 400-page study

Use separate data directories for the larger sample. On PowerShell set `$env:OPENBLAS_NUM_THREADS="1"`; on POSIX shells use `export OPENBLAS_NUM_THREADS=1`. The checked-in tables were measured using a single BLAS thread.

```sh
python scripts/prepare_vidore.py --output data/study-source --revisions configs/vidore_revisions.json --pages-per-domain 100 --queries-per-domain 80 --min-content 508
python scripts/extract_embeddings.py --input data/study-source/source.json --output data/study
python scripts/run_benchmarks.py --config configs/benchmark.yaml
python scripts/run_ablations.py --config configs/ablations.yaml
python scripts/generate_plots.py --input results/study --output results/study/plots
```

The shipped study output directory contains the reference run for this implementation. To retain multiple executions, copy the YAML files under configs/ and change output before invoking the commands.

To run the optional official hierarchical baseline at its exactly representable factor of eight, install `colpali-engine==0.3.18` in a compatible environment and run `python scripts/run_benchmarks.py --config configs/official_pooling.yaml`. It uses the cached NPY data and the same evaluation queries.

## Retrieve from your PDFs

```sh
python scripts/extract_embeddings.py --input data/documents --output data/pdf-embeddings
python scripts/compress.py --input data/pdf-embeddings --output results/pdf-pages --budget 128
python scripts/build_index.py --input results/pdf-pages --output results/pdf-index
```

For an end-to-end example with a text query, replace the example filename and query with your own. This invocation renders every page, encodes it with ColPali, compresses, writes the index, reloads it and returns a ranking:

```sh
python examples/real_colpali_workflow.py data/documents/report.pdf "Which page explains the allocation algorithm?" --output results/pdf-example
```

A GPU-capable PyTorch build is needed for CUDA inference. The tested GPU has 6 GiB VRAM and the adapter processes one page at a time in the file workflow. The Python API accepts batches where memory permits. The first run downloads weights; set HF_HOME to control the cache and HF_HUB_OFFLINE=1 for subsequent offline runs. PDF rendering uses 144 DPI RGB; image sizing, prompt construction and the forward pass use the paired official processor and model. Canonicalization checks the image-token mask after attention masking. A different checkpoint must pass the 448/14 vision geometry, 128-D projection, 1024 image and six live text-token checks.

## Publish your copy

Inspect the configured destination with `git remote -v`. To publish current commits to an existing authorized origin, run `git push origin main`. To create a separate public repository with a distinct remote name, authenticate the GitHub CLI and run the following. Review the MIT license and paper attribution first.

```sh
gh repo create layoutbudget-pro --public --source=. --remote=publication --push
```
