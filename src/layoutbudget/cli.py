"""File-based research workflows. The experiment runner consumes real-data manifests."""

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

from layoutbudget.compression.pipeline import compress
from layoutbudget.config import configured
from layoutbudget.indexing.compressed_index import load_index, save_index
from layoutbudget.indexing.serialization import PackedPage
from layoutbudget.io import array, new_output, page_rows, read, unique, write

COMMANDS = (
    "extract_embeddings",
    "compress",
    "build_index",
    "run_retrieval",
    "run_benchmarks",
    "run_ablations",
    "generate_plots",
    "verify_installation",
)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="layoutbudget")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        p = sub.add_parser(name)
        if name in ("extract_embeddings", "compress", "build_index", "generate_plots"):
            for key in ("input", "output"):
                p.add_argument("--" + key, type=Path, required=True)
        if name == "compress":
            p.add_argument("--budget", type=int)
            p.add_argument("--config", type=Path)
        if name == "extract_embeddings":
            from layoutbudget.models.colpali_adapter import CHECKPOINT, REVISION

            p.add_argument("--checkpoint", default=CHECKPOINT)
            p.add_argument("--revision", default=REVISION)
            p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
        if name in ("run_benchmarks", "run_ablations"):
            p.add_argument("--config", type=Path, required=True)
        if name == "run_retrieval":
            p.add_argument("--index", type=Path, required=True)
            p.add_argument("--queries", type=Path, required=True)
            p.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        execute(args)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.exit(2, f"{args.command}: {exc}\n")


def execute(args):
    if args.command == "extract_embeddings":
        from layoutbudget.models.colpali_adapter import ColPaliAdapter, extract

        extract(
            args.input, args.output, ColPaliAdapter(args.checkpoint, args.revision, args.device)
        )
    elif args.command == "compress":
        cfg = yaml.safe_load(args.config.read_text()) if args.config else {}
        if args.budget is not None:
            cfg["budget"] = args.budget
        cfg = configured(cfg)
        root, _, pages = page_rows(args.input)
        with new_output(args.output) as folder:
            manifest = []
            for n, row in enumerate(pages):
                page = compress(
                    root / row["image"],
                    array(root, row["embedding"]),
                    cfg,
                    cell_ids=array(root, row["cell_ids"]) if "cell_ids" in row else None,
                    metadata=row.get("metadata"),
                )
                path = folder / f"{n}.lbp"
                path.write_bytes(page.dumps())
                manifest.append({"id": row["id"], "file": path.name})
            write(folder / "manifest.json", {"pages": manifest})
    elif args.command == "build_index":
        pages = read(args.input / "manifest.json")["pages"]
        save_index(
            args.output / "pages.lbi",
            ((r["id"], PackedPage.loads((args.input / r["file"]).read_bytes())) for r in pages),
        )
    elif args.command == "run_retrieval":
        if args.top_k < 1:
            raise ValueError("top-k must be positive")
        index = load_index(args.index / "pages.lbi" if args.index.is_dir() else args.index)
        for row in unique(read(args.queries), "queries"):
            rank = index.rank(array(args.queries.parent, row["embedding"]))
            print(
                json.dumps({"query": row["id"], "ranking": rank[: args.top_k]}, ensure_ascii=False)
            )
    elif args.command in ("run_benchmarks", "run_ablations"):
        from layoutbudget.evaluation.benchmark import run

        print(run(args.config, args.command == "run_ablations"))
    elif args.command == "generate_plots":
        from layoutbudget.evaluation.plots import plots

        plots(args.input, args.output)
    else:
        import numpy as np

        from layoutbudget.analysis.sobel_entropy import analyze
        from layoutbudget.compression.quantization import decode, encode

        page = analyze(np.full((448, 448), 255, np.uint8))
        if np.any(page.labels) or decode(encode(np.ones(128), 4), 4).min() != 1:
            raise RuntimeError("installation verification failed")
        print("Verified CPU layout analysis and packed INT4 round trip.")


if __name__ == "__main__":
    main(sys.argv[1:])
