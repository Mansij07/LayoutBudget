"""Build a deterministic public-data subset using source judgments and recorded revisions."""

import argparse
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import dataset_info, snapshot_download
from PIL import Image

from layoutbudget.analysis.sobel_entropy import analyze
from layoutbudget.io import write

SPLITS = {
    "Text-Heavy": "arxivqa_test_subsampled",
    "Table-Heavy": "tatdqa_test",
    "Figure-Heavy": "infovqa_test_subsampled",
    "Mixed-Practical": "docvqa_test_subsampled",
}


def prepare(output, pages_per_domain, queries_per_domain, min_content, pins):
    pages, queries, revisions = [], [], {}
    output.mkdir(parents=True, exist_ok=True)
    for domain, name in SPLITS.items():
        repo = "vidore/" + name
        revision = pins.get(repo) or dataset_info(repo).sha
        folder = Path(
            snapshot_download(
                repo, repo_type="dataset", revision=revision, allow_patterns=["data/test*.parquet"]
            )
        )
        revisions[repo] = revision
        seen = set()
        row_index = 0
        for shard in sorted(folder.glob("data/test*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(
                batch_size=8, columns=["query", "image", "image_filename"]
            ):
                for row in batch.to_pylist():
                    idx = row_index
                    row_index += 1
                    key = row["image_filename"]
                    if not row["query"] or key in seen:
                        continue
                    with Image.open(BytesIO(row["image"]["bytes"])) as im:
                        rgb = im.convert("RGB")
                    if min_content and (analyze(rgb).labels != 0).sum() < min_content:
                        continue
                    seen.add(key)
                    identifier = f"{name}-{idx}"
                    rgb.save(output / (identifier + ".png"))
                    pages.append(
                        {
                            "id": identifier,
                            "image": identifier + ".png",
                            "domain": domain,
                            "source_file": key,
                            "source_row": idx,
                        }
                    )
                    if len(seen) <= queries_per_domain:
                        queries.append(
                            {
                                "id": "q-" + identifier,
                                "text": row["query"],
                                "domain": domain,
                                "qrels": {identifier: 1},
                            }
                        )
                    if len(seen) == pages_per_domain:
                        break
                if len(seen) == pages_per_domain:
                    break
            if len(seen) == pages_per_domain:
                break
        if len(seen) != pages_per_domain:
            raise ValueError(f"insufficient eligible pages in {repo}")
    write(
        output / "source.json",
        {
            "dataset_version": "vidore-v1-local-subset",
            "evidence": "local",
            "selection": {
                "pages_per_domain": pages_per_domain,
                "queries_per_domain": queries_per_domain,
                "min_content": min_content,
            },
            "revisions": revisions,
            "pages": pages,
            "queries": queries,
        },
    )


if __name__ == "__main__":
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pages-per-domain", type=int, default=4)
    p.add_argument("--queries-per-domain", type=int, default=3)
    p.add_argument("--min-content", type=int, default=508)
    p.add_argument("--revisions", type=Path, help="JSON mapping of HF dataset IDs to commits")
    args = p.parse_args()
    if (
        not 0 < args.queries_per_domain <= args.pages_per_domain
        or not 0 <= args.min_content <= 1024
    ):
        p.error("invalid sample counts or content requirement")
    prepare(
        args.output,
        args.pages_per_domain,
        args.queries_per_domain,
        args.min_content,
        json.loads(args.revisions.read_text()) if args.revisions else {},
    )
