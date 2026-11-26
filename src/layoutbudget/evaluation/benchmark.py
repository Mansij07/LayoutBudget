"""Execute matched-corpus comparisons, byte measurements, ablations and bootstrap tests."""

import json
import logging
from dataclasses import asdict, replace
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml

from layoutbudget.analysis.sobel_entropy import analyze
from layoutbudget.baselines.pooling import baseline
from layoutbudget.compression.pipeline import compress_layout
from layoutbudget.config import BUDGETS, configured
from layoutbudget.evaluation.bootstrap import paired_bootstrap
from layoutbudget.evaluation.protocol import dataset, environment, fingerprint
from layoutbudget.indexing.compressed_index import save_index
from layoutbudget.indexing.serialization import RAW_BYTES
from layoutbudget.io import array, read, write
from layoutbudget.preprocessing.image_loader import page_pixels
from layoutbudget.retrieval.maxsim import SearchIndex, matrix
from layoutbudget.retrieval.metrics import metrics

ABLATIONS = {
    "without_registers": {"registers": False},
    "without_saliency": {"saliency": False},
    "without_orthogonal": {"orthogonal": False},
    "without_consolidation": {"consolidate": False},
    "without_quantization": {"mixed_precision": False},
    "linear_area": {"gamma": 1.0},
}
BASELINES = (
    "mean_single",
    "norm_topk",
    "uniform_windows",
    "hierarchical_ward",
    "visual_cosine_pool",
)


def region_table(rows):
    """Store each component's invariant features once and one allocation column per budget."""
    table = pd.DataFrame(rows)
    keys = ["page", "region"]
    allocations = table.pivot(index=keys, columns="budget", values="allocated").add_prefix(
        "allocated_b"
    )
    features = (
        table.drop(columns=["budget", "allocated"]).drop_duplicates(subset=keys).set_index(keys)
    )
    return features.join(allocations).reset_index()


def dense_size(docs, path):
    with ZipFile(path, "w") as archive:
        archive.writestr("pages.json", json.dumps(list(docs)))
        for n, v in enumerate(docs.values()):
            stream = BytesIO()
            np.save(stream, v, allow_pickle=False)
            archive.writestr(f"{n}.npy", stream.getvalue())
    return path.stat().st_size


def evaluate_queries(index, queries, name, budget, repeats):
    index.rank(queries[0]["vector"])
    rows = []
    for q in queries:
        start = perf_counter()
        for _ in range(repeats):
            ranking = index.rank(q["vector"])
        latency = (perf_counter() - start) * 1000 / repeats
        gain, recall = metrics([i for i, _ in ranking], q["qrels"])
        rows.append(
            {
                "method": name,
                "budget": budget,
                "query": q["id"],
                "domain": q["domain"],
                "ndcg5": gain,
                "recall1": recall,
                "latency_ms": latency,
            }
        )
    return rows


def external_docs(desc, pages, info, budget, root):
    manifest = root / desc["manifest"]
    external = read(manifest)
    for field in ("source", "version", "configuration"):
        if not external.get(field):
            raise ValueError(f"external baseline needs {field}")
    if external["checkpoint"] != info["checkpoint"] or external["revision"] != info["revision"]:
        raise ValueError("external baseline has incompatible query encoder")
    vectors = {i: array(manifest.parent, f) for i, f in external["budgets"][str(budget)].items()}
    if set(vectors) != {r["id"] for r in pages}:
        raise ValueError("external baseline page IDs differ")
    for v in vectors.values():
        matrix(v)
        if v.dtype != np.float16 or len(v) != budget:
            raise ValueError("external baseline must supply comparable FP16 budgeted matrices")
    return vectors


def run(config_file, ablations=False):
    config_file = Path(config_file)
    root = config_file.parent
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    info, pages, queries = dataset(root / cfg["dataset"], cfg.get("expected_counts"))
    settings = configured(cfg.get("compression"))
    budgets = cfg.get("budgets", list(BUDGETS))
    seed = int(cfg.get("seed", 42))
    repeats = int(cfg.get("latency_repeats", 1))
    if repeats < 1 or not budgets or any(b not in BUDGETS for b in budgets):
        raise ValueError("invalid latency repetitions or budget list")
    out = root / cfg["output"] / ("ablations" if ablations else "benchmark")
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    runtime = environment()
    names = cfg.get("baselines", list(BASELINES))
    jobs = [("full", 1030, None)]
    if ablations:
        jobs.append(("layoutbudget", settings.budget, settings))
        jobs.extend(
            (n, settings.budget, replace(settings, **change)) for n, change in ABLATIONS.items()
        )
    else:
        for b in budgets:
            jobs.append(("layoutbudget", b, replace(settings, budget=b)))
            for name in names:
                if name != "mean_single" or b == budgets[0]:
                    jobs.append((name, 1 if name == "mean_single" else b, None))
            jobs.extend((name, b, None) for name in cfg.get("external", {}))
    observations, summary, regions, domain_rows = [], [], [], []
    timings = []
    for p in pages:
        p["trees"] = {}
        t = perf_counter()
        pixels = page_pixels(p["path"])
        ready = perf_counter()
        p["layout"] = analyze(pixels, settings.rules)
        finish = perf_counter()
        timings.append(
            {
                "page": p["id"],
                "analysis_ms": 1000 * (finish - ready),
                "decode_resize_ms": 1000 * (ready - t),
            }
        )
    for name, budget, profile in jobs:
        logging.getLogger(__name__).info("method=%s budget=%d pages=%d", name, budget, len(pages))
        job_start = perf_counter()
        docs, packed, sizes, errors = {}, {}, [], []
        with TemporaryDirectory(dir=out) as tmp:
            path = Path(tmp) / "index.zip"
            if name in cfg.get("external", {}):
                docs = external_docs(cfg["external"][name], pages, info, budget, root)
            else:
                for p in pages:
                    if profile is None:
                        docs[p["id"]] = baseline(name, p["vector"], budget, p["trees"])
                    else:
                        page = compress_layout(
                            p["layout"], p["vector"], profile, cell_ids=p["cells"]
                        )
                        packed[p["id"]] = page
                        docs[p["id"]] = page.vectors()
                        sizes.append(page.storage())
                        errors.append(page.metadata["quantization_rmse"])
                        if name == "layoutbudget":
                            regions.extend(
                                {"page": p["id"], "budget": budget, **r}
                                for r in page.metadata["regions"]
                            )
            if packed:
                save_index(path, packed.items())
                per_page = path.stat().st_size / len(pages)
            else:
                per_page = dense_size(docs, path) / len(pages)
        results = evaluate_queries(SearchIndex(docs), queries, name, budget, repeats)
        observations.extend(results)
        df = pd.DataFrame(results)
        means = df.groupby("domain")[["ndcg5", "recall1"]].mean()
        domain_rows.extend(
            {"method": name, "budget": budget, "domain": d, **r}
            for d, r in means.to_dict("index").items()
        )
        record = {
            "method": name,
            "budget": budget,
            "vectors": np.mean([len(v) for v in docs.values()]),
            "macro_ndcg5": means.ndcg5.mean(),
            "recall1": df.recall1.mean(),
            "latency_ms": df.latency_ms.mean(),
            "serialized_kib": per_page / 1024,
            "ratio": RAW_BYTES / per_page,
            "quantization_rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        }
        if sizes:
            record.update(
                {
                    k: float(np.mean([s[k] for s in sizes]))
                    for k in (
                        "int4_bytes",
                        "int8_bytes",
                        "fp16_bytes",
                        "payload_bytes",
                        "header_bytes",
                        "metadata_bytes",
                    )
                }
            )
            record["record_kib"] = (record["payload_bytes"] + record["header_bytes"]) / 1024
        else:
            record["record_kib"] = np.mean([v.nbytes for v in docs.values()]) / 1024
        record["elapsed_s"] = perf_counter() - job_start
        summary.append(record)
    s = pd.DataFrame(summary)
    upper = s.loc[s.method == "full", "macro_ndcg5"].iloc[0]
    s["retention"] = s.macro_ndcg5 / upper if upper else np.nan
    s.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(domain_rows).to_csv(out / "domains.csv", index=False)
    obs = pd.DataFrame(observations)
    obs.to_csv(out / "queries.csv", index=False)
    region_table(regions).to_csv(out / "regions.csv", index=False)
    comparisons = []
    for b in sorted(obs.loc[obs.method == "layoutbudget", "budget"].unique()):
        a = obs[(obs.method == "layoutbudget") & (obs.budget == b)].set_index("query")
        for (other, other_b), group in obs.groupby(["method", "budget"]):
            if other == "layoutbudget" or (other_b != b and other not in ("full", "mean_single")):
                continue
            paired = group.set_index("query").loc[a.index]
            comparisons.append(
                {
                    "budget": b,
                    "baseline": other,
                    **paired_bootstrap(a.ndcg5, paired.ndcg5, a.domain, seed=seed),
                }
            )
    pd.DataFrame(comparisons).to_csv(out / "bootstrap.csv", index=False)
    pd.DataFrame(timings).to_csv(out / "analysis_time.csv", index=False)
    write(
        out / "run.json",
        {
            "timestamp": timestamp,
            "elapsed_s": perf_counter() - start,
            "environment": runtime,
            "config": cfg,
            "resolved_compression": asdict(settings),
            "ablation_switches": ABLATIONS if ablations else {},
            "seed": seed,
            "pages": len(pages),
            "queries": len(queries),
            "checkpoint": info["checkpoint"],
            "revision": info["revision"],
            "dataset_version": info["dataset_version"],
            "evidence": info["evidence"],
            "selection": info.get("selection"),
            "revisions": info.get("revisions"),
            "data_sha256": fingerprint(pages, queries),
            "outputs": [
                "metrics.csv",
                "queries.csv",
                "domains.csv",
                "bootstrap.csv",
                "regions.csv",
                "analysis_time.csv",
            ],
        },
    )
    return out
