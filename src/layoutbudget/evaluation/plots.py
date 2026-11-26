"""Render standalone figures exclusively from measured CSVs and run manifests."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from layoutbudget.io import read

DISPLAY = {
    "full": "Full ColPali",
    "mean_single": "Single mean",
    "norm_topk": "Norm pruning",
    "uniform_windows": "Spatial pooling",
    "hierarchical_ward": "Ward pooling",
    "visual_cosine_pool": "Cosine pooling",
    "layoutbudget": "LayoutBudget-Pro",
    "dense_text": "Dense text",
    "figure_chart": "Figures / charts",
    "heading_cap": "Headings",
    "table": "Tables",
    "registers": "Registers",
    "without_registers": "Without registers",
    "without_saliency": "Without visual importance",
    "without_quantization": "FP16 records",
    "without_orthogonal": "Without diversity penalty",
    "linear_area": "Linear area",
    "without_consolidation": "Without consolidation",
}


def plots(source, output):
    root, out = Path(source), Path(output)
    if (root / "study" / "benchmark" / "run.json").is_file():
        root = root / "study"
    if not (root / "benchmark" / "run.json").exists():
        matches = list(root.glob("*/benchmark/run.json"))
        if len(matches) != 1:
            raise ValueError("select an experiment directory containing benchmark/ and ablations/")
        root = matches[0].parents[1]
    out.mkdir(parents=True, exist_ok=True)
    bench = root / "benchmark"
    run = read(bench / "run.json")
    s = pd.read_csv(bench / "metrics.csv")
    regions = pd.read_csv(bench / "regions.csv")
    domains = pd.read_csv(bench / "domains.csv")
    abl = pd.read_csv(root / "ablations/metrics.csv")
    b = run["resolved_compression"]["budget"]
    target = s[(s.budget == b) | s.method.isin(["full", "mean_single"])]
    if "budget" in regions:
        r = regions[regions.budget == b]
    else:
        r = regions.rename(columns={f"allocated_b{b}": "allocated"})
    lb = s[s.method == "layoutbudget"].sort_values("budget")
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "svg.fonttype": "none",
            "svg.hashsalt": "layoutbudget",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def save(fig, name):
        fig.text(
            0.99,
            0.007,
            f"{run['dataset_version']}  ·  {run['pages']} pages / {run['queries']} queries",
            ha="right",
            fontsize=8,
            color="#485768",
        )
        fig.tight_layout(rect=(0, 0.045, 1, 1))
        path = out / (name + ".svg")
        fig.savefig(path, metadata={"Date": None})
        # Matplotlib leaves trailing spaces in multiline SVG path attributes.
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text(
            "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n"
        )
        plt.close(fig)

    def bars(frame, title, y, name, horizontal=False):
        frame = frame.rename(index=DISPLAY)
        if isinstance(frame, pd.DataFrame):
            frame = frame.rename(columns=DISPLAY)
        ax = (
            frame.plot.barh(figsize=(8, 4.8))
            if horizontal
            else frame.plot.bar(figsize=(8, 4.8), rot=23)
        )
        if isinstance(frame, pd.DataFrame):
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
        ax.set_title(title)
        if horizontal:
            ax.set_xlabel(y)
        else:
            ax.set_ylabel(y)
        save(ax.figure, name)

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.axis("off")
    nodes = [
        (0, 0.67, "Page + FP16 tokens"),
        (0.27, 0.67, "Sobel + entropy"),
        (0.53, 0.67, "Density + allocation"),
        (0.82, 0.67, "Select + consolidate"),
        (0.30, 0.13, "4 global registers"),
        (0.65, 0.13, "Pack INT8 / INT4"),
        (0.91, 0.13, "MaxSim"),
    ]
    for x, y, label in nodes:
        ax.text(
            x + 0.035,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=.45", fc="#e6f2f0", ec="#397169"),
        )
    for i, j in ((0, 1), (1, 2), (2, 3), (1, 4), (3, 5), (4, 5), (5, 6)):
        x, y, _ = nodes[i]
        xx, yy, _ = nodes[j]
        ax.annotate(
            "",
            xy=(xx + 0.035, yy),
            xytext=(x + 0.035, y),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", shrinkA=46, shrinkB=42, color="#34616c"),
        )
    ax.set_title(f"LayoutBudget-Pro at {b} vectors per page")
    save(fig, "01-architecture")
    bars(
        target.set_index("method").vectors,
        "Stored embeddings per page",
        "Vectors / page",
        "02-count",
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, group in r.groupby("label"):
        ax.hist(group.density, bins=35, alpha=0.5, label=DISPLAY.get(name, name))
    ax.set(
        title="Distribution of component density",
        xlabel="Weighted density (Eq. 5)",
        ylabel="Regions",
    )
    ax.legend()
    save(fig, "03-density")
    allocation = r.groupby("label").allocated.sum() / run["pages"]
    allocation.loc["registers"] = b - allocation.sum()
    bars(allocation, "Mean content and register allocation", "Vectors / page", "04-allocation")
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, g in s.groupby("method"):
        g = g.sort_values("ratio")
        ax.plot(g.ratio, g.macro_ndcg5 * 100, ".-", label=DISPLAY.get(name, name))
    best = -np.inf
    front = []
    for row in s.sort_values(["ratio", "macro_ndcg5"], ascending=False).itertuples():
        if row.macro_ndcg5 > best:
            front.append((row.ratio, row.macro_ndcg5 * 100))
            best = row.macro_ndcg5
    ax.plot(*zip(*front), ls="--", color="black", lw=1, label="Measured Pareto frontier")
    ax.set(
        xscale="log",
        xlabel="Raw FP16 bytes / serialized index bytes",
        ylabel="Macro nDCG@5 (%)",
        title="Retrieval quality versus serialized compression ratio",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    save(fig, "05-rate-distortion")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, g in s[~s.method.isin(["full", "mean_single"])].groupby("method"):
        ax.plot(g.budget, g.macro_ndcg5 * 100, ".-", label=DISPLAY.get(name, name))
    ax.set(
        title="Retrieval quality by vector budget",
        xlabel="Budget (vectors / page)",
        ylabel="Macro nDCG@5 (%)",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    save(fig, "06-budget")
    d = domains[(domains.budget == b) | domains.method.isin(["full", "mean_single"])]
    bars(
        d.pivot(index="domain", columns="method", values="ndcg5") * 100,
        f"Domain results at B={b} with reference systems",
        "nDCG@5 (%)",
        "07-domains",
    )
    bars(
        abl[abl.method != "full"].set_index("method").macro_ndcg5 * 100,
        f"Independent ablations at B={b}",
        "Macro nDCG@5 (%)",
        "08-ablations",
        True,
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(lb.budget, lb.quantization_rmse, "o-")
    ax.set(
        title="Quantizer reconstruction error",
        xlabel="Budget (vectors / page)",
        ylabel="Coordinate RMSE",
    )
    save(fig, "09-quantization")
    sizes = lb.set_index("budget")[["int4_bytes", "int8_bytes", "metadata_bytes"]].copy() / 1024
    sizes["archive"] = lb.set_index("budget").serialized_kib - sizes.sum(axis=1)
    sizes.columns = ["INT4 records", "INT8 records", "Page metadata", "Archive framing"]
    ax = sizes.plot.bar(stacked=True, rot=0, figsize=(8, 4.5))
    ax.set(
        title="Physical storage by record type and overhead",
        xlabel="Budget (vectors / page)",
        ylabel="KiB / page",
    )
    save(ax.figure, "10-storage")
    bars(
        target.set_index("method").latency_ms,
        "Exhaustive resident CPU retrieval",
        "Milliseconds / query",
        "11-latency",
    )
