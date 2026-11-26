"""Pinned official Transformers port. All heavyweight imports are lazy."""

from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from layoutbudget.compression.pipeline import validate_page
from layoutbudget.io import array, new_output, read, unique, write
from layoutbudget.preprocessing.pdf_renderer import render_pdf

CHECKPOINT = "vidore/colpali-v1.3-hf"
REVISION = "133a9eb02947310513f52f8f0d39d622e0eab8dc"


def canonicalize(embeddings, ids, attention, image_id):
    live = np.asarray(attention, dtype=bool)
    ids = np.asarray(ids)[live]
    v = np.asarray(embeddings)[live]
    visual = ids == image_id
    if visual.sum() != 1024 or (~visual).sum() != 6:
        raise ValueError(
            f"incompatible processor: {visual.sum()} image tokens and {(~visual).sum()} prompt tokens"
        )
    return validate_page(np.concatenate([v[visual], v[~visual]])), ids[~visual].tolist()


class ColPaliAdapter:
    def __init__(self, checkpoint=CHECKPOINT, revision=REVISION, device="auto"):
        import torch
        from transformers import ColPaliForRetrieval, ColPaliProcessor

        self.torch = torch
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        self.processor = ColPaliProcessor.from_pretrained(checkpoint, revision=revision)
        dtype = (
            torch.bfloat16
            if self.device == "cpu" or torch.cuda.is_bf16_supported()
            else torch.float16
        )
        self.model = ColPaliForRetrieval.from_pretrained(
            checkpoint, revision=revision, torch_dtype=dtype
        )
        vision = self.model.config.vlm_config.vision_config
        if (vision.image_size, vision.patch_size, self.model.config.embedding_dim) != (
            448,
            14,
            128,
        ):
            raise ValueError("checkpoint vision grid or embedding dimension is incompatible")
        self.model.to(self.device).eval()
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision
        self.checkpoint = checkpoint

    def _encode(self, **inputs):
        batch = self.processor(**inputs, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            embeddings = self.model(**batch).embeddings.to(self.torch.float16).cpu().numpy()
        return embeddings, batch.input_ids.cpu().numpy(), batch.attention_mask.cpu().numpy()

    def pages(self, images):
        vectors, ids, attention = self._encode(images=list(images))
        return [
            canonicalize(v, i, a, self.processor.image_token_id)
            for v, i, a in zip(vectors, ids, attention, strict=True)
        ]

    def queries(self, texts):
        vectors, _, attention = self._encode(text=list(texts))
        return [v[a.astype(bool)] for v, a in zip(vectors, attention, strict=True)]


def extract(source, output, adapter):
    """Read a PDF/directory or an image/query source manifest and write canonical data."""
    start = perf_counter()
    timestamp = datetime.now(UTC).isoformat()
    with new_output(output) as staging:
        _extract_into(Path(source), staging, adapter)
        from layoutbudget.evaluation.protocol import environment

        write(
            staging / "extraction.json",
            {
                "timestamp": timestamp,
                "elapsed_s": perf_counter() - start,
                "checkpoint": adapter.checkpoint,
                "revision": adapter.revision,
                "device": adapter.device,
                "dtype": str(adapter.model.dtype),
                "environment": environment(),
                "files": "manifest.json",
            },
        )


def _extract_into(source, output, adapter):
    queries = []
    if source.suffix.lower() == ".json":
        descriptor = read(source)
        rows = unique(descriptor["pages"], "pages")

        def images():
            for row in rows:
                with Image.open(source.parent / row["image"]) as im:
                    yield row, im.convert("RGB")

        if descriptor.get("queries"):
            queries = unique(descriptor["queries"], "queries")
    else:
        pdfs = sorted(source.glob("*.pdf")) if source.is_dir() else [source]
        descriptor = {"dataset_version": "user-pdf", "evidence": "local"}

        def images():
            for pdf in pdfs:
                for number, img in enumerate(render_pdf(pdf), 1):
                    yield (
                        {"id": f"{pdf.stem}#p{number}", "source_pdf": pdf.name, "page": number},
                        img,
                    )

    pages = []
    for n, (row, image) in enumerate(images()):
        ((vec, prompt_ids),) = adapter.pages([image])
        name = f"page-{n:05d}"
        if "cell_ids" in row:
            cells = array(source.parent, row["cell_ids"])
            if cells.shape != (1024,) or cells.dtype.kind not in "iu":
                raise ValueError(f"invalid cell annotation for {row['id']}")
            filename = name + "-cells.npy"
            np.save(output / filename, cells)
            row = {**row, "cell_ids": filename}
        image.save(output / (name + ".png"))
        np.save(output / (name + ".npy"), vec)
        pages.append(
            {**row, "image": name + ".png", "embedding": name + ".npy", "prompt_ids": prompt_ids}
        )
    unique(pages, "pages")
    encoded = []
    for n, row in enumerate(queries):
        (vector,) = adapter.queries([row["text"]])
        filename = f"query-{n:05d}.npy"
        np.save(output / filename, vector)
        encoded.append({**row, "embedding": filename})
    write(output / "queries.json", encoded)
    write(
        output / "manifest.json",
        {
            **descriptor,
            "layout": "visual1024_prompt6",
            "pages": pages,
            "queries": "queries.json",
            "checkpoint": adapter.checkpoint,
            "revision": adapter.revision,
        },
    )
