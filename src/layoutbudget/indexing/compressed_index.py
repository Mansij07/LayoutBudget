"""Atomically publish immutable ZIP_STORED indexes with a page-ID directory."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, ZipFile

from layoutbudget.indexing.serialization import PackedPage
from layoutbudget.retrieval.maxsim import SearchIndex


def save_index(path, pages):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        with ZipFile(staging, "w", compression=ZIP_STORED) as archive:
            seen = set()
            ids = []
            for identifier, page in pages:
                if not isinstance(identifier, str) or not identifier or identifier in seen:
                    raise ValueError("page ID must be unique and nonempty")
                seen.add(identifier)
                archive.writestr(f"{len(ids)}.lbp", page.dumps())
                ids.append(identifier)
            if not ids:
                raise ValueError("cannot save an empty index")
            archive.writestr("pages.json", json.dumps(ids, ensure_ascii=False).encode())
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def load_index(path) -> SearchIndex:
    with ZipFile(path) as archive:
        ids = json.loads(archive.read("pages.json"))
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate page IDs")
        return SearchIndex(
            {i: PackedPage.loads(archive.read(f"{n}.lbp")).vectors() for n, i in enumerate(ids)}
        )
