"""Spatial-half and instruction registers with auditable source IDs."""

import numpy as np


def register_pool(page, blank_mask):
    blank = np.flatnonzero(np.asarray(blank_mask).reshape(1024))
    groups = []
    for half in range(2):
        ids = blank[blank // 512 == half]
        source = "blank_half"
        if not len(ids):
            ids, source = blank, "all_blanks"
        if not len(ids):
            ids, source = np.arange(half * 512, (half + 1) * 512), "visual_half"
        groups.append((ids, source))
    groups.extend([(np.arange(1024, 1027), "prompt_first"), (np.arange(1027, 1030), "prompt_last")])
    return [
        (
            page[ids].mean(axis=0, dtype=np.float32),
            {"kind": "register", "source": source, "members": ids.tolist()},
        )
        for ids, source in groups
    ]
