"""Connected single-color regions of a label map."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# 4-connectivity: areas touching only at a corner are separate regions.
FOUR = ndimage.generate_binary_structure(2, 1)


def label_regions(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (region_map, region_color) using 4-connectivity per color."""
    region_map = np.full(labels.shape, -1, dtype=np.int32)
    colors: list[np.ndarray] = []
    offset = 0
    for c in np.unique(labels):
        lab, n = ndimage.label(labels == c, structure=FOUR)
        mask = lab > 0
        region_map[mask] = lab[mask] - 1 + offset
        colors.append(np.full(n, c, dtype=np.int32))
        offset += n
    color = np.concatenate(colors) if colors else np.zeros(0, dtype=np.int32)
    return region_map, color


def patch_counts(labels: np.ndarray, n_colors: int) -> np.ndarray:
    """Number of patches (4-connected regions, one number each) per palette color."""
    from .model import EXCLUDED

    _, color = label_regions(np.asarray(labels))
    color = color[color != EXCLUDED]
    return np.bincount(color, minlength=n_colors)[:n_colors]
