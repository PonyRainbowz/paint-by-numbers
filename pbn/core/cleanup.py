"""Noise removal and simplification on label maps.

All functions take and return a (H, W) uint8 label map. `target` restricts an
operation to one palette index; None means all colors.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from .regions import label_regions

UNKNOWN = -1


def disk(radius: int) -> np.ndarray:
    r = max(0, int(round(radius)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return xx * xx + yy * yy <= r * r + r  # slightly fuller disk for small radii


def fill_unknown(labels: np.ndarray) -> np.ndarray:
    """Replace UNKNOWN pixels (int array) with the nearest known label."""
    unknown = labels == UNKNOWN
    if not unknown.any():
        return labels.astype(np.uint8)
    if unknown.all():
        raise ValueError("Nothing left to fill from")
    _, (iy, ix) = ndimage.distance_transform_edt(unknown, return_indices=True)
    return labels[iy, ix].astype(np.uint8)


def remove_small_regions(labels: np.ndarray, min_area: int, target: int | None = None) -> np.ndarray:
    """Fill regions smaller than `min_area` pixels with the surrounding colors."""
    out = labels
    for _ in range(4):
        region_map, color = label_regions(out)
        area = np.bincount(region_map.ravel(), minlength=len(color))
        small = area < min_area
        if target is not None:
            small &= color == target
        if not small.any():
            break
        if small.all():  # keep the biggest region so there is something to grow from
            small[area.argmax()] = False
        work = out.astype(np.int16)
        work[small[region_map]] = UNKNOWN
        out = fill_unknown(work)
    return out


def _open_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    se = disk(radius)
    p = se.shape[0]
    padded = np.pad(mask, p, mode="edge")  # don't erode at the image edge
    opened = ndimage.binary_opening(padded, structure=se)
    return opened[p:-p, p:-p]


def open_labels(labels: np.ndarray, radius: int, target: int | None = None) -> np.ndarray:
    """Shrink then grow: removes thin parts, spurs and narrow bridges."""
    if radius < 1:
        return labels
    work = labels.astype(np.int16)
    colors = [target] if target is not None else np.unique(labels).tolist()
    for c in colors:
        mask = labels == c
        work[mask & ~_open_mask(mask, radius)] = UNKNOWN
    if (work == UNKNOWN).all():
        return labels
    return fill_unknown(work)


def close_labels(labels: np.ndarray, radius: int, target: int) -> np.ndarray:
    """Grow then shrink one color: heals cracks and closes small gaps in it."""
    if radius < 1:
        return labels
    se = disk(radius)
    p = se.shape[0]
    mask = np.pad(labels == target, p, mode="edge")
    closed = ndimage.binary_closing(mask, structure=se)[p:-p, p:-p]
    out = labels.copy()
    out[closed] = target
    return out


def majority_filter(labels: np.ndarray, radius: int, target: int | None = None) -> np.ndarray:
    """Every pixel takes the most common color within `radius`. Smooths jagged edges."""
    if radius < 1:
        return labels
    kernel = disk(radius).astype(np.float32)
    colors = np.unique(labels)
    best = np.full(labels.shape, -1.0, dtype=np.float32)
    out = labels.copy()
    for c in colors:
        count = cv2.filter2D((labels == c).astype(np.float32), -1, kernel,
                             borderType=cv2.BORDER_REPLICATE)
        better = count > best + 1e-4
        out[better] = c
        best = np.maximum(best, count)
    if target is not None:  # only let the target color grow or shrink
        changed = (out != labels) & ((out == target) | (labels == target))
        out = np.where(changed, out, labels).astype(np.uint8)
    return out


def merge_colors(labels: np.ndarray, palette, keep: int, merge: list[int]) -> tuple[np.ndarray, list]:
    """Recolor all `merge` entries to `keep` and drop them from the palette."""
    from .quantize import compact_masked as compact

    out = labels.copy()
    for m in merge:
        out[labels == m] = keep
    return compact(out, palette)


def morph_each_region(labels: np.ndarray, radius: int, mode: str,
                      target: int | None = None) -> np.ndarray:
    """Inflate/deflate every connected patch on its own, then merge the results.

    mode "close" inflates then deflates each patch (fills notches and cracks);
    mode "open" deflates then inflates each patch (removes thin parts). With a
    target, only patches of that color are reshaped; others keep their shape.
    Pixels claimed by several patches (overlaps) or by none (blanks) are given
    the color of the nearest pixel that exactly one patch claims.
    """
    if radius < 1:
        return labels
    if mode not in ("open", "close"):
        raise ValueError(f"Unknown mode {mode!r}")
    region_map, color = label_regions(labels)
    se = disk(radius)
    margin = se.shape[0] + 1
    h, w = labels.shape
    claims = np.zeros(labels.shape, dtype=np.int32)
    owner = np.zeros(labels.shape, dtype=np.int16)
    morph = ndimage.binary_closing if mode == "close" else ndimage.binary_opening

    for rid, sl in enumerate(ndimage.find_objects(region_map + 1)):
        if sl is None:
            continue
        c = int(color[rid])
        if target is not None and c != target:
            m_sl, mask = sl, region_map[sl] == rid
        else:
            y0, y1 = max(0, sl[0].start - margin), min(h, sl[0].stop + margin)
            x0, x1 = max(0, sl[1].start - margin), min(w, sl[1].stop + margin)
            m_sl = (slice(y0, y1), slice(x0, x1))
            mask = region_map[m_sl] == rid
            p = se.shape[0]
            # Edge padding so patches are not eaten away at the image border.
            mask = morph(np.pad(mask, p, mode="edge"), structure=se)[p:-p, p:-p]
        claims[m_sl] += mask
        owner[m_sl][mask] = c

    work = np.where(claims == 1, owner, UNKNOWN).astype(np.int16)
    if (work == UNKNOWN).all():
        return labels
    return fill_unknown(work)


def masked(fn, labels: np.ndarray, *args, **kwargs) -> np.ndarray:
    """Run a cleanup operation on the figure only: excluded pixels stay excluded and
    figure pixels the operation turned into EXCLUDED get the nearest figure color."""
    from .model import EXCLUDED

    inside = labels != EXCLUDED
    out = fn(labels, *args, **kwargs)
    work = out.astype(np.int16)
    work[~inside | (out == EXCLUDED)] = UNKNOWN
    if (work == UNKNOWN).all():
        return labels
    res = fill_unknown(work)
    res[~inside] = EXCLUDED
    return res
