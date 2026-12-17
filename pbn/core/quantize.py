"""Reduce an RGB image to a small palette."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from skimage.color import lab2rgb, rgb2lab

from .model import RGB, as_rgb, palette_array

METHODS = ("kmeans", "fixed", "median_cut", "octree")
REPRESENTATIVES = ("mean", "median", "medoid")


def load_image(path: str, max_px: int | None = None) -> np.ndarray:
    """Load an image as RGB uint8, flattening alpha onto white; downscaled to `max_px` on
    the longest side if given."""
    img = Image.open(path)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")
    scale = max_px / max(img.size) if max_px else 1.0
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8).copy()


def prefilter(image: np.ndarray, strength: int) -> np.ndarray:
    """Edge-preserving smoothing; strength 0 disables it."""
    if strength <= 0:
        return image
    d = 2 * strength + 1
    return cv2.bilateralFilter(image, d, 10 * strength + 20, strength * 2 + 3)


def to_lab(rgb: np.ndarray) -> np.ndarray:
    return rgb2lab(np.asarray(rgb, dtype=np.uint8).reshape(-1, 1, 3)).reshape(-1, 3)


def nearest(image: np.ndarray, palette) -> np.ndarray:
    """Label every pixel with the perceptually nearest palette color (CIELAB)."""
    pal = to_lab(palette_array(palette))
    lab = to_lab(image.reshape(-1, 3))
    labels = np.empty(len(lab), dtype=np.uint8)
    step = 1 << 18
    for i in range(0, len(lab), step):
        d = ((lab[i:i + step, None, :] - pal[None]) ** 2).sum(-1)
        labels[i:i + step] = d.argmin(1)
    return labels.reshape(image.shape[:2])


def representative(image: np.ndarray, labels: np.ndarray, k: int, mode: str) -> list[RGB]:
    """Pick a display color for each cluster."""
    flat = image.reshape(-1, 3)
    lab_flat = labels.ravel()
    out = []
    for c in range(k):
        px = flat[lab_flat == c]
        if len(px) == 0:
            out.append((0, 0, 0))
        elif mode == "median":
            out.append(as_rgb(np.median(px, axis=0)))
        elif mode == "medoid":
            # The most common actual color (coarsely binned), avoids muddy averages.
            binned = (px // 8).astype(np.int32)
            keys = binned[:, 0] * 1024 + binned[:, 1] * 32 + binned[:, 2]
            vals, counts = np.unique(keys, return_counts=True)
            mask = keys == vals[counts.argmax()]
            out.append(as_rgb(px[mask].mean(axis=0)))
        else:  # mean, averaged in Lab for perceptual correctness
            mean_lab = to_lab(px[:: max(1, len(px) // 50000)]).mean(axis=0)
            out.append(as_rgb(lab2rgb(mean_lab.reshape(1, 1, 3)).reshape(3) * 255))
    return out


def kmeans(image: np.ndarray, k: int, mode: str = "mean", seed: int = 0) -> tuple[np.ndarray, list[RGB]]:
    from sklearn.cluster import MiniBatchKMeans

    lab = to_lab(image.reshape(-1, 3))
    rng = np.random.default_rng(seed)
    sample = lab[rng.choice(len(lab), size=min(len(lab), 60000), replace=False)]
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=4, batch_size=4096).fit(sample)
    labels = km.predict(lab).astype(np.uint8).reshape(image.shape[:2])
    return labels, representative(image, labels, k, mode)


def pillow_quantize(image: np.ndarray, k: int, method: str, mode: str) -> tuple[np.ndarray, list[RGB]]:
    m = Image.Quantize.MEDIANCUT if method == "median_cut" else Image.Quantize.FASTOCTREE
    q = Image.fromarray(image).quantize(colors=k, method=m, dither=Image.Dither.NONE)
    labels = np.asarray(q, dtype=np.uint8).copy()
    n = int(labels.max()) + 1
    return labels, representative(image, labels, n, mode)


def snap(palette, library) -> list[RGB]:
    """Replace each palette color by the nearest color from a library of colors you own."""
    if not library:
        return list(palette)
    lib = palette_array(library)
    idx = nearest(palette_array(palette).reshape(1, -1, 3), lib).ravel()
    return [tuple(int(v) for v in lib[i]) for i in idx]


def compact(labels: np.ndarray, palette) -> tuple[np.ndarray, list[RGB]]:
    """Drop unused palette entries and merge identical colors."""
    palette = [tuple(int(v) for v in c) for c in palette]
    remap = np.zeros(max(len(palette), int(labels.max()) + 1), dtype=np.uint8)
    used = set(np.unique(labels).tolist())
    new_pal: list[RGB] = []
    for i, c in enumerate(palette):
        if i not in used:
            continue
        if c not in new_pal:
            new_pal.append(c)
        remap[i] = new_pal.index(c)
    return remap[labels], new_pal


def quantize(image: np.ndarray, method: str, k: int = 6, mode: str = "mean",
             fixed_palette=None, snap_library=None, prefilter_strength: int = 0,
             seed: int = 0) -> tuple[np.ndarray, list[RGB]]:
    img = prefilter(image, prefilter_strength)
    if method == "fixed":
        if not fixed_palette:
            raise ValueError("Add at least one color to the fixed palette")
        labels, palette = nearest(img, fixed_palette), [as_rgb(c) for c in fixed_palette]
    elif method == "kmeans":
        labels, palette = kmeans(img, k, mode, seed)
    elif method in ("median_cut", "octree"):
        labels, palette = pillow_quantize(img, k, method, mode)
    else:
        raise ValueError(f"Unknown method {method!r}")
    if snap_library and method != "fixed":
        palette = snap(palette, snap_library)
    return compact(labels, palette)


# ---------------------------------------------------------------- masked images

def compact_masked(labels: np.ndarray, palette) -> tuple[np.ndarray, list[RGB]]:
    """compact() for a label map with EXCLUDED pixels."""
    from .model import EXCLUDED

    inc = labels != EXCLUDED
    out = np.full(labels.shape, EXCLUDED, dtype=np.uint8)
    if not inc.any():
        return out, []
    sub, pal = compact(labels[inc], palette)
    out[inc] = sub
    return out, pal


def quantize_masked(image: np.ndarray, mask: np.ndarray, prefilter_strength: int = 0,
                    **params) -> tuple[np.ndarray, list[RGB]]:
    """Quantize only the pixels inside `mask`; the rest becomes EXCLUDED."""
    from .model import EXCLUDED

    if not mask.any():
        raise ValueError("The mask is empty: nothing to color")
    img = prefilter(image, prefilter_strength)
    sub = np.ascontiguousarray(img[mask]).reshape(-1, 1, 3)
    sub_labels, palette = quantize(sub, **params)
    labels = np.full(mask.shape, EXCLUDED, dtype=np.uint8)
    labels[mask] = sub_labels.ravel()
    return compact_masked(labels, palette)
