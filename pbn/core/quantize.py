"""Reduce an RGB image to a small palette."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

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


# sRGB <-> CIELAB with the D65 white point (the same formulas as scikit-image).
_RGB2XYZ = np.array([[0.412453, 0.357580, 0.180423],
                     [0.212671, 0.715160, 0.072169],
                     [0.019334, 0.119193, 0.950227]])
_XYZ2RGB = np.linalg.inv(_RGB2XYZ)
_WHITE = np.array([0.95047, 1.0, 1.08883])


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """CIELAB (n, 3) of uint8 RGB colors of any shape (..., 3)."""
    c = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ _RGB2XYZ.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]),
                     200 * (f[:, 1] - f[:, 2])], axis=1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """RGB in 0..1 (n, 3) of CIELAB colors (..., 3), clipped to the sRGB range."""
    lab = np.asarray(lab, dtype=np.float64).reshape(-1, 3)
    fy = (lab[:, 0] + 16) / 116
    f = np.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], axis=1)
    xyz = np.where(f > 0.2068966, f ** 3, (f - 16 / 116) / 7.787) * _WHITE
    c = np.clip(xyz @ _XYZ2RGB.T, 0, None)
    c = np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(c, 0, 1)


def nearest(image: np.ndarray, palette) -> np.ndarray:
    """Label every pixel with the perceptually nearest palette color (CIELAB)."""
    pal = to_lab(palette_array(palette))
    return _nearest_lab(to_lab(image.reshape(-1, 3)), pal).reshape(image.shape[:2])


def _nearest_lab(lab: np.ndarray, pal: np.ndarray) -> np.ndarray:
    """Index of the nearest of the Lab colors `pal` for every Lab color in `lab`."""
    labels = np.empty(len(lab), dtype=np.uint8)
    step = 1 << 18
    for i in range(0, len(lab), step):
        d = ((lab[i:i + step, None, :] - pal[None]) ** 2).sum(-1)
        labels[i:i + step] = d.argmin(1)
    return labels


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
            out.append(as_rgb(lab_to_rgb(mean_lab)[0] * 255))
    return out


def kmeans(image: np.ndarray, k: int, mode: str = "mean", seed: int = 0) -> tuple[np.ndarray, list[RGB]]:
    """K-means in CIELAB on a sample of the pixels (k-means++ start, best of 2 runs); every
    pixel then gets the nearest center."""
    lab = to_lab(image.reshape(-1, 3))
    rng = np.random.default_rng(seed)
    sample = lab[rng.choice(len(lab), size=min(len(lab), 60000), replace=False)]
    k = min(k, len(np.unique(sample.round(3), axis=0)))
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.01)
    _, _, centers = cv2.kmeans(sample.astype(np.float32), k, None, criteria, 2,
                               cv2.KMEANS_PP_CENTERS)
    labels = _nearest_lab(lab, centers.astype(np.float64)).reshape(image.shape[:2])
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
