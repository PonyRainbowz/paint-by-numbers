"""Change the working resolution of a document (upscale for finer processing)."""
from __future__ import annotations

import cv2
import numpy as np

from .model import EXCLUDED, DocumentState

# key, label, OpenCV interpolation
METHODS = [
    ("blocks", "Pixel blocks (n × n)", cv2.INTER_NEAREST),
    ("bilinear", "Bilinear", cv2.INTER_LINEAR),
    ("bicubic", "Bicubic", cv2.INTER_CUBIC),
    ("lanczos", "Lanczos", cv2.INTER_LANCZOS4),
]
_INTERP = {k: i for k, _, i in METHODS}


def new_shape(shape, factor: float) -> tuple[int, int]:
    h, w = shape[:2]
    return max(1, int(round(h * factor))), max(1, int(round(w * factor)))


def _is_int(factor: float) -> bool:
    return abs(factor - round(factor)) < 1e-9 and factor >= 1


def resample_image(image: np.ndarray, factor: float, method: str) -> np.ndarray:
    """Resize an RGB image. 'blocks' turns every pixel into an n × n block."""
    if method == "blocks" and _is_int(factor):
        n = int(round(factor))
        return np.repeat(np.repeat(image, n, axis=0), n, axis=1)
    h, w = new_shape(image.shape, factor)
    interp = _INTERP[method] if factor >= 1 or method == "blocks" else cv2.INTER_AREA
    out = cv2.resize(image, (w, h), interpolation=interp)
    return np.clip(out, 0, 255).astype(np.uint8)


def resample_labels(labels: np.ndarray, factor: float, smooth: bool) -> np.ndarray:
    """Resize a label map. Smooth: each label is resized as a soft mask and every
    pixel takes the strongest one, which gives smooth boundaries instead of blocks."""
    if not smooth:
        if _is_int(factor):
            n = int(round(factor))
            return np.repeat(np.repeat(labels, n, axis=0), n, axis=1)
        h, w = new_shape(labels.shape, factor)
        return cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST)
    h, w = new_shape(labels.shape, factor)
    best = np.full((h, w), -1.0, dtype=np.float32)
    out = np.zeros((h, w), dtype=labels.dtype)
    for c in np.unique(labels):
        soft = cv2.resize((labels == c).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        better = soft > best
        out[better] = c
        best = np.maximum(best, soft)
    return out


def resample_state(state: DocumentState, factor: float, method: str) -> DocumentState:
    """Resample the source image, mask and colors of a document."""
    from .quantize import compact_masked

    if state.source is None:
        raise ValueError("No image")
    smooth = method != "blocks"
    source = resample_image(state.source, factor, method)
    labels, palette = state.labels, state.palette
    if labels is not None:
        labels, palette = compact_masked(resample_labels(np.asarray(labels), factor, smooth), palette)
        mask = labels != EXCLUDED
    else:
        mask = resample_labels(np.asarray(state.mask).astype(np.uint8), factor, smooth).astype(bool)
    name = dict((k, l) for k, l, _ in METHODS)[method]
    h, w = source.shape[:2]
    return state.evolve(source=source, mask=mask, labels=labels, palette=tuple(palette),
                        description=f"Resample {factor:g}× ({name}) → {w} × {h} px")
