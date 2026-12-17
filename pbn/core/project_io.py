"""Save and load projects, .patchwork (or the older .pbn): a zip of the source image, arrays and JSON state."""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict

import numpy as np
from PIL import Image

from .model import DocumentState, Settings

FORMAT_VERSION = 1


def _npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr))
    return buf.getvalue()


def save_project(path: str, source: np.ndarray, state: DocumentState, settings: Settings) -> None:
    meta = {
        "version": FORMAT_VERSION,
        "settings": asdict(settings),
        "palette": [list(c) for c in state.palette],
        "description": state.description,
        "scale": state.scale,
        "scale_method": state.scale_method,
    }
    png = io.BytesIO()
    Image.fromarray(source).save(png, format="PNG")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("project.json", json.dumps(meta, indent=2))
        z.writestr("source.png", png.getvalue())
        if state.original is not None:  # the image as opened, for scaling again
            png = io.BytesIO()
            Image.fromarray(state.original).save(png, format="PNG")
            z.writestr("original.png", png.getvalue())
        if state.mask is not None:
            z.writestr("mask.npy", _npy(state.mask))
        if state.labels is not None:
            z.writestr("labels.npy", _npy(state.labels))
        if state.vector is not None:
            from .vector import to_json
            z.writestr("vector.json", to_json(state.vector))


def load_project(path: str) -> tuple[np.ndarray, DocumentState, Settings]:
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("project.json"))
        source = np.asarray(Image.open(io.BytesIO(z.read("source.png"))).convert("RGB")).copy()
        names = set(z.namelist())
        original = (np.asarray(Image.open(io.BytesIO(z.read("original.png"))).convert("RGB")).copy()
                    if "original.png" in names else None)
        mask = np.load(io.BytesIO(z.read("mask.npy"))) if "mask.npy" in names else None
        labels = np.load(io.BytesIO(z.read("labels.npy"))) if "labels.npy" in names else None
        vector = None
        if "vector.json" in names:
            from .vector import from_json
            vector = from_json(z.read("vector.json").decode("utf-8"))
    known = Settings.__dataclass_fields__
    settings = Settings(**{k: v for k, v in meta.get("settings", {}).items() if k in known})
    if mask is None:
        mask = np.ones(source.shape[:2], dtype=bool)
    state = DocumentState(source=source, mask=mask, labels=labels,
                          palette=tuple(tuple(c) for c in meta.get("palette", [])),
                          description=meta.get("description", "Loaded project"), vector=vector,
                          original=original, scale=float(meta.get("scale", 1.0)),
                          scale_method=meta.get("scale_method", ""))
    return source, state, settings
