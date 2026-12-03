"""Logic behind the Streamlit demo (PID Section 9.10), kept separate from the page layout so it
can be unit-tested without a browser.

The app (app/streamlit_app.py) only draws widgets and calls these functions.
"""

from __future__ import annotations

import io
import json
import time
import zipfile
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from lowlight.enhance import enhance, ensure_rgb_uint8
from lowlight.labels import IGNORE_INDEX, NUM_CLASSES
from lowlight.metrics import image_scores

MAX_SIDE = 1024  # uploads are shrunk to at most this many pixels on the longer side (speed)
MIN_SIDE = 32  # smaller images are refused: the models need some detail to work with

STREET_NOTE = (
    "The models only know the 19 street-scene classes of Cityscapes (road, car, person, sky ...). "
    "On other photos (rooms, faces, food) every pixel is still forced into one of those classes, "
    "so please use street or road photos."
)


class DemoInputError(ValueError):
    """A problem with an uploaded file, explained in plain words for the user."""


def apply_exif_orientation(img: np.ndarray, data: bytes) -> np.ndarray:
    """Turn the image upright as the camera recorded it.

    Phones save portrait photos sideways plus an EXIF "orientation" tag; OpenCV ignores that tag,
    so without this step a portrait photo would be segmented lying on its side.
    """
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as im:
            orientation = int(im.getexif().get(0x0112, 1))
    except Exception:  # not readable by Pillow or no EXIF: keep the image as it is
        return img
    T = Image.Transpose
    step = {
        2: T.FLIP_LEFT_RIGHT,
        3: T.ROTATE_180,
        4: T.FLIP_TOP_BOTTOM,
        5: T.TRANSPOSE,
        6: T.ROTATE_270,
        7: T.TRANSVERSE,
        8: T.ROTATE_90,
    }.get(orientation)
    if step is None:
        return img
    return np.asarray(Image.fromarray(img).transpose(step))


def decode_image(data: bytes) -> np.ndarray:
    """Uploaded file bytes -> RGB uint8 image. Handles grayscale, RGBA and 16-bit files."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED) if arr.size else None
    if img is None:
        raise DemoInputError(
            "This file is not an image that can be read. Use a JPG, PNG or WebP file."
        )
    if img.dtype == np.uint16:
        img = (img / 257).round().astype(np.uint8)  # 16-bit -> 8-bit
    elif img.dtype != np.uint8:
        raise DemoInputError(f"Unsupported image type ({img.dtype}). Use an 8-bit PNG or JPG.")
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    elif img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # OpenCV reads BGR; the package uses RGB
    img = apply_exif_orientation(ensure_rgb_uint8(img), data)  # grayscale -> 3 channels
    if min(img.shape[:2]) < MIN_SIDE:
        raise DemoInputError(
            f"The image is too small ({img.shape[1]} x {img.shape[0]} pixels). "
            f"Use an image at least {MIN_SIDE} pixels on each side."
        )
    return img


def downscale(img: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    """Shrink so the longer side is at most `max_side` (keeps the aspect ratio)."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def decode_mask(data: bytes, original_hw: tuple[int, int], work_hw: tuple[int, int]) -> np.ndarray:
    """Uploaded ground-truth trainId mask -> uint8 mask at the working size.

    The mask must have the same size as the ORIGINAL uploaded image (before shrinking). It is then
    shrunk with nearest-neighbour, which never invents new class values.
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    mask = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED) if arr.size else None
    if mask is None:
        raise DemoInputError("The ground-truth file is not an image that can be read.")
    if mask.ndim == 3:
        channels = mask[..., :3]
        if not (
            np.all(channels[..., 0] == channels[..., 1])
            and np.all(channels[..., 1] == channels[..., 2])
        ):
            raise DemoInputError(
                "The ground truth looks like a colour picture. Upload the single-channel "
                "*_labelTrainIds.png file (pixel values 0-18, 255 = ignore)."
            )
        mask = channels[..., 0]
    if mask.dtype != np.uint8:
        raise DemoInputError("The ground-truth mask must be an 8-bit PNG.")
    if mask.shape != tuple(original_hw):
        raise DemoInputError(
            f"The ground-truth mask is {mask.shape[1]} x {mask.shape[0]} pixels but the image is "
            f"{original_hw[1]} x {original_hw[0]}. They must be the same size."
        )
    bad = (mask >= NUM_CLASSES) & (mask != IGNORE_INDEX)
    if bad.any():
        raise DemoInputError(
            "The ground-truth mask has values that are not trainIds (allowed: 0-18 and 255)."
        )
    if mask.shape != tuple(work_hw):
        mask = cv2.resize(mask, (work_hw[1], work_hw[0]), interpolation=cv2.INTER_NEAREST)
    return mask


@dataclass
class MethodResult:
    """Everything the page shows for one method."""

    method: str
    params: dict[str, Any]
    image: np.ndarray
    mask: np.ndarray
    enhance_ms: float
    segment_ms: float
    scores: dict[str, float] = field(default_factory=dict)  # only with a ground-truth mask


def run_methods(
    img: np.ndarray,
    methods: list[tuple[str, dict[str, Any]]],
    segmenter: Any,
    gt: np.ndarray | None = None,
) -> list[MethodResult]:
    """Enhance the image with each method, segment it, and score it if a mask is given."""
    out = []
    for method, params in methods:
        t0 = time.perf_counter()
        enhanced = enhance(img, method, **params)
        t1 = time.perf_counter()
        mask = segmenter.predict(enhanced)
        t2 = time.perf_counter()
        scores = image_scores(mask, gt)[1] if gt is not None else {}
        out.append(
            MethodResult(method, params, enhanced, mask, 1000 * (t1 - t0), 1000 * (t2 - t1), scores)
        )
    return out


def label(method: str, params: dict[str, Any]) -> str:
    """'gamma (gamma=0.5)' style name for tables and captions."""
    if not params:
        return method
    return (
        method
        + " ("
        + ", ".join(
            f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in params.items()
        )
        + ")"
    )


def score_table(results: list[MethodResult]) -> list[dict[str, Any]]:
    """Per-method mIoU and Dice (%), best mIoU marked, for the page and the ZIP."""
    rows = [
        {
            "method": label(r.method, r.params),
            "mIoU (%)": round(100 * r.scores["miou"], 2),
            "mean Dice (%)": round(100 * r.scores["mean_dice"], 2),
            "pixel accuracy (%)": round(100 * r.scores["pixel_acc"], 2),
        }
        for r in results
        if r.scores
    ]
    if rows:
        best = max(range(len(rows)), key=lambda i: np.nan_to_num(rows[i]["mIoU (%)"], nan=-1))
        for i, row in enumerate(rows):
            row["best"] = "yes" if i == best else ""
    return rows


def timing_table(results: list[MethodResult]) -> list[dict[str, Any]]:
    return [
        {
            "method": label(r.method, r.params),
            "enhancement (ms)": round(r.enhance_ms, 2),
            "segmentation (ms)": round(r.segment_ms, 1),
            "total (ms)": round(r.enhance_ms + r.segment_ms, 1),
        }
        for r in results
    ]


def _png(img: np.ndarray) -> bytes:
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Could not encode PNG")
    return buf.tobytes()


def results_zip(
    original: np.ndarray, results: list[MethodResult], extra: dict[str, Any] | None = None
) -> bytes:
    """All outputs in one ZIP: input, enhanced images, coloured masks, raw masks, tables."""
    from lowlight.viz import colorize, legend

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("input.png", _png(original))
        z.writestr("legend.png", _png(legend()))
        for r in results:
            name = r.method
            z.writestr(f"{name}/enhanced.png", _png(r.image))
            z.writestr(f"{name}/mask_colour.png", _png(colorize(r.mask)))
            z.writestr(f"{name}/mask_trainids.png", _png(r.mask))
        info = {
            "timing": timing_table(results),
            "scores": score_table(results),
            "methods": [{"method": r.method, "params": r.params} for r in results],
            **(extra or {}),
        }
        z.writestr("results.json", json.dumps(info, indent=2, default=str))
    return buf.getvalue()


def histogram_figure(images: dict[str, np.ndarray]):
    """Matplotlib figure of the L-channel histogram of each image (before and after)."""
    from lowlight.features import l_histogram
    from lowlight.viz import METHOD_COLORS, _plt

    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.linspace(0, 1, 256)
    for name, img in images.items():
        color = "#000000" if name == "input" else METHOD_COLORS.get(name)
        ax.plot(x, l_histogram(img), label=name, color=color, linewidth=1.4)
    ax.set_xlabel("lightness (0 = black, 1 = white)")
    ax.set_ylabel("share of pixels")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def feature_sentences(feats: dict[str, float]) -> list[str]:
    """The selector's input features in plain words."""
    return [
        f"Mean lightness: {feats['mean_l']:.2f} (0 = black, 1 = white)",
        f"Share of very dark pixels: {100 * feats['frac_dark']:.0f}%",
        f"Share of very bright pixels: {100 * feats['frac_bright']:.0f}%",
        f"Contrast (RMS): {feats['rms_contrast']:.3f}",
        f"Detail (entropy): {feats['entropy']:.2f} bits",
        f"Estimated noise: {feats['noise_sigma']:.4f}",
        f"Light sources (lamps, headlights): {100 * feats['light_source_ratio']:.2f}% of pixels",
    ]
