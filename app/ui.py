"""Shared pieces of the web app: settings, cached models, styling and small widgets."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import streamlit as st

from lowlight.config import load_config, resolve_path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"

APP_NAME = "Low-Light Image Enhancement"
TAGLINE = "Understand dark street scenes: brighten the photo, then label every pixel."

MODELS = {
    "SegFormer-B0 (fast, recommended)": "segformer_b0",
    "SegFormer-B2 (more accurate, slower)": "segformer_b2",
    "Mask2Former Swin-Tiny (strongest at night, slowest)": "mask2former_swin_t",
    "Test model (no download, not a real model)": "dummy",
}

# On the public website the test model is not offered (it is only for tests and for laptops
# without PyTorch). Set LOWLIGHT_HOSTED=1 there (Streamlit Cloud: App settings -> Secrets).
HOSTED = os.environ.get("LOWLIGHT_HOSTED") == "1"
if HOSTED:
    MODELS = {k: v for k, v in MODELS.items() if v != "dummy"}

METHOD_INFO = {
    "none": "No change: the photo goes to the model as it is.",
    "gamma": "Gamma correction: lifts dark tones more than bright ones.",
    "he": "Histogram equalisation: spreads brightness over the full range (strong).",
    "clahe": "CLAHE: local contrast boost in small tiles, with a limit against noise.",
    "gamma_clahe": "Gamma, then CLAHE: brighten first, then boost local contrast.",
    "adaptive_gamma": "Adaptive gamma: picks the gamma from how dark this photo is.",
    "agcwd": "AGCWD: adaptive gamma with a weighted brightness distribution.",
}
METHODS = list(METHOD_INFO)

# Used only if the parameter sweep (E3) results are missing.
FALLBACK_PARAMS: dict[str, dict[str, Any]] = {
    "none": {},
    "gamma": {"gamma": 0.8},
    "he": {},
    "clahe": {"clip_limit": 1.0, "tile_grid": 4},
    "gamma_clahe": {"gamma": 0.7, "clip_limit": 1.0, "tile_grid": 4},
    "adaptive_gamma": {"target_mean": 0.35},
    "adaptive_gamma_clahe": {"target_mean": 0.35, "clip_limit": 1.0, "tile_grid": 4},
    "agcwd": {"alpha": 0.25},
}


@st.cache_data
def tuned_params() -> dict[str, dict[str, Any]]:
    """Best parameters found on the night TRAIN split (E3), or the fallback values."""
    path = RESULTS / "e3_param_sweep" / "best_params.json"
    params = dict(FALLBACK_PARAMS)
    if path.is_file():
        params.update(json.loads(path.read_text(encoding="utf-8")).get("params", {}))
    return {m: dict(p) for m, p in params.items()}


# max_entries=1: only one model stays in memory. Switching model unloads the previous one first,
# so even the free server (1-2.7 GB) can run Mask2Former, the largest of the three.
@st.cache_resource(max_entries=1, show_spinner="Loading the segmentation model...")
def get_model(key: str):
    import gc

    from lowlight.models import load_segmenter, segmenter_from_config

    load_segmenter.cache_clear()  # drop the model held by the package's own cache as well
    gc.collect()

    cfg = load_config(None, {"device": "auto"})
    return segmenter_from_config(cfg, key)


@st.cache_resource
def get_selector():
    from lowlight.selector import Selector, default_selector_path

    return Selector.load(default_selector_path(load_config()))


def trained_selector_available() -> bool:
    weights = resolve_path(load_config()["paths"]["weights_root"])
    return (weights / "selector.joblib").is_file()


@st.cache_resource
def model_lock() -> threading.Lock:
    """One lock shared by every visitor of this server."""
    return threading.Lock()


class OnePhotoAtATime:
    """Wraps a model so that only one photo is segmented at any moment, for all visitors together.

    Without it, several visitors at once would each need the model's working memory at the same
    time, which can run the small free server out of memory. Others simply wait a few seconds.
    """

    def __init__(self, model):
        self.model = model

    def predict(self, img):
        with model_lock():
            return self.model.predict(img)

    def __getattr__(self, name):  # everything else (name, settings) comes from the real model
        return getattr(self.model, name)


def load_model_or_stop(key: str):
    """Load a model, or show a clear message and stop the page."""
    try:
        return OnePhotoAtATime(get_model(key))
    except ImportError:
        st.error(
            "This model needs PyTorch and transformers, which are not installed here. "
            "Choose the test model, or install them (see README, section Demo)."
        )
    except Exception as e:  # e.g. no internet for the first download
        st.error(f"The model could not be loaded: {e}")
    st.stop()


def samples_dir() -> Path:
    """Folder with sample photos (read each time, so the setting can change while running)."""
    return Path(os.environ.get("LOWLIGHT_SAMPLES", REPO / "app" / "samples"))


def sample_files() -> list[Path]:
    folder = samples_dir()
    if not folder.is_dir():
        return []
    return sorted(
        p
        for p in folder.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg") and not p.stem.endswith("_gt")
    )


CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.hero {padding: 2.2rem 2rem; border-radius: 18px;
       background: linear-gradient(135deg, #0b1026 0%, #1b2450 55%, #3a2f6b 100%);
       color: #f5f6fb; margin-bottom: 1.4rem;}
.hero h1 {color: #ffffff; font-size: 2.3rem; margin: 0 0 .4rem 0;}
.hero p {color: #c9cdea; font-size: 1.1rem; margin: 0;}
.card {border: 1px solid rgba(128,128,160,.25); border-radius: 14px; padding: 1.1rem 1.2rem;
       height: 100%; background: rgba(128,128,160,.06);}
.card h4 {margin: 0 0 .35rem 0;}
.card p {margin: 0; opacity: .85; font-size: .95rem;}
.step {font-weight: 700; color: #f2b53a; font-size: .85rem; letter-spacing: .06em;}
.chip {display: inline-block; padding: .15rem .6rem; margin: 0 .3rem .3rem 0; border-radius: 999px;
       font-size: .85rem; color: #fff;}
.footer {opacity: .6; font-size: .85rem; margin-top: 2.5rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True
    )


def card(title: str, text: str, step: str | None = None) -> None:
    top = f'<div class="step">{step}</div>' if step else ""
    st.markdown(
        f'<div class="card">{top}<h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True
    )


def chips(rows: list[dict[str, Any]], limit: int = 8) -> None:
    """Coloured class chips, e.g. 'road 41%'."""
    html = ""
    for r in rows[:limit]:
        red, green, blue = (int(r["color"][i : i + 2], 16) for i in (1, 3, 5))
        text = "#111" if 0.299 * red + 0.587 * green + 0.114 * blue > 150 else "#fff"  # readable
        html += (
            f'<span class="chip" style="background:{r["color"]};color:{text}">'
            f"{r['class']} {100 * r['share']:.0f}%</span>"
        )
    st.markdown(html, unsafe_allow_html=True)


def footer() -> None:
    st.markdown(
        '<div class="footer">Final-year project, GLA University. The segmentation models and '
        "datasets are licensed for non-commercial research and teaching only. Photos are processed "
        "in memory and are not stored.</div>",
        unsafe_allow_html=True,
    )
