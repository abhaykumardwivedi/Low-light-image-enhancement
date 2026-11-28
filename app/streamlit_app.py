"""Streamlit demo: enhance a night street photo, segment it, and compare methods (PID 9.10).

Run from the repository root:
    streamlit run app/streamlit_app.py

The real models need PyTorch and transformers (see README "Demo"). Without them, choose the
"test model" in the sidebar: it needs no download and shows how the app works.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:  # works even without `pip install -e .`
    sys.path.insert(0, str(REPO / "src"))

from lowlight import demo  # noqa: E402
from lowlight.config import load_config, resolve_path  # noqa: E402
from lowlight.darken import darken  # noqa: E402
from lowlight.datasets import read_image, read_label  # noqa: E402
from lowlight.viz import colorize, legend  # noqa: E402

SAMPLES = Path(os.environ.get("LOWLIGHT_SAMPLES", REPO / "app" / "samples"))
MODELS = {
    "SegFormer-B0 (fast, default)": "segformer_b0",
    "SegFormer-B2 (more accurate, slower)": "segformer_b2",
    "Mask2Former Swin-Tiny (different architecture)": "mask2former_swin_t",
    "Test model (no download, not a real model)": "dummy",
}
METHODS = ["none", "gamma", "he", "clahe", "gamma_clahe", "adaptive_gamma", "agcwd"]

st.set_page_config(page_title="Low-light segmentation demo", layout="wide")


@st.cache_resource(show_spinner="Loading the segmentation model (first time only)...")
def get_model(key: str):
    from lowlight.models import segmenter_from_config

    cfg = load_config(None, {"device": "auto"})
    return segmenter_from_config(cfg, key)


@st.cache_resource
def get_selector():
    from lowlight.selector import Selector, default_selector_path

    return Selector.load(default_selector_path(load_config()))


def sample_files() -> list[Path]:
    if not SAMPLES.is_dir():
        return []
    return sorted(
        p
        for p in SAMPLES.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg") and not p.stem.endswith("_gt")
    )


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Input")
upload = st.sidebar.file_uploader("Upload a street photo (PNG or JPG)", type=["png", "jpg", "jpeg"])
samples = sample_files()
sample_choice = st.sidebar.selectbox(
    "...or pick a sample image",
    ["(none)"] + [p.name for p in samples],
    help="Samples are copied with scripts/copy_samples.py (not stored in Git).",
)
gt_upload = st.sidebar.file_uploader(
    "Optional: ground-truth mask (*_labelTrainIds.png)", type=["png"]
)

st.sidebar.header("Model")
model_name = st.sidebar.selectbox("Segmentation model", list(MODELS))

st.sidebar.header("Enhancement")
auto = st.sidebar.toggle("Auto-select the method for this image", value=False)
chosen = st.sidebar.multiselect("Methods to compare", METHODS, default=["none", "gamma", "clahe"])
gamma_v = st.sidebar.slider("gamma (smaller = brighter)", 0.2, 1.0, 0.5, 0.05)
clip_v = st.sidebar.slider("CLAHE clip limit", 1.0, 5.0, 2.0, 0.5)
tile_v = st.sidebar.select_slider("CLAHE tile grid", options=[4, 8, 16], value=8)
target_v = st.sidebar.slider("adaptive gamma: target lightness", 0.3, 0.6, 0.45, 0.05)

st.sidebar.header("Simulate darkness")
dark_on = st.sidebar.toggle("Darken this image first (for daytime photos)", value=False)
level = st.sidebar.select_slider("Darkness level", options=["L1", "L2", "L3", "L4"], value="L3")

# ------------------------------------------------------------------ main page
st.title("Low-light street segmentation")
st.caption(
    "Enhance a dark street photo with classical methods, then segment it with a pretrained "
    "model that is never retrained."
)
st.info(demo.STREET_NOTE)

# Read the input image.
try:
    gt_bytes = gt_upload.getvalue() if gt_upload is not None else None
    if upload is not None:
        original = demo.decode_image(upload.getvalue())
    elif sample_choice != "(none)":
        path = SAMPLES / sample_choice
        original = read_image(path)
        gt_path = path.with_name(path.stem + "_gt.png")
        if gt_bytes is None and gt_path.is_file():
            gt_bytes = gt_path.read_bytes()
    else:
        st.write("Upload an image or pick a sample in the sidebar to start.")
        st.stop()
    work = demo.downscale(original)
    gt = demo.decode_mask(gt_bytes, original.shape[:2], work.shape[:2]) if gt_bytes else None
except demo.DemoInputError as e:
    st.error(str(e))
    st.stop()
if dark_on:
    work = darken(work, level, seed=42, image_id="demo")

params = {
    "none": {},
    "gamma": {"gamma": gamma_v},
    "he": {},
    "clahe": {"clip_limit": clip_v, "tile_grid": tile_v},
    "gamma_clahe": {"gamma": gamma_v, "clip_limit": clip_v, "tile_grid": tile_v},
    "adaptive_gamma": {"target_mean": target_v},
    "adaptive_gamma_clahe": {"target_mean": target_v, "clip_limit": clip_v, "tile_grid": tile_v},
    "agcwd": {"alpha": 0.5},
}
runs = [(m, params[m]) for m in chosen]
auto_info = None
if auto:
    selector = get_selector()
    method, sel_params, reason, feats = selector.choose(work)
    sel_params = sel_params or params.get(method, {})
    auto_info = (method, sel_params, reason, feats, selector.kind)
    runs = [r for r in runs if r[0] != method] + [(method, sel_params)]
if not runs:
    st.warning("Choose at least one method (or switch on auto-select).")
    st.stop()

try:
    model = get_model(MODELS[model_name])
except ImportError:
    st.error(
        "This model needs PyTorch and transformers, which are not installed here. Install them "
        "(see README, section Demo) or choose the test model in the sidebar."
    )
    st.stop()
except Exception as e:  # e.g. no internet for the first download
    st.error(f"The model could not be loaded: {e}")
    st.stop()

with st.spinner("Enhancing and segmenting..."):
    results = demo.run_methods(work, runs, model, gt)

st.subheader("1. Enhanced images and predicted masks")
cols = st.columns(len(results))
for col, r in zip(cols, results, strict=True):
    with col:
        title = demo.label(r.method, r.params)
        if auto_info and r.method == auto_info[0]:
            title += "  (auto-selected)"
        st.markdown(f"**{title}**")
        st.image(r.image, width="stretch")
        st.image(colorize(r.mask), width="stretch")
st.image(legend(), caption="Class colours", width=700)

if gt is not None:
    st.subheader("2. Accuracy against the ground truth")
    st.dataframe(demo.score_table(results), width="stretch")

st.subheader("3. Lightness histograms")
hist_images = {"input": work, **{r.method: r.image for r in results if r.method != "none"}}
st.pyplot(demo.histogram_figure(hist_images))

st.subheader("4. Timing")
st.dataframe(demo.timing_table(results), width="stretch")
st.caption(f"Image size used: {work.shape[1]} x {work.shape[0]} pixels.")

if auto_info:
    method, sel_params, reason, feats, kind = auto_info
    st.subheader("5. Why this method was chosen")
    source = "the rule-based selector" if kind == "rule" else f"the learned selector ({kind})"
    st.write(f"Chosen by {source}: **{demo.label(method, sel_params)}**")
    st.write(reason)
    st.markdown("\n".join(f"- {s}" for s in demo.feature_sentences(feats)))

st.download_button(
    "Download all outputs (ZIP)",
    data=demo.results_zip(work, results, {"model": MODELS[model_name], "darkened": dark_on}),
    file_name="lowlight_results.zip",
    mime="application/zip",
)

weights = resolve_path(load_config()["paths"]["weights_root"])
if auto and not (weights / "selector.joblib").is_file():
    st.caption("No trained selector found in weights/, so the rule-based selector was used.")
