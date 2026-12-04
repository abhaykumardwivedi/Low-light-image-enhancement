"""Analyse one photo: automatic mode (the selector picks a method) or compare several methods."""

import hashlib

import research
import streamlit as st
import ui

from lowlight import demo, product
from lowlight.darken import darken
from lowlight.datasets import read_image
from lowlight.viz import colorize, legend, overlay

st.title("Analyse a photo")
st.caption(demo.STREET_NOTE)

# ------------------------------------------------------------------ inputs
left, right = st.columns([3, 2], gap="large")
with left:
    upload = st.file_uploader(
        "Upload a street photo (JPG, PNG or WebP)", type=["jpg", "jpeg", "png", "webp"]
    )
    samples = ui.sample_files()
    sample_choice = "(none)"
    if samples:
        sample_choice = st.selectbox(
            "...or pick a sample photo", ["(none)"] + [p.name for p in samples]
        )
with right:
    model_name = st.selectbox("Segmentation model", list(ui.MODELS))
    mode = st.radio(
        "Mode",
        ["Automatic (recommended)", "Compare methods"],
        help="Automatic: the app picks the enhancement for this photo. Compare: run several "
        "methods side by side.",
    )

tuned = ui.tuned_params()
with st.expander("Advanced settings"):
    a1, a2 = st.columns(2)
    with a1:
        chosen = st.multiselect(
            "Methods to compare (Compare mode)",
            ui.METHODS,
            default=["none", "gamma", "clahe"],
            format_func=lambda m: m,
        )
        for m in chosen:
            st.caption(f"**{m}**: {ui.METHOD_INFO[m]}")
    with a2:
        gamma_v = st.slider(
            "gamma (smaller = brighter)", 0.2, 1.0, float(tuned["gamma"]["gamma"]), 0.05
        )
        clip_v = st.slider("CLAHE clip limit", 1.0, 5.0, float(tuned["clahe"]["clip_limit"]), 0.5)
        tile_v = st.select_slider(
            "CLAHE tile grid", options=[4, 8, 16], value=int(tuned["clahe"]["tile_grid"])
        )
        target_v = st.slider(
            "adaptive gamma: target lightness",
            0.3,
            0.6,
            float(tuned["adaptive_gamma"].get("target_mean", 0.35)),
            0.05,
        )
    st.caption("Defaults are the settings that worked best on the night training images.")
    d1, d2 = st.columns(2)
    with d1:
        dark_on = st.toggle("Darken the photo first (to test a daytime photo)", value=False)
        level = st.select_slider("Darkness level", options=["L1", "L2", "L3", "L4"], value="L3")
    with d2:
        gt_upload = st.file_uploader(
            "Optional: ground-truth mask (*_labelTrainIds.png) to measure accuracy", type=["png"]
        )

# ------------------------------------------------------------------ read the photo
try:
    gt_bytes = gt_upload.getvalue() if gt_upload is not None else None
    if upload is not None:
        original, name = demo.decode_image(upload.getvalue()), upload.name
    elif sample_choice != "(none)":
        path = ui.samples_dir() / sample_choice
        original, name = read_image(path), path.name
        gt_path = path.with_name(path.stem + "_gt.png")
        if gt_bytes is None and gt_path.is_file():
            gt_bytes = gt_path.read_bytes()
    else:
        st.info("Upload a photo to start.")
        ui.footer()
        st.stop()
    work = demo.downscale(original)
    gt = demo.decode_mask(gt_bytes, original.shape[:2], work.shape[:2]) if gt_bytes else None
except demo.DemoInputError as e:
    st.error(str(e))
    st.stop()
if dark_on:
    work = darken(work, level, seed=42, image_id="demo")

params = {
    **tuned,
    "gamma": {"gamma": gamma_v},
    "clahe": {"clip_limit": clip_v, "tile_grid": tile_v},
    "adaptive_gamma": {**tuned["adaptive_gamma"], "target_mean": target_v},
}

auto = mode.startswith("Automatic")
auto_info = None
if auto:
    selector = ui.get_selector()
    method, sel_params, reason, feats = selector.choose(work)
    sel_params = sel_params or params.get(method, {})
    auto_info = (method, sel_params, reason, feats, selector.kind)
    runs = [("none", {})] + ([(method, sel_params)] if method != "none" else [])
else:
    runs = [(m, params[m]) for m in chosen]
    if not runs:
        st.warning("Choose at least one method under Advanced settings.")
        st.stop()

# ------------------------------------------------------------------ run only on the button
# The model runs only when "Analyse photo" is pressed, so a misclick on a setting never starts
# a slow run. The last result is kept in the session; the fingerprint below tells whether the
# photo or the settings changed since then.
fingerprint = hashlib.sha1(
    work.tobytes() + repr((model_name, mode, runs, gt is not None)).encode()
).hexdigest()
if st.button("Analyse photo", type="primary", icon=":material/play_arrow:", key="analyse_go"):
    st.session_state.pop("analysis", None)  # free the previous result first
    model = ui.load_model_or_stop(ui.MODELS[model_name])
    with st.spinner("Enhancing and segmenting..."):
        results = demo.run_methods(work, runs, model, gt)
    st.session_state["analysis"] = {
        "fingerprint": fingerprint,
        "work": work,
        "results": results,
        "gt": gt,
        "auto_info": auto_info,
        "name": name,
        "model_name": model_name,
        "mode": mode,
        "dark_on": dark_on,
    }

saved = st.session_state.get("analysis")
if saved is None:
    st.info("Choose the model and mode, then press **Analyse photo**.")
    ui.footer()
    st.stop()
if saved["fingerprint"] != fingerprint:
    st.warning(
        "The photo or a setting has changed. The result below is for "
        f"**{saved['name']}** with **{saved['model_name']}**; press **Analyse photo** to update it."
    )
# Everything below shows the saved result, not the current widget values.
work, results, gt, auto_info = saved["work"], saved["results"], saved["gt"], saved["auto_info"]
name, model_name, mode, dark_on = (
    saved["name"],
    saved["model_name"],
    saved["mode"],
    saved["dark_on"],
)
auto = mode.startswith("Automatic")


def show_experiments(methods: list[str]) -> None:
    """The "Our experiments" tab: this photo's method(s) in our tests, then every experiment."""
    if not research.available():
        st.info("No result files were found in results/.")
        return
    research.method_in_context(ui.MODELS[model_name], methods)
    st.divider()
    st.markdown("### All experiments")
    st.caption(research.INTRO)
    research.show_all()


# ------------------------------------------------------------------ automatic mode
if auto:
    method, sel_params, reason, feats, kind = auto_info
    final = results[-1]
    before = product.mean_lightness(work)
    after = product.mean_lightness(final.image)
    seen = product.present_objects(final.mask)

    st.markdown("### Result")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Enhancement chosen", method)
    m2.metric("Lightness", f"{after:.2f}", f"{after - before:+.2f} vs {before:.2f}")
    m3.metric("Road users seen", len(seen), help=", ".join(seen) or "none")
    m4.metric("Processing time", f"{final.enhance_ms + final.segment_ms:.0f} ms")

    t1, t2, t3, t4, t5, t6 = st.tabs(
        [
            "Before / after",
            "Segmentation",
            "Scene breakdown",
            "Why this method",
            "Details",
            "Our experiments",
        ]
    )
    with t1:
        c1, c2 = st.columns(2)
        c1.image(work, caption="Your photo", width="stretch")
        c2.image(
            final.image, caption=f"Enhanced ({demo.label(method, sel_params)})", width="stretch"
        )
    with t2:
        c1, c2 = st.columns(2)
        c1.image(overlay(final.image, final.mask), caption="Labels over the photo", width="stretch")
        c2.image(colorize(final.mask), caption="Label map", width="stretch")
        st.image(legend(), caption="Class colours", width=700)
    with t3:
        coverage = product.class_coverage(final.mask)
        ui.chips(coverage)
        groups = product.group_coverage(final.mask)
        st.bar_chart({"share of the scene (%)": {g: round(100 * s, 1) for g, s in groups.items()}})
        st.write("Road users found: " + (", ".join(seen) if seen else "none"))
    with t4:
        source = "the rule-based selector" if kind == "rule" else f"the learned selector ({kind})"
        st.write(f"Chosen by {source}: **{demo.label(method, sel_params)}**")
        st.write(reason)
        st.markdown("\n".join(f"- {s}" for s in demo.feature_sentences(feats)))
        if kind == "rule" and not ui.trained_selector_available():
            st.caption("No trained selector file found, so the rule-based selector was used.")
    with t5:
        if gt is not None:
            st.markdown("**Accuracy against the ground truth**")
            st.dataframe(demo.score_table(results), width="stretch")
        st.pyplot(demo.histogram_figure({"input": work, method: final.image}))
        st.dataframe(demo.timing_table(results), width="stretch")
        st.caption(f"Image size used: {work.shape[1]} x {work.shape[0]} pixels.")
    with t6:
        show_experiments([method])

# ------------------------------------------------------------------ compare mode
else:
    st.markdown("### Result")
    t1, t2, t3, t4 = st.tabs(["Side by side", "Lightness histograms", "Timing", "Our experiments"])
    with t1:
        cols = st.columns(len(results))
        for col, r in zip(cols, results, strict=True):
            with col:
                st.markdown(f"**{demo.label(r.method, r.params)}**")
                st.image(r.image, width="stretch")
                st.image(colorize(r.mask), width="stretch")
        st.image(legend(), caption="Class colours", width=700)
        if gt is not None:
            st.markdown("### Accuracy against the ground truth")
            st.dataframe(demo.score_table(results), width="stretch")
    with t2:
        hist = {"input": work, **{r.method: r.image for r in results if r.method != "none"}}
        st.pyplot(demo.histogram_figure(hist))
    with t3:
        st.dataframe(demo.timing_table(results), width="stretch")
    with t4:
        show_experiments([r.method for r in results])

st.download_button(
    "Download all outputs (ZIP)",
    data=demo.results_zip(
        work,
        results,
        {"file": name, "model": ui.MODELS[model_name], "mode": mode, "darkened": dark_on},
    ),
    file_name="low_light_results.zip",
    mime="application/zip",
    type="primary",
    on_click="ignore",  # downloading must not rerun the page (and the model)
)
ui.footer()
