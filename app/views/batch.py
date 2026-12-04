"""Batch: process many photos, see every result on the page, download a report and all outputs."""

import csv
import io
import time
import zipfile

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import ui

from lowlight import demo, product
from lowlight.enhance import enhance
from lowlight.viz import colorize, overlay

MAX_FILES = 50  # keeps one run short on a free CPU
# Mask2Former takes about 10-20 s per photo on a free CPU, so its batches are kept small.
MAX_FILES_BY_MODEL = {"mask2former_swin_t": 10}
THUMB_SIDE = 640  # pictures shown on the page are shrunk to keep the server's memory small

st.title("Batch processing")
st.caption(
    f"Upload up to {MAX_FILES} street photos. Each one is enhanced, segmented and summarised. "
    "All results appear below; the report (CSV) and all output images (ZIP) can be downloaded."
)

files = st.file_uploader(
    "Street photos (JPG, PNG or WebP)",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)
c1, c2 = st.columns(2)
with c1:
    model_name = st.selectbox("Segmentation model", list(ui.MODELS))
with c2:
    choice = st.selectbox(
        "Enhancement",
        ["automatic (per photo)"] + ui.METHODS,
        help="Automatic lets the selector pick a method for each photo separately.",
    )


def png(img: np.ndarray) -> bytes:
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    return cv2.imencode(".png", bgr)[1].tobytes()


def jpg(img: np.ndarray, quality: int = 92) -> bytes:
    """JPEG bytes: about 5x smaller than PNG, so 50 photos fit in the server's memory."""
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def thumb(img: np.ndarray) -> bytes:
    """Small JPEG for the page."""
    return jpg(demo.downscale(img, THUMB_SIDE), 85)


def process(files, model_key: str, choice: str) -> dict:
    """Run every photo once; return everything the page shows (kept in the session)."""
    model = ui.load_model_or_stop(model_key)
    tuned = ui.tuned_params()
    selector = ui.get_selector() if choice.startswith("automatic") else None
    rows, gallery, skipped = [], [], []
    buf = io.BytesIO()
    bar = st.progress(0.0, text="Starting...")
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, f in enumerate(files):
            bar.progress(i / len(files), text=f"Processing {f.name} ({i + 1} of {len(files)})")
            try:
                img = demo.downscale(demo.decode_image(f.getvalue()))
            except demo.DemoInputError as e:
                skipped.append(f"{f.name}: {e}")
                continue
            t0 = time.perf_counter()
            if selector is not None:
                method, params, _, _ = selector.choose(img)
                params = params or tuned.get(method, {})
            else:
                method, params = choice, tuned.get(choice, {})
            enhanced = enhance(img, method, **params)
            mask = model.predict(enhanced)
            ms = 1000 * (time.perf_counter() - t0)
            rows.append(product.batch_row(f.name, img, enhanced, mask, method, params, ms))
            over = overlay(enhanced, mask)
            gallery.append(
                {
                    "name": f.name,
                    "original": thumb(img),
                    "enhanced": thumb(enhanced),
                    "overlay": thumb(over),
                    "coverage": product.class_coverage(mask),
                }
            )
            stem = f"{i + 1:02d}_" + f.name.rsplit(".", 1)[0].replace("/", "_")  # unique folder
            z.writestr(f"{stem}/enhanced.jpg", jpg(enhanced))
            z.writestr(f"{stem}/overlay.jpg", jpg(over))
            # Masks stay PNG: they must keep exact label values, which JPEG would blur.
            z.writestr(f"{stem}/mask_colour.png", png(colorize(mask)))
            z.writestr(f"{stem}/mask_trainids.png", png(mask))
        table = io.StringIO()
        if rows:
            writer = csv.DictWriter(table, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            z.writestr("report.csv", table.getvalue())
    bar.empty()
    return {
        "rows": rows,
        "gallery": gallery,
        "skipped": skipped,
        "zip": buf.getvalue(),
        "csv": table.getvalue(),
        "model": model_name,
        "choice": choice,
    }


if files:
    limit = MAX_FILES_BY_MODEL.get(ui.MODELS[model_name], MAX_FILES)
    if len(files) > limit:
        st.warning(
            f"Only the first {limit} photos are processed with this model "
            f"(SegFormer-B0 takes up to {MAX_FILES} at once)."
        )
        files = files[:limit]
    if st.button(f"Process {len(files)} photo(s)", type="primary"):
        st.session_state.pop("batch", None)  # free the previous results first
        st.session_state["batch"] = process(files, ui.MODELS[model_name], choice)

result = st.session_state.get("batch")
if not result:
    st.info("Add some photos and press Process to start.")
    ui.footer()
    st.stop()

rows = result["rows"]
for s in result["skipped"]:
    st.warning(f"Skipped {s}")
if not rows:
    st.stop()

df = pd.DataFrame(rows)
st.markdown(
    f"### Results: {len(rows)} photo(s), {result['model']}, enhancement: {result['choice']}"
)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Photos processed", len(rows))
m2.metric("Average time per photo", f"{df['time (ms)'].mean():.0f} ms")
m3.metric(
    "Average lightness",
    f"{df['lightness after'].mean():.2f}",
    f"{df['lightness after'].mean() - df['lightness before'].mean():+.2f} vs "
    f"{df['lightness before'].mean():.2f} before",
)
m4.metric("Photos with road users", int((df["road users seen"] != "none").sum()))

tab_gallery, tab_charts, tab_table = st.tabs(["Every photo", "Charts", "Table"])

with tab_gallery:
    st.caption(
        "Your photo, the enhanced version, and the labels over it. Open each photo for details."
    )
    for i, (g, r) in enumerate(zip(result["gallery"], rows, strict=True)):
        with st.expander(
            f"{i + 1}. {g['name']}: {r['method']}, road users: {r['road users seen']}",
            expanded=i < 3,
        ):
            a, b, c = st.columns(3)
            a.image(g["original"], caption="Your photo", width="stretch")
            b.image(g["enhanced"], caption=f"Enhanced ({r['method']})", width="stretch")
            c.image(g["overlay"], caption="Labels over the photo", width="stretch")
            ui.chips(g["coverage"])
            st.caption(
                f"Lightness {r['lightness before']} -> {r['lightness after']} Â· "
                f"time {r['time (ms)']:.0f} ms"
            )

with tab_charts:
    group_cols = [c for c in df.columns if c.endswith("(%)")]
    st.markdown("#### What the scenes contain (average over all photos)")
    comp = pd.DataFrame(
        {
            "part of the scene": [c.replace(" (%)", "") for c in group_cols],
            "share (%)": [round(df[c].mean(), 1) for c in group_cols],
        }
    )
    st.altair_chart(
        alt.Chart(comp)
        .mark_bar(color="#6c7bd9")
        .encode(
            y=alt.Y("part of the scene:N", sort="-x", title=None),
            x="share (%):Q",
            tooltip=["part of the scene", "share (%)"],
        )
        .properties(height=280),
        width="stretch",
    )
    st.markdown("#### Lightness before and after, per photo")
    light = df.melt(
        id_vars="file",
        value_vars=["lightness before", "lightness after"],
        var_name="when",
        value_name="lightness",
    )
    st.altair_chart(
        alt.Chart(light)
        .mark_bar()
        .encode(
            x=alt.X("file:N", sort=None, title=None),
            xOffset="when:N",
            y=alt.Y("lightness:Q", title="mean lightness (0 = black, 1 = white)"),
            color=alt.Color(
                "when:N",
                scale=alt.Scale(
                    domain=["lightness before", "lightness after"], range=["#8a8fb5", "#f2b53a"]
                ),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["file", "when", "lightness"],
        )
        .properties(height=300),
        width="stretch",
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Methods used")
        counts = df["method"].value_counts().rename_axis("method").reset_index(name="photos")
        st.altair_chart(
            alt.Chart(counts)
            .mark_arc(innerRadius=50)
            .encode(
                theta="photos:Q",
                color=alt.Color("method:N", legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["method", "photos"],
            )
            .properties(height=280),
            width="stretch",
        )
    with c2:
        st.markdown("#### Time per photo")
        st.altair_chart(
            alt.Chart(df)
            .mark_bar(color="#6c7bd9")
            .encode(
                x=alt.X("file:N", sort=None, title=None),
                y=alt.Y("time (ms):Q", title="milliseconds"),
                tooltip=["file", "time (ms)"],
            )
            .properties(height=280),
            width="stretch",
        )

with tab_table:
    st.dataframe(df, width="stretch", hide_index=True)

d1, d2 = st.columns(2)
d1.download_button(
    "Download report (CSV)", result["csv"], "batch_report.csv", "text/csv", on_click="ignore"
)
d2.download_button(
    "Download everything (ZIP)",
    result["zip"],
    "batch_outputs.zip",
    "application/zip",
    type="primary",
    on_click="ignore",
)
ui.footer()
