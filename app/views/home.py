"""Home page: what the tool does, how to use it, and what our experiments found."""

import streamlit as st
import ui

from lowlight import product

ui.hero(ui.APP_NAME, ui.TAGLINE)

c1, c2 = st.columns([1, 1])
with c1:
    st.page_link("views/analyse.py", label="Analyse a photo", icon=":material/arrow_forward:")
with c2:
    st.page_link("views/batch.py", label="Process many photos", icon=":material/photo_library:")

st.markdown("### How it works")
s1, s2, s3 = st.columns(3)
with s1:
    ui.card(
        "Upload a night photo",
        "Any dark street or road photo (JPG, PNG or WebP), from a dash cam, CCTV or a phone.",
        "STEP 1",
    )
with s2:
    ui.card(
        "Brighten it, the light way",
        "A classical method (gamma, CLAHE, ...) chosen automatically for this photo. "
        "It takes a few milliseconds and needs no extra AI model.",
        "STEP 2",
    )
with s3:
    ui.card(
        "Label every pixel",
        "A pretrained street-scene model marks road, sidewalk, cars, people, signs, "
        "buildings and sky, and the app reports how much of the scene each one covers.",
        "STEP 3",
    )

st.markdown("### Who it is for")
w1, w2, w3 = st.columns(3)
with w1:
    ui.card("Road safety and smart-city teams", "Check what night cameras can still see.")
with w2:
    ui.card("Driver-assistance developers", "Test how much a cheap pre-processing step helps.")
with w3:
    ui.card("Students and researchers", "Compare enhancement methods on your own photos.")

rows = product.headline_table(ui.RESULTS)
if rows:
    st.markdown("### What our experiments found (real night images)")
    best = product.best_per_model(rows)
    cols = st.columns(len(best))
    for col, b in zip(cols, best, strict=True):
        with col:
            delta = f"{b['gain (points)']:+.1f} points" if b["gain (points)"] else None
            st.metric(
                b["model"],
                f"{b['baseline mIoU (%)']}% mIoU",
                delta,
                help=f"Best significant method: {b['best method']}",
            )
            st.caption(f"Best enhancement: **{b['best method']}**")
    st.caption(
        "mIoU = how well the predicted labels overlap the true ones (higher is better). "
        "Gains count only when they are statistically significant. Details on the Research "
        "results page."
    )

ui.footer()
