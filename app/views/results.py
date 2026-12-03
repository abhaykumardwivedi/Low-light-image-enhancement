"""Research results: every number is read from the CSV files in results/ (made by our code)."""

import streamlit as st
import ui

from lowlight import product

st.title("Research results")
st.caption(
    "Read straight from the result files in the project's results/ folder. Night images: "
    "NightCity-fine validation subset. Models are used as they are, never retrained."
)

rows = product.headline_table(ui.RESULTS)
if not rows:
    st.info("No result files were found in results/.")
    st.stop()

st.markdown("### Does enhancement help on real night images? (E1)")
best = product.best_per_model(rows)
cols = st.columns(len(best))
for col, b in zip(cols, best, strict=True):
    with col:
        st.metric(
            b["model"],
            f"{b['baseline mIoU (%)']}%",
            f"{b['gain (points)']:+.1f} points" if b["gain (points)"] else "no significant gain",
        )
        st.caption(f"Best significant method: **{b['best method']}**")

models = list(dict.fromkeys(r["model"] for r in rows))
pick = st.selectbox("Model", models)
mine = [r for r in rows if r["model"] == pick]
st.bar_chart({"mIoU (%)": {r["method"]: r["mIoU (%)"] for r in mine}}, horizontal=True)
st.dataframe(mine, width="stretch", hide_index=True)
st.caption(
    "change = method minus no enhancement, in percentage points. 95% CI from a paired bootstrap "
    "(1,000 resamples). significant = the Wilcoxon test and the interval agree."
)

dark = product.darkness_table(ui.RESULTS)
if dark:
    st.markdown("### How much does darkness cost, and what wins it back? (E2)")
    st.caption(
        "Labelled daytime images (KITTI) darkened step by step: L0 = original, L4 = very dark, "
        "with camera noise added. The same scenes and labels at every level."
    )
    dark_models = list(dict.fromkeys(r["model"] for r in dark))
    dm = st.selectbox("Model ", dark_models)
    levels = [lv for lv in dict.fromkeys(r["level"] for r in dark) if "no noise" not in lv]
    chart = {
        m: {
            lv: r["mIoU (%)"]
            for r in dark
            if r["model"] == dm and r["method"] == m
            for lv in [r["level"]]
            if lv in levels
        }
        for m in dict.fromkeys(r["method"] for r in dark)
    }
    st.line_chart(chart)
    st.caption("mIoU (%) per darkness level, one line per method.")

classes = product.class_changes(ui.RESULTS)
if classes:
    st.markdown("### Which classes gain or lose? (E4)")
    st.bar_chart({"mean change (points)": {r["class"]: r["mean change (points)"] for r in classes}})

speed = product.speed_table(ui.RESULTS)
if speed:
    st.markdown("### How fast is it? (E5)")
    st.dataframe(speed, width="stretch", hide_index=True)
    st.caption("Enhancement runs on the CPU; the models were timed on a Colab T4 GPU.")

st.markdown("### In short")
st.markdown(
    "- Gentle settings work best; strong histogram equalisation makes results worse.\n"
    "- Gains are small and depend on the model, so test on your own cameras before relying on it.\n"
    "- The enhancement step is cheap: gamma takes a few milliseconds per image (table above)."
)
ui.footer()
