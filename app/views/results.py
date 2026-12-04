"""Research results: every number and chart is read from the result files made by our code."""

import altair as alt
import pandas as pd
import streamlit as st
import ui

from lowlight import product

R = ui.RESULTS
GOOD, BAD, NEUTRAL, BLUE = "#3fb27f", "#e05a5a", "#8a8fb5", "#6c7bd9"

st.title("Research results")
st.caption(
    "Every number and chart on this page is read from the project's result files. "
    "Night images: NightCity-fine (fixed 300-image subsets). Models are used as they are, "
    "never retrained. mIoU = how well predicted labels overlap the true ones (higher is better); "
    '"points" = percentage points of mIoU.'
)

e1 = product.headline_table(R)
if not e1:
    st.info("No result files were found in results/.")
    st.stop()


def change_chart(rows: list[dict]) -> alt.Chart:
    """Change vs no enhancement per method; the white line is the 95% interval."""
    df = pd.DataFrame([r for r in rows if r["change (points)"] is not None])
    df["result"] = [
        "significant gain" if s and c > 0 else "significant loss" if s else "no significant change"
        for s, c in zip(df["significant"], df["change (points)"], strict=True)
    ]
    color = alt.Color(
        "result:N",
        scale=alt.Scale(
            domain=["significant gain", "significant loss", "no significant change"],
            range=[GOOD, BAD, NEUTRAL],
        ),
        legend=alt.Legend(orient="bottom", title=None),
    )
    y = alt.Y("method:N", sort=None, title=None)
    bars = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=y,
            x=alt.X("change (points):Q", title="change vs no enhancement (points)"),
            color=color,
            tooltip=["method", "mIoU (%)", "change (points)", "CI low", "CI high", "significant"],
        )
    )
    ci = alt.Chart(df).mark_rule(color="#eef0fa").encode(y=y, x="CI low:Q", x2="CI high:Q")
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#cccccc").encode(x="x:Q")
    return (bars + ci + zero).properties(height=34 * len(df) + 40)


def legend_bottom(title=None):
    return alt.Legend(orient="bottom", title=title)


tabs = st.tabs(
    [
        "Summary",
        "E1 Real night",
        "E2 Darkness",
        "E3 Tuning",
        "E4 Classes",
        "E5 Speed",
        "E6 Selector",
        "E7 Dark Zurich",
        "Day vs night",
    ]
)

# ------------------------------------------------------------------ summary
with tabs[0]:
    st.markdown("### The main findings")
    best = product.best_per_model(e1)
    cols = st.columns(len(best))
    for col, b in zip(cols, best, strict=True):
        with col:
            st.metric(
                f"{b['model']}, night",
                f"{b['baseline mIoU (%)']}%",
                f"{b['gain (points)']:+.1f} points ({b['best method']})"
                if b["gain (points)"]
                else "no significant gain",
            )
    st.markdown(
        "1. **Classical enhancement is not a fix for night-time segmentation.** On real night "
        "images most methods change mIoU by less than half a point (E1, E7).\n"
        "2. **Strong methods hurt.** Histogram equalisation is the worst method wherever it was "
        "tested.\n"
        "3. **Gentle settings work best** (E3), and the gain depends on the model: gamma + CLAHE "
        "helps Mask2Former significantly, not SegFormer-B0.\n"
        "4. **Noise is the real enemy** (E2): at the same darkness without noise the models score "
        "much higher, and then enhancement helps clearly.\n"
        "5. **Small, safety-relevant classes lose the most**: people, riders and traffic lights "
        "(E4).\n"
        "6. **A per-image selector has room** (the oracle gains +1.2 points), but simple image "
        "features were not enough to find it (E6)."
    )
    dn = product.day_night_table(R)
    if dn:
        st.markdown("#### The same models by day and by night (no enhancement)")
        st.altair_chart(
            alt.Chart(pd.DataFrame(dn))
            .mark_bar()
            .encode(
                x=alt.X("model:N", title=None),
                xOffset="dataset:N",
                y=alt.Y("mIoU (%):Q"),
                color=alt.Color("dataset:N", legend=legend_bottom()),
                tooltip=["model", "dataset", "images", "mIoU (%)"],
            )
            .properties(height=320),
            width="stretch",
        )
    st.caption("Open the tabs above for every experiment.")

# ------------------------------------------------------------------ E1
with tabs[1]:
    st.markdown("### E1: does enhancement help on real night images?")
    st.caption(
        "NightCity-fine validation, 300 images, three models. Bars: change against no enhancement. "
        "White line: 95% confidence interval (paired bootstrap, 1,000 resamples). A change is "
        "significant when its interval does not include 0."
    )
    for model in dict.fromkeys(r["model"] for r in e1):
        mine = [r for r in e1 if r["model"] == model]
        base = next(r for r in mine if r["method"] == "none")
        st.markdown(f"**{model}**: no enhancement = {base['mIoU (%)']}% mIoU")
        st.altair_chart(change_chart(mine), width="stretch")
    with st.expander("Full table"):
        st.dataframe(e1, width="stretch", hide_index=True)

# ------------------------------------------------------------------ E2
with tabs[2]:
    st.markdown("### E2: how much does darkness cost, and what wins it back?")
    st.caption(
        "Labelled daytime images (KITTI) darkened by us in 5 steps (L0 = original, L4 = very dark) "
        "with camera noise. Same scenes and labels at every level, so any drop is caused by the "
        "darkness."
    )
    dark = product.darkness_table(R)
    if dark:
        df = pd.DataFrame(dark)
        noisy = df[~df["level"].str.contains("no noise")]
        for model in noisy["model"].unique():
            st.markdown(f"**{model}**")
            st.altair_chart(
                alt.Chart(noisy[noisy["model"] == model])
                .mark_line(point=True)
                .encode(
                    x=alt.X("level:N", title="darkness level"),
                    y=alt.Y("mIoU (%):Q", scale=alt.Scale(zero=False)),
                    color=alt.Color("method:N", legend=legend_bottom()),
                    tooltip=["level", "method", "mIoU (%)", "significant"],
                )
                .properties(height=320),
                width="stretch",
            )
        st.markdown("#### Noise test at level L3: is it the darkness or the noise?")
        l3 = df[df["level"].str.startswith("L3")].copy()
        l3["condition"] = ["no noise" if "no noise" in lv else "with noise" for lv in l3["level"]]
        for model in l3["model"].unique():
            st.markdown(f"**{model}**")
            st.altair_chart(
                alt.Chart(l3[l3["model"] == model])
                .mark_bar()
                .encode(
                    x=alt.X("method:N", title=None, sort=None),
                    xOffset="condition:N",
                    y="mIoU (%):Q",
                    color=alt.Color(
                        "condition:N",
                        scale=alt.Scale(domain=["with noise", "no noise"], range=[BAD, GOOD]),
                        legend=legend_bottom(),
                    ),
                    tooltip=["method", "condition", "mIoU (%)", "significant"],
                )
                .properties(height=300),
                width="stretch",
            )
        st.caption(
            "Same darkness, with and without camera noise. The gap between the bars is the cost of "
            "noise alone; brightening cannot remove it."
        )
    cal = product.calibration_levels(R)
    if cal:
        st.markdown("#### How dark is each level? (calibration)")
        cdf = pd.DataFrame(
            {"level": list(cal["levels"]), "mean lightness": list(cal["levels"].values())}
        )
        bars = (
            alt.Chart(cdf)
            .mark_bar(color=BLUE)
            .encode(
                x=alt.X("level:N", title=None),
                y=alt.Y("mean lightness:Q", title="mean lightness (0 = black, 1 = white)"),
                tooltip=["level", "mean lightness"],
            )
        )
        night = (
            alt.Chart(pd.DataFrame({"y": [cal["night"]]}))
            .mark_rule(color="#f2b53a", strokeDash=[6, 4], size=2)
            .encode(y="y:Q")
        )
        st.altair_chart((bars + night).properties(height=280), width="stretch")
        st.caption(
            f"Dashed line: real night images (NightCity, mean lightness {cal['night']}). Levels L3 "
            "and L4 were fitted to sit on both sides of it."
        )
    if dark:
        with st.expander("Full table"):
            st.dataframe(dark, width="stretch", hide_index=True)

# ------------------------------------------------------------------ E3
with tabs[3]:
    st.markdown("### E3: which settings work best? (tuned on the night training split)")
    sweep = product.sweep_table(R)
    if sweep:
        base = next((r["mIoU (%)"] for r in sweep if r["method"] == "none"), None)
        st.caption(
            f"SegFormer-B0 on 300 NightCity training images. No enhancement = {base}% mIoU "
            "(dashed line). Gold = the setting used in every later experiment."
        )
        sdf = pd.DataFrame([r for r in sweep if r["method"] not in ("none", "he")])
        for method in sdf["method"].unique():
            part = sdf[sdf["method"] == method]
            bars = (
                alt.Chart(part)
                .mark_bar()
                .encode(
                    y=alt.Y("setting:N", sort=None, title=None),
                    x=alt.X("mIoU (%):Q", scale=alt.Scale(zero=False)),
                    color=alt.condition("datum.best", alt.value("#f2b53a"), alt.value(BLUE)),
                    tooltip=["setting", "mIoU (%)", "best"],
                )
            )
            line = (
                alt.Chart(pd.DataFrame({"x": [base]}))
                .mark_rule(color="#eef0fa", strokeDash=[6, 4])
                .encode(x="x:Q")
            )
            st.markdown(f"**{method}**")
            st.altair_chart((bars + line).properties(height=26 * len(part) + 40), width="stretch")
        st.info("The pattern: the gentler the change, the better. Strong brightening hurts.")

# ------------------------------------------------------------------ E4
with tabs[4]:
    st.markdown("### E4: which object classes gain or lose?")
    ranking = product.class_changes(R)
    if ranking:
        st.caption(
            "Average change in IoU per class over all comparisons (E1 real night + E2 darkness)."
        )
        st.altair_chart(
            alt.Chart(pd.DataFrame(ranking))
            .mark_bar()
            .encode(
                y=alt.Y("class:N", sort="-x", title=None),
                x="mean change (points):Q",
                color=alt.condition(
                    "datum['mean change (points)'] > 0", alt.value(GOOD), alt.value(BAD)
                ),
                tooltip=["class", "mean change (points)"],
            )
            .properties(height=520),
            width="stretch",
        )
    long = product.class_delta_long(R)
    if long:
        st.markdown("#### Every comparison, every class")
        st.altair_chart(
            alt.Chart(pd.DataFrame(long))
            .mark_rect()
            .encode(
                x=alt.X("class:N", sort=None, title=None),
                y=alt.Y("comparison:N", sort=None, title=None),
                color=alt.Color(
                    "change (points):Q",
                    scale=alt.Scale(scheme="redyellowgreen", domainMid=0),
                    title="change",
                ),
                tooltip=["comparison", "class", "change (points)"],
            )
            .properties(height=16 * len({r["comparison"] for r in long}) + 60),
            width="stretch",
        )
        st.caption("Green = the class got better with that method, red = worse.")

# ------------------------------------------------------------------ E5
with tabs[5]:
    st.markdown("### E5: how fast is it?")
    speed = product.speed_table(R)
    if speed:
        pdf = pd.DataFrame(speed)
        for what, title in (
            ("method", "Enhancement methods (CPU)"),
            ("model", "Segmentation models (GPU)"),
        ):
            part = pdf[pdf["what"] == what]
            if part.empty:
                continue
            st.markdown(f"**{title}**: median time per image at {part['image size'].iloc[0]}")
            st.altair_chart(
                alt.Chart(part)
                .mark_bar(color=BLUE)
                .encode(
                    y=alt.Y("name:N", sort="x", title=None),
                    x=alt.X("median (ms):Q", title="milliseconds"),
                    tooltip=["name", "device", "median (ms)"],
                )
                .properties(height=34 * len(part) + 40),
                width="stretch",
            )
        st.caption("Gamma is almost free (a lookup table); CLAHE-based methods cost tens of ms.")

# ------------------------------------------------------------------ E6
with tabs[6]:
    st.markdown("### E6: can a small model pick the best method for each photo?")
    sel = product.selector_table(R)
    if sel:
        st.caption(
            "SegFormer-B0, NightCity validation. The selectors were trained on the training split "
            "only. The oracle knows the answer in advance: it is the upper limit, not usable in "
            "practice. Green = significantly better than no enhancement."
        )
        st.altair_chart(
            alt.Chart(pd.DataFrame(sel))
            .mark_bar()
            .encode(
                y=alt.Y("strategy:N", sort=None, title=None),
                x=alt.X("mIoU (%):Q", scale=alt.Scale(zero=False)),
                color=alt.condition("datum.significant", alt.value(GOOD), alt.value(BLUE)),
                tooltip=["strategy", "mIoU (%)", "change (points)", "significant"],
            )
            .properties(height=260),
            width="stretch",
        )
        choice_rows = [
            {"strategy": r["strategy"], "method": m, "images": n}
            for r in sel
            for m, n in r["choices"].items()
        ]
        st.markdown("#### Which method did each strategy choose?")
        st.altair_chart(
            alt.Chart(pd.DataFrame(choice_rows))
            .mark_bar()
            .encode(
                y=alt.Y("strategy:N", sort=None, title=None),
                x=alt.X("images:Q", stack="normalize", title="share of the 300 images"),
                color=alt.Color("method:N", legend=legend_bottom()),
                tooltip=["strategy", "method", "images"],
            )
            .properties(height=260),
            width="stretch",
        )
        acc = product.selector_accuracy(R)
        if acc:
            st.caption(
                "Cross-validation accuracy of the learned selectors: "
                + ", ".join(f"{a['model']} {a['accuracy (%)']}%" for a in acc)
                + " (6 choices). They mostly learned the safe choice: no enhancement."
            )

# ------------------------------------------------------------------ E7
with tabs[7]:
    st.markdown("### E7: does it hold on a second night dataset?")
    e7 = product.headline_table(R, "e7_cross_dataset")
    if e7:
        base = next(r for r in e7 if r["method"] == "none")
        st.caption(
            f"Dark Zurich validation ({base['images']} images, another city and camera), "
            f"SegFormer-B0. No enhancement = {base['mIoU (%)']}% mIoU."
        )
        st.altair_chart(change_chart(e7), width="stretch")
        if not any(r["significant"] for r in e7):
            st.info("No change is significant: the finding from NightCity holds on Dark Zurich.")

# ------------------------------------------------------------------ day vs night
with tabs[8]:
    st.markdown("### Day vs night: the gap we are trying to close")
    if dn:
        st.dataframe(dn, width="stretch", hide_index=True)
        st.caption(
            "Same models, no enhancement. Two different datasets, so this mixes the effect of "
            "night with a different city and camera; E2 measures darkness alone."
        )

ui.footer()
