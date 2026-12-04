"""Research results: every number and chart is read from the result files made by our code."""

import research
import streamlit as st
import ui

st.title("Research results")
st.caption(research.INTRO)

if not research.available():
    st.info("No result files were found in results/.")
    st.stop()

research.show_all()
ui.footer()
