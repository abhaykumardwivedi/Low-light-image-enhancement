"""Web app: enhance dark street photos and segment them with a pretrained model (PID 9.10).

Run from the repository root:
    streamlit run app/streamlit_app.py

Pages (in app/views/): Home, Analyse a photo, Batch, Results, About.
The real models need PyTorch and transformers (see README "Demo"). Without them, choose the
"test model" on the Analyse page: it needs no download and shows how the app works.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
for folder in (APP.parent / "src", APP):  # works even without `pip install -e .`
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import ui  # noqa: E402

st.set_page_config(page_title=ui.APP_NAME, page_icon="🌃", layout="wide")
ui.inject_css()

page = st.navigation(
    [
        st.Page(APP / "views" / "home.py", title="Home", icon=":material/home:", default=True),
        st.Page(
            APP / "views" / "analyse.py", title="Analyse a photo", icon=":material/image_search:"
        ),
        st.Page(APP / "views" / "batch.py", title="Batch", icon=":material/photo_library:"),
        st.Page(APP / "views" / "results.py", title="Research results", icon=":material/insights:"),
        st.Page(APP / "views" / "about.py", title="About", icon=":material/info:"),
    ]
)
st.sidebar.caption(ui.TAGLINE)
page.run()
