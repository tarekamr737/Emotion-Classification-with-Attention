# ruff: noqa: E402, E501
"""Emotion Lab — a four-view Streamlit workspace for emotion-model inspection."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from emotion_classifier.app_ui import initialise_state, inject_reference_styles
from emotion_classifier.config import configure_d_local_caches

configure_d_local_caches(PROJECT_ROOT)
st.set_page_config(
    page_title="Emotion Lab",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="expanded",
)
initialise_state()
inject_reference_styles()

with st.sidebar:
    st.html('<div class="emotion-lab-brand">Emotion Lab</div>')

page = st.navigation(
    [
        st.Page("app_pages/prediction.py", title="Prediction", icon=":material/monitoring:"),
        st.Page("app_pages/explanation.py", title="Explanation", icon=":material/visibility:"),
        st.Page(
            "app_pages/model_comparison.py", title="Model comparison", icon=":material/bar_chart:"
        ),
        st.Page("app_pages/about.py", title="About", icon=":material/info:"),
    ],
    position="sidebar",
    expanded=True,
)

page.run()
