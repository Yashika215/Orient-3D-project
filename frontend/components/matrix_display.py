"""Reusable matrix display component."""
from __future__ import annotations

import numpy as np
import streamlit as st


def render(matrix: np.ndarray) -> None:
    st.dataframe(np.round(matrix, 6), hide_index=True, width="stretch")
