"""Reusable interactive 3D device viewer."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st


def build_cube(rotation: np.ndarray, title: str) -> go.Figure:
    vertices = np.array([[-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
                         [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5]]) @ rotation.T
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    fig = go.Figure()
    for a, b in edges:
        fig.add_trace(go.Scatter3d(x=[vertices[a, 0], vertices[b, 0]], y=[vertices[a, 1], vertices[b, 1]], z=[vertices[a, 2], vertices[b, 2]], mode="lines", line={"color": "#00d9ff", "width": 6}, showlegend=False))
    colors = {"X": "#ff4d6d", "Y": "#46e879", "Z": "#4da6ff"}
    for i, axis in enumerate(("X", "Y", "Z")):
        end = rotation[:, i]
        fig.add_trace(go.Scatter3d(x=[0, end[0]], y=[0, end[1]], z=[0, end[2]], mode="lines+text", text=["", axis], line={"color": colors[axis], "width": 8}, name=f"Device {axis}"))
    fig.update_layout(title=title, height=480, margin={"l": 0, "r": 0, "t": 42, "b": 0}, scene={"xaxis": {"range": [-1.3, 1.3]}, "yaxis": {"range": [-1.3, 1.3]}, "zaxis": {"range": [-1.3, 1.3]}, "aspectmode": "cube"})
    return fig


def render(rotation: np.ndarray, title: str) -> None:
    st.plotly_chart(build_cube(rotation, title), width="stretch")
