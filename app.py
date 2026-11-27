import streamlit as st
import numpy as np
import plotly.graph_objects as go

# Agar aapke matrix_utils.py / quaternion_utils.py mein functions hain, toh unhe yahan import kar sakti hain
# from matrix_utils import ...
# from quaternion_utils import ...

st.set_page_config(page_title="PointRotator3D", layout="wide")
st.title("PointRotator3D — 3D Point Rotation Visualizer")
st.caption("Created by Yashika Dilipbhai Gajre")

def rotate_point_rodrigues(point, axis, angle_deg):
    axis = np.array(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0:
        return np.array(point, dtype=float)
    k = axis / norm
    theta = np.radians(angle_deg)
    v = np.array(point, dtype=float)
    v_rot = (
        v * np.cos(theta)
        + np.cross(k, v) * np.sin(theta)
        + k * np.dot(k, v) * (1 - np.cos(theta))
    )
    return v_rot

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("1. Input Point (P)")
    px = st.number_input("X", value=1.0, step=0.5)
    py = st.number_input("Y", value=0.0, step=0.5)
    pz = st.number_input("Z", value=0.0, step=0.5)

    st.subheader("2. Rotation Axis (u)")
    ax = st.number_input("Axis X", value=0.0, step=0.5)
    ay = st.number_input("Axis Y", value=0.0, step=0.5)
    az = st.number_input("Axis Z", value=1.0, step=0.5)

    st.subheader("3. Rotation Angle")
    angle = st.slider("Angle (degrees)", min_value=-360, max_value=360, value=90)

point = np.array([px, py, pz])
axis = np.array([ax, ay, az])
rotated = rotate_point_rodrigues(point, axis, angle)

with col1:
    st.success(f"**Rotated Point (P'):** ({rotated[0]:.4f}, {rotated[1]:.4f}, {rotated[2]:.4f})")

with col2:
    fig = go.Figure()
    # Original point vector
    fig.add_trace(go.Scatter3d(
        x=[0, point[0]], y=[0, point[1]], z=[0, point[2]],
        mode="lines+markers", name="Original Point (P)",
        line=dict(color="blue", width=5), marker=dict(size=6)
    ))
    # Rotated point vector
    fig.add_trace(go.Scatter3d(
        x=[0, rotated[0]], y=[0, rotated[1]], z=[0, rotated[2]],
        mode="lines+markers", name="Rotated Point (P')",
        line=dict(color="red", width=5), marker=dict(size=6)
    ))
    # Rotation axis
    if np.linalg.norm(axis) > 0:
        unit_axis = axis / np.linalg.norm(axis) * max(np.linalg.norm(point), 1.5)
        fig.add_trace(go.Scatter3d(
            x=[-unit_axis[0], unit_axis[0]],
            y=[-unit_axis[1], unit_axis[1]],
            z=[-unit_axis[2], unit_axis[2]],
            mode="lines", name="Rotation Axis",
            line=dict(color="green", width=3, dash="dash")
        ))
    fig.update_layout(
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z"),
        height=550, margin=dict(l=0, r=0, b=0, t=30)
    )
    st.plotly_chart(fig, use_container_width=True)
