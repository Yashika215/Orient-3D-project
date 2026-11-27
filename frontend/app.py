"""ORIENT 3D - complete device orientation tracker Streamlit application."""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.modules.setdefault("frontend.app", sys.modules[__name__])

from frontend.components.matrix_display import render as render_matrix_component
from frontend.components.orientation_viewer import build_cube as build_cube_component

from backend.db.database import SessionDatabase
from backend.ds.stream_buffer import SensorStreamBuffer
from backend.math_engine.rotations import (apply_increment, determinant, gram_schmidt,
                                           identity, orthogonality_error, perturb,
                                           rotation_matrix, validate_rotation)
from backend.legacy.matrix_utils import matrix_rotation
from backend.legacy.quaternion_utils import quaternion_rotation


DB = SessionDatabase(PROJECT_ROOT / "data" / "orient3d_history.db")
AXES = ("X", "Y", "Z")


def init_state() -> None:
    defaults = {"orientation": identity(), "processed": [], "history": [], "drifted": None, "corrected": None,
                "sensor_rows": [], "last_status": "STABLE", "selected_session": None}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def matrix_table(matrix: np.ndarray) -> None:
    render_matrix_component(matrix)


def cube_figure(rotation: np.ndarray, title: str) -> go.Figure:
    return build_cube_component(rotation, title)

    # Kept below as historical inline documentation of the original viewer.
    vertices = np.array([[-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
                         [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5]]) @ rotation.T
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    fig = go.Figure()
    for a, b in edges:
        fig.add_trace(go.Scatter3d(x=[vertices[a, 0], vertices[b, 0]], y=[vertices[a, 1], vertices[b, 1]], z=[vertices[a, 2], vertices[b, 2]], mode="lines", line={"color": "#00d9ff", "width": 6}, showlegend=False))
    colors = {"X": "#ff4d6d", "Y": "#46e879", "Z": "#4da6ff"}
    for i, axis in enumerate(AXES):
        end = rotation[:, i]
        fig.add_trace(go.Scatter3d(x=[0, end[0]], y=[0, end[1]], z=[0, end[2]], mode="lines+text", text=["", axis], line={"color": colors[axis], "width": 8}, name=f"Device {axis}"))
    fig.update_layout(title=title, height=480, margin={"l": 0, "r": 0, "t": 42, "b": 0}, scene={"xaxis": {"range": [-1.3, 1.3]}, "yaxis": {"range": [-1.3, 1.3]}, "zaxis": {"range": [-1.3, 1.3]}, "aspectmode": "cube"})
    return fig


def read_increment_csv(uploaded) -> list[dict[str, float]]:
    text = uploaded.getvalue().decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise ValueError("The CSV file is empty.")
    required = ("dx_deg", "dy_deg", "dz_deg")
    missing = [column for column in required if column not in rows[0]]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    result = []
    for index, row in enumerate(rows, 1):
        try:
            values = {column: float(row[column]) for column in required}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Row {index} contains a non-numeric value.") from exc
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError(f"Row {index} contains a non-finite value.")
        result.append(values)
    return result


def process_rows(rows: list[dict[str, float]], window_size: int = 5) -> tuple[np.ndarray, list[np.ndarray], list[dict[str, float]]]:
    buffer = SensorStreamBuffer(window_size)
    orientation = identity()
    snapshots = []
    for row in rows:
        buffer.add(row)
    while len(buffer):
        sample = buffer.pop_fifo()
        orientation = apply_increment(orientation, sample["dx_deg"], sample["dy_deg"], sample["dz_deg"])
        snapshots.append(orientation.copy())
    return orientation, snapshots, buffer.latest()


def show_metrics() -> None:
    orientation = st.session_state.orientation
    error, det = orthogonality_error(orientation), determinant(orientation)
    status = "STABLE" if validate_rotation(orientation) else "DRIFT DETECTED"
    if st.session_state.corrected is not None and validate_rotation(st.session_state.corrected):
        status = "CORRECTED"
    st.session_state.last_status = status
    cards = st.columns(5)
    cards[0].metric("Status", status)
    cards[1].metric("Orthogonality error", f"{error:.2e}")
    cards[2].metric("Determinant", f"{det:.6f}")
    cards[3].metric("Readings", len(st.session_state.processed))
    cards[4].metric("Saved sessions", len(DB.list_sessions()))


def dashboard() -> None:
    st.header("Dashboard")
    st.write("A classroom-ready 3D orientation simulator for rotation matrices, sensor increments, numerical drift, and Gram-Schmidt correction.")
    show_metrics()
    st.subheader("Current orientation matrix")
    matrix_table(st.session_state.orientation)
    st.plotly_chart(cube_figure(st.session_state.orientation, "Current device orientation"), width="stretch")
    st.info("Use the navigation tabs to simulate rotations, process sensor data, compare orders, correct drift, or view saved sessions.")


def simulator() -> None:
    st.header("Live Orientation Simulator")
    st.caption("Convention: increments are post-multiplied in XYZ order, representing body-axis updates.")
    x, y, z = st.columns(3)
    with x:
        ax = st.number_input("Rotation about X (degrees)", -360.0, 360.0, 0.0, key="sim_x")
    with y:
        ay = st.number_input("Rotation about Y (degrees)", -360.0, 360.0, 0.0, key="sim_y")
    with z:
        az = st.number_input("Rotation about Z (degrees)", -360.0, 360.0, 0.0, key="sim_z")
    apply, reset = st.columns(2)
    if apply.button("Apply rotation", type="primary"):
        st.session_state.orientation = apply_increment(st.session_state.orientation, ax, ay, az)
        st.session_state.corrected = None
    if reset.button("Reset orientation"):
        st.session_state.orientation = identity()
        st.session_state.processed = []
        st.session_state.corrected = None
    st.plotly_chart(cube_figure(st.session_state.orientation, "Live device cube"), width="stretch")
    st.subheader("Rotation matrices")
    cols = st.columns(4)
    for col, label, matrix in zip(cols, ("Rx", "Ry", "Rz", "Final"), (rotation_matrix("X", ax), rotation_matrix("Y", ay), rotation_matrix("Z", az), st.session_state.orientation)):
        with col:
            st.write(label)
            matrix_table(matrix)
    with st.expander("Mathematical explanation"):
        st.latex(r"R_x(\theta)=\begin{bmatrix}1&0&0\\0&\cos\theta&-\sin\theta\\0&\sin\theta&\cos\theta\end{bmatrix}")
        st.latex(r"R_y(\theta)=\begin{bmatrix}\cos\theta&0&\sin\theta\\0&1&0\\-\sin\theta&0&\cos\theta\end{bmatrix}")
        st.latex(r"R_z(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta&0\\\sin\theta&\cos\theta&0\\0&0&1\end{bmatrix}")
        st.write("Matrix multiplication is not commutative, so the chosen order changes the final orientation.")


def sensor_processing() -> None:
    st.header("Sensor Data Processing")
    st.write("Upload simulated angular increments. Each row is one time step, not a raw gyroscope velocity.")
    st.download_button("Download sample CSV", "dx_deg,dy_deg,dz_deg\n10,0,0\n0,20,0\n0,0,30\n", "sample_sensor.csv", "text/csv")
    upload = st.file_uploader("CSV with dx_deg, dy_deg, dz_deg", type="csv")
    window_size = st.number_input("Sliding-window size", 1, 100, 5)
    if upload:
        try:
            rows = read_increment_csv(upload)
            st.session_state.sensor_rows = rows
            st.success(f"Validated {len(rows)} sensor readings.")
        except ValueError as exc:
            st.error(str(exc)); return
    rows = st.session_state.sensor_rows
    if rows and st.button("Process readings", type="primary"):
        final, snapshots, latest = process_rows(rows, int(window_size))
        st.session_state.orientation = final
        st.session_state.processed = rows
        st.session_state.history = snapshots
        st.session_state.corrected = None
        st.success(f"Processed {len(rows)} readings in FIFO order.")
    if rows:
        st.write(f"Total readings: {len(rows)} | Successfully processed: {len(st.session_state.processed)}")
        st.subheader("Latest sliding-window readings")
        st.dataframe(rows[-int(window_size):], hide_index=True, width="stretch")
        st.subheader("Final orientation")
        matrix_table(st.session_state.orientation)
        st.write(f"Orthogonality error: `{orthogonality_error(st.session_state.orientation):.3e}` | Determinant: `{determinant(st.session_state.orientation):.6f}`")


def order_comparison() -> None:
    st.header("ROTATION ORDER COMPARISON")
    st.write("Compare two actual multiplication orders and demonstrate that Rx × Ry ≠ Ry × Rx.")
    a, b = st.columns(2)
    with a:
        first = st.selectbox("Option A order", ["XY", "XZ", "YX", "YZ", "ZX", "ZY"], index=0)
    with b:
        second = st.selectbox("Option B order", ["XY", "XZ", "YX", "YZ", "ZX", "ZY"], index=2)
    angles = {axis: st.slider(f"{axis} angle", -180, 180, 90 if axis in first + second else 0, key=f"compare_{axis}") for axis in AXES}
    if st.button("COMPARE ROTATIONS", type="primary"):
        def two_order(order: str) -> np.ndarray:
            result = identity()
            for axis in order:
                result = result @ rotation_matrix(axis, angles[axis])
            return result
        left, right = two_order(first), two_order(second)
        cols = st.columns(2)
        for col, order, matrix in zip(cols, (first, second), (left, right)):
            with col:
                st.subheader(f"Order {order}"); st.plotly_chart(cube_figure(matrix, f"Order {order}"), width="stretch"); matrix_table(matrix)
        st.subheader("Matrix difference: Option A − Option B")
        matrix_table(left - right)
        st.metric("Frobenius difference", f"{np.linalg.norm(left - right):.6f}")


def drift_correction() -> None:
    st.header("DRIFT DETECTION AND CORRECTION")
    original = st.session_state.orientation
    st.subheader("Original valid matrix")
    matrix_table(original)
    st.write(f"QᵀQ error: `{orthogonality_error(original):.3e}` | determinant: `{determinant(original):.6f}`")
    if st.button("SIMULATE NUMERICAL DRIFT"):
        st.session_state.drifted = perturb(original)
        st.session_state.corrected = None
    if st.session_state.drifted is not None:
        drifted = st.session_state.drifted
        st.warning("The following perturbation is simulated; the original orientation is unchanged.")
        matrix_table(drifted)
        st.write(f"Before correction: error `{orthogonality_error(drifted):.3e}` | determinant `{determinant(drifted):.6f}`")
        if st.button("APPLY GRAM-SCHMIDT CORRECTION"):
            try:
                corrected = gram_schmidt(drifted)
                if not validate_rotation(corrected, 1e-5):
                    raise ValueError("corrected matrix failed validation")
                st.session_state.corrected = corrected
            except ValueError as exc:
                st.error(f"Correction failed: {exc}")
        if st.session_state.corrected is not None:
            st.subheader("Corrected matrix")
            matrix_table(st.session_state.corrected)
            st.success(f"Correction validated: error `{orthogonality_error(st.session_state.corrected):.3e}`, determinant `{determinant(st.session_state.corrected):.6f}`")


def session_history() -> None:
    st.header("SAVED SESSIONS")
    name = st.text_input("Session name", "Orientation demonstration")
    if st.button("Save processed session", type="primary"):
        if not st.session_state.processed:
            st.error("Process sensor readings before saving a session.")
        else:
            matrix = st.session_state.corrected if st.session_state.corrected is not None else st.session_state.orientation
            session_id = DB.save_session(name, st.session_state.processed, matrix, determinant(matrix), orthogonality_error(matrix), st.session_state.corrected is not None)
            st.success(f"Saved session #{session_id}.")
    sessions = DB.list_sessions()
    if not sessions:
        st.info("No saved sessions yet."); return
    st.dataframe(sessions, hide_index=True, width="stretch")
    selected = st.selectbox("View session", [row[0] for row in sessions])
    if st.button("Load selected session"):
        st.session_state.selected_session = DB.get_session(int(selected))
    if st.session_state.selected_session:
        session = st.session_state.selected_session
        st.write(f"Session: {session['name']} | Created: {session['created_at']}")
        matrix_table(session["orientation"])
        st.dataframe(session["sensor_readings"], hide_index=True, width="stretch")
    delete_id = st.number_input("Session ID to delete", min_value=0, step=1, value=0)
    confirm = st.checkbox("Confirm deletion")
    if st.button("Delete session") and confirm and delete_id:
        DB.delete_session(int(delete_id)); st.session_state.selected_session = None; st.success("Session deleted.")


def about() -> None:
    st.header("About / Mathematical Concepts")
    concepts = {"Coordinate systems": "A device frame uses perpendicular X, Y and Z basis vectors.", "Rotation matrices": "A 3×3 matrix maps each device basis vector into world coordinates.", "Composition": "Multiplication composes individual X, Y and Z transformations.", "Non-commutativity": "In general, RxRy and RyRx are different matrices.", "Orthogonal matrices": "A valid rotation satisfies QᵀQ = I and det(Q) = +1.", "Numerical drift": "Repeated floating-point operations can make QᵀQ differ from I.", "Gram-Schmidt": "The correction re-normalizes and re-orthogonalizes the matrix columns."}
    for title, text in concepts.items():
        with st.expander(title): st.write(text)


def point_demo() -> None:
    st.header("Original Arbitrary-Axis Point Visualizer")
    left, right = st.columns(2)
    with left: point = np.array([st.number_input("Point X", 2.0), st.number_input("Point Y", 1.0), st.number_input("Point Z", 1.0)])
    with right:
        start = np.array([st.number_input("Axis start X", 0.0), st.number_input("Axis start Y", 0.0), st.number_input("Axis start Z", 0.0)])
        end = np.array([st.number_input("Axis end X", 1.0), st.number_input("Axis end Y", 1.0), st.number_input("Axis end Z", 1.0)])
    angle = np.radians(st.slider("Angle", 0, 360, 90, 5)); method = st.radio("Method", ["Matrix", "Quaternion"], horizontal=True)
    if np.allclose(start, end): st.error("Axis endpoints must differ."); return
    rotated = matrix_rotation(point, start, end, angle) if method == "Matrix" else quaternion_rotation(point, start, end, angle)
    fig = go.Figure([go.Scatter3d(x=[point[0], rotated[0]], y=[point[1], rotated[1]], z=[point[2], rotated[2]], mode="lines+markers", name="rotation"), go.Scatter3d(x=[start[0], end[0]], y=[start[1], end[1]], z=[start[2], end[2]], mode="lines", name="axis")])
    fig.update_layout(height=480, scene={"aspectmode": "cube"}); st.plotly_chart(fig, width="stretch"); st.write("Rotated point:", np.round(rotated, 5))


from frontend.pages import (about as about_page, dashboard as dashboard_page,
                            drift_correction as drift_page,
                            point_visualizer as point_page,
                            rotation_orders as orders_page,
                            sensor_processing as sensor_page,
                            session_history as history_page,
                            simulator as simulator_page)

st.set_page_config(page_title="ORIENT 3D", page_icon="🧭", layout="wide")
init_state()
st.title("🧭 ORIENT 3D")
st.caption("Device Orientation Tracker and Matrix Visualisation")
pages = st.tabs(["Dashboard", "Live Simulator", "Sensor Processing", "Rotation Orders", "Drift Correction", "Session History", "About", "Point Visualizer"])
page_api = globals()
with pages[0]: dashboard_page.render(page_api)
with pages[1]: simulator_page.render(page_api)
with pages[2]: sensor_page.render(page_api)
with pages[3]: orders_page.render(page_api)
with pages[4]: drift_page.render(page_api)
with pages[5]: history_page.render(page_api)
with pages[6]: about_page.render(page_api)
with pages[7]: point_page.render(page_api)
