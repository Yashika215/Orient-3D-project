"""Rotation matrices, composition, validation and Gram-Schmidt correction."""
from __future__ import annotations

import numpy as np


def identity() -> np.ndarray:
    return np.eye(3, dtype=float)


def rotation_matrix(axis: str, angle_deg: float) -> np.ndarray:
    angle = np.radians(float(angle_deg))
    c, s = np.cos(angle), np.sin(angle)
    if axis.upper() == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
    if axis.upper() == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    if axis.upper() == "Z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
    raise ValueError("axis must be X, Y or Z")


def compose(angles_deg: dict[str, float], order: str = "XYZ", current: np.ndarray | None = None) -> np.ndarray:
    result = identity() if current is None else np.asarray(current, dtype=float).copy()
    for axis in order.upper():
        result = result @ rotation_matrix(axis, angles_deg[axis])
    return result


def orthogonality_error(matrix: np.ndarray) -> float:
    matrix = np.asarray(matrix, dtype=float)
    return float(np.linalg.norm(matrix.T @ matrix - identity(), ord="fro"))


def determinant(matrix: np.ndarray) -> float:
    return float(np.linalg.det(np.asarray(matrix, dtype=float)))


def validate_rotation(matrix: np.ndarray, tolerance: float = 1e-6) -> bool:
    return orthogonality_error(matrix) <= tolerance and abs(determinant(matrix) - 1.0) <= tolerance


def gram_schmidt(matrix: np.ndarray) -> np.ndarray:
    """Safely orthogonalize columns and ensure a right-handed basis."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("matrix must be a finite 3x3 array")
    x = matrix[:, 0]
    if np.linalg.norm(x) < 1e-12:
        raise ValueError("first column is too small to normalize")
    x /= np.linalg.norm(x)
    y = matrix[:, 1] - x * np.dot(x, matrix[:, 1])
    if np.linalg.norm(y) < 1e-12:
        raise ValueError("columns are nearly dependent")
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    corrected = np.column_stack((x, y, z))
    if determinant(corrected) < 0:
        corrected[:, 2] *= -1
    return corrected


def perturb(matrix: np.ndarray, magnitude: float = 0.01) -> np.ndarray:
    result = np.asarray(matrix, dtype=float).copy()
    result[0, 1] += magnitude
    result[1, 2] -= magnitude * 0.7
    return result


def apply_increment(current: np.ndarray, dx_deg: float, dy_deg: float, dz_deg: float, order: str = "XYZ") -> np.ndarray:
    return compose({"X": dx_deg, "Y": dy_deg, "Z": dz_deg}, order=order, current=current)
