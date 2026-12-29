"""Read JOREK restart HDF5 fields for plot_set overlays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import h5py
except ModuleNotFoundError:  # Optional until --use_jorek_h5 is enabled.
    h5py = None


CANONICAL_FIELD_ORDER = ["psi", "phi", "j", "omega", "rho", "t", "v_par", "t_e", "rho_n"]
FIELD_ALIASES = {
    "psi": ["psi"],
    "phi": ["phi", "u", "potential"],
    "j": ["j", "zj", "current", "current_density"],
    "omega": ["omega", "w"],
    "rho": ["rho"],
    "t": ["t", "ti", "temperature"],
    "v_par": ["v_par", "vpar"],
    "t_e": ["t_e", "te"],
    "rho_n": ["rho_n", "rhon"],
}
LEGACY_FIELD_ORDER = ["psi", "phi", "j", "omega", "rho", "t", "v_par", "rho_n", "t_e"]


@dataclass
class JorekH5Field:
    """A reconstructed scalar field on one JOREK toroidal plane."""

    pos: np.ndarray
    values: np.ndarray
    triangles: np.ndarray
    boundary_edges: np.ndarray
    phi: float
    plane: int
    total_planes: int
    field: str


def normalize_field_name(field_name: str) -> str:
    return field_name.strip().lower().replace("-", "_").replace(" ", "_")


def _decode_strings(raw_names) -> List[str]:
    names = []
    for value in np.asarray(raw_names).reshape(-1):
        if isinstance(value, bytes):
            names.append(value.decode("utf-8", errors="ignore"))
        else:
            names.append(str(value))
    return names


def _find_string_list(handle: h5py.File) -> Optional[List[str]]:
    for key in ("variables", "variable_names", "var_names"):
        if key in handle:
            return _decode_strings(handle[key][()])
        if key in handle.attrs:
            return _decode_strings(handle.attrs[key])
    return None


def _get_int(handle: h5py.File, name: str, default: int) -> int:
    if name in handle:
        values = np.asarray(handle[name][...]).reshape(-1)
        if values.size:
            return int(values[0])
    return default


def _resolve_fields(variable_names: Optional[List[str]], n_channels: int) -> Dict[str, int]:
    if variable_names is None:
        return {
            name: index
            for index, name in enumerate(LEGACY_FIELD_ORDER[:n_channels])
        }

    raw = {normalize_field_name(name): index for index, name in enumerate(variable_names)}
    resolved = {}
    for canonical in CANONICAL_FIELD_ORDER:
        for alias in FIELD_ALIASES[canonical]:
            alias_key = normalize_field_name(alias)
            if alias_key in raw:
                resolved[canonical] = raw[alias_key]
                break
    return resolved


def _triangulate_vertices(vertex: np.ndarray) -> np.ndarray:
    if vertex.ndim != 2 or vertex.shape[0] < 3:
        raise ValueError("Unexpected shape for 'vertex': %s" % (vertex.shape,))
    valid = vertex[:, (vertex > 0).all(axis=0)].astype(np.int64) - 1
    if valid.shape[0] == 3:
        return valid.T.copy()
    if valid.shape[0] >= 4:
        return np.vstack((valid[[0, 1, 2], :].T, valid[[0, 2, 3], :].T))
    raise ValueError("No valid triangles found in 'vertex'.")


def _boundary_edges(triangles: np.ndarray) -> np.ndarray:
    edges = np.sort(
        np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])),
        axis=1,
    )
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    return unique_edges[counts == 1]


def load_jorek_h5_field(filepath: str, plane: int, field_name: str) -> JorekH5Field:
    """Load and Moivre-reconstruct one field from a JOREK restart file."""
    if h5py is None:
        raise ImportError(
            "JOREK HDF5 support requires h5py. Install it with 'pip install h5py' "
            "or install the package dependencies."
        )
    with h5py.File(filepath, "r") as handle:
        n_tor = _get_int(handle, "n_tor", 1)
        n_period = _get_int(handle, "n_period", 1)
        n_plane = _get_int(handle, "n_plane", max(n_tor, 1))
        if plane < 1 or plane > n_plane:
            raise ValueError("i_plane must be between 1 and %d, got %d." % (n_plane, plane))

        phi = 2.0 * np.pi * (plane - 1) / float(max(n_period, 1) * n_plane)
        weights = np.zeros(max(n_tor, 0), dtype=np.float64)
        if n_tor:
            weights[0] = 1.0
        for harmonic in range(1, (n_tor - 1) // 2 + 1):
            phase = harmonic * n_period * phi
            weights[2 * harmonic - 1] = np.cos(phase)
            weights[2 * harmonic] = np.sin(phase)

        if "x" not in handle or "values" not in handle or "vertex" not in handle:
            raise KeyError("HDF5 file must contain 'x', 'values', and 'vertex'.")
        x_raw = np.asarray(handle["x"][...])
        if x_raw.ndim == 4:
            pos = x_raw[:, 0, 0, :].T
        elif x_raw.ndim == 3:
            pos = x_raw[:, 0, :].T
        else:
            raise ValueError("Unexpected rank for 'x': %s" % (x_raw.shape,))
        if pos.shape[1] < 2:
            raise ValueError("Coordinate array 'x' has too few spatial components.")
        pos = np.asarray(pos[:, :2], dtype=np.float32)

        values_raw = np.asarray(handle["values"][...])
        if values_raw.ndim != 4:
            raise ValueError("Unexpected rank for 'values': %s" % (values_raw.shape,))
        if values_raw.shape[2] != n_tor or values_raw.shape[3] != pos.shape[0]:
            raise ValueError("HDF5 values dimensions do not match metadata and coordinates.")
        field_var_node = np.einsum("vtn,t->vn", values_raw[:, 0, :, :], weights)
        field_indices = _resolve_fields(_find_string_list(handle), field_var_node.shape[0])
        requested = normalize_field_name(field_name)
        if requested not in field_indices:
            raise ValueError("Unsupported or unavailable HDF5 field '%s'. Available fields: %s" %
                             (field_name, sorted(field_indices)))

        triangles = _triangulate_vertices(np.asarray(handle["vertex"][...]))
        return JorekH5Field(
            pos=pos,
            values=np.asarray(field_var_node[field_indices[requested]], dtype=np.float32),
            triangles=triangles,
            boundary_edges=_boundary_edges(triangles),
            phi=phi,
            plane=plane,
            total_planes=n_plane,
            field=normalize_field_name(field_name),
        )
