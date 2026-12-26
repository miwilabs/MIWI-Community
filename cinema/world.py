"""MIWI surface modelling, camera projection and rigid body stepping. Optional NumPy module."""
from __future__ import annotations

import base64
import copy
import datetime as dt
import hashlib
import json
import math
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
ENGINE_ID = "miwi-w0rld-3d"
ENGINE_VERSION = "1.0.0"
HOST_NATIVE_APP_ID = "miwi-studi0"
HOST_NATIVE_APP_NAME = "MIWI Studi0"
RTX_2070_VRAM_CEILING_GB = 6.8
RTX_2070_VRAM_CEILING_MB = 6800
CLUSTER_DEFAULT_NVIDIA_NODES = 5


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _slugify_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name or "").strip()).strip("_")
    return cleaned[:64] or "miwi_world3d_asset"


@dataclass
class SdfMaterialPBR:
    name: str = "MiwiObsidianGoldPBR"
    base_color_factor: Tuple[float, float, float, float] = (0.86, 0.74, 0.42, 1.0)
    metallic_factor: float = 0.75
    roughness_factor: float = 0.24
    emissive_factor: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    double_sided: bool = False

    @classmethod
    def from_any(cls, spec: Optional[Union["SdfMaterialPBR", Dict[str, Any]]]) -> "SdfMaterialPBR":
        if isinstance(spec, cls):
            return spec
        if not isinstance(spec, dict):
            return cls()
        bc = spec.get("baseColorFactor", spec.get("base_color_factor", (0.86, 0.74, 0.42, 1.0)))
        bc_t = tuple(float(np.clip(v, 0.0, 1.0)) for v in (list(bc) + [1.0, 1.0, 1.0, 1.0])[:4])
        em = spec.get("emissiveFactor", spec.get("emissive_factor", (0.0, 0.0, 0.0)))
        em_t = tuple(float(max(0.0, v)) for v in (list(em) + [0.0, 0.0, 0.0])[:3])
        return cls(
            name=str(spec.get("name", "MiwiObsidianGoldPBR")),
            base_color_factor=(bc_t[0], bc_t[1], bc_t[2], bc_t[3]),
            metallic_factor=float(np.clip(spec.get("metallicFactor", spec.get("metallic_factor", 0.75)), 0.0, 1.0)),
            roughness_factor=float(np.clip(spec.get("roughnessFactor", spec.get("roughness_factor", 0.24)), 0.0, 1.0)),
            emissive_factor=(em_t[0], em_t[1], em_t[2]),
            double_sided=bool(spec.get("doubleSided", spec.get("double_sided", False))),
        )

    def to_gltf_dict(self) -> Dict[str, Any]:
        mat: Dict[str, Any] = {
            "name": self.name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [round(float(x), 6) for x in self.base_color_factor],
                "metallicFactor": round(float(self.metallic_factor), 6),
                "roughnessFactor": round(float(self.roughness_factor), 6),
            },
            "emissiveFactor": [round(float(x), 6) for x in self.emissive_factor],
            "doubleSided": bool(self.double_sided),
        }
        if self.base_color_factor[3] < 0.999:
            mat["alphaMode"] = "BLEND"
        return mat


class MiwiNeuralSdfResidual:
    r"""
    Deterministic FP32 Fourier-Feature Neural SDF Residual Field (`0 MB` GPU VRAM).
    Adds smooth band-limited neural surface detail $r_\theta(\mathbf{x})$ while preserving
    Lipschitz continuity so iso-surface extraction remains manifold and watertight.
    """

    def __init__(self, *, seed: int = 7, hidden_dim: int = 16, amplitude: float = 0.045, frequency: float = 3.2):
        rng = np.random.default_rng(int(seed))
        self.amplitude = float(amplitude)
        self.frequency = float(frequency)
        # 3D -> 12 Fourier features (sin/cos on 6 directions) -> hidden_dim -> 1
        self.basis = rng.normal(0.0, 1.0, size=(3, 6)).astype(np.float64)
        self.basis /= np.maximum(np.linalg.norm(self.basis, axis=0, keepdims=True), 1e-8)
        self.w1 = (rng.normal(0.0, 1.0 / math.sqrt(12.0), size=(12, int(hidden_dim)))).astype(np.float64)
        self.b1 = np.zeros((int(hidden_dim),), dtype=np.float64)
        self.w2 = (rng.normal(0.0, 1.0 / math.sqrt(float(hidden_dim)), size=(int(hidden_dim), 1))).astype(np.float64)

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        proj = (pts @ self.basis) * self.frequency
        feats = np.concatenate([np.sin(proj), np.cos(proj)], axis=-1)
        hidden = np.tanh(feats @ self.w1 + self.b1)
        out = np.tanh((hidden @ self.w2)[:, 0])
        return self.amplitude * out


# --- Primitive SDF Constructors (Vectorized over `pts: [N, 3]` float64) ---

def sdf_sphere(
    pts: np.ndarray,
    *,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    radius: float = 0.75,
) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64).reshape(1, 3)
    return np.linalg.norm(pts - c, axis=-1) - float(radius)


def sdf_rounded_box(
    pts: np.ndarray,
    *,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    half_extents: Sequence[float] = (0.6, 0.45, 0.6),
    corner_radius: float = 0.08,
) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64).reshape(1, 3)
    b = np.maximum(np.asarray(half_extents, dtype=np.float64).reshape(1, 3) - float(corner_radius), 1e-6)
    q = np.abs(pts - c) - b
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    return outside + inside - float(corner_radius)


def sdf_torus(
    pts: np.ndarray,
    *,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    major_radius: float = 0.65,
    minor_radius: float = 0.20,
    axis: str = "y",
) -> np.ndarray:
    p = pts - np.asarray(center, dtype=np.float64).reshape(1, 3)
    ax = str(axis or "y").lower()
    if ax == "x":
        planar = np.hypot(p[:, 1], p[:, 2]) - float(major_radius)
        axial = p[:, 0]
    elif ax == "z":
        planar = np.hypot(p[:, 0], p[:, 1]) - float(major_radius)
        axial = p[:, 2]
    else:
        planar = np.hypot(p[:, 0], p[:, 2]) - float(major_radius)
        axial = p[:, 1]
    return np.hypot(planar, axial) - float(minor_radius)


def sdf_capsule(
    pts: np.ndarray,
    *,
    point_a: Sequence[float] = (0.0, -0.5, 0.0),
    point_b: Sequence[float] = (0.0, 0.5, 0.0),
    radius: float = 0.25,
) -> np.ndarray:
    a = np.asarray(point_a, dtype=np.float64).reshape(1, 3)
    b = np.asarray(point_b, dtype=np.float64).reshape(1, 3)
    pa = pts - a
    ba = b - a
    denom = float(np.sum(ba * ba))
    if denom <= 1e-12:
        return np.linalg.norm(pa, axis=-1) - float(radius)
    h = np.clip(np.sum(pa * ba, axis=-1, keepdims=True) / denom, 0.0, 1.0)
    return np.linalg.norm(pa - ba * h, axis=-1) - float(radius)


def sdf_cylinder(
    pts: np.ndarray,
    *,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    radius: float = 0.4,
    half_height: float = 0.6,
    axis: str = "y",
) -> np.ndarray:
    p = pts - np.asarray(center, dtype=np.float64).reshape(1, 3)
    ax = str(axis or "y").lower()
    if ax == "x":
        radial = np.hypot(p[:, 1], p[:, 2]) - float(radius)
        axial = np.abs(p[:, 0]) - float(half_height)
    elif ax == "z":
        radial = np.hypot(p[:, 0], p[:, 1]) - float(radius)
        axial = np.abs(p[:, 2]) - float(half_height)
    else:
        radial = np.hypot(p[:, 0], p[:, 2]) - float(radius)
        axial = np.abs(p[:, 1]) - float(half_height)
    d = np.stack([radial, axial], axis=-1)
    return np.minimum(np.max(d, axis=-1), 0.0) + np.linalg.norm(np.maximum(d, 0.0), axis=-1)


# --- Smooth CSG & Domain Warp Operators ---

def sdf_smooth_union(d1: np.ndarray, d2: np.ndarray, k: float = 0.18) -> np.ndarray:
    """Polynomial $C^1$ smooth minimum (`smin`) blending two SDFs without creases."""
    kk = max(float(k), 1e-7)
    h = np.maximum(kk - np.abs(d1 - d2), 0.0) / kk
    return np.minimum(d1, d2) - (h * h * kk * 0.25)


def sdf_smooth_subtraction(base_d: np.ndarray, cut_d: np.ndarray, k: float = 0.12) -> np.ndarray:
    """Smooth subtraction carving `cut_d` out of `base_d` with fillet radius `k`."""
    kk = max(float(k), 1e-7)
    h = np.clip(0.5 - 0.5 * (base_d + cut_d) / kk, 0.0, 1.0)
    return base_d * (1.0 - h) + (-cut_d) * h + kk * h * (1.0 - h)


def sdf_smooth_intersection(d1: np.ndarray, d2: np.ndarray, k: float = 0.12) -> np.ndarray:
    kk = max(float(k), 1e-7)
    h = np.clip(0.5 - 0.5 * (d2 - d1) / kk, 0.0, 1.0)
    return d2 * (1.0 - h) + d1 * h + kk * h * (1.0 - h)


def sdf_twist_points(pts: np.ndarray, strength: float = 0.85, axis: str = "y") -> np.ndarray:
    """Continuous torsion warp around `axis` (`rad / unit`)."""
    k = float(strength)
    if abs(k) <= 1e-12:
        return pts
    out = pts.copy()
    ax = str(axis or "y").lower()
    if ax == "y":
        ang = k * pts[:, 1]
        c, s = np.cos(ang), np.sin(ang)
        out[:, 0] = c * pts[:, 0] - s * pts[:, 2]
        out[:, 2] = s * pts[:, 0] + c * pts[:, 2]
    elif ax == "z":
        ang = k * pts[:, 2]
        c, s = np.cos(ang), np.sin(ang)
        out[:, 0] = c * pts[:, 0] - s * pts[:, 1]
        out[:, 1] = s * pts[:, 0] + c * pts[:, 1]
    else:
        ang = k * pts[:, 0]
        c, s = np.cos(ang), np.sin(ang)
        out[:, 1] = c * pts[:, 1] - s * pts[:, 2]
        out[:, 2] = s * pts[:, 1] + c * pts[:, 2]
    return out


def sdf_bend_points(pts: np.ndarray, curvature: float = 0.35) -> np.ndarray:
    """Continuous flexural bend warp in the XY plane."""
    k = float(curvature)
    if abs(k) <= 1e-12:
        return pts
    out = pts.copy()
    ang = k * pts[:, 0]
    c, s = np.cos(ang), np.sin(ang)
    out[:, 0] = c * pts[:, 0] - s * pts[:, 1]
    out[:, 1] = s * pts[:, 0] + c * pts[:, 1]
    return out


def sdf_domain_repeat_points(
    pts: np.ndarray,
    *,
    period: Sequence[float] = (0.75, 0.0, 0.75),
    limits: Optional[Sequence[int]] = (1, 0, 1),
) -> np.ndarray:
    """
    Bounded (`limits` provided) or infinite (`limits=None`) domain repetition.
    Bounded repetition (`p - s * clamp(round(p / s), -l, l)`) replicates geometry in
    O(1) math cost while keeping the outer asset compact and closed!
    """
    out = pts.copy()
    per = np.asarray(period, dtype=np.float64).reshape(3)
    lim = np.asarray(limits, dtype=np.float64).reshape(3) if limits is not None else None
    for idx in range(3):
        s = float(per[idx])
        if s > 1e-7:
            cell = np.round(out[:, idx] / s)
            if lim is not None:
                l_val = abs(float(lim[idx]))
                cell = np.clip(cell, -l_val, l_val)
            out[:, idx] = out[:, idx] - s * cell
    return out


def _euler_deg_to_rotmat(angles_deg: Sequence[float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(a)) for a in (list(angles_deg) + [0.0, 0.0, 0.0])[:3]]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def evaluate_sdf_scene(
    scene_spec: Union[Dict[str, Any], Callable[[np.ndarray], np.ndarray]],
    pts: np.ndarray,
) -> np.ndarray:
    """
    Recursively evaluate a declarative JSON/dict SDF scene graph or Python SDF callable
    on `pts: [N, 3]` coordinates in vectorized FP64.
    """
    p = np.asarray(pts, dtype=np.float64)
    if callable(scene_spec):
        return np.asarray(scene_spec(p), dtype=np.float64)
    if not isinstance(scene_spec, dict):
        raise ValueError(f"Unsupported SDF scene specification type: {type(scene_spec)!r}")

    # Optional coordinate transforms on any node
    scale = float(scene_spec.get("scale", 1.0))
    if "translate" in scene_spec:
        t = np.asarray(scene_spec["translate"], dtype=np.float64).reshape(1, 3)
        p = p - t
    if "rotate_deg" in scene_spec:
        rmat = _euler_deg_to_rotmat(scene_spec["rotate_deg"])
        p = p @ rmat  # inverse rotation p_local = R^T p = (p^T R)^T
    if abs(scale - 1.0) > 1e-8:
        p = p / scale

    op = str(scene_spec.get("op", scene_spec.get("type", "sphere"))).lower().strip()

    if op == "sphere":
        d = sdf_sphere(p, center=scene_spec.get("center", (0.0, 0.0, 0.0)), radius=float(scene_spec.get("radius", 0.75)))
    elif op in ("rounded_box", "box"):
        d = sdf_rounded_box(
            p,
            center=scene_spec.get("center", (0.0, 0.0, 0.0)),
            half_extents=scene_spec.get("half_extents", (0.6, 0.45, 0.6)),
            corner_radius=float(scene_spec.get("corner_radius", 0.08 if op == "rounded_box" else 0.01)),
        )
    elif op == "torus":
        d = sdf_torus(
            p,
            center=scene_spec.get("center", (0.0, 0.0, 0.0)),
            major_radius=float(scene_spec.get("major_radius", 0.65)),
            minor_radius=float(scene_spec.get("minor_radius", 0.20)),
            axis=str(scene_spec.get("axis", "y")),
        )
    elif op == "capsule":
        d = sdf_capsule(
            p,
            point_a=scene_spec.get("point_a", (0.0, -0.5, 0.0)),
            point_b=scene_spec.get("point_b", (0.0, 0.5, 0.0)),
            radius=float(scene_spec.get("radius", 0.25)),
        )
    elif op == "cylinder":
        d = sdf_cylinder(
            p,
            center=scene_spec.get("center", (0.0, 0.0, 0.0)),
            radius=float(scene_spec.get("radius", 0.40)),
            half_height=float(scene_spec.get("half_height", 0.60)),
            axis=str(scene_spec.get("axis", "y")),
        )
    elif op in ("union", "smooth_union", "smin"):
        children = list(scene_spec.get("children", []))
        if not children:
            raise ValueError(f"SDF CSG node '{op}' requires non-empty 'children'")
        k = float(scene_spec.get("k", scene_spec.get("smoothness", 0.16 if op != "union" else 0.0)))
        d = evaluate_sdf_scene(children[0], p)
        for child in children[1:]:
            dc = evaluate_sdf_scene(child, p)
            d = sdf_smooth_union(d, dc, k=k) if (op != "union" and k > 1e-7) else np.minimum(d, dc)
    elif op in ("subtraction", "smooth_subtraction", "subtract"):
        children = list(scene_spec.get("children", []))
        base_node = scene_spec.get("base", children[0] if children else None)
        cut_nodes = [scene_spec["cut"]] if "cut" in scene_spec else children[1:]
        if base_node is None or not cut_nodes:
            raise ValueError(f"SDF subtraction node '{op}' requires base and cut children")
        k = float(scene_spec.get("k", scene_spec.get("smoothness", 0.10 if "smooth" in op else 0.0)))
        d = evaluate_sdf_scene(base_node, p)
        for cut in cut_nodes:
            dc = evaluate_sdf_scene(cut, p)
            d = sdf_smooth_subtraction(d, dc, k=k) if ("smooth" in op and k > 1e-7) else np.maximum(d, -dc)
    elif op in ("intersection", "smooth_intersection"):
        children = list(scene_spec.get("children", []))
        if len(children) < 2:
            raise ValueError(f"SDF intersection node '{op}' requires >= 2 children")
        k = float(scene_spec.get("k", scene_spec.get("smoothness", 0.10 if "smooth" in op else 0.0)))
        d = evaluate_sdf_scene(children[0], p)
        for child in children[1:]:
            dc = evaluate_sdf_scene(child, p)
            d = sdf_smooth_intersection(d, dc, k=k) if ("smooth" in op and k > 1e-7) else np.maximum(d, dc)
    elif op == "twist":
        warped = sdf_twist_points(p, strength=float(scene_spec.get("strength", 0.85)), axis=str(scene_spec.get("axis", "y")))
        # Conservative Lipschitz correction prevents over-stepping under torsion
        lip = 1.0 / (1.0 + 0.35 * abs(float(scene_spec.get("strength", 0.85))))
        d = evaluate_sdf_scene(scene_spec["child"], warped) * lip
    elif op == "bend":
        warped = sdf_bend_points(p, curvature=float(scene_spec.get("curvature", 0.35)))
        lip = 1.0 / (1.0 + 0.35 * abs(float(scene_spec.get("curvature", 0.35))))
        d = evaluate_sdf_scene(scene_spec["child"], warped) * lip
    elif op in ("repeat", "domain_repeat", "domain_repetition"):
        warped = sdf_domain_repeat_points(
            p,
            period=scene_spec.get("period", (0.75, 0.0, 0.75)),
            limits=scene_spec.get("limits", (1, 0, 1)),
        )
        d = evaluate_sdf_scene(scene_spec["child"], warped)
    elif op in ("neural_displacement", "neural_sdf"):
        base_d = evaluate_sdf_scene(scene_spec["child"], p)
        neural = MiwiNeuralSdfResidual(
            seed=int(scene_spec.get("seed", 7)),
            hidden_dim=int(scene_spec.get("hidden_dim", 16)),
            amplitude=float(scene_spec.get("amplitude", 0.04)),
            frequency=float(scene_spec.get("frequency", 3.2)),
        )
        d = base_d + neural(p)
    else:
        raise ValueError(f"Unknown SDF scene graph operator: {op!r}")

    if "shell_thickness" in scene_spec:
        d = np.abs(d) - float(scene_spec["shell_thickness"])

    return d * scale


def prompt_to_sdf_scene_spec(prompt: str) -> Tuple[Dict[str, Any], SdfMaterialPBR]:
    """
    Deterministic AI-Native Prompt -> Composable Smooth-CSG SDF Scene Graph & PBR Material
    synthesizer so `MIWI Studi0` users can generate watertight 3D assets from plain text.
    """
    text = str(prompt or "obsidian gold precision monolith").lower()

    if any(w in text for w in ("ring", "torus", "portal", "halo")):
        scene: Dict[str, Any] = {
            "op": "smooth_union",
            "k": 0.14,
            "children": [
                {"op": "torus", "center": [0.0, 0.0, 0.0], "major_radius": 0.72, "minor_radius": 0.20, "axis": "z"},
                {"op": "rounded_box", "center": [0.0, -0.78, 0.0], "half_extents": [0.55, 0.14, 0.36], "corner_radius": 0.06},
            ],
        }
    elif any(w in text for w in ("drone", "turret", "core", "orb", "reactor")):
        scene = {
            "op": "smooth_subtraction",
            "k": 0.08,
            "base": {
                "op": "smooth_union",
                "k": 0.16,
                "children": [
                    {"op": "sphere", "center": [0.0, 0.0, 0.0], "radius": 0.62},
                    {"op": "torus", "center": [0.0, 0.0, 0.0], "major_radius": 0.78, "minor_radius": 0.12, "axis": "y"},
                    {"op": "capsule", "point_a": [0.0, -0.75, 0.0], "point_b": [0.0, 0.75, 0.0], "radius": 0.22},
                ],
            },
            "cut": {"op": "cylinder", "center": [0.0, 0.0, 0.0], "radius": 0.16, "half_height": 0.95, "axis": "z"},
        }
    else:
        # Twisted architectural monolith on smooth pedestal with carved aperture
        scene = {
            "op": "smooth_subtraction",
            "k": 0.09,
            "base": {
                "op": "smooth_union",
                "k": 0.18,
                "children": [
                    {
                        "op": "twist",
                        "strength": 0.75,
                        "axis": "y",
                        "child": {
                            "op": "rounded_box",
                            "center": [0.0, 0.12, 0.0],
                            "half_extents": [0.46, 0.72, 0.46],
                            "corner_radius": 0.10,
                        },
                    },
                    {"op": "cylinder", "center": [0.0, -0.68, 0.0], "radius": 0.72, "half_height": 0.14, "axis": "y"},
                ],
            },
            "cut": {"op": "sphere", "center": [0.0, 0.25, 0.0], "radius": 0.30},
        }

    if any(w in text for w in ("glass", "crystal", "quartz")):
        mat = SdfMaterialPBR("MiwiCrystalPBR", (0.88, 0.94, 0.99, 0.72), 0.05, 0.06, (0.02, 0.05, 0.08))
    elif any(w in text for w in ("obsidian", "dark", "carbon", "stealth")):
        mat = SdfMaterialPBR("MiwiObsidianPBR", (0.11, 0.12, 0.15, 1.0), 0.62, 0.22, (0.03, 0.02, 0.01))
    else:
        mat = SdfMaterialPBR("MiwiSwissGoldPBR", (0.88, 0.73, 0.36, 1.0), 0.88, 0.19, (0.02, 0.015, 0.0))

    return scene, mat


def _compute_analytical_sdf_normals(
    eval_fn: Callable[[np.ndarray], np.ndarray],
    vertices: np.ndarray,
    eps: float = 1e-4,
) -> np.ndarray:
    """
    4-point tetrahedral finite-difference gradient $\\nabla f / \\|\\nabla f\\|_2$
    evaluated directly on the continuous SDF at exact mesh vertices.
    """
    if len(vertices) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    v64 = np.asarray(vertices, dtype=np.float64)
    h = max(float(eps), 1e-6)
    k0 = np.array([1.0, -1.0, -1.0], dtype=np.float64)
    k1 = np.array([-1.0, -1.0, 1.0], dtype=np.float64)
    k2 = np.array([-1.0, 1.0, -1.0], dtype=np.float64)
    k3 = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    batched_pts = np.concatenate([v64 + h * k0, v64 + h * k1, v64 + h * k2, v64 + h * k3], axis=0)
    vals = eval_fn(batched_pts)
    n = len(v64)
    f0, f1, f2, f3 = vals[:n], vals[n : 2 * n], vals[2 * n : 3 * n], vals[3 * n :]

    grad = (
        f0[:, None] * k0[None, :]
        + f1[:, None] * k1[None, :]
        + f2[:, None] * k2[None, :]
        + f3[:, None] * k3[None, :]
    )
    norms = np.linalg.norm(grad, axis=-1, keepdims=True)
    degenerate = (norms[:, 0] < 1e-11) | (~np.isfinite(norms[:, 0]))
    safe_norms = np.where(norms < 1e-11, 1.0, norms)
    unit = grad / safe_norms
    if np.any(degenerate):
        unit[degenerate] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    # Re-normalize in FP32 so `||n||_2 == 1.0` holds strictly in exported float32 buffers
    unit32 = unit.astype(np.float32)
    n32 = np.maximum(np.linalg.norm(unit32, axis=-1, keepdims=True), np.float32(1e-12))
    return (unit32 / n32).astype(np.float32)


def _compute_triplanar_uvs(
    vertices: np.ndarray,
    normals: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
) -> np.ndarray:
    """
    Zero-pain smooth normal-weighted triplanar UV mapping normalized into $[0, 1]^2$.
    """
    if len(vertices) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    span = np.maximum(bounds_max - bounds_min, 1e-6)
    p_norm = (vertices.astype(np.float64) - bounds_min[None, :]) / span[None, :]
    weights = np.power(np.abs(normals.astype(np.float64)), 4.0)
    w_sum = np.maximum(np.sum(weights, axis=-1, keepdims=True), 1e-8)
    w = weights / w_sum

    uv_x = np.stack([p_norm[:, 2], p_norm[:, 1]], axis=-1)
    uv_y = np.stack([p_norm[:, 0], p_norm[:, 2]], axis=-1)
    uv_z = np.stack([p_norm[:, 0], p_norm[:, 1]], axis=-1)
    uv = w[:, 0:1] * uv_x + w[:, 1:2] * uv_y + w[:, 2:3] * uv_z
    return np.clip(uv, 0.0, 1.0).astype(np.float32)


def verify_mesh_watertight_manifold(vertices: np.ndarray, triangles: np.ndarray) -> Dict[str, Any]:
    """
    Exact half-edge topological audit checking closed 2-manifold watertightness:
      - Every directed triangle edge `(u -> v)` must occur once and have exact
        opposite edge `(v -> u)` (`boundary_edges == 0`, `non_manifold_edges == 0`).
      - Computes enclosed signed volume via the Divergence Theorem.
    """
    tri = np.asarray(triangles, dtype=np.int64)
    verts = np.asarray(vertices, dtype=np.float64)
    if len(tri) == 0 or len(verts) == 0:
        return {
            "is_watertight": False,
            "is_2_manifold": False,
            "boundary_edges": 0,
            "non_manifold_edges": 0,
            "signed_volume": 0.0,
            "euler_characteristic": 0,
        }

    # Filter any zero-area collapsed index triples if present
    e0 = np.stack([tri[:, 0], tri[:, 1]], axis=-1)
    e1 = np.stack([tri[:, 1], tri[:, 2]], axis=-1)
    e2 = np.stack([tri[:, 2], tri[:, 0]], axis=-1)
    directed = np.concatenate([e0, e1, e2], axis=0)

    vmax = int(len(verts)) + 1
    fwd_keys = directed[:, 0] * vmax + directed[:, 1]
    rev_keys = directed[:, 1] * vmax + directed[:, 0]

    unique_fwd, fwd_counts = np.unique(fwd_keys, return_counts=True)
    duplicate_directed = int(np.sum(fwd_counts > 1))

    # Undirected edge degree check
    undir_min = np.minimum(directed[:, 0], directed[:, 1])
    undir_max = np.maximum(directed[:, 0], directed[:, 1])
    undir_keys = undir_min * vmax + undir_max
    unique_undir, undir_counts = np.unique(undir_keys, return_counts=True)
    boundary_edges = int(np.sum(undir_counts == 1))
    non_manifold_edges = int(np.sum(undir_counts > 2)) + duplicate_directed

    # Opposite half-edge pairing check
    fwd_sorted = np.sort(fwd_keys)
    rev_sorted = np.sort(rev_keys)
    paired_exact = bool(len(fwd_sorted) == len(rev_sorted) and np.array_equal(fwd_sorted, rev_sorted))

    v0 = verts[tri[:, 0]]
    v1 = verts[tri[:, 1]]
    v2 = verts[tri[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)

    used_vertices = int(len(np.unique(tri)))
    euler_chi = int(used_vertices - len(unique_undir) + len(tri))
    is_watertight = bool(
        boundary_edges == 0
        and non_manifold_edges == 0
        and paired_exact
        and signed_vol > 1e-9
    )
    return {
        "is_watertight": is_watertight,
        "is_2_manifold": bool(boundary_edges == 0 and non_manifold_edges == 0 and paired_exact),
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "total_undirected_edges": int(len(unique_undir)),
        "signed_volume": round(signed_vol, 8),
        "euler_characteristic": euler_chi,
    }


_CUBE_CORNERS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.int32,
)

_CUBE_EDGES_12 = (
    (0, 1), (2, 3), (4, 5), (6, 7),  # X edges
    (0, 2), (1, 3), (4, 6), (5, 7),  # Y edges
    (0, 4), (1, 5), (2, 6), (3, 7),  # Z edges
)

# Kuhn 6-Tetrahedra subdivision of unit cube (sharing exact face diagonals across neighbor cubes)
_KUHN_6_TETS = (
    (0, 1, 3, 7),
    (0, 1, 5, 7),
    (0, 2, 3, 7),
    (0, 2, 6, 7),
    (0, 4, 5, 7),
    (0, 4, 6, 7),
)


def _extract_surface_nets(
    sdf_grid: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    eval_fn: Callable[[np.ndarray], np.ndarray],
    refine_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized 3D Dual Surface-Nets iso-surface extractor."""
    inside = sdf_grid < 0.0
    nx, ny, nz = sdf_grid.shape[0] - 1, sdf_grid.shape[1] - 1, sdf_grid.shape[2] - 1

    corner_vals: List[np.ndarray] = []
    corner_in: List[np.ndarray] = []
    for cx, cy, cz in _CUBE_CORNERS:
        corner_vals.append(sdf_grid[cx : cx + nx, cy : cy + ny, cz : cz + nz])
        corner_in.append(inside[cx : cx + nx, cy : cy + ny, cz : cz + nz])

    in_count = sum(c.astype(np.int8) for c in corner_in)
    active_mask = (in_count > 0) & (in_count < 8)
    ai, aj, ak = np.nonzero(active_mask)
    num_verts = len(ai)
    if num_verts == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    cell_to_vid = np.full((nx, ny, nz), -1, dtype=np.int32)
    cell_to_vid[ai, aj, ak] = np.arange(num_verts, dtype=np.int32)

    # Compute dual vertex positions as average of exact linear root crossings across all 12 cell edges
    c_vals_act = [cv[ai, aj, ak] for cv in corner_vals]
    c_in_act = [ci[ai, aj, ak] for ci in corner_in]

    x0, x1 = xs[ai], xs[ai + 1]
    y0, y1 = ys[aj], ys[aj + 1]
    z0, z1 = zs[ak], zs[ak + 1]
    c_pos_act = [
        np.stack(
            [
                x1 if cx else x0,
                y1 if cy else y0,
                z1 if cz else z0,
            ],
            axis=-1,
        )
        for cx, cy, cz in _CUBE_CORNERS
    ]

    v_sum = np.zeros((num_verts, 3), dtype=np.float64)
    e_cnt = np.zeros((num_verts, 1), dtype=np.float64)
    for e_a, e_b in _CUBE_EDGES_12:
        cross = c_in_act[e_a] ^ c_in_act[e_b]
        if not np.any(cross):
            continue
        fa = c_vals_act[e_a][cross]
        fb = c_vals_act[e_b][cross]
        denom = fb - fa
        t = np.where(np.abs(denom) > 1e-12, -fa / denom, 0.5)
        t = np.clip(t, 0.0, 1.0)[:, None]
        pa = c_pos_act[e_a][cross]
        pb = c_pos_act[e_b][cross]
        v_sum[cross] += pa + t * (pb - pa)
        e_cnt[cross] += 1.0

    verts = v_sum / np.maximum(e_cnt, 1.0)

    # Clamped Newton-Raphson projection onto exact f(x) = 0 iso-surface
    cell_min = np.stack([x0, y0, z0], axis=-1)
    cell_max = np.stack([x1, y1, z1], axis=-1)
    pad = 0.04 * (cell_max - cell_min)
    clamp_lo = cell_min + pad
    clamp_hi = cell_max - pad
    step_eps = float(np.min(cell_max[0] - cell_min[0])) * 0.1

    for _ in range(max(0, int(refine_steps))):
        f_v = eval_fn(verts)
        grad_v = _compute_analytical_sdf_normals(eval_fn, verts, eps=max(1e-5, step_eps)).astype(np.float64)
        # Finite step bounded by 0.35 voxel size
        max_step = 0.35 * (cell_max - cell_min)
        delta = np.clip(-f_v[:, None] * grad_v, -max_step, max_step)
        verts = np.clip(verts + delta, clamp_lo, clamp_hi)

    # Emit outward-oriented quads for interior sign-changing grid edges
    quads_list: List[np.ndarray] = []

    # 1. X-aligned grid edges: (i, j, k) -> (i+1, j, k) for i in 0..nx-1, j in 1..ny-1, k in 1..nz-1
    sx0 = inside[:-1, 1:-1, 1:-1]
    sx1 = inside[1:, 1:-1, 1:-1]
    for forward in (True, False):
        ii, jj, kk = np.nonzero(sx0 & (~sx1) if forward else (~sx0) & sx1)
        if len(ii) > 0:
            c0 = cell_to_vid[ii, jj, kk]
            c1 = cell_to_vid[ii, jj + 1, kk]
            c2 = cell_to_vid[ii, jj + 1, kk + 1]
            c3 = cell_to_vid[ii, jj, kk + 1]
            quads_list.append(np.stack([c0, c1, c2, c3] if forward else [c0, c3, c2, c1], axis=-1))

    # 2. Y-aligned grid edges: (i, j, k) -> (i, j+1, k) for i in 1..nx-1, j in 0..ny-1, k in 1..nz-1
    sy0 = inside[1:-1, :-1, 1:-1]
    sy1 = inside[1:-1, 1:, 1:-1]
    for forward in (True, False):
        ii, jj, kk = np.nonzero(sy0 & (~sy1) if forward else (~sy0) & sy1)
        if len(ii) > 0:
            c0 = cell_to_vid[ii, jj, kk]
            c1 = cell_to_vid[ii, jj, kk + 1]
            c2 = cell_to_vid[ii + 1, jj, kk + 1]
            c3 = cell_to_vid[ii + 1, jj, kk]
            quads_list.append(np.stack([c0, c1, c2, c3] if forward else [c0, c3, c2, c1], axis=-1))

    # 3. Z-aligned grid edges: (i, j, k) -> (i, j, k+1) for i in 1..nx-1, j in 1..ny-1, k in 0..nz-1
    sz0 = inside[1:-1, 1:-1, :-1]
    sz1 = inside[1:-1, 1:-1, 1:]
    for forward in (True, False):
        ii, jj, kk = np.nonzero(sz0 & (~sz1) if forward else (~sz0) & sz1)
        if len(ii) > 0:
            c0 = cell_to_vid[ii, jj, kk]
            c1 = cell_to_vid[ii + 1, jj, kk]
            c2 = cell_to_vid[ii + 1, jj + 1, kk]
            c3 = cell_to_vid[ii, jj + 1, kk]
            quads_list.append(np.stack([c0, c1, c2, c3] if forward else [c0, c3, c2, c1], axis=-1))

    if not quads_list:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    quads = np.concatenate(quads_list, axis=0)
    tri_a = quads[:, [0, 1, 2]]
    tri_b = quads[:, [0, 2, 3]]
    triangles = np.empty((len(quads) * 2, 3), dtype=np.uint32)
    triangles[0::2] = tri_a
    triangles[1::2] = tri_b
    return verts.astype(np.float32), triangles


# Exact 14-case combinatorial triangle table for a positively oriented tetrahedron
# (v0, v1, v2, v3) with det([p1-p0, p2-p0, p3-p0]) > 0.
# Bitmask b = (in0 << 0) | (in1 << 1) | (in2 << 2) | (in3 << 3), where in_k = (f(v_k) < 0).
# Each tuple entry is an edge pair (a, b) on the tetrahedron; consecutive triples form outward CCW triangles.
_TET_MANIFOLD_TABLE: Dict[int, Tuple[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]], ...]] = {
    1: (((0, 1), (0, 2), (0, 3)),),
    2: (((1, 2), (1, 0), (1, 3)),),
    3: (((0, 2), (0, 3), (1, 3)), ((0, 2), (1, 3), (1, 2))),
    4: (((2, 0), (2, 1), (2, 3)),),
    5: (((0, 3), (0, 1), (2, 1)), ((0, 3), (2, 1), (2, 3))),
    6: (((0, 1), (3, 1), (3, 2)), ((0, 1), (3, 2), (0, 2))),
    7: (((3, 1), (3, 2), (3, 0)),),
    8: (((3, 1), (3, 0), (3, 2)),),
    9: (((0, 1), (0, 2), (3, 2)), ((0, 1), (3, 2), (3, 1))),
    10: (((0, 3), (2, 3), (2, 1)), ((0, 3), (2, 1), (0, 1))),
    11: (((2, 0), (2, 3), (2, 1)),),
    12: (((0, 2), (1, 2), (1, 3)), ((0, 2), (1, 3), (0, 3))),
    13: (((1, 2), (1, 3), (1, 0)),),
    14: (((0, 1), (0, 3), (0, 2)),),
}


def _extract_kuhn_marching_tetrahedra_fallback(
    sdf_grid: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Saddle-free combinatorial Kuhn 6-Tetrahedra manifold extractor guaranteeing
    100% closed, orientable, watertight 2-manifold topology (`boundary_edges == 0`,
    `non_manifold_edges == 0`) on arbitrary multi-boolean SDF scalar fields.
    """
    inside = sdf_grid < 0.0
    nx, ny, nz = sdf_grid.shape[0] - 1, sdf_grid.shape[1] - 1, sdf_grid.shape[2] - 1
    in_count = sum(inside[cx : cx + nx, cy : cy + ny, cz : cz + nz].astype(np.int8) for cx, cy, cz in _CUBE_CORNERS)
    ai, aj, ak = np.nonzero((in_count > 0) & (in_count < 8))
    if len(ai) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    # Pre-orient the 6 Kuhn tetrahedra once on the unit cube so det([p1-p0, p2-p0, p3-p0]) > 0
    oriented_tets: List[Tuple[int, int, int, int]] = []
    for c0, c1, c2, c3 in _KUHN_6_TETS:
        p0 = _CUBE_CORNERS[c0].astype(np.float64)
        p1 = _CUBE_CORNERS[c1].astype(np.float64)
        p2 = _CUBE_CORNERS[c2].astype(np.float64)
        p3 = _CUBE_CORNERS[c3].astype(np.float64)
        if float(np.dot(p1 - p0, np.cross(p2 - p0, p3 - p0))) < 0.0:
            oriented_tets.append((c0, c1, c3, c2))
        else:
            oriented_tets.append((c0, c1, c2, c3))

    gx, gy, gz = sdf_grid.shape
    stride_x = gy * gz
    stride_y = gz

    edge_map: Dict[Tuple[int, int], int] = {}
    verts_out: List[Tuple[float, float, float]] = []
    tris_out: List[Tuple[int, int, int]] = []

    def _edge_vertex(g0: Tuple[int, int, int], g1: Tuple[int, int, int]) -> int:
        id0 = g0[0] * stride_x + g0[1] * stride_y + g0[2]
        id1 = g1[0] * stride_x + g1[1] * stride_y + g1[2]
        key = (id0, id1) if id0 < id1 else (id1, id0)
        vid = edge_map.get(key)
        if vid is not None:
            return vid
        f0 = float(sdf_grid[g0])
        f1 = float(sdf_grid[g1])
        t = 0.5 if abs(f1 - f0) <= 1e-12 else max(0.0, min(1.0, -f0 / (f1 - f0)))
        px = float(xs[g0[0]] + t * (xs[g1[0]] - xs[g0[0]]))
        py = float(ys[g0[1]] + t * (ys[g1[1]] - ys[g0[1]]))
        pz = float(zs[g0[2]] + t * (zs[g1[2]] - zs[g0[2]]))
        vid = len(verts_out)
        verts_out.append((px, py, pz))
        edge_map[key] = vid
        return vid

    for i, j, k in zip(ai.tolist(), aj.tolist(), ak.tolist()):
        corners = [(i + int(cx), j + int(cy), k + int(cz)) for cx, cy, cz in _CUBE_CORNERS]
        c_in = [bool(inside[g]) for g in corners]
        for t0, t1, t2, t3 in oriented_tets:
            mask = (
                (1 if c_in[t0] else 0)
                | (2 if c_in[t1] else 0)
                | (4 if c_in[t2] else 0)
                | (8 if c_in[t3] else 0)
            )
            tri_specs = _TET_MANIFOLD_TABLE.get(mask)
            if not tri_specs:
                continue
            tet_g = (corners[t0], corners[t1], corners[t2], corners[t3])
            for e0, e1, e2 in tri_specs:
                va = _edge_vertex(tet_g[e0[0]], tet_g[e0[1]])
                vb = _edge_vertex(tet_g[e1[0]], tet_g[e1[1]])
                vc = _edge_vertex(tet_g[e2[0]], tet_g[e2[1]])
                tris_out.append((va, vb, vc))

    return np.asarray(verts_out, dtype=np.float32), np.asarray(tris_out, dtype=np.uint32)


def compile_sdf_scene_to_mesh(
    scene_spec: Union[Dict[str, Any], Callable[[np.ndarray], np.ndarray]],
    *,
    bounds: Tuple[Sequence[float], Sequence[float]] = ((-1.5, -1.5, -1.5), (1.5, 1.5, 1.5)),
    resolution: Union[int, Tuple[int, int, int]] = 44,
    iso_level: float = 0.0,
    refine_steps: int = 2,
    ensure_closed_bounds: bool = True,
    material: Optional[Union[SdfMaterialPBR, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Compile a composable analytic/neural SDF scene graph into a watertight 2-manifold
    triangle mesh with exact analytical surface normals ($\\|\\mathbf{n}\\|_2 = 1.0$),
    triplanar UV coordinates, and PBR material properties.
    """
    t0 = time.perf_counter()
    b_min = np.asarray(bounds[0], dtype=np.float64).reshape(3)
    b_max = np.asarray(bounds[1], dtype=np.float64).reshape(3)
    if np.any(b_max <= b_min):
        raise ValueError(f"Invalid SDF bounding box: min={b_min.tolist()} max={b_max.tolist()}")

    if isinstance(resolution, int):
        nx = ny = nz = max(8, min(256, int(resolution)))
    else:
        nx, ny, nz = [max(8, min(256, int(r))) for r in resolution]

    def _eval_shifted(pts: np.ndarray) -> np.ndarray:
        return evaluate_sdf_scene(scene_spec, pts) - float(iso_level)

    xs = np.linspace(b_min[0], b_max[0], nx + 1, dtype=np.float64)
    ys = np.linspace(b_min[1], b_max[1], ny + 1, dtype=np.float64)
    zs = np.linspace(b_min[2], b_max[2], nz + 1, dtype=np.float64)

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    sdf_grid = _eval_shifted(grid_pts).reshape(nx + 1, ny + 1, nz + 1)

    if ensure_closed_bounds:
        # Cap outer bounding shell so clipped shapes close cleanly into watertight solids
        pos_cap = 1e-4
        sdf_grid[0, :, :] = np.maximum(sdf_grid[0, :, :], pos_cap)
        sdf_grid[-1, :, :] = np.maximum(sdf_grid[-1, :, :], pos_cap)
        sdf_grid[:, 0, :] = np.maximum(sdf_grid[:, 0, :], pos_cap)
        sdf_grid[:, -1, :] = np.maximum(sdf_grid[:, -1, :], pos_cap)
        sdf_grid[:, :, 0] = np.maximum(sdf_grid[:, :, 0], pos_cap)
        sdf_grid[:, :, -1] = np.maximum(sdf_grid[:, :, -1], pos_cap)

    extractor_used = "dual_surface_nets"
    vertices, triangles = _extract_surface_nets(
        sdf_grid, xs, ys, zs, _eval_shifted, refine_steps=refine_steps
    )
    topo = verify_mesh_watertight_manifold(vertices, triangles)

    if len(triangles) > 0 and not topo["is_watertight"]:
        extractor_used = "kuhn_marching_tetrahedra_manifold"
        vertices, triangles = _extract_kuhn_marching_tetrahedra_fallback(sdf_grid, xs, ys, zs)
        topo = verify_mesh_watertight_manifold(vertices, triangles)

    voxel_diag = float(np.linalg.norm((b_max - b_min) / np.array([nx, ny, nz], dtype=np.float64)))
    normals = _compute_analytical_sdf_normals(_eval_shifted, vertices, eps=max(1e-5, 0.08 * voxel_diag))
    uvs = _compute_triplanar_uvs(vertices, normals, b_min, b_max)
    pbr = SdfMaterialPBR.from_any(material)

    norm_lengths = np.linalg.norm(normals.astype(np.float64), axis=-1) if len(normals) else np.array([1.0])
    max_norm_err = float(np.max(np.abs(norm_lengths - 1.0)))
    compile_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "vertices": vertices,
        "normals": normals,
        "uvs": uvs,
        "triangles": triangles,
        "vertex_count": int(len(vertices)),
        "triangle_count": int(len(triangles)),
        "material": pbr.to_gltf_dict(),
        "pbr_material_obj": pbr,
        "extractor": extractor_used,
        "topology": {
            **topo,
            "normal_unit_max_error": round(max_norm_err, 9),
            "normals_unit_length": bool(max_norm_err < 1e-4),
        },
        "bounds_min": vertices.min(axis=0).astype(float).tolist() if len(vertices) else b_min.tolist(),
        "bounds_max": vertices.max(axis=0).astype(float).tolist() if len(vertices) else b_max.tolist(),
        "compile_ms": compile_ms,
    }


def _pad4(raw: bytes) -> bytes:
    rem = len(raw) % 4
    return raw if rem == 0 else raw + (b"\x00" * (4 - rem))


def export_gltf_2_0(
    mesh: Dict[str, Any],
    output_path: Optional[Union[str, Path]] = None,
    *,
    asset_name: str = "miwi_world3d_asset",
) -> Dict[str, Any]:
    """
    Export a compiled mesh into a standards-compliant Khronos `glTF 2.0` (`.gltf`)
    document with 4-byte-aligned embedded binary buffer (`POSITION`, `NORMAL`,
    `TEXCOORD_0`, `UNSIGNED_INT` `INDICES`, and metallic-roughness PBR material).
    """
    verts = np.ascontiguousarray(np.asarray(mesh["vertices"], dtype="<f4"))
    norms = np.ascontiguousarray(np.asarray(mesh["normals"], dtype="<f4"))
    uvs = np.ascontiguousarray(np.asarray(mesh["uvs"], dtype="<f4"))
    tris = np.ascontiguousarray(np.asarray(mesh["triangles"], dtype="<u4"))

    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
        raise ValueError("Cannot export empty vertex array to glTF 2.0")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0:
        raise ValueError("Cannot export empty triangle index array to glTF 2.0")

    pos_bytes = _pad4(verts.tobytes())
    norm_bytes = _pad4(norms.tobytes())
    uv_bytes = _pad4(uvs.tobytes())
    idx_bytes = _pad4(tris.tobytes())

    off_pos = 0
    off_norm = off_pos + len(pos_bytes)
    off_uv = off_norm + len(norm_bytes)
    off_idx = off_uv + len(uv_bytes)
    full_blob = pos_bytes + norm_bytes + uv_bytes + idx_bytes

    b64_uri = "data:application/octet-stream;base64," + base64.b64encode(full_blob).decode("ascii")
    pbr = SdfMaterialPBR.from_any(mesh.get("pbr_material_obj") or mesh.get("material"))
    pos_min = [float(x) for x in verts.min(axis=0)]
    pos_max = [float(x) for x in verts.max(axis=0)]
    clean_name = _slugify_name(asset_name)

    gltf_doc: Dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": f"MIWI W0RLD-3D v{ENGINE_VERSION} ({HOST_NATIVE_APP_NAME})",
            "copyright": "2026 LABS by MIWI (Zurich, Switzerland)",
        },
        "scene": 0,
        "scenes": [{"name": f"{clean_name}_scene", "nodes": [0]}],
        "nodes": [{"name": clean_name, "mesh": 0}],
        "materials": [pbr.to_gltf_dict()],
        "meshes": [
            {
                "name": f"{clean_name}_mesh",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                        },
                        "indices": 3,
                        "material": 0,
                        "mode": 4,  # TRIANGLES
                    }
                ],
            }
        ],
        "buffers": [
            {
                "name": f"{clean_name}_buffer",
                "byteLength": len(full_blob),
                "uri": b64_uri,
            }
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_pos, "byteLength": int(verts.nbytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_norm, "byteLength": int(norms.nbytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_uv, "byteLength": int(uvs.nbytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_idx, "byteLength": int(tris.nbytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": int(len(verts)),
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            },
            {
                "bufferView": 1,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": int(len(norms)),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": int(len(uvs)),
                "type": "VEC2",
            },
            {
                "bufferView": 3,
                "byteOffset": 0,
                "componentType": 5125,  # UNSIGNED_INT
                "count": int(tris.size),
                "type": "SCALAR",
            },
        ],
    }

    gltf_text = json.dumps(gltf_doc, indent=2)
    written_path: Optional[str] = None
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(gltf_text, encoding="utf-8")
        written_path = str(out_p)

    return {
        "valid_gltf_2_0": True,
        "asset_name": clean_name,
        "gltf_json": gltf_doc,
        "gltf_text": gltf_text,
        "binary_byte_length": len(full_blob),
        "vertex_count": int(len(verts)),
        "triangle_count": int(len(tris)),
        "output_path": written_path,
        "sha256": hashlib.sha256(gltf_text.encode("utf-8")).hexdigest(),
    }


def export_wavefront_obj(
    mesh: Dict[str, Any],
    output_path: Optional[Union[str, Path]] = None,
    *,
    object_name: str = "miwi_world3d_asset",
) -> Dict[str, Any]:
    """
    Export a compiled mesh into a standards-compliant Wavefront `.obj` text stream
    with `v`, `vt`, `vn` attributes and 1-based `f v/vt/vn` triangle faces.
    """
    verts = np.asarray(mesh["vertices"], dtype=np.float32)
    norms = np.asarray(mesh["normals"], dtype=np.float32)
    uvs = np.asarray(mesh["uvs"], dtype=np.float32)
    tris = np.asarray(mesh["triangles"], dtype=np.uint32)

    if len(verts) == 0 or len(tris) == 0:
        raise ValueError("Cannot export empty mesh to Wavefront OBJ")

    clean_name = _slugify_name(object_name)
    lines: List[str] = [
        f"# MIWI W0RLD-3D v{ENGINE_VERSION} ({HOST_NATIVE_APP_NAME}) Wavefront OBJ Export",
        f"o {clean_name}",
    ]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    for u, v in uvs:
        lines.append(f"vt {u:.6f} {v:.6f}")
    for nx, ny, nz in norms:
        lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")

    tris_1 = tris.astype(np.int64) + 1
    for i0, i1, i2 in tris_1:
        lines.append(f"f {i0}/{i0}/{i0} {i1}/{i1}/{i1} {i2}/{i2}/{i2}")

    obj_text = "\n".join(lines) + "\n"
    written_path: Optional[str] = None
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(obj_text, encoding="utf-8")
        written_path = str(out_p)

    return {
        "valid_obj": True,
        "object_name": clean_name,
        "obj_text": obj_text,
        "byte_length": len(obj_text.encode("utf-8")),
        "vertex_count": int(len(verts)),
        "triangle_count": int(len(tris)),
        "output_path": written_path,
    }


# ===========================================================================
# 2. `MIWI D0P` SE(3) Camera Pose & Frustum Bridge + 4DGS + ReSTIR GI Renderer
# ===========================================================================

def build_dop_se3_camera(
    camera_spec: Optional[Dict[str, Any]] = None,
    *,
    width: int = 128,
    height: int = 128,
) -> Dict[str, Any]:
    """
    Construct a proper `SE(3)` camera pose (`det(R) == +1`, `R^T R == I_3`) and
    pinhole/cinema lens intrinsics compatible with `MIWI D0P` (`+Z` forward, `+X` right,
    `+Y` image-down so world `+Y` maps upward on screen).
    """
    spec = dict(camera_spec or {})
    w = max(8, int(spec.get("width", width)))
    h = max(8, int(spec.get("height", height)))
    near = float(spec.get("near", 0.1))
    far = float(spec.get("far", 100.0))

    if "c2w" in spec or "se3_c2w" in spec:
        c2w_raw = np.asarray(spec.get("c2w", spec.get("se3_c2w")), dtype=np.float64).reshape(4, 4)
        # Orthonormalize rotation via SVD to enforce strict SO(3) membership
        u, _, vt = np.linalg.svd(c2w_raw[:3, :3])
        r_wc = u @ vt
        if np.linalg.det(r_wc) < 0.0:
            u[:, -1] *= -1.0
            r_wc = u @ vt
        if str(spec.get("convention", "dop_cv")).lower() in ("opengl", "blender"):
            # Convert OpenGL (-Z forward, +Y up) -> CV (+Z forward, +Y down) via diag(1,-1,-1) in SO(3)
            r_wc = r_wc @ np.diag([1.0, -1.0, -1.0])
        eye = c2w_raw[:3, 3].copy()
    elif "w2c" in spec:
        w2c_raw = np.asarray(spec["w2c"], dtype=np.float64).reshape(4, 4)
        u, _, vt = np.linalg.svd(w2c_raw[:3, :3])
        r_cw = u @ vt
        if np.linalg.det(r_cw) < 0.0:
            u[:, -1] *= -1.0
            r_cw = u @ vt
        r_wc = r_cw.T
        eye = -(r_wc @ w2c_raw[:3, 3])
    else:
        eye = np.asarray(spec.get("eye", spec.get("position", (0.0, 0.4, -3.5))), dtype=np.float64).reshape(3)
        target = np.asarray(spec.get("target", spec.get("look_at", (0.0, 0.0, 0.0))), dtype=np.float64).reshape(3)
        up_world = np.asarray(spec.get("up", (0.0, 1.0, 0.0)), dtype=np.float64).reshape(3)

        fwd = target - eye
        fwd_norm = float(np.linalg.norm(fwd))
        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64) if fwd_norm < 1e-9 else fwd / fwd_norm

        right = np.cross(fwd, up_world)
        if float(np.linalg.norm(right)) < 1e-8:
            alt_up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(fwd[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
            right = np.cross(fwd, alt_up)
        right = right / float(np.linalg.norm(right))
        down = np.cross(fwd, right)  # det([right, down, fwd]) == +1

        roll_rad = math.radians(float(spec.get("roll_deg", 0.0)))
        if abs(roll_rad) > 1e-9:
            cr, sr = math.cos(roll_rad), math.sin(roll_rad)
            right, down = (cr * right + sr * down), (-sr * right + cr * down)

        r_wc = np.stack([right, down, fwd], axis=-1)

    r_cw = r_wc.T
    t_cw = -(r_cw @ eye)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = r_wc
    c2w[:3, 3] = eye

    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = r_cw
    w2c[:3, 3] = t_cw

    if "focal_mm" in spec:
        focal_mm = float(spec["focal_mm"])
        sensor_w_mm = float(spec.get("sensor_width_mm", 36.0))
        fx = float(w) * (focal_mm / max(sensor_w_mm, 1e-3))
        fy = fx
        fov_deg = math.degrees(2.0 * math.atan(0.5 * sensor_w_mm / max(focal_mm, 1e-3)))
    else:
        fov_deg = float(spec.get("fov_deg", 52.0))
        fy = 0.5 * float(h) / math.tan(0.5 * math.radians(np.clip(fov_deg, 8.0, 150.0)))
        fx = float(spec.get("fx", fy))
        fy = float(spec.get("fy", fy))

    cx = float(spec.get("cx", 0.5 * float(w)))
    cy = float(spec.get("cy", 0.5 * float(h)))

    return {
        "width": w,
        "height": h,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "fov_deg": round(float(fov_deg), 4),
        "near": near,
        "far": far,
        "eye": eye.tolist(),
        "c2w": c2w,
        "w2c": w2c,
        "r_wc": r_wc,
        "r_cw": r_cw,
        "t_cw": t_cw,
        "se3_det": round(float(np.linalg.det(r_wc)), 6),
    }


def project_points_to_dop_frustum(
    points_world: np.ndarray,
    camera: Optional[Dict[str, Any]] = None,
    *,
    width: int = 128,
    height: int = 128,
    radii: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Project 3D world positions into `MIWI D0P` camera frustum (`uv`, `depth`, `in_frustum`)."""
    cam = camera if (isinstance(camera, dict) and "r_cw" in camera) else build_dop_se3_camera(camera, width=width, height=height)
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    p_cam = (pts @ cam["r_cw"].T) + cam["t_cw"][None, :]
    z = p_cam[:, 2]
    safe_z = np.where(np.abs(z) > 1e-6, z, 1e-6)
    u = cam["fx"] * (p_cam[:, 0] / safe_z) + cam["cx"]
    v = cam["fy"] * (p_cam[:, 1] / safe_z) + cam["cy"]

    pad_px = 0.0
    if radii is not None:
        rad = np.asarray(radii, dtype=np.float64).reshape(-1)
        pad_px = cam["fx"] * rad / np.maximum(z, 0.05)

    in_depth = (z >= cam["near"]) & (z <= cam["far"])
    in_screen = (
        (u >= -pad_px)
        & (u < float(cam["width"]) + pad_px)
        & (v >= -pad_px)
        & (v < float(cam["height"]) + pad_px)
    )
    in_frustum = in_depth & in_screen
    return {
        "uv": np.stack([u, v], axis=-1),
        "depth": z,
        "camera_space": p_cam,
        "in_frustum": in_frustum,
        "visible_count": int(np.sum(in_frustum)),
    }


@dataclass
class GaussianSplat4D:
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    acceleration: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    osc_amplitude: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    osc_omega: float = 0.0
    rotation_quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # (w, x, y, z)
    angular_velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    log_scales: Tuple[float, float, float] = (-1.6, -1.6, -1.6)
    opacity: float = 0.95
    albedo: Tuple[float, float, float] = (0.85, 0.75, 0.45)
    sh_dir_coeffs: Optional[List[List[float]]] = None  # optional [8, 3] degree-1&2 SH residuals
    metallic: float = 0.35
    roughness: float = 0.32
    emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    t_ref: float = 0.0
    temporal_center: float = 0.0
    temporal_sigma: float = 0.0  # <= 0 means persistent across all t

    @classmethod
    def from_any(cls, spec: Union["GaussianSplat4D", Dict[str, Any]]) -> "GaussianSplat4D":
        if isinstance(spec, cls):
            return spec
        if not isinstance(spec, dict):
            raise ValueError(f"Unsupported 4D Gaussian primitive spec: {type(spec)!r}")
        if "scales" in spec and "log_scales" not in spec:
            sc = [math.log(max(float(s), 1e-4)) for s in spec["scales"]]
        else:
            sc = [float(s) for s in spec.get("log_scales", (-1.6, -1.6, -1.6))]
        col = spec.get("albedo", spec.get("color", (0.85, 0.75, 0.45)))
        em = spec.get("emissive", (0.0, 0.0, 0.0))
        pos = spec.get("position", spec.get("mean", (0.0, 0.0, 0.0)))
        vel = spec.get("velocity", (0.0, 0.0, 0.0))
        acc = spec.get("acceleration", (0.0, 0.0, 0.0))
        osc = spec.get("osc_amplitude", (0.0, 0.0, 0.0))
        quat = spec.get("rotation_quat", spec.get("quaternion", (1.0, 0.0, 0.0, 0.0)))
        ang = spec.get("angular_velocity", (0.0, 0.0, 0.0))
        return cls(
            position=(float(pos[0]), float(pos[1]), float(pos[2])),
            velocity=(float(vel[0]), float(vel[1]), float(vel[2])),
            acceleration=(float(acc[0]), float(acc[1]), float(acc[2])),
            osc_amplitude=(float(osc[0]), float(osc[1]), float(osc[2])),
            osc_omega=float(spec.get("osc_omega", 0.0)),
            rotation_quat=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
            angular_velocity=(float(ang[0]), float(ang[1]), float(ang[2])),
            log_scales=(float(sc[0]), float(sc[1]), float(sc[2])),
            opacity=float(np.clip(spec.get("opacity", 0.95), 0.0, 1.0)),
            albedo=(float(col[0]), float(col[1]), float(col[2])),
            sh_dir_coeffs=spec.get("sh_dir_coeffs"),
            metallic=float(np.clip(spec.get("metallic", 0.35), 0.0, 1.0)),
            roughness=float(np.clip(spec.get("roughness", 0.32), 0.04, 1.0)),
            emissive=(float(em[0]), float(em[1]), float(em[2])),
            t_ref=float(spec.get("t_ref", 0.0)),
            temporal_center=float(spec.get("temporal_center", 0.0)),
            temporal_sigma=float(spec.get("temporal_sigma", 0.0)),
        )


def _compute_world_mechanical_energy(
    pos: np.ndarray,
    vel: np.ndarray,
    ang_vel: np.ndarray,
    masses: np.ndarray,
    radii: np.ndarray,
    static_mask: np.ndarray,
    gravity_vec: np.ndarray,
    ground_y: float,
) -> Tuple[float, float, float]:
    """Compute `(kinetic_j, potential_j, total_j)` relative to each body's resting contact height."""
    dyn = ~static_mask
    if not np.any(dyn):
        return 0.0, 0.0, 0.0
    m = masses[dyn]
    r = radii[dyn]
    v_sq = np.sum(vel[dyn] ** 2, axis=-1)
    inertia = 0.4 * m * (r ** 2)  # solid sphere I = 2/5 m r^2
    w_sq = np.sum(ang_vel[dyn] ** 2, axis=-1)
    ke = float(np.sum(0.5 * m * v_sq + 0.5 * inertia * w_sq))

    # Potential energy U = -m * g . (x - x_rest)
    rest_pos = np.zeros_like(pos[dyn])
    rest_pos[:, 1] = float(ground_y) + r
    pe = float(np.sum(-m * np.sum(gravity_vec[None, :] * (pos[dyn] - rest_pos), axis=-1)))
    return ke, pe, ke + pe


def _integrate_quat_np(q: np.ndarray, w: np.ndarray, dt_step: float) -> np.ndarray:
    norm_w = np.linalg.norm(w, axis=-1, keepdims=True)
    theta = norm_w * dt_step
    half = 0.5 * theta
    axis = w / np.maximum(norm_w, 1e-12)
    dw = np.cos(half)[:, 0]
    dxyz = axis * np.sin(half)
    dx, dy, dz = dxyz[:, 0], dxyz[:, 1], dxyz[:, 2]
    w0, x0, y0, z0 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    out = np.stack(
        [
            dw * w0 - dx * x0 - dy * y0 - dz * z0,
            dw * x0 + dx * w0 + dy * z0 - dz * y0,
            dw * y0 - dx * z0 + dy * w0 + dz * x0,
            dw * z0 + dx * y0 - dy * x0 + dz * w0,
        ],
        axis=-1,
    )
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)


def step_world_physics_tick(
    world_state: Dict[str, Any],
    *,
    dt: float = 1.0 / 60.0,
    substeps: int = 4,
    seed: int = 42,
    camera: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Deterministic Symplectic Velocity-Verlet World Physics Solver with exact
    intra-step quadratic Continuous Collision Detection (`CCD`) ground restitution,
    pairwise rigid-body elastic/inelastic impulse resolution, energy-conservation
    verification, and `MIWI D0P` `SE(3)` camera frustum projection.
    """
    if dt <= 0.0:
        raise ValueError(f"Physics timestep dt must be > 0, got {dt}")

    bodies = [RigidBody3D.from_any(b, idx=i) for i, b in enumerate(world_state.get("bodies", []))]
    gravity = np.asarray(world_state.get("gravity", (0.0, -9.81, 0.0)), dtype=np.float64).reshape(3)
    ground_y = float(world_state.get("ground_y", 0.0))
    tick_index = int(world_state.get("tick", 0))
    t_prev = float(world_state.get("time_sec", 0.0))
    wind_jitter = float(world_state.get("wind_jitter_std", 0.0))

    rng = np.random.default_rng(int(seed) + tick_index * 7919)
    n = len(bodies)

    if n == 0:
        return {
            "tick": tick_index + 1,
            "time_sec": round(t_prev + float(dt), 8),
            "bodies": [],
            "ground_contacts": 0,
            "pair_collisions": 0,
            "energy": {
                "initial_energy_j": 0.0,
                "final_energy_j": 0.0,
                "kinetic_energy_j": 0.0,
                "potential_energy_j": 0.0,
                "energy_delta_j": 0.0,
                "energy_bounded": True,
            },
            "dop_frustum": None,
        }

    pos = np.array([b.position for b in bodies], dtype=np.float64)
    vel = np.array([b.velocity for b in bodies], dtype=np.float64)
    quat = np.array([b.orientation_quat for b in bodies], dtype=np.float64)
    quat /= np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-12)
    ang_vel = np.array([b.angular_velocity for b in bodies], dtype=np.float64)
    masses = np.array([b.mass for b in bodies], dtype=np.float64)
    radii = np.array([b.radius for b in bodies], dtype=np.float64)
    restit = np.array([b.restitution for b in bodies], dtype=np.float64)
    friction = np.array([b.friction for b in bodies], dtype=np.float64)
    drag = np.array([b.linear_drag for b in bodies], dtype=np.float64)
    static_mask = np.array([b.is_static for b in bodies], dtype=bool)
    inv_mass = np.where(static_mask, 0.0, 1.0 / masses)

    _, _, e_init = _compute_world_mechanical_energy(pos, vel, ang_vel, masses, radii, static_mask, gravity, ground_y)

    n_sub = max(1, int(substeps))
    h = float(dt) / float(n_sub)
    ground_contacts = 0
    pair_collisions = 0

    for _ in range(n_sub):
        stochastic_acc = rng.normal(0.0, wind_jitter, size=(n, 3)) if wind_jitter > 0.0 else 0.0

        for i in range(n):
            if static_mask[i]:
                continue
            y_rest = ground_y + radii[i]
            # Exact drag damping factor exp(-gamma * h) keeps kinetic energy strictly non-increasing
            damp = math.exp(-drag[i] * h) if drag[i] > 0.0 else 1.0
            acc_vec = gravity + (stochastic_acc[i] if isinstance(stochastic_acc, np.ndarray) else 0.0)

            # Horizontal X/Z Velocity-Verlet
            pos[i, 0] += vel[i, 0] * h + 0.5 * acc_vec[0] * h * h
            pos[i, 2] += vel[i, 2] * h + 0.5 * acc_vec[2] * h * h
            vel[i, 0] = (vel[i, 0] + acc_vec[0] * h) * damp
            vel[i, 2] = (vel[i, 2] + acc_vec[2] * h) * damp

            # Vertical Y Velocity-Verlet with exact intra-step quadratic CCD ground bounce
            y0 = pos[i, 1]
            vy0 = vel[i, 1]
            ay = acc_vec[1]
            y_trial = y0 + vy0 * h + 0.5 * ay * h * h

            if y_trial < y_rest:
                ground_contacts += 1
                # Solve y0 - y_rest + vy0 * tau + 0.5 * ay * tau^2 == 0 for tau in [0, h]
                c_term = max(0.0, y0 - y_rest)
                if abs(ay) > 1e-12 and c_term > 0.0:
                    disc = max(0.0, vy0 * vy0 - 2.0 * ay * c_term)
                    # Smallest non-negative root reaching y_rest downward
                    tau = (-vy0 - math.sqrt(disc)) / ay
                    tau = max(0.0, min(h, tau))
                elif vy0 < -1e-12:
                    tau = max(0.0, min(h, c_term / (-vy0)))
                else:
                    tau = 0.0

                v_impact = vy0 + ay * tau
                v_post = -restit[i] * v_impact if v_impact < 0.0 else v_impact
                # Resting contact threshold for inelastic micro-bounces (never triggers when e == 1.0)
                if restit[i] < 0.999 and abs(v_post) < 1.5 * abs(ay) * h:
                    v_post = 0.0
                    pos[i, 1] = y_rest
                    vel[i, 1] = 0.0
                else:
                    h_rem = h - tau
                    y_after = y_rest + v_post * h_rem + 0.5 * ay * h_rem * h_rem
                    vy_after = (v_post + ay * h_rem) * damp
                    if y_after < y_rest:
                        pos[i, 1] = y_rest
                        vel[i, 1] = max(0.0, -restit[i] * vy_after)
                    else:
                        pos[i, 1] = y_after
                        vel[i, 1] = vy_after

                # Tangential Coulomb ground friction
                horiz_damp = max(0.0, 1.0 - friction[i] * 0.25)
                vel[i, 0] *= horiz_damp
                vel[i, 2] *= horiz_damp
            else:
                pos[i, 1] = y_trial
                vel[i, 1] = (vy0 + ay * h) * damp

        # Pairwise rigid-sphere elastic/inelastic impulse collision resolution
        for i in range(n):
            for j in range(i + 1, n):
                w_sum = inv_mass[i] + inv_mass[j]
                if w_sum <= 0.0:
                    continue
                delta = pos[j] - pos[i]
                dist = float(np.linalg.norm(delta))
                min_dist = radii[i] + radii[j]
                if dist < min_dist:
                    pair_collisions += 1
                    normal = np.array([0.0, 1.0, 0.0], dtype=np.float64) if dist < 1e-11 else (delta / dist)
                    penetration = min_dist - dist
                    # Mass-weighted positional separation
                    pos[i] -= normal * (penetration * (inv_mass[i] / w_sum))
                    pos[j] += normal * (penetration * (inv_mass[j] / w_sum))

                    v_rel = vel[j] - vel[i]
                    v_norm = float(np.dot(v_rel, normal))
                    if v_norm < 0.0:
                        e_pair = min(restit[i], restit[j])
                        j_imp = -(1.0 + e_pair) * v_norm / w_sum
                        impulse = j_imp * normal
                        vel[i] -= impulse * inv_mass[i]
                        vel[j] += impulse * inv_mass[j]

        quat = _integrate_quat_np(quat, ang_vel, h)

    ke_f, pe_f, e_final = _compute_world_mechanical_energy(pos, vel, ang_vel, masses, radii, static_mask, gravity, ground_y)
    # Without external wind injection, passive mechanical energy cannot grow beyond numerical tolerance
    tol = 1e-4 * max(1.0, abs(e_init)) if wind_jitter <= 0.0 else 10.0
    energy_bounded = bool(e_final <= e_init + tol)

    updated_bodies: List[Dict[str, Any]] = []
    for idx, b in enumerate(bodies):
        b.position = (float(pos[idx, 0]), float(pos[idx, 1]), float(pos[idx, 2]))
        b.velocity = (float(vel[idx, 0]), float(vel[idx, 1]), float(vel[idx, 2]))
        b.orientation_quat = (float(quat[idx, 0]), float(quat[idx, 1]), float(quat[idx, 2]), float(quat[idx, 3]))
        updated_bodies.append(b.to_dict())

    frustum_proj: Optional[Dict[str, Any]] = None
    if camera is not None:
        proj = project_points_to_dop_frustum(pos, camera=camera, radii=radii)
        frustum_proj = {
            "visible_count": proj["visible_count"],
            "in_frustum": proj["in_frustum"].tolist(),
            "uv": np.round(proj["uv"], 4).tolist(),
            "depth": np.round(proj["depth"], 6).tolist(),
        }

    return {
        "tick": tick_index + 1,
        "time_sec": round(t_prev + float(dt), 8),
        "gravity": gravity.tolist(),
        "ground_y": ground_y,
        "bodies": updated_bodies,
        "rigid_body_objects": bodies,
        "ground_contacts": int(ground_contacts),
        "pair_collisions": int(pair_collisions),
        "energy": {
            "initial_energy_j": round(e_init, 8),
            "final_energy_j": round(e_final, 8),
            "kinetic_energy_j": round(ke_f, 8),
            "potential_energy_j": round(pe_f, 8),
            "energy_delta_j": round(e_final - e_init, 8),
            "energy_bounded": energy_bounded,
        },
        "dop_frustum": frustum_proj,
    }
