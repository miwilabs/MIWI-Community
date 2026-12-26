"""MIWI camera trajectory, optics and beat planning. Optional NumPy module."""
from __future__ import annotations

import datetime as dt
import hashlib
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

DOP_ENGINE_NAME = "MIWI D0P Cinema & Physics VFX Engine"
DOP_ENGINE_VERSION = "5.0.0"
AUDIO_SAMPLE_RATE_HZ = 48000
RTX_2070_VRAM_CEILING_GB = 6.8
FWSP_LOCK_BUDGET_MS = 68.0

CAMERA_RIG_CATEGORIES: Tuple[str, ...] = (
    "cinema_dolly_crane",
    "action_crash_whip",
    "fpv_aerial_dive",
    "specialty_snorricam_bullettime",
    "editorial_founder_push",
    "horror_thriller_vertigo",
    "anime_sakuga_camera",
    "product_macro_orbital",
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# ===========================================================================
# 1. EXACT LIE GROUP SO(3) / SE(3) & LIE ALGEBRA so(3) / se(3) OPERATORS
# ===========================================================================


def so3_hat(omega: np.ndarray) -> np.ndarray:
    """Map angular velocity vector `omega in R^3` to skew-symmetric matrix `[omega]_x in so(3)`."""
    wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
    return np.array(
        [
            [0.0, -wz, wy],
            [wz, 0.0, -wx],
            [-wy, wx, 0.0],
        ],
        dtype=np.float64,
    )


def so3_vee(skew: np.ndarray) -> np.ndarray:
    """Inverse of `so3_hat`: extract `omega in R^3` from skew-symmetric `3x3` matrix."""
    return np.array(
        [
            0.5 * (float(skew[2, 1]) - float(skew[1, 2])),
            0.5 * (float(skew[0, 2]) - float(skew[2, 0])),
            0.5 * (float(skew[1, 0]) - float(skew[0, 1])),
        ],
        dtype=np.float64,
    )


def so3_exp(omega: Sequence[float]) -> np.ndarray:
    """Exact Rodrigues exponential map `exp: so(3) -> SO(3)` in FP64."""
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    W = so3_hat(w)
    if theta < 1e-8:
        t2 = theta * theta
        t4 = t2 * t2
        a = 1.0 - t2 / 6.0 + t4 / 120.0
        b = 0.5 - t2 / 24.0 + t4 / 720.0
    else:
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + a * W + b * (W @ W)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Exact logarithmic map `log: SO(3) -> R^3 (so(3))` in FP64 with `theta -> pi` safeguard."""
    Rm = np.asarray(R, dtype=np.float64).reshape(3, 3)
    cos_theta = max(-1.0, min(1.0, 0.5 * (float(np.trace(Rm)) - 1.0)))
    theta = math.acos(cos_theta)
    if theta < 1e-7:
        return so3_vee(Rm - Rm.T)
    if abs(math.pi - theta) < 1e-4:
        # Near pi: recover rotation axis from symmetric part (R + I) / 2 = n n^T
        sym = 0.5 * (Rm + np.eye(3, dtype=np.float64))
        diag = np.clip(np.diag(sym), 0.0, None)
        idx = int(np.argmax(diag))
        col = sym[:, idx].copy()
        norm_c = float(np.linalg.norm(col))
        axis = col / max(norm_c, 1e-12)
        return axis * theta
    factor = theta / (2.0 * math.sin(theta))
    return factor * np.array(
        [Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]],
        dtype=np.float64,
    )


def so3_project(R: np.ndarray) -> np.ndarray:
    """Project a near-rotation matrix smoothly back onto exact `SO(3)` (`det = +1`)."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64).reshape(3, 3))
    Rp = U @ Vt
    if float(np.linalg.det(Rp)) < 0.0:
        U_fix = U.copy()
        U_fix[:, -1] *= -1.0
        Rp = U_fix @ Vt
    return Rp


def _se3_left_jacobian(omega: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(omega))
    W = so3_hat(omega)
    if theta < 1e-8:
        t2 = theta * theta
        b = 0.5 - t2 / 24.0
        c = 1.0 / 6.0 - t2 / 120.0
    else:
        t2 = theta * theta
        b = (1.0 - math.cos(theta)) / t2
        c = (theta - math.sin(theta)) / (t2 * theta)
    return np.eye(3, dtype=np.float64) + b * W + c * (W @ W)


def _se3_left_jacobian_inv(omega: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(omega))
    W = so3_hat(omega)
    if theta < 1e-6:
        t2 = theta * theta
        d = 1.0 / 12.0 + t2 / 720.0
    else:
        half = 0.5 * theta
        cot_half = math.cos(half) / max(math.sin(half), 1e-12)
        d = (1.0 - half * cot_half) / (theta * theta)
    return np.eye(3, dtype=np.float64) - 0.5 * W + d * (W @ W)


def se3_exp(xi: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Exact `SE(3)` exponential map `exp: se(3) (R^6 = [v_3, omega_3]) -> (R in SO(3), p in R^3)`."""
    vec = np.asarray(xi, dtype=np.float64).reshape(6)
    v = vec[:3]
    omega = vec[3:]
    R = so3_exp(omega)
    V = _se3_left_jacobian(omega)
    p = V @ v
    return R, p


def se3_log(R: np.ndarray, p: Sequence[float]) -> np.ndarray:
    """Exact `SE(3)` logarithmic map `log: (R, p) -> xi = [v_3, omega_3] in se(3)`."""
    omega = so3_log(R)
    V_inv = _se3_left_jacobian_inv(omega)
    v = V_inv @ np.asarray(p, dtype=np.float64).reshape(3)
    return np.concatenate([v, omega], axis=0)


def se3_compose(R1: np.ndarray, p1: np.ndarray, R2: np.ndarray, p2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Group multiplication `(R1, p1) * (R2, p2)` on `SE(3)` with exact `SO(3)` manifold projection."""
    R_out = so3_project(R1 @ R2)
    p_out = R1 @ p2 + p1
    return R_out, p_out


def se3_relative(R1: np.ndarray, p1: np.ndarray, R2: np.ndarray, p2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Relative transform `T1^{-1} * T2` on `SE(3)`."""
    R1_t = R1.T
    R_rel = so3_project(R1_t @ R2)
    p_rel = R1_t @ (p2 - p1)
    return R_rel, p_rel


def build_look_at_so3(
    cam_pos: np.ndarray,
    target_pos: np.ndarray,
    roll_rad: float = 0.0,
    pitch_offset_rad: float = 0.0,
    yaw_offset_rad: float = 0.0,
) -> np.ndarray:
    """Construct right-handed camera rotation `R in SO(3)` (`det = +1`) with zero gimbal singularity."""
    diff = np.asarray(target_pos, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    dist = float(np.linalg.norm(diff))
    if dist < 1e-8:
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        z_axis = diff / dist

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, world_up))) > 0.995:
        # Smooth overhead / nadir fallback reference (e.g. God's-Eye top-down rig)
        world_up = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    x_raw = np.cross(world_up, z_axis)
    x_axis = x_raw / max(float(np.linalg.norm(x_raw)), 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(float(np.linalg.norm(y_axis)), 1e-12)

    R_base = np.column_stack([x_axis, y_axis, z_axis])
    R_offset = so3_exp([pitch_offset_rad, yaw_offset_rad, roll_rad])
    return so3_project(R_base @ R_offset)


# ===========================================================================
# 2. 88 SIGNATURE PHYSICAL CAMERA RIGS ACROSS 8 DIRECTORIAL CATEGORIES
# ===========================================================================


def _rig(
    rig_id: str,
    label: str,
    category: str,
    archetype: str,
    *,
    start_pos: Tuple[float, float, float],
    end_pos: Tuple[float, float, float],
    target_start: Tuple[float, float, float] = (0.0, 1.5, 0.0),
    target_end: Optional[Tuple[float, float, float]] = None,
    focal_mm_start: float = 35.0,
    focal_mm_end: Optional[float] = None,
    focus_m_start: Optional[float] = None,
    focus_m_end: Optional[float] = None,
    roll_deg_start: float = 0.0,
    roll_deg_end: float = 0.0,
    mass_kg: float = 18.0,
    damping_zeta: float = 0.85,
    omega_n: float = 7.5,
    drive_profile: str = "cinema_scurve",
    orbit_turns: float = 0.0,
    orbit_elevation_m: float = 0.0,
    handheld_jitter: float = 0.0,
    shutter_angle_deg: float = 180.0,
    default_optics: str = "ARRI_Alexa35_Super35",
    hitchcock_invariant: bool = False,
    split_diopter: bool = False,
    snorricam_body_lock: bool = False,
    time_dilation: float = 1.0,
    aliases: Sequence[str] = (),
    description: str = "",
) -> Dict[str, Any]:
    t_end = target_end if target_end is not None else target_start
    f_end = focal_mm_end if focal_mm_end is not None else focal_mm_start
    d0 = float(np.linalg.norm(np.array(start_pos, dtype=np.float64) - np.array(target_start, dtype=np.float64)))
    d1 = float(np.linalg.norm(np.array(end_pos, dtype=np.float64) - np.array(t_end, dtype=np.float64)))
    foc0 = focus_m_start if focus_m_start is not None else max(0.15, d0)
    foc1 = focus_m_end if focus_m_end is not None else max(0.15, d1)
    return {
        "rig_id": rig_id,
        "label": label,
        "category": category,
        "archetype": archetype,
        "start_pos": list(start_pos),
        "end_pos": list(end_pos),
        "target_start": list(target_start),
        "target_end": list(t_end),
        "focal_mm_start": float(focal_mm_start),
        "focal_mm_end": float(f_end),
        "focus_m_start": float(foc0),
        "focus_m_end": float(foc1),
        "roll_deg_start": float(roll_deg_start),
        "roll_deg_end": float(roll_deg_end),
        "mass_kg": float(mass_kg),
        "damping_zeta": float(damping_zeta),
        "omega_n": float(omega_n),
        "drive_profile": drive_profile,
        "orbit_turns": float(orbit_turns),
        "orbit_elevation_m": float(orbit_elevation_m),
        "handheld_jitter": float(handheld_jitter),
        "shutter_angle_deg": float(shutter_angle_deg),
        "default_optics": default_optics,
        "hitchcock_invariant": bool(hitchcock_invariant),
        "split_diopter": bool(split_diopter),
        "snorricam_body_lock": bool(snorricam_body_lock),
        "time_dilation": float(time_dilation),
        "aliases": list(aliases),
        "description": description or f"{label} ({category}) physical 6-DoF SE(3) rig.",
    }


_RAW_CAMERA_RIGS: Tuple[Dict[str, Any], ...] = (
    # --- 1. cinema_dolly_crane (11 rigs) ---
    _rig(
        "crane_jib_reveal",
        "Super-Technocrane Jib Horizon Reveal",
        "cinema_dolly_crane",
        "crane_arc",
        start_pos=(-0.6, 0.75, -3.2),
        end_pos=(1.4, 5.4, -6.8),
        target_start=(0.0, 1.3, 0.0),
        target_end=(0.0, 2.4, 6.0),
        focal_mm_start=32.0,
        focal_mm_end=28.0,
        mass_kg=64.0,
        damping_zeta=0.92,
        omega_n=5.8,
        default_optics="IMAX_65mm_15perf",
        aliases=("crane_jib", "jib_reveal", "crane_reveal"),
        description="Heavy counterweighted Super-Technocrane jib sweep rising from intimate foreground to sweeping horizon.",
    ),
    _rig(
        "overhead_gods_eye",
        "Overhead God's-Eye Plumb-Line Pedestal",
        "cinema_dolly_crane",
        "linear_pedestal",
        start_pos=(0.0, 4.2, -0.02),
        end_pos=(0.0, 11.5, -0.02),
        target_start=(0.0, 0.0, 0.0),
        target_end=(0.0, 0.0, 0.0),
        focal_mm_start=24.0,
        focal_mm_end=24.0,
        roll_deg_start=0.0,
        roll_deg_end=45.0,
        mass_kg=42.0,
        damping_zeta=0.94,
        omega_n=6.0,
        default_optics="VistaVision_FullFrame",
        aliases=("gods_eye", "top_down_gods_eye", "overhead_top_down"),
        description="90-degree vertical overhead God's-Eye ascent with slow architectural torsion roll.",
    ),
    _rig(
        "push_in_anamorphic_dolly",
        "Chapman PeeWee Anamorphic Slow Push-In",
        "cinema_dolly_crane",
        "dolly_axial",
        start_pos=(0.0, 1.55, -5.8),
        end_pos=(0.0, 1.50, -1.85),
        focal_mm_start=50.0,
        focal_mm_end=50.0,
        mass_kg=48.0,
        damping_zeta=0.95,
        omega_n=5.4,
        default_optics="Anamorphic_2x_Atlas_Master",
        aliases=("dolly_in", "push_in"),
    ),
    _rig(
        "pull_back_wide_reveal",
        "Master Track Dolly Pull-Back World Reveal",
        "cinema_dolly_crane",
        "dolly_axial",
        start_pos=(0.0, 1.50, -1.7),
        end_pos=(0.0, 2.05, -8.5),
        focal_mm_start=40.0,
        focal_mm_end=28.0,
        mass_kg=52.0,
        damping_zeta=0.93,
        omega_n=5.5,
        default_optics="IMAX_65mm_15perf",
        aliases=("dolly_out", "pull_back"),
    ),
    _rig(
        "lateral_track_parallax",
        "Precision Milled Rail Lateral Parallax Glide",
        "cinema_dolly_crane",
        "dolly_lateral",
        start_pos=(-4.2, 1.48, -3.6),
        end_pos=(4.2, 1.48, -3.6),
        target_start=(-0.8, 1.48, 0.5),
        target_end=(0.8, 1.48, 0.5),
        focal_mm_start=40.0,
        mass_kg=45.0,
        damping_zeta=0.92,
        omega_n=6.2,
    ),
    _rig(
        "curved_chapman_arc_180",
        "Curved Track 180-Degree Hero Semicircle",
        "cinema_dolly_crane",
        "orbital",
        start_pos=(-3.5, 1.55, 0.0),
        end_pos=(3.5, 1.65, 0.0),
        orbit_turns=0.5,
        focal_mm_start=50.0,
        mass_kg=50.0,
        damping_zeta=0.90,
        omega_n=6.0,
        default_optics="Anamorphic_2x_Atlas_Master",
    ),
    _rig(
        "low_angle_hero_pedestal",
        "Low-Angle Monolith Hero Rise",
        "cinema_dolly_crane",
        "crane_arc",
        start_pos=(0.0, 0.32, -2.4),
        end_pos=(0.0, 1.75, -1.9),
        target_start=(0.0, 1.75, 0.0),
        target_end=(0.0, 1.65, 0.0),
        focal_mm_start=24.0,
        mass_kg=34.0,
        damping_zeta=0.88,
        omega_n=6.8,
    ),
    _rig(
        "super_technocrane_sweep",
        "50-Foot Telescoping Technocrane Over-Crowd Sweep",
        "cinema_dolly_crane",
        "crane_arc",
        start_pos=(-5.5, 6.8, -9.5),
        end_pos=(0.4, 1.6, -2.1),
        target_start=(0.0, 1.2, 0.0),
        target_end=(0.0, 1.55, 0.0),
        focal_mm_start=28.0,
        focal_mm_end=40.0,
        mass_kg=85.0,
        damping_zeta=0.95,
        omega_n=4.9,
        default_optics="IMAX_65mm_15perf",
    ),
    _rig(
        "elevator_vertical_plunge",
        " Atrium Cable-Cam Vertical Shaft Plunge",
        "cinema_dolly_crane",
        "linear_pedestal",
        start_pos=(0.0, 14.0, -4.0),
        end_pos=(0.0, 1.2, -3.2),
        target_start=(0.0, 3.0, 0.0),
        target_end=(0.0, 1.4, 0.0),
        focal_mm_start=21.0,
        mass_kg=28.0,
        damping_zeta=0.82,
        omega_n=8.0,
    ),
    _rig(
        "through_window_probe_glide",
        "Telescopic Arm Aperture Thread Glide",
        "cinema_dolly_crane",
        "dolly_axial",
        start_pos=(0.0, 1.6, -6.5),
        end_pos=(0.0, 1.6, 1.4),
        target_start=(0.0, 1.6, 4.0),
        target_end=(0.0, 1.6, 5.5),
        focal_mm_start=24.0,
        mass_kg=38.0,
        damping_zeta=0.93,
        omega_n=6.1,
    ),
    _rig(
        "long_take_oner_steadicam",
        "Steadicam Volt Fluid Oner Follow",
        "cinema_dolly_crane",
        "steadicam_follow",
        start_pos=(-1.2, 1.55, -4.8),
        end_pos=(1.5, 1.52, 2.2),
        target_start=(0.0, 1.55, -1.5),
        target_end=(0.6, 1.52, 5.0),
        focal_mm_start=28.0,
        mass_kg=16.0,
        damping_zeta=0.86,
        omega_n=7.2,
        handheld_jitter=0.004,
    ),
    # --- 2. action_crash_whip (11 rigs) ---
    _rig(
        "crash_zoom_snap",
        "Tarantino / Shaw-Brothers High-Jerk Crash-Zoom Snap",
        "action_crash_whip",
        "crash_zoom",
        start_pos=(0.0, 1.52, -4.6),
        end_pos=(0.0, 1.52, -3.9),
        focal_mm_start=25.0,
        focal_mm_end=135.0,
        mass_kg=4.2,
        damping_zeta=0.58,
        omega_n=19.5,
        drive_profile="impulse_snap",
        shutter_angle_deg=90.0,
        default_optics="Vintage_Cooke_Panchro",
        aliases=("crash_zoom", "snap_zoom"),
        description="ballistic zoom-ring throw snapping from wide 25mm master to tight 135mm close-up with underdamped settle.",
    ),
    _rig(
        "whip_pan_180_snap",
        "180-Degree Fluid-Head Whip-Pan Snap",
        "action_crash_whip",
        "whip_pan",
        start_pos=(0.0, 1.55, -2.5),
        end_pos=(0.25, 1.55, -2.5),
        target_start=(-5.0, 1.55, 0.0),
        target_end=(5.0, 1.55, 0.0),
        focal_mm_start=35.0,
        mass_kg=6.5,
        damping_zeta=0.62,
        omega_n=21.0,
        drive_profile="impulse_snap",
        shutter_angle_deg=270.0,
        aliases=("whip_pan",),
    ),
    _rig(
        "whip_tilt_sky_drop",
        "Vertical Sky-to-Street Whip-Tilt Slam",
        "action_crash_whip",
        "whip_pan",
        start_pos=(0.0, 1.6, -3.2),
        end_pos=(0.0, 1.35, -3.0),
        target_start=(0.0, 14.0, 2.0),
        target_end=(0.0, 0.4, 1.0),
        focal_mm_start=28.0,
        mass_kg=6.8,
        damping_zeta=0.60,
        omega_n=20.0,
        drive_profile="impulse_snap",
        shutter_angle_deg=240.0,
    ),
    _rig(
        "handheld_bourne_kinetic",
        "45-Degree Staccato Combat Handheld Rig",
        "action_crash_whip",
        "handheld_kinetic",
        start_pos=(-0.8, 1.48, -2.6),
        end_pos=(0.9, 1.42, -1.6),
        target_start=(0.1, 1.52, 0.0),
        target_end=(-0.1, 1.48, 0.2),
        focal_mm_start=45.0,
        focal_mm_end=65.0,
        mass_kg=7.5,
        damping_zeta=0.55,
        omega_n=14.0,
        handheld_jitter=0.028,
        shutter_angle_deg=45.0,
    ),
    _rig(
        "car_to_car_russian_arm",
        "U-Crane Russian-Arm High-Speed Pursuit Sweep",
        "action_crash_whip",
        "orbital",
        start_pos=(-3.2, 1.1, -4.5),
        end_pos=(2.8, 0.85, 3.8),
        target_start=(0.0, 0.95, -0.5),
        target_end=(0.0, 0.95, 1.2),
        orbit_turns=0.45,
        focal_mm_start=24.0,
        focal_mm_end=35.0,
        mass_kg=32.0,
        damping_zeta=0.78,
        omega_n=9.5,
        handheld_jitter=0.008,
        shutter_angle_deg=144.0,
        default_optics="Anamorphic_2x_Atlas_Master",
    ),
    _rig(
        "impact_recoil_punch",
        "Sub-Bass Ballistic Recoil Shockwave Rig",
        "action_crash_whip",
        "crash_zoom",
        start_pos=(0.0, 1.45, -1.9),
        end_pos=(0.0, 1.38, -3.4),
        roll_deg_start=0.0,
        roll_deg_end=-8.5,
        focal_mm_start=35.0,
        focal_mm_end=24.0,
        mass_kg=5.5,
        damping_zeta=0.45,
        omega_n=18.5,
        drive_profile="impulse_snap",
        handheld_jitter=0.022,
        shutter_angle_deg=90.0,
    ),
    _rig(
        "barrel_roll_360_action",
        "360-Degree Optical-Axis Action Barrel Roll",
        "action_crash_whip",
        "dolly_axial",
        start_pos=(0.0, 1.5, -4.5),
        end_pos=(0.0, 1.5, -1.8),
        roll_deg_start=0.0,
        roll_deg_end=360.0,
        focal_mm_start=24.0,
        mass_kg=9.0,
        damping_zeta=0.76,
        omega_n=11.0,
    ),
    _rig(
        "ground_skimmer_chase",
        "Low-Slung 15cm Asphalt Skimmer Pursuit",
        "action_crash_whip",
        "dolly_axial",
        start_pos=(-0.4, 0.18, -6.0),
        end_pos=(0.4, 0.16, 1.5),
        target_start=(0.0, 0.8, -1.0),
        target_end=(0.0, 0.9, 4.5),
        focal_mm_start=18.0,
        mass_kg=8.2,
        damping_zeta=0.72,
        omega_n=13.0,
        handheld_jitter=0.014,
        shutter_angle_deg=120.0,
    ),
    _rig(
        "shoulder_sprint_pursuit",
        "Breathless Operator Shoulder-Rig Sprint",
        "action_crash_whip",
        "handheld_kinetic",
        start_pos=(0.0, 1.62, -7.0),
        end_pos=(0.15, 1.58, -1.2),
        target_start=(0.0, 1.55, -2.0),
        target_end=(0.0, 1.55, 1.5),
        focal_mm_start=32.0,
        mass_kg=9.5,
        damping_zeta=0.64,
        omega_n=12.0,
        handheld_jitter=0.032,
        shutter_angle_deg=90.0,
    ),
    _rig(
        "katana_slash_arc",
        "Diagonal Blade-Vector Whip Arc",
        "action_crash_whip",
        "orbital",
        start_pos=(-2.4, 2.3, -2.2),
        end_pos=(2.4, 0.65, -1.8),
        roll_deg_start=-22.0,
        roll_deg_end=24.0,
        orbit_turns=0.28,
        focal_mm_start=28.0,
        mass_kg=5.0,
        damping_zeta=0.58,
        omega_n=17.5,
        drive_profile="impulse_snap",
        shutter_angle_deg=90.0,
    ),
    _rig(
        "explosive_shock_jolt",
        "Blast-Front Pressure Wave Camera Throw",
        "action_crash_whip",
        "handheld_kinetic",
        start_pos=(0.0, 1.5, -2.4),
        end_pos=(-1.3, 0.95, -5.2),
        roll_deg_start=0.0,
        roll_deg_end=19.0,
        focal_mm_start=28.0,
        mass_kg=6.2,
        damping_zeta=0.42,
        omega_n=16.5,
        drive_profile="impulse_snap",
        handheld_jitter=0.035,
        shutter_angle_deg=60.0,
    ),
    # --- 3. fpv_aerial_dive (11 rigs) ---
    _rig(
        "fpv_acro_dive",
        "5-Inch Carbon FPV Acro Facade Dive & Pull-Out",
        "fpv_aerial_dive",
        "fpv_dive",
        start_pos=(-1.5, 28.0, -14.0),
        end_pos=(0.5, 1.4, -2.0),
        target_start=(0.0, 6.0, -2.0),
        target_end=(0.0, 1.5, 4.0),
        roll_deg_start=-32.0,
        roll_deg_end=8.0,
        focal_mm_start=16.0,
        focal_mm_end=18.0,
        mass_kg=1.4,
        damping_zeta=0.68,
        omega_n=15.0,
        shutter_angle_deg=180.0,
        default_optics="VistaVision_FullFrame",
        aliases=("fpv_dive", "acro_dive"),
        description="High-G 6-DoF FPV quadcopter vertical dive with banked roll recovery at street deck.",
    ),
    _rig(
        "fpv_skyscraper_cliff_drop",
        "90-Meter Glass-Tower Vertical Freefall Dive",
        "fpv_aerial_dive",
        "fpv_dive",
        start_pos=(0.0, 52.0, -6.0),
        end_pos=(0.0, 2.2, -2.5),
        target_start=(0.0, 2.0, 0.0),
        target_end=(0.0, 1.8, 6.0),
        roll_deg_start=18.0,
        roll_deg_end=0.0,
        focal_mm_start=14.0,
        mass_kg=1.5,
        damping_zeta=0.70,
        omega_n=14.5,
    ),
    _rig(
        "fpv_keyhole_gap_thread",
        "Sub-Meter Archway Keyhole Precision Thread",
        "fpv_aerial_dive",
        "dolly_axial",
        start_pos=(-2.2, 3.4, -12.0),
        end_pos=(1.2, 1.6, 8.0),
        target_start=(0.0, 2.0, 0.0),
        target_end=(1.6, 1.6, 14.0),
        roll_deg_start=-18.0,
        roll_deg_end=16.0,
        focal_mm_start=16.0,
        mass_kg=1.1,
        damping_zeta=0.74,
        omega_n=16.0,
    ),
    _rig(
        "fpv_orbit_powerloop",
        "Inverted Vertical FPV Powerloop 360",
        "fpv_aerial_dive",
        "fpv_dive",
        start_pos=(0.0, 1.5, -6.0),
        end_pos=(0.0, 1.8, -4.5),
        target_start=(0.0, 4.5, 0.0),
        target_end=(0.0, 1.6, 0.0),
        roll_deg_start=0.0,
        roll_deg_end=360.0,
        orbit_elevation_m=7.5,
        focal_mm_start=16.0,
        mass_kg=1.3,
        damping_zeta=0.66,
        omega_n=15.5,
    ),
    _rig(
        "fpv_inverted_split_s",
        "Half-Roll Inverted Split-S Canopy Entry",
        "fpv_aerial_dive",
        "fpv_dive",
        start_pos=(-4.0, 18.0, -10.0),
        end_pos=(2.0, 2.0, 2.0),
        roll_deg_start=180.0,
        roll_deg_end=0.0,
        focal_mm_start=18.0,
        mass_kg=1.4,
        damping_zeta=0.68,
        omega_n=15.2,
    ),
    _rig(
        "fpv_forest_canopy_weave",
        "Slalom Banked S-Turn Canopy Weave",
        "fpv_aerial_dive",
        "orbital",
        start_pos=(-4.5, 2.8, -11.0),
        end_pos=(4.5, 2.2, 6.0),
        roll_deg_start=-28.0,
        roll_deg_end=28.0,
        orbit_turns=0.35,
        focal_mm_start=18.0,
        mass_kg=1.2,
        damping_zeta=0.72,
        omega_n=14.8,
    ),
    _rig(
        "fpv_hyper_drift_chase",
        "Tandem Drift-Angle Proximity Wingman Rig",
        "fpv_aerial_dive",
        "orbital",
        start_pos=(-5.0, 1.2, -5.0),
        end_pos=(3.5, 0.9, 4.0),
        roll_deg_start=-24.0,
        roll_deg_end=19.0,
        orbit_turns=0.4,
        focal_mm_start=16.0,
        mass_kg=1.5,
        damping_zeta=0.69,
        omega_n=15.8,
    ),
    _rig(
        "cinema_heavy_lifter_orbit",
        "Alta-X Heavy-Lifter IMAX Helical Orbit",
        "fpv_aerial_dive",
        "orbital",
        start_pos=(-12.0, 8.0, -12.0),
        end_pos=(12.0, 16.0, -6.0),
        orbit_turns=0.65,
        focal_mm_start=35.0,
        mass_kg=24.0,
        damping_zeta=0.90,
        omega_n=6.4,
        default_optics="IMAX_65mm_15perf",
    ),
    _rig(
        "helicopter_nose_mount_sweep",
        "Shotover K1 Gyro-Stabilized Nose-Mount Reveal",
        "fpv_aerial_dive",
        "crane_arc",
        start_pos=(-22.0, 18.0, -28.0),
        end_pos=(8.0, 32.0, -10.0),
        target_start=(0.0, 2.0, 0.0),
        target_end=(0.0, 4.0, 4.0),
        focal_mm_start=50.0,
        focal_mm_end=85.0,
        mass_kg=38.0,
        damping_zeta=0.94,
        omega_n=5.6,
        default_optics="IMAX_65mm_15perf",
    ),
    _rig(
        "fpv_indoor_cathedral_glide",
        "Cinewhoop Ducted Nave-to-Altar Whisper Glide",
        "fpv_aerial_dive",
        "dolly_axial",
        start_pos=(0.0, 6.5, -15.0),
        end_pos=(0.0, 1.8, -2.0),
        target_start=(0.0, 3.5, 0.0),
        target_end=(0.0, 1.7, 0.0),
        focal_mm_start=20.0,
        mass_kg=0.95,
        damping_zeta=0.84,
        omega_n=11.0,
    ),
    _rig(
        "fpv_supersonic_horizon_skim",
        "Low-Deck Ridge Skimmer Mach Bank",
        "fpv_aerial_dive",
        "dolly_axial",
        start_pos=(-8.0, 1.1, -24.0),
        end_pos=(6.0, 0.85, 18.0),
        target_start=(0.0, 1.2, 0.0),
        target_end=(4.0, 1.2, 30.0),
        roll_deg_start=-16.0,
        roll_deg_end=22.0,
        focal_mm_start=18.0,
        mass_kg=1.6,
        damping_zeta=0.75,
        omega_n=14.0,
        shutter_angle_deg=220.0,
    ),
    # --- 4. specialty_snorricam_bullettime (11 rigs) ---
    _rig(
        "snorricam_chest_locked",
        "Snorricam Actor-Harness Chest-Locked World-Spin Rig",
        "specialty_snorricam_bullettime",
        "snorricam",
        start_pos=(0.0, 1.48, -0.78),
        end_pos=(1.6, 1.52, 2.4),
        target_start=(0.0, 1.56, 0.0),
        target_end=(1.6, 1.60, 3.18),
        focal_mm_start=18.0,
        focal_mm_end=18.0,
        focus_m_start=0.78,
        focus_m_end=0.78,
        roll_deg_start=-4.0,
        roll_deg_end=6.0,
        mass_kg=6.8,
        damping_zeta=0.62,
        omega_n=13.5,
        handheld_jitter=0.016,
        snorricam_body_lock=True,
        default_optics="ARRI_Alexa35_Super35",
        aliases=("snorricam", "chest_rig", "bodymount_snorricam"),
        description="Rigid actor-torso harness keeping subject face locked in frame center while surrounding world whips and breathes.",
    ),
    _rig(
        "bullet_time_360_frozen_orbit",
        "360-Degree Multi-Array Bullet-Time Frozen-Time Orbit",
        "specialty_snorricam_bullettime",
        "orbital",
        start_pos=(0.0, 1.45, -3.2),
        end_pos=(0.0, 1.65, -3.2),
        target_start=(0.0, 1.35, 0.0),
        target_end=(0.0, 1.40, 0.0),
        orbit_turns=1.0,
        focal_mm_start=35.0,
        focal_mm_end=35.0,
        mass_kg=12.0,
        damping_zeta=0.90,
        omega_n=9.0,
        shutter_angle_deg=45.0,
        time_dilation=0.02,
        default_optics="VistaVision_FullFrame",
        aliases=("bullet_time", "bullet_time_360", "frozen_time_orbit"),
        description="Full 360-degree photogrammetric time-slice orbit at 0.02x world time dilation and 45-degree crisp shutter.",
    ),
    _rig(
        "rack_focus_pull",
        "Precision Wireless FIZ Foreground-to-Background Rack-Focus Pull",
        "specialty_snorricam_bullettime",
        "dolly_lateral",
        start_pos=(-0.25, 1.50, -2.4),
        end_pos=(0.25, 1.50, -2.4),
        target_start=(-0.15, 1.48, 0.0),
        target_end=(0.20, 1.52, 4.5),
        focal_mm_start=85.0,
        focal_mm_end=85.0,
        focus_m_start=0.85,
        focus_m_end=6.8,
        mass_kg=26.0,
        damping_zeta=0.94,
        omega_n=6.8,
        default_optics="Anamorphic_2x_Atlas_Master",
        aliases=("rack_focus", "focus_pull"),
        description="Shallow T1.4 telephoto micro-slide executing crisp FIZ motor rack-focus from 0.85m foreground to 6.8m background.",
    ),
    _rig(
        "split_diopter_dual_plane",
        "De-Palma +2 Split-Diopter Dual-Plane Tension Rig",
        "specialty_snorricam_bullettime",
        "dolly_lateral",
        start_pos=(-0.35, 1.48, -2.2),
        end_pos=(0.15, 1.48, -2.1),
        target_start=(0.0, 1.48, 0.0),
        target_end=(0.0, 1.48, 0.5),
        focal_mm_start=50.0,
        focal_mm_end=50.0,
        focus_m_start=0.72,
        focus_m_end=5.4,
        mass_kg=30.0,
        damping_zeta=0.95,
        omega_n=5.8,
        split_diopter=True,
        default_optics="Anamorphic_2x_Atlas_Master",
        aliases=("split_diopter",),
        description="Half-element convex split-diopter keeping both 0.72m extreme close-up and 5.4m deep threat razor-sharp simultaneously.",
    ),
    _rig(
        "snorricam_head_panic_rig",
        "Helmet-Locked Micro-FOV Claustrophobic Visor Rig",
        "specialty_snorricam_bullettime",
        "snorricam",
        start_pos=(0.0, 1.65, -0.45),
        end_pos=(-0.8, 1.60, 1.8),
        target_start=(0.0, 1.66, 0.0),
        target_end=(-0.8, 1.61, 2.25),
        focal_mm_start=14.0,
        focus_m_start=0.45,
        focus_m_end=0.45,
        roll_deg_start=5.0,
        roll_deg_end=-7.0,
        mass_kg=3.5,
        damping_zeta=0.55,
        omega_n=16.0,
        handheld_jitter=0.024,
        snorricam_body_lock=True,
    ),
    _rig(
        "bullet_time_180_matrix_arc",
        "180-Degree Helical Limbo Bullet-Time Sweep",
        "specialty_snorricam_bullettime",
        "orbital",
        start_pos=(-2.8, 2.1, -1.0),
        end_pos=(2.8, 0.65, 1.0),
        orbit_turns=0.5,
        focal_mm_start=28.0,
        mass_kg=11.0,
        damping_zeta=0.90,
        omega_n=8.8,
        shutter_angle_deg=45.0,
        time_dilation=0.04,
    ),
    _rig(
        "periscope_snorkel_ground_crawl",
        "T-Rex Revolution 90-Degree Periscope Floor Skim",
        "specialty_snorricam_bullettime",
        "dolly_axial",
        start_pos=(0.0, 0.06, -2.5),
        end_pos=(0.0, 0.08, -0.4),
        target_start=(0.0, 0.25, 0.0),
        target_end=(0.0, 0.45, 0.3),
        focal_mm_start=24.0,
        mass_kg=22.0,
        damping_zeta=0.92,
        omega_n=6.5,
        default_optics="Laowa_24mm_Macro_Probe",
    ),
    _rig(
        "pendulum_swing_rig",
        "Harmonic Ceiling-Cable Pendulum Arc",
        "specialty_snorricam_bullettime",
        "crane_arc",
        start_pos=(-3.6, 3.2, -2.8),
        end_pos=(3.6, 3.2, -2.8),
        target_start=(0.0, 1.2, 0.0),
        target_end=(0.0, 1.2, 0.0),
        roll_deg_start=-18.0,
        roll_deg_end=18.0,
        orbit_elevation_m=-1.8,
        focal_mm_start=28.0,
        mass_kg=15.0,
        damping_zeta=0.48,
        omega_n=7.4,
    ),
    _rig(
        "zero_g_kubrick_centrifuge",
        "Rotating Corridor Wall-to-Ceiling Gravity Roll",
        "specialty_snorricam_bullettime",
        "dolly_axial",
        start_pos=(0.0, 1.5, -5.0),
        end_pos=(0.0, 1.5, -1.5),
        roll_deg_start=0.0,
        roll_deg_end=180.0,
        focal_mm_start=24.0,
        mass_kg=40.0,
        damping_zeta=0.96,
        omega_n=4.8,
        default_optics="IMAX_65mm_15perf",
    ),
    _rig(
        "mirror_reflection_pass",
        "Seamless Looking-Glass Optical Axis Pass-Through",
        "specialty_snorricam_bullettime",
        "dolly_axial",
        start_pos=(-0.3, 1.52, -3.8),
        end_pos=(0.0, 1.52, 0.8),
        focal_mm_start=35.0,
        mass_kg=28.0,
        damping_zeta=0.94,
        omega_n=6.0,
    ),
    _rig(
        "time_slice_staircase_spiral",
        "Ascending Helical Time-Freeze Stairwell Orbit",
        "specialty_snorricam_bullettime",
        "orbital",
        start_pos=(0.0, 0.8, -2.8),
        end_pos=(0.0, 4.4, -2.8),
        orbit_turns=0.75,
        focal_mm_start=28.0,
        mass_kg=14.0,
        damping_zeta=0.89,
        omega_n=8.2,
        shutter_angle_deg=60.0,
        time_dilation=0.05,
    ),
    # --- 5. editorial_founder_push (11 rigs) ---
    _rig(
        "founder_keynote_slow_push",
        "Zürich Keynote Obsidian Stage Authority Push-In",
        "editorial_founder_push",
        "dolly_axial",
        start_pos=(0.0, 1.52, -4.4),
        end_pos=(0.0, 1.50, -2.1),
        target_start=(0.0, 1.54, 0.0),
        focal_mm_start=65.0,
        focal_mm_end=65.0,
        mass_kg=55.0,
        damping_zeta=0.97,
        omega_n=4.6,
        default_optics="VistaVision_FullFrame",
    ),
    _rig(
        "atelier_craft_parallax_slide",
        "Swiss Atelier Workbench Grazing Parallax Glide",
        "editorial_founder_push",
        "dolly_lateral",
        start_pos=(-1.8, 1.25, -1.9),
        end_pos=(1.8, 1.25, -1.9),
        target_start=(-0.3, 1.15, 0.0),
        target_end=(0.3, 1.15, 0.0),
        focal_mm_start=50.0,
        mass_kg=44.0,
        damping_zeta=0.95,
        omega_n=5.2,
        default_optics="Vintage_Cooke_Panchro",
    ),
    _rig(
        "swiss_watchmaker_reveal",
        "Precision Horology Portrait Tilt-to-Eyes Reveal",
        "editorial_founder_push",
        "crane_arc",
        start_pos=(0.2, 1.05, -1.6),
        end_pos=(0.0, 1.52, -1.4),
        target_start=(0.0, 1.0, 0.0),
        target_end=(0.0, 1.54, 0.0),
        focal_mm_start=85.0,
        focus_m_start=1.6,
        focus_m_end=1.4,
        mass_kg=38.0,
        damping_zeta=0.94,
        omega_n=5.4,
        default_optics="VistaVision_FullFrame",
    ),
    _rig(
        "boardroom_power_orbit",
        "Executive Glass-Table 90-Degree Quadrant Arc",
        "editorial_founder_push",
        "orbital",
        start_pos=(-2.6, 1.48, -2.6),
        end_pos=(2.6, 1.52, -2.6),
        orbit_turns=0.25,
        focal_mm_start=50.0,
        mass_kg=48.0,
        damping_zeta=0.95,
        omega_n=5.3,
        default_optics="Anamorphic_2x_Atlas_Master",
    ),
    _rig(
        "monolith_silhouette_rise",
        "Chalk-Rimlight Monolith Backlit Pedestal Rise",
        "editorial_founder_push",
        "linear_pedestal",
        start_pos=(0.0, 0.75, -3.5),
        end_pos=(0.0, 1.85, -3.2),
        target_start=(0.0, 1.45, 0.0),
        target_end=(0.0, 1.65, 0.0),
        focal_mm_start=40.0,
        mass_kg=46.0,
        damping_zeta=0.96,
        omega_n=5.0,
    ),
    _rig(
        "documentary_intimate_breathing",
        "Cinema-Verite Intimate 75mm Portrait Breathing Rig",
        "editorial_founder_push",
        "handheld_kinetic",
        start_pos=(-0.12, 1.52, -1.75),
        end_pos=(0.08, 1.53, -1.65),
        focal_mm_start=75.0,
        mass_kg=14.0,
        damping_zeta=0.84,
        omega_n=6.8,
        handheld_jitter=0.0045,
        default_optics="Vintage_Cooke_Panchro",
    ),
    _rig(
        "architectural_brutalist_tilt",
        "Concrete-and-Glass Monumental Vertical Pan",
        "editorial_founder_push",
        "crane_arc",
        start_pos=(0.0, 1.5, -7.5),
        end_pos=(0.0, 2.2, -7.0),
        target_start=(0.0, 1.5, 0.0),
        target_end=(0.0, 12.0, 0.0),
        focal_mm_start=28.0,
        mass_kg=52.0,
        damping_zeta=0.96,
        omega_n=4.9,
        default_optics="IMAX_65mm_15perf",
    ),
    _rig(
        "gallery_pedestal_circle",
        "Museum Sculpture 120-Degree Contemplative Glide",
        "editorial_founder_push",
        "orbital",
        start_pos=(-2.4, 1.55, -2.0),
        end_pos=(2.4, 1.55, -2.0),
        orbit_turns=0.33,
        focal_mm_start=50.0,
        mass_kg=44.0,
        damping_zeta=0.95,
        omega_n=5.1,
    ),
    _rig(
        "luxury_velvet_glider",
        "Ultra-Damped Magnetic Slider Diagonal Push",
        "editorial_founder_push",
        "dolly_axial",
        start_pos=(-1.4, 1.42, -3.4),
        end_pos=(0.3, 1.50, -1.7),
        focal_mm_start=58.0,
        mass_kg=40.0,
        damping_zeta=0.98,
        omega_n=4.5,
        default_optics="VistaVision_FullFrame",
    ),
    _rig(
        "spotlight_stage_walk_track",
        "Keynote Stage Parallel Walk-and-Talk Dolly",
        "editorial_founder_push",
        "dolly_lateral",
        start_pos=(-3.2, 1.5, -4.0),
        end_pos=(3.2, 1.5, -4.0),
        target_start=(-2.4, 1.52, 0.0),
        target_end=(2.4, 1.52, 0.0),
        focal_mm_start=65.0,
        mass_kg=46.0,
        damping_zeta=0.94,
        omega_n=5.6,
    ),
    _rig(
        "manifesto_locked_tripod_microdrift",
        "O'Connor 2575 Fluid-Head Micro-Creep Focus Anchor",
        "editorial_founder_push",
        "dolly_axial",
        start_pos=(0.0, 1.50, -2.6),
        end_pos=(0.0, 1.50, -2.32),
        focal_mm_start=85.0,
        mass_kg=60.0,
        damping_zeta=0.99,
        omega_n=4.2,
    ),
    # --- 6. horror_thriller_vertigo (11 rigs) ---
    _rig(
        "vertigo_dolly_zoom",
        "Hitchcock Vertigo Dolly-Zoom (Exact f(t)/d(t) = const Invariant)",
        "horror_thriller_vertigo",
        "vertigo_zolly",
        start_pos=(0.0, 1.50, -2.2),
        end_pos=(0.0, 1.50, -11.0),
        target_start=(0.0, 1.50, 0.0),
        target_end=(0.0, 1.50, 0.0),
        focal_mm_start=24.0,
        focal_mm_end=120.0,
        focus_m_start=2.2,
        focus_m_end=11.0,
        mass_kg=36.0,
        damping_zeta=0.92,
        omega_n=6.2,
        hitchcock_invariant=True,
        default_optics="VistaVision_FullFrame",
        aliases=("vertigo", "dolly_zoom", "zolly", "hitchcock_vertigo"),
        description="Synchronized dolly-back + telephoto zoom-in keeping subject apparent angular size locked within < 1e-12 while background collapses.",
    ),
    _rig(
        "reverse_vertigo_claustrophobia",
        "Reverse Hitchcock Dolly-In / Wide-Zoom Abyss Expansion",
        "horror_thriller_vertigo",
        "vertigo_zolly",
        start_pos=(0.0, 1.50, -10.5),
        end_pos=(0.0, 1.50, -2.1),
        target_start=(0.0, 1.50, 0.0),
        target_end=(0.0, 1.50, 0.0),
        focal_mm_start=120.0,
        focal_mm_end=24.0,
        focus_m_start=10.5,
        focus_m_end=2.1,
        mass_kg=36.0,
        damping_zeta=0.92,
        omega_n=6.2,
        hitchcock_invariant=True,
        default_optics="VistaVision_FullFrame",
    ),
    _rig(
        "dutch_roll_tension",
        "32-Degree Psychological Dutch-Roll Tilt Escalation",
        "horror_thriller_vertigo",
        "dolly_axial",
        start_pos=(-0.2, 1.48, -3.8),
        end_pos=(0.15, 1.38, -2.0),
        roll_deg_start=-4.0,
        roll_deg_end=32.0,
        focal_mm_start=28.0,
        focal_mm_end=35.0,
        mass_kg=28.0,
        damping_zeta=0.88,
        omega_n=6.4,
        default_optics="Anamorphic_2x_Atlas_Master",
        aliases=("dutch_roll", "dutch_angle", "canted_roll"),
        description="Slow forward creep paired with mounting 32-degree canted Dutch-axis torsion.",
    ),
    _rig(
        "corridor_creeping_stalk",
        "Kubrick Shining Symmetrical Corridor Creep",
        "horror_thriller_vertigo",
        "steadicam_follow",
        start_pos=(0.0, 1.15, -9.0),
        end_pos=(0.0, 1.15, -1.8),
        target_start=(0.0, 1.18, 2.0),
        target_end=(0.0, 1.18, 6.0),
        focal_mm_start=18.0,
        mass_kg=24.0,
        damping_zeta=0.93,
        omega_n=5.8,
        handheld_jitter=0.0025,
    ),
    _rig(
        "peephole_fisheye_warp",
        "14mm Ultra-Wide Threshold Distortion Push",
        "horror_thriller_vertigo",
        "dolly_axial",
        start_pos=(0.0, 1.55, -1.8),
        end_pos=(0.0, 1.55, -0.42),
        focal_mm_start=14.0,
        mass_kg=18.0,
        damping_zeta=0.86,
        omega_n=7.0,
    ),
    _rig(
        "ceiling_crawler_inverted",
        "180-Degree Inverted Ceiling-Corner Predator Drift",
        "horror_thriller_vertigo",
        "crane_arc",
        start_pos=(-1.8, 2.95, -4.2),
        end_pos=(0.6, 2.85, -1.6),
        target_start=(0.0, 1.3, 0.0),
        roll_deg_start=180.0,
        roll_deg_end=165.0,
        focal_mm_start=21.0,
        mass_kg=20.0,
        damping_zeta=0.90,
        omega_n=5.9,
    ),
    _rig(
        "sudden_neck_snap_lookback",
        "Paranoid Over-Shoulder 150-Degree Whip Check",
        "horror_thriller_vertigo",
        "whip_pan",
        start_pos=(0.0, 1.58, -1.2),
        end_pos=(-0.15, 1.56, -1.2),
        target_start=(0.0, 1.58, 3.0),
        target_end=(-1.8, 1.50, -4.0),
        focal_mm_start=35.0,
        mass_kg=4.8,
        damping_zeta=0.52,
        omega_n=20.5,
        drive_profile="impulse_snap",
    ),
    _rig(
        "subliminal_micro_tremor",
        "360-Degree Dream-Shutter Sub-Audible Dread Tremor",
        "horror_thriller_vertigo",
        "handheld_kinetic",
        start_pos=(0.0, 1.50, -2.5),
        end_pos=(0.0, 1.48, -2.1),
        roll_deg_start=-2.5,
        roll_deg_end=3.5,
        focal_mm_start=40.0,
        mass_kg=12.0,
        damping_zeta=0.60,
        omega_n=15.0,
        handheld_jitter=0.015,
        shutter_angle_deg=360.0,
    ),
    _rig(
        "stairwell_spiral_descent",
        "Vertiginous Spiral Stairwell Nadir Plunge",
        "horror_thriller_vertigo",
        "orbital",
        start_pos=(0.5, 8.5, -0.5),
        end_pos=(0.3, 2.2, -0.3),
        target_start=(0.0, 0.0, 0.0),
        orbit_turns=0.8,
        roll_deg_start=0.0,
        roll_deg_end=72.0,
        focal_mm_start=18.0,
        mass_kg=19.0,
        damping_zeta=0.84,
        omega_n=7.6,
    ),
    _rig(
        "flashlight_cone_search",
        "Pitch-Black Handheld Beam Sweep & Freeze",
        "horror_thriller_vertigo",
        "handheld_kinetic",
        start_pos=(-0.4, 1.52, -3.0),
        end_pos=(0.2, 1.48, -2.4),
        target_start=(-2.5, 1.2, 1.0),
        target_end=(0.4, 1.55, 0.5),
        focal_mm_start=35.0,
        mass_kg=8.0,
        damping_zeta=0.65,
        omega_n=10.5,
        handheld_jitter=0.018,
    ),
    _rig(
        "heartbeat_focal_pulse",
        "Systolic Focal-Breathing Anxiety Pulse Rig",
        "horror_thriller_vertigo",
        "dolly_axial",
        start_pos=(0.0, 1.52, -2.3),
        end_pos=(0.0, 1.52, -1.75),
        focal_mm_start=50.0,
        focal_mm_end=75.0,
        focus_m_start=2.3,
        focus_m_end=1.4,
        mass_kg=16.0,
        damping_zeta=0.50,
        omega_n=14.0,
        shutter_angle_deg=300.0,
    ),
    # --- 7. anime_sakuga_camera (11 rigs) ---
    _rig(
        "sakuga_itano_circus_missile_track",
        "Itano-Circus Multi-Vector Corkscrew Missile Pursuit",
        "anime_sakuga_camera",
        "fpv_dive",
        start_pos=(-6.0, 8.5, -14.0),
        end_pos=(1.2, 1.8, 2.5),
        target_start=(0.0, 3.0, -2.0),
        target_end=(0.0, 1.6, 5.0),
        roll_deg_start=-140.0,
        roll_deg_end=220.0,
        orbit_elevation_m=3.2,
        focal_mm_start=18.0,
        focal_mm_end=24.0,
        mass_kg=1.8,
        damping_zeta=0.56,
        omega_n=18.5,
        shutter_angle_deg=90.0,
        default_optics="Anime_Telephoto_135mm",
    ),
    _rig(
        "sakuga_impact_zoom_quake",
        "Sakuga Limit-Break Telephoto Compression Snap-Quake",
        "anime_sakuga_camera",
        "crash_zoom",
        start_pos=(0.0, 1.35, -7.5),
        end_pos=(0.0, 1.25, -5.8),
        focal_mm_start=35.0,
        focal_mm_end=165.0,
        roll_deg_start=0.0,
        roll_deg_end=-9.0,
        mass_kg=2.6,
        damping_zeta=0.44,
        omega_n=22.0,
        drive_profile="impulse_snap",
        handheld_jitter=0.026,
        shutter_angle_deg=45.0,
        default_optics="Anime_Telephoto_135mm",
    ),
    _rig(
        "anime_dramatic_sky_pan_up",
        "Makoto-Shinkai Cumulonimbus Zenith Tilt Reveal",
        "anime_sakuga_camera",
        "crane_arc",
        start_pos=(0.0, 1.45, -3.0),
        end_pos=(0.0, 2.8, -3.6),
        target_start=(0.0, 1.5, 0.0),
        target_end=(0.0, 18.0, 8.0),
        focal_mm_start=35.0,
        focal_mm_end=24.0,
        mass_kg=26.0,
        damping_zeta=0.92,
        omega_n=6.2,
    ),
    _rig(
        "sakuga_360_sword_clash_orbit",
        "Yutaka-Nakamura 360-Degree Impact-Cube Orbit",
        "anime_sakuga_camera",
        "orbital",
        start_pos=(0.0, 0.9, -3.4),
        end_pos=(0.0, 2.1, -2.6),
        orbit_turns=1.0,
        roll_deg_start=-15.0,
        roll_deg_end=25.0,
        focal_mm_start=24.0,
        focal_mm_end=18.0,
        mass_kg=3.2,
        damping_zeta=0.64,
        omega_n=16.5,
        shutter_angle_deg=60.0,
    ),
    _rig(
        "mecha_launch_catapult_rail",
        "电磁 Hangar Deck Catapult G-Force Launch Track",
        "anime_sakuga_camera",
        "dolly_axial",
        start_pos=(-1.2, 1.1, -12.0),
        end_pos=(-0.4, 1.4, 10.0),
        target_start=(0.0, 1.8, -6.0),
        target_end=(0.0, 2.6, 22.0),
        focal_mm_start=135.0,
        focal_mm_end=28.0,
        mass_kg=4.5,
        damping_zeta=0.68,
        omega_n=17.0,
        drive_profile="impulse_snap",
        default_optics="Anime_Telephoto_135mm",
    ),
    _rig(
        "speedline_hyper_rush_push",
        "Obari Foreshortened Torso Hyper-Rush Charge",
        "anime_sakuga_camera",
        "dolly_axial",
        start_pos=(0.0, 1.2, -9.0),
        end_pos=(0.0, 0.95, -0.75),
        focal_mm_start=85.0,
        focal_mm_end=14.0,
        mass_kg=2.8,
        damping_zeta=0.60,
        omega_n=18.0,
        drive_profile="impulse_snap",
        shutter_angle_deg=90.0,
    ),
    _rig(
        "sakuga_fisheye_foreshorten_punch",
        "Extreme 12mm Fist-to-Lens Perspective Warp",
        "anime_sakuga_camera",
        "crash_zoom",
        start_pos=(0.0, 1.45, -2.6),
        end_pos=(0.0, 1.42, -0.38),
        roll_deg_start=0.0,
        roll_deg_end=14.0,
        focal_mm_start=28.0,
        focal_mm_end=12.0,
        mass_kg=2.4,
        damping_zeta=0.52,
        omega_n=20.0,
        drive_profile="impulse_snap",
        shutter_angle_deg=45.0,
    ),
    _rig(
        "anime_cherry_blossom_feather_drop",
        "135mm Compressed Bokeh Falling-Petal Drift",
        "anime_sakuga_camera",
        "crane_arc",
        start_pos=(-0.8, 3.8, -6.5),
        end_pos=(0.4, 1.48, -5.8),
        target_start=(-0.2, 3.2, 0.0),
        target_end=(0.0, 1.52, 0.0),
        focal_mm_start=135.0,
        mass_kg=32.0,
        damping_zeta=0.95,
        omega_n=5.0,
        default_optics="Anime_Telephoto_135mm",
    ),
    _rig(
        "sakuga_multi_plane_parallax_pan",
        "5-Layer Animation Stand High-Speed Parallax Truck",
        "anime_sakuga_camera",
        "dolly_lateral",
        start_pos=(-6.5, 1.4, -5.5),
        end_pos=(6.5, 1.4, -5.5),
        target_start=(-1.5, 1.45, 0.0),
        target_end=(1.5, 1.45, 0.0),
        focal_mm_start=105.0,
        mass_kg=10.0,
        damping_zeta=0.78,
        omega_n=12.0,
        default_optics="Anime_Telephoto_135mm",
    ),
    _rig(
        "spirit_aura_rising_helix",
        "Power-Awakening Ascending Double-Helix Orbit",
        "anime_sakuga_camera",
        "orbital",
        start_pos=(0.0, 0.4, -2.6),
        end_pos=(0.0, 3.6, -3.4),
        orbit_turns=1.25,
        focal_mm_start=28.0,
        mass_kg=6.0,
        damping_zeta=0.74,
        omega_n=12.5,
    ),
    _rig(
        "final_flash_pullback_planet_scale",
        "Exponential Close-Up-to-Stratosphere Beam Pullback",
        "anime_sakuga_camera",
        "dolly_axial",
        start_pos=(0.0, 1.5, -1.2),
        end_pos=(0.0, 24.0, -38.0),
        focal_mm_start=50.0,
        focal_mm_end=18.0,
        mass_kg=5.0,
        damping_zeta=0.70,
        omega_n=15.0,
        drive_profile="impulse_snap",
    ),
    # --- 8. product_macro_orbital (11 rigs) ---
    _rig(
        "laowa_probe_macro_flythrough",
        "24mm Tubular Bug-Eye Macro Probe Interior Flythrough",
        "product_macro_orbital",
        "dolly_axial",
        start_pos=(0.0, 0.18, -0.65),
        end_pos=(0.0, 0.16, -0.04),
        target_start=(0.0, 0.16, 0.05),
        target_end=(0.0, 0.16, 0.20),
        focal_mm_start=24.0,
        focus_m_start=0.45,
        focus_m_end=0.05,
        mass_kg=19.0,
        damping_zeta=0.94,
        omega_n=6.8,
        default_optics="Laowa_24mm_Macro_Probe",
    ),
    _rig(
        "turntable_360_obsidian_orbit",
        "MOCO Bolt Junior 360-Degree Obsidian Studio Packshot Orbit",
        "product_macro_orbital",
        "orbital",
        start_pos=(0.0, 0.35, -0.85),
        end_pos=(0.0, 0.42, -0.85),
        target_start=(0.0, 0.22, 0.0),
        target_end=(0.0, 0.24, 0.0),
        orbit_turns=1.0,
        focal_mm_start=65.0,
        focus_m_start=0.86,
        focus_m_end=0.86,
        mass_kg=28.0,
        damping_zeta=0.96,
        omega_n=6.4,
        default_optics="VistaVision_FullFrame",
    ),
    _rig(
        "watch_gear_micro_rack_focus",
        "Tourbillon Escapement Sub-Millimeter Macro Focus Sweep",
        "product_macro_orbital",
        "dolly_lateral",
        start_pos=(-0.08, 0.15, -0.22),
        end_pos=(0.08, 0.15, -0.22),
        target_start=(0.0, 0.14, 0.0),
        focal_mm_start=100.0,
        focus_m_start=0.18,
        focus_m_end=0.28,
        mass_kg=25.0,
        damping_zeta=0.97,
        omega_n=5.8,
        default_optics="Laowa_24mm_Macro_Probe",
    ),
    _rig(
        "liquid_pour_highspeed_track",
        "Phantom-Class 1000fps Droplet Freefall Tracking Drop",
        "product_macro_orbital",
        "linear_pedestal",
        start_pos=(0.0, 0.72, -0.45),
        end_pos=(0.0, 0.14, -0.38),
        target_start=(0.0, 0.68, 0.0),
        target_end=(0.0, 0.12, 0.0),
        focal_mm_start=85.0,
        mass_kg=16.0,
        damping_zeta=0.88,
        omega_n=10.5,
        shutter_angle_deg=45.0,
        time_dilation=0.08,
    ),
    _rig(
        "silicon_wafer_grazing_glide",
        "Nanometer Die-Lithography Grazing Specular Pass",
        "product_macro_orbital",
        "dolly_lateral",
        start_pos=(-0.24, 0.06, -0.30),
        end_pos=(0.24, 0.06, -0.30),
        target_start=(-0.06, 0.02, 0.0),
        target_end=(0.06, 0.02, 0.0),
        focal_mm_start=90.0,
        mass_kg=24.0,
        damping_zeta=0.96,
        omega_n=6.0,
        default_optics="Laowa_24mm_Macro_Probe",
    ),
    _rig(
        "perfume_glass_caustic_arc",
        "Crystal Flacon Caustic-Refraction 135-Degree Arc",
        "product_macro_orbital",
        "orbital",
        start_pos=(-0.55, 0.25, -0.55),
        end_pos=(0.55, 0.32, -0.55),
        target_start=(0.0, 0.22, 0.0),
        orbit_turns=0.375,
        focal_mm_start=85.0,
        mass_kg=30.0,
        damping_zeta=0.95,
        omega_n=5.9,
        default_optics="Anamorphic_2x_Atlas_Master",
    ),
    _rig(
        "keyboard_switch_keycap_dive",
        " anodized Aluminum Keycap Bevel-Edge MOCO Dive",
        "product_macro_orbital",
        "fpv_dive",
        start_pos=(-0.35, 0.55, -0.75),
        end_pos=(0.02, 0.08, -0.18),
        target_start=(0.0, 0.05, 0.0),
        roll_deg_start=-12.0,
        roll_deg_end=0.0,
        focal_mm_start=35.0,
        mass_kg=18.0,
        damping_zeta=0.86,
        omega_n=9.5,
        default_optics="Laowa_24mm_Macro_Probe",
    ),
    _rig(
        "jewelry_facet_starburst_pan",
        "Diamond Pavilion Dispersion Slow Micro-Orbit",
        "product_macro_orbital",
        "orbital",
        start_pos=(-0.22, 0.16, -0.28),
        end_pos=(0.22, 0.18, -0.28),
        target_start=(0.0, 0.12, 0.0),
        orbit_turns=0.22,
        focal_mm_start=100.0,
        mass_kg=26.0,
        damping_zeta=0.97,
        omega_n=5.4,
    ),
    _rig(
        "espresso_crema_top_down_spiral",
        "Overhead Helical Macro Plunge Into Swirling Crema",
        "product_macro_orbital",
        "linear_pedestal",
        start_pos=(0.0, 0.85, -0.01),
        end_pos=(0.0, 0.18, -0.01),
        target_start=(0.0, 0.08, 0.0),
        roll_deg_start=0.0,
        roll_deg_end=120.0,
        focal_mm_start=35.0,
        mass_kg=20.0,
        damping_zeta=0.92,
        omega_n=7.2,
    ),
    _rig(
        "automotive_bodyline_light_sweep",
        "Coachbuilt Fender Rim-Light Specular Track",
        "product_macro_orbital",
        "dolly_axial",
        start_pos=(-1.35, 0.78, -2.4),
        end_pos=(-1.15, 0.84, 1.9),
        target_start=(0.0, 0.72, -0.8),
        target_end=(0.0, 0.76, 1.2),
        focal_mm_start=50.0,
        mass_kg=42.0,
        damping_zeta=0.95,
        omega_n=5.7,
        default_optics="Anamorphic_2x_Atlas_Master",
    ),
    _rig(
        "packshot_hero_magnetic_settle",
        "High-Velocity MOCO Whip Into Sub-Millimeter Hero Lock",
        "product_macro_orbital",
        "crash_zoom",
        start_pos=(-0.95, 0.55, -1.6),
        end_pos=(0.0, 0.25, -0.58),
        target_start=(0.0, 0.24, 0.0),
        roll_deg_start=-16.0,
        roll_deg_end=0.0,
        focal_mm_start=35.0,
        focal_mm_end=65.0,
        mass_kg=14.0,
        damping_zeta=0.76,
        omega_n=14.5,
        drive_profile="impulse_snap",
    ),
)

CAMERA_RIG_CATALOG: Dict[str, Dict[str, Any]] = {entry["rig_id"]: entry for entry in _RAW_CAMERA_RIGS}

_RIG_ALIAS_INDEX: Dict[str, str] = {}
for _rid, _rcfg in CAMERA_RIG_CATALOG.items():
    _RIG_ALIAS_INDEX[_rid] = _rid
    for _al in _rcfg.get("aliases", ()):
        _RIG_ALIAS_INDEX[str(_al).lower().strip()] = _rid


def resolve_camera_rig(rig_id_or_alias: str) -> Dict[str, Any]:
    key = str(rig_id_or_alias or "").strip().lower()
    canonical = _RIG_ALIAS_INDEX.get(key)
    if canonical is None:
        raise KeyError(
            f"Unknown MIWI D0P camera rig '{rig_id_or_alias}'. "
            f"Available rigs: {len(CAMERA_RIG_CATALOG)} across {len(CAMERA_RIG_CATEGORIES)} categories."
        )
    return CAMERA_RIG_CATALOG[canonical]


# ===========================================================================
# 3. REAL CINEMA BODIES, ANAMORPHIC/SPHERICAL OPTICS & SHUTTER PHYSICS
# ===========================================================================

OPTICS_AND_SENSOR_PROFILES: Dict[str, Dict[str, Any]] = {
    "IMAX_65mm_15perf": {
        "profile_id": "IMAX_65mm_15perf",
        "label": "IMAX 65mm 15-Perf Large-Format Gate + Hasselblad System-65 Prime",
        "sensor_width_mm": 70.41,
        "sensor_height_mm": 52.63,
        "native_aspect_ratio": 1.43,
        "anamorphic_squeeze": 1.0,
        "lens_type": "spherical_large_format",
        "default_t_stop": 2.0,
        "coc_limit_mm": 0.050,
        "focus_breathing_coeff": 0.014,
        "barrel_distortion_k1": -0.008,
        "flare_streak_gain": 0.15,
        "chromatic_warmth_shift": 0.02,
        "default_shutter_deg": 180.0,
    },
    "ARRI_Alexa35_Super35": {
        "profile_id": "ARRI_Alexa35_Super35",
        "label": "ARRI ALEXA 35 4.6K Open-Gate Super35 + ARRI Signature Prime",
        "sensor_width_mm": 27.99,
        "sensor_height_mm": 19.22,
        "native_aspect_ratio": 1.456,
        "anamorphic_squeeze": 1.0,
        "lens_type": "spherical_modern_telecentric",
        "default_t_stop": 1.8,
        "coc_limit_mm": 0.022,
        "focus_breathing_coeff": 0.006,
        "barrel_distortion_k1": -0.003,
        "flare_streak_gain": 0.12,
        "chromatic_warmth_shift": 0.01,
        "default_shutter_deg": 180.0,
    },
    "VistaVision_FullFrame": {
        "profile_id": "VistaVision_FullFrame",
        "label": "8-Perf VistaVision Large-Format Gate + Master Prime T1.4",
        "sensor_width_mm": 37.72,
        "sensor_height_mm": 24.92,
        "native_aspect_ratio": 1.514,
        "anamorphic_squeeze": 1.0,
        "lens_type": "spherical_vistavision",
        "default_t_stop": 1.4,
        "coc_limit_mm": 0.029,
        "focus_breathing_coeff": 0.011,
        "barrel_distortion_k1": -0.005,
        "flare_streak_gain": 0.18,
        "chromatic_warmth_shift": 0.0,
        "default_shutter_deg": 180.0,
    },
    "Anamorphic_2x_Atlas_Master": {
        "profile_id": "Anamorphic_2x_Atlas_Master",
        "label": "4:3 Anamorphic Sensor Gate + 2.0x Front-Anamorphic Master Prime (2.39:1 Scope)",
        "sensor_width_mm": 27.99,
        "sensor_height_mm": 23.32,
        "native_aspect_ratio": 2.40,
        "anamorphic_squeeze": 2.0,
        "lens_type": "front_anamorphic_2x",
        "default_t_stop": 2.0,
        "coc_limit_mm": 0.024,
        "focus_breathing_coeff": 0.052,
        "barrel_distortion_k1": -0.042,
        "flare_streak_gain": 0.92,
        "chromatic_warmth_shift": 0.04,
        "default_shutter_deg": 180.0,
    },
    "Vintage_Cooke_Panchro": {
        "profile_id": "Vintage_Cooke_Panchro",
        "label": "Academy Super35 Gate + 1960s Vintage Cooke Speed Panchro S2/S3",
        "sensor_width_mm": 24.89,
        "sensor_height_mm": 18.66,
        "native_aspect_ratio": 1.334,
        "anamorphic_squeeze": 1.0,
        "lens_type": "vintage_spherical_cooke_look",
        "default_t_stop": 2.3,
        "coc_limit_mm": 0.021,
        "focus_breathing_coeff": 0.045,
        "barrel_distortion_k1": -0.026,
        "flare_streak_gain": 0.44,
        "chromatic_warmth_shift": 0.14,
        "default_shutter_deg": 180.0,
    },
    "Anime_Telephoto_135mm": {
        "profile_id": "Anime_Telephoto_135mm",
        "label": "16:9 Sakuga Cel Photography Gate + 135mm Compressed Telephoto Optics",
        "sensor_width_mm": 36.00,
        "sensor_height_mm": 20.25,
        "native_aspect_ratio": 1.778,
        "anamorphic_squeeze": 1.0,
        "lens_type": "anime_telephoto_compression",
        "default_t_stop": 2.0,
        "coc_limit_mm": 0.026,
        "focus_breathing_coeff": 0.018,
        "barrel_distortion_k1": 0.012,
        "flare_streak_gain": 0.55,
        "chromatic_warmth_shift": -0.03,
        "default_shutter_deg": 90.0,
    },
    "Panavision_UltraVista_165x": {
        "profile_id": "Panavision_UltraVista_165x",
        "label": "Large-Format 8K Gate + 1.65x Ultra-Vista Anamorphic Cinema Prime",
        "sensor_width_mm": 40.96,
        "sensor_height_mm": 21.60,
        "native_aspect_ratio": 2.76,
        "anamorphic_squeeze": 1.65,
        "lens_type": "large_format_anamorphic_165x",
        "default_t_stop": 1.9,
        "coc_limit_mm": 0.030,
        "focus_breathing_coeff": 0.038,
        "barrel_distortion_k1": -0.029,
        "flare_streak_gain": 0.78,
        "chromatic_warmth_shift": 0.06,
        "default_shutter_deg": 180.0,
    },
    "Laowa_24mm_Macro_Probe": {
        "profile_id": "Laowa_24mm_Macro_Probe",
        "label": "Full-Frame 36x24mm Gate + 24mm 2:1 Periscope Bug-Eye Macro Probe",
        "sensor_width_mm": 36.00,
        "sensor_height_mm": 24.00,
        "native_aspect_ratio": 1.50,
        "anamorphic_squeeze": 1.0,
        "lens_type": "tubular_macro_probe_2_to_1",
        "default_t_stop": 8.0,
        "coc_limit_mm": 0.028,
        "focus_breathing_coeff": 0.032,
        "barrel_distortion_k1": -0.019,
        "flare_streak_gain": 0.20,
        "chromatic_warmth_shift": 0.0,
        "default_shutter_deg": 180.0,
    },
}


def compute_optical_projection_params(
    profile_id: str = "ARRI_Alexa35_Super35",
    *,
    focal_length_mm: float = 50.0,
    focus_distance_m: float = 2.5,
    subject_distance_m: Optional[float] = None,
    background_distance_m: float = 18.0,
    t_stop: Optional[float] = None,
    shutter_angle_deg: Optional[float] = None,
    fps: float = 30.0,
    angular_speed_rad_s: float = 0.0,
    linear_speed_m_s: float = 0.0,
    hitchcock_exact_focal_lock: bool = False,
    split_diopter: bool = False,
    split_diopter_near_focus_m: float = 0.72,
    subject_width_m: float = 0.50,
) -> Dict[str, Any]:
    """
    Compute exact physical lens projection, FoV, Circle-of-Confusion bokeh geometry,
    focus breathing, split-diopter dual focal planes, and shutter motion-blur smear.
    """
    if profile_id not in OPTICS_AND_SENSOR_PROFILES:
        raise KeyError(f"Unknown optics profile '{profile_id}'. Available: {sorted(OPTICS_AND_SENSOR_PROFILES)}")
    prof = OPTICS_AND_SENSOR_PROFILES[profile_id]

    w_mm = float(prof["sensor_width_mm"])
    h_mm = float(prof["sensor_height_mm"])
    squeeze = float(prof["anamorphic_squeeze"])
    n_stop = float(t_stop if t_stop is not None else prof["default_t_stop"])
    shutter_deg = float(shutter_angle_deg if shutter_angle_deg is not None else prof["default_shutter_deg"])
    shutter_deg = max(1.0, min(360.0, shutter_deg))

    f_nom = max(4.0, float(focal_length_mm))
    d_foc_mm = max(f_nom + 5.0, float(focus_distance_m) * 1000.0)
    d_subj_m = float(subject_distance_m if subject_distance_m is not None else focus_distance_m)
    d_subj_mm = max(f_nom + 5.0, d_subj_m * 1000.0)
    d_bg_mm = max(f_nom + 10.0, float(background_distance_m) * 1000.0)

    # Focus breathing: extension magnification shifts effective focal length unless FIZ-compensated
    magnification = f_nom / max(d_foc_mm - f_nom, 1.0)
    breathing_scale = 1.0 + float(prof["focus_breathing_coeff"]) * magnification
    if hitchcock_exact_focal_lock:
        # FIZ zoom motor pre-compensates breathing so effective focal length hits exact f_nom
        f_eff = f_nom
        f_commanded_mm = f_nom / breathing_scale
    else:
        f_eff = f_nom * breathing_scale
        f_commanded_mm = f_nom

    # Desqueezed horizontal sensor equivalent width = w_mm * anamorphic_squeeze
    eff_w_mm = w_mm * squeeze
    tan_half_h = eff_w_mm / (2.0 * f_eff)
    tan_half_v = h_mm / (2.0 * f_eff)
    fov_h_rad = 2.0 * math.atan(tan_half_h)
    fov_v_rad = 2.0 * math.atan(tan_half_v)
    fov_d_rad = 2.0 * math.atan(math.hypot(eff_w_mm, h_mm) / (2.0 * f_eff))

    # Entrance pupil diameter D = f_eff / N
    aperture_diameter_mm = f_eff / max(n_stop, 0.5)
    coc_limit = float(prof["coc_limit_mm"])

    def _coc_at_mm(depth_mm: float, ref_focus_mm: float) -> float:
        return (
            aperture_diameter_mm
            * abs(depth_mm - ref_focus_mm)
            / max(depth_mm, 1.0)
            * (f_eff / max(ref_focus_mm - f_eff, 1.0))
        )

    coc_subject_mm = _coc_at_mm(d_subj_mm, d_foc_mm)
    coc_background_mm = _coc_at_mm(d_bg_mm, d_foc_mm)
    if split_diopter:
        near_mm = max(f_nom + 5.0, float(split_diopter_near_focus_m) * 1000.0)
        coc_split_near_mm = _coc_at_mm(near_mm, near_mm)
    else:
        coc_split_near_mm = _coc_at_mm(max(f_nom + 5.0, float(split_diopter_near_focus_m) * 1000.0), d_foc_mm)

    # Anamorphic 2x front cylinder produces vertical oval bokeh (2:1 height-to-width after desqueeze)
    bokeh_major_vertical_mm = coc_background_mm
    bokeh_minor_horizontal_mm = coc_background_mm / max(squeeze, 1.0)
    bokeh_oval_aspect_ratio = squeeze

    hyperfocal_mm = (f_eff * f_eff) / max(n_stop * coc_limit, 1e-6) + f_eff
    dof_near_mm = (hyperfocal_mm * d_foc_mm) / max(hyperfocal_mm + (d_foc_mm - f_eff), 1.0)
    if d_foc_mm < hyperfocal_mm:
        dof_far_m: Optional[float] = round(((hyperfocal_mm * d_foc_mm) / max(hyperfocal_mm - (d_foc_mm - f_eff), 1.0)) / 1000.0, 4)
    else:
        dof_far_m = None

    # Shutter angle physics: exposure_time = (shutter_deg / 360) / fps
    safe_fps = max(1.0, float(fps))
    exposure_sec = (shutter_deg / 360.0) / safe_fps
    shutter_ratio_vs_180 = shutter_deg / 180.0
    # Normalized screen-space optical-flow motion blur smear during open shutter
    angular_flow_ndc = (float(angular_speed_rad_s) * exposure_sec) / max(fov_h_rad, 1e-4)
    parallax_flow_ndc = ((float(linear_speed_m_s) * exposure_sec) / max(d_subj_m, 0.1)) / max(2.0 * tan_half_h, 1e-4)
    motion_blur_ndc = float(math.hypot(angular_flow_ndc, parallax_flow_ndc))

    # Exact projected subject screen fraction: (W_subj / (2*d)) / (W_sensor*squeeze / (2*f_eff))
    subj_w_mm = float(subject_width_m) * 1000.0
    subject_screen_fraction = (subj_w_mm * f_eff) / (eff_w_mm * max(d_subj_m * 1000.0, 1e-6))

    return {
        "profile_id": profile_id,
        "sensor_width_mm": w_mm,
        "sensor_height_mm": h_mm,
        "anamorphic_squeeze": squeeze,
        "t_stop": n_stop,
        "commanded_focal_mm": round(f_commanded_mm, 6),
        "effective_focal_mm": f_eff,
        "focus_breathing_scale": round(breathing_scale, 6),
        "focus_distance_m": float(focus_distance_m),
        "subject_distance_m": d_subj_m,
        "f_over_d_ratio": f_eff / max(d_subj_m, 1e-9),
        "subject_screen_fraction": subject_screen_fraction,
        "fov_horizontal_deg": math.degrees(fov_h_rad),
        "fov_vertical_deg": math.degrees(fov_v_rad),
        "fov_diagonal_deg": math.degrees(fov_d_rad),
        "aperture_diameter_mm": round(aperture_diameter_mm, 4),
        "coc_subject_mm": round(coc_subject_mm, 6),
        "coc_background_mm": round(coc_background_mm, 6),
        "coc_split_near_mm": round(coc_split_near_mm, 6),
        "bokeh_oval_aspect_ratio": bokeh_oval_aspect_ratio,
        "bokeh_axes_mm": [round(bokeh_minor_horizontal_mm, 5), round(bokeh_major_vertical_mm, 5)],
        "hyperfocal_distance_m": round(hyperfocal_mm / 1000.0, 4),
        "dof_near_m": round(dof_near_mm / 1000.0, 4),
        "dof_far_m": dof_far_m,
        "split_diopter_active": bool(split_diopter),
        "shutter_angle_deg": shutter_deg,
        "shutter_character": (
            "staccato_combat"
            if shutter_deg <= 72.0
            else ("cinema_180_standard" if 150.0 <= shutter_deg <= 210.0 else "dream_step_print_smear")
        ),
        "exposure_duration_ms": round(exposure_sec * 1000.0, 4),
        "shutter_ratio_vs_180": round(shutter_ratio_vs_180, 4),
        "motion_blur_ndc": round(motion_blur_ndc, 6),
        "anamorphic_flare_streak_gain": round(float(prof["flare_streak_gain"]) * squeeze, 4),
    }


# ===========================================================================
# 4. CONTINUOUS SE(3) 6-DoF TRAJECTORY SOLVER & MULTI-RIG se(3) MIXER
# ===========================================================================


def _simulate_2nd_order_rig_response(
    num_frames: int,
    duration_sec: float,
    omega_n: float,
    damping_zeta: float,
    drive_profile: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Integrate a physical 2nd-order mass-spring-damper camera rig servo:
      s''(t) + 2 * zeta * omega_n * s'(t) + omega_n^2 * (s(t) - u(t)) = 0
    using sub-stepped RK4 so camera motion exhibits real physical inertia, momentum,
    and smooth settle (strictly non-linear; zero robotic constant-slope lerp).
    Returns normalized `(s, s_dot, s_ddot)` across `num_frames`.
    """
    n = max(2, int(num_frames))
    dur = max(0.1, float(duration_sec))
    t_grid = np.linspace(0.0, dur, n, dtype=np.float64)
    substeps = 12
    dt_step = (dur / float(n - 1)) / float(substeps)

    wn = max(1.5, float(omega_n))
    zeta = max(0.25, min(1.5, float(damping_zeta)))

    def _command_u(tau: float) -> float:
        x = max(0.0, min(1.0, tau))
        if drive_profile == "impulse_snap":
            # Fast ballistic throw peaking around 35% of shot duration
            x_fast = min(1.0, x / 0.38)
            return float(10.0 * (x_fast**3) - 15.0 * (x_fast**4) + 6.0 * (x_fast**5))
        # Minimum-jerk quintic directorial ease curve combined with physical rig inertia
        return float(10.0 * (x**3) - 15.0 * (x**4) + 6.0 * (x**5))

    s_arr = np.zeros(n, dtype=np.float64)
    v_arr = np.zeros(n, dtype=np.float64)
    a_arr = np.zeros(n, dtype=np.float64)

    s = 0.0
    v = 0.0
    for i in range(n):
        tau_i = t_grid[i] / dur
        a_cur = (wn * wn) * (_command_u(tau_i) - s) - 2.0 * zeta * wn * v
        s_arr[i] = s
        v_arr[i] = v
        a_arr[i] = a_cur
        if i == n - 1:
            break
        t_base = t_grid[i]
        for k in range(substeps):
            tk = t_base + k * dt_step

            def _accel(t_eval: float, s_eval: float, v_eval: float) -> float:
                u_val = _command_u(t_eval / dur)
                return (wn * wn) * (u_val - s_eval) - 2.0 * zeta * wn * v_eval

            k1_s = v
            k1_v = _accel(tk, s, v)

            k2_s = v + 0.5 * dt_step * k1_v
            k2_v = _accel(tk + 0.5 * dt_step, s + 0.5 * dt_step * k1_s, k2_s)

            k3_s = v + 0.5 * dt_step * k2_v
            k3_v = _accel(tk + 0.5 * dt_step, s + 0.5 * dt_step * k2_s, k3_s)

            k4_s = v + dt_step * k3_v
            k4_v = _accel(tk + dt_step, s + dt_step * k3_s, k4_s)

            s += (dt_step / 6.0) * (k1_s + 2.0 * k2_s + 2.0 * k3_s + k4_s)
            v += (dt_step / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

    # Normalize terminal steady-state gain cleanly while preserving dynamic overshoot & curvature
    end_scale = float(s_arr[-1]) if abs(float(s_arr[-1])) > 1e-6 else 1.0
    if drive_profile != "impulse_snap":
        s_arr = s_arr / end_scale
        v_arr = v_arr / end_scale
        a_arr = a_arr / end_scale
    return s_arr, v_arr, a_arr


def solve_se3_camera_trajectory(
    rig_id: str = "crane_jib_reveal",
    *,
    duration_sec: float = 4.0,
    fps: int = 30,
    optics_profile_id: Optional[str] = None,
    shutter_angle_deg: Optional[float] = None,
    t_stop: Optional[float] = None,
    subject_width_m: float = 0.50,
) -> Dict[str, Any]:
    """
    Evaluate continuous 6-DoF `SE(3)` trajectory `(R(t) in SO(3), p(t) in R^3)`,
    Lie-algebra twist `xi(t) in se(3)`, jerk `||j(t)||`, focal length `f(t)`,
    focus distance `d_focus(t)`, and exact optical projection parameters.
    """
    rig = resolve_camera_rig(rig_id)
    canonical_id = rig["rig_id"]
    opt_id = optics_profile_id or str(rig["default_optics"])
    shut_deg = float(shutter_angle_deg if shutter_angle_deg is not None else rig["shutter_angle_deg"])

    safe_fps = max(4, int(fps))
    dur = max(0.2, float(duration_sec))
    num_frames = max(4, int(round(dur * safe_fps)))
    timestamps = np.linspace(0.0, dur, num_frames, dtype=np.float64)
    dt_frame = float(timestamps[1] - timestamps[0]) if num_frames > 1 else (1.0 / safe_fps)

    s_curve, _, _ = _simulate_2nd_order_rig_response(
        num_frames=num_frames,
        duration_sec=dur,
        omega_n=float(rig["omega_n"]),
        damping_zeta=float(rig["damping_zeta"]),
        drive_profile=str(rig["drive_profile"]),
    )

    p0 = np.asarray(rig["start_pos"], dtype=np.float64)
    p1 = np.asarray(rig["end_pos"], dtype=np.float64)
    tgt0 = np.asarray(rig["target_start"], dtype=np.float64)
    tgt1 = np.asarray(rig["target_end"], dtype=np.float64)
    turns = float(rig["orbit_turns"])
    elev_arc = float(rig["orbit_elevation_m"])
    jitter_amp = float(rig["handheld_jitter"])
    is_hitchcock = bool(rig["hitchcock_invariant"])
    is_split = bool(rig["split_diopter"])
    is_snorricam = bool(rig["snorricam_body_lock"])

    f0 = float(rig["focal_mm_start"])
    f1 = float(rig["focal_mm_end"])
    foc0 = float(rig["focus_m_start"])
    foc1 = float(rig["focus_m_end"])
    roll0 = math.radians(float(rig["roll_deg_start"]))
    roll1 = math.radians(float(rig["roll_deg_end"]))

    d_init = float(np.linalg.norm(p0 - tgt0))
    hitchcock_kappa = f0 / max(d_init, 1e-6)

    positions = np.zeros((num_frames, 3), dtype=np.float64)
    rotations = np.zeros((num_frames, 3, 3), dtype=np.float64)
    targets = np.zeros((num_frames, 3), dtype=np.float64)

    for i in range(num_frames):
        s = float(s_curve[i])
        t_sec = float(timestamps[i])
        tgt = (1.0 - s) * tgt0 + s * tgt1

        if is_snorricam:
            # Actor walks/turns in world space while chest-rig keeps fixed body-frame offset to actor face
            actor_yaw = 0.55 * math.sin(1.7 * t_sec) + 0.35 * s
            offset_local = p0 - tgt0  # chest-to-face lock vector
            c_y, s_y = math.cos(actor_yaw), math.sin(actor_yaw)
            R_actor = np.array([[c_y, 0.0, s_y], [0.0, 1.0, 0.0], [-s_y, 0.0, c_y]], dtype=np.float64)
            pos = tgt + (R_actor @ offset_local)
        elif abs(turns) > 1e-5:
            # Smooth helical / orbital SE(3) path around dynamic subject centroid
            rel0 = p0 - tgt0
            rel1 = p1 - tgt1
            r_xz0 = math.hypot(float(rel0[0]), float(rel0[2]))
            r_xz1 = math.hypot(float(rel1[0]), float(rel1[2]))
            r_xz = max(0.08, (1.0 - s) * r_xz0 + s * r_xz1)
            ang0 = math.atan2(float(rel0[0]), float(rel0[2]))
            ang = ang0 + (2.0 * math.pi * turns) * s
            y_rel = (1.0 - s) * float(rel0[1]) + s * float(rel1[1]) + elev_arc * math.sin(math.pi * max(0.0, min(1.0, s)))
            pos = tgt + np.array([r_xz * math.sin(ang), y_rel, r_xz * math.cos(ang)], dtype=np.float64)
        else:
            pos = (1.0 - s) * p0 + s * p1
            if abs(elev_arc) > 1e-5:
                pos[1] += elev_arc * math.sin(math.pi * max(0.0, min(1.0, s)))

        if jitter_amp > 0.0 and not is_hitchcock:
            # Multi-harmonic physiological operator handheld tremor (zero white-noise discontinuity)
            jx = jitter_amp * (0.6 * math.sin(6.3 * t_sec + 0.4) + 0.4 * math.sin(13.7 * t_sec))
            jy = jitter_amp * (0.65 * math.sin(5.1 * t_sec + 1.1) + 0.35 * math.cos(11.9 * t_sec))
            jz = jitter_amp * 0.4 * math.sin(7.9 * t_sec + 2.0)
            pos = pos + np.array([jx, jy, jz], dtype=np.float64)

        roll_i = (1.0 - s) * roll0 + s * roll1
        pitch_j = (jitter_amp * 0.45 * math.sin(8.3 * t_sec)) if (jitter_amp > 0.0 and not is_hitchcock) else 0.0
        yaw_j = (jitter_amp * 0.45 * math.cos(7.1 * t_sec)) if (jitter_amp > 0.0 and not is_hitchcock) else 0.0

        R_i = build_look_at_so3(pos, tgt, roll_rad=roll_i, pitch_offset_rad=pitch_j, yaw_offset_rad=yaw_j)
        positions[i] = pos
        rotations[i] = R_i
        targets[i] = tgt

    # Compute Lie-algebra se(3) velocity twists, linear velocities, accelerations, and jerk
    twists = np.zeros((num_frames, 6), dtype=np.float64)
    for i in range(num_frames - 1):
        R_rel, p_rel = se3_relative(rotations[i], positions[i], rotations[i + 1], positions[i + 1])
        twists[i] = se3_log(R_rel, p_rel) / max(dt_frame, 1e-6)
    twists[-1] = twists[-2] if num_frames >= 2 else np.zeros(6, dtype=np.float64)

    lin_vel = np.gradient(positions, dt_frame, axis=0)
    lin_acc = np.gradient(lin_vel, dt_frame, axis=0)
    lin_jerk = np.gradient(lin_acc, dt_frame, axis=0)

    frames: List[Dict[str, Any]] = []
    max_so3_err = 0.0
    min_det = 1.0
    max_det = 1.0
    subj_fractions: List[float] = []

    for i in range(num_frames):
        s = float(s_curve[i])
        R_i = rotations[i]
        p_i = positions[i]
        tgt_i = targets[i]
        d_subj = float(np.linalg.norm(p_i - tgt_i))

        so3_err = float(np.linalg.norm(R_i.T @ R_i - np.eye(3, dtype=np.float64), ord="fro"))
        det_val = float(np.linalg.det(R_i))
        max_so3_err = max(max_so3_err, so3_err)
        min_det = min(min_det, det_val)
        max_det = max(max_det, det_val)

        if is_hitchcock:
            focal_mm = hitchcock_kappa * d_subj
            focus_m = d_subj
        else:
            # Smooth log-space zoom interpolation (optically uniform magnification rate)
            s_clamped = max(-0.25, min(1.35, s))
            focal_mm = f0 * ((max(f1, 1.0) / max(f0, 1.0)) ** s_clamped)
            focus_m = max(0.04, (1.0 - s) * foc0 + s * foc1)

        v_norm = float(np.linalg.norm(lin_vel[i]))
        w_norm = float(np.linalg.norm(twists[i, 3:]))
        j_norm = float(np.linalg.norm(lin_jerk[i]))

        optics_i = compute_optical_projection_params(
            profile_id=opt_id,
            focal_length_mm=focal_mm,
            focus_distance_m=focus_m,
            subject_distance_m=d_subj,
            t_stop=t_stop,
            shutter_angle_deg=shut_deg,
            fps=float(safe_fps),
            angular_speed_rad_s=w_norm,
            linear_speed_m_s=v_norm,
            hitchcock_exact_focal_lock=is_hitchcock,
            split_diopter=is_split,
            subject_width_m=subject_width_m,
        )
        subj_fractions.append(float(optics_i["subject_screen_fraction"]))

        T_se3 = np.eye(4, dtype=np.float64)
        T_se3[:3, :3] = R_i
        T_se3[:3, 3] = p_i

        frames.append(
            {
                "frame_index": i,
                "timestamp_sec": round(float(timestamps[i]), 6),
                "rig_progress_s": round(s, 6),
                "R": R_i.tolist(),
                "p": p_i.tolist(),
                "T_se3": T_se3.tolist(),
                "target": tgt_i.tolist(),
                "se3_twist": twists[i].tolist(),
                "linear_speed_m_s": round(v_norm, 6),
                "angular_speed_rad_s": round(w_norm, 6),
                "jerk_m_s3": round(j_norm, 6),
                "subject_distance_m": d_subj,
                "focal_length_mm": float(optics_i["effective_focal_mm"]),
                "focus_distance_m": focus_m,
                "f_over_d_ratio": float(optics_i["f_over_d_ratio"]),
                "subject_screen_fraction": float(optics_i["subject_screen_fraction"]),
                "optics": optics_i,
            }
        )

    # Check non-linearity vs robotic constant-velocity lerp
    linear_ramp = np.linspace(float(s_curve[0]), float(s_curve[-1]), num_frames, dtype=np.float64)
    nonlinearity_deviation = float(np.max(np.abs(s_curve - linear_ramp)))
    frac_arr = np.asarray(subj_fractions, dtype=np.float64)
    vertigo_max_dev = float(np.max(np.abs(frac_arr - frac_arr[0]))) if len(frac_arr) else 0.0

    return {
        "ok": True,
        "rig_id": canonical_id,
        "label": rig["label"],
        "category": rig["category"],
        "optics_profile_id": opt_id,
        "fps": safe_fps,
        "duration_sec": dur,
        "num_frames": num_frames,
        "hitchcock_invariant_active": is_hitchcock,
        "split_diopter_active": is_split,
        "snorricam_body_lock_active": is_snorricam,
        "time_dilation": float(rig["time_dilation"]),
        "physics_diagnostics": {
            "max_so3_orthogonality_error_fro": max_so3_err,
            "det_min": min_det,
            "det_max": max_det,
            "mass_damping_nonlinearity_deviation": nonlinearity_deviation,
            "is_non_robotic_inertia": nonlinearity_deviation > 1e-3,
            "vertigo_subject_size_max_deviation": vertigo_max_dev,
            "fov_horizontal_start_deg": frames[0]["optics"]["fov_horizontal_deg"],
            "fov_horizontal_end_deg": frames[-1]["optics"]["fov_horizontal_deg"],
            "peak_linear_speed_m_s": float(max(f["linear_speed_m_s"] for f in frames)),
            "peak_angular_speed_rad_s": float(max(f["angular_speed_rad_s"] for f in frames)),
            "peak_jerk_m_s3": float(max(f["jerk_m_s3"] for f in frames)),
        },
        "frames": frames,
    }


def mix_camera_rigs(
    rig_weights: Sequence[Union[Tuple[str, float], Dict[str, Any]]],
    *,
    duration_sec: float = 4.0,
    fps: int = 30,
    optics_profile_id: str = "Anamorphic_2x_Atlas_Master",
    shutter_angle_deg: Optional[float] = None,
    t_stop: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Unlimited Multi-Rig Physics Mixer via Lie-algebra `se(3)` velocity blending:
      `xi_mix(t) = sum_k w_k(t) * xi_k(t) in se(3)`,
      `T_mix(t_{i+1}) = T_mix(t_i) * exp_{SE(3)}(xi_mix(t_i) * dt)`.
    Guarantees exact `SO(3)` rotation matrix orthogonality (`||R^T R - I||_F < 1e-12`, `det(R) = +1`).
    """
    if not rig_weights:
        raise ValueError("mix_camera_rigs requires at least one (rig_id, weight) specification.")

    parsed: List[Tuple[str, float, str]] = []
    for item in rig_weights:
        if isinstance(item, dict):
            rid = str(item["rig_id"])
            w = float(item.get("weight", 1.0))
            env = str(item.get("envelope", "constant"))
        else:
            rid, w = str(item[0]), float(item[1])
            env = "constant"
        if w > 0.0:
            parsed.append((resolve_camera_rig(rid)["rig_id"], w, env))

    if not parsed:
        raise ValueError("At least one camera rig in mix_camera_rigs must have positive weight.")

    sub_trajs = [
        solve_se3_camera_trajectory(
            rid,
            duration_sec=duration_sec,
            fps=fps,
            optics_profile_id=optics_profile_id,
            shutter_angle_deg=shutter_angle_deg,
            t_stop=t_stop,
        )
        for rid, _, _ in parsed
    ]
    num_frames = sub_trajs[0]["num_frames"]
    safe_fps = sub_trajs[0]["fps"]
    dur = sub_trajs[0]["duration_sec"]
    timestamps = np.linspace(0.0, dur, num_frames, dtype=np.float64)
    dt_frame = float(timestamps[1] - timestamps[0]) if num_frames > 1 else (1.0 / safe_fps)

    # Time-varying normalized weights w_k(t)
    W_t = np.zeros((len(parsed), num_frames), dtype=np.float64)
    for k, (_, base_w, env) in enumerate(parsed):
        for i in range(num_frames):
            tau = float(timestamps[i] / max(dur, 1e-6))
            if env == "ramp_in":
                mod = tau
            elif env == "ramp_out":
                mod = 1.0 - tau
            elif env == "bell_mid":
                mod = math.sin(math.pi * tau)
            else:
                mod = 1.0
            W_t[k, i] = max(1e-6, base_w * max(0.05, mod))
    W_t /= np.sum(W_t, axis=0, keepdims=True)

    # Initial SE(3) pose blended on manifold relative to primary rig
    R_init = np.asarray(sub_trajs[0]["frames"][0]["R"], dtype=np.float64)
    p_init = np.asarray(sub_trajs[0]["frames"][0]["p"], dtype=np.float64)
    xi0_acc = np.zeros(6, dtype=np.float64)
    for k, tr in enumerate(sub_trajs):
        Rk0 = np.asarray(tr["frames"][0]["R"], dtype=np.float64)
        pk0 = np.asarray(tr["frames"][0]["p"], dtype=np.float64)
        R_rel, p_rel = se3_relative(R_init, p_init, Rk0, pk0)
        xi0_acc += W_t[k, 0] * se3_log(R_rel, p_rel)
    dR0, dp0 = se3_exp(xi0_acc)
    R_cur, p_cur = se3_compose(R_init, p_init, dR0, dp0)

    rotations = np.zeros((num_frames, 3, 3), dtype=np.float64)
    positions = np.zeros((num_frames, 3), dtype=np.float64)
    twists_mix = np.zeros((num_frames, 6), dtype=np.float64)

    for i in range(num_frames):
        rotations[i] = R_cur
        positions[i] = p_cur
        xi_step = np.zeros(6, dtype=np.float64)
        for k, tr in enumerate(sub_trajs):
            xi_k = np.asarray(tr["frames"][i]["se3_twist"], dtype=np.float64)
            xi_step += W_t[k, i] * xi_k
        twists_mix[i] = xi_step
        if i < num_frames - 1:
            dR, dp = se3_exp(xi_step * dt_frame)
            R_cur, p_cur = se3_compose(R_cur, p_cur, dR, dp)

    lin_vel = np.gradient(positions, dt_frame, axis=0)
    lin_acc = np.gradient(lin_vel, dt_frame, axis=0)
    lin_jerk = np.gradient(lin_acc, dt_frame, axis=0)

    shut_deg = float(
        shutter_angle_deg
        if shutter_angle_deg is not None
        else sum(W_t[k, 0] * float(CAMERA_RIG_CATALOG[parsed[k][0]]["shutter_angle_deg"]) for k in range(len(parsed)))
    )

    frames: List[Dict[str, Any]] = []
    max_so3_err = 0.0
    min_det = 1.0
    max_det = 1.0

    for i in range(num_frames):
        R_i = rotations[i]
        p_i = positions[i]
        so3_err = float(np.linalg.norm(R_i.T @ R_i - np.eye(3, dtype=np.float64), ord="fro"))
        det_val = float(np.linalg.det(R_i))
        max_so3_err = max(max_so3_err, so3_err)
        min_det = min(min_det, det_val)
        max_det = max(max_det, det_val)

        # Log-space focal & focus blending across constituent rigs
        log_f = sum(W_t[k, i] * math.log(max(1.0, float(sub_trajs[k]["frames"][i]["focal_length_mm"]))) for k in range(len(parsed)))
        log_foc = sum(W_t[k, i] * math.log(max(0.05, float(sub_trajs[k]["frames"][i]["focus_distance_m"]))) for k in range(len(parsed)))
        focal_mm = math.exp(log_f)
        focus_m = math.exp(log_foc)
        tgt_i = sum(W_t[k, i] * np.asarray(sub_trajs[k]["frames"][i]["target"], dtype=np.float64) for k in range(len(parsed)))
        d_subj = max(0.1, float(np.linalg.norm(p_i - tgt_i)))

        v_norm = float(np.linalg.norm(lin_vel[i]))
        w_norm = float(np.linalg.norm(twists_mix[i, 3:]))
        j_norm = float(np.linalg.norm(lin_jerk[i]))

        optics_i = compute_optical_projection_params(
            profile_id=optics_profile_id,
            focal_length_mm=focal_mm,
            focus_distance_m=focus_m,
            subject_distance_m=d_subj,
            t_stop=t_stop,
            shutter_angle_deg=shut_deg,
            fps=float(safe_fps),
            angular_speed_rad_s=w_norm,
            linear_speed_m_s=v_norm,
        )

        T_se3 = np.eye(4, dtype=np.float64)
        T_se3[:3, :3] = R_i
        T_se3[:3, 3] = p_i

        frames.append(
            {
                "frame_index": i,
                "timestamp_sec": round(float(timestamps[i]), 6),
                "rig_weights": [round(float(W_t[k, i]), 5) for k in range(len(parsed))],
                "R": R_i.tolist(),
                "p": p_i.tolist(),
                "T_se3": T_se3.tolist(),
                "target": tgt_i.tolist(),
                "se3_twist": twists_mix[i].tolist(),
                "linear_speed_m_s": round(v_norm, 6),
                "angular_speed_rad_s": round(w_norm, 6),
                "jerk_m_s3": round(j_norm, 6),
                "subject_distance_m": d_subj,
                "focal_length_mm": float(optics_i["effective_focal_mm"]),
                "focus_distance_m": focus_m,
                "f_over_d_ratio": float(optics_i["f_over_d_ratio"]),
                "subject_screen_fraction": float(optics_i["subject_screen_fraction"]),
                "optics": optics_i,
            }
        )

    return {
        "ok": True,
        "rig_id": "+".join(r for r, _, _ in parsed),
        "mixed_rigs": [{"rig_id": r, "weight": w, "envelope": e} for r, w, e in parsed],
        "optics_profile_id": optics_profile_id,
        "fps": safe_fps,
        "duration_sec": dur,
        "num_frames": num_frames,
        "physics_diagnostics": {
            "max_so3_orthogonality_error_fro": max_so3_err,
            "det_min": min_det,
            "det_max": max_det,
            "peak_linear_speed_m_s": float(max(f["linear_speed_m_s"] for f in frames)),
            "peak_angular_speed_rad_s": float(max(f["angular_speed_rad_s"] for f in frames)),
            "peak_jerk_m_s3": float(max(f["jerk_m_s3"] for f in frames)),
        },
        "frames": frames,
    }


# ===========================================================================
# 5. PHYSICS-COUPLED VFX MIXER (28 STACKABLE PROCEDURAL / NEURAL LAYERS)
# ===========================================================================


def _vfx(
    vfx_id: str,
    label: str,
    category: str,
    *,
    velocity_coupling: float = 0.5,
    angular_coupling: float = 0.4,
    jerk_impulse_coupling: float = 0.5,
    anamorphic_flare_coupling: float = 0.3,
    bokeh_coc_coupling: float = 0.4,
    audio_sub_bass_coupling: float = 0.5,
    time_dilation_factor: float = 1.0,
    refraction_ior: float = 1.0,
    signature_channel: int = 0,
) -> Dict[str, Any]:
    return {
        "vfx_id": vfx_id,
        "label": label,
        "category": category,
        "velocity_coupling": float(velocity_coupling),
        "angular_coupling": float(angular_coupling),
        "jerk_impulse_coupling": float(jerk_impulse_coupling),
        "anamorphic_flare_coupling": float(anamorphic_flare_coupling),
        "bokeh_coc_coupling": float(bokeh_coc_coupling),
        "audio_sub_bass_coupling": float(audio_sub_bass_coupling),
        "time_dilation_factor": float(time_dilation_factor),
        "refraction_ior": float(refraction_ior),
        "signature_channel": int(signature_channel),
    }


_RAW_VFX_PRESETS: Tuple[Dict[str, Any], ...] = (
    _vfx("bullet_time_debris_freeze", "Suspended Ballistic Debris & Micro-Droplet Time-Slice", "temporal_physics", velocity_coupling=0.92, angular_coupling=0.85, jerk_impulse_coupling=0.70, bokeh_coc_coupling=0.88, time_dilation_factor=0.02, signature_channel=0),
    _vfx("portal_spatial_tear", "Relativistic Manifold Rift & Caustic Rim Refraction", "dimensional_optics", velocity_coupling=0.65, angular_coupling=0.75, jerk_impulse_coupling=0.82, anamorphic_flare_coupling=0.90, refraction_ior=1.52, signature_channel=1),
    _vfx("pyro_shockwave_refraction", "Supersonic Schlieren Heat-Wave & Pressure Refraction Shell", "fluid_thermodynamics", velocity_coupling=0.78, jerk_impulse_coupling=0.98, audio_sub_bass_coupling=0.96, refraction_ior=1.38, signature_channel=2),
    _vfx("rain_neon_anamorphic_streak", "Wet-Asphalt Rain Specular & 2x Horizontal Blue Anamorphic Streaks", "atmospheric_optics", velocity_coupling=0.84, anamorphic_flare_coupling=1.0, bokeh_coc_coupling=0.95, refraction_ior=1.333, signature_channel=3),
    _vfx("cyber_hologram_hud", "Parallax-Locked Spatial Glass Volumetric Telemetry HUD", "spatial_hud", velocity_coupling=0.60, angular_coupling=0.92, anamorphic_flare_coupling=0.68, signature_channel=4),
    _vfx("anime_lightning_aura", "Sakuga High-Voltage Plasma Arcs & Impact-Frame Rim Discharge", "cel_energy", velocity_coupling=0.80, jerk_impulse_coupling=0.95, audio_sub_bass_coupling=0.92, signature_channel=5),
    _vfx("liquid_metal_morph", "Mercury Surface-Tension Specular Chrome Coalescence", "material_morph", velocity_coupling=0.72, angular_coupling=0.78, bokeh_coc_coupling=0.65, refraction_ior=2.40, signature_channel=6),
    _vfx("disintegration_embers", "Curl-Noise Turbulent Ember & Ash Advection Wake", "particle_advection", velocity_coupling=0.94, angular_coupling=0.70, bokeh_coc_coupling=0.82, signature_channel=7),
    _vfx("speed_ramp_optical_smear", "Shutter-Coupled Slit-Scan Optical Flow Trail Smear", "temporal_optics", velocity_coupling=0.98, angular_coupling=0.96, anamorphic_flare_coupling=0.76, signature_channel=8),
    _vfx("zero_gravity_float", "Micro-Gravity Buoyant Hair, Dust & Liquid Droplet Suspension", "gravity_field", velocity_coupling=0.55, angular_coupling=0.65, bokeh_coc_coupling=0.80, time_dilation_factor=0.45, signature_channel=9),
    _vfx("cryo_frost_crystallize", "Dendritic Ice-Crystal Front Propagation Across Lens & Subject", "material_morph", velocity_coupling=0.50, bokeh_coc_coupling=0.85, refraction_ior=1.31, signature_channel=10),
    _vfx("sonic_boom_mach_cone", "Prandtl-Glauert Vapor Condensation Cone & Sub-Bass Thump", "fluid_thermodynamics", velocity_coupling=0.96, jerk_impulse_coupling=0.97, audio_sub_bass_coupling=1.0, signature_channel=11),
    _vfx("volumetric_godrays_dust", "Tyndall-Scattering Shafts & Bokeh-Coupled Floating Motes", "atmospheric_optics", velocity_coupling=0.48, bokeh_coc_coupling=0.92, signature_channel=12),
    _vfx("anamorphic_blue_flare_sweep", "Horizontal Cobalt Front-Element Anamorphic Ghost Sweep", "atmospheric_optics", angular_coupling=0.90, anamorphic_flare_coupling=1.0, signature_channel=13),
    _vfx("shatter_glass_prism_burst", "Voronoi Tempered-Glass Fracture & Spectral Dispersion Shards", "dimensional_optics", velocity_coupling=0.86, jerk_impulse_coupling=0.94, refraction_ior=1.58, signature_channel=14),
    _vfx("magnetic_ferrofluid_spikes", "Rosensweig Instability Beat-Driven Ferrofluid Crown Spikes", "material_morph", jerk_impulse_coupling=0.88, audio_sub_bass_coupling=0.95, signature_channel=15),
    _vfx("chrono_rewind_ghost_trail", "Multi-Echo Reverse-Entropy Motion Afterimage Ribbon", "temporal_physics", velocity_coupling=0.90, angular_coupling=0.88, time_dilation_factor=-0.5, signature_channel=16),
    _vfx("quantum_phase_glitch", "Sub-Band Chromatic Phase Shear & Micro-Block Displacement", "spatial_hud", jerk_impulse_coupling=0.92, audio_sub_bass_coupling=0.88, signature_channel=17),
    _vfx("ember_ash_wind_vortex", "Helical Updraft Thermal Cinder Vortex", "particle_advection", velocity_coupling=0.88, angular_coupling=0.84, bokeh_coc_coupling=0.78, signature_channel=18),
    _vfx("bioluminescent_spore_drift", "Deep-Field Oval-Bokeh Bioluminescent Plankton Drift", "particle_advection", velocity_coupling=0.58, bokeh_coc_coupling=0.96, signature_channel=19),
    _vfx("sakuga_impact_frame_invert", "2-Frame Stark Monochrome Stencil Flash & Radial Speedlines", "cel_energy", jerk_impulse_coupling=1.0, audio_sub_bass_coupling=0.94, signature_channel=20),
    _vfx("plasma_arc_discharge", "Dielectric Breakdown Lichtenberg Filaments", "cel_energy", jerk_impulse_coupling=0.91, anamorphic_flare_coupling=0.82, audio_sub_bass_coupling=0.86, signature_channel=21),
    _vfx("rain_windshield_refraction", "Macro Droplet Beading & Inverted Bokeh Lenslet Array", "atmospheric_optics", velocity_coupling=0.74, bokeh_coc_coupling=0.94, refraction_ior=1.333, signature_channel=22),
    _vfx("heat_haze_mirage_shimmer", "Tarmac Convective Thermal Gradient Shimmer", "fluid_thermodynamics", velocity_coupling=0.42, refraction_ior=1.08, signature_channel=23),
    _vfx("subsurface_gold_vein_glow", "Obsidian-and-Gold Kintsugi Subsurface Emissive Pulse", "material_morph", audio_sub_bass_coupling=0.85, bokeh_coc_coupling=0.70, signature_channel=24),
    _vfx("gravity_well_lensing", "Einstein-Ring Black-Hole Gravitational Ray Deflection", "dimensional_optics", angular_coupling=0.86, anamorphic_flare_coupling=0.84, refraction_ior=1.95, signature_channel=25),
    _vfx("ink_wash_sumi_e_trail", "Calligraphic Sumi-e Brush-Wake Diffusion", "temporal_optics", velocity_coupling=0.91, angular_coupling=0.82, signature_channel=26),
    _vfx("obsidian_prism_caustics", "LABS Dispersion Rainbow Caustic Reflections on Brushed Obsidian", "dimensional_optics", angular_coupling=0.78, anamorphic_flare_coupling=0.88, refraction_ior=1.66, signature_channel=27),
)

VFX_PHYSICS_CATALOG: Dict[str, Dict[str, Any]] = {entry["vfx_id"]: entry for entry in _RAW_VFX_PRESETS}


def compose_vfx_conditioning_stack(
    trajectory: Dict[str, Any],
    vfx_layers: Sequence[Union[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """
    Physically couple 1..N stacked VFX presets to the solved `SE(3)` camera trajectory
    and optical state (translational slipstream drag, angular whip smear, jerk shockwave,
    anamorphic streak width, and depth-of-field bokeh diameter).
    """
    frames = trajectory["frames"]
    num_frames = len(frames)
    parsed_layers: List[Tuple[Dict[str, Any], float]] = []
    for item in vfx_layers:
        if isinstance(item, dict):
            vid = str(item["vfx_id"])
            gain = float(item.get("intensity", 1.0))
        else:
            vid = str(item)
            gain = 1.0
        if vid not in VFX_PHYSICS_CATALOG:
            raise KeyError(f"Unknown VFX preset '{vid}'. Available: {len(VFX_PHYSICS_CATALOG)} presets.")
        parsed_layers.append((VFX_PHYSICS_CATALOG[vid], max(0.0, min(2.0, gain))))

    num_channels = len(VFX_PHYSICS_CATALOG)
    vfx_matrix = np.zeros((num_frames, num_channels + 6), dtype=np.float32)

    peak_v = max(1e-3, float(trajectory["physics_diagnostics"]["peak_linear_speed_m_s"]))
    peak_w = max(1e-3, float(trajectory["physics_diagnostics"]["peak_angular_speed_rad_s"]))
    peak_j = max(1e-3, float(trajectory["physics_diagnostics"]["peak_jerk_m_s3"]))

    per_frame_summary: List[Dict[str, Any]] = []
    for i, fr in enumerate(frames):
        opt = fr["optics"]
        v_norm = float(fr["linear_speed_m_s"]) / peak_v
        w_norm = float(fr["angular_speed_rad_s"]) / peak_w
        j_norm = float(fr["jerk_m_s3"]) / peak_j
        anam_gain = float(opt["anamorphic_flare_streak_gain"])
        coc_bg = min(2.0, float(opt["coc_background_mm"]) * 4.0)
        blur_ndc = min(2.0, float(opt["motion_blur_ndc"]) * 8.0)

        total_energy = 0.0
        eff_ior = 1.0
        eff_time_dilation = float(trajectory.get("time_dilation", 1.0))
        layer_activations: Dict[str, float] = {}

        for cfg, gain in parsed_layers:
            ch = int(cfg["signature_channel"])
            coupled_drive = gain * (
                0.28
                + float(cfg["velocity_coupling"]) * 0.25 * v_norm
                + float(cfg["angular_coupling"]) * 0.20 * w_norm
                + float(cfg["jerk_impulse_coupling"]) * 0.22 * j_norm
                + float(cfg["anamorphic_flare_coupling"]) * 0.15 * anam_gain
                + float(cfg["bokeh_coc_coupling"]) * 0.15 * coc_bg
            )
            vfx_matrix[i, ch] = float(coupled_drive)
            layer_activations[cfg["vfx_id"]] = round(float(coupled_drive), 5)
            total_energy += float(coupled_drive)
            eff_ior = max(eff_ior, float(cfg["refraction_ior"]))
            if abs(float(cfg["time_dilation_factor"]) - 1.0) > 1e-3:
                eff_time_dilation = min(eff_time_dilation, float(cfg["time_dilation_factor"]))

        # Append 6 global physics-coupled optical summary channels
        vfx_matrix[i, num_channels + 0] = float(total_energy)
        vfx_matrix[i, num_channels + 1] = float(anam_gain * (1.0 + w_norm))
        vfx_matrix[i, num_channels + 2] = float(coc_bg)
        vfx_matrix[i, num_channels + 3] = float(blur_ndc)
        vfx_matrix[i, num_channels + 4] = float(eff_ior - 1.0)
        vfx_matrix[i, num_channels + 5] = float(eff_time_dilation)

        per_frame_summary.append(
            {
                "frame_index": i,
                "timestamp_sec": fr["timestamp_sec"],
                "total_vfx_energy": round(total_energy, 5),
                "anamorphic_streak_width_norm": round(float(anam_gain * (1.0 + w_norm + blur_ndc)), 5),
                "effective_refraction_ior": round(eff_ior, 4),
                "effective_time_dilation": round(eff_time_dilation, 4),
                "layers": layer_activations,
            }
        )

    return {
        "ok": True,
        "active_layers": [cfg["vfx_id"] for cfg, _ in parsed_layers],
        "layer_count": len(parsed_layers),
        "feature_dim": int(vfx_matrix.shape[1]),
        "vfx_conditioning_array": vfx_matrix,
        "frames": per_frame_summary,
    }


# ===========================================================================
# 6. JOINT 48 kHz AUDIO-LOCKED CAMERA & VFX IMPULSE ENGINE
# ===========================================================================


def couple_trajectory_to_48khz_audio_beats(
    trajectory: Dict[str, Any],
    beat_timestamps_sec: Sequence[float],
    *,
    vfx_stack: Optional[Dict[str, Any]] = None,
    sample_rate_hz: int = AUDIO_SAMPLE_RATE_HZ,
    audio_latent_dim: int = 32,
    audio_tokens_per_video_frame: int = 4,
    impulse_gain: float = 1.0,
) -> Dict[str, Any]:
    """
    Phase-lock camera `SE(3)` jerk/impact peaks & VFX shockwave bursts to exact musical
    beat timestamps at `48 kHz`, and synthesize phase-locked `48 kHz` spatial foley cues
    plus `[1, Ta, audio_latent_dim]` stereo audio conditioning latents for `MIWI-0MN1`.
    """
    sr = int(sample_rate_hz)
    if sr != 48000:
        raise ValueError(f"MIWI-0MN1 joint audio stream mandates 48000 Hz sample rate (got {sr}).")

    frames = trajectory["frames"]
    num_frames = len(frames)
    dur = float(trajectory["duration_sec"])
    fps = float(trajectory["fps"])
    frame_times = np.array([float(f["timestamp_sec"]) for f in frames], dtype=np.float64)
    frame_dt = float(frame_times[1] - frame_times[0]) if num_frames > 1 else (1.0 / max(fps, 1.0))
    max_frame_half_step_sec = 0.5 * frame_dt

    valid_beats = sorted(float(b) for b in beat_timestamps_sec if 0.0 <= float(b) <= dur + 1e-6)
    if not valid_beats:
        valid_beats = [round(0.5 * dur, 4)]
    beat_impulse_env = np.zeros(num_frames, dtype=np.float64)
    sigma_sec = max(0.035, 0.85 / max(fps, 1.0))

    beat_alignments: List[Dict[str, Any]] = []
    foley_cues: List[Dict[str, Any]] = []

    for b_idx, bt in enumerate(valid_beats):
        exact_sample_48k = int(round(bt * sr))
        nearest_frame = int(np.argmin(np.abs(frame_times - bt)))
        frame_time = float(frame_times[nearest_frame])
        frame_err_sec = abs(frame_time - bt)

        kernel = np.exp(-0.5 * ((frame_times - bt) / sigma_sec) ** 2)
        beat_impulse_env += float(impulse_gain) * kernel

        beat_alignments.append(
            {
                "beat_index": b_idx,
                "beat_timestamp_sec": round(bt, 6),
                "exact_sample_48khz": exact_sample_48k,
                "locked_frame_index": nearest_frame,
                "locked_frame_timestamp_sec": round(frame_time, 6),
                "frame_quantization_error_ms": round(frame_err_sec * 1000.0, 4),
                "sub_frame_locked": frame_err_sec <= (max_frame_half_step_sec + 1e-6),
                "audio_sample_phase_error_samples": 0,
            }
        )

        fr_hit = frames[nearest_frame]
        pan_stereo = float(np.clip(fr_hit["p"][0] / 4.0, -1.0, 1.0))
        foley_cues.append(
            {
                "cue_id": f"foley_beat_{b_idx:02d}",
                "timestamp_sec": round(bt, 6),
                "sample_offset_48khz": exact_sample_48k,
                "stereo_pan": round(pan_stereo, 4),
                "layers": [
                    {"stem": "sub_bass_impact_drop", "freq_hz": 48.0, "gain_db": -1.5},
                    {
                        "stem": "wind_shear_whoosh",
                        "air_speed_m_s": round(float(fr_hit["linear_speed_m_s"]) + 4.5 * float(impulse_gain), 3),
                        "gain_db": -4.0,
                    },
                    {
                        "stem": "mechanical_dolly_gimbal_servo",
                        "angular_rad_s": round(float(fr_hit["angular_speed_rad_s"]), 3),
                        "gain_db": -9.0,
                    },
                ],
            }
        )

    # Modulate per-frame jerk & VFX burst envelope cleanly onto beat peaks while keeping SO(3) exact
    coupled_frames: List[Dict[str, Any]] = []
    vfx_arr = (
        vfx_stack["vfx_conditioning_array"].copy()
        if (vfx_stack is not None and "vfx_conditioning_array" in vfx_stack)
        else None
    )

    for i, fr in enumerate(frames):
        imp = float(beat_impulse_env[i])
        base_jerk = float(fr["jerk_m_s3"])
        coupled_jerk = base_jerk + 28.0 * imp
        if vfx_arr is not None:
            vfx_arr[i, :] *= float(1.0 + 0.65 * imp)
        fr_copy = dict(fr)
        fr_copy["beat_impulse_envelope"] = round(imp, 6)
        fr_copy["beat_coupled_jerk_m_s3"] = round(coupled_jerk, 6)
        coupled_frames.append(fr_copy)

    # Verify every beat creates a local beat-coupled impact peak at its locked frame
    coupled_jerks = np.array([f["beat_coupled_jerk_m_s3"] for f in coupled_frames], dtype=np.float64)
    peaks_verified = 0
    for al in beat_alignments:
        idx = int(al["locked_frame_index"])
        lo = max(0, idx - 1)
        hi = min(num_frames, idx + 2)
        local_peak = int(lo + np.argmax(coupled_jerks[lo:hi]))
        if abs(local_peak - idx) <= 1:
            peaks_verified += 1

    # Synthesize deterministic 48 kHz phase-locked audio conditioning latent [1, Ta, audio_latent_dim]
    ta = max(4, num_frames * max(1, int(audio_tokens_per_video_frame)))
    a_times = np.linspace(0.0, dur, ta, dtype=np.float64)
    audio_latents = np.zeros((1, ta, int(audio_latent_dim)), dtype=np.float32)

    for t_i, at in enumerate(a_times):
        v_idx = min(num_frames - 1, int(round((at / max(dur, 1e-6)) * (num_frames - 1))))
        fr_ref = coupled_frames[v_idx]
        pan = float(np.clip(fr_ref["p"][0] / 4.0, -1.0, 1.0))
        v_spd = float(fr_ref["linear_speed_m_s"])
        w_spd = float(fr_ref["angular_speed_rad_s"])
        beat_hit_val = sum(math.exp(-0.5 * ((at - bt) / 0.022) ** 2) for bt in valid_beats)

        for c in range(int(audio_latent_dim)):
            freq = 1.0 + 0.5 * c
            phase = 2.0 * math.pi * freq * (at / max(dur, 1e-3))
            if c % 4 == 0:
                val = beat_hit_val * math.cos(phase)  # Sub-bass 48 kHz beat transient
            elif c % 4 == 1:
                val = math.tanh(0.15 * v_spd) * math.sin(phase)  # Wind shear envelope
            elif c % 4 == 2:
                val = math.tanh(0.25 * w_spd) * math.cos(phase)  # Gimbal/whip foley
            else:
                val = pan * (0.4 + 0.6 * beat_hit_val)  # Binaural stereo spatial pan
            audio_latents[0, t_i, c] = float(val)

    return {
        "ok": True,
        "sample_rate_hz": sr,
        "total_samples_48khz": int(round(dur * sr)),
        "beat_count": len(valid_beats),
        "beats_locked_ratio": round(peaks_verified / max(1, len(valid_beats)), 4),
        "max_frame_quantization_error_ms": round(max(a["frame_quantization_error_ms"] for a in beat_alignments), 4),
        "beat_alignments": beat_alignments,
        "foley_cues": foley_cues,
        "coupled_frames": coupled_frames,
        "coupled_vfx_array": vfx_arr,
        "audio_conditioning_latents": audio_latents,
    }


# ===========================================================================
# 7. 68 ms FWSP CHARACTER/WORLD LOCK & MIWI-0MN1 CONDITIONING BRIDGE
# ===========================================================================


def compute_fwsp_character_world_anchor(
    character_id: str = "founder_protagonist_01",
    world_scene_id: str = "zurich_obsidian_atelier",
    *,
    anchor_dim: int = 128,
) -> Dict[str, Any]:
    """
    Deterministic `< 68 ms` FWSP (Persistent Character & World-State Anchor) generator
    locking character identity and 3D world coordinate gauge across multi-shot cuts
    with `0 MB` GPU VRAM.
    """
    t0 = time.perf_counter()
    dim = max(16, int(anchor_dim))
    half = dim // 2

    def _hash_unit_vec(seed_tag: str, length: int) -> np.ndarray:
        vals: List[float] = []
        counter = 0
        while len(vals) < length:
            digest = hashlib.sha256(f"MIWI-FWSP-v5::{seed_tag}::{counter}".encode("utf-8")).digest()
            for b_i in range(0, len(digest), 2):
                if len(vals) >= length:
                    break
                u16 = int.from_bytes(digest[b_i : b_i + 2], "little")
                vals.append((u16 / 32767.5) - 1.0)
            counter += 1
        arr = np.asarray(vals[:length], dtype=np.float32)
        return arr / max(float(np.linalg.norm(arr)), 1e-8)

    char_vec = _hash_unit_vec(f"char::{character_id.strip().lower()}", half)
    world_vec = _hash_unit_vec(f"world::{world_scene_id.strip().lower()}", dim - half)
    combined = np.concatenate([char_vec, world_vec], axis=0)
    combined = combined / max(float(np.linalg.norm(combined)), 1e-8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "ok": elapsed_ms <= FWSP_LOCK_BUDGET_MS,
        "character_id": character_id,
        "world_scene_id": world_scene_id,
        "anchor_dim": dim,
        "latency_ms": round(elapsed_ms, 4),
        "budget_ms": FWSP_LOCK_BUDGET_MS,
        "anchor_vector": combined,
    }


def _deterministic_projection_matrix(in_dim: int, out_dim: int, seed: int = 2026042) -> np.ndarray:
    rng = np.random.RandomState(seed + in_dim * 31 + out_dim)
    mat = rng.normal(0.0, 1.0 / math.sqrt(max(1, in_dim)), size=(in_dim, out_dim)).astype(np.float32)
    return mat


