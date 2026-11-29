"""Camera genome: dolly, orbit, tilt and FOV breathing, pulsed by the music's beat."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..creative import P, Sampler
from .gl import look_at, perspective

STYLES = ["orbit", "dolly", "sway", "push"]
# Shorts UI covers the bottom 22% and right 14%: the subject's centre is shifted up and left in NDC.
SHIFT_X, SHIFT_Y = -0.07, 0.11


@dataclass
class CameraGenome:
    style: str
    distance: float
    height: float
    fov: float
    orbit_amp: float
    orbit_speed: float
    tilt_amp: float
    dolly_amp: float
    breathe: float
    pulse: float
    target_y: float


def sample_camera(seed: int, style: str | None = None) -> CameraGenome:
    """``style`` lets the daily planner pick an unused style; every other value stays sampled."""
    s = Sampler(seed)
    sampled = str(s.get(P("cam_style", choices=STYLES)))
    return CameraGenome(
        style=style or sampled,
        distance=float(s.get(P("cam_dist", 5.6, 7.4))), height=float(s.get(P("cam_height", 1.2, 2.2))),
        fov=float(s.get(P("cam_fov", 34.0, 46.0))), orbit_amp=float(s.get(P("cam_orbit", 0.05, 0.28))),
        orbit_speed=float(s.get(P("cam_orbit_speed", 0.15, 0.5))), tilt_amp=float(s.get(P("cam_tilt", 0.0, 0.2))),
        dolly_amp=float(s.get(P("cam_dolly", 0.0, 0.7))), breathe=float(s.get(P("cam_breathe", 0.0, 2.0))),
        pulse=float(s.get(P("cam_pulse", 0.01, 0.045))), target_y=float(s.get(P("cam_target_y", 1.3, 1.9))),
    )


def beat_pulse(t: float, spb: float) -> float:
    """1 on the beat, decaying to 0 before the next one."""
    return float(np.exp(-((t % spb) / spb) * 5.0))


def camera_at(g: CameraGenome, t: float, spb: float, aspect: float, shift: tuple[float, float] = (SHIFT_X, SHIFT_Y)) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """``shift`` moves the content in NDC; the Shorts default clears the phone UI, long videos pass (0, 0)."""
    angle = g.orbit_amp * np.sin(t * g.orbit_speed * 2 * np.pi)
    dolly = g.dolly_amp * np.sin(t * g.orbit_speed * np.pi)
    if g.style == "push":
        dolly = -g.dolly_amp * min(1.0, t / 8.0)
    if g.style == "sway":
        angle *= 0.5
    dist = g.distance + dolly
    eye = (float(dist * np.sin(angle)), g.height + g.tilt_amp * np.sin(t * 0.7), float(dist * np.cos(angle)))
    fov = g.fov * (1.0 - g.pulse * beat_pulse(t, spb)) + g.breathe * np.sin(t * 0.9)
    base = perspective(fov, aspect, 0.1, 100.0)
    return look_at(eye, (0.0, g.target_y, 0.0)), base + _lens_shift(base, shift), eye


def _lens_shift(proj: np.ndarray, shift: tuple[float, float] = (SHIFT_X, SHIFT_Y)) -> np.ndarray:
    """Add the NDC shift directly: x_ndc += SHIFT_X * w, y_ndc += SHIFT_Y * w (w = -z_view)."""
    out = np.zeros_like(proj)
    out[0, 2], out[1, 2] = -shift[0], -shift[1]
    return out
