"""Character motion: hop, squash and dance oscillators locked to the music's beat."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..creative import P, Sampler

STYLES = ["hop", "sway", "wiggle", "spin_hop"]


@dataclass
class DanceGenome:
    style: str
    amp: float
    squash: float
    stretch: float
    roll: float
    turn: float
    beats_per_move: int


@dataclass
class Pose:
    dy: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    roll: float = 0.0
    turn: float = 0.0


def sample_dance(seed: int) -> DanceGenome:
    s = Sampler(seed)
    return DanceGenome(
        style=str(s.get(P("dance_style", choices=STYLES))), amp=float(s.get(P("dance_amp", 0.15, 0.5))),
        squash=float(s.get(P("dance_squash", 0.08, 0.25))), stretch=float(s.get(P("dance_stretch", 0.04, 0.14))),
        roll=float(s.get(P("dance_roll", 3.0, 12.0))), turn=float(s.get(P("dance_turn", 8.0, 35.0))),
        beats_per_move=int(s.get(P("dance_beats", 1, 2, integer=True))),
    )


def spring_pop(u: float, freq: float = 3.2, damping: float = 5.5) -> float:
    """Overshooting 0 -> 1 scale for a pop-in; u in seconds since the start."""
    if u <= 0:
        return 0.0
    return float(1.0 - np.exp(-damping * u) * np.cos(2 * np.pi * freq * u))


def pose_at(g: DanceGenome, t: float, spb: float) -> Pose:
    cycle = spb * g.beats_per_move
    phase = (t % cycle) / cycle
    lift = 4.0 * phase * (1.0 - phase)
    land = float(np.exp(-phase * 14.0))
    sway = float(np.sin(2 * np.pi * t / (2 * cycle)))
    if g.style == "sway":
        return Pose(dy=g.amp * 0.25 * lift, roll=g.roll * sway, turn=g.turn * 0.4 * sway)
    if g.style == "wiggle":
        return Pose(dy=g.amp * 0.2 * lift, sx=1 + 0.5 * g.stretch * np.sin(4 * np.pi * phase), roll=g.roll * 1.4 * np.sin(4 * np.pi * phase))
    turn = g.turn * sway * (2.0 if g.style == "spin_hop" else 0.6)
    return Pose(dy=g.amp * lift, sx=1 + g.squash * land - g.stretch * lift * 0.5, sy=1 - g.squash * land + g.stretch * lift, roll=g.roll * 0.4 * sway, turn=turn)
