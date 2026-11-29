"""Seeded, logged parameter sampling.

Every creative number in ``shorts_engine/creative/**`` must come from ``Sampler.get(P(...))``
so the value is drawn from a seeded generator and recorded for the fingerprint/gate.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class P:
    """A sampled parameter: a numeric range (uniform) or a discrete set of choices."""

    name: str
    low: float | None = None
    high: float | None = None
    choices: Sequence[object] | None = None
    integer: bool = False

    def __post_init__(self) -> None:
        has_range = self.low is not None and self.high is not None
        if has_range == (self.choices is not None):
            raise ValueError(f"P({self.name!r}) needs exactly one of (low, high) or choices")
        if has_range and self.low > self.high:  # type: ignore[operator]
            raise ValueError(f"P({self.name!r}) has low > high")
        if self.choices is not None and not self.choices:
            raise ValueError(f"P({self.name!r}) has empty choices")


ParamLog = dict[str, object]


class Sampler:
    """Draws ``P`` values from a seeded generator and logs every value drawn."""

    def __init__(self, seed: int, log: ParamLog | None = None) -> None:
        self.seed = seed
        self._rng = random.Random(seed)
        self.log: ParamLog = log if log is not None else {}

    def get(self, param: P) -> object:
        if param.choices is not None:
            value: object = self._rng.choice(list(param.choices))
        elif param.integer:
            value = self._rng.randint(int(param.low), int(param.high))  # type: ignore[arg-type]
        else:
            value = self._rng.uniform(param.low, param.high)  # type: ignore[arg-type]
        self.log[param.name] = value
        return value

    def child(self, label: str) -> Sampler:
        """Independent stream for a sub-system, sharing this sampler's log."""
        return Sampler(hash((self.seed, label)) & 0xFFFFFFFF, self.log)
