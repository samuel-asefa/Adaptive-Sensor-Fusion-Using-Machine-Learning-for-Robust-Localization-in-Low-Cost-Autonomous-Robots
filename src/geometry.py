from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Arena:
    x_min: float = 0.0
    x_max: float = 6.0
    y_min: float = 0.0
    y_max: float = 6.0

    def clearance(self, px: float, py: float) -> float:
        return float(min(px - self.x_min, self.x_max - px, py - self.y_min, self.y_max - py))

    def to_dict(self) -> dict:
        return {"x_min": self.x_min, "x_max": self.x_max, "y_min": self.y_min, "y_max": self.y_max}


@dataclass(frozen=True)
class RangeLimits:
    min_range: float = 0.02
    max_range: float = 4.0
    max_incidence_rad: float = float(np.deg2rad(40.0))
    corner_margin: float = 0.10

    def to_dict(self) -> dict:
        return {
            "min_range_m": self.min_range,
            "max_range_m": self.max_range,
            "max_incidence_deg": float(np.rad2deg(self.max_incidence_rad)),
            "corner_margin_m": self.corner_margin,
        }


@dataclass(frozen=True)
class RangeGeometry:
    range_m: float
    wall: str
    incidence_rad: float
    jacobian: np.ndarray
    valid: bool
    reason: str


ARENA = Arena()
RANGE_LIMITS = RangeLimits()
_EPS = 1e-12


def forward_range(px: float, py: float, theta: float, arena: Arena = ARENA, limits: RangeLimits = RANGE_LIMITS) -> RangeGeometry:
    nan_jac = np.full(3, np.nan)
    if not (arena.x_min < px < arena.x_max and arena.y_min < py < arena.y_max):
        return RangeGeometry(np.nan, "", np.nan, nan_jac, False, "outside_arena")
    c, s = np.cos(theta), np.sin(theta)
    hits = []
    if c > _EPS:
        hits.append(((arena.x_max - px) / c, "x_max"))
    elif c < -_EPS:
        hits.append(((arena.x_min - px) / c, "x_min"))
    if s > _EPS:
        hits.append(((arena.y_max - py) / s, "y_max"))
    elif s < -_EPS:
        hits.append(((arena.y_min - py) / s, "y_min"))
    hits.sort(key=lambda h: h[0])
    r, wall = hits[0]
    if wall.startswith("x"):
        incidence = float(np.arccos(min(1.0, abs(c))))
        jac = np.array([-1.0 / c, 0.0, r * s / c])
    else:
        incidence = float(np.arccos(min(1.0, abs(s))))
        jac = np.array([0.0, -1.0 / s, -r * c / s])
    if len(hits) > 1 and hits[1][0] - r < limits.corner_margin:
        return RangeGeometry(float(r), wall, incidence, jac, False, "corner")
    if incidence > limits.max_incidence_rad:
        return RangeGeometry(float(r), wall, incidence, jac, False, "incidence")
    if r < limits.min_range or r > limits.max_range:
        return RangeGeometry(float(r), wall, incidence, jac, False, "out_of_range")
    return RangeGeometry(float(r), wall, incidence, jac, True, "ok")
