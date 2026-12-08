"""Thumb reachability model for one-handed phone use.

The score for a UI element blends two ideas:

1. Thumb-zone geometry: how far the element's centre is from the thumb's rest
   position, relative to the farthest point on the screen (linear decay).
2. Fitts' Law: index of difficulty ID = log2(D / W + 1). Large targets are
   easier to hit even when they are somewhat far away.

    reachability = (1 - w) * zone_score + w * fitts_score        (w = 0.3 by default)

Scores are in [0, 100]; 100 = effortless, 0 = very hard.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

EASY_THRESHOLD = 70.0
MODERATE_THRESHOLD = 40.0


def zone_label(score: float) -> str:
    """Map a 0-100 reachability score to 'easy' / 'moderate' / 'hard'."""
    if score >= EASY_THRESHOLD:
        return "easy"
    if score >= MODERATE_THRESHOLD:
        return "moderate"
    return "hard"


def fitts_index(distance: float, width: float) -> float:
    """Shannon formulation of Fitts' index of difficulty: log2(D/W + 1)."""
    if width <= 0:
        raise ValueError("width must be positive")
    return math.log2(max(distance, 0.0) / width + 1.0)


def fitts_movement_time(distance: float, width: float, a: float = 0.1, b: float = 0.15) -> float:
    """Predicted movement time MT = a + b * ID (seconds).

    a and b are illustrative defaults; real values must be fitted per device/user.
    """
    return a + b * fitts_index(distance, width)


@dataclass
class ReachabilityZone:
    """Models thumb reachability for one-handed use (pixel coordinates, y down)."""

    device_width: float
    device_height: float
    hand_side: str = "right"  # 'left' or 'right'
    fitts_weight: float = 0.3
    fitts_scale: float = 15.0
    thumb_x_frac: float = 0.85  # thumb rest position, as a fraction of width (right hand)
    thumb_y_frac: float = 0.75
    _max_dist: float = field(init=False, repr=False, default=1.0)

    def __post_init__(self) -> None:
        if self.hand_side not in ("left", "right"):
            raise ValueError("hand_side must be 'left' or 'right'")
        if self.device_width <= 0 or self.device_height <= 0:
            raise ValueError("device dimensions must be positive")
        if not 0.0 <= self.fitts_weight <= 1.0:
            raise ValueError("fitts_weight must be within [0, 1]")
        ox, oy = self.get_thumb_origin()
        corners = [(0, 0), (self.device_width, 0), (0, self.device_height),
                   (self.device_width, self.device_height)]
        self._max_dist = max(math.hypot(cx - ox, cy - oy) for cx, cy in corners)

    # ------------------------------------------------------------------ geometry
    def get_thumb_origin(self) -> tuple[float, float]:
        """Thumb rest position when holding the phone."""
        fx = self.thumb_x_frac if self.hand_side == "right" else 1.0 - self.thumb_x_frac
        return (self.device_width * fx, self.device_height * self.thumb_y_frac)

    def _score(self, cx, cy, size):
        ox, oy = self.get_thumb_origin()
        d = np.hypot(np.asarray(cx, dtype=float) - ox, np.asarray(cy, dtype=float) - oy)
        zone = 100.0 * np.clip(1.0 - d / self._max_dist, 0.0, 1.0)
        size = np.maximum(np.asarray(size, dtype=float), 1e-6)
        fitts = np.clip(100.0 - self.fitts_scale * np.log2(d / size + 1.0), 0.0, 100.0)
        return (1.0 - self.fitts_weight) * zone + self.fitts_weight * fitts

    # ------------------------------------------------------------------ scoring
    def calculate_reachability_score(self, element_x, element_y, element_width, element_height) -> float:
        """Reachability score 0-100 for an element whose top-left corner is (x, y)."""
        cx = element_x + element_width / 2.0
        cy = element_y + element_height / 2.0
        size = max(element_width, element_height)
        return float(self._score(cx, cy, size))

    def point_score(self, x: float, y: float) -> float:
        """Pure position score (no Fitts term) for a point; used by the heatmap."""
        ox, oy = self.get_thumb_origin()
        return float(100.0 * np.clip(1.0 - math.hypot(x - ox, y - oy) / self._max_dist, 0.0, 1.0))

    def score_grid(self, xs, ys, width: float, height: float) -> np.ndarray:
        """Vectorised scores for an element of a given size placed at each (x, y).

        Returns an array of shape (len(ys), len(xs)).
        """
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        cx = xs[None, :] + width / 2.0
        cy = ys[:, None] + height / 2.0
        return self._score(cx, cy, max(width, height))

    # ------------------------------------------------------------------ heatmap
    def generate_heatmap(self, width: float | None = None, height: float | None = None,
                         resolution: int = 50) -> np.ndarray:
        """Reachability heatmap (rows x cols) of position scores, 0-100."""
        width = width or self.device_width
        height = height or self.device_height
        rows = int(math.ceil(height / resolution))
        cols = int(math.ceil(width / resolution))
        px = (np.arange(cols) + 0.5) * resolution
        py = (np.arange(rows) + 0.5) * resolution
        ox, oy = self.get_thumb_origin()
        d = np.hypot(px[None, :] - ox, py[:, None] - oy)
        return 100.0 * np.clip(1.0 - d / self._max_dist, 0.0, 1.0)


if __name__ == "__main__":
    zone = ReachabilityZone(1080, 2400, "right")
    print(f"Top search bar : {zone.calculate_reachability_score(100, 200, 200, 60):.1f}/100")
    print(f"Bottom FAB     : {zone.calculate_reachability_score(800, 2000, 230, 140):.1f}/100")
