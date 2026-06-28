"""
Proximity-based collision detection from tracked ball positions.

A collision is flagged whenever two ball centers come within
`distance_factor` ball-diameters of each other in the same frame.
Diameter is measured fresh each frame from the detected boxes, so the
threshold scales automatically with video resolution.

An earlier version of this also required a velocity-based "did it
visibly react" check on top of proximity, to filter out near-misses. In
practice that check needed a clean frame immediately before AND after the
contact moment for both balls - exactly the moment detection/tracking is
least reliable (motion blur, brief occlusion during a fast strike). It
was silently suppressing real collisions far more often than it was
filtering out genuine near-misses, so it's removed: proximity alone is
the signal now. This trades a little precision (two balls grazing past
without truly touching could register) for much higher recall on genuine
contact, which matters more given this project's failure mode so far.
"""
from dataclasses import dataclass
from typing import List


@dataclass
class CollisionEvent:
    frame_idx: int
    track_id_a: int
    track_id_b: int
    distance_px: float


class CollisionDetector:
    def __init__(self, distance_factor: float = 1.3, min_distance_px: float = 10.0):
        """
        distance_factor: collision flagged when two ball centers are within
            (distance_factor * average ball diameter in that frame) of each
            other. 1.3 means "a little more than one ball's width apart" -
            touching balls sit at ~1.0 diameters center-to-center.
        min_distance_px: floor for the threshold in degenerate frames
            (e.g. only one ball detected) so it never collapses to zero.
        """
        self.distance_factor = distance_factor
        self.min_distance_px = min_distance_px

    def update(self, frame_idx: int, balls) -> None:
        """Kept as a no-op for compatibility with the existing pipeline call site -
        history tracking is no longer needed now that detection is proximity-only."""
        pass

    @staticmethod
    def _diameter(bbox) -> float:
        x1, y1, x2, y2 = bbox
        return ((x2 - x1) + (y2 - y1)) / 2.0

    def detect(self, frame_idx: int, balls) -> List[CollisionEvent]:
        """Call once per frame with that frame's ball list."""
        events: List[CollisionEvent] = []
        if len(balls) < 2:
            return events

        avg_diameter = sum(self._diameter(b.bbox) for b in balls) / len(balls)
        threshold = max(avg_diameter * self.distance_factor, self.min_distance_px)

        for i in range(len(balls)):
            for j in range(i + 1, len(balls)):
                a, b = balls[i], balls[j]
                dist = ((a.center[0] - b.center[0]) ** 2 + (a.center[1] - b.center[1]) ** 2) ** 0.5
                if dist <= threshold:
                    events.append(CollisionEvent(frame_idx, a.track_id, b.track_id, dist))
        return events
