"""
Minimal 8-ball rule engine — MVP scope only.

Deliberately scoped to "legal contact" vs "foul (no contact)", matching
the project's stated MVP (pocket detection, ball-type fouls, and full
scoring logic are future extensions, not part of this pass).
"""
from dataclasses import dataclass
from typing import List, Optional, Set, Iterable

from .collision import CollisionEvent


@dataclass
class ShotVerdict:
    legal: bool
    reason: str
    first_contact_frame: Optional[int] = None
    first_contact_with: Optional[int] = None
    first_contact_cue_id: Optional[int] = None


class RuleEngine:
    def __init__(self, cue_track_ids: Iterable[int]):
        """
        cue_track_ids: a set of track IDs that plausibly represent the cue
        ball (see find_cue_track_ids - the cue ball's identity can
        fragment across multiple IDs in a clip, so we check membership in
        the whole set rather than equality against one chosen ID).
        """
        self.cue_track_ids: Set[int] = set(cue_track_ids)

    def evaluate(self, events: List[CollisionEvent]) -> ShotVerdict:
        cue_events = [
            e for e in events
            if e.track_id_a in self.cue_track_ids or e.track_id_b in self.cue_track_ids
        ]
        if not cue_events:
            return ShotVerdict(legal=False, reason="Cue ball made no contact with another ball.")
        first = min(cue_events, key=lambda e: e.frame_idx)
        if first.track_id_a in self.cue_track_ids:
            cue_id, other_id = first.track_id_a, first.track_id_b
        else:
            cue_id, other_id = first.track_id_b, first.track_id_a
        return ShotVerdict(
            legal=True,
            reason="Cue ball made contact with another ball.",
            first_contact_frame=first.frame_idx,
            first_contact_with=other_id,
            first_contact_cue_id=cue_id,
        )
