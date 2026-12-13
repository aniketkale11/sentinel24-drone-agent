"""Dual-Memory subsystem: Working Memory (temporal window) + Episodic Memory (cross-video)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from src.models import DetectedEntity, DroneTelemetry
from src.storage import FrameIndexDB


@dataclass
class MemoryContext:
    """Contextual signals derived from Working + Episodic memory for the current frame."""

    consecutive_person_frames: int = 0
    repeat_entity_counts: dict[str, int] = field(default_factory=dict)
    recent_summary: list[str] = field(default_factory=list)


class DualMemory:
    """Maintains short-term temporal buffer and queries long-term SQLite entity history."""

    def __init__(self, db: FrameIndexDB, window_size: int = 5) -> None:
        self.db = db
        self.window_size = window_size
        self.recent_frames: deque[dict] = deque(maxlen=window_size)

    def reset(self) -> None:
        self.recent_frames.clear()

    def build_context(
        self,
        telemetry: DroneTelemetry,
        entities: list[DetectedEntity],
    ) -> MemoryContext:
        """Compute temporal duration and cross-patrol frequency signals before reasoning."""
        consecutive_person = 0
        has_person_now = any(e.category == "person" for e in entities)
        if has_person_now:
            consecutive_person = 1
            for prev in reversed(self.recent_frames):
                if prev["zone"].lower() == telemetry.zone.lower() and prev["has_person"]:
                    consecutive_person += 1
                else:
                    break

        repeat_counts: dict[str, int] = {}
        for ent in entities:
            if ent.category == "other":
                continue
            past = self.db.get_entity_sightings(ent.normalized_key)
            # Count distinct episodes (a gap of > 1 frame_id counts as a separate entry/visit)
            episodes = 0
            last_fid = -999
            for row in past:
                if row["frame_id"] - last_fid > 1:
                    episodes += 1
                last_fid = row["frame_id"]
            if not past or (telemetry.frame_id - last_fid > 1):
                episodes += 1
            repeat_counts[ent.label] = episodes

        recent_summary = [
            f"Frame {f['frame_id']} ({f['timestamp']} @ {f['zone']}): {f['summary']}"
            for f in self.recent_frames
        ]

        return MemoryContext(
            consecutive_person_frames=consecutive_person,
            repeat_entity_counts=repeat_counts,
            recent_summary=recent_summary,
        )

    def remember_frame(
        self,
        telemetry: DroneTelemetry,
        entities: list[DetectedEntity],
        summary: str,
    ) -> None:
        """Push the current frame into the short-term working memory buffer."""
        self.recent_frames.append(
            {
                "frame_id": telemetry.frame_id,
                "timestamp": telemetry.timestamp,
                "zone": telemetry.zone,
                "has_person": any(e.category == "person" for e in entities),
                "summary": summary,
            }
        )

