"""Main Drone Security Analyst Agent implementing the Fuse -> Remember -> Act loop."""

from __future__ import annotations

import re
from typing import Optional

from src.gemini_client import GeminiAnalyst
from src.memory import DualMemory
from src.models import AgentStepResult, DetectedEntity, FrameInput, LogEntry
from src.rules import evaluate_rules, extract_entities_deterministic, format_log_message
from src.storage import FrameIndexDB


class DroneSecurityAgent:
    """Stateful Drone Security Analyst Agent with dual memory and hybrid AI/rule reasoning."""

    def __init__(
        self,
        db: Optional[FrameIndexDB] = None,
        api_key: Optional[str] = None,
        model: str = "gemini-3.5-flash-lite",
    ) -> None:
        self.db = db or FrameIndexDB(":memory:")
        self.memory = DualMemory(self.db, window_size=5)
        self.gemini = GeminiAnalyst(api_key=api_key, model=model)

    def set_api_key(self, api_key: Optional[str]) -> None:
        self.gemini = GeminiAnalyst(api_key=api_key, model=self.gemini.model)

    def reset(self) -> None:
        self.db.reset()
        self.memory.reset()

    def process_frame(self, frame: FrameInput, use_ai: bool = True) -> AgentStepResult:
        """Execute one full Fuse -> Remember -> Reason -> Act cycle for a frame."""
        telemetry = frame.telemetry
        raw_text = (frame.frame_text or "").strip()

        # 1. Pre-extract deterministic entities for fast Working/Episodic memory lookup
        det_entities = extract_entities_deterministic(raw_text)
        pre_ctx = self.memory.build_context(telemetry, det_entities)

        engine_used = "hybrid-rule"
        description = raw_text or "Visual frame captured."
        entities = det_entities
        ai_note = ""

        # 2. Optional Gemini 2.5 Flash Perception (text or multimodal image)
        if use_ai and self.gemini.is_available:
            ai_out = self.gemini.analyze_frame(
                telemetry=telemetry,
                mem_ctx=pre_ctx,
                frame_text=raw_text or None,
                image_path=frame.image_path,
            )
            if ai_out is not None:
                engine_used = "gemini"
                description = ai_out.description
                ai_note = ai_out.reasoning_note
                if ai_out.entities:
                    entities = self._merge_entities(ai_out.entities, det_entities)

        # 3. Recompute Dual Memory with final entities
        mem_ctx = self.memory.build_context(telemetry, entities)

        # 4. Hybrid Decision Gate: Deterministic safety/telemetry rules
        alerts = evaluate_rules(
            telemetry=telemetry,
            entities=entities,
            mem_ctx=mem_ctx,
            raw_text=f"{raw_text} {description}",
        )

        # 5. Act: Format log, index frame-by-frame in SQLite, and update Working Memory
        log_msg = format_log_message(telemetry, entities, description)
        log_entry = LogEntry(
            frame_id=telemetry.frame_id,
            timestamp=telemetry.timestamp,
            zone=telemetry.zone,
            message=log_msg,
            entities=[e.label for e in entities],
            engine=engine_used,
        )

        reasoning_parts = [
            f"Fused telemetry ({telemetry.timestamp}, {telemetry.zone}, {telemetry.altitude_m}m, {telemetry.battery_pct}% batt).",
            f"Working memory: {mem_ctx.consecutive_person_frames} consecutive person frames in zone.",
        ]
        if mem_ctx.repeat_entity_counts:
            counts_str = ", ".join(f"{k}={v}x" for k, v in mem_ctx.repeat_entity_counts.items())
            reasoning_parts.append(f"Episodic counts: {counts_str}.")
        if ai_note:
            reasoning_parts.append(f"AI note: {ai_note}")
        if alerts:
            reasoning_parts.append(f"Triggered {len(alerts)} alert(s): {', '.join(a.rule_triggered for a in alerts)}.")
        else:
            reasoning_parts.append("No security/safety thresholds breached.")

        step_result = AgentStepResult(
            frame_id=telemetry.frame_id,
            timestamp=telemetry.timestamp,
            zone=telemetry.zone,
            description=description,
            entities=entities,
            log=log_entry,
            alerts=alerts,
            reasoning_trace=" ".join(reasoning_parts),
            engine_used=engine_used,
        )

        self.db.index_step(telemetry, raw_text, step_result)
        self.memory.remember_frame(telemetry, entities, description)
        return step_result

    def summarize_patrol(self, use_ai: bool = True) -> dict:
        """Return a one-sentence AI (or deterministic) patrol summary + recommendations."""
        frames = self.db.get_all_frames()
        alerts = self.db.get_all_alerts()
        if not frames:
            return {
                "one_sentence_summary": "No frames have been processed yet.",
                "recommendations": ["Run a patrol scenario to generate security insights."],
                "engine": "hybrid-rule",
            }

        if use_ai and self.gemini.is_available:
            ai_summary = self.gemini.summarize_patrol(frames, alerts)
            if ai_summary and "one_sentence_summary" in ai_summary:
                return {
                    "one_sentence_summary": ai_summary["one_sentence_summary"],
                    "recommendations": ai_summary.get("recommendations", [])[:3],
                    "engine": "gemini",
                }

        # Deterministic one-sentence fallback summary
        zones = sorted({f["zone"] for f in frames})
        unique_entities: list[str] = []
        for f in frames:
            for e in f["entities"]:
                if e.label not in unique_entities:
                    unique_entities.append(e.label)

        crit_count = sum(1 for a in alerts if a.severity == "CRITICAL")
        warn_count = sum(1 for a in alerts if a.severity == "WARNING")
        ent_str = ", ".join(unique_entities[:4]) if unique_entities else "no notable objects"
        summary = (
            f"Across {len(frames)} frames covering {', '.join(zones)}, the drone observed {ent_str} "
            f"and raised {crit_count} critical and {warn_count} warning alert(s)."
        )

        recs = []
        for a in alerts:
            if a.recommended_action not in recs:
                recs.append(a.recommended_action)
            if len(recs) == 3:
                break
        if not recs:
            recs = ["Continue scheduled autonomous dock patrols; no immediate threats detected."]

        return {
            "one_sentence_summary": summary,
            "recommendations": recs,
            "engine": "hybrid-rule",
        }

    def ask_followup(self, question: str, use_ai: bool = True) -> dict:
        """Answer natural-language follow-up questions over the indexed patrol."""
        frames = self.db.get_all_frames()
        alerts = self.db.get_all_alerts()
        if not frames:
            return {
                "answer": "No frames are indexed yet. Run a patrol first so I can answer questions.",
                "engine": "hybrid-rule",
            }

        if use_ai and self.gemini.is_available:
            ans = self.gemini.answer_followup(question, frames, alerts)
            if ans:
                return {"answer": ans, "engine": "gemini"}

        # Deterministic SQLite-backed Q&A fallback
        q = question.lower().strip()
        if "object" in q or ("what" in q and ("seen" in q or "video" in q or "detected" in q)):
            counts: dict[str, int] = {}
            for f in frames:
                for e in f["entities"]:
                    counts[e.label] = counts.get(e.label, 0) + 1
            if not counts:
                return {"answer": "No objects were detected across the indexed frames.", "engine": "hybrid-rule"}
            parts = [f"**{lbl}** ({cnt} frame{'s' if cnt > 1 else ''})" for lbl, cnt in counts.items()]
            return {
                "answer": f"Objects detected across {len(frames)} frames: {', '.join(parts)}.",
                "engine": "hybrid-rule",
            }

        if "alert" in q or "midnight" in q or "loiter" in q or "critical" in q:
            if not alerts:
                return {"answer": "No security or safety alerts were raised in this patrol.", "engine": "hybrid-rule"}
            lines = [f"- **[{a.severity}] {a.timestamp} @ {a.zone}**: {a.message}" for a in alerts]
            return {"answer": "Raised alerts:\n" + "\n".join(lines), "engine": "hybrid-rule"}

        # Keyword search against SQLite index
        stop = {"show", "all", "the", "events", "frames", "in", "at", "were", "was", "how", "many", "times", "did", "appear"}
        keywords = [w for w in re.findall(r"[a-zA-Z0-9]+", q) if w not in stop]
        matches = []
        for kw in keywords:
            matches.extend(self.db.query_frames(object_query=kw))
        seen_ids: set[int] = set()
        unique_matches = []
        for m in matches:
            if m["frame_id"] not in seen_ids:
                seen_ids.add(m["frame_id"])
                unique_matches.append(m)

        if unique_matches:
            lines = [
                f"- **Frame {m['frame_id']} ({m['timestamp']} @ {m['zone']})**: {m['description']}"
                for m in unique_matches
            ]
            return {
                "answer": f"Found {len(unique_matches)} matching frame(s):\n" + "\n".join(lines),
                "engine": "hybrid-rule",
            }

        return {
            "answer": (
                f"Indexed {len(frames)} frames and {len(alerts)} alert(s). "
                "Try asking about specific objects (e.g., 'truck', 'person'), 'alerts', or 'what objects were in the video?'."
            ),
            "engine": "hybrid-rule",
        }

    @staticmethod
    def _merge_entities(
        ai_entities: list[DetectedEntity],
        det_entities: list[DetectedEntity],
    ) -> list[DetectedEntity]:
        merged = list(ai_entities)
        existing_keys = {e.normalized_key.lower() for e in merged}
        for d in det_entities:
            if d.normalized_key.lower() not in existing_keys:
                merged.append(d)
        return merged
