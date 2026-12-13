"""Gemini 2.5 Flash client (free-tier friendly) with structured outputs & safe fallback."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from PIL import Image
from pydantic import BaseModel, Field

from src.memory import MemoryContext
from src.models import DetectedEntity, DroneTelemetry, SecurityAlert


class _GeminiFrameAnalysis(BaseModel):
    description: str = Field(..., description="Concise 1-sentence description of the frame.")
    entities: list[DetectedEntity] = Field(default_factory=list)
    recommended_action: str = Field(default="Continue routine patrol.")
    reasoning_note: str = Field(default="")


class GeminiAnalyst:
    """Thin wrapper around google-genai for frame perception, summary, and follow-up Q&A."""

    FALLBACK_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash-lite")

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-3.5-flash") -> None:
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        self.model = model
        self.last_error: Optional[str] = None
        self._exhausted_models: set[str] = set()
        self._client = None

        if self.api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            except Exception as exc:
                self.last_error = str(exc)
                self._client = None

    def _candidate_models(self) -> list[str]:
        ordered = [self.model] + [m for m in self.FALLBACK_MODELS if m != self.model]
        active = [m for m in ordered if m not in self._exhausted_models]
        return active or ordered

    def _mark_if_exhausted(self, model_name: str, err_msg: str) -> None:
        if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg or "404" in err_msg:
            self._exhausted_models.add(model_name)

    @property
    def is_available(self) -> bool:
        return self._client is not None

    def analyze_frame(
        self,
        telemetry: DroneTelemetry,
        mem_ctx: MemoryContext,
        frame_text: Optional[str] = None,
        image_path: Optional[str] = None,
    ) -> Optional[_GeminiFrameAnalysis]:
        """Analyze a text or image frame fused with telemetry and recent memory."""
        if not self._client:
            return None

        prompt = (
            "You are Sentinel-24, a Drone Security Analyst Agent monitoring a fixed property.\n"
            f"Telemetry: Frame #{telemetry.frame_id}, Time={telemetry.timestamp}, Zone={telemetry.zone}, "
            f"Altitude={telemetry.altitude_m}m, Battery={telemetry.battery_pct}%, Status={telemetry.dock_status}.\n"
            f"Recent Memory: {mem_ctx.recent_summary or ['No prior frames']}.\n"
            f"Observed Text Frame: {frame_text or 'Analyze the attached image frame.'}\n\n"
            "Extract all vehicles, people, or safety hazards with normalized lowercase keys "
            "(e.g., 'blue ford f150', 'person'), provide a concise 1-sentence description, "
            "a short reasoning note, and a recommended drone/operator action."
        )

        contents: list = [prompt]
        if image_path and Path(image_path).exists():
            try:
                contents.append(Image.open(image_path))
            except Exception as exc:
                self.last_error = f"Image load failed: {exc}"

        from google.genai import types

        for candidate in self._candidate_models():
            try:
                resp = self._client.models.generate_content(
                    model=candidate,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=_GeminiFrameAnalysis,
                        temperature=0.1,
                    ),
                )
                self.last_error = None
                return _GeminiFrameAnalysis.model_validate_json(resp.text)
            except Exception as exc:
                self.last_error = str(exc)
                self._mark_if_exhausted(candidate, self.last_error)
        return None

    def summarize_patrol(
        self,
        frames: list[dict],
        alerts: list[SecurityAlert],
    ) -> Optional[dict]:
        """Generate a one-sentence AI video summary and top recommendations."""
        if not self._client or not frames:
            return None

        compact_frames = [
            f"Frame {f['frame_id']} ({f['timestamp']} @ {f['zone']}): {f['description']}"
            for f in frames
        ]
        compact_alerts = [f"[{a.severity}] {a.message}" for a in alerts]

        prompt = (
            "You are a Drone Security Analyst Agent. Summarize the entire patrol in EXACTLY ONE clear sentence, "
            "and provide 3 concise, actionable security recommendations as a JSON object with keys "
            "'one_sentence_summary' (string) and 'recommendations' (list of 3 strings).\n\n"
            f"Frames:\n{chr(10).join(compact_frames)}\n\n"
            f"Alerts:\n{chr(10).join(compact_alerts) if compact_alerts else 'None'}"
        )

        from google.genai import types

        for candidate in self._candidate_models():
            try:
                resp = self._client.models.generate_content(
                    model=candidate,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.2,
                    ),
                )
                self.last_error = None
                return json.loads(resp.text)
            except Exception as exc:
                self.last_error = str(exc)
                self._mark_if_exhausted(candidate, self.last_error)
        return None

    def answer_followup(
        self,
        question: str,
        frames: list[dict],
        alerts: list[SecurityAlert],
    ) -> Optional[str]:
        """Answer a follow-up question grounded strictly in the indexed frames and alerts."""
        if not self._client:
            return None

        context_lines = [
            f"- Frame {f['frame_id']} | {f['timestamp']} | {f['zone']} | "
            f"Batt {f['battery_pct']}% | {f['description']} | Entities: {f['entities_text']}"
            for f in frames
        ]
        alert_lines = [
            f"- [{a.severity}] {a.timestamp} @ {a.zone}: {a.message} (Action: {a.recommended_action})"
            for a in alerts
        ]

        prompt = (
            "You are Sentinel-24, answering a property owner's follow-up question about a drone patrol.\n"
            "Answer concisely and accurately using ONLY the indexed frame data and alerts below. "
            "Cite specific frame numbers and timestamps.\n\n"
            f"Indexed Frames:\n{chr(10).join(context_lines) if context_lines else 'None'}\n\n"
            f"Alerts:\n{chr(10).join(alert_lines) if alert_lines else 'None'}\n\n"
            f"Question: {question}"
        )

        for candidate in self._candidate_models():
            try:
                resp = self._client.models.generate_content(
                    model=candidate,
                    contents=prompt,
                )
                self.last_error = None
                return (resp.text or "").strip()
            except Exception as exc:
                self.last_error = str(exc)
                self._mark_if_exhausted(candidate, self.last_error)
        return None

