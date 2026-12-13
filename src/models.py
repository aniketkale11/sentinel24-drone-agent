"""Core Pydantic schemas for telemetry, detections, logs, alerts, and agent state."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class DroneTelemetry(BaseModel):
    """Synced drone telemetry snapshot for a single video frame."""

    frame_id: int
    timestamp: str = Field(..., description="24h time string like '00:01' or '12:00'")
    zone: str = Field(..., description="Property zone such as Main Gate, Garage, Perimeter, Warehouse, Dock")
    altitude_m: float = Field(default=15.0, ge=0.0)
    battery_pct: int = Field(default=85, ge=0, le=100)
    dock_status: Literal["DOCKED", "PATROLLING", "HOVERING", "RTH"] = "PATROLLING"
    lat: float = 18.5204
    lon: float = 73.8567
    heading_deg: int = Field(default=0, ge=0, le=359)


class FrameInput(BaseModel):
    """Unified input combining drone telemetry with either text description or image path."""

    telemetry: DroneTelemetry
    frame_text: Optional[str] = None
    image_path: Optional[str] = None


class DetectedEntity(BaseModel):
    """Structured object or hazard extracted from a frame."""

    category: Literal["vehicle", "person", "hazard", "animal", "other"] = "other"
    label: str
    normalized_key: str
    activity: str = "observed"
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class LogEntry(BaseModel):
    """Structured activity log entry."""

    frame_id: int
    timestamp: str
    zone: str
    message: str
    entities: list[str] = Field(default_factory=list)
    engine: Literal["gemini", "hybrid-rule"] = "hybrid-rule"


class SecurityAlert(BaseModel):
    """Actionable security or safety alert raised by the agent."""

    alert_id: str
    frame_id: int
    timestamp: str
    zone: str
    severity: Literal["CRITICAL", "WARNING", "INFO"]
    title: str
    message: str
    rule_triggered: str
    recommended_action: str


class AgentStepResult(BaseModel):
    """Full output of processing one frame through the Fuse -> Remember -> Act loop."""

    frame_id: int
    timestamp: str
    zone: str
    description: str
    entities: list[DetectedEntity] = Field(default_factory=list)
    log: LogEntry
    alerts: list[SecurityAlert] = Field(default_factory=list)
    reasoning_trace: str
    engine_used: Literal["gemini", "hybrid-rule"] = "hybrid-rule"

