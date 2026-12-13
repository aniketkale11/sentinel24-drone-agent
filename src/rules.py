"""Deterministic entity extraction, telemetry-visual fusion rules, and log formatting."""

from __future__ import annotations

import re
from typing import Optional

from src.memory import MemoryContext
from src.models import DetectedEntity, DroneTelemetry, SecurityAlert

# Common vehicle colors and types for deterministic frame parsing
_COLORS = r"(?:blue|red|white|black|silver|gray|grey|green|yellow|dark|tan)"
_VEHICLES = r"(?:ford\s+f-?150|f-?150|pickup\s+truck|delivery\s+van|cargo\s+van|van|truck|sedan|suv|car|motorcycle|bike)"
_VEHICLE_RE = re.compile(rf"\b(?:({_COLORS})\s+)?({_VEHICLES})\b", re.IGNORECASE)

_HAZARDS = {
    "smoke": "Smoke",
    "fire": "Fire",
    "flames": "Fire",
    "sparks": "Electrical Sparks",
    "open gate": "Unsecured Open Gate",
}

_ACTIVITIES = [
    ("loitering", "loitering"),
    ("pacing", "loitering"),
    ("lurking", "loitering"),
    ("climbing", "climbing"),
    ("scaling", "climbing"),
    ("breach", "breaching"),
    ("entering", "entering"),
    ("entered", "entering"),
    ("arriving", "entering"),
    ("parked", "parked"),
    ("leaving", "exiting"),
    ("exiting", "exiting"),
    ("driving", "moving"),
    ("walking", "walking"),
]


def parse_hour(timestamp: str) -> int:
    """Extract 24h hour integer from 'HH:MM' or ISO timestamp."""
    match = re.search(r"(\d{1,2}):\d{2}", timestamp)
    if not match:
        return 12
    return int(match.group(1)) % 24


def is_night_hours(timestamp: str) -> bool:
    """Return True if timestamp falls in high-sensitivity night window (22:00 - 05:59)."""
    hour = parse_hour(timestamp)
    return hour >= 22 or hour < 6


def extract_entities_deterministic(frame_text: str) -> list[DetectedEntity]:
    """Extract structured vehicles, persons, and hazards from a simulated text frame."""
    text = frame_text or ""
    lower = text.lower()
    entities: list[DetectedEntity] = []
    seen_keys: set[str] = set()

    detected_activity = "observed"
    for kw, act in _ACTIVITIES:
        if kw in lower:
            detected_activity = act
            break

    # Vehicles
    for m in _VEHICLE_RE.finditer(text):
        color = (m.group(1) or "").strip().title()
        vtype = m.group(2).strip()
        vtype_clean = re.sub(r"\bf-?150\b", "F150", vtype, flags=re.IGNORECASE)
        if vtype_clean.lower() == "ford f150":
            vtype_clean = "Ford F150"
        elif vtype_clean.lower() != "suv":
            vtype_clean = vtype_clean.title()
        label = f"{color} {vtype_clean}".strip()
        norm_key = re.sub(r"\s+", " ", label.lower())
        if norm_key not in seen_keys:
            seen_keys.add(norm_key)
            entities.append(
                DetectedEntity(
                    category="vehicle",
                    label=label,
                    normalized_key=norm_key,
                    activity=detected_activity,
                    confidence=0.92,
                )
            )

    # Persons
    if re.search(r"\b(person|man|woman|individual|intruder|people|someone|suspect)\b", lower):
        label = "Two People" if re.search(r"\b(two\s+people|2\s+people)\b", lower) else "Person"
        norm_key = "person"
        if norm_key not in seen_keys:
            seen_keys.add(norm_key)
            entities.append(
                DetectedEntity(
                    category="person",
                    label=label,
                    normalized_key=norm_key,
                    activity=detected_activity,
                    confidence=0.90,
                )
            )

    # Hazards
    for kw, hlabel in _HAZARDS.items():
        if kw in lower:
            norm_key = f"hazard:{kw}"
            if norm_key not in seen_keys:
                seen_keys.add(norm_key)
                entities.append(
                    DetectedEntity(
                        category="hazard",
                        label=hlabel,
                        normalized_key=norm_key,
                        activity="detected",
                        confidence=0.95,
                    )
                )

    return entities


def evaluate_rules(
    telemetry: DroneTelemetry,
    entities: list[DetectedEntity],
    mem_ctx: MemoryContext,
    raw_text: Optional[str] = None,
) -> list[SecurityAlert]:
    """Apply deterministic telemetry-visual fusion rules to raise security/safety alerts."""
    alerts: list[SecurityAlert] = []
    night = is_night_hours(telemetry.timestamp)
    lower_raw = (raw_text or "").lower()

    has_person = any(e.category == "person" for e in entities)
    person_activities = {e.activity for e in entities if e.category == "person"}

    # 1. Perimeter Breach
    if has_person and (
        "climbing" in person_activities
        or "breaching" in person_activities
        or ("fence" in lower_raw and "climb" in lower_raw)
    ):
        alerts.append(
            SecurityAlert(
                alert_id=f"ALT-{telemetry.frame_id}-BREACH",
                frame_id=telemetry.frame_id,
                timestamp=telemetry.timestamp,
                zone=telemetry.zone,
                severity="CRITICAL",
                title="Perimeter Breach Detected",
                message=f"Unauthorized perimeter breach at {telemetry.zone}, {telemetry.timestamp}.",
                rule_triggered="PERIMETER_BREACH",
                recommended_action=(
                    f"Lock gimbal on {telemetry.zone}, record high-res clip, and dispatch security response."
                ),
            )
        )

    # 2. Midnight / Night Loitering (Working Memory consecutive_person_frames OR explicit loitering)
    if has_person and night and (
        mem_ctx.consecutive_person_frames >= 2 or "loitering" in person_activities
    ):
        duration_note = (
            f" ({mem_ctx.consecutive_person_frames} consecutive frames)"
            if mem_ctx.consecutive_person_frames >= 2
            else ""
        )
        alerts.append(
            SecurityAlert(
                alert_id=f"ALT-{telemetry.frame_id}-LOITER",
                frame_id=telemetry.frame_id,
                timestamp=telemetry.timestamp,
                zone=telemetry.zone,
                severity="CRITICAL",
                title="Midnight Loitering Alert",
                message=f"Person loitering at {telemetry.zone}, {telemetry.timestamp}{duration_note}.",
                rule_triggered="MIDNIGHT_LOITERING",
                recommended_action=(
                    f"Hold hover at {telemetry.altitude_m:.0f}m, activate spotlight/siren, and notify owner."
                ),
            )
        )
    elif has_person and night and telemetry.zone.lower() != "dock":
        alerts.append(
            SecurityAlert(
                alert_id=f"ALT-{telemetry.frame_id}-NIGHTPERSON",
                frame_id=telemetry.frame_id,
                timestamp=telemetry.timestamp,
                zone=telemetry.zone,
                severity="WARNING",
                title="After-Hours Person Detected",
                message=f"Person spotted at {telemetry.zone}, {telemetry.timestamp}.",
                rule_triggered="AFTER_HOURS_PRESENCE",
                recommended_action=f"Monitor {telemetry.zone} for persistence across next frames.",
            )
        )

    # 3. Safety Hazards (Smoke / Fire / Sparks)
    for ent in entities:
        if ent.category == "hazard":
            alerts.append(
                SecurityAlert(
                    alert_id=f"ALT-{telemetry.frame_id}-HAZARD-{ent.label.replace(' ', '')}",
                    frame_id=telemetry.frame_id,
                    timestamp=telemetry.timestamp,
                    zone=telemetry.zone,
                    severity="CRITICAL",
                    title=f"Safety Hazard: {ent.label}",
                    message=f"{ent.label} detected at {telemetry.zone}, {telemetry.timestamp}.",
                    rule_triggered="HAZARD_DETECTED",
                    recommended_action=(
                        "Trigger fire/safety alarm, maintain 20m standoff altitude, and alert emergency services."
                    ),
                )
            )

    # 4. Repeat Vehicle Entry (Episodic Memory) + Night Vehicle
    for ent in entities:
        if ent.category == "vehicle":
            visits = mem_ctx.repeat_entity_counts.get(ent.label, 1)
            if visits >= 2:
                alerts.append(
                    SecurityAlert(
                        alert_id=f"ALT-{telemetry.frame_id}-REPEAT-{ent.label.replace(' ', '')}",
                        frame_id=telemetry.frame_id,
                        timestamp=telemetry.timestamp,
                        zone=telemetry.zone,
                        severity="WARNING",
                        title="Repeat Vehicle Entry",
                        message=(
                            f"{ent.label} entered {visits} times today "
                            f"(latest at {telemetry.zone}, {telemetry.timestamp})."
                        ),
                        rule_triggered="REPEAT_VEHICLE_ENTRY",
                        recommended_action="Cross-check vehicle against authorized visitor log.",
                    )
                )
            elif night:
                alerts.append(
                    SecurityAlert(
                        alert_id=f"ALT-{telemetry.frame_id}-NIGHTVEH",
                        frame_id=telemetry.frame_id,
                        timestamp=telemetry.timestamp,
                        zone=telemetry.zone,
                        severity="WARNING",
                        title="After-Hours Vehicle",
                        message=f"Unscheduled {ent.label} at {telemetry.zone}, {telemetry.timestamp}.",
                        rule_triggered="NIGHT_VEHICLE",
                        recommended_action="Capture license plate angle and verify delivery/resident schedule.",
                    )
                )

    # 5. Low Battery Telemetry Fusion
    if telemetry.battery_pct <= 20 and telemetry.dock_status != "DOCKED":
        sev = "CRITICAL" if any(a.severity == "CRITICAL" for a in alerts) else "WARNING"
        alerts.append(
            SecurityAlert(
                alert_id=f"ALT-{telemetry.frame_id}-BATTERY",
                frame_id=telemetry.frame_id,
                timestamp=telemetry.timestamp,
                zone=telemetry.zone,
                severity=sev,
                title="Low Drone Battery — RTH Required",
                message=(
                    f"Drone battery at {telemetry.battery_pct}% over {telemetry.zone}, {telemetry.timestamp}."
                ),
                rule_triggered="LOW_BATTERY_RTH",
                recommended_action="Flush evidence index and execute Return-to-Home (RTH) to charging dock.",
            )
        )

    return alerts


def format_log_message(
    telemetry: DroneTelemetry,
    entities: list[DetectedEntity],
    description: str,
) -> str:
    """Format a clean, readable log line matching assignment examples."""
    if entities:
        labels = ", ".join(e.label for e in entities)
        return f"{labels} spotted at {telemetry.zone}, {telemetry.timestamp}."
    clean_desc = description.strip().rstrip(".")
    return f"{clean_desc} at {telemetry.zone}, {telemetry.timestamp}."
