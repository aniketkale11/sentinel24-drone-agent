"""Pre-built drone patrol scenarios (telemetry + simulated video frames)."""

from __future__ import annotations

from src.models import DroneTelemetry, FrameInput

# Fixed property zone coordinates for visual map rendering
PROPERTY_ZONES: dict[str, dict] = {
    "Dock": {"x": 50, "y": 50, "lat": 18.5204, "lon": 73.8567, "desc": "Drone Charging Dock"},
    "Main Gate": {"x": 50, "y": 15, "lat": 18.5212, "lon": 73.8567, "desc": "South Main Entry Gate"},
    "Garage": {"x": 20, "y": 45, "lat": 18.5205, "lon": 73.8559, "desc": "Residential / Fleet Garage"},
    "Loading Bay": {"x": 82, "y": 45, "lat": 18.5205, "lon": 73.8575, "desc": "East Delivery Bay"},
    "Warehouse": {"x": 80, "y": 80, "lat": 18.5197, "lon": 73.8574, "desc": "Storage Warehouse"},
    "North Perimeter": {"x": 50, "y": 88, "lat": 18.5194, "lon": 73.8567, "desc": "North Fence Line"},
}


def get_scenarios() -> dict[str, list[FrameInput]]:
    """Return all built-in patrol scenarios."""
    return {
        "Flagship: 24h Patrol (Repeat Truck + Midnight Loitering)": _flagship_patrol(),
        "Emergency: Perimeter Breach + Fire Hazard + Low Battery": _emergency_patrol(),
        "Routine: Daytime Operations (Baseline)": _routine_patrol(),
    }


def _make_frame(
    frame_id: int,
    timestamp: str,
    zone: str,
    altitude_m: float,
    battery_pct: int,
    dock_status: str,
    frame_text: str,
) -> FrameInput:
    z = PROPERTY_ZONES.get(zone, PROPERTY_ZONES["Dock"])
    return FrameInput(
        telemetry=DroneTelemetry(
            frame_id=frame_id,
            timestamp=timestamp,
            zone=zone,
            altitude_m=altitude_m,
            battery_pct=battery_pct,
            dock_status=dock_status,  # type: ignore[arg-type]
            lat=z["lat"],
            lon=z["lon"],
        ),
        frame_text=frame_text,
    )


def _flagship_patrol() -> list[FrameInput]:
    return [
        _make_frame(1, "08:15", "Main Gate", 14.0, 96, "PATROLLING", "Blue Ford F150 entering through main gate."),
        _make_frame(2, "08:16", "Garage", 12.0, 94, "PATROLLING", "Blue Ford F150 parked near garage."),
        _make_frame(3, "10:30", "Loading Bay", 15.0, 88, "PATROLLING", "White delivery van arriving at loading bay."),
        _make_frame(4, "12:00", "Garage", 13.0, 82, "PATROLLING", "Blue Ford F150 spotted at garage."),
        _make_frame(5, "16:45", "North Perimeter", 18.0, 76, "PATROLLING", "Clear perimeter fence, routine patrol."),
        _make_frame(6, "23:55", "Dock", 0.0, 99, "DOCKED", "Drone docked at charging pad, property quiet."),
        _make_frame(7, "00:01", "Main Gate", 12.0, 95, "PATROLLING", "Person walking near main gate in dark jacket."),
        _make_frame(8, "00:02", "Main Gate", 10.0, 92, "HOVERING", "Person loitering near main gate, inspecting lock."),
        _make_frame(9, "00:03", "Main Gate", 10.0, 90, "HOVERING", "Person still loitering at main gate."),
        _make_frame(10, "00:05", "North Perimeter", 16.0, 87, "PATROLLING", "Clear perimeter after spotlight deterrent; subject departed."),
    ]


def _emergency_patrol() -> list[FrameInput]:
    return [
        _make_frame(1, "02:10", "Dock", 0.0, 42, "DOCKED", "Drone launching for scheduled night sweep."),
        _make_frame(2, "02:12", "North Perimeter", 15.0, 34, "PATROLLING", "Two people climbing perimeter fence near north sector."),
        _make_frame(3, "02:14", "Warehouse", 18.0, 26, "PATROLLING", "Electrical sparks and smoke rising from warehouse roof."),
        _make_frame(4, "02:16", "Warehouse", 22.0, 17, "RTH", "Smoke still visible at warehouse; drone initiating low-battery RTH."),
    ]


def _routine_patrol() -> list[FrameInput]:
    return [
        _make_frame(1, "09:00", "Main Gate", 15.0, 98, "PATROLLING", "Silver sedan entering main gate."),
        _make_frame(2, "11:15", "Loading Bay", 14.0, 91, "PATROLLING", "White cargo van parked at loading bay."),
        _make_frame(3, "14:30", "Garage", 12.0, 86, "PATROLLING", "Person walking near garage carrying toolbox."),
        _make_frame(4, "17:00", "Dock", 0.0, 82, "DOCKED", "Routine daytime patrol complete; drone docked."),
    ]

