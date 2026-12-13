"""Automated pytest suite for Sentinel-24 Drone Security Analyst Agent."""

from __future__ import annotations

from src.agent import DroneSecurityAgent
from src.models import DroneTelemetry, FrameInput
from src.scenarios import get_scenarios


def test_truck_logged_correctly():
    agent = DroneSecurityAgent()
    frame = FrameInput(
        telemetry=DroneTelemetry(frame_id=1, timestamp="12:00", zone="Garage", altitude_m=13.0, battery_pct=85),
        frame_text="Blue Ford F150 spotted at garage.",
    )
    res = agent.process_frame(frame, use_ai=False)
    assert "Blue Ford F150" in res.log.message
    assert "Garage" in res.log.message
    assert "12:00" in res.log.message
    assert any(e.normalized_key == "blue ford f150" for e in res.entities)


def test_repeat_vehicle_entry_episodic_memory():
    agent = DroneSecurityAgent()
    f1 = FrameInput(
        telemetry=DroneTelemetry(frame_id=1, timestamp="08:15", zone="Main Gate", altitude_m=14.0, battery_pct=96),
        frame_text="Blue Ford F150 entering through main gate.",
    )
    f2 = FrameInput(
        telemetry=DroneTelemetry(frame_id=2, timestamp="08:16", zone="Garage", altitude_m=12.0, battery_pct=94),
        frame_text="Blue Ford F150 parked near garage.",
    )
    f3 = FrameInput(
        telemetry=DroneTelemetry(frame_id=3, timestamp="10:30", zone="Loading Bay", altitude_m=15.0, battery_pct=88),
        frame_text="White delivery van arriving at loading bay.",
    )
    f4 = FrameInput(
        telemetry=DroneTelemetry(frame_id=4, timestamp="12:00", zone="Garage", altitude_m=13.0, battery_pct=82),
        frame_text="Blue Ford F150 spotted at garage.",
    )

    r1 = agent.process_frame(f1, use_ai=False)
    r2 = agent.process_frame(f2, use_ai=False)
    agent.process_frame(f3, use_ai=False)
    r4 = agent.process_frame(f4, use_ai=False)

    assert not any(a.rule_triggered == "REPEAT_VEHICLE_ENTRY" for a in r1.alerts)
    assert not any(a.rule_triggered == "REPEAT_VEHICLE_ENTRY" for a in r2.alerts)
    assert any(a.rule_triggered == "REPEAT_VEHICLE_ENTRY" and "2 times today" in a.message for a in r4.alerts)


def test_midnight_loitering_alert_raised():
    agent = DroneSecurityAgent()
    f1 = FrameInput(
        telemetry=DroneTelemetry(frame_id=1, timestamp="00:01", zone="Main Gate", altitude_m=12.0, battery_pct=95),
        frame_text="Person walking near main gate in dark jacket.",
    )
    f2 = FrameInput(
        telemetry=DroneTelemetry(frame_id=2, timestamp="00:02", zone="Main Gate", altitude_m=10.0, battery_pct=92),
        frame_text="Person loitering near main gate.",
    )

    r1 = agent.process_frame(f1, use_ai=False)
    r2 = agent.process_frame(f2, use_ai=False)

    assert any(a.rule_triggered == "AFTER_HOURS_PRESENCE" for a in r1.alerts)
    loiter_alerts = [a for a in r2.alerts if a.rule_triggered == "MIDNIGHT_LOITERING"]
    assert len(loiter_alerts) == 1
    assert loiter_alerts[0].severity == "CRITICAL"
    assert "Main Gate" in loiter_alerts[0].message


def test_daytime_person_no_false_critical_alert():
    agent = DroneSecurityAgent()
    f1 = FrameInput(
        telemetry=DroneTelemetry(frame_id=1, timestamp="14:30", zone="Garage", altitude_m=12.0, battery_pct=86),
        frame_text="Person walking near garage carrying toolbox.",
    )
    res = agent.process_frame(f1, use_ai=False)
    assert not any(a.severity == "CRITICAL" for a in res.alerts)


def test_emergency_scenario_breach_hazard_and_low_battery():
    agent = DroneSecurityAgent()
    scenarios = get_scenarios()
    emergency_frames = scenarios["Emergency: Perimeter Breach + Fire Hazard + Low Battery"]
    all_alerts = []
    for frame in emergency_frames:
        res = agent.process_frame(frame, use_ai=False)
        all_alerts.extend(res.alerts)

    rules = {a.rule_triggered for a in all_alerts}
    assert "PERIMETER_BREACH" in rules
    assert "HAZARD_DETECTED" in rules
    assert "LOW_BATTERY_RTH" in rules


def test_frame_index_query_by_object_zone_and_time():
    agent = DroneSecurityAgent()
    scenarios = get_scenarios()
    for frame in scenarios["Flagship: 24h Patrol (Repeat Truck + Midnight Loitering)"]:
        agent.process_frame(frame, use_ai=False)

    ford_frames = agent.db.query_frames(object_query="Ford F150")
    assert len(ford_frames) == 3

    garage_frames = agent.db.query_frames(zone="Garage")
    assert len(garage_frames) == 2

    midnight_frames = agent.db.query_frames(start_time="00:00", end_time="00:10")
    assert len(midnight_frames) == 4


def test_summary_and_followup_qa():
    agent = DroneSecurityAgent()
    scenarios = get_scenarios()
    for frame in scenarios["Flagship: 24h Patrol (Repeat Truck + Midnight Loitering)"]:
        agent.process_frame(frame, use_ai=False)

    summary = agent.summarize_patrol(use_ai=False)
    assert "10 frames" in summary["one_sentence_summary"]
    assert len(summary["recommendations"]) >= 1

    qa_objects = agent.ask_followup("What objects were in the video?", use_ai=False)
    assert "Blue Ford F150" in qa_objects["answer"]
    assert "Person" in qa_objects["answer"]

    qa_alerts = agent.ask_followup("Why was an alert raised at midnight?", use_ai=False)
    assert "Main Gate" in qa_alerts["answer"]


def test_video_keyframe_extraction(tmp_path):
    import cv2
    import numpy as np
    from src.video_utils import advance_timestamp, extract_video_keyframes

    vid_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (64, 64))
    for i in range(6):
        frame = np.full((64, 64, 3), i * 35, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    extracted = extract_video_keyframes(vid_path, tmp_path / "frames", max_frames=3, prefix="test")
    assert len(extracted) == 3
    for _, img_path in extracted:
        assert (tmp_path / "frames").exists()
        assert len(open(img_path, "rb").read()) > 0

    assert advance_timestamp("23:59", 2) == "00:01"
