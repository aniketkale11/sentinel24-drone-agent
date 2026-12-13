"""Sentinel-24: Drone Security Analyst Agent — Streamlit Operations Dashboard."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agent import DroneSecurityAgent
from src.models import DroneTelemetry, FrameInput
from src.scenarios import PROPERTY_ZONES, get_scenarios
from src.storage import FrameIndexDB
from src.video_utils import advance_timestamp, extract_video_keyframes

st.set_page_config(
    page_title="Sentinel-24 | Drone Security Analyst Agent",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom dark ops styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .alert-critical {
        background: rgba(239, 68, 68, 0.12);
        border-left: 4px solid #EF4444;
        padding: 12px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    .alert-warning {
        background: rgba(245, 158, 11, 0.12);
        border-left: 4px solid #F59E0B;
        padding: 12px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    .summary-banner {
        background: linear-gradient(90deg, rgba(0,212,255,0.12), rgba(19,26,38,0.9));
        border: 1px solid rgba(0,212,255,0.35);
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_default_api_key() -> str:
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


def _init_state() -> None:
    if "db" not in st.session_state:
        st.session_state.db = FrameIndexDB(":memory:")
    if "agent" not in st.session_state:
        st.session_state.agent = DroneSecurityAgent(
            db=st.session_state.db,
            api_key=_get_default_api_key(),
        )
    if "step_idx" not in st.session_state:
        st.session_state.step_idx = 0
    if "scenario_name" not in st.session_state:
        st.session_state.scenario_name = list(get_scenarios().keys())[0]
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "patrol_summary" not in st.session_state:
        st.session_state.patrol_summary = None
    if "custom_frame_counter" not in st.session_state:
        st.session_state.custom_frame_counter = 100


_init_state()
agent: DroneSecurityAgent = st.session_state.agent
db: FrameIndexDB = st.session_state.db
scenarios = get_scenarios()

# ---------------- Sidebar ----------------
use_ai = agent.gemini.is_available
with st.sidebar:
    st.markdown("## 🛸 Sentinel-24 Control")
    st.caption("1️⃣ Pick a scenario and run the drone patrol:")
    selected_scenario = st.selectbox(
        "Patrol Scenario",
        options=list(scenarios.keys()),
        index=list(scenarios.keys()).index(st.session_state.scenario_name),
        help="Switch between normal, repeat-entry/midnight, and emergency drone patrols.",
    )
    if selected_scenario != st.session_state.scenario_name:
        st.session_state.scenario_name = selected_scenario
        agent.reset()
        st.session_state.step_idx = 0
        st.session_state.chat_history = []
        st.session_state.patrol_summary = None
        st.rerun()

    current_frames = scenarios[selected_scenario]
    total_frames = len(current_frames)

    col_run, col_step = st.columns(2)
    with col_run:
        if st.button("▶ Run Full", use_container_width=True, type="primary", help="Process all frames in the selected scenario at once."):
            while st.session_state.step_idx < total_frames:
                agent.process_frame(current_frames[st.session_state.step_idx], use_ai=use_ai)
                st.session_state.step_idx += 1
            st.session_state.patrol_summary = agent.summarize_patrol(use_ai=use_ai)
            st.rerun()

    with col_step:
        disabled_step = st.session_state.step_idx >= total_frames
        if st.button("⏭ Step 1", use_container_width=True, disabled=disabled_step, help="Process 1 frame at a time to watch memory & alerts update live."):
            agent.process_frame(current_frames[st.session_state.step_idx], use_ai=use_ai)
            st.session_state.step_idx += 1
            st.session_state.patrol_summary = agent.summarize_patrol(use_ai=use_ai)
            st.rerun()

    if st.button("🔄 Reset Session", use_container_width=True):
        agent.reset()
        st.session_state.step_idx = 0
        st.session_state.chat_history = []
        st.session_state.patrol_summary = None
        st.rerun()

    st.progress(
        min(st.session_state.step_idx / max(total_frames, 1), 1.0),
        text=f"Processed {st.session_state.step_idx}/{total_frames} scenario frames",
    )

    st.divider()
    st.markdown("**How It Works**")
    st.caption(
        "1. **Fuse:** Pair drone telemetry + camera frame\n"
        "2. **Remember:** Track loitering & repeat visits\n"
        "3. **Act:** Raise alerts, index frames & answer Q&A"
    )

# ---------------- Main Header ----------------
st.markdown("# 🛸 Sentinel-24 — Drone Security Analyst")
st.caption("Watches a property from a docked drone, logs vehicles & people, raises real-time alerts, and answers follow-up questions.")

all_frames = db.get_all_frames()
all_alerts = db.get_all_alerts()
all_logs = db.get_all_logs()

crit_alerts = [a for a in all_alerts if a.severity == "CRITICAL"]
warn_alerts = [a for a in all_alerts if a.severity == "WARNING"]
latest_frame = all_frames[-1] if all_frames else None

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Indexed Frames", len(all_frames), help="Total video frames analyzed and saved in the searchable index.")
k2.metric("Critical Alerts", len(crit_alerts), help="High-priority threats (midnight loitering, fence breach, fire/smoke).")
k3.metric("Warnings", len(warn_alerts), help="Noteworthy events (repeat vehicle visits, after-hours presence, low battery).")
k4.metric("Drone Battery", f"{latest_frame['battery_pct']}%" if latest_frame else "100%", help="Latest drone battery level from telemetry.")
k5.metric("Current Zone", latest_frame["zone"] if latest_frame else "Dock", help="Property zone the drone is currently monitoring.")

# One-Sentence AI Summary Banner or Quick Start Guide
if st.session_state.patrol_summary:
    ps = st.session_state.patrol_summary
    recs_html = "".join(f"<li>{r}</li>" for r in ps.get("recommendations", []))
    st.markdown(
        f"""
        <div class="summary-banner">
            <strong>🧠 One-Sentence Patrol Summary</strong> <span style="opacity:0.7;">({ps.get('engine', 'hybrid-rule')})</span><br/>
            <span style="font-size:1.05rem;">{ps['one_sentence_summary']}</span>
            <ul style="margin-top:8px; margin-bottom:0;">{recs_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.info(
        "👋 **Quick Start:** Click **▶ Run Full** in the left sidebar to analyze a patrol, "
        "or open **🧪 Test Live Input** below to upload your own image/video."
    )

# ---------------- Map + Telemetry ----------------
map_col, chart_col = st.columns([1.15, 1])

with map_col:
    st.subheader("📍 Property Zone Map & Drone Position")
    zone_severity: dict[str, str] = {}
    for a in all_alerts:
        prev = zone_severity.get(a.zone)
        if a.severity == "CRITICAL" or prev is None:
            zone_severity[a.zone] = a.severity

    fig_map = go.Figure()
    fig_map.add_shape(
        type="rect", x0=5, y0=5, x1=95, y1=95,
        line=dict(color="#2E3D55", width=2, dash="dot"),
    )

    for zname, coords in PROPERTY_ZONES.items():
        sev = zone_severity.get(zname)
        is_current = latest_frame and latest_frame["zone"] == zname
        color = "#38BDF8" if is_current else "#64748B"
        if sev == "CRITICAL":
            color = "#EF4444"
        elif sev == "WARNING":
            color = "#F59E0B"

        fig_map.add_trace(
            go.Scatter(
                x=[coords["x"]],
                y=[coords["y"]],
                mode="markers+text",
                marker=dict(size=22 if is_current else 16, color=color, line=dict(width=2, color="#FFFFFF")),
                text=[f"{'🛸 ' if is_current else ''}{zname}"],
                textposition="top center",
                hovertext=f"{zname}: {coords['desc']}",
                showlegend=False,
            )
        )

    fig_map.update_layout(
        height=310,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#0B0F17",
        plot_bgcolor="#131A26",
        xaxis=dict(range=[0, 100], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[0, 100], showgrid=False, zeroline=False, showticklabels=False),
    )
    st.plotly_chart(fig_map, use_container_width=True)

with chart_col:
    st.subheader("📡 Drone Telemetry Stream")
    if all_frames:
        df_tel = pd.DataFrame(
            [
                {
                    "Frame": f"F{f['frame_id']} ({f['timestamp']})",
                    "Battery (%)": f["battery_pct"],
                    "Altitude (m)": f["altitude_m"],
                }
                for f in all_frames
            ]
        )
        fig_tel = go.Figure()
        fig_tel.add_trace(go.Scatter(x=df_tel["Frame"], y=df_tel["Battery (%)"], mode="lines+markers", name="Battery %", line=dict(color="#00D4FF")))
        fig_tel.add_trace(go.Scatter(x=df_tel["Frame"], y=df_tel["Altitude (m)"], mode="lines+markers", name="Altitude (m)", line=dict(color="#A78BFA")))
        fig_tel.update_layout(
            height=310,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#131A26",
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_tel, use_container_width=True)
    else:
        st.caption("Telemetry graph will populate as frames arrive.")

# ---------------- Tabs ----------------
tab_alerts, tab_index, tab_chat, tab_inject = st.tabs(
    [
        f"🚨 Alerts & Logs ({len(all_alerts)})",
        f"🗂️ Frame-by-Frame Index ({len(all_frames)})",
        "💬 Ask the Agent (Q&A)",
        "🧪 Live Frame Injector",
    ]
)

with tab_alerts:
    c_left, c_right = st.columns([1.1, 1])
    with c_left:
        st.markdown("#### Security & Safety Alerts")
        if not all_alerts:
            st.success("No security or safety alerts raised.")
        for a in reversed(all_alerts):
            css_cls = "alert-critical" if a.severity == "CRITICAL" else "alert-warning"
            st.markdown(
                f"""
                <div class="{css_cls}">
                    <strong>[{a.severity}] {a.title}</strong> — <code>Frame #{a.frame_id} • {a.timestamp} • {a.zone}</code><br/>
                    {a.message}<br/>
                    <small><b>Rule:</b> {a.rule_triggered} &nbsp;|&nbsp; <b>Recommended Action:</b> {a.recommended_action}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c_right:
        st.markdown("#### Activity Logs")
        if all_logs:
            df_logs = pd.DataFrame(
                [
                    {
                        "Frame": l.frame_id,
                        "Time": l.timestamp,
                        "Zone": l.zone,
                        "Log Entry": l.message,
                        "Engine": l.engine,
                    }
                    for l in all_logs
                ]
            )
            st.dataframe(df_logs, use_container_width=True, hide_index=True)
        else:
            st.caption("No logs recorded yet.")

with tab_index:
    st.markdown("#### Search Indexed Frames (SQLite + FTS5)")
    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    q_obj = f1.text_input("Object / Keyword Query", placeholder="e.g. truck, Ford F150, person, smoke")
    q_zone = f2.selectbox("Zone", options=["All"] + list(PROPERTY_ZONES.keys()))
    q_start = f3.text_input("Start Time (HH:MM)", placeholder="00:00")
    q_end = f4.text_input("End Time (HH:MM)", placeholder="23:59")

    results = db.query_frames(
        object_query=q_obj or None,
        zone=q_zone,
        start_time=q_start or None,
        end_time=q_end or None,
    )
    st.caption(f"Showing {len(results)} matching frame(s)")
    for r in results:
        ents = ", ".join(f"{e.label} ({e.activity})" for e in r["entities"]) or "None"
        with st.expander(
            f"Frame #{r['frame_id']} | {r['timestamp']} | {r['zone']} | {r['description']}",
            expanded=False,
        ):
            st.write(f"**Entities:** {ents}")
            st.write(
                f"**Telemetry:** Altitude `{r['altitude_m']}m` • Battery `{r['battery_pct']}%` • Status `{r['dock_status']}` • Engine `{r['engine_used']}`"
            )
            st.write(f"**Agent Reasoning Trace:** {r['reasoning_trace']}")

with tab_chat:
    st.markdown("#### Ask Follow-Up Questions")
    qcols = st.columns(4)
    quick_qs = [
        "What objects were in the video?",
        "Show all truck events",
        "Why was an alert raised at midnight?",
        "How many times did the Blue Ford F150 appear?",
    ]
    clicked_q = None
    for idx, qq in enumerate(quick_qs):
        if qcols[idx].button(qq, use_container_width=True):
            clicked_q = qq

    user_q = st.chat_input("Ask about objects, timestamps, alerts, or patterns...")
    active_q = clicked_q or user_q

    if active_q:
        st.session_state.chat_history.append({"role": "user", "content": active_q})
        resp = agent.ask_followup(active_q, use_ai=use_ai)
        st.session_state.chat_history.append(
            {"role": "assistant", "content": f"{resp['answer']}\n\n_Engine: {resp['engine']}_"}
        )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

def _process_video_clip(
    video_path: Path,
    start_time: str,
    zone: str,
    altitude_m: float,
    battery_pct: int,
    max_frames: int,
    frame_text: str | None,
) -> int:
    """Sample keyframes from `video_path` and run each through the agent."""
    tmp_dir = Path(tempfile.gettempdir()) / "sentinel24_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    zinfo = PROPERTY_ZONES[zone]
    keyframes = extract_video_keyframes(
        video_path,
        tmp_dir,
        max_frames=max_frames,
        prefix=f"v{st.session_state.custom_frame_counter}",
    )
    for step_i, (_, jpg_path) in enumerate(keyframes):
        st.session_state.custom_frame_counter += 1
        fid = st.session_state.custom_frame_counter
        frame_in = FrameInput(
            telemetry=DroneTelemetry(
                frame_id=fid,
                timestamp=advance_timestamp(start_time, step_i),
                zone=zone,
                altitude_m=float(altitude_m),
                battery_pct=max(1, int(battery_pct) - step_i),
                dock_status="HOVERING" if altitude_m > 0 else "DOCKED",
                lat=zinfo["lat"],
                lon=zinfo["lon"],
            ),
            frame_text=frame_text,
            image_path=jpg_path,
        )
        agent.process_frame(frame_in, use_ai=use_ai)
    st.session_state.patrol_summary = agent.summarize_patrol(use_ai=use_ai)
    return len(keyframes)


with tab_inject:
    st.markdown("#### Inject Dynamic Frame & Telemetry (Text, Real Image, or Video Clip)")
    suspect_vid = Path("assets/garage_breakin_30s (Suspect detected).mp4")
    normal_vid = Path("assets/Noraml CCTV clip.mp4")
    if suspect_vid.exists() or normal_vid.exists():
        st.caption("⚡ **1-Click Sample Videos (preview & analyze):**")
        sc1, sc2 = st.columns(2)
        if suspect_vid.exists():
            with sc1:
                st.video(str(suspect_vid))
                if st.button("🚨 Analyze Suspect Break-in Video (Night)", use_container_width=True):
                    with st.spinner("Sampling keyframes & analyzing break-in video..."):
                        n = _process_video_clip(suspect_vid, "00:01", "Garage", 12.0, 85, 3, None)
                    st.success(f"Processed {n} keyframes from {suspect_vid.name}!")
                    st.rerun()
        if normal_vid.exists():
            with sc2:
                st.video(str(normal_vid))
                if st.button("📹 Analyze Normal CCTV Clip (Daytime)", use_container_width=True):
                    with st.spinner("Sampling keyframes & analyzing normal CCTV clip..."):
                        n = _process_video_clip(normal_vid, "12:00", "Main Gate", 14.0, 88, 3, None)
                    st.success(f"Processed {n} keyframes from {normal_vid.name}!")
                    st.rerun()

    with st.form("inject_form"):
        ic1, ic2, ic3, ic4 = st.columns(4)
        inj_time = ic1.text_input("Timestamp (HH:MM)", value="12:00")
        inj_zone = ic2.selectbox("Zone", options=list(PROPERTY_ZONES.keys()), index=1)
        inj_alt = ic3.number_input("Altitude (m)", min_value=0.0, max_value=120.0, value=14.0)
        inj_batt = ic4.slider("Battery (%)", min_value=1, max_value=100, value=85)

        inj_text = st.text_input(
            "Simulated Frame Description (leave blank for pure image/video vision)",
            value="",
            placeholder="e.g. Person loitering near main gate with flashlight.",
        )
        uc1, uc2 = st.columns([2, 1])
        inj_media = uc1.file_uploader(
            "Optional Real Image or Video Clip (PNG/JPG/MP4/MOV/AVI)",
            type=["png", "jpg", "jpeg", "mp4", "mov", "avi"],
        )
        max_vid_frames = uc2.slider("Video Keyframes to Sample", min_value=2, max_value=6, value=4)
        submitted = st.form_submit_button("🚀 Inject & Analyze", type="primary")

    if submitted:
        tmp_dir = Path(tempfile.gettempdir()) / "sentinel24_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        zinfo = PROPERTY_ZONES[inj_zone]

        is_video = inj_media is not None and inj_media.name.lower().endswith((".mp4", ".mov", ".avi"))
        if is_video:
            vid_path = tmp_dir / f"upload_{st.session_state.custom_frame_counter}_{inj_media.name}"
            vid_path.write_bytes(inj_media.getvalue())
            with st.spinner("Sampling keyframes & analyzing video with Sentinel-24..."):
                n = _process_video_clip(
                    vid_path, inj_time, inj_zone, float(inj_alt), int(inj_batt),
                    max_vid_frames, inj_text.strip() or None,
                )
            st.success(f"Processed {n} video keyframes from {inj_media.name}!")
            st.rerun()
        else:
            st.session_state.custom_frame_counter += 1
            fid = st.session_state.custom_frame_counter
            img_path = None
            if inj_media is not None:
                img_path = str(tmp_dir / f"frame_{fid}_{inj_media.name}")
                Path(img_path).write_bytes(inj_media.getvalue())

            custom_frame = FrameInput(
                telemetry=DroneTelemetry(
                    frame_id=fid,
                    timestamp=inj_time,
                    zone=inj_zone,
                    altitude_m=float(inj_alt),
                    battery_pct=int(inj_batt),
                    dock_status="HOVERING" if inj_alt > 0 else "DOCKED",
                    lat=zinfo["lat"],
                    lon=zinfo["lon"],
                ),
                frame_text=inj_text.strip() or (None if img_path else "Routine visual check."),
                image_path=img_path,
            )
            res = agent.process_frame(custom_frame, use_ai=use_ai)
            st.session_state.patrol_summary = agent.summarize_patrol(use_ai=use_ai)
            st.success(f"Frame #{fid} processed ({res.engine_used}): {res.log.message}")
            if res.alerts:
                for a in res.alerts:
                    st.error(f"[{a.severity}] {a.message} — Action: {a.recommended_action}")
            st.rerun()
