"""Sentinel-24: Drone Security Analyst Agent — Clean, User-Friendly Operations Dashboard."""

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
    page_title="Sentinel-24 | Drone Security Analyst",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean dark-ops styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1200px; }
    .alert-critical {
        background: rgba(239, 68, 68, 0.12);
        border-left: 4px solid #EF4444;
        padding: 12px 14px;
        border-radius: 8px;
        margin-bottom: 8px;
    }
    .alert-warning {
        background: rgba(245, 158, 11, 0.12);
        border-left: 4px solid #F59E0B;
        padding: 12px 14px;
        border-radius: 8px;
        margin-bottom: 8px;
    }
    .summary-banner {
        background: linear-gradient(90deg, rgba(0,212,255,0.12), rgba(19,26,38,0.92));
        border: 1px solid rgba(0,212,255,0.35);
        border-radius: 12px;
        padding: 16px 20px;
        margin: 10px 0 16px 0;
    }
    .welcome-box {
        background: #131A26;
        border: 1px solid #243044;
        border-radius: 12px;
        padding: 20px 24px;
        margin: 12px 0 18px 0;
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
use_ai = agent.gemini.is_available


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


# Optional compact sidebar info (for users who open it)
with st.sidebar:
    st.markdown("### 🛸 About Sentinel-24")
    st.caption(
        "1. **Fuse:** Telemetry + Camera Frame\n"
        "2. **Remember:** Loitering & Repeat Visits\n"
        "3. **Act:** Alerts, Searchable Index & Q&A"
    )

# ---------------- Header ----------------
st.markdown("# 🛸 Sentinel-24 — Drone Security Analyst")
st.caption("AI security guard for docked drones: detects intruders & vehicles, raises alerts, indexes frames, and answers questions.")

# ---------------- Top Control Bar (Right in front of the user!) ----------------
ctrl_1, ctrl_2, ctrl_3, ctrl_4 = st.columns([2.6, 1.1, 1.0, 0.8])
with ctrl_1:
    selected_scenario = st.selectbox(
        "Choose Patrol Scenario",
        options=list(scenarios.keys()),
        index=list(scenarios.keys()).index(st.session_state.scenario_name),
        label_visibility="collapsed",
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

with ctrl_2:
    if st.button("▶ Run Full Patrol", use_container_width=True, type="primary"):
        while st.session_state.step_idx < total_frames:
            agent.process_frame(current_frames[st.session_state.step_idx], use_ai=use_ai)
            st.session_state.step_idx += 1
        st.session_state.patrol_summary = agent.summarize_patrol(use_ai=use_ai)
        st.rerun()

with ctrl_3:
    disabled_step = st.session_state.step_idx >= total_frames
    if st.button("⏭ Step 1 Frame", use_container_width=True, disabled=disabled_step):
        agent.process_frame(current_frames[st.session_state.step_idx], use_ai=use_ai)
        st.session_state.step_idx += 1
        st.session_state.patrol_summary = agent.summarize_patrol(use_ai=use_ai)
        st.rerun()

with ctrl_4:
    if st.button("🔄 Reset", use_container_width=True):
        agent.reset()
        st.session_state.step_idx = 0
        st.session_state.chat_history = []
        st.session_state.patrol_summary = None
        st.rerun()

all_frames = db.get_all_frames()
all_alerts = db.get_all_alerts()
all_logs = db.get_all_logs()
crit_alerts = [a for a in all_alerts if a.severity == "CRITICAL"]
warn_alerts = [a for a in all_alerts if a.severity == "WARNING"]
latest_frame = all_frames[-1] if all_frames else None

# ---------------- KPI Strip ----------------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Frames Analyzed", len(all_frames), help="Total frames saved in the searchable index.")
k2.metric("Critical Alerts", len(crit_alerts), help="Immediate threats (midnight loitering, fence breach, fire).")
k3.metric("Warnings", len(warn_alerts), help="Repeat vehicle entries, after-hours presence, or low battery.")
k4.metric("Drone Battery", f"{latest_frame['battery_pct']}%" if latest_frame else "100%")
k5.metric("Current Zone", latest_frame["zone"] if latest_frame else "Dock")

# ---------------- Welcome Card (when empty) or AI Summary Banner ----------------
suspect_vid = Path("assets/garage_breakin_30s (Suspect detected).mp4")
normal_vid = Path("assets/Noraml CCTV clip.mp4")

if not all_frames:
    st.markdown(
        """
        <div class="welcome-box">
            <strong>👋 Welcome! Pick any 1-click option below to see Sentinel-24 in action:</strong><br/>
            <span style="opacity:0.8; font-size:0.92rem;">
                Click <b>▶ Run Full Patrol</b> above to test simulated drone patrols, or test a real CCTV video directly:
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    w1, w2, w3 = st.columns(3)
    if w1.button("▶ Run Flagship 24h Patrol", use_container_width=True, type="primary"):
        while st.session_state.step_idx < total_frames:
            agent.process_frame(current_frames[st.session_state.step_idx], use_ai=use_ai)
            st.session_state.step_idx += 1
        st.session_state.patrol_summary = agent.summarize_patrol(use_ai=use_ai)
        st.rerun()
    if suspect_vid.exists() and w2.button("🚨 Test Break-in Video (Night)", use_container_width=True):
        with st.spinner("Analyzing break-in video..."):
            _process_video_clip(suspect_vid, "00:01", "Garage", 12.0, 85, 3, None)
        st.rerun()
    if normal_vid.exists() and w3.button("📹 Test Normal CCTV (Daytime)", use_container_width=True):
        with st.spinner("Analyzing normal CCTV clip..."):
            _process_video_clip(normal_vid, "12:00", "Main Gate", 14.0, 88, 3, None)
        st.rerun()
elif st.session_state.patrol_summary:
    ps = st.session_state.patrol_summary
    recs_html = "".join(f"<li>{r}</li>" for r in ps.get("recommendations", []))
    st.markdown(
        f"""
        <div class="summary-banner">
            <strong>🧠 One-Sentence AI Patrol Summary</strong> <span style="opacity:0.7;">({ps.get('engine', 'hybrid-rule')})</span><br/>
            <span style="font-size:1.05rem;">{ps['one_sentence_summary']}</span>
            <ul style="margin-top:8px; margin-bottom:0;">{recs_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not agent.gemini.is_available:
        st.warning("⚠️ `GEMINI_API_KEY` is not set in Streamlit Secrets — running in offline `hybrid-rule` mode (cannot inspect video pixels).")
    elif agent.gemini.last_error:
        st.warning(f"⚠️ Gemini API fallback active (`hybrid-rule` used): `{agent.gemini.last_error[:180]}`")

# ---------------- Clean 5-Tab Navigation (1 Job Per Tab!) ----------------
tab_overview, tab_alerts, tab_index, tab_chat, tab_inject = st.tabs(
    [
        "📊 Overview & Map",
        f"🚨 Alerts & Logs ({len(all_alerts)})",
        f"🗂️ Search Frames ({len(all_frames)})",
        "💬 Ask AI (Q&A)",
        "🎥 Test Live Video / Image",
    ]
)

with tab_overview:
    st.caption("Live property map showing where the drone is and which zones have alerts, plus battery & altitude history.")
    map_col, chart_col = st.columns([1.15, 1])

    with map_col:
        st.subheader("📍 Property Zone Map")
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
        st.subheader("📡 Drone Battery & Altitude")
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
            st.info("Run a patrol or test a video above to see live battery & altitude telemetry.")

with tab_alerts:
    st.caption("Immediate security/safety alerts raised by the agent (left) and the full chronological activity log (right).")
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
    st.caption("Search every analyzed frame stored in SQLite + FTS5 by object (e.g. 'Ford F150'), zone, or time window.")
    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    q_obj = f1.text_input("Search Object or Keyword", placeholder="e.g. truck, Ford F150, person, smoke")
    q_zone = f2.selectbox("Zone", options=["All"] + list(PROPERTY_ZONES.keys()))
    q_start = f3.text_input("From Time (HH:MM)", placeholder="00:00")
    q_end = f4.text_input("To Time (HH:MM)", placeholder="23:59")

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
    st.caption("Ask follow-up questions in plain English about what the drone saw across the patrol.")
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

    user_q = st.chat_input("Ask anything about objects, timestamps, or alerts...")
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

with tab_inject:
    st.caption("Watch and test our 2 sample CCTV clips in 1 click, or upload your own text, photo, or MP4 video.")
    if suspect_vid.exists() or normal_vid.exists():
        st.markdown("#### ⚡ 1-Click Sample Videos")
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

    st.markdown("#### 🧪 Custom Frame / Photo / Video Upload")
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
            "Upload Image or Video Clip (PNG/JPG/MP4/MOV/AVI)",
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
