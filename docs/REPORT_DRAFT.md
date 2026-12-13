# Sentinel-24: Autonomous Drone Security Analyst Agent
**FlytBase Hiring Assignment — Agentic AI Engineer**

> **How to Submit:** Copy this document into a **Google Doc** (or export as **PDF** to Google Drive) and set sharing to **"Anyone with the link can view"**. Add 2–3 screenshots of your running dashboard before exporting.

---

## 1. Feature Specification

### Value to a Property Owner
A docked security drone generates continuous video and telemetry, which is impractical for a property owner to monitor manually. **Sentinel-24** acts as an autonomous 24/7 security analyst that:
1. Converts raw telemetry + video frames into **human-readable activity logs** (`"Blue Ford F150 spotted at Garage, 12:00."`).
2. Connects events across time using stateful memory to raise **context-aware alerts** (`"Person loitering at Main Gate, 00:02 (2 consecutive frames)."`).
3. Indexes every frame in a **searchable database** so owners can filter by time/object (`"show all truck events"`) and ask follow-up questions in plain English.

### Key Requirements
1. **Telemetry-Visual Fusion:** Pair every video frame with timestamp, zone, altitude, battery, and dock status before reasoning.
2. **Stateful Cross-Frame Memory:** Detect both *duration* (consecutive-frame loitering) and *frequency* (repeat vehicle visits across the day).
3. **Actionable Alerting, Indexing & Q&A:** Raise severity-ranked alerts with recommended drone actions, maintain a frame-by-frame index, and answer follow-up questions.

---

## 2. Approach, Architecture & Innovation (`Fuse → Remember → Reason → Act`)

Most naive prototypes send each frame to an LLM in isolation (`Frame → Prompt → Alert`), which fails to detect repeat visits, misses temporal loitering, and wastes API quota. **Sentinel-24** uses a **Dual-Memory Hybrid Agent**:

```mermaid
flowchart TD
    subgraph IN["1. Ingestion & Multimodal Input"]
        SC["3 Built-in Scenarios (JSON Telemetry + Frames)"]
        INJ["Live Frame Injector (Text / Image / MP4 Video)"]
        CV["OpenCV Keyframe Extractor (src/video_utils.py)"]
        INJ -->|"If Video"| CV
    end

    subgraph AGENT["2. Sentinel-24 Agent Core (src/agent.py)"]
        FUSE["Telemetry-Visual Fusion (Time, Zone, Alt, Battery)"]
        SC --> FUSE
        INJ -->|"Text or Image"| FUSE
        CV --> FUSE

        WM["Working Memory: 5-Frame Window (src/memory.py)"]
        EM["Episodic Memory: SQLite History (src/storage.py)"]
        FUSE --> WM
        FUSE --> EM

        WM -->|"Duration: Loitering"| GATE["Hybrid Decision Gate"]
        EM -->|"Frequency: Repeat Visits"| GATE
    end

    subgraph REASON["3. AI + Safety Guardrails"]
        GEM["Gemini 3.5 Flash + Multi-Model Fallback (src/gemini_client.py)"]
        RULES["Deterministic Fusion Rules (src/rules.py)"]
        GATE --> GEM
        GATE --> RULES
    end

    subgraph OUT["4. Index & Streamlit Dashboard (app.py)"]
        DB["SQLite + FTS5 Index (Frames, Logs, Alerts, Sightings)"]
        UI["Dashboard (Zone Map, Telemetry, Alerts, Search, Q&A Chat)"]
        GEM --> DB
        RULES --> DB
        DB --> UI
    end
```

### What Makes This Design Different (Experimentation & Innovation)
1. **Dual-Memory Reasoning:**
   - **Working Memory (`src/memory.py`):** A 5-frame sliding window (`deque`) tracking consecutive presence in the same zone to catch *loitering duration*.
   - **Episodic Memory (`src/storage.py`):** Queries SQLite `entity_sightings` with *episode grouping*—consecutive frames (`1 → 2`) count as 1 visit, whereas returning after a gap counts as a 2nd visit (`"Blue Ford F150 entered 2 times today"`).
2. **Telemetry-Visual Fusion:** The same visual detection means different things depending on telemetry—a person walking at `12:00` raises `0` alerts, while a person lingering at `00:02` at `Main Gate` raises `CRITICAL MIDNIGHT_LOITERING`.
3. **Resilient Multi-Model + Deterministic Hybrid Gate:**
   - **Gemini 3.5 Flash** handles multimodal vision (text, images, and OpenCV-sampled `.mp4` keyframes), one-sentence summaries, and Q&A.
   - Automatic fallback cascades across free-tier models (`gemini-3.5-flash` → `gemini-3.5-flash-lite` → `gemini-2.5-flash-lite`) and finally to deterministic `hybrid-rule` mode so the deployed app **never crashes**.

---

## 3. Assumptions & Tool Choices

| Area | Choice Made | Why (Trade-offs vs. Alternatives) |
| :--- | :--- | :--- |
| **Data** | Hybrid: 3 JSON scenarios + Live Injector + `.mp4` Video & Image Upload | Satisfies simulated text frames, enables deterministic edge-case testing, and proves real multimodal vision works on CCTV footage. |
| **VLM / LLM** | **Gemini 3.5 Flash** (`google-genai` SDK) | Unlike CLIP/BLIP alone (which require GPU hosting and only caption/match), Gemini handles text + images, enforces strict Pydantic `response_schema` JSON, and powers Q&A on a free API tier. |
| **Agent Design** | Custom Python `Fuse → Remember → Act` loop | Lighter and more transparent than LangChain/LangGraph for a focused 4-stage pipeline, with full control over dual memory and fallback guardrails. |
| **Indexing** | **SQLite + FTS5** | Supports exact `WHERE` time-range/zone filters *and* fast full-text object search (`"Ford F150"`) with ~0MB overhead, avoiding ChromaDB's heavy RAM/embedding costs on free cloud hosting. |
| **UI & Hosting** | **Streamlit + Streamlit Community Cloud** | Single-language Python stack with interactive Plotly zone map & telemetry charts, and zero 50-second cold-start sleep compared to Render free tier. |

---

## 4. Testing, Debugging & Results

### Automated Test Suite (`tests/test_agent.py` — 8/8 Passing)
- `test_truck_logged_correctly`: Verifies `"Blue Ford F150 spotted at Garage, 12:00."`
- `test_repeat_vehicle_entry_episodic_memory`: Verifies consecutive frames (`08:15 → 08:16`) count as 1 visit and returning at `12:00` triggers `"entered 2 times today"`.
- `test_midnight_loitering_alert_raised`: Verifies `CRITICAL MIDNIGHT_LOITERING` at `00:02 @ Main Gate`.
- `test_daytime_person_no_false_critical_alert`: Verifies daytime worker (`14:30 @ Garage`) raises `0` critical alerts.
- `test_emergency_scenario_breach_hazard_and_low_battery`: Verifies `PERIMETER_BREACH`, `HAZARD_DETECTED`, and `LOW_BATTERY_RTH` (`17%`).
- `test_frame_index_query_by_object_zone_and_time`: Verifies SQLite FTS5 search (`"Ford F150"`, `"Garage"`, `"00:00–00:10"`).
- `test_summary_and_followup_qa`: Verifies one-sentence summary and grounded Q&A.
- `test_video_keyframe_extraction`: Verifies OpenCV `.mp4` keyframe sampling and 24h timestamp rollover.

### Real Experimentation & What We Learned From Testing
- **Quota Resilience Discovery:** During live video testing, `gemini-3.5-flash` hit its 20 req/day free-tier cap (`429 RESOURCE_EXHAUSTED`), causing image-only frames to fall back to rule mode. Adding multi-model fallback (`gemini-3.5-flash-lite` / `gemini-2.5-flash-lite`) immediately restored live vision analysis.
- **Telemetry-Fusion False-Positive Fix:** Testing a normal daytime street video initially raised alerts when the Live Injector defaulted to `01:30` (midnight) and `19%` battery—proving telemetry-visual fusion was active, and prompting us to set safe defaults (`12:00`, `85%`) for normal uploads.

### Sample Verified Outputs
- **Log:** `"Blue Ford F150 spotted at Garage, 12:00."`
- **Alert (Simulated):** `[CRITICAL] Person loitering at Main Gate, 00:02 (2 consecutive frames).` → *Action: Hold hover at 10m, activate spotlight/siren, notify owner.*
- **Alert (30s Break-in Video):** `[CRITICAL] forced entry tool detected at Garage, 00:03.` (after Gemini Vision observed two hooded suspects progressing from walking → peering into window → breaking garage glass).

---

## 5. How AI Tools Were Used & New Tools Learned

### Specific AI Tool Usage
- **Architecture First:** Designed the `Fuse → Remember → Act` dual-memory flow before writing code.
- **Scaffolding & Refinement:** Used AI to scaffold Pydantic schemas (`src/models.py`), SQLite FTS5 indexing (`src/storage.py`), and the Streamlit UI (`app.py`), then debugged and refined episode-grouping in `src/memory.py` and multi-model fallback in `src/gemini_client.py`.
- **Verification:** Wrote 8 `pytest` cases and ran live Gemini Vision tests on real `.mp4` clips to verify behavior.

### New Tools Learned
- **SQLite FTS5:** Learned how FTS5 virtual tables combine with SQL `WHERE` filters for fast object + time-range indexing without a separate vector DB.
- **Gemini Structured Outputs & Multimodal Vision:** Learned how to enforce Pydantic `response_schema` JSON outputs from `google-genai` and build multi-model free-tier fallbacks.
- **OpenCV (`opencv-python-headless`) + H.264:** Learned keyframe sampling from `.mp4` clips and re-encoding to `libx264` for browser playback in Streamlit.

---

## 6. Scalability & Next Steps

To scale from **1 docked drone** to **100+ drones across enterprise sites**:
1. **Event-Driven Ingestion:** Replace JSON/file uploads with **MQTT / Kafka** ingesting live RTSP keyframes + MAVLink telemetry.
2. **Edge Keyframe Filtering:** Run lightweight motion/YOLO detection on the drone dock edge unit so only novel/changed keyframes hit cloud VLMs—cutting API/GPU cost by **70–80%**.
3. **Distributed State & Search:** Replace in-memory Working Memory with **Redis** (keyed by `drone_id`) and SQLite with **PostgreSQL + pgvector** for multi-site semantic and temporal search.

---

## 7. Video Walkthrough Script (5–8 Minutes, Your Voiceover)

### Part 1: Your Process (~1.5 mins / 20%)
1. Explain the problem: A docked drone needs **memory over time**, not isolated single-frame captions.
2. Show the architecture (`Fuse → Remember → Act`) and explain **Working Memory (duration)** vs. **Episodic Memory (frequency)**.
3. Show your IDE (`src/memory.py`, `src/rules.py`) and run `pytest` (`8 passed`) to prove reliability.

### Part 2: Live Demo (~5 mins / 80%)
1. Open your **live deployed Streamlit link**.
2. Select **Flagship: 24h Patrol** and click **⏭ Step 1** a few times:
   - Show Frame 1–2 (`Blue Ford F150` = 1 visit) → Frame 4 (`12:00` = **Repeat Vehicle Entry: 2 times today**).
   - Click **▶ Run Full** → show **CRITICAL Midnight Loitering Alert** at `Main Gate, 00:02`.
3. Point out the **One-Sentence Summary**, **Property Zone Map**, and **Telemetry Chart**.
4. Search **`"Ford F150"`** in **Frame-by-Frame Index**, then ask **`"What objects were in the video?"`** in **Ask the Agent (Q&A)**.
5. Open **🧪 Live Frame Injector** → click **`📹 Analyze Normal CCTV Clip`** (0 false alarms) and **`🚨 Analyze Suspect Break-in Video`** (catches 2 suspects breaking garage glass!).
6. Briefly close with **Scalability** (Edge filter + Redis + Postgres/pgvector).
