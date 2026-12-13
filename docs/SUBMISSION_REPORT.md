# Drone Security Analyst Agent (Sentinel-24) — Assignment Report

**Role:** Agentic AI Engineer — FlytBase Hiring Assignment  
**Live Prototype:** `<PASTE YOUR STREAMLIT CLOUD URL HERE>`  
**Video Walkthrough:** `<PASTE YOUR 5–8 MIN VIDEO LINK HERE>`

---

## 1. Feature Spec

### Value to a Property Owner
A docked security drone produces continuous video frames and flight telemetry, which is impractical for a property owner to watch manually. **Sentinel-24** acts as an autonomous 24/7 Drone Security Analyst that:
- Converts raw telemetry and video frames into clear, timestamped **activity logs** (e.g., `"Blue Ford F150 spotted at Garage, 12:00."`).
- Maintains context across frames to raise immediate **security and safety alerts** when anomalies occur (e.g., `"Person loitering at Main Gate, 00:02."`).
- Indexes every frame in a **searchable database** so the owner can query past events by time or object (`"show all truck events"`) and ask natural-language follow-up questions.

### Key Requirements
1. **Telemetry-Visual Fusion:** Ingest and correlate drone telemetry (timestamp, zone, altitude, battery, dock status) with video frames in real time.
2. **Whole-Video & Cross-Frame Context:** Track object *frequency* (repeat vehicle entries) and *duration* (consecutive-frame loitering), rather than analyzing each frame in isolation.
3. **Rule-Based & AI Alerting + Frame Indexing:** Raise severity-ranked alerts with actionable recommendations, store every frame in a queryable index, and generate a one-sentence patrol summary with follow-up Q&A.

---

## 2. Approach and Design

### Architecture Overview (`Fuse → Remember → Reason → Act`)
Most naive prototypes send each frame to an LLM one by one (`Frame → Prompt → Alert`), which fails to spot repeat visits, misses multi-frame loitering, and wastes API quota. **Sentinel-24** uses a **Dual-Memory Hybrid Agent**:

```mermaid
flowchart TD
    subgraph IN["1. Data Pipeline (Ingestion & Fusion)"]
        SC["Simulated Patrols (JSON Telemetry + Text Frames)"]
        INJ["Dynamic Input & Real CCTV Video (.mp4 / .jpg)"]
        CV["OpenCV Keyframe Sampler"]
        INJ -->|"If Video"| CV
        SC --> FUSE["Telemetry-Visual Fusion Packet"]
        CV --> FUSE
        INJ -->|"Text or Image"| FUSE
    end

    subgraph MEM["2. Dual-Memory Context"]
        WM["Working Memory (5-Frame Sliding Window)"]
        EM["Episodic Memory (SQLite Entity History)"]
        FUSE --> WM
        FUSE --> EM
        WM -->|"Detects Duration (Loitering)"| GATE["Hybrid Decision Gate"]
        EM -->|"Detects Frequency (Repeat Visits)"| GATE
    end

    subgraph BRAIN["3. Reasoning & Alerting"]
        AI["Gemini 3.5 Flash (Vision, Summary, Q&A)"]
        RULES["Deterministic Safety Rules & Fallback"]
        GATE --> AI
        GATE --> RULES
    end

    subgraph STORE["4. Storage & Dashboard"]
        DB["SQLite + FTS5 Frame Index"]
        UI["Streamlit Ops Dashboard (Map, Alerts, Logs, Search, Q&A)"]
        AI --> DB
        RULES --> DB
        DB --> UI
    end
```

### Key Design Decisions
- **Dual Memory:** *Working Memory* (sliding window of the last 5 frames) detects consecutive-frame presence in a zone (loitering). *Episodic Memory* (SQLite `entity_sightings` with episode grouping) detects repeat visits across the day—treating consecutive frames `1 → 2` as 1 visit, and a later return after a gap as a 2nd visit.
- **Hybrid Decision Gate:** Gemini 3.5 Flash handles semantic perception (text and real images/video), summaries, and Q&A, while deterministic rules guarantee zero-latency alerting for critical thresholds (`PERIMETER_BREACH`, `MIDNIGHT_LOITERING`, `HAZARD_DETECTED`, `LOW_BATTERY_RTH`) and serve as a 100% reliable fallback if API limits are reached.

---

## 3. Assumptions
- **Dataset:** Simulated patrols use structured JSON pairing drone telemetry (`frame_id`, `timestamp`, `zone`, `altitude_m`, `battery_pct`, `dock_status`) with frame descriptions, supplemented by real `.mp4` CCTV clips sampled via OpenCV.
- **Night Sensitivity Window:** Hours between `22:00` and `05:59` are treated as high-sensitivity after-hours for pedestrian and vehicle rules.
- **Model & Quota:** Designed for Google AI Studio's free tier (`gemini-3.5-flash` with automatic cascade to `gemini-3.5-flash-lite` and `gemini-2.5-flash-lite`, plus deterministic fallback).
- **Single-Site Prototype Scope:** Property layout models 6 fixed zones (`Dock`, `Main Gate`, `Garage`, `Loading Bay`, `Warehouse`, `North Perimeter`) for one docked drone.

---

## 4. Tool Choices

| Component | Choice | Why This Over Alternatives |
| :--- | :--- | :--- |
| **VLM / LLM** | **Gemini 3.5 Flash** (`google-genai`) | Unlike CLIP/BLIP alone (which require GPU hosting and only caption/match), Gemini analyzes *both* text and real CCTV images/video, enforces Pydantic `response_schema` JSON outputs, and powers Q&A on a free tier. |
| **Agent Design** | **Custom Python State Loop** | Avoids LangChain/LangGraph dependency bloat for a focused 4-stage pipeline, giving full control over dual-memory state, multi-model fallback, and deterministic guardrails. |
| **Database & Index** | **SQLite + FTS5** | Combines exact SQL `WHERE` filtering (time range, zone) with fast full-text keyword search (`"Ford F150"`) in ~0MB overhead, avoiding ChromaDB's heavy RAM/embedding costs on free cloud hosting. |
| **UI & Deployment** | **Streamlit + Streamlit Cloud** | Single-language Python stack with Plotly zone maps & telemetry charts, and no 50-second cold-start sleep delays compared to Render free tier. |

---

## 5. Testing

### Automated Test Suite (`tests/test_agent.py` — 8/8 Passing)
1. **Truck Logged Correctly:** Verifies `"Blue Ford F150 spotted at Garage, 12:00."`
2. **Repeat Vehicle Entry:** Verifies consecutive frames (`08:15 → 08:16`) count as 1 visit and re-entry at `12:00` raises `"entered 2 times today"`.
3. **Midnight Loitering Alert:** Verifies `CRITICAL MIDNIGHT_LOITERING` fires at `00:02 @ Main Gate` across consecutive frames.
4. **Daytime Precision:** Verifies a person walking during daytime (`14:30 @ Garage`) raises `0` critical alerts.
5. **Emergency Scenario:** Verifies `PERIMETER_BREACH`, `HAZARD_DETECTED` (smoke/sparks), and `LOW_BATTERY_RTH` (`17%` battery) fire accurately.
6. **Frame-by-Frame Index Queries:** Verifies SQLite + FTS5 queries by object (`"Ford F150"`), zone (`"Garage"`), and time (`"00:00–00:10"`).
7. **Summary & Follow-up Q&A:** Verifies one-sentence summary and grounded Q&A responses.
8. **Video Keyframe Extraction:** Verifies OpenCV `.mp4` sampling and 24-hour timestamp rollover.

### Dynamic Inputs & Real-World Debugging
- **Quota Fallback Discovery:** During live `.mp4` testing, `gemini-3.5-flash` hit its 20 req/day free-tier cap (`429 RESOURCE_EXHAUSTED`). Adding multi-model fallback (`gemini-3.5-flash-lite`, `gemini-2.5-flash-lite`) restored live vision analysis automatically.
- **False-Positive Calibration:** Testing a normal daytime street clip initially raised alerts when the Live Injector defaulted to `01:30` and `19%` battery—confirming telemetry-visual fusion was active, and leading us to set safe defaults (`12:00`, `85%`) for normal uploads.

---

## 6. Results

### Sample Outputs (Matching Assignment Format)
- **Logs:**
  - `"Blue Ford F150 spotted at Main Gate, 08:15."`
  - `"Blue Ford F150 spotted at Garage, 12:00."`
- **Alerts & Recommendations:**
  - `[WARNING] Repeat Vehicle Entry`: *"Blue Ford F150 entered 2 times today (latest at Garage, 12:00)."* → **Action:** Cross-check vehicle against authorized visitor log.
  - `[CRITICAL] Midnight Loitering Alert`: *"Person loitering at Main Gate, 00:02 (2 consecutive frames)."* → **Action:** Hold hover at 10m, activate spotlight/siren, and notify owner.
  - `[CRITICAL] Safety Hazard (30s Break-in Video)`: *"Two individuals in hooded sweatshirts are actively breaking into the garage window with a tool."* → **Alerts:** `MIDNIGHT_LOITERING` + `HAZARD_DETECTED` (`00:03 @ Garage`).
- **Indexed Frames Query (`"Ford F150"`):** Returns Frames `#1` (`08:15`), `#2` (`08:16`), and `#4` (`12:00`) with full telemetry and agent reasoning traces.
- **One-Sentence AI Summary:** *"Across 10 frames covering Dock, Garage, Loading Bay, Main Gate, North Perimeter, the drone observed Blue Ford F150, White Delivery Van, Person and raised 2 critical and 2 warning alert(s)."*

---

## 7. AI Tool Usage
- **Architecture & Planning:** I defined the `Fuse → Remember → Act` dual-memory architecture and safety rules before generating code.
- **Code Generation & Iteration:** Used AI to scaffold Pydantic schemas (`src/models.py`), SQLite FTS5 indexing (`src/storage.py`), and the Streamlit dashboard (`app.py`), then manually verified and refined the episode-grouping logic in `src/memory.py` and multi-model fallback in `src/gemini_client.py`.
- **Verification:** Used AI to generate the initial `pytest` cases, then expanded them with daytime false-positive checks and live `.mp4` CCTV tests.

---

## 8. New Tools Learned
- **SQLite FTS5:** Frame-by-frame database indexing was new to me. I learned how FTS5 virtual tables pair with SQL `WHERE` filters for fast object + time-range search without heavy vector DB infrastructure.
- **Gemini Structured Outputs (`response_schema`) & Multimodal Vision:** Learned how to enforce typed Pydantic JSON responses from `google-genai` and build multi-model fallback for free-tier reliability.
- **OpenCV (`opencv-python-headless`) & H.264:** Learned how to sample keyframes from `.mp4` clips and re-encode videos to `libx264` for browser playback.

---

## 9. Scalability & Next Steps
To scale from **1 docked drone** to **100+ drones across enterprise sites**:
1. **Streaming Ingestion:** Replace JSON/file uploads with **MQTT / Kafka** ingesting live RTSP keyframes and MAVLink telemetry.
2. **Edge Keyframe Filtering:** Run lightweight motion/YOLO filtering on the drone dock edge computer so only novel/changed frames reach cloud VLMs—reducing API/GPU cost by **70–80%**.
3. **Distributed Memory & Search:** Swap in-memory Working Memory for **Redis** (keyed by `drone_id`) and SQLite for **PostgreSQL + pgvector** for multi-site semantic and temporal search.
4. **Next Steps With More Time:** Add license-plate OCR / vehicle re-identification embeddings, automated unit-test CI, and direct webhook alerts (Slack/SMS/WhatsApp) for `CRITICAL` incidents.
