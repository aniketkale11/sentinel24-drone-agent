"""Video keyframe extraction utilities using OpenCV for multimodal drone clip analysis."""

from __future__ import annotations

import re
from pathlib import Path

import cv2


def extract_video_keyframes(
    video_path: str | Path,
    out_dir: str | Path,
    max_frames: int = 4,
    prefix: str = "clip",
) -> list[tuple[int, str]]:
    """Sample up to `max_frames` evenly spaced keyframes from a video file as JPEGs."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 1.0
        if total_frames <= 0:
            return []

        count = max(1, min(max_frames, total_frames))
        if count == 1:
            indices = [0]
        else:
            step = (total_frames - 1) / (count - 1)
            indices = sorted({int(round(i * step)) for i in range(count)})

        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        extracted: list[tuple[int, str]] = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            # Resize large frames to max 640px wide for fast VLM upload & inference
            fh, fw = frame.shape[:2]
            if fw > 640:
                new_h = max(1, int(fh * (640 / fw)))
                frame = cv2.resize(frame, (640, new_h), interpolation=cv2.INTER_AREA)
            offset_sec = int(idx / max(fps, 0.1))
            out_path = dest / f"{prefix}_frame_{idx}.jpg"
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            extracted.append((offset_sec, str(out_path)))

        return extracted
    finally:
        cap.release()


def advance_timestamp(base_hhmm: str, minutes_to_add: int) -> str:
    """Increment an 'HH:MM' timestamp by `minutes_to_add` minutes (wrapping 24h)."""
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", base_hhmm)
    if not m:
        return base_hhmm
    hours = int(m.group(1)) % 24
    mins = int(m.group(2)) % 60
    total_mins = (hours * 60 + mins + minutes_to_add) % (24 * 60)
    return f"{total_mins // 60:02d}:{total_mins % 60:02d}"
