import argparse
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.detection import PersonDetector
from src.face import FaceDetector

Box = Tuple[int, int, int, int]
Point = Tuple[int, int]
Color = Tuple[int, int, int]


@dataclass
class Track:
    track_id: int
    name: str
    bbox: Box
    face_box: Optional[Box]
    last_seen_frame: int
    color: Color
    detector_track_id: Optional[int] = None
    missed: int = 0
    person_saved: bool = False
    face_saved: bool = False
    trail: List[Point] = field(default_factory=list)


def _scan_cameras(max_idx: int = 5) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    seen = set()
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        for idx in range(max_idx + 1):
            cap = cv2.VideoCapture(idx, backend)
            ok = cap is not None and cap.isOpened()
            if ok and idx not in seen:
                out.append((idx, backend))
                seen.add(idx)
            if cap is not None:
                cap.release()
    return out


def _open_camera_opt(opt: Optional[Tuple[int, int]]) -> cv2.VideoCapture:
    if opt is not None:
        idx, backend = opt
        cap = cv2.VideoCapture(idx, backend)
        if cap is not None and cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap

    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        for idx in (0, 1, 2):
            cap = cv2.VideoCapture(idx, backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def _is_network_source(source: str) -> bool:
    s = source.strip().lower()
    return s.startswith(("rtsp://", "rtsps://", "http://", "https://", "rtmp://"))


def _is_youtube_source(source: str) -> bool:
    s = source.strip().lower()
    return "youtube.com/" in s or "youtu.be/" in s


def _source_label(source: str) -> str:
    s = source.strip()
    if not s:
        return "Auto Camera"
    if s.isdigit():
        return f"Camera {int(s)}"
    return s


def _truncate_text(text: str, max_len: int = 56) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _env_int(name: str, default: int, min_value: int, max_value: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except Exception:
        return default
    return max(min_value, min(max_value, value))


def _env_float(name: str, default: float, min_value: float, max_value: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except Exception:
        return default
    return max(min_value, min(max_value, value))


def _open_stream_capture(source: str) -> Optional[cv2.VideoCapture]:
    cap = cv2.VideoCapture(source)
    if cap is not None and cap.isOpened():
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap
    if cap is not None:
        cap.release()

    if hasattr(cv2, "CAP_FFMPEG"):
        cap_ff = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        if cap_ff is not None and cap_ff.isOpened():
            try:
                cap_ff.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            return cap_ff
        if cap_ff is not None:
            cap_ff.release()

    return None


def _read_latest_frame(cap: cv2.VideoCapture, drop_count: int) -> Tuple[bool, Optional[np.ndarray]]:
    if drop_count > 0:
        for _ in range(drop_count):
            if not cap.grab():
                break
    ok, frame = cap.read()
    if not ok or frame is None:
        return False, None
    return True, frame


def _resolve_youtube_stream(source: str) -> Tuple[str, str]:
    try:
        from yt_dlp import YoutubeDL  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "YouTube source requires 'yt-dlp'. Install with: python -m pip install yt-dlp",
        ) from exc

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "live_from_start": False,
        "proxy": "",
        "format": "best[protocol^=http][vcodec!=none]/best[vcodec!=none]/best",
    }

    try:
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(source, download=False)
    except Exception as exc:
        raise RuntimeError(
            "Failed to resolve YouTube stream URL. Check internet access and proxy settings.",
        ) from exc

    if isinstance(info, dict) and info.get("entries"):
        info = next((item for item in info["entries"] if item), None)

    if not isinstance(info, dict):
        raise RuntimeError("Could not extract YouTube stream metadata.")

    title = str(info.get("title") or "YouTube Live")
    formats = info.get("formats") or []
    max_height = _env_int("HMM_YT_MAX_HEIGHT", 720, 240, 2160)
    best_url_limited: Optional[str] = None
    best_score_limited = -1.0
    best_url_any: Optional[str] = None
    best_score_any = -1.0

    for fmt in formats:
        if not isinstance(fmt, dict):
            continue
        url = fmt.get("url")
        if not url:
            continue
        vcodec = str(fmt.get("vcodec") or "")
        if vcodec == "none":
            continue
        protocol = str(fmt.get("protocol") or "")
        if protocol and protocol not in ("https", "http", "m3u8", "m3u8_native", "http_dash_segments"):
            continue
        height = float(fmt.get("height") or 0.0)
        tbr = float(fmt.get("tbr") or 0.0)
        score = height * 10000.0 + tbr
        if score > best_score_any:
            best_score_any = score
            best_url_any = str(url)
        if height > 0 and height <= max_height and score > best_score_limited:
            best_score_limited = score
            best_url_limited = str(url)

    if best_url_limited:
        return best_url_limited, title
    if best_url_any:
        return best_url_any, title

    direct_url = info.get("url")
    if direct_url:
        return str(direct_url), title

    raise RuntimeError("No playable stream URL found for the YouTube source.")


def _reopen_stream_source(source: str) -> Tuple[Optional[cv2.VideoCapture], Optional[str]]:
    src = source.strip()
    if not src:
        return None, None

    stream_source = src
    display_name: Optional[str] = None
    if _is_youtube_source(src):
        try:
            stream_source, title = _resolve_youtube_stream(src)
            display_name = f"YouTube: {title}"
        except Exception:
            return None, None

    cap = _open_stream_capture(stream_source)
    if cap is None:
        return None, None
    return cap, display_name


def _open_input_source(source: str) -> Tuple[cv2.VideoCapture, str, bool, str]:
    src = source.strip()
    if src:
        if src.isdigit():
            idx = int(src)
            for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
                cap = cv2.VideoCapture(idx, backend)
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    return cap, f"Camera {idx}", False, src
                if cap is not None:
                    cap.release()

            cap = cv2.VideoCapture(idx)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap, f"Camera {idx}", False, src
            if cap is not None:
                cap.release()
            raise RuntimeError(f"Could not open camera index {idx}.")

        stream_source = src
        source_name = _source_label(src)
        if _is_youtube_source(src):
            stream_source, yt_title = _resolve_youtube_stream(src)
            source_name = f"YouTube: {yt_title}"

        stream_cap = _open_stream_capture(stream_source)
        if stream_cap is not None:
            return stream_cap, source_name, (_is_network_source(src) or _is_youtube_source(src)), src
        raise RuntimeError("Could not open stream/file source. Check URL/path.")

    cam_options = _scan_cameras(5)
    cap = _open_camera_opt(cam_options[0] if cam_options else None)
    if cap is None or not cap.isOpened():
        raise RuntimeError("Could not open any local camera.")
    return cap, "Auto Camera", False, ""


def _track_color(track_id: int) -> Color:
    palette: List[Color] = [
        (72, 225, 120),
        (255, 205, 78),
        (72, 165, 255),
        (110, 135, 255),
        (145, 232, 190),
        (240, 190, 110),
    ]
    return palette[(track_id - 1) % len(palette)]


def _scale_color(color: Color, factor: float) -> Color:
    f = max(0.0, min(1.0, factor))
    return (int(color[0] * f), int(color[1] * f), int(color[2] * f))


def _center(box: Box) -> Point:
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def _clamp_box(box: Box, w: int, h: int) -> Box:
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w - 1))
    y2 = max(0, min(int(y2), h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)


def _iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _overlap_area(a: Box, b: Box) -> int:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    return iw * ih


def _crop(frame: np.ndarray, box: Box) -> Optional[np.ndarray]:
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = _clamp_box(box, w, h)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2].copy()


def _save_crop(frame: np.ndarray, box: Box, dst_path: str) -> bool:
    crop = _crop(frame, box)
    if crop is None or crop.size == 0:
        return False
    try:
        return bool(cv2.imwrite(dst_path, crop))
    except Exception:
        return False


def _best_face_for_person(person_box: Box, faces: List[Box]) -> Optional[Box]:
    best_face = None
    best_area = 0
    for face_box in faces:
        area = _overlap_area(person_box, face_box)
        if area > best_area:
            best_area = area
            best_face = face_box
    return best_face


def _build_background(height: int, width: int) -> np.ndarray:
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    top = np.array([22, 28, 34], dtype=np.float32)
    bottom = np.array([54, 66, 78], dtype=np.float32)
    row = (1.0 - y) * top + y * bottom
    bg = np.repeat(row[:, None, :], width, axis=1)

    glow_1 = np.exp(-((x - 0.18) ** 2 + (y - 0.08) ** 2) / 0.03)
    glow_2 = np.exp(-((x - 0.82) ** 2 + (y - 0.18) ** 2) / 0.05)
    bg[:, :, 1] += glow_1 * 55.0
    bg[:, :, 2] += glow_1 * 40.0
    bg[:, :, 0] += glow_2 * 40.0
    bg[:, :, 1] += glow_2 * 16.0

    bg = np.clip(bg, 0, 255).astype(np.uint8)

    for yy in range(0, height, 56):
        cv2.line(bg, (0, yy), (width - 1, yy), (35, 44, 52), 1, cv2.LINE_AA)
    for xx in range(0, width, 96):
        cv2.line(bg, (xx, 0), (xx, height - 1), (30, 38, 46), 1, cv2.LINE_AA)

    return bg


def _draw_rounded_rect(
    img: np.ndarray,
    rect: Tuple[int, int, int, int],
    color: Color,
    radius: int = 12,
    thickness: int = -1,
) -> None:
    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return
    r = max(2, min(radius, w // 2, h // 2))

    if thickness < 0:
        cv2.rectangle(img, (x + r, y), (x + w - r, y + h), color, -1)
        cv2.rectangle(img, (x, y + r), (x + w, y + h - r), color, -1)
        cv2.circle(img, (x + r, y + r), r, color, -1)
        cv2.circle(img, (x + w - r, y + r), r, color, -1)
        cv2.circle(img, (x + r, y + h - r), r, color, -1)
        cv2.circle(img, (x + w - r, y + h - r), r, color, -1)
        return

    cv2.line(img, (x + r, y), (x + w - r, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + r, y + h), (x + w - r, y + h), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y + r), (x, y + h - r), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + w, y + r), (x + w, y + h - r), color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x + r, y + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x + w - r, y + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x + r, y + h - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (x + w - r, y + h - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def _draw_card(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    fill: Color,
    border: Color,
    radius: int = 14,
) -> None:
    x, y, w, h = rect
    _draw_rounded_rect(canvas, (x + 3, y + 4, w, h), (10, 14, 20), radius, -1)
    _draw_rounded_rect(canvas, rect, fill, radius, -1)
    _draw_rounded_rect(canvas, rect, border, radius, 1)


def _draw_corner_box(frame: np.ndarray, box: Box, color: Color, thickness: int = 2) -> None:
    x1, y1, x2, y2 = box
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = max(0, x2)
    y2 = max(0, y2)

    cv2.rectangle(frame, (x1, y1), (x2, y2), _scale_color(color, 0.45), 1)

    ln = max(12, min(26, (x2 - x1) // 4, (y2 - y1) // 4))
    cv2.line(frame, (x1, y1), (x1 + ln, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + ln), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2 - ln, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + ln), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1 + ln, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - ln), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2 - ln, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - ln), color, thickness, cv2.LINE_AA)


def _draw_dashed_box(frame: np.ndarray, box: Box, color: Color, thickness: int = 1, dash: int = 10) -> None:
    x1, y1, x2, y2 = box
    for x in range(x1, x2, dash * 2):
        cv2.line(frame, (x, y1), (min(x + dash, x2), y1), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x, y2), (min(x + dash, x2), y2), color, thickness, cv2.LINE_AA)
    for y in range(y1, y2, dash * 2):
        cv2.line(frame, (x1, y), (x1, min(y + dash, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x2, y), (x2, min(y + dash, y2)), color, thickness, cv2.LINE_AA)


def _draw_trail(frame: np.ndarray, trail: List[Point], color: Color) -> None:
    if len(trail) < 2:
        return
    total = len(trail) - 1
    for i in range(1, len(trail)):
        p0 = trail[i - 1]
        p1 = trail[i]
        factor = 0.25 + 0.75 * (i / max(1, total))
        seg_color = _scale_color(color, factor)
        cv2.line(frame, p0, p1, seg_color, 2, cv2.LINE_AA)


def _draw_metric_row(
    canvas: np.ndarray,
    x: int,
    y: int,
    label: str,
    value: str,
    value_color: Color,
) -> None:
    cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 190, 205), 1, cv2.LINE_AA)
    cv2.putText(canvas, value, (x + 210, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, value_color, 2, cv2.LINE_AA)


def _paste_preview(canvas: np.ndarray, preview: Optional[np.ndarray], rect: Tuple[int, int, int, int]) -> None:
    x, y, w, h = rect
    _draw_rounded_rect(canvas, rect, (30, 38, 46), 12, -1)
    _draw_rounded_rect(canvas, rect, (86, 116, 136), 12, 1)

    if preview is None or preview.size == 0:
        cv2.putText(
            canvas,
            "No active person in focus",
            (x + 14, y + h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (150, 170, 185),
            1,
            cv2.LINE_AA,
        )
        return

    ih, iw = preview.shape[:2]
    max_w = max(1, w - 12)
    max_h = max(1, h - 12)
    scale = min(max_w / max(1, iw), max_h / max(1, ih))
    nw = max(1, int(iw * scale))
    nh = max(1, int(ih * scale))
    resized = cv2.resize(preview, (nw, nh), interpolation=cv2.INTER_LINEAR)

    ox = x + (w - nw) // 2
    oy = y + (h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized


def run(source: str = "") -> None:
    cv2.setUseOptimized(True)

    source_value = source.strip() or os.environ.get("HMM_SOURCE", "").strip()
    cap, source_name, is_network_feed, reconnect_source = _open_input_source(source_value)

    person_conf = _env_float("HMM_PERSON_CONF", 0.28, 0.05, 0.95)
    person_img_size = _env_int("HMM_IMG_SIZE", 640, 320, 1280)
    detector = PersonDetector(confidence=person_conf, img_size=person_img_size)
    face_detector = FaceDetector()

    captures_dir = os.path.join(ROOT, "captures")
    os.makedirs(captures_dir, exist_ok=True)

    tracks: Dict[int, Track] = {}
    detector_to_local: Dict[int, int] = {}
    next_track_id = 1
    frame_idx = 0

    detect_every_n = _env_int("HMM_DETECT_EVERY", 3, 1, 10)
    face_every_n = _env_int("HMM_FACE_EVERY", 9, 1, 30)
    max_face_people = _env_int("HMM_MAX_FACE_PEOPLE", 3, 1, 12)
    max_missed = _env_int("HMM_MAX_MISSED", 12, 2, 80)
    iou_threshold = _env_float("HMM_IOU_MATCH", 0.30, 0.1, 0.95)
    stream_drop_frames = _env_int("HMM_STREAM_DROP", 2 if is_network_feed else 0, 0, 8)
    tracker_mode = os.environ.get("HMM_TRACKER", "bytetrack").strip().lower()
    use_bytetrack = tracker_mode != "iou"

    unique_people_seen = 0
    saved_person_total = 0
    saved_face_total = 0

    cached_detections: List[Tuple[int, Box, Optional[Box]]] = []

    bg_cache: Optional[np.ndarray] = None
    bg_shape = (0, 0)

    window_name = "Hotel Mood Monitoring - Vision Deck"
    last_canvas: Optional[np.ndarray] = None
    feed_status = "LIVE"
    next_reconnect_at = 0.0
    ui_fps = 0.0
    fps_counter = 0
    fps_t0 = time.perf_counter()

    def _apply_detection_to_track(track: Track, pbox: Box, fbox: Optional[Box], det_id: int) -> None:
        old_det = track.detector_track_id
        track.bbox = pbox
        if fbox is not None:
            track.face_box = fbox
        track.last_seen_frame = frame_idx
        track.missed = 0
        track.trail.append(_center(pbox))
        track.trail = track.trail[-28:]
        if det_id >= 0:
            if old_det is not None and old_det != det_id and detector_to_local.get(old_det) == track.track_id:
                detector_to_local.pop(old_det, None)
            detector_to_local[det_id] = track.track_id
            track.detector_track_id = det_id

    while True:
        ok, frame = _read_latest_frame(cap, stream_drop_frames if is_network_feed else 0)
        if not ok or frame is None:
            if is_network_feed:
                feed_status = "RECONNECTING"
                now = time.time()
                if now >= next_reconnect_at:
                    next_reconnect_at = now + 2.0
                    try:
                        cap.release()
                    except Exception:
                        pass
                    new_cap, new_source_name = _reopen_stream_source(reconnect_source)
                    if new_cap is not None:
                        cap = new_cap
                        if new_source_name:
                            source_name = new_source_name
                        feed_status = "LIVE"
                        continue

                if last_canvas is None:
                    last_canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

                reconnect_view = last_canvas.copy()
                overlay = reconnect_view.copy()
                cv2.rectangle(overlay, (120, 220), (1160, 500), (20, 26, 34), -1)
                cv2.addWeighted(overlay, 0.85, reconnect_view, 0.15, 0, reconnect_view)
                cv2.putText(
                    reconnect_view,
                    "Stream disconnected. Reconnecting...",
                    (170, 320),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (210, 232, 246),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    reconnect_view,
                    f"Source: {_truncate_text(source_name, 90)}",
                    (170, 372),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.64,
                    (160, 190, 210),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    reconnect_view,
                    "Press Q to quit",
                    (170, 420),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.64,
                    (160, 190, 210),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(window_name, reconnect_view)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
                continue

            break

        feed_status = "LIVE"
        fps_counter += 1
        t_now = time.perf_counter()
        elapsed = t_now - fps_t0
        if elapsed >= 1.0:
            ui_fps = fps_counter / max(elapsed, 1e-6)
            fps_counter = 0
            fps_t0 = t_now

        h, w = frame.shape[:2]

        if frame_idx % detect_every_n == 0:
            if use_bytetrack:
                persons_with_ids = detector.detect_tracks(frame)
            else:
                persons_with_ids = [(-1, pbox) for pbox in detector.detect(frame)]
            persons = [pbox for _, pbox in persons_with_ids]
            faces: List[Box] = []
            should_run_face = (frame_idx % face_every_n == 0)
            if should_run_face and persons:
                face_persons = persons
                if len(face_persons) > max_face_people:
                    face_persons = sorted(
                        face_persons,
                        key=lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1]),
                        reverse=True,
                    )[:max_face_people]
                faces = face_detector.detect(frame, face_persons)
            cached_detections = [(det_id, pbox, _best_face_for_person(pbox, faces)) for det_id, pbox in persons_with_ids]

            matched_track_ids = set()
            matched_det_ids = set()

            # 1) Primary association: detector-provided persistent IDs (ByteTrack)
            for det_idx, (det_id, pbox, fbox) in enumerate(cached_detections):
                if det_id < 0:
                    continue
                local_id = detector_to_local.get(det_id)
                if local_id is None:
                    continue
                track = tracks.get(local_id)
                if track is None:
                    detector_to_local.pop(det_id, None)
                    continue
                _apply_detection_to_track(track, pbox, fbox, det_id)
                matched_det_ids.add(det_idx)
                matched_track_ids.add(local_id)

            # 2) Fallback association for unmatched detections (IoU)
            candidates = []
            for det_idx, (_, pbox, _) in enumerate(cached_detections):
                if det_idx in matched_det_ids:
                    continue
                for track_id, track in tracks.items():
                    if track_id in matched_track_ids:
                        continue
                    score = _iou(pbox, track.bbox)
                    if score >= iou_threshold:
                        candidates.append((score, det_idx, track_id))

            candidates.sort(reverse=True, key=lambda x: x[0])
            for _, det_idx, track_id in candidates:
                if det_idx in matched_det_ids or track_id in matched_track_ids:
                    continue
                det_id, pbox, fbox = cached_detections[det_idx]
                track = tracks[track_id]
                _apply_detection_to_track(track, pbox, fbox, det_id)
                matched_det_ids.add(det_idx)
                matched_track_ids.add(track_id)

            # 3) Create tracks for brand-new detections
            for det_idx, (det_id, pbox, fbox) in enumerate(cached_detections):
                if det_idx in matched_det_ids:
                    continue
                track_id = next_track_id
                next_track_id += 1
                name = f"Person_{track_id:03d}"
                center = _center(pbox)
                tracks[track_id] = Track(
                    track_id=track_id,
                    name=name,
                    bbox=pbox,
                    face_box=fbox,
                    last_seen_frame=frame_idx,
                    color=_track_color(track_id),
                    detector_track_id=(det_id if det_id >= 0 else None),
                    trail=[center],
                )
                if det_id >= 0:
                    detector_to_local[det_id] = track_id
                unique_people_seen += 1
                matched_track_ids.add(track_id)

            for track_id, track in list(tracks.items()):
                if track_id not in matched_track_ids:
                    track.missed += 1
                if track.missed > max_missed:
                    if track.detector_track_id is not None and detector_to_local.get(track.detector_track_id) == track_id:
                        detector_to_local.pop(track.detector_track_id, None)
                    del tracks[track_id]

            for det_id, local_id in list(detector_to_local.items()):
                if local_id not in tracks:
                    detector_to_local.pop(det_id, None)

            for track in tracks.values():
                if track.last_seen_frame != frame_idx:
                    continue
                if not track.person_saved:
                    person_path = os.path.join(captures_dir, f"{track.name}_person.jpg")
                    if _save_crop(frame, track.bbox, person_path):
                        track.person_saved = True
                        saved_person_total += 1
                if track.face_box is not None and not track.face_saved:
                    face_path = os.path.join(captures_dir, f"{track.name}_face.jpg")
                    if _save_crop(frame, track.face_box, face_path):
                        track.face_saved = True
                        saved_face_total += 1

        active_live = [t for t in tracks.values() if t.missed == 0]
        active_live.sort(key=lambda t: t.track_id)

        display = frame.copy()

        scan_y = int((frame_idx * 5) % max(1, h))
        cv2.line(display, (0, scan_y), (w - 1, scan_y), (92, 188, 255), 1, cv2.LINE_AA)

        for track in sorted(tracks.values(), key=lambda t: t.track_id):
            fade = max(0.30, 1.0 - (track.missed / max(1, max_missed)))
            color = _scale_color(track.color, fade)
            _draw_trail(display, track.trail, color)
            _draw_corner_box(display, track.bbox, color, thickness=2 if track.missed == 0 else 1)

            if track.face_box is not None and track.missed == 0:
                _draw_dashed_box(display, track.face_box, (255, 220, 96), thickness=1, dash=8)

            x1, y1, _, _ = track.bbox
            label = track.name if track.missed == 0 else f"{track.name} HOLD"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            lx = max(0, x1)
            ly = max(th + 8, y1 - 10)
            cv2.rectangle(display, (lx, ly - th - 8), (lx + tw + 12, ly), _scale_color(track.color, 0.95), -1)
            cv2.putText(
                display,
                label,
                (lx + 6, ly - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (14, 20, 26),
                2,
                cv2.LINE_AA,
            )

        pad = 18
        header_h = 74
        gap = 14

        video_x = pad
        video_y = pad + header_h + gap
        panel_x = video_x + w + gap
        panel_w = max(360, int(w * 0.56))

        canvas_w = panel_x + panel_w + pad
        canvas_h = video_y + h + pad

        if bg_cache is None or bg_shape != (canvas_h, canvas_w):
            bg_cache = _build_background(canvas_h, canvas_w)
            bg_shape = (canvas_h, canvas_w)

        canvas = bg_cache.copy()

        pulse = 0.5 + 0.5 * math.sin(frame_idx * 0.12)

        header_rect = (pad, pad, canvas_w - (2 * pad), header_h)
        _draw_card(canvas, header_rect, (30, 42, 54), (92, 130, 156), radius=16)

        beacon = (40, int(170 + 55 * pulse), 255)
        cv2.circle(canvas, (header_rect[0] + 22, header_rect[1] + header_h // 2), 7, beacon, -1)
        cv2.putText(
            canvas,
            "VISION DECK",
            (header_rect[0] + 40, header_rect[1] + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (220, 236, 246),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Real-time Person and Face Tracking",
            (header_rect[0] + 42, header_rect[1] + 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (168, 196, 214),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"SOURCE  {_truncate_text(source_name, 64)}",
            (header_rect[0] + 330, header_rect[1] + 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (155, 190, 214),
            1,
            cv2.LINE_AA,
        )

        clock_text = time.strftime("%H:%M:%S")
        cv2.putText(
            canvas,
            f"LIVE {clock_text}",
            (header_rect[0] + header_rect[2] - 160, header_rect[1] + 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (170, 228, 255),
            2,
            cv2.LINE_AA,
        )
        status_color = (90, 220, 170) if feed_status == "LIVE" else (90, 190, 255)
        cv2.circle(canvas, (header_rect[0] + header_rect[2] - 26, header_rect[1] + 24), 6, status_color, -1)

        video_card = (video_x - 6, video_y - 6, w + 12, h + 12)
        _draw_card(canvas, video_card, (28, 36, 46), (84, 122, 145), radius=14)
        canvas[video_y : video_y + h, video_x : video_x + w] = display

        panel_rect = (panel_x, video_y, panel_w, h)
        _draw_card(canvas, panel_rect, (28, 36, 46), (84, 122, 145), radius=14)

        inner_x = panel_x + 14
        inner_w = panel_w - 28
        stats_h = 210
        focus_h = 208

        stats_rect = (inner_x, video_y + 14, inner_w, stats_h)
        focus_rect = (inner_x, stats_rect[1] + stats_h + 14, inner_w, focus_h)
        list_y = focus_rect[1] + focus_h + 14
        list_h = max(100, (video_y + h) - 14 - list_y)
        list_rect = (inner_x, list_y, inner_w, list_h)

        _draw_card(canvas, stats_rect, (34, 46, 58), (94, 134, 162), radius=12)
        _draw_card(canvas, focus_rect, (34, 46, 58), (94, 134, 162), radius=12)
        _draw_card(canvas, list_rect, (34, 46, 58), (94, 134, 162), radius=12)

        cv2.putText(canvas, "Session Metrics", (stats_rect[0] + 12, stats_rect[1] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (219, 236, 246), 2, cv2.LINE_AA)
        _draw_metric_row(canvas, stats_rect[0] + 12, stats_rect[1] + 56, "Active Tracks", str(len(active_live)), (90, 230, 170))
        _draw_metric_row(canvas, stats_rect[0] + 12, stats_rect[1] + 80, "Unique Seen", str(unique_people_seen), (112, 206, 255))
        _draw_metric_row(canvas, stats_rect[0] + 12, stats_rect[1] + 104, "Saved Person Shots", str(saved_person_total), (255, 218, 108))
        _draw_metric_row(canvas, stats_rect[0] + 12, stats_rect[1] + 128, "Saved Face Shots", str(saved_face_total), (255, 182, 122))
        _draw_metric_row(canvas, stats_rect[0] + 12, stats_rect[1] + 152, "UI FPS", f"{ui_fps:.1f}", (132, 214, 255))
        track_mode_text = "ByteTrack" if use_bytetrack else "IoU"
        _draw_metric_row(
            canvas,
            stats_rect[0] + 12,
            stats_rect[1] + 176,
            "Detect/Face",
            f"{detect_every_n}f/{face_every_n}f ({track_mode_text})",
            (176, 214, 238),
        )
        _draw_metric_row(canvas, stats_rect[0] + 12, stats_rect[1] + 200, "Feed Status", feed_status, status_color)

        cv2.putText(canvas, "Focus Track", (focus_rect[0] + 12, focus_rect[1] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (219, 236, 246), 2, cv2.LINE_AA)

        focus_track: Optional[Track] = None
        if active_live:
            focus_track = max(active_live, key=lambda t: (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]))

        preview_rect = (focus_rect[0] + 12, focus_rect[1] + 40, focus_rect[2] - 24, 128)
        preview_img = _crop(frame, focus_track.bbox) if focus_track is not None else None
        _paste_preview(canvas, preview_img, preview_rect)

        if focus_track is not None:
            face_state = "Face Locked" if focus_track.face_box is not None else "No Face"
            cv2.putText(
                canvas,
                f"ID: {focus_track.name}",
                (focus_rect[0] + 12, focus_rect[1] + 188),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                _scale_color(focus_track.color, 0.98),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                face_state,
                (focus_rect[0] + 12, focus_rect[1] + 208),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (168, 196, 214),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                canvas,
                "Waiting for people in frame",
                (focus_rect[0] + 12, focus_rect[1] + 192),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (168, 196, 214),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(canvas, "Active Roster", (list_rect[0] + 12, list_rect[1] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (219, 236, 246), 2, cv2.LINE_AA)

        row_y = list_rect[1] + 52
        max_rows = max(1, (list_rect[3] - 56) // 30)
        if active_live:
            for i, track in enumerate(active_live[:max_rows]):
                y0 = row_y + i * 30
                row_col = (39, 52, 66) if i % 2 == 0 else (35, 47, 60)
                cv2.rectangle(canvas, (list_rect[0] + 10, y0 - 17), (list_rect[0] + list_rect[2] - 10, y0 + 8), row_col, -1)
                cv2.circle(canvas, (list_rect[0] + 24, y0 - 4), 5, track.color, -1)
                cv2.putText(
                    canvas,
                    track.name,
                    (list_rect[0] + 38, y0),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (222, 235, 246),
                    1,
                    cv2.LINE_AA,
                )
                state = "Face" if track.face_box is not None else "Person"
                cv2.putText(
                    canvas,
                    state,
                    (list_rect[0] + list_rect[2] - 78, y0),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (156, 188, 208),
                    1,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(
                canvas,
                "No active tracks",
                (list_rect[0] + 14, row_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (160, 186, 204),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            canvas,
            f"Snapshots saved in: {captures_dir}",
            (video_x, canvas_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (156, 184, 206),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Press Q to quit",
            (panel_x + panel_w - 150, canvas_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (192, 222, 240),
            1,
            cv2.LINE_AA,
        )

        last_canvas = canvas
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Person and face detection on local camera or live CCTV stream.",
    )
    parser.add_argument(
        "--source",
        default=os.environ.get("HMM_SOURCE", ""),
        help="Video source: camera index (0), RTSP/HTTP URL, or local file path.",
    )
    parser.add_argument(
        "--track",
        default=os.environ.get("HMM_TRACKER", "bytetrack"),
        help="Tracking mode: 'bytetrack' (default) or 'iou'.",
    )
    args, _ = parser.parse_known_args()
    try:
        track_mode = str(args.track).strip().lower()
        if track_mode == "iou":
            os.environ["HMM_TRACKER"] = "iou"
        else:
            os.environ["HMM_TRACKER"] = "bytetrack"
        run(source=str(args.source))
    except RuntimeError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
