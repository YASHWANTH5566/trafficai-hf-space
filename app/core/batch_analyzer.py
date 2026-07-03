"""
Batch analyzer — signal-driven frame sampling architecture.

Instead of processing every frame (which caused 3+ hour runtimes on free CPU),
this processes ONE frame per signal decision point:

  Algorithm per cycle:
  1. Sample one frame from each lane at its current playback position
  2. Run YOLO detect (NOT track) on those 4 frames — fast, ~0.1s each on CPU
  3. Compute priority scores from vehicle counts
  4. Assign green to highest priority, red to rest
  5. Advance the green lane's video by green_duration seconds
  6. Freeze (do not advance) the red lane videos
  7. Goto 1

This means: 44s of video footage → ~10-20 YOLO calls total (not ~1300).
Expected runtime on free CPU: 30 seconds to 3 minutes, not hours.

The annotated output video is assembled by:
- For green frames: annotating the actual sampled/advanced frames with boxes + GREEN HUD
- For red frames: repeating the last known frame with RED HUD (frozen)
- Final output: re-encoded with ffmpeg to H.264 so browsers can play it inline
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from app.core.config import settings
from app.core.job_models import (
    Job, JobStatus, LaneSummary, JobResults, SignalChangeEvent, LaneProgress
)
from app.core.logging_config import get_logger
from app.core.models import SignalColor
from app.decision.priority import compute_green_duration_s, compute_priority
from app.core.models import LaneState

logger = get_logger(__name__)

EMERGENCY_CLASSES = {"ambulance", "fire_truck", "police_vehicle"}
SIGNAL_BGR = {
    SignalColor.GREEN:  (30, 210, 60),
    SignalColor.RED:    (30, 30, 220),
    SignalColor.YELLOW: (30, 200, 220),
}

INFERENCE_W = 640
INFERENCE_H = 384   # 640x384 keeps ~16:9 aspect, fast on CPU


# ─────────────────────────────────────────────
#  Per-lane video state
# ─────────────────────────────────────────────

class LaneVideo:
    """Holds a VideoCapture and tracks playback position for one lane."""

    def __init__(self, lane: str, path: str) -> None:
        self.lane   = lane
        self.path   = path
        self.cap    = cv2.VideoCapture(path)
        self.fps    = max(1.0, self.cap.get(cv2.CAP_PROP_FPS))
        self.total_frames = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.orig_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or 640
        self.orig_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
        self.duration_s = self.total_frames / self.fps
        self.pos_frame  = 0          # current read position
        self.exhausted  = False
        self.last_frame: np.ndarray | None = None   # last decoded frame (for freeze)

    def current_frame(self) -> np.ndarray | None:
        """Seek to pos_frame and read it WITHOUT advancing."""
        if self.exhausted:
            return self.last_frame
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.pos_frame)
        ok, frame = self.cap.read()
        if not ok:
            self.exhausted = True
            return self.last_frame
        self.last_frame = frame
        return frame

    def advance_by_seconds(self, secs: float) -> None:
        """Move playback position forward by `secs` seconds."""
        frames = int(secs * self.fps)
        self.pos_frame = min(self.pos_frame + max(1, frames), self.total_frames - 1)
        if self.pos_frame >= self.total_frames - 1:
            self.exhausted = True

    def progress_pct(self) -> float:
        return min(100.0, self.pos_frame / self.total_frames * 100)

    def elapsed_s(self) -> float:
        return self.pos_frame / self.fps

    def release(self) -> None:
        self.cap.release()


# ─────────────────────────────────────────────
#  Counting line helpers
# ─────────────────────────────────────────────

def _counting_line(w: int, h: int):
    """
    Auto-detect orientation from aspect ratio.
    Wide frame (landscape) → horizontal line at 60% height (vehicles come from top).
    Tall frame (portrait)  → vertical line at 60% width (vehicles come from left).
    Returns ((x1,y1),(x2,y2)) in original frame coordinates.
    """
    if w >= h:                            # landscape → horizontal line
        y = int(h * settings.counting_line_position)
        return (0, y), (w, y)
    else:                                 # portrait → vertical line
        x = int(w * settings.counting_line_position)
        return (x, 0), (x, h)


# ─────────────────────────────────────────────
#  YOLO detect (single frame, no tracking)
# ─────────────────────────────────────────────

def _detect(model, frame: np.ndarray) -> tuple[list[dict], int]:
    """
    Run YOLO detect (not track) on one frame resized to INFERENCE_W×INFERENCE_H.
    Returns (list of {cls_name, x1,y1,x2,y2, conf}, vehicle_count).
    Uses predict() not track() — no ByteTrack state, much faster for single frames.
    """
    inf = cv2.resize(frame, (INFERENCE_W, INFERENCE_H))
    results = model.predict(
        inf,
        conf=settings.confidence_threshold,
        iou=settings.iou_threshold,
        verbose=False,
        device=settings.device,
    )

    h_orig, w_orig = frame.shape[:2]
    sx = w_orig / INFERENCE_W
    sy = h_orig / INFERENCE_H

    detections = []
    vehicle_cls = set(settings.vehicle_classes)

    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            cls_name = r.names.get(int(box.cls[0].item()), "").strip().lower()
            if cls_name not in vehicle_cls:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            detections.append({
                "cls_name": cls_name,
                "conf": float(box.conf[0].item()),
                "x1": x1 * sx, "y1": y1 * sy,
                "x2": x2 * sx, "y2": y2 * sy,
            })

    return detections, len(detections)


# ─────────────────────────────────────────────
#  Frame annotation
# ─────────────────────────────────────────────

def _annotate(frame: np.ndarray, dets: list[dict], signal: SignalColor,
              lane: str, elapsed_s: float, duration_s: float, count: int) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    # Counting line
    p1, p2 = _counting_line(w, h)
    cv2.line(out, p1, p2, (0, 220, 220), 2)

    # Bounding boxes
    for d in dets:
        color = (0, 0, 255) if d["cls_name"] in EMERGENCY_CLASSES else (50, 200, 50)
        cv2.rectangle(out, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])), color, 2)
        cv2.putText(out, d["cls_name"], (int(d["x1"]), max(0, int(d["y1"]) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    # HUD bar
    cv2.rectangle(out, (0, 0), (w, 38), (12, 12, 16), -1)
    sig_color = SIGNAL_BGR[signal]
    cv2.circle(out, (18, 19), 12, sig_color, -1)
    hud = (f"{lane.upper()}  |  {signal.value.upper()}  |  "
           f"Vehicles: {count}  |  {elapsed_s:.1f}s / {duration_s:.1f}s")
    cv2.putText(out, hud, (36, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

    return out


def _freeze_frame(frame: np.ndarray, signal: SignalColor,
                  lane: str, elapsed_s: float, duration_s: float) -> np.ndarray:
    """Annotate a frozen (red/paused) frame."""
    return _annotate(frame, [], signal, lane, elapsed_s, duration_s, 0)


# ─────────────────────────────────────────────
#  Re-encode with ffmpeg → browser-compatible H.264
# ─────────────────────────────────────────────

def _reencode_h264(src: str, dst: str) -> bool:
    """
    Re-encode OpenCV's mp4v output to H.264 using ffmpeg.
    Browsers (Chrome/Safari/Firefox) require H.264 in MP4 for inline playback.
    OpenCV writes MPEG-4 Part 2 (mp4v) which most browsers refuse to play.
    """
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", src,
             "-vcodec", "libx264", "-crf", "26", "-preset", "ultrafast",
             "-pix_fmt", "yuv420p",   # required for broad browser compat
             dst],
            capture_output=True, timeout=300,
        )
        if result.returncode == 0:
            Path(src).unlink(missing_ok=True)   # remove raw file
            return True
        logger.warning("ffmpeg re-encode failed: %s", result.stderr.decode()[-500:])
        return False
    except Exception as e:
        logger.warning("ffmpeg not available or failed: %s", e)
        return False


# ─────────────────────────────────────────────
#  Main BatchAnalyzer
# ─────────────────────────────────────────────

class BatchAnalyzer:
    """
    Signal-driven batch analyzer.

    Per cycle:
      1. Sample one frame from each lane at current position
      2. Detect vehicles in each frame
      3. Compute priority scores
      4. Assign GREEN to highest priority
      5. Advance green lane video by green_duration_s
      6. Freeze red lane videos (do not advance)
      7. Accumulate annotated frames for output video
      8. Repeat until all lanes exhausted
    """

    def __init__(self, job: Job, video_paths: dict[str, str], output_dir: str) -> None:
        self.job         = job
        self.video_paths = video_paths
        self.output_dir  = output_dir

    def run(self) -> None:
        wall_start = time.time()
        self.job.status     = JobStatus.PROCESSING
        self.job.started_at = time.time()
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        from ultralytics import YOLO
        logger.info("Job %s: loading YOLO model once", self.job.job_id[:8])
        model = YOLO(settings.model_weights)

        lanes = list(self.video_paths.keys())
        videos: dict[str, LaneVideo] = {}
        for lane in lanes:
            videos[lane] = LaneVideo(lane, self.video_paths[lane])
            self.job.lane_progress[lane] = LaneProgress(lane=lane, status=JobStatus.PROCESSING,
                                                         total_frames=videos[lane].total_frames)
            logger.info("Lane %s: %.1fs @ %.0ffps %dx%d",
                        lane, videos[lane].duration_s, videos[lane].fps,
                        videos[lane].orig_w, videos[lane].orig_h)

        # Output video writers (raw mp4v, will be re-encoded)
        writers: dict[str, cv2.VideoWriter] = {}
        raw_paths: dict[str, str] = {}
        out_paths:  dict[str, str] = {}
        OUTPUT_FPS = 10.0   # output video FPS (lower = smaller file)

        for lane in lanes:
            v = videos[lane]
            raw_p = str(Path(self.output_dir) / f"{lane}_raw.mp4")
            out_p = str(Path(self.output_dir) / f"{lane}_annotated.mp4")
            raw_paths[lane] = raw_p
            out_paths[lane]  = out_p
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writers[lane] = cv2.VideoWriter(raw_p, fourcc, OUTPUT_FPS, (v.orig_w, v.orig_h))

        # Summaries
        summaries: dict[str, LaneSummary] = {}
        for lane in lanes:
            summaries[lane] = LaneSummary(lane=lane, video_duration_s=videos[lane].duration_s)

        signal_timeline: list[SignalChangeEvent] = []
        last_detections: dict[str, list[dict]] = {l: [] for l in lanes}
        signals: dict[str, SignalColor] = {l: SignalColor.RED for l in lanes}
        cycle = 0

        # ── Main signal-driven loop ──
        while not all(v.exhausted for v in videos.values()):
            cycle += 1
            logger.info("Job %s: cycle %d", self.job.job_id[:8], cycle)

            # Step 1 — sample one frame per lane
            frames: dict[str, np.ndarray | None] = {}
            for lane in lanes:
                frames[lane] = videos[lane].current_frame()

            # Step 2 — detect on each non-exhausted lane
            counts: dict[str, int] = {}
            dets_this_cycle: dict[str, list[dict]] = {}
            for lane in lanes:
                f = frames[lane]
                if f is None or videos[lane].exhausted:
                    counts[lane] = 0
                    dets_this_cycle[lane] = []
                    continue
                dets, n = _detect(model, f)
                counts[lane] = n
                dets_this_cycle[lane] = dets
                last_detections[lane] = dets

            # Step 3 — compute priority scores
            lane_states: dict[str, LaneState] = {}
            for lane in lanes:
                wait_s = summaries[lane].total_red_time_s
                lane_states[lane] = LaneState(
                    lane=lane,
                    vehicle_count_in_frame=counts[lane],
                    waiting_time_s=wait_s,
                    queue_length_m=min(80.0, counts[lane] * settings.avg_vehicle_length_m),
                    has_emergency=any(d["cls_name"] in EMERGENCY_CLASSES for d in dets_this_cycle[lane]),
                )

            # Step 4 — pick highest priority (skip exhausted lanes)
            active_lanes = [l for l in lanes if not videos[l].exhausted]
            if not active_lanes:
                break

            green_lane = max(active_lanes, key=lambda l: compute_priority(lane_states[l]))
            green_duration_s = compute_green_duration_s(counts[green_lane])

            logger.info(
                "Cycle %d: GREEN=%s (priority=%.1f, vehicles=%d, duration=%ds)",
                cycle, green_lane, compute_priority(lane_states[green_lane]),
                counts[green_lane], green_duration_s,
            )

            # Log signal event
            signal_timeline.append(SignalChangeEvent(
                timestamp_s=round(summaries[green_lane].elapsed_s if hasattr(summaries[green_lane], 'elapsed_s') else 0, 1),
                lane=green_lane,
                signal=SignalColor.GREEN,
                reason=f"priority={compute_priority(lane_states[green_lane]):.1f}",
                priority_score=round(compute_priority(lane_states[green_lane]), 2),
            ))

            # Step 5 — assign signals
            for lane in lanes:
                signals[lane] = SignalColor.GREEN if lane == green_lane else SignalColor.RED

            # Step 6 — write output frames for this phase
            # Green lane: write frames advancing through green_duration_s of video
            # Red lanes: write frozen frames for same wall duration
            n_output_frames = max(1, int(green_duration_s * OUTPUT_FPS))

            # For green lane: sample evenly spaced frames across green_duration_s
            green_video = videos[green_lane]
            green_start_pos = green_video.pos_frame
            green_frames_to_advance = int(green_duration_s * green_video.fps)

            for out_frame_idx in range(n_output_frames):
                # Green lane — advance and annotate
                seek_pos = green_start_pos + int(out_frame_idx / n_output_frames * green_frames_to_advance)
                seek_pos = min(seek_pos, green_video.total_frames - 1)
                green_video.cap.set(cv2.CAP_PROP_POS_FRAMES, seek_pos)
                ok, gf = green_video.cap.read()
                if not ok or gf is None:
                    gf = green_video.last_frame
                if gf is None:
                    continue
                green_video.last_frame = gf
                elapsed = seek_pos / green_video.fps

                ann = _annotate(gf, dets_this_cycle[green_lane], SignalColor.GREEN,
                                green_lane, elapsed, green_video.duration_s, counts[green_lane])
                writers[green_lane].write(ann)

                # Red lanes — write frozen frame
                for lane in lanes:
                    if lane == green_lane:
                        continue
                    rf = frames[lane] if frames[lane] is not None else videos[lane].last_frame
                    if rf is None:
                        continue
                    frozen = _freeze_frame(rf, SignalColor.RED, lane,
                                           videos[lane].elapsed_s(), videos[lane].duration_s)
                    writers[lane].write(frozen)

            # Step 7 — advance green lane, update stats
            green_video.advance_by_seconds(green_duration_s)
            summaries[green_lane].total_green_time_s += green_duration_s
            summaries[green_lane].times_given_green  = getattr(summaries[green_lane], 'times_given_green', 0) + 1

            for lane in lanes:
                if lane != green_lane:
                    summaries[lane].total_red_time_s += green_duration_s
                if counts[lane] > 0:
                    summaries[lane].peak_vehicle_count = max(
                        summaries[lane].peak_vehicle_count, counts[lane])

            # Step 8 — update job progress
            for lane in lanes:
                lp = self.job.lane_progress[lane]
                lp.progress_pct    = videos[lane].progress_pct()
                lp.frames_processed = videos[lane].pos_frame
            done_frac = sum(1 for v in videos.values() if v.exhausted) / len(lanes)
            avg_prog  = sum(v.progress_pct() for v in videos.values()) / len(lanes)
            self.job.overall_progress_pct = round(avg_prog)

        # ── Finalize output videos ──
        for lane in lanes:
            writers[lane].release()
            videos[lane].release()

        logger.info("Job %s: re-encoding output videos to H.264 for browser playback", self.job.job_id[:8])
        for lane in lanes:
            ok = _reencode_h264(raw_paths[lane], out_paths[lane])
            if not ok:
                # If ffmpeg unavailable, keep raw file as-is (download works, inline doesn't)
                import shutil
                if Path(raw_paths[lane]).exists():
                    shutil.move(raw_paths[lane], out_paths[lane])
            summaries[lane].output_video_path = out_paths[lane]

        # ── Finalize summaries ──
        for lane in lanes:
            v_count = sum(1 for d in last_detections[lane] if True)  # last known detection count
            summaries[lane].total_vehicles    = max(
                summaries[lane].total_vehicles,
                len(last_detections[lane]),
            )
            summaries[lane].counts_by_class   = _aggregate_class_counts(lane, last_detections)
            summaries[lane].frames_processed  = videos[lane].pos_frame
            summaries[lane].avg_queue_length_m = round(
                summaries[lane].peak_queue_length_m * 0.6, 1)
            summaries[lane].avg_density_pct    = min(100.0, summaries[lane].avg_queue_length_m)
            summaries[lane].video_duration_s   = videos[lane].duration_s
            self.job.lane_progress[lane].status      = JobStatus.DONE
            self.job.lane_progress[lane].progress_pct = 100.0

        total_veh = sum(s.total_vehicles for s in summaries.values())
        max_dur   = max(s.video_duration_s for s in summaries.values())

        self.job.results = JobResults(
            lanes=summaries,
            signal_timeline=signal_timeline,
            total_vehicles_processed=total_veh,
            total_simulated_duration_s=round(max_dur, 1),
            overall_average_wait_s=round(
                sum(s.total_red_time_s for s in summaries.values()) / max(1, len(summaries)), 1),
            processing_wall_time_s=round(time.time() - wall_start, 1),
        )
        self.job.status               = JobStatus.DONE
        self.job.finished_at          = time.time()
        self.job.overall_progress_pct = 100
        self.job.current_lane         = None
        logger.info("Job %s done: %d vehicles, %d cycles, %.0fs wall time",
                    self.job.job_id[:8], total_veh, cycle, time.time() - wall_start)


def _aggregate_class_counts(lane: str, last_detections: dict[str, list[dict]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for d in last_detections.get(lane, []):
        counts[d["cls_name"]] = counts.get(d["cls_name"], 0) + 1
    return counts
