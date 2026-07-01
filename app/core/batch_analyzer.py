"""
Batch analyzer: processes 4 uploaded video files exactly once and produces:
  - Per-lane summary stats (counts, queue, density, signal timing)
  - A signal-change timeline
  - 4 annotated output MP4s with bounding boxes + HUD overlay

Each lane is processed sequentially (not in parallel) since YOLOv8 inference
is CPU-bound and concurrent threads would thrash rather than speed things up.

Signal simulation uses a virtual frame clock: green/red durations are counted
in frames (scaled by source FPS) rather than wall-clock seconds, so the output
timeline reflects video time not real processing time. Since we process one
lane at a time we use a simple per-lane periodic scheduler rather than the
full 4-way intersection scheduler (which needs all 4 lanes simultaneously).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from app.core.config import settings
from app.core.job_models import (
    Job, JobStatus, LaneSummary, JobResults, SignalChangeEvent, LaneProgress
)
from app.core.logging_config import get_logger
from app.core.models import SignalColor
from app.counting.line_counter import DEFAULT_AXIS, LaneCounter
from app.counting.queue_estimator import estimate_queue_and_density
from app.emergency.emergency_detector import EmergencyDetector
from app.tracking.tracker import ByteTrackWrapper

logger = get_logger(__name__)

EMERGENCY_CLASSES = {"ambulance", "fire_truck", "police_vehicle"}
SIGNAL_COLORS_BGR = {
    SignalColor.GREEN:  (0, 210, 80),
    SignalColor.RED:    (0, 0, 220),
    SignalColor.YELLOW: (0, 190, 220),
}


def _draw_frame(
    frame: np.ndarray,
    tracks,
    counter: LaneCounter,
    signal: SignalColor,
    lane: str,
    cumulative: int,
    frame_no: int,
    total_frames: int,
) -> np.ndarray:
    out = frame.copy()

    # Counting line
    (lx1, ly1), (lx2, ly2) = counter.line_pixel_coords()
    cv2.line(out, (lx1, ly1), (lx2, ly2), (0, 220, 220), 2)

    # Bounding boxes + track labels
    for t in tracks:
        color = (0, 0, 255) if t.cls_name in EMERGENCY_CLASSES else (50, 200, 50)
        x1, y1, x2, y2 = int(t.x1), int(t.y1), int(t.x2), int(t.y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out, f"{t.cls_name} #{t.track_id}",
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA,
        )

    # HUD bar at top
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 36), (15, 15, 20), -1)
    # Signal dot
    dot_color = SIGNAL_COLORS_BGR[signal]
    cv2.circle(out, (18, 18), 11, dot_color, -1)
    # Text
    hud = f"{lane.upper()}  |  Counted: {cumulative}  |  {signal.value.upper()}  |  Frame {frame_no}/{total_frames}"
    cv2.putText(out, hud, (36, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

    return out


class _VirtualSignal:
    """
    Per-lane virtual signal simulator running on a frame clock.

    Gives each lane a realistic green/red cycle driven by frame count rather
    than wall-clock seconds. Green duration scales with the vehicle count
    seen in recent frames (same formula as the real scheduler), bounded by
    the configured min/max. This makes the annotated output video show
    meaningful signal behavior even though we're processing lanes sequentially.
    """

    def __init__(self, fps: float) -> None:
        self.fps = max(1.0, fps)
        self._signal = SignalColor.GREEN
        self._frames_in_phase = 0
        self._phase_duration_frames = int(settings.min_green_seconds * self.fps)
        self._recent_counts: list[int] = []

    def tick(self, vehicle_count: int) -> SignalColor:
        """Advance one frame. Returns current signal color."""
        self._recent_counts.append(vehicle_count)
        if len(self._recent_counts) > int(self.fps * 2):
            self._recent_counts.pop(0)

        self._frames_in_phase += 1
        if self._frames_in_phase >= self._phase_duration_frames:
            self._frames_in_phase = 0
            if self._signal == SignalColor.GREEN:
                self._signal = SignalColor.RED
                self._phase_duration_frames = int(settings.min_green_seconds * self.fps)
            else:
                self._signal = SignalColor.GREEN
                avg = sum(self._recent_counts) / max(1, len(self._recent_counts))
                raw = settings.min_green_seconds + avg * settings.seconds_per_vehicle
                secs = max(settings.min_green_seconds, min(settings.max_green_seconds, raw))
                self._phase_duration_frames = int(secs * self.fps)

        return self._signal


def analyze_lane(
    lane: str,
    video_path: str,
    output_path: str,
    model,
    progress_cb: Callable[[int], None],
) -> LaneSummary:
    """
    Process one lane's video from first frame to last.
    Writes annotated output video to output_path.
    Returns a LaneSummary with all stats.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    orig_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or settings.frame_width
    orig_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or settings.frame_height

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, src_fps, (orig_w, orig_h))

    tracker          = ByteTrackWrapper()
    counter          = LaneCounter(lane=lane, frame_width=settings.frame_width, frame_height=settings.frame_height)
    emergency_det    = EmergencyDetector(lane=lane)
    virtual_signal   = _VirtualSignal(fps=src_fps)

    axis    = DEFAULT_AXIS.get(lane, "horizontal")
    line_px = settings.counting_line_position * (
        settings.frame_height if axis == "horizontal" else settings.frame_width
    )

    summary = LaneSummary(lane=lane, video_duration_s=round(total_frames / src_fps, 1))

    count_acc:   list[int]   = []
    queue_acc:   list[float] = []
    density_acc: list[float] = []
    frame_no  = 0
    last_pct  = -1

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok:
                break
            frame_no += 1

            pct = int(frame_no / total_frames * 100)
            if pct >= last_pct + 5:
                last_pct = pct
                progress_cb(pct)

            # Resize for inference, keep original for output
            inf_frame = cv2.resize(raw_frame, (settings.frame_width, settings.frame_height))

            try:
                tracks = tracker.update(model, inf_frame)
            except Exception:
                logger.debug("Tracking failed frame %d lane %s", frame_no, lane)
                tracks = []

            counter.update(tracks)

            queue_m, density_pct = estimate_queue_and_density(
                tracks=tracks,
                frame_height=settings.frame_height,
                frame_width=settings.frame_width,
                axis=axis,
                line_position=settings.counting_line_position,
            )

            emergency_det.update(tracks, line_px=line_px, axis=axis)

            # Advance virtual signal based on current vehicle count
            current_signal = virtual_signal.tick(len(tracks))

            # Accumulate stats
            n = len(tracks)
            count_acc.append(n)
            queue_acc.append(queue_m)
            density_acc.append(density_pct)

            summary.peak_queue_length_m = max(summary.peak_queue_length_m, queue_m)
            summary.peak_density_pct    = max(summary.peak_density_pct, density_pct)
            summary.peak_vehicle_count  = max(summary.peak_vehicle_count, n)

            if current_signal == SignalColor.GREEN:
                summary.total_green_time_s += 1.0 / src_fps
            else:
                summary.total_red_time_s   += 1.0 / src_fps

            if emergency_det.has_active_emergency:
                summary.emergency_events += 1

            # Draw on original-resolution frame and write
            # Scale tracking boxes back to original resolution for accurate overlay
            scale_x = orig_w / settings.frame_width
            scale_y = orig_h / settings.frame_height
            scaled_tracks = []
            for t in tracks:
                from app.core.models import TrackedObject
                scaled_tracks.append(TrackedObject(
                    track_id=t.track_id, cls_name=t.cls_name, confidence=t.confidence,
                    x1=t.x1 * scale_x, y1=t.y1 * scale_y,
                    x2=t.x2 * scale_x, y2=t.y2 * scale_y,
                ))

            # Scale counter line coords for drawing
            draw_counter = LaneCounter(lane=lane, frame_width=orig_w, frame_height=orig_h)

            annotated = _draw_frame(
                raw_frame, scaled_tracks, draw_counter,
                current_signal, lane, counter.cumulative_count, frame_no, total_frames,
            )
            writer.write(annotated)

    finally:
        cap.release()
        writer.release()

    # Finalize
    summary.total_vehicles    = counter.cumulative_count
    summary.counts_by_class   = counter.counts_by_class
    summary.frames_processed  = frame_no
    summary.output_video_path = output_path

    if count_acc:
        summary.avg_vehicle_count  = round(sum(count_acc)   / len(count_acc),   1)
    if queue_acc:
        summary.avg_queue_length_m = round(sum(queue_acc)   / len(queue_acc),   1)
    if density_acc:
        summary.avg_density_pct    = round(sum(density_acc) / len(density_acc), 1)

    progress_cb(100)
    logger.info("Lane %s done: %d vehicles, %d frames", lane, summary.total_vehicles, frame_no)
    return summary


class BatchAnalyzer:
    """Runs all 4 lanes end-to-end and assembles the final JobResults."""

    def __init__(self, job: Job, video_paths: dict[str, str], output_dir: str) -> None:
        self.job        = job
        self.video_paths = video_paths
        self.output_dir  = output_dir

    def run(self) -> None:
        wall_start = time.time()
        self.job.status     = JobStatus.PROCESSING
        self.job.started_at = time.time()

        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        from ultralytics import YOLO

        lane_summaries: dict[str, LaneSummary] = {}
        lanes = list(self.video_paths.keys())

        for i, lane in enumerate(lanes):
            self.job.current_lane       = lane
            self.job.overall_progress_pct = round(i / len(lanes) * 100)
            self.job.lane_progress[lane] = LaneProgress(
                lane=lane, status=JobStatus.PROCESSING
            )

            # Fresh model per lane — not thread-safe to share across calls
            logger.info("Job %s: loading YOLO for lane=%s", self.job.job_id[:8], lane)
            model = YOLO(settings.model_weights)

            output_path = str(Path(self.output_dir) / f"{lane}_annotated.mp4")

            def _progress(pct: int, _lane=lane) -> None:
                lp = self.job.lane_progress.get(_lane)
                if lp:
                    lp.progress_pct      = float(pct)
                    lp.frames_processed  = pct
                # Update overall: lanes done so far + fraction of current
                done_frac = i / len(lanes)
                curr_frac = pct / 100.0 / len(lanes)
                self.job.overall_progress_pct = round((done_frac + curr_frac) * 100)

            try:
                summary = analyze_lane(
                    lane=lane,
                    video_path=self.video_paths[lane],
                    output_path=output_path,
                    model=model,
                    progress_cb=_progress,
                )
                lane_summaries[lane] = summary
                self.job.lane_progress[lane].status = JobStatus.DONE
                self.job.lane_progress[lane].progress_pct = 100.0
            except Exception as e:
                logger.exception("Lane %s failed", lane)
                self.job.lane_progress[lane].status        = JobStatus.ERROR
                self.job.lane_progress[lane].error_message = str(e)

        # Signal timeline: one entry per lane showing its total green allocation
        timeline: list[SignalChangeEvent] = []
        t_cursor = 0.0
        for lane in lanes:
            s = lane_summaries.get(lane)
            if s and s.total_green_time_s > 0:
                timeline.append(SignalChangeEvent(
                    timestamp_s=round(t_cursor, 1),
                    lane=lane,
                    signal=SignalColor.GREEN,
                    reason="priority-based virtual scheduler",
                    priority_score=round(s.avg_vehicle_count * settings.weight_vehicle_count, 2),
                ))
                t_cursor += s.total_green_time_s

        total_veh = sum(s.total_vehicles for s in lane_summaries.values())
        max_dur   = max((s.video_duration_s for s in lane_summaries.values()), default=0.0)
        avg_wait  = (
            sum(s.max_waiting_time_s for s in lane_summaries.values())
            / max(1, len(lane_summaries))
        )

        self.job.results = JobResults(
            lanes=lane_summaries,
            signal_timeline=timeline,
            total_vehicles_processed=total_veh,
            total_simulated_duration_s=round(max_dur, 1),
            overall_average_wait_s=round(avg_wait, 1),
            processing_wall_time_s=round(time.time() - wall_start, 1),
        )
        self.job.status              = JobStatus.DONE
        self.job.finished_at         = time.time()
        self.job.overall_progress_pct = 100
        self.job.current_lane         = None
        logger.info(
            "Job %s complete: %d vehicles in %.0fs",
            self.job.job_id[:8], total_veh, time.time() - wall_start,
        )
