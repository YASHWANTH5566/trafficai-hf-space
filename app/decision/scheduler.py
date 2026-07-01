"""
Autonomous Traffic Signal Algorithm - the decision engine.

Replaces fixed-time signal cycling with a priority-based scheduler:

  1. Every lane's priority score is computed each tick (see `priority.py`).
  2. If any lane has an active emergency vehicle, that lane is forced green
     immediately (after a minimal yellow/all-red clearance for whichever lane
     currently has green, for safety) and held green until the emergency
     clears, overriding normal scheduling entirely.
  3. Otherwise, the highest-priority lane is granted green for a dynamically
     computed duration (`compute_green_duration_s`), with a yellow + all-red
     clearance interval before and after.
  4. Starvation prevention is folded into the priority score itself (a lane
     that's waited past `max_wait_seconds` gets a large additive boost), so it
     naturally wins the next selection round rather than needing special-cased
     control flow.

This class is intentionally the *only* place that holds scheduling state
(current phase, countdown, which lane is green). Swapping this rule-based
policy for a trained RL agent later means replacing `_select_next_lane()`'s
body with `policy.predict(observation)` - everything around it (state
ingestion, green-time clamping, emergency override, the public API) stays
the same, which is the explicit design goal called out in the project brief.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

from app.core.config import LaneName, LANE_NAMES, settings
from app.core.logging_config import get_logger
from app.core.models import IntersectionState, LaneState, SignalColor
from app.decision.priority import compute_green_duration_s, compute_priority

logger = get_logger(__name__)


class Phase(Enum):
    GREEN = "green"
    YELLOW = "yellow"
    ALL_RED = "all_red"


@dataclass
class PhaseState:
    phase: Phase
    active_lane: LaneName | None  # the lane currently green/yellow; None during all-red between cycles
    next_lane: LaneName | None
    clock: callable = time.time  # injectable for batch/simulated runs; defaults to wall-clock for live mode
    phase_started_at: float = field(default=None)
    phase_duration_s: float = 0.0
    is_emergency: bool = False

    def __post_init__(self) -> None:
        if self.phase_started_at is None:
            self.phase_started_at = self.clock()

    def remaining_s(self) -> float:
        elapsed = self.clock() - self.phase_started_at
        return max(0.0, self.phase_duration_s - elapsed)

    def is_expired(self) -> bool:
        return self.remaining_s() <= 0.0


class SignalScheduler:
    """Stateful autonomous controller for one four-way intersection.

    `clock` defaults to `time.time` (live mode: phases expire in real wall-
    clock seconds, matching how a physical signal controller behaves). Batch
    analysis mode (see `core/batch_analyzer.py`) passes a virtual clock tied
    to simulated video time instead, so a 10-minute video can be processed
    in well under 10 minutes of wall-clock CPU time while still producing a
    correct, time-accurate signal timeline.
    """

    def __init__(self, clock: callable = time.time) -> None:
        self._clock = clock
        self._phase = PhaseState(
            phase=Phase.ALL_RED, active_lane=None, next_lane=None,
            clock=clock, phase_duration_s=settings.all_red_seconds,
        )
        self._total_vehicles_processed = 0
        self._cumulative_counts: dict[LaneName, int] = {lane: 0 for lane in LANE_NAMES}

    def step(self, lane_states: dict[LaneName, LaneState]) -> IntersectionState:
        """Advance the scheduler by one control-loop tick. `lane_states` must
        already have fresh vehicle_count_in_frame, waiting_time_s, queue_length_m,
        has_emergency, and cumulative_count populated by the perception pipeline.
        Returns the full intersection snapshot to broadcast to the dashboard.
        """
        for lane in LANE_NAMES:
            lane_states[lane].priority_score = compute_priority(lane_states[lane])
            self._cumulative_counts[lane] = lane_states[lane].cumulative_count

        emergency_lane = self._find_emergency_lane(lane_states)

        if emergency_lane is not None:
            self._handle_emergency(emergency_lane)
        elif self._phase.is_emergency:
            # The emergency that put us into override has cleared; force a
            # re-evaluation immediately rather than waiting out a stale phase.
            logger.info("Emergency cleared, resuming autonomous scheduling")
            self._advance_to_all_red()
        elif self._phase.is_expired():
            self._advance_phase(lane_states)

        self._apply_signals(lane_states)
        self._total_vehicles_processed = sum(self._cumulative_counts.values())

        avg_wait = sum(s.waiting_time_s for s in lane_states.values()) / max(1, len(lane_states))

        return IntersectionState(
            lanes=lane_states,
            active_green=self._phase.active_lane if self._phase.phase == Phase.GREEN else None,
            next_green=self._phase.next_lane,
            phase_countdown_s=round(self._phase.remaining_s(), 1),
            emergency_active=self._phase.is_emergency,
            emergency_lane=self._phase.active_lane if self._phase.is_emergency else None,
            total_vehicles_processed=self._total_vehicles_processed,
            average_wait_s=round(avg_wait, 1),
            system_mode="EMERGENCY_OVERRIDE" if self._phase.is_emergency else "AUTONOMOUS",
        )

    # ---- internal state transitions ----

    def _find_emergency_lane(self, lane_states: dict[LaneName, LaneState]) -> LaneName | None:
        emergency_lanes = [lane for lane, s in lane_states.items() if s.has_emergency]
        if not emergency_lanes:
            return None
        if len(emergency_lanes) == 1:
            return emergency_lanes[0]
        # Multiple simultaneous emergencies: highest priority score wins (priority
        # already includes the emergency bonus for all of them equally, so this
        # falls through to whichever has additionally waited longest / has the
        # larger queue - a reasonable proxy for "closest to stop line" when exact
        # distance isn't threaded through to this layer).
        return max(emergency_lanes, key=lambda l: lane_states[l].priority_score)

    def _handle_emergency(self, lane: LaneName) -> None:
        if self._phase.is_emergency and self._phase.active_lane == lane:
            return  # already correctly in emergency mode for this lane
        if self._phase.active_lane == lane and self._phase.phase == Phase.GREEN:
            self._phase.is_emergency = True  # already green for this lane; just mark it protected
            return

        logger.warning("EMERGENCY OVERRIDE: forcing lane=%s to green", lane)
        if self._phase.active_lane is not None and self._phase.active_lane != lane and self._phase.phase == Phase.GREEN:
            # Safety: don't snap straight to green for the new lane mid-green for
            # the old one. Force a yellow clearance first, then emergency-green.
            self._phase = PhaseState(
                phase=Phase.YELLOW,
                active_lane=self._phase.active_lane,
                next_lane=lane,
                clock=self._clock,
                phase_duration_s=settings.yellow_seconds,
                is_emergency=True,
            )
        else:
            self._phase = PhaseState(
                phase=Phase.GREEN,
                active_lane=lane,
                next_lane=None,
                clock=self._clock,
                phase_duration_s=settings.max_green_seconds,  # upper bound; re-evaluated every tick anyway
                is_emergency=True,
            )

    def _advance_phase(self, lane_states: dict[LaneName, LaneState]) -> None:
        if self._phase.phase == Phase.GREEN:
            self._phase = PhaseState(
                phase=Phase.YELLOW,
                active_lane=self._phase.active_lane,
                next_lane=None,
                clock=self._clock,
                phase_duration_s=settings.yellow_seconds,
            )
        elif self._phase.phase == Phase.YELLOW:
            was_emergency = self._phase.is_emergency
            self._phase = PhaseState(
                phase=Phase.ALL_RED,
                active_lane=None,
                next_lane=self._phase.next_lane,  # carry forward an emergency target, if any
                clock=self._clock,
                phase_duration_s=settings.all_red_seconds,
            )
            if was_emergency and self._phase.next_lane:
                # We were mid-transition into an emergency green; let the next
                # tick's emergency check promote it straight to GREEN.
                pass
        else:  # ALL_RED -> select next green
            next_lane = self._phase.next_lane or self._select_next_lane(lane_states)
            duration = compute_green_duration_s(lane_states[next_lane].vehicle_count_in_frame)
            self._phase = PhaseState(
                phase=Phase.GREEN,
                active_lane=next_lane,
                next_lane=None,
                clock=self._clock,
                phase_duration_s=duration,
            )
            logger.info(
                "GREEN -> lane=%s duration=%ss priority=%.2f",
                next_lane, duration, lane_states[next_lane].priority_score,
            )

    def _advance_to_all_red(self) -> None:
        self._phase = PhaseState(
            phase=Phase.ALL_RED, active_lane=None, next_lane=None,
            clock=self._clock, phase_duration_s=settings.all_red_seconds,
        )

    def _select_next_lane(self, lane_states: dict[LaneName, LaneState]) -> LaneName:
        """Pick the lane with the highest priority score. This is the single
        swap point for an RL policy: replace this method's body with
        `self._policy.predict(self._build_observation(lane_states))` and return
        the lane it picks - nothing else in this class needs to change."""
        return max(lane_states.keys(), key=lambda l: lane_states[l].priority_score)

    def _apply_signals(self, lane_states: dict[LaneName, LaneState]) -> None:
        for lane in LANE_NAMES:
            state = lane_states[lane]
            if lane == self._phase.active_lane:
                state.signal = {
                    Phase.GREEN: SignalColor.GREEN,
                    Phase.YELLOW: SignalColor.YELLOW,
                    Phase.ALL_RED: SignalColor.RED,
                }[self._phase.phase]
                state.green_remaining_s = self._phase.remaining_s() if self._phase.phase == Phase.GREEN else 0.0
            else:
                state.signal = SignalColor.RED
                state.green_remaining_s = 0.0
