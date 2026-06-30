"""
Module 5: Waiting Time.

Tracks how long each lane has been continuously red. The timer increases every
second the lane's signal is red (and vehicles are present-or-not, per the
brief's spec: "Whenever light is red, increase timer. Whenever green, reset
timer."), and resets to zero the moment that lane turns green. This is a pure
time-bookkeeping module so the decision engine can read `waiting_time_s`
without owning any timing logic itself.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.core.models import SignalColor


@dataclass
class WaitTimeTracker:
    lane: str
    _accumulated_s: float = 0.0
    _last_tick: float = field(default_factory=time.time)
    _current_signal: SignalColor = SignalColor.RED

    def tick(self, signal: SignalColor) -> float:
        """Call once per control loop iteration with the lane's current signal
        color. Returns the updated waiting time in seconds."""
        now = time.time()
        elapsed = now - self._last_tick
        self._last_tick = now

        if signal == SignalColor.GREEN:
            self._accumulated_s = 0.0
        else:
            self._accumulated_s += elapsed

        self._current_signal = signal
        return self._accumulated_s

    @property
    def waiting_time_s(self) -> float:
        return round(self._accumulated_s, 1)
