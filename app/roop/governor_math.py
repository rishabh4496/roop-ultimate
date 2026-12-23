"""P8E pure governor math: time-based EMA and promotion hysteresis (stdlib only)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


def _positive_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def ema_alpha(dt: float, tau: float) -> float:
    """alpha = 1 - exp(-dt/tau)."""
    return 1.0 - math.exp(-_positive_finite("dt", dt) / _positive_finite("tau", tau))


def ema_update(previous: Optional[float], sample: float, dt: float, tau: float) -> Optional[float]:
    """m_t = m_prev + alpha*(x - m_prev).

    Returns None (unknown) for a nonfinite sample or dt <= 0; the caller keeps the state unknown.
    A first sample (previous None) seeds the average directly.
    """
    _positive_finite("tau", tau)
    if isinstance(sample, bool) or not isinstance(sample, (int, float)) or not math.isfinite(sample):
        return None
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
        return None
    if previous is None:
        return float(sample)
    return previous + ema_alpha(dt, tau) * (sample - previous)


@dataclass
class PromotionGate:
    """One validated step at a time. Reduce immediately below `low`; promote only after `high`
    holds for `dwell_s` and the cooldown has passed. Unknown headroom holds.

    `settle_s` is the least time between two reductions (the first is immediate). When pressure returns within
    `relapse_s` of a promotion, that step did not fit: the next wait is twice as long, up to `max_dwell_s`, until a
    promotion holds.
    """

    low: float
    high: float
    dwell_s: float
    cooldown_s: float
    max_level: int
    level: int = 0
    settle_s: float = 0.0
    relapse_s: float = 0.0
    max_dwell_s: float = 0.0

    def __post_init__(self) -> None:
        for name in ("low", "high", "dwell_s", "cooldown_s", "settle_s", "relapse_s", "max_dwell_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not self.low < self.high:
            raise ValueError("low threshold must be below high threshold")
        if min(self.dwell_s, self.cooldown_s, self.settle_s, self.relapse_s, self.max_dwell_s) < 0:
            raise ValueError("dwell_s, cooldown_s, settle_s, relapse_s and max_dwell_s must be >= 0")
        if isinstance(self.max_level, bool) or not isinstance(self.max_level, int) or self.max_level < 0:
            raise ValueError("max_level must be a non-negative int")
        self._above_since: Optional[float] = None
        self._cooldown_until = -math.inf
        self._last_now = -math.inf
        self._wait = self.dwell_s
        self._reduced_at = -math.inf
        self.promoted_at: Optional[float] = None    # a caller whose promotion changed nothing sets this to None

    def observe(self, now: float, headroom: Optional[float]) -> str:
        """Return 'reduce', 'promote' or 'hold'. `now` is a monotonic clock in seconds."""
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("now must be finite")
        if now < self._last_now:
            raise ValueError("now must not go backwards")
        self._last_now = now
        if self.promoted_at is not None and now - self.promoted_at > self.relapse_s:
            self.promoted_at, self._wait = None, self.dwell_s
        if headroom is None or not math.isfinite(headroom):
            self._above_since = None
            return "hold"
        if headroom < self.low:
            self._above_since = None
            self._cooldown_until = now + self.cooldown_s
            if self.promoted_at is not None:
                self.promoted_at, self._wait = None, max(self._wait, min(self._wait * 2, self.max_dwell_s))
            if now - self._reduced_at < self.settle_s:
                return "hold"
            self._reduced_at = now
            self.level = max(0, self.level - 1)
            return "reduce"
        if headroom < self.high:
            self._above_since = None
            return "hold"
        if self._above_since is None:
            self._above_since = now
        stable = now - self._above_since >= self._wait
        if stable and now >= self._cooldown_until and self.level < self.max_level:
            self.level += 1
            self._above_since = None
            self._cooldown_until = now + self.cooldown_s
            self.promoted_at = now
            return "promote"
        return "hold"
