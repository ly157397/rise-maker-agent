"""Risk guards and position lifecycle management.

* :class:`EquityFloorGuard` - configurable hard equity floor with a
  no-new-entries band and an emergency flatten band above it.
* :class:`ProtectedMarketGuard` - allowlist / denylist of markets.
* :class:`MarketCollisionGuard` - file-lock based ownership so several bots on
  one account never trade the same market at the same time.
* :class:`PositionTracker` - early breakeven (0.5R), profit lock (0.8R),
  trailing stop and a smart time stop that never closes a winning trade.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Iterable, Literal, Optional

Side = Literal["long", "short"]


def signed_move(side: Side, entry: float, price: float) -> float:
    """Favourable price move (positive = in profit) for ``side``."""
    return price - entry if side == "long" else entry - price


# ---------------------------------------------------------------------------
# Equity floor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EquityDecision:
    action: Literal["ok", "block_entries", "flatten_and_halt"]
    reason: str

    @property
    def entries_allowed(self) -> bool:
        return self.action == "ok"


@dataclass
class EquityFloorGuard:
    """Hard account-equity floor.

    * ``equity <= floor``                -> flatten bot positions and halt.
    * ``equity <= floor + emergency``    -> flatten bot positions and halt.
    * ``equity <= floor + no_entry``     -> no new entries, manage open ones.
    * otherwise                          -> ok.

    ``emergency_buffer`` must be <= ``no_entry_buffer``. All values are in the
    account's quote currency and are supplied by configuration.
    """

    floor: float
    emergency_buffer: float = 0.0
    no_entry_buffer: float = 0.0

    def __post_init__(self) -> None:
        if self.floor < 0:
            raise ValueError("floor must be >= 0")
        if self.emergency_buffer < 0 or self.no_entry_buffer < 0:
            raise ValueError("buffers must be >= 0")
        if self.emergency_buffer > self.no_entry_buffer:
            raise ValueError("emergency_buffer must be <= no_entry_buffer")

    def evaluate(self, equity: float) -> EquityDecision:
        if equity <= self.floor + self.emergency_buffer:
            return EquityDecision("flatten_and_halt", f"equity {equity:.2f} <= emergency line {self.floor + self.emergency_buffer:.2f}")
        if equity <= self.floor + self.no_entry_buffer:
            return EquityDecision("block_entries", f"equity {equity:.2f} <= no-entry line {self.floor + self.no_entry_buffer:.2f}")
        return EquityDecision("ok", "equity above risk lines")


# ---------------------------------------------------------------------------
# Market guards
# ---------------------------------------------------------------------------

class MarketGuardError(RuntimeError):
    """Raised when an order targets a market the bot must not touch."""


@dataclass
class ProtectedMarketGuard:
    """Allowlist / denylist guard.

    A market is tradable only if it is not in ``protected`` (denylist) and, when
    ``allowed`` is non-empty, it is in ``allowed`` (allowlist). The denylist
    always wins over the allowlist.
    """

    allowed: frozenset[str] = field(default_factory=frozenset)
    protected: frozenset[str] = field(default_factory=frozenset)

    def __init__(self, allowed: Optional[Iterable[str]] = None, protected: Optional[Iterable[str]] = None) -> None:
        self.allowed = frozenset(m.upper() for m in (allowed or []))
        self.protected = frozenset(m.upper() for m in (protected or []))

    def is_tradable(self, market: str) -> bool:
        m = market.upper()
        if m in self.protected:
            return False
        if self.allowed and m not in self.allowed:
            return False
        return True

    def check(self, market: str) -> str:
        """Return the normalised market or raise :class:`MarketGuardError`."""
        if not self.is_tradable(market):
            raise MarketGuardError(f"market {market} is protected or not allowlisted")
        return market.upper()


class MarketCollisionGuard:
    """Cross-process market ownership using atomic lock files.

    Each bot owns a ``bot_id``. ``acquire(market)`` succeeds only if no other
    bot currently holds that market. Locks older than ``stale_after_s`` are
    treated as abandoned and may be taken over.
    """

    def __init__(self, lock_dir: str, bot_id: str, stale_after_s: float = 120.0) -> None:
        if not bot_id:
            raise ValueError("bot_id required")
        self.lock_dir = lock_dir
        self.bot_id = bot_id
        self.stale_after_s = stale_after_s
        os.makedirs(lock_dir, exist_ok=True)

    def _path(self, market: str) -> str:
        safe = "".join(ch if ch.isalnum() else "_" for ch in market.upper())
        return os.path.join(self.lock_dir, f"{safe}.lock")

    def owner(self, market: str, now: Optional[float] = None) -> Optional[str]:
        now = time.time() if now is None else now
        try:
            with open(self._path(market), encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return None
        if now - float(data.get("ts", 0)) > self.stale_after_s:
            return None
        return data.get("bot_id")

    def acquire(self, market: str, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        path = self._path(market)
        current = self.owner(market, now)
        if current is not None and current != self.bot_id:
            return False
        if current is None and os.path.exists(path):
            try:
                os.remove(path)  # stale lock
            except OSError:
                pass
        payload = json.dumps({"bot_id": self.bot_id, "market": market.upper(), "ts": now})
        if current == self.bot_id:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(payload)
            return True
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return self.owner(market, now) == self.bot_id
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        return True

    def release(self, market: str) -> bool:
        path = self._path(market)
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return False
        if data.get("bot_id") != self.bot_id:
            return False
        try:
            os.remove(path)
        except OSError:
            return False
        return True


# ---------------------------------------------------------------------------
# Position lifecycle
# ---------------------------------------------------------------------------

@dataclass
class TrackedPosition:
    market: str
    side: Side
    size: float
    entry: float
    initial_stop: float
    opened_at: float
    stop: float = 0.0
    best: float = 0.0
    breakeven_active: bool = False
    profit_lock_active: bool = False
    trailing_active: bool = False
    entry_maker: bool = True

    def __post_init__(self) -> None:
        if self.stop == 0.0:
            self.stop = self.initial_stop
        if self.best == 0.0:
            self.best = self.entry

    @property
    def r_distance(self) -> float:
        return abs(self.entry - self.initial_stop) or self.entry * 0.002

    def unrealized(self, price: float) -> float:
        return signed_move(self.side, self.entry, price) * self.size


@dataclass
class ExitConfig:
    maker_fee: float = 0.0001
    taker_fee: float = 0.00035
    breakeven_trigger_r: float = 0.5
    profit_lock_trigger_r: float = 0.8
    breakeven_buffer_frac: float = 0.0001
    profit_lock_net: float = 0.02
    trail_activate_net: float = 0.10
    trail_lock_net: float = 0.03
    trail_distance_r: float = 0.8
    time_stop_s: float = 2700.0  # 45 minutes
    stop_market_gap_frac: float = 0.0005


class PositionTracker:
    """Updates stops and decides exits for one position at a time."""

    PROTECTIVE_REASONS = frozenset({"stop_loss", "breakeven_stop", "trailing_stop", "equity_floor"})
    MAKER_EXIT_REASONS = frozenset({"time_stop", "take_profit", "stale_exit"})

    def __init__(self, config: Optional[ExitConfig] = None) -> None:
        self.cfg = config or ExitConfig()

    def net_pnl(self, pos: TrackedPosition, price: float, exit_maker: bool = False) -> float:
        gross = pos.unrealized(price)
        entry_fee = self.cfg.maker_fee if pos.entry_maker else self.cfg.taker_fee
        exit_fee = self.cfg.maker_fee if exit_maker else self.cfg.taker_fee
        return gross - pos.size * pos.entry * entry_fee - pos.size * price * exit_fee

    def _lock_price(self, pos: TrackedPosition, lock_net: float) -> float:
        c = self.cfg
        entry_fee = c.maker_fee if pos.entry_maker else c.taker_fee
        offset = pos.entry * (entry_fee + c.taker_fee + c.breakeven_buffer_frac) + lock_net / pos.size
        return pos.entry + offset if pos.side == "long" else pos.entry - offset

    @staticmethod
    def _tighten(pos: TrackedPosition, target: float) -> bool:
        """Move the stop to ``target`` only if it reduces risk."""
        if pos.side == "long" and target > pos.stop:
            pos.stop = target
            return True
        if pos.side == "short" and target < pos.stop:
            pos.stop = target
            return True
        return False

    def update_best(self, pos: TrackedPosition, price: float) -> None:
        if pos.side == "long":
            pos.best = max(pos.best, price)
        else:
            pos.best = min(pos.best, price)

    def apply_breakeven_steps(self, pos: TrackedPosition, price: float) -> bool:
        """0.5R -> fee-aware breakeven; 0.8R -> small locked net profit."""
        if pos.trailing_active or pos.size <= 0:
            return False
        fav = signed_move(pos.side, pos.entry, pos.best)
        r = pos.r_distance
        if fav + 1e-12 < self.cfg.breakeven_trigger_r * r:
            return False
        lock = self.cfg.profit_lock_net if fav + 1e-12 >= self.cfg.profit_lock_trigger_r * r else 0.0
        target = self._lock_price(pos, lock)
        gap = pos.entry * self.cfg.stop_market_gap_frac
        if pos.side == "long":
            target = min(target, price - gap)
        else:
            target = max(target, price + gap)
        moved = self._tighten(pos, target)
        if moved:
            pos.breakeven_active = True
            if lock > 0:
                pos.profit_lock_active = True
        return moved

    def apply_trailing(self, pos: TrackedPosition, price: float) -> bool:
        """Once net profit reaches ``trail_activate_net``, lock ``trail_lock_net``
        and trail ``trail_distance_r`` x R behind the best price."""
        if pos.size <= 0:
            return False
        if not pos.trailing_active and self.net_pnl(pos, price) < self.cfg.trail_activate_net:
            return False
        lock_off_price = self._lock_price(pos, self.cfg.trail_lock_net)
        trail = self.cfg.trail_distance_r * pos.r_distance
        if pos.side == "long":
            target = max(lock_off_price, pos.best - trail)
        else:
            target = min(lock_off_price, pos.best + trail)
        moved = self._tighten(pos, target)
        pos.trailing_active = True
        return moved

    def time_stop_due(self, pos: TrackedPosition, price: float, now: float) -> bool:
        """True only for a stagnant or losing position past the timer. A position
        in profit, or with breakeven / trailing active, is never time-stopped."""
        if now - pos.opened_at <= self.cfg.time_stop_s:
            return False
        gain = signed_move(pos.side, pos.entry, price)
        if pos.trailing_active or pos.breakeven_active or gain > 0:
            return False
        if self.net_pnl(pos, price) >= self.cfg.trail_activate_net:
            return False
        return True

    def on_price(self, pos: TrackedPosition, price: float, now: float,
                 take_profit: Optional[float] = None) -> Optional[str]:
        """Advance the position by one price tick and return an exit reason or None."""
        self.update_best(pos, price)
        self.apply_breakeven_steps(pos, price)
        self.apply_trailing(pos, price)
        if pos.side == "long" and price <= pos.stop:
            return self._stop_reason(pos)
        if pos.side == "short" and price >= pos.stop:
            return self._stop_reason(pos)
        if take_profit is not None:
            if (pos.side == "long" and price >= take_profit) or (pos.side == "short" and price <= take_profit):
                return "take_profit"
        if self.time_stop_due(pos, price, now):
            return "time_stop"
        return None

    @staticmethod
    def _stop_reason(pos: TrackedPosition) -> str:
        if pos.trailing_active:
            return "trailing_stop"
        if pos.breakeven_active:
            return "breakeven_stop"
        return "stop_loss"
