"""Strategy engines built on the indicator, risk, execution and accounting modules.

Each strategy consumes ticks ``(now, bid, ask)`` and emits structured telemetry
dictionaries. Strategies never talk to a network: they drive an
:class:`~rise_maker_agent.execution.ExchangeClient`, which in dry-run mode is
the offline :class:`~rise_maker_agent.execution.PaperExchangeClient`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from .accounting import FillReconciler, PnLLedger, Settlement
from .execution import Order, OrderRouter, PaperExchangeClient
from .indicators import AntiChaseFilter, TrendFilter5m, VolumeCandle
from .risk import (
    EquityFloorGuard,
    MarketCollisionGuard,
    PositionTracker,
    ProtectedMarketGuard,
    TrackedPosition,
    signed_move,
)

Side = str


def bps_change(new: float, old: float) -> float:
    return (new / old - 1.0) * 10_000.0 if old else 0.0


class MinuteBars:
    """Aggregates ticks into 1-minute closes (last price of each minute)."""

    def __init__(self) -> None:
        self.closes: dict[int, float] = {}

    def update(self, now: float, price: float) -> None:
        self.closes[int(now // 60)] = price

    def series(self) -> list[float]:
        return [self.closes[k] for k in sorted(self.closes)]


@dataclass
class StrategyContext:
    client: PaperExchangeClient
    router: OrderRouter
    market_guard: ProtectedMarketGuard
    equity_guard: Optional[EquityFloorGuard] = None
    collision_guard: Optional[MarketCollisionGuard] = None
    reconciler: FillReconciler = field(default_factory=lambda: FillReconciler(sleep=lambda _s: None))


class BaseStrategy:
    name = "base"

    def __init__(self, ctx: StrategyContext, market: str, bankroll: float) -> None:
        self.ctx = ctx
        self.market = ctx.market_guard.check(market)
        self.ledger = PnLLedger(bankroll)
        self.events: list[dict] = []

    def emit(self, now: float, event: str, **data: object) -> dict:
        rec = {"t": round(now, 3), "strategy": self.name, "market": self.market, "event": event, **data}
        self.events.append(rec)
        return rec

    def entries_allowed(self, equity: Optional[float]) -> bool:
        if self.ctx.equity_guard is None or equity is None:
            return True
        return self.ctx.equity_guard.evaluate(equity).entries_allowed

    def lock_market(self, now: float) -> bool:
        g = self.ctx.collision_guard
        return True if g is None else g.acquire(self.market, now)

    def unlock_market(self) -> None:
        if self.ctx.collision_guard is not None:
            self.ctx.collision_guard.release(self.market)

    def settle(self, side: Side, size: float, entry: float, exit_px: Optional[float],
               order_ids: Sequence[str], exit_maker: bool, reason: str, now: float) -> Settlement:
        fills = self.ctx.reconciler.fetch_own_fills(
            lambda: self.ctx.client.trade_history(), self.market, order_ids, side, size)  # type: ignore[arg-type]
        res = self.ctx.reconciler.settle(side, size, entry, exit_px, fills, exit_maker=exit_maker)  # type: ignore[arg-type]
        self.ledger.record(res, reason=reason, side=side, size=size)
        self.emit(now, "closed", reason=reason, side=side, size=round(size, 8), entry=round(entry, 6),
                  exit=res.exit_price, net=round(res.net, 6), gross=round(res.gross, 6),
                  fee=round(res.fee, 6), source=res.source, bankroll=round(self.ledger.bankroll, 6))
        self.unlock_market()
        return res


# ---------------------------------------------------------------------------
# 1m anti-chase maker scalper
# ---------------------------------------------------------------------------

@dataclass
class ScalperConfig:
    momentum_bps: float = 3.0
    lookback_s: float = 60.0
    tp_bps: float = 10.0
    sl_bps: float = 30.0
    notional_fraction: float = 1.0
    leverage: float = 1.0
    cooldown_s: float = 10.0


class MakerScalperStrategy(BaseStrategy):
    """1-minute momentum scalper with an RSI + Bollinger anti-chase filter on new
    entries, a Post-Only take-profit and a hard stop-loss."""

    name = "maker_scalper"

    def __init__(self, ctx: StrategyContext, market: str, bankroll: float,
                 config: Optional[ScalperConfig] = None, anti_chase: Optional[AntiChaseFilter] = None) -> None:
        super().__init__(ctx, market, bankroll)
        self.cfg = config or ScalperConfig()
        self.filter = anti_chase or AntiChaseFilter()
        self.bars = MinuteBars()
        self.samples: list[tuple[float, float]] = []
        self.entry_order: Optional[Order] = None
        self.entry_side: Optional[Side] = None
        self.tp_order: Optional[Order] = None
        self.position: Optional[dict] = None
        self.cooldown_until = 0.0
        self._last_block: Optional[str] = None

    def _momentum(self, now: float, mid: float) -> Optional[Side]:
        past = [px for t, px in self.samples if t <= now - self.cfg.lookback_s]
        if not past:
            return None
        chg = bps_change(mid, past[-1])
        if chg >= self.cfg.momentum_bps:
            return "long"
        if chg <= -self.cfg.momentum_bps:
            return "short"
        return None

    def on_tick(self, now: float, bid: float, ask: float, equity: Optional[float] = None) -> None:
        mid = (bid + ask) / 2
        self.samples.append((now, mid))
        self.samples = [(t, p) for t, p in self.samples if t >= now - 15 * 60]
        self.bars.update(now, mid)
        client = self.ctx.client

        if self.position is not None:
            self._manage_position(now, bid, ask)
            return

        if self.entry_order is not None:
            live = client.get_order(self.entry_order.order_id)
            if live and live.filled > 0:
                self._on_entry_filled(now, live)
                return
            res = self.ctx.router.manage_entry(self.entry_order, now)
            if res.route == "cancelled":
                self.emit(now, "entry_cancelled", detail=res.events[0] if res.events else "")
                self.entry_order = None
                self.unlock_market()
            return

        if now < self.cooldown_until or not self.entries_allowed(equity):
            return
        side = self._momentum(now, mid)
        if side is None:
            return
        decision = self.filter.check(side, self.bars.series(), mid)  # type: ignore[arg-type]
        if not decision.allowed:
            if side != self._last_block:
                self.emit(now, "entry_blocked", side=side, reason=decision.reason)
            self._last_block = side
            return
        self._last_block = None
        if not self.lock_market(now):
            self.emit(now, "entry_blocked", side=side, reason="market locked by another bot")
            return
        size = self.ledger.bankroll * self.cfg.notional_fraction * self.cfg.leverage / mid
        res = self.ctx.router.place_maker_entry(self.market, side, size, now)  # type: ignore[arg-type]
        self.emit(now, "entry_placed", side=side, route=res.route, detail=res.events[-1])
        if res.order is None:
            self.unlock_market()
            return
        self.entry_order, self.entry_side = res.order, side
        live = client.get_order(res.order.order_id)
        if live and live.filled > 0:
            self._on_entry_filled(now, live)

    def _on_entry_filled(self, now: float, order: Order) -> None:
        side = self.entry_side or "long"
        size, entry = order.filled, order.price
        sgn = 1 if side == "long" else -1
        tp = entry * (1 + sgn * self.cfg.tp_bps / 10_000)
        sl = entry * (1 - sgn * self.cfg.sl_bps / 10_000)
        self.position = {"side": side, "size": size, "entry": entry, "tp": tp, "sl": sl,
                         "order_ids": [order.order_id]}
        self.entry_order = None
        res = self.ctx.router.place_maker_exit(self.market, side, size, now, "take_profit", price=tp)  # type: ignore[arg-type]
        self.tp_order = res.order
        if self.tp_order:
            self.position["order_ids"].append(self.tp_order.order_id)
        self.emit(now, "opened", side=side, size=round(size, 8), entry=entry, tp=round(tp, 6), sl=round(sl, 6))

    def _manage_position(self, now: float, bid: float, ask: float) -> None:
        pos = self.position
        assert pos is not None
        client = self.ctx.client
        tp = client.get_order(self.tp_order.order_id) if self.tp_order else None
        if tp and tp.status == "filled":
            self.settle(pos["side"], pos["size"], pos["entry"], tp.price, pos["order_ids"], True, "take_profit", now)
            self._reset(now)
            return
        px = bid if pos["side"] == "long" else ask
        if signed_move(pos["side"], pos["entry"], px) <= -pos["entry"] * self.cfg.sl_bps / 10_000:  # type: ignore[arg-type]
            if self.tp_order:
                client.cancel(self.tp_order.order_id)
            res = self.ctx.router.place_ioc_exit(self.market, pos["side"], pos["size"], now, "stop_loss")
            if res.order:
                pos["order_ids"].append(res.order.order_id)
            exit_px = res.order.price if res.order else px
            self.settle(pos["side"], pos["size"], pos["entry"], exit_px, pos["order_ids"], False, "stop_loss", now)
            self._reset(now)

    def _reset(self, now: float) -> None:
        self.position = None
        self.tp_order = None
        self.cooldown_until = now + self.cfg.cooldown_s


# ---------------------------------------------------------------------------
# 3-tranche resilient maker
# ---------------------------------------------------------------------------

@dataclass
class TrancheConfig:
    max_tranches: int = 3
    tranche_fraction: float = 0.27
    add_trigger_bps: dict = field(default_factory=lambda: {2: 25.0, 3: 55.0})
    tp_bps: float = 10.0
    sl_bps: float = 120.0
    momentum_bps: float = 3.0
    lookback_s: float = 60.0
    leverage: float = 1.0
    cooldown_s: float = 10.0


class ResilientTrancheStrategy(BaseStrategy):
    """Staged entry: tranche 1 on momentum, tranches 2 and 3 added on adverse
    drawdowns. Take-profit and hard stop are measured from the blended average."""

    name = "resilient_tranche"

    def __init__(self, ctx: StrategyContext, market: str, bankroll: float,
                 config: Optional[TrancheConfig] = None, anti_chase: Optional[AntiChaseFilter] = None) -> None:
        super().__init__(ctx, market, bankroll)
        self.cfg = config or TrancheConfig()
        self.filter = anti_chase or AntiChaseFilter()
        self.bars = MinuteBars()
        self.samples: list[tuple[float, float]] = []
        self.pending: Optional[Order] = None
        self.pending_tranche = 0
        self.side: Optional[Side] = None
        self.fills: list[tuple[float, float]] = []  # (size, price)
        self.first_entry: Optional[float] = None
        self.tp_order: Optional[Order] = None
        self.order_ids: list[str] = []
        self.cooldown_until = 0.0
        self._last_block: Optional[str] = None

    @property
    def filled_tranches(self) -> int:
        return len(self.fills)

    def blended(self) -> tuple[float, float]:
        total = sum(s for s, _ in self.fills)
        if total <= 0:
            return 0.0, 0.0
        return total, sum(s * p for s, p in self.fills) / total

    def next_add(self, price: float) -> Optional[int]:
        nxt = self.filled_tranches + 1
        if nxt > self.cfg.max_tranches or nxt not in self.cfg.add_trigger_bps or self.first_entry is None or self.side is None:
            return None
        adverse = -bps_change(price, self.first_entry) if self.side == "long" else bps_change(price, self.first_entry)
        return nxt if adverse >= self.cfg.add_trigger_bps[nxt] - 1e-9 else None

    def _tranche_size(self, price: float) -> float:
        return self.ledger.bankroll * self.cfg.tranche_fraction * self.cfg.leverage / price

    def on_tick(self, now: float, bid: float, ask: float, equity: Optional[float] = None) -> None:
        mid = (bid + ask) / 2
        self.samples.append((now, mid))
        self.samples = [(t, p) for t, p in self.samples if t >= now - 15 * 60]
        self.bars.update(now, mid)
        client = self.ctx.client

        if self.pending is not None:
            live = client.get_order(self.pending.order_id)
            if live and live.status == "filled":
                self._on_tranche_filled(now, live)
            elif live and live.status == "open":
                res = self.ctx.router.manage_entry(live, now)
                if res.route == "cancelled":
                    self.emit(now, "tranche_cancelled", tranche=self.pending_tranche)
                    self.pending = None
                    if self.filled_tranches == 0:
                        self.unlock_market()
            return

        if self.filled_tranches > 0:
            self._manage_position(now, bid, ask)
            return

        if now < self.cooldown_until or not self.entries_allowed(equity):
            return
        past = [px for t, px in self.samples if t <= now - self.cfg.lookback_s]
        if not past:
            return
        chg = bps_change(mid, past[-1])
        side: Optional[Side] = "long" if chg >= self.cfg.momentum_bps else "short" if chg <= -self.cfg.momentum_bps else None
        if side is None:
            return
        decision = self.filter.check(side, self.bars.series(), mid)  # type: ignore[arg-type]
        if not decision.allowed:
            if side != self._last_block:
                self.emit(now, "entry_blocked", side=side, reason=decision.reason)
            self._last_block = side
            return
        self._last_block = None
        if not self.lock_market(now):
            self.emit(now, "entry_blocked", side=side, reason="market locked by another bot")
            return
        self.side = side
        self._place_tranche(now, 1, mid)

    def _place_tranche(self, now: float, tranche: int, mid: float) -> None:
        res = self.ctx.router.place_maker_entry(self.market, self.side, self._tranche_size(mid), now)  # type: ignore[arg-type]
        self.emit(now, "tranche_placed", tranche=tranche, side=self.side, route=res.route)
        if res.order is None:
            if tranche == 1:
                self.unlock_market()
            return
        self.pending, self.pending_tranche = res.order, tranche
        self.order_ids.append(res.order.order_id)
        live = self.ctx.client.get_order(res.order.order_id)
        if live and live.status == "filled":
            self._on_tranche_filled(now, live)

    def _on_tranche_filled(self, now: float, order: Order) -> None:
        self.fills.append((order.filled, order.price))
        if self.first_entry is None:
            self.first_entry = order.price
        self.pending = None
        size, avg = self.blended()
        self._sync_tp(now)
        self.emit(now, "tranche_filled", tranche=self.filled_tranches, price=order.price,
                  blended=round(avg, 6), size=round(size, 8))

    def _sync_tp(self, now: float) -> None:
        size, avg = self.blended()
        if self.tp_order is not None:
            self.ctx.client.cancel(self.tp_order.order_id)
        sgn = 1 if self.side == "long" else -1
        tp = avg * (1 + sgn * self.cfg.tp_bps / 10_000)
        res = self.ctx.router.place_maker_exit(self.market, self.side, size, now, "take_profit", price=tp)  # type: ignore[arg-type]
        self.tp_order = res.order
        if res.order:
            self.order_ids.append(res.order.order_id)

    def _manage_position(self, now: float, bid: float, ask: float) -> None:
        tp = self.ctx.client.get_order(self.tp_order.order_id) if self.tp_order else None
        size, avg = self.blended()
        if tp and tp.status == "filled":
            self.settle(self.side or "long", size, avg, tp.price, self.order_ids, True, "take_profit", now)
            self._reset(now)
            return
        px = bid if self.side == "long" else ask
        adverse = -bps_change(px, avg) if self.side == "long" else bps_change(px, avg)
        if adverse >= self.cfg.sl_bps:
            if self.tp_order:
                self.ctx.client.cancel(self.tp_order.order_id)
            res = self.ctx.router.place_ioc_exit(self.market, self.side or "long", size, now, "stop_loss")
            if res.order:
                self.order_ids.append(res.order.order_id)
            self.settle(self.side or "long", size, avg, res.order.price if res.order else px,
                        self.order_ids, False, "stop_loss", now)
            self._reset(now)
            return
        nxt = self.next_add(px)
        if nxt is not None:
            self._place_tranche(now, nxt, px)

    def _reset(self, now: float) -> None:
        self.fills = []
        self.first_entry = None
        self.tp_order = None
        self.order_ids = []
        self.side = None
        self.cooldown_until = now + self.cfg.cooldown_s


# ---------------------------------------------------------------------------
# 5m trend & breakout
# ---------------------------------------------------------------------------

@dataclass
class TrendConfig:
    breakout_lookback: int = 12
    stop_frac: float = 0.004
    tp_r: float = 1.4
    risk_fraction: float = 0.5
    leverage: float = 1.0


class TrendBreakoutStrategy(BaseStrategy):
    """5-minute breakout engine gated by the ADX chop filter and VWAP alignment,
    with Post-Only entries and the breakeven / profit-lock / trailing / smart
    time-stop lifecycle from :class:`PositionTracker`."""

    name = "trend_breakout"

    def __init__(self, ctx: StrategyContext, market: str, bankroll: float,
                 config: Optional[TrendConfig] = None, trend_filter: Optional[TrendFilter5m] = None,
                 tracker: Optional[PositionTracker] = None) -> None:
        super().__init__(ctx, market, bankroll)
        self.cfg = config or TrendConfig()
        self.filter = trend_filter or TrendFilter5m()
        self.tracker = tracker or PositionTracker()
        self.candles: list[VolumeCandle] = []
        self.entry_order: Optional[Order] = None
        self.entry_side: Optional[Side] = None
        self.position: Optional[TrackedPosition] = None
        self.order_ids: list[str] = []
        self.maker_exit: Optional[Order] = None
        self.maker_exit_reason: Optional[str] = None

    def on_candle(self, candle: VolumeCandle) -> None:
        self.candles.append(tuple(float(x) for x in candle))  # type: ignore[arg-type]

    def breakout_signal(self) -> Optional[Side]:
        n = self.cfg.breakout_lookback
        if len(self.candles) < n + 1:
            return None
        prior = self.candles[-n - 1 : -1]
        close = self.candles[-1][2]
        if close > max(c[0] for c in prior):
            return "long"
        if close < min(c[1] for c in prior):
            return "short"
        return None

    def on_tick(self, now: float, bid: float, ask: float, equity: Optional[float] = None,
                new_candle: bool = False) -> None:
        client = self.ctx.client
        mid = (bid + ask) / 2

        if self.position is not None:
            self._manage(now, bid, ask)
            return

        if self.entry_order is not None:
            live = client.get_order(self.entry_order.order_id)
            if live and live.filled > 0:
                self._on_filled(now, live)
                return
            if self.ctx.router.manage_entry(self.entry_order, now).route == "cancelled":
                self.emit(now, "entry_cancelled")
                self.entry_order = None
                self.unlock_market()
            return

        if not new_candle or not self.entries_allowed(equity):
            return
        side = self.breakout_signal()
        if side is None:
            return
        decision = self.filter.check(side, self.candles)  # type: ignore[arg-type]
        if not decision.allowed:
            self.emit(now, "entry_blocked", side=side, reason=decision.reason)
            return
        if not self.lock_market(now):
            self.emit(now, "entry_blocked", side=side, reason="market locked by another bot")
            return
        size = self.ledger.bankroll * self.cfg.risk_fraction * self.cfg.leverage / mid
        res = self.ctx.router.place_maker_entry(self.market, side, size, now)  # type: ignore[arg-type]
        self.emit(now, "entry_placed", side=side, route=res.route, filter=decision.reason)
        if res.order is None:
            self.unlock_market()
            return
        self.entry_order, self.entry_side = res.order, side
        self.order_ids = [res.order.order_id]
        live = client.get_order(res.order.order_id)
        if live and live.filled > 0:
            self._on_filled(now, live)

    def _on_filled(self, now: float, order: Order) -> None:
        side = self.entry_side or "long"
        sgn = 1 if side == "long" else -1
        stop = order.price * (1 - sgn * self.cfg.stop_frac)
        self.position = TrackedPosition(self.market, side, order.filled, order.price, stop, now)  # type: ignore[arg-type]
        self.entry_order = None
        self.emit(now, "opened", side=side, size=round(order.filled, 8), entry=order.price, stop=round(stop, 6))

    def _manage(self, now: float, bid: float, ask: float) -> None:
        pos = self.position
        assert pos is not None
        client = self.ctx.client
        if self.maker_exit is not None:
            live = client.get_order(self.maker_exit.order_id)
            if live and live.status == "filled":
                self._close(now, live.price, True, self.maker_exit_reason or "time_stop")
                return
            if live and live.status == "open":
                res = self.ctx.router.manage_maker_exit(live, now)
                if res.route in ("requoted", "ioc_fallback") and res.order is not None:
                    self.order_ids.append(res.order.order_id)
                    if res.route == "ioc_fallback":
                        self.emit(now, "exit_fallback", detail=res.events[0])
                        self._close(now, res.order.price, False, self.maker_exit_reason or "time_stop")
                        return
                    self.maker_exit = res.order
            px = bid if pos.side == "long" else ask
            if (pos.side == "long" and px <= pos.stop) or (pos.side == "short" and px >= pos.stop):
                if self.maker_exit:
                    client.cancel(self.maker_exit.order_id)
                self.maker_exit = None
                self._protective_close(now, PositionTracker._stop_reason(pos))
            return

        px = bid if pos.side == "long" else ask
        before = pos.stop
        tp = pos.entry + (1 if pos.side == "long" else -1) * self.cfg.tp_r * pos.r_distance
        reason = self.tracker.on_price(pos, px, now, take_profit=tp)
        if pos.stop != before:
            self.emit(now, "stop_moved", stop=round(pos.stop, 6), breakeven=pos.breakeven_active,
                      profit_lock=pos.profit_lock_active, trailing=pos.trailing_active)
        if reason is None:
            return
        if reason in PositionTracker.PROTECTIVE_REASONS:
            self._protective_close(now, reason)
        else:
            res = self.ctx.router.exit(self.market, pos.side, pos.size, now, reason)
            self.maker_exit, self.maker_exit_reason = res.order, reason
            if res.order:
                self.order_ids.append(res.order.order_id)
            self.emit(now, "maker_exit_placed", reason=reason)
            if res.order and res.order.status == "filled":
                self._close(now, res.order.price, True, reason)

    def _protective_close(self, now: float, reason: str) -> None:
        pos = self.position
        assert pos is not None
        res = self.ctx.router.place_ioc_exit(self.market, pos.side, pos.size, now, reason)
        if res.order:
            self.order_ids.append(res.order.order_id)
        self._close(now, res.order.price if res.order else pos.entry, False, reason)

    def _close(self, now: float, exit_px: float, exit_maker: bool, reason: str) -> None:
        pos = self.position
        assert pos is not None
        self.settle(pos.side, pos.size, pos.entry, exit_px, self.order_ids, exit_maker, reason, now)
        self.position = None
        self.maker_exit = None
        self.maker_exit_reason = None
        self.order_ids = []
