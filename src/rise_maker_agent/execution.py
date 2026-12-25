"""Order routing and an offline paper exchange.

Routing policy
--------------
* Entries are always **Post-Only** maker limit orders. If the order would
  cross the book it is requoted passively; if it is still unfilled after
  ``entry_timeout_s`` it is cancelled and never chased with a taker order.
* Non-emergency exits (``time_stop``, ``take_profit``, ``stale_exit``) are
  Post-Only reduce-only orders, requoted up to ``max_exit_requotes`` times,
  then fall back to IOC.
* Protective exits (``stop_loss``, ``breakeven_stop``, ``trailing_stop``,
  ``equity_floor``) go out immediately as IOC so risk control is never delayed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Optional, Protocol

Side = Literal["long", "short"]
OrderSide = Literal["BUY", "SELL"]

PROTECTIVE_REASONS = frozenset({"stop_loss", "breakeven_stop", "trailing_stop", "equity_floor"})
MAKER_EXIT_REASONS = frozenset({"time_stop", "take_profit", "stale_exit"})


def order_side_for(position_side: Side, closing: bool) -> OrderSide:
    if position_side == "long":
        return "SELL" if closing else "BUY"
    if position_side == "short":
        return "BUY" if closing else "SELL"
    raise ValueError(f"unknown side {position_side!r}")


def round_to_tick(price: float, tick: float, up: bool) -> float:
    import math

    steps = price / tick
    n = math.ceil(steps - 1e-9) if up else math.floor(steps + 1e-9)
    return round(n * tick, 10)


def passive_price(order_side: OrderSide, bid: float, ask: float, tick: float) -> float:
    """Join the near touch without crossing: BUY at bid, SELL at ask."""
    return round_to_tick(bid, tick, up=False) if order_side == "BUY" else round_to_tick(ask, tick, up=True)


def would_cross(order_side: OrderSide, price: float, bid: float, ask: float) -> bool:
    return price >= ask if order_side == "BUY" else price <= bid


@dataclass
class Order:
    order_id: str
    market: str
    order_side: OrderSide
    size: float
    price: float
    post_only: bool
    reduce_only: bool
    tif: Literal["GTC", "IOC"]
    placed_at: float
    filled: float = 0.0
    status: Literal["open", "filled", "cancelled", "rejected"] = "open"
    requotes: int = 0
    reason: str = "entry"

    @property
    def remaining(self) -> float:
        return max(0.0, self.size - self.filled)


@dataclass
class Fill:
    order_id: str
    market: str
    side: OrderSide
    size: float
    price: float
    fee: float
    maker: bool
    realized_pnl: float
    time: float


class ExchangeClient(Protocol):
    def best_bid_ask(self, market: str) -> tuple[float, float]: ...
    def place_limit(self, market: str, order_side: OrderSide, size: float, price: float, *,
                    post_only: bool, reduce_only: bool, tif: str, now: float) -> Order: ...
    def cancel(self, order_id: str) -> bool: ...
    def get_order(self, order_id: str) -> Optional[Order]: ...


# ---------------------------------------------------------------------------
# Paper exchange
# ---------------------------------------------------------------------------

@dataclass
class _PaperPosition:
    size: float = 0.0  # signed: >0 long, <0 short
    entry: float = 0.0


class PaperExchangeClient:
    """Deterministic offline exchange for dry-runs and tests. No network.

    Resting orders fill when the opposite touch trades through their price.
    Each fill's ``realized_pnl`` is already net of that fill's own fee, which
    mirrors the accounting convention the reconciler expects.
    """

    def __init__(self, maker_fee: float = 0.0001, taker_fee: float = 0.00035) -> None:
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self.books: dict[str, tuple[float, float]] = {}
        self.orders: dict[str, Order] = {}
        self.fills: list[Fill] = []
        self.positions: dict[str, _PaperPosition] = {}
        self._seq = 0
        self.now = 0.0

    # -- market data --------------------------------------------------------
    def set_book(self, market: str, bid: float, ask: float, now: Optional[float] = None) -> None:
        if bid <= 0 or ask <= 0 or bid >= ask:
            raise ValueError("invalid book")
        self.books[market] = (bid, ask)
        if now is not None:
            self.now = now
        self._match_resting(market)

    def best_bid_ask(self, market: str) -> tuple[float, float]:
        return self.books[market]

    def position_size(self, market: str) -> float:
        return self.positions.get(market, _PaperPosition()).size

    # -- orders -------------------------------------------------------------
    def place_limit(self, market: str, order_side: OrderSide, size: float, price: float, *,
                    post_only: bool, reduce_only: bool, tif: str, now: float) -> Order:
        self._seq += 1
        order = Order(f"paper-{self._seq}", market, order_side, float(size), float(price),
                      post_only, reduce_only, tif, now)  # type: ignore[arg-type]
        self.orders[order.order_id] = order
        bid, ask = self.books[market]
        if would_cross(order_side, price, bid, ask):
            if post_only:
                order.status = "rejected"
                return order
            px = ask if order_side == "BUY" else bid
            self._fill(order, order.remaining, px, maker=False, now=now)
            return order
        if tif == "IOC":
            order.status = "cancelled"
            return order
        return order

    def cancel(self, order_id: str) -> bool:
        order = self.orders.get(order_id)
        if order is None or order.status != "open":
            return False
        order.status = "cancelled"
        return True

    def get_order(self, order_id: str) -> Optional[Order]:
        return self.orders.get(order_id)

    def trade_history(self, market: Optional[str] = None) -> list[dict]:
        rows = []
        for f in self.fills:
            if market is not None and f.market != market:
                continue
            rows.append({
                "order_id": f.order_id,
                "market": f.market,
                "side": f.side,
                "size": f.size,
                "price": f.price,
                "fee": f.fee,
                "realized_pnl": f.realized_pnl,
                "time": f.time,
            })
        return rows

    def _match_resting(self, market: str) -> None:
        bid, ask = self.books[market]
        for order in list(self.orders.values()):
            if order.market != market or order.status != "open":
                continue
            if order.order_side == "BUY" and ask <= order.price:
                self._fill(order, order.remaining, order.price, maker=True, now=self.now)
            elif order.order_side == "SELL" and bid >= order.price:
                self._fill(order, order.remaining, order.price, maker=True, now=self.now)

    def _fill(self, order: Order, size: float, price: float, maker: bool, now: float) -> None:
        if size <= 0:
            return
        if order.reduce_only:
            pos = self.positions.get(order.market)
            held = abs(pos.size) if pos else 0.0
            size = min(size, held)
            if size <= 0:
                order.status = "cancelled"
                return
        fee_rate = self.maker_fee if maker else self.taker_fee
        fee = size * price * fee_rate
        gross = self._apply_position(order.market, order.order_side, size, price)
        self.fills.append(Fill(order.order_id, order.market, order.order_side, size, price, fee, maker, gross - fee, now))
        order.filled += size
        if order.remaining <= 1e-12:
            order.status = "filled"

    def _apply_position(self, market: str, order_side: OrderSide, size: float, price: float) -> float:
        pos = self.positions.setdefault(market, _PaperPosition())
        signed = size if order_side == "BUY" else -size
        if pos.size == 0 or (pos.size > 0) == (signed > 0):
            new_size = pos.size + signed
            pos.entry = (abs(pos.size) * pos.entry + size * price) / abs(new_size)
            pos.size = new_size
            return 0.0
        closing = min(size, abs(pos.size))
        gross = (price - pos.entry) * closing if pos.size > 0 else (pos.entry - price) * closing
        pos.size += signed
        if abs(pos.size) <= 1e-12:
            pos.size = 0.0
            pos.entry = 0.0
        elif (pos.size > 0) != ((pos.size - signed) > 0):
            pos.entry = price
        return gross


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

@dataclass
class RouterConfig:
    tick: float = 0.1
    entry_timeout_s: float = 8.0
    max_entry_requotes: int = 2
    exit_requote_s: float = 5.0
    max_exit_requotes: int = 2


@dataclass
class RouteResult:
    order: Optional[Order]
    route: str
    events: list[str] = field(default_factory=list)


class OrderRouter:
    def __init__(self, client: ExchangeClient, config: Optional[RouterConfig] = None,
                 market_guard: Optional[Callable[[str], str]] = None) -> None:
        self.client = client
        self.cfg = config or RouterConfig()
        self.market_guard = market_guard

    def _guard(self, market: str) -> None:
        if self.market_guard is not None:
            self.market_guard(market)

    def place_maker_entry(self, market: str, side: Side, size: float, now: float) -> RouteResult:
        self._guard(market)
        bid, ask = self.client.best_bid_ask(market)
        oside = order_side_for(side, closing=False)
        px = passive_price(oside, bid, ask, self.cfg.tick)
        order = self.client.place_limit(market, oside, size, px, post_only=True, reduce_only=False, tif="GTC", now=now)
        events = [f"post-only entry {oside} {size:g} @ {px:g} -> {order.status}"]
        requotes = 0
        while order.status == "rejected" and requotes < self.cfg.max_entry_requotes:
            requotes += 1
            bid, ask = self.client.best_bid_ask(market)
            px = passive_price(oside, bid, ask, self.cfg.tick)
            if oside == "BUY":
                px = round_to_tick(px - requotes * self.cfg.tick, self.cfg.tick, up=False)
            else:
                px = round_to_tick(px + requotes * self.cfg.tick, self.cfg.tick, up=True)
            order = self.client.place_limit(market, oside, size, px, post_only=True, reduce_only=False, tif="GTC", now=now)
            order.requotes = requotes
            events.append(f"requote #{requotes} @ {px:g} -> {order.status}")
        if order.status == "rejected":
            events.append("entry abandoned: post-only rejected, no taker chase")
            return RouteResult(None, "abandoned", events)
        return RouteResult(order, "post_only", events)

    def manage_entry(self, order: Order, now: float) -> RouteResult:
        """Cancel an unfilled maker entry after the timeout. Never crosses."""
        live = self.client.get_order(order.order_id) or order
        if live.status != "open":
            return RouteResult(live, live.status, [])
        if now - live.placed_at >= self.cfg.entry_timeout_s:
            self.client.cancel(live.order_id)
            return RouteResult(live, "cancelled", [f"entry unfilled after {self.cfg.entry_timeout_s:g}s: cancelled, no taker chase"])
        return RouteResult(live, "resting", [])

    def place_maker_exit(self, market: str, side: Side, size: float, now: float, reason: str = "take_profit",
                         price: Optional[float] = None) -> RouteResult:
        self._guard(market)
        bid, ask = self.client.best_bid_ask(market)
        oside = order_side_for(side, closing=True)
        px = price if price is not None else passive_price(oside, bid, ask, self.cfg.tick)
        order = self.client.place_limit(market, oside, size, px, post_only=True, reduce_only=True, tif="GTC", now=now)
        order.reason = reason
        return RouteResult(order, "post_only", [f"post-only exit ({reason}) {oside} {size:g} @ {px:g} -> {order.status}"])

    def manage_maker_exit(self, order: Order, now: float) -> RouteResult:
        """Requote a resting non-emergency exit; IOC fallback after max requotes."""
        live = self.client.get_order(order.order_id) or order
        if live.status != "open":
            return RouteResult(live, live.status, [])
        if now - live.placed_at < self.cfg.exit_requote_s:
            return RouteResult(live, "resting", [])
        self.client.cancel(live.order_id)
        if live.requotes >= self.cfg.max_exit_requotes:
            res = self.place_ioc_exit(live.market, "long" if live.order_side == "SELL" else "short",
                                      live.remaining, now, reason=live.reason)
            res.events.insert(0, f"post-only exit unfilled after {live.requotes + 1} quotes: IOC fallback")
            res.route = "ioc_fallback"
            return res
        bid, ask = self.client.best_bid_ask(live.market)
        px = passive_price(live.order_side, bid, ask, self.cfg.tick)
        new = self.client.place_limit(live.market, live.order_side, live.remaining, px, post_only=True,
                                      reduce_only=True, tif="GTC", now=now)
        new.requotes = live.requotes + 1
        new.reason = live.reason
        return RouteResult(new, "requoted", [f"exit requote #{new.requotes} @ {px:g} -> {new.status}"])

    def place_ioc_exit(self, market: str, side: Side, size: float, now: float, reason: str) -> RouteResult:
        self._guard(market)
        bid, ask = self.client.best_bid_ask(market)
        oside = order_side_for(side, closing=True)
        # Cross the spread aggressively so the protective exit fills.
        px = bid if oside == "SELL" else ask
        order = self.client.place_limit(market, oside, size, px, post_only=False, reduce_only=True, tif="IOC", now=now)
        order.reason = reason
        return RouteResult(order, "ioc", [f"IOC protective exit ({reason}) {oside} {size:g} @ {px:g} -> {order.status}"])

    def exit(self, market: str, side: Side, size: float, now: float, reason: str) -> RouteResult:
        """Route an exit by reason: protective -> IOC, otherwise Post-Only maker."""
        if reason in PROTECTIVE_REASONS:
            return self.place_ioc_exit(market, side, size, now, reason)
        return self.place_maker_exit(market, side, size, now, reason)
