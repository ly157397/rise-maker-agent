"""Order-ID-scoped PnL and fee reconciliation.

Exchange convention assumed here: each fill's ``realized_pnl`` is **already net
of that fill's own fee**. An opening fill therefore reports ``-fee`` and a
closing fill reports the price PnL of the closed size minus its fee. The net
PnL of a trade is the sum of ``realized_pnl`` over the fills that belong to the
bot's own order IDs, and ``gross = net + fees``.

Two failure modes are guarded against:

* **Misattribution** - fills from other bots or manual trades on the same
  market are ignored because only the bot's own order IDs are matched.
* **Late indexing** - the exit fill may not be visible immediately after the
  close, so history is polled again a few times before falling back.
* **Divergence** - if the exchange-reported gross disagrees with the gross
  implied by entry/exit prices, the price-based figure is used and flagged.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable, Literal, Optional, Sequence

Side = Literal["long", "short"]


def _fnum(x: object) -> float:
    try:
        return float(x or 0)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def price_gross_pnl(side: Side, size: float, entry: float, exit_px: float) -> float:
    """Gross PnL implied by prices."""
    return (exit_px - entry) * size if side == "long" else (entry - exit_px) * size


def estimate_net_pnl(side: Side, size: float, entry: float, exit_px: float, *,
                     entry_maker: bool = True, exit_maker: bool = True,
                     maker_fee: float = 0.0001, taker_fee: float = 0.00035) -> float:
    gross = price_gross_pnl(side, size, entry, exit_px)
    fees = size * entry * (maker_fee if entry_maker else taker_fee)
    fees += size * exit_px * (maker_fee if exit_maker else taker_fee)
    return gross - fees


def select_own_fills(trades: Iterable[dict], market: str, order_ids: Iterable[str],
                     since: Optional[float] = None) -> list[dict]:
    """Fills on ``market`` whose ``order_id`` is one of the bot's own order IDs."""
    ids = {str(o) for o in (order_ids or []) if o}
    if not ids:
        return []
    out: list[dict] = []
    for t in trades or []:
        try:
            if str(t.get("market")) != str(market):
                continue
            if str(t.get("order_id") or "") not in ids:
                continue
            if since is not None and _fnum(t.get("time")) < since - 5:
                continue
        except (TypeError, ValueError):
            continue
        out.append(t)
    return out


def summarize_fills(fills: Sequence[dict], side: Side) -> dict:
    """Split own fills into entry / exit legs and total PnL, fees and sizes."""
    exit_side = "SELL" if side == "long" else "BUY"
    s = {"n": 0, "net": 0.0, "fees": 0.0, "entry_size": 0.0, "entry_fees": 0.0,
         "exit_size": 0.0, "exit_fees": 0.0, "exit_notional": 0.0}
    for t in fills or []:
        size = _fnum(t.get("size"))
        fee = _fnum(t.get("fee"))
        s["n"] += 1
        s["net"] += _fnum(t.get("realized_pnl"))
        s["fees"] += fee
        if str(t.get("side") or "").upper() == exit_side:
            s["exit_size"] += size
            s["exit_fees"] += fee
            s["exit_notional"] += size * _fnum(t.get("price"))
        else:
            s["entry_size"] += size
            s["entry_fees"] += fee
    s["gross"] = s["net"] + s["fees"]
    s["exit_vwap"] = s["exit_notional"] / s["exit_size"] if s["exit_size"] > 0 else None
    return s


@dataclass
class Settlement:
    net: float
    gross: float
    fee: float
    source: str
    exit_price: Optional[float]
    complete: bool
    warning: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "net": round(self.net, 8),
            "gross": round(self.gross, 8),
            "fee": round(self.fee, 8),
            "source": self.source,
            "exit_price": self.exit_price,
            "complete": self.complete,
            "warning": self.warning,
        }


class FillReconciler:
    """Reconciles one closed trade against exchange fills."""

    def __init__(self, maker_fee: float = 0.0001, taker_fee: float = 0.00035,
                 retries: int = 4, retry_delay_s: float = 0.7,
                 sleep: Callable[[float], None] = time.sleep,
                 divergence_abs: float = 0.02, divergence_rel: float = 0.5) -> None:
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self.retries = max(1, retries)
        self.retry_delay_s = retry_delay_s
        self.sleep = sleep
        self.divergence_abs = divergence_abs
        self.divergence_rel = divergence_rel

    def fetch_own_fills(self, fetch_history: Callable[[], Optional[list[dict]]], market: str,
                        order_ids: Iterable[str], side: Side, size: float,
                        since: Optional[float] = None) -> list[dict]:
        """Poll trade history until the bot's own exit fills cover the position."""
        ids = list(order_ids)
        fills: list[dict] = []
        for attempt in range(self.retries):
            trades = fetch_history()
            if trades is not None:
                fills = select_own_fills(trades, market, ids, since)
                if size > 0 and summarize_fills(fills, side)["exit_size"] >= size * 0.98:
                    return fills
            if attempt < self.retries - 1:
                self.sleep(self.retry_delay_s)
        return fills

    def settle(self, side: Side, size: float, entry: float, exit_px: Optional[float],
               fills: Sequence[dict], *, exit_maker: bool = True, entry_maker: bool = True) -> Settlement:
        size = float(size or 0)
        entry = float(entry or 0)
        s = summarize_fills(fills, side)
        complete = size > 0 and s["exit_size"] >= size * 0.98
        px_exit = s["exit_vwap"] if (complete and s["exit_vwap"]) else (float(exit_px) if exit_px else None)
        price_gross = (
            price_gross_pnl(side, size, entry, px_exit)
            if (px_exit and entry > 0 and size > 0) else None
        )
        if complete:
            exch_gross = s["gross"]
            bad = False
            if price_gross is not None:
                tol = max(self.divergence_abs, self.divergence_rel * abs(price_gross))
                sign_flip = exch_gross * price_gross < 0 and abs(price_gross) > self.divergence_abs
                if abs(exch_gross - price_gross) > tol or sign_flip:
                    bad = True
            if not bad:
                return Settlement(s["net"], exch_gross, s["fees"], "trade-history", px_exit, True)
            warn = (f"exchange fills diverge from price PnL: exchange_gross={exch_gross:+.6f} "
                    f"price_gross={price_gross:+.6f}; using price-based PnL")
        else:
            warn = (f"own exit fills incomplete: matched {s['n']} fills, exit_size={s['exit_size']:g} "
                    f"of {size:g}; using price-based PnL")
        if price_gross is None:
            return Settlement(s["net"], s["gross"], s["fees"], "trade-history-partial", px_exit, complete,
                              warn + "; no exit price for fallback")
        entry_fees = s["entry_fees"] if s["entry_size"] >= size * 0.98 else size * entry * (self.maker_fee if entry_maker else self.taker_fee)
        if complete and s["exit_size"] > 0:
            exit_fees = s["exit_fees"]
        else:
            exit_fees = size * px_exit * (self.maker_fee if exit_maker else self.taker_fee)
        fees = entry_fees + exit_fees
        return Settlement(price_gross - fees, price_gross, fees, "price-fallback", px_exit, complete, warn)


class PnLLedger:
    """Running net-of-fee ledger for one strategy bankroll."""

    def __init__(self, initial_bankroll: float) -> None:
        self.initial_bankroll = float(initial_bankroll)
        self.cumulative_net = 0.0
        self.records: list[dict] = []

    @property
    def bankroll(self) -> float:
        return max(0.0, self.initial_bankroll + self.cumulative_net)

    def record(self, settlement: Settlement, **meta: object) -> dict:
        self.cumulative_net += settlement.net
        rec = {**settlement.as_dict(), **meta, "cumulative_net": round(self.cumulative_net, 8)}
        self.records.append(rec)
        return rec
