"""Pure-Python technical indicators and entry filters.

All functions are deterministic and dependency-free. Indicators return ``None``
while warming up so callers can decide whether to fail open or fail closed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Literal, Optional, Sequence

Side = Literal["long", "short"]

Candle = tuple[float, float, float]  # high, low, close
VolumeCandle = tuple[float, float, float, float]  # high, low, close, volume


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

def rsi_wilder(closes: Sequence[float], period: int = 14) -> Optional[float]:
    """Wilder's RSI. Needs ``period + 1`` closes; returns ``None`` while warming up."""
    if period <= 0:
        raise ValueError("period must be positive")
    if len(closes) < period + 1:
        return None
    gains = losses = 0.0
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        gains += max(d, 0.0)
        losses += max(-d, 0.0)
    avg_gain, avg_loss = gains / period, losses / period
    for i in range(period + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        avg_gain = (avg_gain * (period - 1) + max(d, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-d, 0.0)) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def bollinger(
    closes: Sequence[float], period: int = 20, k: float = 2.0
) -> Optional[tuple[float, float, float]]:
    """Bollinger bands ``(middle, upper, lower)`` using the population standard
    deviation of the last ``period`` closes. ``None`` while warming up."""
    if period <= 1:
        raise ValueError("period must be > 1")
    if len(closes) < period:
        return None
    window = closes[-period:]
    mid = sum(window) / period
    sd = math.sqrt(sum((x - mid) ** 2 for x in window) / period)
    return mid, mid + k * sd, mid - k * sd


def percent_b(price: float, upper: float, lower: float) -> Optional[float]:
    """Position of ``price`` inside the bands: 0 = lower band, 1 = upper band."""
    if upper <= lower:
        return None
    return (price - lower) / (upper - lower)


def wilder_adx(candles: Sequence[Candle], period: int = 14) -> Optional[float]:
    """Wilder's ADX over ``(high, low, close)`` candles, oldest first.

    Needs at least ``2 * period`` candles; returns ``None`` otherwise.
    """
    if period <= 0:
        raise ValueError("period must be positive")
    if len(candles) < 2 * period:
        return None
    trs: list[float] = []
    plus_dm: list[float] = []
    minus_dm: list[float] = []
    for i in range(1, len(candles)):
        h, l, c = candles[i]
        ph, pl, pc = candles[i - 1]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
        up, down = h - ph, pl - l
        plus_dm.append(up if (up > down and up > 0) else 0.0)
        minus_dm.append(down if (down > up and down > 0) else 0.0)

    atr = sum(trs[:period])
    sp = sum(plus_dm[:period])
    sn = sum(minus_dm[:period])

    def dx(atr_: float, sp_: float, sn_: float) -> float:
        if atr_ <= 0:
            return 0.0
        pdi, ndi = 100.0 * sp_ / atr_, 100.0 * sn_ / atr_
        return 100.0 * abs(pdi - ndi) / (pdi + ndi) if (pdi + ndi) > 0 else 0.0

    dxs = [dx(atr, sp, sn)]
    for i in range(period, len(trs)):
        atr = atr - atr / period + trs[i]
        sp = sp - sp / period + plus_dm[i]
        sn = sn - sn / period + minus_dm[i]
        dxs.append(dx(atr, sp, sn))
    if len(dxs) < period:
        return None
    adx = sum(dxs[:period]) / period
    for d in dxs[period:]:
        adx = (adx * (period - 1) + d) / period
    return adx


def rolling_vwap(candles: Iterable[VolumeCandle]) -> tuple[Optional[float], str]:
    """Volume-weighted typical price ``(H + L + C) / 3`` over a rolling window.

    Returns ``(vwap, source)`` where source is ``"volume"``,
    ``"typical_unweighted"`` (no usable volume, equal-weighted typical price)
    or ``"none"``.
    """
    num = den = 0.0
    typicals: list[float] = []
    for row in candles or []:
        try:
            h, l, c, v = row
            tp = (float(h) + float(l) + float(c)) / 3.0
            v = float(v or 0.0)
        except (TypeError, ValueError):
            continue
        if tp <= 0:
            continue
        typicals.append(tp)
        if v > 0:
            num += tp * v
            den += v
    if den > 0:
        return num / den, "volume"
    if typicals:
        return sum(typicals) / len(typicals), "typical_unweighted"
    return None, "none"


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FilterDecision:
    allowed: bool
    reason: str
    details: dict = field(default_factory=dict)


@dataclass
class AntiChaseFilter:
    """Blocks NEW 1-minute entries that would chase an overextended move.

    * Long blocked when RSI(14) > ``rsi_long_block``, price > upper band x
      ``bb_long_stretch``, or %B > ``pctb_long_block``.
    * Short blocked symmetrically.
    * Fails open while the indicators are warming up.
    """

    rsi_period: int = 14
    bb_period: int = 20
    bb_k: float = 2.0
    rsi_long_block: float = 75.0
    rsi_short_block: float = 25.0
    bb_long_stretch: float = 1.0005
    bb_short_stretch: float = 0.9995
    pctb_long_block: float = 1.05
    pctb_short_block: float = -0.05

    def snapshot(self, closes: Sequence[float], price: Optional[float] = None) -> dict:
        series = [float(c) for c in closes]
        if price and price > 0:
            if series:
                series[-1] = float(price)  # forming candle close = live price
            else:
                series = [float(price)]
        px = float(price) if price and price > 0 else (series[-1] if series else None)
        rsi = rsi_wilder(series, self.rsi_period)
        bb = bollinger(series, self.bb_period, self.bb_k)
        snap = {
            "bars": len(series),
            "price": px,
            "rsi": rsi,
            "bb_mid": None,
            "bb_upper": None,
            "bb_lower": None,
            "pct_b": None,
        }
        if bb is not None:
            mid, up, lo = bb
            snap.update({"bb_mid": mid, "bb_upper": up, "bb_lower": lo})
            if px:
                snap["pct_b"] = percent_b(px, up, lo)
        return snap

    def check(self, side: Side, closes: Sequence[float], price: Optional[float] = None) -> FilterDecision:
        snap = self.snapshot(closes, price)
        px, rsi = snap["price"], snap["rsi"]
        up, lo, pb = snap["bb_upper"], snap["bb_lower"], snap["pct_b"]
        if side == "long":
            if rsi is not None and rsi > self.rsi_long_block:
                return FilterDecision(False, f"long blocked: RSI({self.rsi_period})={rsi:.1f} > {self.rsi_long_block:.0f}", snap)
            if px and up and px > up * self.bb_long_stretch:
                return FilterDecision(False, f"long blocked: price {px:.6g} above upper band {up:.6g}", snap)
            if pb is not None and pb > self.pctb_long_block:
                return FilterDecision(False, f"long blocked: %B={pb:.2f} > {self.pctb_long_block}", snap)
        elif side == "short":
            if rsi is not None and rsi < self.rsi_short_block:
                return FilterDecision(False, f"short blocked: RSI({self.rsi_period})={rsi:.1f} < {self.rsi_short_block:.0f}", snap)
            if px and lo and px < lo * self.bb_short_stretch:
                return FilterDecision(False, f"short blocked: price {px:.6g} below lower band {lo:.6g}", snap)
            if pb is not None and pb < self.pctb_short_block:
                return FilterDecision(False, f"short blocked: %B={pb:.2f} < {self.pctb_short_block}", snap)
        else:
            raise ValueError(f"unknown side {side!r}")
        warming = rsi is None or up is None
        return FilterDecision(True, "warming up: filter fails open" if warming else "pass", snap)


@dataclass
class TrendFilter5m:
    """5-minute trend filter: ADX(14) chop filter + rolling 24h VWAP alignment.

    * Blocks any entry when ADX(14) < ``adx_min`` (range-bound chop).
    * Blocks longs when close < VWAP x ``vwap_long_tolerance``.
    * Blocks shorts when close > VWAP x ``vwap_short_tolerance``.
    * Fails open with fewer than ``min_candles`` candles or when VWAP is unavailable.
    """

    adx_period: int = 14
    adx_min: float = 18.0
    min_candles: int = 28
    vwap_window: int = 288  # 24h of 5m candles
    vwap_long_tolerance: float = 0.9985
    vwap_short_tolerance: float = 1.0015

    def check(self, side: Side, candles: Sequence[VolumeCandle]) -> FilterDecision:
        if side not in ("long", "short"):
            raise ValueError(f"unknown side {side!r}")
        n = len(candles)
        hlc = [(float(c[0]), float(c[1]), float(c[2])) for c in candles]
        adx = wilder_adx(hlc, self.adx_period) if n >= self.min_candles else None
        window = list(candles)[-self.vwap_window :]
        vwap, src = rolling_vwap(window)
        close = float(candles[-1][2]) if candles else None
        details = {"candles": n, "adx": adx, "vwap": vwap, "vwap_source": src, "close": close}
        if n < self.min_candles:
            return FilterDecision(True, f"warming up ({n}/{self.min_candles} candles): filter fails open", details)
        if adx is not None and adx < self.adx_min:
            return FilterDecision(False, f"chop filter: {side} blocked, ADX({self.adx_period}) {adx:.1f} < {self.adx_min:.1f}", details)
        if vwap and close:
            if side == "long" and close < vwap * self.vwap_long_tolerance:
                return FilterDecision(False, f"counter-VWAP: long blocked, close {close:.6g} < VWAP {vwap:.6g}", details)
            if side == "short" and close > vwap * self.vwap_short_tolerance:
                return FilterDecision(False, f"counter-VWAP: short blocked, close {close:.6g} > VWAP {vwap:.6g}", details)
        return FilterDecision(True, "pass", details)
