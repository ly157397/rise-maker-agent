"""Command-line dry-run demo.

``python -m rise_maker_agent.cli --dry-run`` replays a deterministic synthetic
tick sequence through the three strategies on the offline paper exchange and
prints structured JSON telemetry. Live trading is intentionally not wired up:
the CLI refuses to run without ``--dry-run``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from typing import Optional

from .execution import OrderRouter, PaperExchangeClient, RouterConfig
from .risk import EquityFloorGuard, MarketCollisionGuard, ProtectedMarketGuard
from .strategies import (
    MakerScalperStrategy,
    ResilientTrancheStrategy,
    ScalperConfig,
    StrategyContext,
    TrancheConfig,
    TrendBreakoutStrategy,
    TrendConfig,
)

SPREAD = 0.0002


def _book(mid: float) -> tuple[float, float]:
    return mid * (1 - SPREAD / 2), mid * (1 + SPREAD / 2)


def scalper_path() -> list[tuple[float, float]]:
    """(dt, mid) steps. Quiet warmup, sharp spike that the anti-chase filter
    blocks, drift back to neutral, then a moderate rise with a dip that fills
    the maker long and a continuation to take-profit."""
    steps = [(10.0, 100.0)] * 180
    steps += [(10.0, 100.0 * (1 + 0.004 * k / 6)) for k in range(1, 7)]
    steps += [(10.0, 100.4 - 0.4 * k / 12) for k in range(1, 13)]
    steps += [(10.0, 100.0)] * 90
    steps += [(10.0, 100.04), (10.0, 100.08), (10.0, 100.12)]
    steps += [(4.0, 100.00)]                                   # dip fills maker bid
    steps += [(4.0, 100.12), (4.0, 100.18), (4.0, 100.24), (4.0, 100.30)]
    return steps


def tranche_path() -> list[tuple[float, float]]:
    """(dt, mid) steps. Quiet warmup, moderate decline, bounce that fills
    tranche 1 short, adverse rallies adding tranches 2 and 3, then a drop to
    the blended take-profit."""
    steps = [(10.0, 2000.0)] * 180
    steps += [(10.0, 1999.2), (10.0, 1998.4), (10.0, 1997.6)]
    steps += [(4.0, 1998.8)]                                   # bounce fills maker ask
    steps += [(10.0, 2004.8), (4.0, 2003.6)]                   # adverse rally: tranche 2
    steps += [(10.0, 2010.8), (4.0, 2009.6)]                   # adverse rally: tranche 3
    steps += [(10.0, 2009.6 - 12.0 * k) for k in range(1, 4)]
    steps += [(10.0, 1973.6 + 6.0 * k) for k in range(1, 10)]   # rebound, short tranches fill
    steps += [(10.0, 2027.6 - 6.0 * k) for k in range(1, 9)]    # drop through blended TP
    return steps


def trend_candles() -> list[tuple[float, float, float, float]]:
    candles = []
    px = 50.0
    for i in range(40):
        drift = 0.08 if i % 2 == 0 else -0.05
        o = px
        px = px + drift + 0.03 * math.sin(i)
        candles.append((max(o, px) + 0.05, min(o, px) - 0.05, px, 100.0 + i))
    for k in range(1, 9):  # trending breakout leg
        o = px
        px = px + 0.25
        candles.append((px + 0.04, o - 0.04, px, 180.0 + 5 * k))
    return candles


def run_demo(verbose: bool = True) -> dict:
    lock_dir = tempfile.mkdtemp(prefix="rise-maker-agent-locks-")
    market_guard = ProtectedMarketGuard(allowed=["DEMO-A", "DEMO-B", "DEMO-C"], protected=["DEMO-PROTECTED"])
    equity_guard = EquityFloorGuard(floor=100.0, emergency_buffer=1.0, no_entry_buffer=2.0)
    telemetry: list[dict] = []
    summary: dict = {}

    # --- 1m anti-chase maker scalper ---------------------------------------
    client = PaperExchangeClient()
    ctx = StrategyContext(client, OrderRouter(client, RouterConfig(tick=0.01, entry_timeout_s=25.0), market_guard.check),
                          market_guard, equity_guard, MarketCollisionGuard(lock_dir, "scalper"))
    scalper = MakerScalperStrategy(ctx, "DEMO-A", bankroll=100.0, config=ScalperConfig(leverage=1.0))
    now = 0.0
    for dt, mid in scalper_path():
        now += dt
        bid, ask = _book(mid)
        client.set_book("DEMO-A", bid, ask, now)
        scalper.on_tick(now, bid, ask, equity=150.0)
    telemetry += scalper.events
    summary["maker_scalper"] = {"closed_trades": len(scalper.ledger.records),
                                "net": round(scalper.ledger.cumulative_net, 6)}

    # --- 3-tranche resilient maker -----------------------------------------
    client2 = PaperExchangeClient()
    ctx2 = StrategyContext(client2, OrderRouter(client2, RouterConfig(tick=0.1, entry_timeout_s=25.0), market_guard.check),
                           market_guard, equity_guard, MarketCollisionGuard(lock_dir, "tranche"))
    tranche = ResilientTrancheStrategy(ctx2, "DEMO-B", bankroll=100.0, config=TrancheConfig())
    now = 0.0
    for dt, mid in tranche_path():
        now += dt
        bid, ask = _book(mid)
        client2.set_book("DEMO-B", bid, ask, now)
        tranche.on_tick(now, bid, ask, equity=150.0)
    telemetry += tranche.events
    summary["resilient_tranche"] = {"closed_trades": len(tranche.ledger.records),
                                    "net": round(tranche.ledger.cumulative_net, 6),
                                    "open_tranches": tranche.filled_tranches}

    # --- 5m trend & breakout -----------------------------------------------
    client3 = PaperExchangeClient()
    ctx3 = StrategyContext(client3, OrderRouter(client3, RouterConfig(tick=0.01), market_guard.check),
                           market_guard, equity_guard, MarketCollisionGuard(lock_dir, "trend"))
    trend = TrendBreakoutStrategy(ctx3, "DEMO-C", bankroll=100.0, config=TrendConfig(tp_r=4.0))
    now = 0.0
    candles = trend_candles()
    for c in candles[:44]:
        trend.on_candle(c)
    last = candles[43][2]
    bid, ask = _book(last)
    client3.set_book("DEMO-C", bid, ask, now)
    trend.on_tick(now, bid, ask, equity=150.0, new_candle=True)
    # price path after the breakout: small dip fills the maker bid, rally to
    # breakeven / profit lock / trailing, then a pullback into the trailing stop.
    after = [last * (1 - 0.0005)] * 2
    after += [last * (1 + 0.0012 * k) for k in range(1, 9)]
    after += [after[-1] * (1 - 0.0015 * k) for k in range(1, 8)]
    for mid in after:
        now += 30.0
        bid, ask = _book(mid)
        client3.set_book("DEMO-C", bid, ask, now)
        trend.on_tick(now, bid, ask, equity=150.0)
    telemetry += trend.events
    summary["trend_breakout"] = {"closed_trades": len(trend.ledger.records),
                                 "net": round(trend.ledger.cumulative_net, 6),
                                 "open": trend.position is not None}

    if verbose:
        print("rise-maker-agent dry-run demo (offline paper exchange, no network)")
        for ev in telemetry:
            print(json.dumps(ev, sort_keys=True))
        print(json.dumps({"summary": summary}, sort_keys=True))
    return {"telemetry": telemetry, "summary": summary}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rise-maker-agent", description="Offline dry-run demo of the multi-strategy engine.")
    p.add_argument("--dry-run", action="store_true", help="run the offline paper-exchange simulation (required)")
    p.add_argument("--quiet", action="store_true", help="suppress per-event telemetry")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.dry_run:
        print("Refusing to run: this build only supports --dry-run (offline paper exchange).", file=sys.stderr)
        return 2
    run_demo(verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
