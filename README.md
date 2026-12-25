# rise-maker-agent

**Autonomous Multi-Strategy Perpetuals Execution Engine built with Grok Bot & Grok Build.**

`rise-maker-agent` is a small, dependency-free Python library that packages the
execution, filtering, risk and accounting pieces of a multi-strategy perpetuals
trading stack:

- maker-first order routing (Post-Only entries, IOC only for protective exits),
- indicator filters that stop entries in chop or at overextended prices,
- position lifecycle management (early breakeven, profit lock, trailing stop, smart time stop),
- order-ID-scoped PnL reconciliation that is net of fees,
- account-level and market-level risk guards.

It ships with an offline paper exchange, so the demo and the whole test suite
run without network access or credentials.

> **Educational / research use only.** Nothing here is financial advice.
> Leveraged perpetuals can lose the full margin. The CLI defaults to, and only
> supports, `--dry-run` on the offline paper exchange.

## Architecture

```mermaid
flowchart LR
    MD[Market data<br/>ticks / 5m candles] --> S1[TrendBreakoutStrategy<br/>5m]
    MD --> S2[MakerScalperStrategy<br/>1m]
    MD --> S3[ResilientTrancheStrategy<br/>1m, 3 tranches]
    S1 --> F1[TrendFilter5m<br/>ADX 14 + 24h VWAP]
    S2 --> F2[AntiChaseFilter<br/>RSI 14 + BBANDS 20, 2.0]
    S3 --> F2
    F1 --> G[Risk guards<br/>EquityFloor / ProtectedMarket / CollisionLock]
    F2 --> G
    G --> R[OrderRouter<br/>Post-Only maker / IOC protective]
    R --> X[(Exchange client<br/>PaperExchangeClient offline)]
    X --> P[PositionTracker<br/>0.5R BE / 0.8R lock / trail / smart time stop]
    X --> A[FillReconciler<br/>order-ID scoped, net of fees]
    A --> L[PnLLedger]
```

```
src/rise_maker_agent/
  indicators.py   RSI, Bollinger Bands, ADX, rolling VWAP, AntiChaseFilter, TrendFilter5m
  risk.py         EquityFloorGuard, ProtectedMarketGuard, MarketCollisionGuard, PositionTracker
  execution.py    OrderRouter (Post-Only vs IOC), PaperExchangeClient
  accounting.py   FillReconciler, PnLLedger
  strategies.py   MakerScalperStrategy, ResilientTrancheStrategy, TrendBreakoutStrategy
  cli.py          offline dry-run demo with JSON telemetry
```

## Features

### 5m Trend & Breakout Engine (`TrendBreakoutStrategy`)
- Breakout of the prior 12-candle high/low on 5-minute candles.
- Wilder **ADX(14) chop filter**: entries blocked when ADX < 18.
- **Rolling 24h VWAP alignment**: longs blocked when close < VWAP − 0.15%, shorts blocked when close > VWAP + 0.15%.
- Fails open until 28 candles are available.
- **Post-Only maker** entries; `time_stop` / `take_profit` exits start as Post-Only reduce-only orders with requotes and an IOC fallback.
- **Early breakeven at 0.5R** (fee-aware) and **profit lock at 0.8R**, ahead of the trailing stop.
- **Smart time stop** (45 min) that never closes a position that is in profit or already has breakeven / trailing active.

### 1m Anti-Chase Maker Scalper (`MakerScalperStrategy`)
- 1-minute momentum entries.
- **RSI(14) + Bollinger Bands (20, 2.0)** overextension filter on new entries only: blocks longs when RSI > 75, price is above the upper band, or %B > 1.05; symmetric rules for shorts.
- Post-Only take-profit and hard stop-loss (IOC).
- **Zero-collision market lock** (`MarketCollisionGuard`) so multiple bots on one account never trade the same market.

### 3-Tranche Resilient Maker (`ResilientTrancheStrategy`)
- Tranche 1 on momentum; tranches 2 and 3 added after adverse moves of 25 bps and 55 bps.
- Each tranche is a fixed fraction of the strategy bankroll.
- Take-profit and hard stop-loss are measured from the **blended average entry**; the take-profit order is re-synced after every tranche fill.

### Order-ID-Scoped PnL & Fee Reconciler (`FillReconciler`)
- Matches fills strictly by the order IDs the bot itself placed, ignoring other bots' or manual fills on the same market.
- Treats each fill's exchange `realized_pnl` as already net of that fill's fee, so fees are never double-counted.
- Retries trade-history reads while the exit fill is still being indexed.
- **Price-based divergence guard**: if exchange gross PnL disagrees with the PnL implied by entry/exit prices, falls back to the price-based figure and records a warning.

### Equity-Floor & Protected-Market Risk Guard
- `EquityFloorGuard`: configurable hard equity floor, an emergency flatten band and a no-new-entries band above it.
- `ProtectedMarketGuard`: allowlist plus denylist; the denylist always wins.

## Quickstart

```bash
git clone https://github.com/<your-account>/rise-maker-agent.git
cd rise-maker-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # placeholders only; the demo needs no credentials
```

Run the offline dry-run demo (prints one JSON telemetry event per line, then a summary):

```bash
python -m rise_maker_agent.cli --dry-run
```

Run the tests:

```bash
pytest
```

## Library example

```python
from rise_maker_agent import AntiChaseFilter, FillReconciler, PositionTracker, TrackedPosition

decision = AntiChaseFilter().check("long", minute_closes, price=last_price)
if not decision.allowed:
    print("skip entry:", decision.reason)

pos = TrackedPosition("DEMO-A", "long", size=1.0, entry=100.0, initial_stop=99.0, opened_at=0.0)
reason = PositionTracker().on_price(pos, price=100.6, now=60.0)
```

## Configuration

See [`.env.example`](.env.example). All values are placeholders; no credentials
are required for the demo or tests.

## License

MIT License, see [LICENSE](LICENSE). Copyright (c) 2026 rise-maker-agent contributors.
