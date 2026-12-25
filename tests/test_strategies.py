import pytest

from rise_maker_agent.cli import main, run_demo
from rise_maker_agent.execution import (
    OrderRouter,
    PaperExchangeClient,
    RouterConfig,
    passive_price,
    would_cross,
)
from rise_maker_agent.risk import MarketCollisionGuard, MarketGuardError, ProtectedMarketGuard
from rise_maker_agent.strategies import (
    MakerScalperStrategy,
    ResilientTrancheStrategy,
    StrategyContext,
    TrendBreakoutStrategy,
)


def make_ctx(guard=None, collision=None):
    client = PaperExchangeClient()
    mg = guard or ProtectedMarketGuard()
    router = OrderRouter(client, RouterConfig(tick=0.01, entry_timeout_s=8), mg.check)
    return client, StrategyContext(client, router, mg, None, collision)


def test_passive_price_and_cross_detection():
    assert passive_price("BUY", 99.9, 100.1, 0.1) == pytest.approx(99.9)
    assert passive_price("SELL", 99.9, 100.1, 0.1) == pytest.approx(100.1)
    assert would_cross("BUY", 100.1, 99.9, 100.1)
    assert not would_cross("SELL", 100.1, 99.9, 100.1)


def test_post_only_rejects_crossing_order():
    c = PaperExchangeClient()
    c.set_book("M", 99.9, 100.1)
    o = c.place_limit("M", "BUY", 1, 100.2, post_only=True, reduce_only=False, tif="GTC", now=0)
    assert o.status == "rejected"
    assert c.fills == []


def test_maker_entry_rests_and_fills_as_maker():
    c = PaperExchangeClient()
    c.set_book("M", 99.9, 100.1)
    res = OrderRouter(c, RouterConfig(tick=0.1)).place_maker_entry("M", "long", 1, 0)
    assert res.route == "post_only" and res.order.status == "open"
    c.set_book("M", 99.7, 99.9, now=1)
    assert res.order.status == "filled"
    assert c.fills[-1].maker and c.fills[-1].fee == pytest.approx(res.order.price * 0.0001)


def test_unfilled_entry_cancelled_without_taker_chase():
    c = PaperExchangeClient()
    c.set_book("M", 99.9, 100.1)
    router = OrderRouter(c, RouterConfig(tick=0.1, entry_timeout_s=8))
    res = router.place_maker_entry("M", "short", 1, 0)
    assert router.manage_entry(res.order, 5).route == "resting"
    out = router.manage_entry(res.order, 8)
    assert out.route == "cancelled" and res.order.status == "cancelled"
    assert c.position_size("M") == 0


def test_protective_exit_is_ioc_taker():
    c = PaperExchangeClient()
    c.set_book("M", 99.9, 100.1)
    c.place_limit("M", "BUY", 1, 100.1, post_only=False, reduce_only=False, tif="IOC", now=0)
    assert c.position_size("M") == pytest.approx(1)
    res = OrderRouter(c).exit("M", "long", 1, 1, "stop_loss")
    assert res.route == "ioc" and res.order.status == "filled"
    assert not c.fills[-1].maker
    assert c.position_size("M") == 0


def test_non_emergency_exit_is_post_only_then_ioc_fallback():
    c = PaperExchangeClient()
    c.set_book("M", 99.9, 100.1)
    c.place_limit("M", "BUY", 1, 100.1, post_only=False, reduce_only=False, tif="IOC", now=0)
    router = OrderRouter(c, RouterConfig(tick=0.1, exit_requote_s=5, max_exit_requotes=1))
    res = router.exit("M", "long", 1, 0, "time_stop")
    assert res.route == "post_only" and res.order.post_only
    first = router.manage_maker_exit(res.order, 5)
    assert first.route == "requoted"
    second = router.manage_maker_exit(first.order, 10)
    assert second.route == "ioc_fallback"
    assert c.position_size("M") == 0


def test_router_respects_market_guard():
    c = PaperExchangeClient()
    c.set_book("LOCKED", 99.9, 100.1)
    guard = ProtectedMarketGuard(protected=["LOCKED"])
    router = OrderRouter(c, market_guard=guard.check)
    with pytest.raises(MarketGuardError):
        router.place_maker_entry("LOCKED", "long", 1, 0)


def test_paper_realized_pnl_is_net_of_fee():
    c = PaperExchangeClient(maker_fee=0.0001, taker_fee=0.0003)
    c.set_book("M", 99.0, 100.0)
    c.place_limit("M", "BUY", 2, 100.0, post_only=False, reduce_only=False, tif="IOC", now=0)
    c.set_book("M", 101.0, 102.0)
    c.place_limit("M", "SELL", 2, 101.0, post_only=False, reduce_only=True, tif="IOC", now=1)
    opening, closing = c.fills
    assert opening.realized_pnl == pytest.approx(-opening.fee)
    assert closing.realized_pnl == pytest.approx(2.0 - closing.fee)


def test_strategy_refuses_protected_market():
    _, ctx = make_ctx(guard=ProtectedMarketGuard(protected=["M"]))
    with pytest.raises(MarketGuardError):
        MakerScalperStrategy(ctx, "M", 100)


def test_scalper_blocks_when_market_locked_by_other_bot(tmp_path):
    other = MarketCollisionGuard(str(tmp_path), "other")
    assert other.acquire("M", now=0)
    mine = MarketCollisionGuard(str(tmp_path), "mine")
    client, ctx = make_ctx(collision=mine)
    s = MakerScalperStrategy(ctx, "M", 100)
    for i in range(8):
        px = 100 + i * 0.05
        client.set_book("M", px - 0.01, px + 0.01, i * 10)
        s.on_tick(i * 10, px - 0.01, px + 0.01)
    assert any(e["event"] == "entry_blocked" and "locked" in e["reason"] for e in s.events)
    assert s.entry_order is None


def test_tranche_add_triggers_and_blended_average():
    _, ctx = make_ctx()
    s = ResilientTrancheStrategy(ctx, "M", 100)
    s.side = "long"
    s.first_entry = 100.0
    s.fills = [(1.0, 100.0)]
    assert s.next_add(99.8) is None
    assert s.next_add(99.75) == 2
    s.fills.append((1.0, 99.7))
    assert s.next_add(99.5) is None
    assert s.next_add(99.45) == 3
    s.fills.append((2.0, 99.4))
    assert s.next_add(90.0) is None
    size, avg = s.blended()
    assert size == 4.0
    assert avg == pytest.approx((100.0 + 99.7 + 2 * 99.4) / 4)


def test_tranche_short_add_trigger():
    _, ctx = make_ctx()
    s = ResilientTrancheStrategy(ctx, "M", 100)
    s.side = "short"
    s.first_entry = 100.0
    s.fills = [(1.0, 100.0)]
    assert s.next_add(100.2) is None
    assert s.next_add(100.25) == 2


def test_trend_breakout_signal():
    _, ctx = make_ctx()
    s = TrendBreakoutStrategy(ctx, "M", 100)
    for _ in range(13):
        s.on_candle((101, 99, 100, 1))
    assert s.breakout_signal() is None
    s.on_candle((103, 100, 102.5, 1))
    assert s.breakout_signal() == "long"


def test_demo_runs_all_three_strategies_offline():
    out = run_demo(verbose=False)
    summary = out["summary"]
    assert set(summary) == {"maker_scalper", "resilient_tranche", "trend_breakout"}
    for name in summary:
        assert summary[name]["closed_trades"] >= 1
    events = {e["event"] for e in out["telemetry"]}
    assert "entry_blocked" in events
    assert "tranche_filled" in events
    assert "stop_moved" in events
    closed = [e for e in out["telemetry"] if e["event"] == "closed"]
    assert all(e["source"] == "trade-history" for e in closed)


def test_cli_requires_dry_run(capsys):
    assert main([]) == 2
    assert "dry-run" in capsys.readouterr().err
    assert main(["--dry-run", "--quiet"]) == 0
