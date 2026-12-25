import pytest

from rise_maker_agent.accounting import (
    FillReconciler,
    PnLLedger,
    estimate_net_pnl,
    price_gross_pnl,
    select_own_fills,
    summarize_fills,
)


def fill(order_id, side, size, price, fee, realized, market="M", t=100.0):
    return {"order_id": order_id, "market": market, "side": side, "size": size,
            "price": price, "fee": fee, "realized_pnl": realized, "time": t}


def test_price_gross_long_and_short():
    assert price_gross_pnl("long", 2, 100, 101) == pytest.approx(2)
    assert price_gross_pnl("short", 2, 100, 99) == pytest.approx(2)
    assert price_gross_pnl("short", 2, 100, 101) == pytest.approx(-2)


def test_estimate_net_subtracts_both_fees():
    net = estimate_net_pnl("long", 1, 100, 101, entry_maker=True, exit_maker=True, maker_fee=0.0001)
    assert net == pytest.approx(1 - 0.01 - 0.0101)


def test_select_own_fills_ignores_foreign_orders_and_markets():
    trades = [
        fill("a", "BUY", 1, 100, 0.01, -0.01),
        fill("other", "SELL", 1, 90, 0.01, -5),
        fill("a", "BUY", 1, 100, 0.01, -0.01, market="X"),
    ]
    own = select_own_fills(trades, "M", ["a"])
    assert len(own) == 1 and own[0]["order_id"] == "a"
    assert select_own_fills(trades, "M", []) == []


def test_select_own_fills_since_filter():
    trades = [fill("a", "BUY", 1, 100, 0, 0, t=10), fill("a", "SELL", 1, 101, 0, 1, t=100)]
    assert len(select_own_fills(trades, "M", ["a"], since=50)) == 1


def test_summarize_treats_realized_as_net_of_fee():
    fills = [fill("e", "BUY", 1, 100, 0.01, -0.01), fill("x", "SELL", 1, 101, 0.0101, 1 - 0.0101)]
    s = summarize_fills(fills, "long")
    assert s["net"] == pytest.approx(1 - 0.0201)
    assert s["gross"] == pytest.approx(1.0)
    assert s["exit_vwap"] == pytest.approx(101)
    assert s["entry_size"] == 1 and s["exit_size"] == 1


def test_settle_uses_exchange_fills_when_consistent():
    fills = [fill("e", "BUY", 1, 100, 0.01, -0.01), fill("x", "SELL", 1, 101, 0.0101, 1 - 0.0101)]
    res = FillReconciler().settle("long", 1, 100, 101, fills)
    assert res.source == "trade-history"
    assert res.net == pytest.approx(0.9799)
    assert res.fee == pytest.approx(0.0201)
    assert res.warning is None


def test_settle_short_trade():
    fills = [fill("e", "SELL", 2, 100, 0.02, -0.02), fill("x", "BUY", 2, 99, 0.0198, 2 - 0.0198)]
    res = FillReconciler().settle("short", 2, 100, 99, fills)
    assert res.source == "trade-history"
    assert res.net == pytest.approx(2 - 0.0398)


def test_settle_falls_back_when_exit_fill_missing():
    fills = [fill("e", "BUY", 1, 100, 0.01, -0.01)]
    res = FillReconciler().settle("long", 1, 100, 99.5, fills, exit_maker=False)
    assert res.source == "price-fallback"
    assert res.gross == pytest.approx(-0.5)
    assert res.net == pytest.approx(-0.5 - 0.01 - 99.5 * 0.00035)
    assert res.warning


def test_settle_divergence_guard_uses_price_pnl():
    fills = [fill("e", "BUY", 1, 100, 0.01, -0.01), fill("x", "SELL", 1, 101, 0.01, -0.01)]
    res = FillReconciler().settle("long", 1, 100, 101, fills)
    assert res.source == "price-fallback"
    assert res.gross == pytest.approx(1.0)
    assert res.net == pytest.approx(1.0 - 0.02)
    assert "diverge" in res.warning


def test_settle_partial_without_exit_price():
    res = FillReconciler().settle("long", 1, 100, None, [])
    assert res.source == "trade-history-partial"
    assert "no exit price" in res.warning


def test_fetch_retries_until_exit_indexed():
    calls = {"n": 0}
    sleeps = []

    def history():
        calls["n"] += 1
        base = [fill("e", "BUY", 1, 100, 0.01, -0.01)]
        if calls["n"] >= 3:
            base.append(fill("x", "SELL", 1, 101, 0.01, 0.99))
        return base

    r = FillReconciler(retries=4, sleep=sleeps.append)
    fills = r.fetch_own_fills(history, "M", ["e", "x"], "long", 1)
    assert calls["n"] == 3
    assert len(sleeps) == 2
    assert summarize_fills(fills, "long")["exit_size"] == 1


def test_fetch_stops_after_retry_budget():
    calls = {"n": 0}

    def history():
        calls["n"] += 1
        return None

    r = FillReconciler(retries=4, sleep=lambda _s: None)
    assert r.fetch_own_fills(history, "M", ["e"], "long", 1) == []
    assert calls["n"] == 4


def test_ledger_accumulates_net():
    led = PnLLedger(10.0)
    r = FillReconciler()
    s1 = r.settle("long", 1, 100, 101, [fill("e", "BUY", 1, 100, 0.01, -0.01), fill("x", "SELL", 1, 101, 0.01, 0.99)])
    led.record(s1, reason="take_profit")
    s2 = r.settle("long", 1, 100, 99, [], exit_maker=False)
    led.record(s2, reason="stop_loss")
    assert led.cumulative_net == pytest.approx(s1.net + s2.net)
    assert led.bankroll == pytest.approx(10 + s1.net + s2.net)
    assert len(led.records) == 2
