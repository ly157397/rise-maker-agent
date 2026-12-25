import json
import os

import pytest

from rise_maker_agent.risk import (
    EquityFloorGuard,
    ExitConfig,
    MarketCollisionGuard,
    MarketGuardError,
    PositionTracker,
    ProtectedMarketGuard,
    TrackedPosition,
)


def test_equity_floor_bands():
    g = EquityFloorGuard(floor=100.0, emergency_buffer=1.0, no_entry_buffer=2.0)
    assert g.evaluate(150).action == "ok"
    assert g.evaluate(101.5).action == "block_entries"
    assert g.evaluate(101.0).action == "flatten_and_halt"
    assert g.evaluate(90).action == "flatten_and_halt"
    assert g.evaluate(150).entries_allowed
    assert not g.evaluate(101.5).entries_allowed


def test_equity_floor_validation():
    with pytest.raises(ValueError):
        EquityFloorGuard(floor=-1)
    with pytest.raises(ValueError):
        EquityFloorGuard(floor=10, emergency_buffer=3, no_entry_buffer=1)


def test_protected_market_denylist_wins():
    g = ProtectedMarketGuard(allowed=["AAA", "BBB"], protected=["BBB"])
    assert g.is_tradable("aaa")
    assert not g.is_tradable("BBB")
    assert not g.is_tradable("CCC")
    with pytest.raises(MarketGuardError):
        g.check("BBB")


def test_protected_market_empty_allowlist_allows_unprotected():
    g = ProtectedMarketGuard(protected=["LOCKED"])
    assert g.check("anything") == "ANYTHING"
    assert not g.is_tradable("locked")


def test_collision_guard_exclusive_ownership(tmp_path):
    a = MarketCollisionGuard(str(tmp_path), "bot-a")
    b = MarketCollisionGuard(str(tmp_path), "bot-b")
    assert a.acquire("M1", now=1000)
    assert a.acquire("M1", now=1001)  # re-entrant for owner
    assert not b.acquire("M1", now=1002)
    assert b.owner("M1", now=1002) == "bot-a"
    assert not b.release("M1")
    assert a.release("M1")
    assert b.acquire("M1", now=1003)


def test_collision_guard_stale_takeover(tmp_path):
    a = MarketCollisionGuard(str(tmp_path), "bot-a", stale_after_s=10)
    b = MarketCollisionGuard(str(tmp_path), "bot-b", stale_after_s=10)
    assert a.acquire("M2", now=1000)
    assert not b.acquire("M2", now=1005)
    assert b.acquire("M2", now=1011)
    assert b.owner("M2", now=1011) == "bot-b"


def test_collision_guard_corrupt_lock_is_ignored(tmp_path):
    g = MarketCollisionGuard(str(tmp_path), "bot-a")
    (tmp_path / "M3.lock").write_text("not json")
    assert g.owner("M3") is None
    assert g.acquire("M3")
    assert json.loads((tmp_path / "M3.lock").read_text())["bot_id"] == "bot-a"


def _long(entry=100.0, stop=99.0, size=1.0):
    return TrackedPosition("M", "long", size, entry, stop, opened_at=0.0)


def _short(entry=100.0, stop=101.0, size=1.0):
    return TrackedPosition("M", "short", size, entry, stop, opened_at=0.0)


def test_no_breakeven_before_half_r():
    t = PositionTracker(ExitConfig(trail_activate_net=1e9))
    p = _long()
    assert t.on_price(p, 100.4, 10) is None
    assert p.stop == 99.0 and not p.breakeven_active


def test_breakeven_at_half_r_long():
    t = PositionTracker()
    p = _long()
    t.on_price(p, 100.5, 10)
    assert p.breakeven_active
    assert p.stop > p.entry  # fee-aware breakeven above entry
    assert not p.profit_lock_active


def test_profit_lock_at_point_eight_r():
    t = PositionTracker(ExitConfig(trail_activate_net=1e9))
    p = _long(size=1.0)
    t.on_price(p, 100.8, 10)
    assert p.profit_lock_active
    be = PositionTracker(ExitConfig(trail_activate_net=1e9))
    q = _long()
    be.on_price(q, 100.5, 10)
    assert p.stop > q.stop


def test_breakeven_short_moves_stop_down():
    t = PositionTracker(ExitConfig(trail_activate_net=1e9))
    p = _short()
    t.on_price(p, 99.5, 10)
    assert p.breakeven_active and p.stop < p.entry


def test_stop_never_moves_backwards():
    t = PositionTracker(ExitConfig(trail_activate_net=1e9))
    p = _long()
    t.on_price(p, 100.8, 10)
    locked = p.stop
    t.on_price(p, 100.55, 20)
    assert p.stop == locked


def test_initial_stop_loss_reason():
    t = PositionTracker()
    p = _long()
    assert t.on_price(p, 98.9, 10) == "stop_loss"


def test_trailing_stop_locks_profit():
    t = PositionTracker()
    p = _long(size=1.0)
    t.on_price(p, 100.6, 10)
    assert p.trailing_active  # net > 0.10 on size 1
    assert p.stop > p.entry
    reason = t.on_price(p, p.stop - 0.001, 20)
    assert reason == "trailing_stop"


def test_time_stop_closes_losing_stagnant_trade():
    t = PositionTracker()
    p = _long()
    assert t.on_price(p, 99.8, 2700) is None
    assert t.on_price(p, 99.8, 2701) == "time_stop"


def test_time_stop_never_kills_profitable_trade():
    t = PositionTracker(ExitConfig(breakeven_trigger_r=10, trail_activate_net=1e9))
    p = _long()
    assert t.on_price(p, 100.2, 5000) is None


def test_time_stop_never_kills_breakeven_trade():
    t = PositionTracker(ExitConfig(trail_activate_net=1e9))
    p = _long()
    t.on_price(p, 100.6, 10)
    assert p.breakeven_active
    # Still above the raised breakeven stop: held, not time-stopped.
    assert t.on_price(p, p.stop + 0.01, 9000) is None
    # Falling through the raised stop exits as breakeven_stop, never time_stop.
    assert t.on_price(p, 99.9, 9100) == "breakeven_stop"


def test_take_profit_reason():
    t = PositionTracker(ExitConfig(trail_activate_net=1e9, breakeven_trigger_r=10))
    p = _long()
    assert t.on_price(p, 101.5, 10, take_profit=101.4) == "take_profit"
