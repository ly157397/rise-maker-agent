import math

import pytest

from rise_maker_agent.indicators import (
    AntiChaseFilter,
    TrendFilter5m,
    bollinger,
    percent_b,
    rolling_vwap,
    rsi_wilder,
    wilder_adx,
)


def test_rsi_warmup_returns_none():
    assert rsi_wilder([1, 2, 3], 14) is None


def test_rsi_all_gains_is_100():
    closes = [100 + i for i in range(30)]
    assert rsi_wilder(closes) == 100.0


def test_rsi_all_losses_is_zero():
    closes = [100 - i for i in range(30)]
    assert rsi_wilder(closes) == 0.0


def test_rsi_flat_is_50():
    assert rsi_wilder([100.0] * 30) == 50.0


def test_rsi_known_value_between_bounds():
    closes = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84,
              46.08, 45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41,
              46.22, 45.64]
    rsi = rsi_wilder(closes, 14)
    assert rsi is not None and 40 < rsi < 70


def test_rsi_invalid_period():
    with pytest.raises(ValueError):
        rsi_wilder([1, 2], 0)


def test_bollinger_warmup_and_values():
    assert bollinger([1.0] * 19) is None
    mid, up, lo = bollinger([10.0] * 20)
    assert (mid, up, lo) == (10.0, 10.0, 10.0)
    closes = [float(i) for i in range(20)]
    mid, up, lo = bollinger(closes, 20, 2.0)
    mean = sum(closes) / 20
    sd = math.sqrt(sum((x - mean) ** 2 for x in closes) / 20)
    assert mid == pytest.approx(mean)
    assert up == pytest.approx(mean + 2 * sd)
    assert lo == pytest.approx(mean - 2 * sd)


def test_percent_b():
    assert percent_b(15, 20, 10) == pytest.approx(0.5)
    assert percent_b(21, 20, 10) > 1
    assert percent_b(5, 10, 10) is None


def _trend_candles(n, step=1.0, start=100.0, vol=10.0):
    out = []
    px = start
    for _ in range(n):
        o = px
        px = px + step
        out.append((max(o, px) + 0.2, min(o, px) - 0.2, px, vol))
    return out


def _chop_candles(n):
    out = []
    for i in range(n):
        c = 100.0 + (0.3 if i % 2 else -0.3)
        out.append((c + 0.2, c - 0.2, c, 10.0))
    return out


def test_adx_needs_two_periods():
    assert wilder_adx([(1, 0, 1)] * 20, 14) is None


def test_adx_high_in_trend_low_in_chop():
    trend = wilder_adx([c[:3] for c in _trend_candles(60)], 14)
    chop = wilder_adx([c[:3] for c in _chop_candles(60)], 14)
    assert trend is not None and chop is not None
    assert trend > 40
    assert chop < trend
    assert 0 <= chop <= 100


def test_vwap_volume_weighted():
    vwap, src = rolling_vwap([(11, 9, 10, 1), (21, 19, 20, 3)])
    assert src == "volume"
    assert vwap == pytest.approx((10 * 1 + 20 * 3) / 4)


def test_vwap_unweighted_fallback_and_none():
    vwap, src = rolling_vwap([(11, 9, 10, 0), (21, 19, 20, 0)])
    assert src == "typical_unweighted" and vwap == pytest.approx(15)
    assert rolling_vwap([]) == (None, "none")


def test_anti_chase_blocks_overbought_long():
    closes = [100 + i * 0.5 for i in range(30)]
    d = AntiChaseFilter().check("long", closes)
    assert not d.allowed and "long blocked" in d.reason


def test_anti_chase_blocks_oversold_short():
    closes = [100 - i * 0.5 for i in range(30)]
    d = AntiChaseFilter().check("short", closes)
    assert not d.allowed and "short blocked" in d.reason


def test_anti_chase_allows_neutral_and_opposite_side():
    closes = [100 + (0.1 if i % 2 else -0.1) for i in range(30)]
    f = AntiChaseFilter()
    assert f.check("long", closes).allowed
    assert f.check("short", closes).allowed
    up = [100 + i * 0.5 for i in range(30)]
    assert f.check("short", up).allowed


def test_anti_chase_fails_open_while_warming_up():
    d = AntiChaseFilter().check("long", [100.0, 101.0])
    assert d.allowed and "warming" in d.reason


def test_anti_chase_band_stretch_without_rsi_extreme():
    f = AntiChaseFilter(rsi_long_block=101.0, pctb_long_block=99.0)
    closes = [100.0] * 19 + [100.0]
    closes = [100 + (0.05 if i % 2 else -0.05) for i in range(25)]
    d = f.check("long", closes, price=101.0)
    assert not d.allowed and "upper band" in d.reason


def test_trend_filter_fails_open_before_min_candles():
    d = TrendFilter5m().check("long", _chop_candles(10))
    assert d.allowed and "warming" in d.reason


def test_trend_filter_blocks_chop():
    d = TrendFilter5m().check("long", _chop_candles(60))
    assert not d.allowed and "chop" in d.reason


def test_trend_filter_passes_aligned_trend():
    f = TrendFilter5m()
    assert f.check("long", _trend_candles(60, step=1.0)).allowed
    assert f.check("short", _trend_candles(60, step=-1.0)).allowed


def test_trend_filter_blocks_counter_vwap():
    # Strong oscillation keeps ADX low? Use a trend then a sharp drop below VWAP with high ADX.
    candles = _trend_candles(50, step=1.0)
    last = candles[-1][2]
    candles.append((last, last - 30, last - 28, 10.0))
    d = TrendFilter5m(adx_min=0.0).check("long", candles)
    assert not d.allowed and "counter-VWAP" in d.reason
    d2 = TrendFilter5m(adx_min=0.0).check("short", candles)
    assert d2.allowed
