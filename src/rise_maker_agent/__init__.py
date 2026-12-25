"""rise-maker-agent: autonomous multi-strategy perpetuals execution engine."""

from .accounting import FillReconciler, PnLLedger, Settlement
from .execution import OrderRouter, PaperExchangeClient, RouterConfig
from .indicators import AntiChaseFilter, TrendFilter5m, bollinger, rolling_vwap, rsi_wilder, wilder_adx
from .risk import (
    EquityFloorGuard,
    MarketCollisionGuard,
    PositionTracker,
    ProtectedMarketGuard,
    TrackedPosition,
)
from .strategies import MakerScalperStrategy, ResilientTrancheStrategy, TrendBreakoutStrategy

__version__ = "0.1.0"

__all__ = [
    "AntiChaseFilter",
    "EquityFloorGuard",
    "FillReconciler",
    "MakerScalperStrategy",
    "MarketCollisionGuard",
    "OrderRouter",
    "PaperExchangeClient",
    "PnLLedger",
    "PositionTracker",
    "ProtectedMarketGuard",
    "ResilientTrancheStrategy",
    "RouterConfig",
    "Settlement",
    "TrackedPosition",
    "TrendBreakoutStrategy",
    "TrendFilter5m",
    "bollinger",
    "rolling_vwap",
    "rsi_wilder",
    "wilder_adx",
]
