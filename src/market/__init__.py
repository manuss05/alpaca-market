"""
src/market/__init__.py - Capa de datos de mercado para Alpaca Market.

Exporta clientes de Alpaca, Yahoo Finance, tipos de cambio FX,
orquestador de sincronización y jerarquía de excepciones.
"""

from src.market.alpaca import AlpacaClient, AlpacaMarketClient
from src.market.exceptions import (
    AuthenticationError,
    MarketDataError,
    NetworkError,
    RateLimitError,
    SymbolNotFoundError,
)
from src.market.fx import FXEngine, get_daily_fx, get_rate_to_eur
from src.market.indicators import (
    add_all_indicators,
    calculate_drawdown,
    calculate_ema,
    calculate_rsi,
    calculate_sma,
    calculate_technical_indicators,
    calculate_volatility,
)
from src.market.sync import SyncReport, sync_market_data
from src.market.yfinance import YFinanceClient, YFinanceMarketClient

__all__ = [
    "AlpacaClient",
    "AlpacaMarketClient",
    "YFinanceClient",
    "YFinanceMarketClient",
    "FXEngine",
    "get_daily_fx",
    "get_rate_to_eur",
    "sync_market_data",
    "SyncReport",
    "MarketDataError",
    "AuthenticationError",
    "RateLimitError",
    "SymbolNotFoundError",
    "NetworkError",
    "calculate_sma",
    "calculate_ema",
    "calculate_rsi",
    "calculate_volatility",
    "calculate_drawdown",
    "add_all_indicators",
    "calculate_technical_indicators",
]
