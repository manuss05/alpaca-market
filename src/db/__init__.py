"""
src/db/__init__.py - Paquete de almacenamiento relacional SQLite para Alpaca Market.
"""

from src.db.repository import (
    get_active_tickers,
    get_all_assets,
    get_connection,
    get_max_fx_date,
    get_max_price_date,
    get_min_transaction_date,
    insert_daily_fx_rates,
    insert_daily_prices,
    log_sync_event,
    save_assets,
    save_transactions,
)
from src.db.schema import SCHEMA_DDL, init_db

__all__ = [
    "SCHEMA_DDL",
    "init_db",
    "get_connection",
    "save_assets",
    "save_transactions",
    "get_max_price_date",
    "get_max_fx_date",
    "get_min_transaction_date",
    "insert_daily_prices",
    "insert_daily_fx_rates",
    "get_all_assets",
    "get_active_tickers",
    "log_sync_event",
]
