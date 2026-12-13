"""
src/db/repository.py - Capa de acceso a datos SQLite con soporte transaccional e idempotencia.

Proporciona operaciones CRUD y UPSERT para:
- assets (catálogo maestro de activos)
- transactions (movimientos contables)
- daily_prices (cotizaciones históricas diarias)
- daily_fx_rates (tipos de cambio diarios hacia EUR)
- sync_log (auditoría de sincronizaciones)

Admite polimorfismo en db_path (acepta str, Path o sqlite3.Connection).
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from src.db.schema import SCHEMA_DDL, init_db

if TYPE_CHECKING:
    from src.portfolio.models import AssetInfo, Transaction


def get_connection(db_or_conn: Union[str, Path, sqlite3.Connection]) -> sqlite3.Connection:
    """
    Devuelve una conexión activa a SQLite garantizando PRAGMA foreign_keys = ON.
    Si se proporciona una ruta y no existe, inicializa el esquema completo.
    """
    if isinstance(db_or_conn, sqlite3.Connection):
        db_or_conn.row_factory = sqlite3.Row
        db_or_conn.execute("PRAGMA foreign_keys = ON;")
        return db_or_conn

    db_str = str(db_or_conn)
    if db_str == ":memory:":
        return init_db(":memory:")

    if not os.path.exists(db_str):
        return init_db(db_str)

    conn = sqlite3.connect(db_str)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    
    # Comprobar que las tablas base y ML existen (migración automática transparente)
    cur = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('assets', 'weekly_trials', 'weekly_recommendations')"
    )
    row = cur.fetchone()
    if not row or row[0] < 3:
        conn.executescript(SCHEMA_DDL)
        conn.commit()

    return conn


def save_assets(
    assets: List[AssetInfo],
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db"
) -> int:
    """
    Persiste el catálogo de activos mediante UPSERT idempotente (ON CONFLICT DO UPDATE).
    
    Returns:
        Número de filas procesadas/insertadas.
    """
    if not assets:
        return 0

    conn = get_connection(db_path)
    count = 0
    with conn:
        for a in assets:
            cur = conn.execute(
                """
                INSERT INTO assets (ticker, name, market, currency, source, country, sector, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    name = excluded.name,
                    market = excluded.market,
                    currency = excluded.currency,
                    source = excluded.source,
                    country = excluded.country,
                    sector = excluded.sector,
                    notes = excluded.notes,
                    updated_at = datetime('now');
                """,
                (a.ticker, a.name, a.market, a.currency, a.source, a.country, a.sector, a.notes),
            )
            count += cur.rowcount
    return count


def save_transactions(
    transactions: List[Transaction],
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db"
) -> int:
    """
    Persiste las transacciones contables garantizando integridad referencial e idempotencia.
    
    Salvaguarda: si un activo no existe aún en assets, crea un stub preliminar
    para evitar violaciones de clave foránea.
    """
    if not transactions:
        return 0

    conn = get_connection(db_path)
    count = 0
    with conn:
        for t in transactions:
            ticker_upper = t.ticker.strip().upper()
            is_eu = ticker_upper.endswith((".MC", ".DE", ".AS", ".PA", ".L", ".MI", ".SW"))
            auto_market = "EUROPE" if is_eu else "US"
            auto_source = "YFINANCE" if is_eu else "ALPACA"

            # Asegurar que el activo padre existe en la tabla assets
            conn.execute(
                """
                INSERT OR IGNORE INTO assets (ticker, name, market, currency, source)
                VALUES (?, ?, ?, ?, ?);
                """,
                (ticker_upper, ticker_upper, auto_market, t.currency, auto_source),
            )

            gross = t.quantity * t.price
            cur = conn.execute(
                """
                INSERT INTO transactions (date, ticker, trans_type, quantity, price, gross_amount, commission, currency, notes, excel_row)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(date, ticker, trans_type, quantity, price, commission, currency) DO UPDATE SET
                    gross_amount = excluded.gross_amount,
                    notes = excluded.notes,
                    excel_row = excluded.excel_row;
                """,
                (
                    t.date,
                    ticker_upper,
                    t.trans_type,
                    t.quantity,
                    t.price,
                    gross,
                    t.commission,
                    t.currency,
                    t.notes,
                    t.excel_row,
                ),
            )
            count += cur.rowcount
    return count


def get_max_price_date(
    ticker: str,
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db"
) -> Optional[str]:
    """Obtiene la fecha más reciente con cotización diaria almacenada para un activo."""
    conn = get_connection(db_path)
    cur = conn.execute("SELECT MAX(date) FROM daily_prices WHERE ticker = ?", (ticker.strip().upper(),))
    row = cur.fetchone()
    return row[0] if row and row[0] else None


def get_max_fx_date(
    pair: str,
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db"
) -> Optional[str]:
    """Obtiene la fecha más reciente con tipo de cambio almacenado para un par de divisas."""
    conn = get_connection(db_path)
    clean_pair = pair.strip().upper()
    cur = conn.execute(
        "SELECT MAX(date) FROM daily_fx_rates WHERE currency_pair = ? OR from_currency = ?",
        (clean_pair, clean_pair[:3] if len(clean_pair) >= 3 else clean_pair),
    )
    row = cur.fetchone()
    return row[0] if row and row[0] else None


def get_min_transaction_date(
    ticker: Optional[str] = None,
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db"
) -> Optional[str]:
    """Obtiene la fecha de la transacción contable más antigua (global o por activo)."""
    conn = get_connection(db_path)
    if ticker:
        cur = conn.execute("SELECT MIN(date) FROM transactions WHERE ticker = ?", (ticker.strip().upper(),))
    else:
        cur = conn.execute("SELECT MIN(date) FROM transactions")
    row = cur.fetchone()
    return row[0] if row and row[0] else None


def insert_daily_prices(
    prices: List[Dict[str, Any]],
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db"
) -> int:
    """
    Inserta o actualiza precios diarios con garantía estricta de cero duplicados (UPSERT).
    """
    if not prices:
        return 0

    conn = get_connection(db_path)
    count = 0
    with conn:
        for p in prices:
            ticker_val = p.get("ticker") or p.get("symbol")
            if not ticker_val:
                continue
            ticker = ticker_val.strip().upper()
            date = p.get("date") or p.get("timestamp")
            if hasattr(date, "strftime"):
                date = date.strftime("%Y-%m-%d")
            else:
                date = str(date)[:10]

            open_px = p.get("open")
            high_px = p.get("high")
            low_px = p.get("low")
            close_px = p.get("close")
            adj_close_px = p.get("adj_close", close_px)
            volume = p.get("volume", 0.0)
            source = p.get("source", "ALPACA")

            is_eu = ticker.endswith((".MC", ".DE", ".AS", ".PA", ".L", ".MI", ".SW"))
            auto_market = "EUROPE" if is_eu else "US"
            auto_curr = "EUR" if is_eu else "USD"

            # Salvaguarda de clave foránea
            conn.execute(
                """
                INSERT OR IGNORE INTO assets (ticker, name, market, currency, source)
                VALUES (?, ?, ?, ?, ?);
                """,
                (ticker, ticker, auto_market, auto_curr, source),
            )

            conn.execute(
                """
                INSERT INTO daily_prices (ticker, date, open, high, low, close, adj_close, volume, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, date) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    adj_close = excluded.adj_close,
                    volume = excluded.volume,
                    source = excluded.source;
                """,
                (ticker, date, open_px, high_px, low_px, close_px, adj_close_px, volume, source),
            )
            count += 1
    return count


def insert_daily_fx_rates(
    rates: List[Dict[str, Any]],
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db"
) -> int:
    """
    Inserta o actualiza tipos de cambio diarios hacia EUR con garantía de cero duplicados.
    """
    if not rates:
        return 0

    conn = get_connection(db_path)
    count = 0
    with conn:
        for r in rates:
            pair = r.get("currency_pair") or r.get("pair")
            if not pair:
                continue
            pair = pair.strip().upper()
            date = r.get("date")
            if hasattr(date, "strftime"):
                date = date.strftime("%Y-%m-%d")
            else:
                date = str(date)[:10]

            rate = r.get("rate")
            from_curr = r.get("from_currency") or (pair[:3] if len(pair) >= 3 else "USD")
            to_curr = r.get("to_currency", "EUR")
            source = r.get("source", "YFINANCE")

            conn.execute(
                """
                INSERT INTO daily_fx_rates (currency_pair, date, rate, from_currency, to_currency, source)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(currency_pair, date) DO UPDATE SET
                    rate = excluded.rate,
                    from_currency = excluded.from_currency,
                    to_currency = excluded.to_currency,
                    source = excluded.source;
                """,
                (pair, date, rate, from_curr, to_curr, source),
            )
            count += 1
    return count


def get_all_assets(
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db"
) -> List[AssetInfo]:
    """Recupera la lista completa de activos registrados en la base de datos."""
    from src.portfolio.models import AssetInfo

    conn = get_connection(db_path)
    cur = conn.execute("SELECT ticker, name, market, currency, country, sector, notes FROM assets ORDER BY ticker")
    rows = cur.fetchall()
    return [
        AssetInfo(
            ticker=row["ticker"],
            name=row["name"],
            market=row["market"],
            currency=row["currency"],
            country=row["country"] or "",
            sector=row["sector"] or "",
            notes=row["notes"] or "",
        )
        for row in rows
    ]


def get_active_tickers(
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db"
) -> List[str]:
    """Devuelve la lista de tickers que tienen activos o transacciones registradas."""
    conn = get_connection(db_path)
    cur = conn.execute("SELECT DISTINCT ticker FROM assets UNION SELECT DISTINCT ticker FROM transactions ORDER BY 1")
    return [row[0] for row in cur.fetchall()]


def log_sync_event(
    db_path: Union[str, Path, sqlite3.Connection],
    ticker: Optional[str],
    source: str,
    status: str,
    start_date: Optional[str],
    end_date: Optional[str],
    rows_inserted: int,
    message: str,
) -> None:
    """Registra una operación en la tabla de auditoría sync_log."""
    conn = get_connection(db_path)
    with conn:
        conn.execute(
            """
            INSERT INTO sync_log (ticker, source, status, start_date, end_date, rows_inserted, message)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (ticker, source, status, start_date, end_date, rows_inserted, message),
        )
