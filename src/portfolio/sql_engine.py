"""
src/portfolio/sql_engine.py - Motor analítico de cálculos de cartera en SQL.

Proporciona consultas de alta fidelidad apoyadas en SQL y CTEs recursivas sobre SQLite:
1. get_portfolio_positions: Posiciones abiertas, coste medio ponderado (PMP en divisa y EUR),
   precio de mercado, valor actual en EUR, P&L latente/realizado, dividendos, comisiones,
   rentabilidad total y peso en cartera.
2. get_portfolio_evolution: Serie temporal diaria de valoración en EUR (capital invertido,
   patrimonio total, P&L diario y acumulado, rentabilidad acumulada %).
3. get_portfolio_allocation: Desglose de distribución patrimonial por activo, país, sector y divisa.
4. get_asset_history: Histórico de precios enriquecido con indicadores técnicos.
5. calculate_portfolio_summary_kpis: Diccionario ejecutivo de KPIs consolidados.

Soporta polimorfismo total en conexiones (ruta str, Path o sqlite3.Connection activa).
"""

from pathlib import Path
import sqlite3
from typing import Any, Dict, Literal, Optional, Union

import numpy as np
import pandas as pd

from src.market.indicators import add_all_indicators, calculate_drawdown


def _resolve_connection(db_or_conn: Union[str, Path, sqlite3.Connection]) -> sqlite3.Connection:
    """Resuelve la conexión SQLite desacoplada de imports circulares."""
    if isinstance(db_or_conn, sqlite3.Connection):
        db_or_conn.row_factory = sqlite3.Row
        db_or_conn.execute("PRAGMA foreign_keys = ON;")
        return db_or_conn
    from src.db.repository import get_connection
    return get_connection(db_or_conn)


POSITIONS_SQL = """
WITH RECURSIVE
filtered_tx AS (
    SELECT 
        t.id, t.date, t.ticker, t.trans_type, t.quantity, t.price, t.commission, t.currency,
        COALESCE(
            CASE WHEN t.currency = 'EUR' THEN 1.0 END,
            (SELECT rate FROM daily_fx_rates 
             WHERE (from_currency = t.currency OR currency_pair LIKE t.currency || '%EUR%') 
               AND date <= t.date 
             ORDER BY date DESC LIMIT 1),
            (SELECT 1.0 / rate FROM daily_fx_rates 
             WHERE currency_pair LIKE 'EUR%' || t.currency || '%' 
               AND date <= t.date 
             ORDER BY date DESC LIMIT 1),
            1.0
        ) AS tx_fx_rate
    FROM transactions t
    WHERE t.trans_type IN ('COMPRA', 'VENTA')
      AND (:as_of_date IS NULL OR t.date <= :as_of_date)
),
numbered_tx AS (
    SELECT 
        id, date, ticker, trans_type, quantity, price, commission, currency, tx_fx_rate,
        ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date, id) AS seq
    FROM filtered_tx
),
ledger AS (
    -- Caso base: primera transacción de cada activo
    SELECT 
        id, date, ticker, trans_type, quantity, price, commission, currency, tx_fx_rate, seq,
        CASE WHEN trans_type = 'COMPRA' THEN quantity ELSE -quantity END AS current_shares,
        CASE WHEN trans_type = 'COMPRA' THEN (quantity * price) ELSE 0.0 END AS current_cost_curr,
        CASE WHEN trans_type = 'COMPRA' THEN price ELSE 0.0 END AS avg_cost_curr,
        CASE WHEN trans_type = 'COMPRA' THEN (quantity * price * tx_fx_rate) ELSE 0.0 END AS current_cost_eur,
        CASE WHEN trans_type = 'COMPRA' THEN (price * tx_fx_rate) ELSE 0.0 END AS avg_cost_eur,
        CASE WHEN trans_type = 'VENTA' THEN (quantity * (price * tx_fx_rate - price * tx_fx_rate)) ELSE 0.0 END AS realized_pnl_eur
    FROM numbered_tx WHERE seq = 1

    UNION ALL

    -- Paso recursivo: transacciones sucesivas en orden cronológico
    SELECT 
        t.id, t.date, t.ticker, t.trans_type, t.quantity, t.price, t.commission, t.currency, t.tx_fx_rate, t.seq,
        CASE 
            WHEN t.trans_type = 'COMPRA' THEN l.current_shares + t.quantity
            WHEN t.trans_type = 'VENTA' THEN MAX(0.0, l.current_shares - t.quantity)
            ELSE l.current_shares
        END,
        CASE 
            WHEN t.trans_type = 'COMPRA' THEN l.current_cost_curr + (t.quantity * t.price)
            WHEN t.trans_type = 'VENTA' THEN 
                CASE WHEN l.current_shares - t.quantity <= 0.000001 THEN 0.0 
                     ELSE MAX(0.0, l.current_cost_curr - (t.quantity * l.avg_cost_curr)) END
            ELSE l.current_cost_curr
        END,
        CASE 
            WHEN t.trans_type = 'COMPRA' THEN (l.current_cost_curr + (t.quantity * t.price)) / (l.current_shares + t.quantity)
            WHEN t.trans_type = 'VENTA' THEN
                CASE WHEN l.current_shares - t.quantity <= 0.000001 THEN 0.0 ELSE l.avg_cost_curr END
            ELSE l.avg_cost_curr
        END,
        CASE 
            WHEN t.trans_type = 'COMPRA' THEN l.current_cost_eur + (t.quantity * t.price * t.tx_fx_rate)
            WHEN t.trans_type = 'VENTA' THEN 
                CASE WHEN l.current_shares - t.quantity <= 0.000001 THEN 0.0 
                     ELSE MAX(0.0, l.current_cost_eur - (t.quantity * l.avg_cost_eur)) END
            ELSE l.current_cost_eur
        END,
        CASE 
            WHEN t.trans_type = 'COMPRA' THEN (l.current_cost_eur + (t.quantity * t.price * t.tx_fx_rate)) / (l.current_shares + t.quantity)
            WHEN t.trans_type = 'VENTA' THEN
                CASE WHEN l.current_shares - t.quantity <= 0.000001 THEN 0.0 ELSE l.avg_cost_eur END
            ELSE l.avg_cost_eur
        END,
        CASE 
            WHEN t.trans_type = 'VENTA' THEN (t.quantity * (t.price * t.tx_fx_rate - l.avg_cost_eur))
            ELSE 0.0
        END
    FROM numbered_tx t
    JOIN ledger l ON t.ticker = l.ticker AND t.seq = l.seq + 1
),
latest_ledger AS (
    SELECT l.*
    FROM ledger l
    INNER JOIN (
        SELECT ticker, MAX(seq) AS max_seq
        FROM ledger
        GROUP BY ticker
    ) m ON l.ticker = m.ticker AND l.seq = m.max_seq
),
realized_totals AS (
    SELECT ticker, SUM(realized_pnl_eur) AS total_realized_pnl_eur
    FROM ledger
    WHERE trans_type = 'VENTA'
    GROUP BY ticker
),
dividends_totals AS (
    SELECT 
        t.ticker, 
        SUM(
            (CASE WHEN t.quantity > 0 AND t.price > 0 THEN t.quantity * t.price 
                  WHEN t.gross_amount > 0 THEN t.gross_amount 
                  ELSE t.price END) * 
            COALESCE(
                CASE WHEN t.currency = 'EUR' THEN 1.0 END,
                (SELECT rate FROM daily_fx_rates 
                 WHERE (from_currency = t.currency OR currency_pair LIKE t.currency || '%EUR%') 
                   AND date <= t.date 
                 ORDER BY date DESC LIMIT 1),
                1.0
            )
        ) AS total_dividends_eur
    FROM transactions t
    WHERE t.trans_type = 'DIVIDENDO'
      AND (:as_of_date IS NULL OR t.date <= :as_of_date)
    GROUP BY t.ticker
),
fees_totals AS (
    SELECT 
        t.ticker, 
        SUM(
            (CASE WHEN t.trans_type = 'COMISION' AND t.commission = 0 THEN t.price ELSE t.commission END) * 
            COALESCE(
                CASE WHEN t.currency = 'EUR' THEN 1.0 END,
                (SELECT rate FROM daily_fx_rates 
                 WHERE (from_currency = t.currency OR currency_pair LIKE t.currency || '%EUR%') 
                   AND date <= t.date 
                 ORDER BY date DESC LIMIT 1),
                1.0
            )
        ) AS total_fees_eur
    FROM transactions t
    WHERE (:as_of_date IS NULL OR t.date <= :as_of_date)
    GROUP BY t.ticker
),
latest_prices AS (
    SELECT 
        dp.ticker,
        dp.close AS last_price_currency
    FROM daily_prices dp
    INNER JOIN (
        SELECT ticker, MAX(date) AS max_date
        FROM daily_prices
        WHERE (:as_of_date IS NULL OR date <= :as_of_date)
        GROUP BY ticker
    ) mp ON dp.ticker = mp.ticker AND dp.date = mp.max_date
)
SELECT 
    a.ticker,
    a.name,
    a.market,
    a.currency,
    COALESCE(a.country, '') AS country,
    COALESCE(a.sector, '') AS sector,
    ll.current_shares AS shares,
    ll.avg_cost_curr AS avg_cost_currency,
    ll.avg_cost_eur AS avg_cost_eur,
    ll.current_cost_eur AS cost_basis_eur,
    COALESCE(lp.last_price_currency, ll.avg_cost_curr) AS last_price_currency,
    COALESCE(
        CASE WHEN a.currency = 'EUR' THEN 1.0 END,
        (SELECT rate FROM daily_fx_rates 
         WHERE (from_currency = a.currency OR currency_pair LIKE a.currency || '%EUR%') 
           AND (:as_of_date IS NULL OR date <= :as_of_date) 
         ORDER BY date DESC LIMIT 1),
        (SELECT 1.0 / rate FROM daily_fx_rates 
         WHERE currency_pair LIKE 'EUR%' || a.currency || '%' 
           AND (:as_of_date IS NULL OR date <= :as_of_date) 
         ORDER BY date DESC LIMIT 1),
        1.0
    ) AS current_fx_rate,
    COALESCE(rt.total_realized_pnl_eur, 0.0) AS realized_pnl_eur,
    COALESCE(dt.total_dividends_eur, 0.0) AS dividends_eur,
    COALESCE(ft.total_fees_eur, 0.0) AS fees_eur
FROM latest_ledger ll
JOIN assets a ON ll.ticker = a.ticker
LEFT JOIN latest_prices lp ON a.ticker = lp.ticker
LEFT JOIN realized_totals rt ON a.ticker = rt.ticker
LEFT JOIN dividends_totals dt ON a.ticker = dt.ticker
LEFT JOIN fees_totals ft ON a.ticker = ft.ticker
WHERE ll.current_shares > 0.000001
ORDER BY a.ticker;
"""


def get_portfolio_positions(
    db_path_or_conn: Union[str, Path, sqlite3.Connection],
    as_of_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Calcula en SQL las posiciones vivas de la cartera y sus métricas financieras:
    - shares: Número de acciones vivas (> 0).
    - avg_cost_currency: Coste medio ponderado en divisa nativa.
    - avg_cost_eur: Coste medio ponderado computado a los tipos de cambio de compra.
    - last_price_currency: Último precio de cotización registrado.
    - last_price_eur: Precio actual convertido a EUR.
    - market_value_eur: Valoración patrimonial de la posición en EUR.
    - latent_pnl_eur: Plusvalía/minusvalía latente en EUR.
    - latent_pnl_pct: Plusvalía/minusvalía latente en porcentaje %.
    - realized_pnl_eur: Ganancia acumulada de ventas anteriores en EUR.
    - dividends_eur: Dividendos acumulados cobrados del valor en EUR.
    - fees_eur: Comisiones acumuladas atribuidas al valor en EUR.
    - total_return_eur: Retorno económico neto total en EUR.
    - total_return_pct: Retorno económico total en porcentaje %.
    - weight_pct: Peso porcentual de la posición sobre el total de la cartera.

    Args:
        db_path_or_conn: Ruta a la base de datos o conexión SQLite activa.
        as_of_date: Fecha de valoración ISO 'YYYY-MM-DD' (opcional, por defecto más reciente).

    Returns:
        pd.DataFrame con las posiciones abiertas y sus columnas calculadas.
    """
    conn = _resolve_connection(db_path_or_conn)
    df = pd.read_sql_query(POSITIONS_SQL, conn, params={"as_of_date": as_of_date})

    expected_cols = [
        "ticker", "name", "market", "currency", "country", "sector",
        "shares", "avg_cost_currency", "avg_cost_eur", "cost_basis_eur",
        "last_price_currency", "last_price_eur", "market_value_eur",
        "latent_pnl_eur", "latent_pnl_pct", "realized_pnl_eur",
        "dividends_eur", "fees_eur", "total_return_eur", "total_return_pct",
        "weight_pct"
    ]

    if df.empty:
        return pd.DataFrame(columns=expected_cols)

    # Conversión y cálculos finales en EUR
    df["last_price_eur"] = df["last_price_currency"] * df["current_fx_rate"]
    df["market_value_eur"] = df["shares"] * df["last_price_eur"]
    df["latent_pnl_eur"] = df["market_value_eur"] - df["cost_basis_eur"]
    
    # Evitar divisiones por cero en porcentajes
    df["latent_pnl_pct"] = np.where(
        df["cost_basis_eur"] > 0.0001,
        (df["latent_pnl_eur"] / df["cost_basis_eur"]) * 100.0,
        0.0
    )
    
    df["total_return_eur"] = (
        df["latent_pnl_eur"] + df["realized_pnl_eur"] + df["dividends_eur"] - df["fees_eur"]
    )
    df["total_return_pct"] = np.where(
        df["cost_basis_eur"] > 0.0001,
        (df["total_return_eur"] / df["cost_basis_eur"]) * 100.0,
        0.0
    )

    total_market_val = df["market_value_eur"].sum()
    df["weight_pct"] = np.where(
        total_market_val > 0.0001,
        (df["market_value_eur"] / total_market_val) * 100.0,
        0.0
    )

    # Reordenar columnas según contrato
    return df[expected_cols]


EVOLUTION_SQL = """
WITH RECURSIVE
filtered_tx AS (
    SELECT 
        t.id, t.date, t.ticker, t.trans_type, t.quantity, t.price, t.commission, t.currency,
        COALESCE(
            CASE WHEN t.currency = 'EUR' THEN 1.0 END,
            (SELECT rate FROM daily_fx_rates 
             WHERE (from_currency = t.currency OR currency_pair LIKE t.currency || '%EUR%') 
               AND date <= t.date 
             ORDER BY date DESC LIMIT 1),
            1.0
        ) AS tx_fx_rate
    FROM transactions t
    WHERE t.trans_type IN ('COMPRA', 'VENTA')
),
numbered_tx AS (
    SELECT 
        id, date, ticker, trans_type, quantity, price, commission, currency, tx_fx_rate,
        ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date, id) AS seq
    FROM filtered_tx
),
ledger AS (
    SELECT 
        id, date, ticker, trans_type, quantity, price, commission, currency, tx_fx_rate, seq,
        CASE WHEN trans_type = 'COMPRA' THEN quantity ELSE -quantity END AS current_shares,
        CASE WHEN trans_type = 'COMPRA' THEN (quantity * price) ELSE 0.0 END AS current_cost_curr,
        CASE WHEN trans_type = 'COMPRA' THEN price ELSE 0.0 END AS avg_cost_curr,
        CASE WHEN trans_type = 'COMPRA' THEN (quantity * price * tx_fx_rate) ELSE 0.0 END AS current_cost_eur,
        CASE WHEN trans_type = 'COMPRA' THEN (price * tx_fx_rate) ELSE 0.0 END AS avg_cost_eur,
        CASE WHEN trans_type = 'VENTA' THEN (quantity * (price * tx_fx_rate - price * tx_fx_rate)) ELSE 0.0 END AS realized_pnl_eur
    FROM numbered_tx WHERE seq = 1

    UNION ALL

    SELECT 
        t.id, t.date, t.ticker, t.trans_type, t.quantity, t.price, t.commission, t.currency, t.tx_fx_rate, t.seq,
        CASE 
            WHEN t.trans_type = 'COMPRA' THEN l.current_shares + t.quantity
            WHEN t.trans_type = 'VENTA' THEN MAX(0.0, l.current_shares - t.quantity)
            ELSE l.current_shares
        END,
        CASE 
            WHEN t.trans_type = 'COMPRA' THEN l.current_cost_curr + (t.quantity * t.price)
            WHEN t.trans_type = 'VENTA' THEN 
                CASE WHEN l.current_shares - t.quantity <= 0.000001 THEN 0.0 
                     ELSE MAX(0.0, l.current_cost_curr - (t.quantity * l.avg_cost_curr)) END
            ELSE l.current_cost_curr
        END,
        CASE 
            WHEN t.trans_type = 'COMPRA' THEN (l.current_cost_curr + (t.quantity * t.price)) / (l.current_shares + t.quantity)
            WHEN t.trans_type = 'VENTA' THEN
                CASE WHEN l.current_shares - t.quantity <= 0.000001 THEN 0.0 ELSE l.avg_cost_curr END
            ELSE l.avg_cost_curr
        END,
        CASE 
            WHEN t.trans_type = 'COMPRA' THEN l.current_cost_eur + (t.quantity * t.price * t.tx_fx_rate)
            WHEN t.trans_type = 'VENTA' THEN 
                CASE WHEN l.current_shares - t.quantity <= 0.000001 THEN 0.0 
                     ELSE MAX(0.0, l.current_cost_eur - (t.quantity * l.avg_cost_eur)) END
            ELSE l.current_cost_eur
        END,
        CASE 
            WHEN t.trans_type = 'COMPRA' THEN (l.current_cost_eur + (t.quantity * t.price * t.tx_fx_rate)) / (l.current_shares + t.quantity)
            WHEN t.trans_type = 'VENTA' THEN
                CASE WHEN l.current_shares - t.quantity <= 0.000001 THEN 0.0 ELSE l.avg_cost_eur END
            ELSE l.avg_cost_eur
        END,
        CASE 
            WHEN t.trans_type = 'VENTA' THEN (t.quantity * (t.price * t.tx_fx_rate - l.avg_cost_eur))
            ELSE 0.0
        END
    FROM numbered_tx t
    JOIN ledger l ON t.ticker = l.ticker AND t.seq = l.seq + 1
),
calendar_dates AS (
    SELECT DISTINCT date
    FROM (
        SELECT date FROM daily_prices
        UNION
        SELECT date FROM transactions
    )
    WHERE (:start_date IS NULL OR date >= :start_date)
      AND (:end_date IS NULL OR date <= :end_date)
      AND date >= (SELECT MIN(date) FROM transactions)
),
active_tickers AS (
    SELECT DISTINCT ticker FROM ledger
),
date_ticker_grid AS (
    SELECT d.date, t.ticker
    FROM calendar_dates d
    CROSS JOIN active_tickers t
),
grid_with_state AS (
    SELECT 
        g.date,
        g.ticker,
        a.currency,
        (
            SELECT l.current_shares
            FROM ledger l
            WHERE l.ticker = g.ticker AND l.date <= g.date
            ORDER BY l.date DESC, l.id DESC
            LIMIT 1
        ) AS shares,
        (
            SELECT l.avg_cost_eur
            FROM ledger l
            WHERE l.ticker = g.ticker AND l.date <= g.date
            ORDER BY l.date DESC, l.id DESC
            LIMIT 1
        ) AS avg_cost_eur,
        COALESCE(
            (
                SELECT dp.close
                FROM daily_prices dp
                WHERE dp.ticker = g.ticker AND dp.date <= g.date
                ORDER BY dp.date DESC
                LIMIT 1
            ),
            (
                SELECT l.avg_cost_curr
                FROM ledger l
                WHERE l.ticker = g.ticker AND l.date <= g.date
                ORDER BY l.date DESC, l.id DESC
                LIMIT 1
            )
        ) AS close_price,
        COALESCE(
            CASE WHEN a.currency = 'EUR' THEN 1.0 END,
            (SELECT fx.rate
             FROM daily_fx_rates fx
             WHERE (fx.from_currency = a.currency OR fx.currency_pair LIKE a.currency || '%EUR%')
               AND fx.date <= g.date
             ORDER BY fx.date DESC
             LIMIT 1),
            1.0
        ) AS fx_rate
    FROM date_ticker_grid g
    JOIN assets a ON g.ticker = a.ticker
),
daily_valuation AS (
    SELECT 
        date,
        SUM(COALESCE(shares, 0.0) * COALESCE(avg_cost_eur, 0.0)) AS invested_capital_eur,
        SUM(COALESCE(shares, 0.0) * COALESCE(close_price, 0.0) * COALESCE(fx_rate, 1.0)) AS total_value_eur
    FROM grid_with_state
    GROUP BY date
)
SELECT 
    date,
    invested_capital_eur,
    total_value_eur,
    (total_value_eur - invested_capital_eur) AS total_pnl_eur,
    CASE 
        WHEN invested_capital_eur > 0.0001 
        THEN ((total_value_eur - invested_capital_eur) / invested_capital_eur) * 100.0 
        ELSE 0.0 
    END AS cumulative_return_pct
FROM daily_valuation
WHERE invested_capital_eur > 0.0001 OR total_value_eur > 0.0001
ORDER BY date ASC;
"""


def get_portfolio_evolution(
    db_path_or_conn: Union[str, Path, sqlite3.Connection],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Calcula la serie histórica diaria de valoración de la cartera en EUR:
    - date: Fecha ISO 'YYYY-MM-DD'.
    - invested_capital_eur: Coste base acumulado de las posiciones vivas en esa fecha.
    - total_value_eur: Valor de mercado consolidado de todas las posiciones en EUR.
    - daily_pnl_eur: Variación del valor liquidativo frente al día anterior.
    - total_pnl_eur: Plusvalía/minusvalía total acumulada en EUR.
    - cumulative_return_pct: Rentabilidad porcentual acumulada frente al capital invertido.

    Args:
        db_path_or_conn: Ruta a la base de datos o conexión SQLite activa.
        start_date: Fecha inicial ISO 'YYYY-MM-DD' (opcional).
        end_date: Fecha final ISO 'YYYY-MM-DD' (opcional).

    Returns:
        pd.DataFrame con la evolución temporal del patrimonio.
    """
    conn = _resolve_connection(db_path_or_conn)
    df = pd.read_sql_query(
        EVOLUTION_SQL,
        conn,
        params={"start_date": start_date, "end_date": end_date},
    )

    expected_cols = [
        "date", "invested_capital_eur", "total_value_eur",
        "daily_pnl_eur", "total_pnl_eur", "cumulative_return_pct"
    ]

    if df.empty:
        return pd.DataFrame(columns=expected_cols)

    # Cálculo del P&L diario por diferencia finita
    df["daily_pnl_eur"] = df["total_value_eur"].diff().fillna(0.0)

    return df[expected_cols]


def get_portfolio_allocation(
    db_path_or_conn: Union[str, Path, sqlite3.Connection],
    group_by: Literal["asset", "country", "sector", "currency"] = "asset",
) -> pd.DataFrame:
    """
    Agrupa la distribución de la cartera por una dimensión analítica:
    - 'asset': Por ticker individual.
    - 'country': Por país de origen.
    - 'sector': Por sector económico.
    - 'currency': Por divisa de cotización.

    Args:
        db_path_or_conn: Ruta a la base de datos o conexión SQLite activa.
        group_by: Dimensión de agregación ('asset', 'country', 'sector', 'currency').

    Returns:
        pd.DataFrame con las columnas [group_by, 'market_value_eur', 'weight_pct'] ordenado descendente.
    """
    positions = get_portfolio_positions(db_path_or_conn)
    dim_col = group_by.lower().strip()

    if dim_col in ("asset", "ticker", "symbol"):
        target_col = "ticker"
    elif dim_col in ("country", "pais"):
        target_col = "country"
    elif dim_col in ("sector", "industria"):
        target_col = "sector"
    elif dim_col in ("currency", "divisa", "moneda"):
        target_col = "currency"
    else:
        raise ValueError(f"Dimensión de asignación '{group_by}' no soportada. Valores: 'asset', 'country', 'sector', 'currency'.")

    result_cols = [dim_col, "market_value_eur", "weight_pct"]

    if positions.empty:
        return pd.DataFrame(columns=result_cols)

    # Normalizar valores vacíos
    pos_copy = positions.copy()
    pos_copy[target_col] = pos_copy[target_col].replace("", "Otros").fillna("Otros")

    grouped = (
        pos_copy.groupby(target_col, as_index=False)["market_value_eur"]
        .sum()
        .sort_values(by="market_value_eur", ascending=False)
    )

    total_market = grouped["market_value_eur"].sum()
    grouped["weight_pct"] = np.where(
        total_market > 0.0001,
        (grouped["market_value_eur"] / total_market) * 100.0,
        0.0
    )

    grouped = grouped.rename(columns={target_col: dim_col})
    return grouped[result_cols].reset_index(drop=True)


def get_asset_history(
    ticker: str,
    db_path_or_conn: Union[str, Path, sqlite3.Connection],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Obtiene la serie temporal de precios diarios de un activo y le adjunta todos
    los indicadores técnicos calculados (SMA, EMA, RSI, Volatilidad, Drawdown).

    Args:
        ticker: Símbolo bursátil del activo (ej. 'AAPL', 'SAN.MC').
        db_path_or_conn: Ruta a la base de datos o conexión SQLite activa.
        start_date: Fecha inicial ISO 'YYYY-MM-DD' (opcional).
        end_date: Fecha final ISO 'YYYY-MM-DD' (opcional).

    Returns:
        pd.DataFrame con precios OHLCV y columnas de indicadores adjuntas.
    """
    conn = _resolve_connection(db_path_or_conn)
    clean_ticker = ticker.strip().upper()

    query = """
    SELECT date, open, high, low, close, adj_close, volume, source
    FROM daily_prices
    WHERE ticker = :ticker
      AND (:start_date IS NULL OR date >= :start_date)
      AND (:end_date IS NULL OR date <= :end_date)
    ORDER BY date ASC;
    """

    df = pd.read_sql_query(
        query,
        conn,
        params={"ticker": clean_ticker, "start_date": start_date, "end_date": end_date},
    )

    if df.empty:
        base_cols = ["date", "open", "high", "low", "close", "adj_close", "volume", "source"]
        indicator_cols = ["sma_20", "sma_50", "ema_20", "rsi_14", "volatility_30d", "drawdown_pct"]
        return pd.DataFrame(columns=base_cols + indicator_cols)

    return add_all_indicators(df)


def calculate_portfolio_summary_kpis(
    positions_df: pd.DataFrame,
    evolution_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Calcula el resumen ejecutivo de indicadores clave de rendimiento (KPIs) de la cartera:
    - total_value_eur: Valor actual total de mercado en EUR.
    - invested_capital: Coste base total invertido en EUR.
    - latent_pnl: Plusvalía/minusvalía latente en EUR.
    - realized_pnl: Plusvalía/minusvalía realizada consolidada en EUR.
    - dividends: Dividendos acumulados cobrados en EUR.
    - fees: Comisiones y corretajes pagados en EUR.
    - total_pnl: Beneficio neto total de la cartera en EUR.
    - total_return_pct: Rentabilidad global en porcentaje %.
    - annualized_return_pct: Tasa de retorno anualizada compuesta (CAGR %).
    - max_drawdown: Caída máxima histórica desde picos patrimoniales (%).

    Args:
        positions_df: DataFrame devuelto por get_portfolio_positions.
        evolution_df: DataFrame opcional devuelto por get_portfolio_evolution.

    Returns:
        Diccionario con los KPIs en formatos nativos y claves estandarizadas.
    """
    if positions_df is None or positions_df.empty:
        return {
            "total_value_eur": 0.0,
            "invested_capital": 0.0,
            "invested_capital_eur": 0.0,
            "latent_pnl": 0.0,
            "latent_pnl_eur": 0.0,
            "realized_pnl": 0.0,
            "realized_pnl_eur": 0.0,
            "dividends": 0.0,
            "dividends_eur": 0.0,
            "fees": 0.0,
            "fees_eur": 0.0,
            "total_pnl": 0.0,
            "total_pnl_eur": 0.0,
            "total_return_pct": 0.0,
            "annualized_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_drawdown": 0.0,
            "max_drawdown_pct": 0.0,
        }

    total_value_eur = float(positions_df["market_value_eur"].sum())
    
    if "cost_basis_eur" in positions_df.columns:
        invested_capital_eur = float(positions_df["cost_basis_eur"].sum())
    elif "shares" in positions_df.columns and "avg_cost_eur" in positions_df.columns:
        invested_capital_eur = float((positions_df["shares"] * positions_df["avg_cost_eur"]).sum())
    else:
        invested_capital_eur = 0.0

    latent_pnl_eur = float(positions_df["latent_pnl_eur"].sum()) if "latent_pnl_eur" in positions_df.columns else 0.0
    realized_pnl_eur = float(positions_df["realized_pnl_eur"].sum()) if "realized_pnl_eur" in positions_df.columns else 0.0
    dividends_eur = float(positions_df["dividends_eur"].sum()) if "dividends_eur" in positions_df.columns else 0.0
    fees_eur = float(positions_df["fees_eur"].sum()) if "fees_eur" in positions_df.columns else 0.0

    total_pnl_eur = latent_pnl_eur + realized_pnl_eur + dividends_eur - fees_eur
    total_return_pct = (total_pnl_eur / invested_capital_eur * 100.0) if invested_capital_eur > 0.0001 else 0.0

    # Cálculo de CAGR (Rentabilidad anualizada)
    annualized_return_pct = total_return_pct
    max_drawdown = 0.0

    if evolution_df is not None and not evolution_df.empty and "date" in evolution_df.columns:
        min_date_val = evolution_df["date"].min()
        max_date_val = evolution_df["date"].max()
        try:
            d_start = pd.to_datetime(min_date_val)
            d_end = pd.to_datetime(max_date_val)
            days = (d_end - d_start).days
            if days >= 30 and invested_capital_eur > 0.0001:
                years = days / 365.25
                multiplier = 1.0 + (total_return_pct / 100.0)
                if multiplier > 0:
                    annualized_return_pct = (multiplier ** (1.0 / years) - 1.0) * 100.0
                else:
                    annualized_return_pct = -100.0
        except Exception:
            annualized_return_pct = total_return_pct

        if "total_value_eur" in evolution_df.columns and len(evolution_df) > 0:
            _, mdd = calculate_drawdown(evolution_df["total_value_eur"], as_pct=True)
            max_drawdown = float(mdd)

    return {
        "total_value_eur": round(total_value_eur, 4),
        "invested_capital": round(invested_capital_eur, 4),
        "invested_capital_eur": round(invested_capital_eur, 4),
        "latent_pnl": round(latent_pnl_eur, 4),
        "latent_pnl_eur": round(latent_pnl_eur, 4),
        "realized_pnl": round(realized_pnl_eur, 4),
        "realized_pnl_eur": round(realized_pnl_eur, 4),
        "dividends": round(dividends_eur, 4),
        "dividends_eur": round(dividends_eur, 4),
        "fees": round(fees_eur, 4),
        "fees_eur": round(fees_eur, 4),
        "total_pnl": round(total_pnl_eur, 4),
        "total_pnl_eur": round(total_pnl_eur, 4),
        "total_return_pct": round(total_return_pct, 4),
        "annualized_return_pct": round(annualized_return_pct, 4),
        "cagr_pct": round(annualized_return_pct, 4),
        "max_drawdown": round(max_drawdown, 4),
        "max_drawdown_pct": round(max_drawdown, 4),
    }
