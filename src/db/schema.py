"""
src/db/schema.py - Definición del esquema DDL e inicialización de la base de datos SQLite.

Define las 5 tablas relacionales del proyecto:
1. assets: Catálogo maestro de activos (US y Europa).
2. transactions: Libro diario de movimientos contables con columna virtual 'type'.
3. daily_prices: Histórico de precios diarios con clave primaria compuesta (ticker, date).
4. daily_fx_rates: Histórico de tipos de cambio diarios hacia EUR con clave primaria (currency_pair, date).
5. sync_log: Auditoría de eventos de sincronización.
"""

import os
import sqlite3
from pathlib import Path
from typing import Union

SCHEMA_DDL = """
PRAGMA foreign_keys = ON;

-- 1. Catálogo Maestro de Activos
CREATE TABLE IF NOT EXISTS assets (
    ticker TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL,
    market TEXT NOT NULL CHECK(market IN ('US', 'EU', 'EUROPE')),
    currency TEXT NOT NULL CHECK(currency IN ('USD', 'EUR', 'GBP', 'CHF')),
    source TEXT NOT NULL CHECK(source IN ('ALPACA', 'YFINANCE')),
    country TEXT,
    sector TEXT,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 2. Libro Diario de Transacciones Contables
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL CHECK(date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
    ticker TEXT NOT NULL REFERENCES assets(ticker) ON UPDATE CASCADE ON DELETE RESTRICT,
    trans_type TEXT NOT NULL CHECK(trans_type IN ('COMPRA', 'VENTA', 'DIVIDENDO', 'COMISION')),
    type TEXT GENERATED ALWAYS AS (trans_type) VIRTUAL,
    quantity REAL NOT NULL DEFAULT 0.0 CHECK(quantity >= 0.0),
    price REAL NOT NULL DEFAULT 0.0 CHECK(price >= 0.0),
    gross_amount REAL NOT NULL DEFAULT 0.0 CHECK(gross_amount >= 0.0),
    commission REAL NOT NULL DEFAULT 0.0 CHECK(commission >= 0.0),
    currency TEXT NOT NULL CHECK(currency IN ('USD', 'EUR', 'GBP', 'CHF')),
    notes TEXT,
    excel_row INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    CONSTRAINT uq_transactions UNIQUE (date, ticker, trans_type, quantity, price, commission, currency)
);

-- 3. Histórico de Precios Diarios
CREATE TABLE IF NOT EXISTS daily_prices (
    ticker TEXT NOT NULL REFERENCES assets(ticker) ON UPDATE CASCADE ON DELETE CASCADE,
    date TEXT NOT NULL CHECK(date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
    open REAL CHECK(open >= 0.0),
    high REAL CHECK(high >= 0.0),
    low REAL CHECK(low >= 0.0),
    close REAL NOT NULL CHECK(close >= 0.0),
    adj_close REAL CHECK(adj_close >= 0.0),
    volume REAL CHECK(volume >= 0.0),
    source TEXT NOT NULL CHECK(source IN ('ALPACA', 'YFINANCE')),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (ticker, date)
);

-- 4. Histórico de Tipos de Cambio Diarios hacia EUR
CREATE TABLE IF NOT EXISTS daily_fx_rates (
    currency_pair TEXT NOT NULL,
    date TEXT NOT NULL CHECK(date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
    rate REAL NOT NULL CHECK(rate > 0.0),
    from_currency TEXT,
    to_currency TEXT NOT NULL DEFAULT 'EUR',
    source TEXT NOT NULL DEFAULT 'YFINANCE',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (currency_pair, date)
);

-- 5. Registro de Auditoría y Sincronizaciones
CREATE TABLE IF NOT EXISTS sync_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sync_time TEXT NOT NULL DEFAULT (datetime('now')),
    ticker TEXT,
    source TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('SUCCESS', 'WARNING', 'ERROR')),
    start_date TEXT,
    end_date TEXT,
    rows_inserted INTEGER NOT NULL DEFAULT 0,
    message TEXT
);

-- Índices de aceleración analítica
CREATE INDEX IF NOT EXISTS idx_prices_ticker_date ON daily_prices(ticker, date);
CREATE INDEX IF NOT EXISTS idx_prices_date ON daily_prices(date);
CREATE INDEX IF NOT EXISTS idx_fx_pair_date ON daily_fx_rates(currency_pair, date);
CREATE INDEX IF NOT EXISTS idx_fx_date ON daily_fx_rates(date);
CREATE INDEX IF NOT EXISTS idx_tx_ticker_date ON transactions(ticker, date);
CREATE INDEX IF NOT EXISTS idx_tx_date ON transactions(date);

-- ============================================================================
-- TABLAS DEL SISTEMA DE MACHINE LEARNING Y PRUEBAS SEMANALES (LUN-VIE)
-- ============================================================================

-- 6. Pruebas Semanales (1 por semana ISO, Lun-Vie, máx 10.000 $, máx 5 activos)
CREATE TABLE IF NOT EXISTS weekly_trials (
    trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
    week_code TEXT NOT NULL UNIQUE,
    monday_date TEXT NOT NULL CHECK(monday_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
    friday_date TEXT NOT NULL CHECK(friday_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
    execution_mode TEXT NOT NULL CHECK(execution_mode IN ('ALPACA_PAPER', 'WALK_FORWARD_SIM', 'LOCAL_SIM')),
    status TEXT NOT NULL CHECK(status IN ('PENDING_OPEN', 'ACTIVE', 'SURVEILLANCE', 'COMPLETED')),
    budget_usd REAL NOT NULL DEFAULT 10000.0 CHECK(budget_usd > 0.0 AND budget_usd <= 10000.01),
    invested_usd REAL NOT NULL DEFAULT 0.0 CHECK(invested_usd >= 0.0),
    cash_remaining_usd REAL NOT NULL DEFAULT 0.0 CHECK(cash_remaining_usd >= -0.05),
    num_assets INTEGER NOT NULL CHECK(num_assets BETWEEN 1 AND 5),
    random_seed INTEGER,
    realized_pnl_usd REAL NOT NULL DEFAULT 0.0,
    unrealized_pnl_usd REAL NOT NULL DEFAULT 0.0,
    total_return_pct REAL NOT NULL DEFAULT 0.0,
    hold_to_friday_pnl_usd REAL NOT NULL DEFAULT 0.0,
    hold_to_friday_return_pct REAL NOT NULL DEFAULT 0.0,
    ml_exit_alpha_usd REAL NOT NULL DEFAULT 0.0,
    benchmark_spy_return_pct REAL NOT NULL DEFAULT 0.0,
    exits_acertadas_count INTEGER NOT NULL DEFAULT 0,
    exit_accuracy_pct REAL NOT NULL DEFAULT 0.0,
    model_version TEXT,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 7. Posiciones Compradas en Cada Prueba Semanal + Auditoría de Vigilancia Post-Venta
CREATE TABLE IF NOT EXISTS trial_positions (
    position_id INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id INTEGER NOT NULL REFERENCES weekly_trials(trial_id) ON DELETE CASCADE,
    week_code TEXT NOT NULL,
    ticker TEXT NOT NULL,
    asset_name TEXT NOT NULL,
    asset_type TEXT NOT NULL CHECK(asset_type IN ('STOCK', 'ETF')),
    sector TEXT,
    status TEXT NOT NULL CHECK(status IN ('PENDING_BUY', 'OPEN', 'SOLD_WATCHING', 'CLOSED_AUDITED')),
    allocated_budget_usd REAL NOT NULL DEFAULT 0.0,
    weight_pct REAL NOT NULL DEFAULT 0.0,
    entry_date TEXT NOT NULL,
    entry_timestamp TEXT,
    entry_price REAL NOT NULL CHECK(entry_price >= 0.0),
    shares REAL NOT NULL CHECK(shares >= 0.0),
    invested_usd REAL NOT NULL CHECK(invested_usd >= 0.0),
    alpaca_buy_order_id TEXT,
    alpaca_buy_status TEXT,
    exit_date TEXT,
    exit_timestamp TEXT,
    exit_price REAL,
    exit_reason_code TEXT,
    exit_reason_detail TEXT,
    ml_exit_probability REAL,
    alpaca_sell_order_id TEXT,
    alpaca_sell_status TEXT,
    current_price REAL,
    realized_pnl_usd REAL NOT NULL DEFAULT 0.0,
    realized_return_pct REAL NOT NULL DEFAULT 0.0,
    friday_close_price REAL,
    hold_to_friday_pnl_usd REAL NOT NULL DEFAULT 0.0,
    hold_to_friday_return_pct REAL NOT NULL DEFAULT 0.0,
    vs_friday_diff_usd REAL NOT NULL DEFAULT 0.0,
    vs_friday_diff_pct REAL NOT NULL DEFAULT 0.0,
    week_high_price REAL,
    week_low_price REAL,
    post_sale_high_price REAL,
    post_sale_low_price REAL,
    post_sale_end_price REAL,
    post_sale_days_monitored INTEGER NOT NULL DEFAULT 0,
    missed_upside_pct REAL NOT NULL DEFAULT 0.0,
    avoided_drawdown_pct REAL NOT NULL DEFAULT 0.0,
    exit_efficiency_pct REAL NOT NULL DEFAULT 0.0,
    was_exit_accurate INTEGER,
    exit_verdict_label TEXT,
    exit_audit_summary TEXT,
    entry_features_json TEXT,
    exit_features_json TEXT,
    carried_over_to_parallel INTEGER NOT NULL DEFAULT 0,
    parallel_carry_id INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(trial_id, ticker)
);

-- 8. Bitácora Diaria de Tenencia y Vigilancia Post-Venta (para curvas y auditoría)
CREATE TABLE IF NOT EXISTS position_surveillance_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    position_id INTEGER NOT NULL REFERENCES trial_positions(position_id) ON DELETE CASCADE,
    trial_id INTEGER NOT NULL REFERENCES weekly_trials(trial_id) ON DELETE CASCADE,
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,
    day_index INTEGER NOT NULL,
    phase TEXT NOT NULL CHECK(phase IN ('HOLDING', 'AUTO_EXIT', 'POST_SALE_WEEK', 'POST_TRIAL_WATCH')),
    open_price REAL,
    high_price REAL,
    low_price REAL,
    close_price REAL NOT NULL,
    return_from_entry_pct REAL,
    delta_vs_exit_pct REAL,
    ml_sell_prob REAL,
    action_taken TEXT NOT NULL,
    notes TEXT,
    UNIQUE(position_id, date)
);

-- 9. Historial de Entrenamientos y Evaluación Comparativa de Modelos ML
CREATE TABLE IF NOT EXISTS ml_model_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    trained_at TEXT NOT NULL DEFAULT (datetime('now')),
    task_type TEXT NOT NULL CHECK(task_type IN ('EXIT_TIMING_CLF', 'WEEKLY_RETURN_REG', 'WEEKLY_WIN_CLF')),
    model_name TEXT NOT NULL,
    is_selected INTEGER NOT NULL DEFAULT 0,
    train_samples INTEGER NOT NULL DEFAULT 0,
    val_samples INTEGER NOT NULL DEFAULT 0,
    test_samples INTEGER NOT NULL DEFAULT 0,
    primary_metric_name TEXT NOT NULL,
    primary_metric_value REAL NOT NULL,
    metrics_json TEXT NOT NULL,
    artifact_path TEXT
);

-- 10. Recomendaciones de Inversión para la Siguiente Semana (Pasado + Expectativas Futuras, US $ y Europa €)
CREATE TABLE IF NOT EXISTS weekly_recommendations (
    rec_id INTEGER PRIMARY KEY AUTOINCREMENT,
    generated_at TEXT NOT NULL DEFAULT (datetime('now')),
    target_week_code TEXT NOT NULL,
    target_monday TEXT NOT NULL,
    target_friday TEXT NOT NULL,
    rank_order INTEGER NOT NULL,
    ticker TEXT NOT NULL,
    asset_name TEXT NOT NULL,
    asset_type TEXT NOT NULL CHECK(asset_type IN ('STOCK', 'ETF')),
    sector TEXT,
    market TEXT NOT NULL DEFAULT 'US',
    currency TEXT NOT NULL DEFAULT 'USD',
    country TEXT DEFAULT 'Estados Unidos',
    alpaca_tradable INTEGER NOT NULL DEFAULT 1,
    last_close_price REAL NOT NULL,
    last_close_eur REAL,
    composite_ml_score REAL NOT NULL,
    predicted_return_5d_pct REAL NOT NULL,
    predicted_win_prob REAL NOT NULL,
    ci_low_5d_pct REAL,
    ci_high_5d_pct REAL,
    historical_trial_win_rate REAL,
    past_events_score REAL,
    future_expectations_score REAL,
    is_top5_stock_buy INTEGER NOT NULL DEFAULT 0,
    suggested_weight_pct REAL NOT NULL DEFAULT 0.0,
    suggested_allocation_usd REAL NOT NULL DEFAULT 0.0,
    suggested_allocation_eur REAL NOT NULL DEFAULT 0.0,
    suggested_take_profit_pct REAL,
    suggested_stop_loss_pct REAL,
    past_learning_summary TEXT,
    future_expectation_summary TEXT,
    recommendation_action TEXT NOT NULL,
    features_json TEXT,
    UNIQUE(target_week_code, ticker)
);

-- 11. Registro de Órdenes Enviadas a Alpaca Paper Trading
CREATE TABLE IF NOT EXISTS alpaca_paper_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alpaca_order_id TEXT UNIQUE,
    trial_id INTEGER REFERENCES weekly_trials(trial_id) ON DELETE SET NULL,
    position_id INTEGER REFERENCES trial_positions(position_id) ON DELETE SET NULL,
    week_code TEXT,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL CHECK(side IN ('BUY', 'SELL')),
    qty REAL NOT NULL,
    notional_usd REAL,
    order_type TEXT NOT NULL DEFAULT 'MARKET',
    time_in_force TEXT NOT NULL DEFAULT 'DAY',
    status TEXT NOT NULL,
    submitted_at TEXT,
    filled_at TEXT,
    filled_avg_price REAL,
    filled_qty REAL,
    reason TEXT,
    raw_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_trials_week ON weekly_trials(week_code);
CREATE INDEX IF NOT EXISTS idx_trial_pos_trial ON trial_positions(trial_id);
CREATE INDEX IF NOT EXISTS idx_trial_pos_ticker ON trial_positions(ticker);
CREATE INDEX IF NOT EXISTS idx_surv_pos_date ON position_surveillance_logs(position_id, date);
CREATE INDEX IF NOT EXISTS idx_recs_week_rank ON weekly_recommendations(target_week_code, rank_order);

-- 12. Cartera Paralela de Prórroga ML (Acciones mantenidas tras el viernes con estimador de venta)
CREATE TABLE IF NOT EXISTS parallel_carryover_positions (
    carry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    origin_trial_id INTEGER NOT NULL REFERENCES weekly_trials(trial_id) ON DELETE CASCADE,
    origin_position_id INTEGER REFERENCES trial_positions(position_id) ON DELETE SET NULL,
    origin_week_code TEXT NOT NULL,
    ticker TEXT NOT NULL,
    asset_name TEXT NOT NULL,
    asset_type TEXT NOT NULL CHECK(asset_type IN ('STOCK', 'ETF')),
    sector TEXT,
    execution_mode TEXT NOT NULL CHECK(execution_mode IN ('ALPACA_PAPER', 'WALK_FORWARD_SIM', 'LOCAL_SIM')),
    status TEXT NOT NULL CHECK(status IN ('HOLDING_PARALLEL', 'SOLD_WATCHING', 'CLOSED_AUDITED')),
    shares REAL NOT NULL CHECK(shares > 0.0),
    original_entry_date TEXT NOT NULL,
    original_entry_price REAL NOT NULL,
    friday_transfer_date TEXT NOT NULL,
    friday_transfer_price REAL NOT NULL,
    invested_usd REAL NOT NULL,
    current_price REAL NOT NULL,
    peak_price REAL NOT NULL,
    days_in_parallel INTEGER NOT NULL DEFAULT 0,
    max_hold_days INTEGER NOT NULL DEFAULT 15,
    carryover_reason TEXT,
    ml_sell_now_prob REAL NOT NULL DEFAULT 0.0,
    ml_next_5d_return_est_pct REAL NOT NULL DEFAULT 0.0,
    ml_next_5d_win_prob REAL NOT NULL DEFAULT 0.5,
    estimated_days_to_sell INTEGER NOT NULL DEFAULT 5,
    estimated_sell_date TEXT,
    estimated_target_sell_price REAL,
    dynamic_trailing_stop_price REAL,
    sell_guidance_label TEXT,
    sell_guidance_detail TEXT,
    exit_date TEXT,
    exit_price REAL,
    exit_reason_code TEXT,
    exit_reason_detail TEXT,
    alpaca_sell_order_id TEXT,
    alpaca_sell_status TEXT,
    total_pnl_usd REAL NOT NULL DEFAULT 0.0,
    total_return_pct REAL NOT NULL DEFAULT 0.0,
    extra_pnl_vs_friday_usd REAL NOT NULL DEFAULT 0.0,
    extra_return_vs_friday_pct REAL NOT NULL DEFAULT 0.0,
    post_sale_high_price REAL,
    post_sale_low_price REAL,
    was_parallel_exit_accurate INTEGER,
    parallel_audit_summary TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(origin_trial_id, ticker)
);

-- 13. Seguimiento Diario de la Cartera Paralela (Prórroga + Venta + Vigilancia Post-Venta)
CREATE TABLE IF NOT EXISTS parallel_surveillance_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    carry_id INTEGER NOT NULL REFERENCES parallel_carryover_positions(carry_id) ON DELETE CASCADE,
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,
    day_in_parallel INTEGER NOT NULL,
    phase TEXT NOT NULL CHECK(phase IN ('HOLDING_PARALLEL', 'PARALLEL_EXIT', 'PARALLEL_POST_SALE')),
    close_price REAL NOT NULL,
    estimated_target_price REAL,
    trailing_stop_price REAL,
    ml_sell_prob REAL,
    estimated_days_left INTEGER,
    return_from_friday_pct REAL,
    action_taken TEXT NOT NULL,
    notes TEXT,
    UNIQUE(carry_id, date)
);

CREATE INDEX IF NOT EXISTS idx_parallel_status ON parallel_carryover_positions(status);
CREATE INDEX IF NOT EXISTS idx_parallel_ticker ON parallel_carryover_positions(ticker);
"""


def init_db(db_path: Union[str, Path] = "data/portfolio.db") -> sqlite3.Connection:
    """
    Inicializa la base de datos SQLite creando directorios, tablas e índices.
    
    Args:
        db_path: Ruta al archivo SQLite en disco o ':memory:' para tests en memoria.
        
    Returns:
        sqlite3.Connection: Conexión abierta y configurada con PRAGMA foreign_keys = ON.
    """
    db_str = str(db_path)
    if db_str != ":memory:":
        parent_dir = os.path.dirname(db_str)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    conn = sqlite3.connect(db_str)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")

    if db_str != ":memory:":
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
        except Exception:
            pass

    conn.executescript(SCHEMA_DDL)
    conn.commit()
    return conn
