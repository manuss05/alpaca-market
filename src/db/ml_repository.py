"""
src/db/ml_repository.py - Repositorio SQL para pruebas semanales de Machine Learning,
auditoría de salidas automáticas, vigilancia post-venta, métricas ML y recomendaciones.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from src.db.repository import get_connection
from src.db.schema import SCHEMA_DDL


def ensure_ml_schema(db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db") -> sqlite3.Connection:
    """Garantiza que una conexión o fichero SQLite contenga todas las tablas y columnas ML (US, Europa € y Cartera Paralela)."""
    conn = get_connection(db_path)
    cur = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('weekly_trials', 'parallel_carryover_positions', 'parallel_surveillance_logs')"
    )
    row_cnt = cur.fetchone()
    if not row_cnt or row_cnt[0] < 3:
        conn.executescript(SCHEMA_DDL)
        conn.commit()

    # Migración suave de columnas europeas (€) en weekly_recommendations si la BD ya existía
    cur_cols = conn.execute("PRAGMA table_info(weekly_recommendations)").fetchall()
    existing_cols = {r[1] for r in cur_cols}
    migrations = [
        ("market", "TEXT NOT NULL DEFAULT 'US'"),
        ("currency", "TEXT NOT NULL DEFAULT 'USD'"),
        ("country", "TEXT DEFAULT 'Estados Unidos'"),
        ("alpaca_tradable", "INTEGER NOT NULL DEFAULT 1"),
        ("last_close_eur", "REAL"),
        ("is_top5_stock_buy", "INTEGER NOT NULL DEFAULT 0"),
        ("suggested_allocation_eur", "REAL NOT NULL DEFAULT 0.0"),
    ]
    added_any = False
    for col_name, col_ddl in migrations:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE weekly_recommendations ADD COLUMN {col_name} {col_ddl};")
            added_any = True

    cur_tp_cols = conn.execute("PRAGMA table_info(trial_positions)").fetchall()
    existing_tp_cols = {r[1] for r in cur_tp_cols}
    for col_name, col_ddl in [
        ("carried_over_to_parallel", "INTEGER NOT NULL DEFAULT 0"),
        ("parallel_carry_id", "INTEGER"),
    ]:
        if col_name not in existing_tp_cols:
            conn.execute(f"ALTER TABLE trial_positions ADD COLUMN {col_name} {col_ddl};")
            added_any = True

    if added_any:
        conn.commit()
    return conn


def upsert_weekly_trial(
    trial: Dict[str, Any],
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> int:
    """Crea o actualiza una prueba semanal (1 por week_code) y devuelve su trial_id."""
    conn = ensure_ml_schema(db_path)
    with conn:
        conn.execute(
            """
            INSERT INTO weekly_trials (
                week_code, monday_date, friday_date, execution_mode, status,
                budget_usd, invested_usd, cash_remaining_usd, num_assets, random_seed,
                realized_pnl_usd, unrealized_pnl_usd, total_return_pct,
                hold_to_friday_pnl_usd, hold_to_friday_return_pct, ml_exit_alpha_usd,
                benchmark_spy_return_pct, exits_acertadas_count, exit_accuracy_pct,
                model_version, notes, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(week_code) DO UPDATE SET
                monday_date = excluded.monday_date,
                friday_date = excluded.friday_date,
                execution_mode = excluded.execution_mode,
                status = excluded.status,
                budget_usd = excluded.budget_usd,
                invested_usd = excluded.invested_usd,
                cash_remaining_usd = excluded.cash_remaining_usd,
                num_assets = excluded.num_assets,
                random_seed = excluded.random_seed,
                realized_pnl_usd = excluded.realized_pnl_usd,
                unrealized_pnl_usd = excluded.unrealized_pnl_usd,
                total_return_pct = excluded.total_return_pct,
                hold_to_friday_pnl_usd = excluded.hold_to_friday_pnl_usd,
                hold_to_friday_return_pct = excluded.hold_to_friday_return_pct,
                ml_exit_alpha_usd = excluded.ml_exit_alpha_usd,
                benchmark_spy_return_pct = excluded.benchmark_spy_return_pct,
                exits_acertadas_count = excluded.exits_acertadas_count,
                exit_accuracy_pct = excluded.exit_accuracy_pct,
                model_version = excluded.model_version,
                notes = excluded.notes,
                updated_at = datetime('now');
            """,
            (
                trial["week_code"],
                trial["monday_date"],
                trial["friday_date"],
                trial.get("execution_mode", "WALK_FORWARD_SIM"),
                trial.get("status", "COMPLETED"),
                float(trial.get("budget_usd", 10000.0)),
                float(trial.get("invested_usd", 0.0)),
                float(trial.get("cash_remaining_usd", 0.0)),
                int(trial.get("num_assets", 1)),
                trial.get("random_seed"),
                float(trial.get("realized_pnl_usd", 0.0)),
                float(trial.get("unrealized_pnl_usd", 0.0)),
                float(trial.get("total_return_pct", 0.0)),
                float(trial.get("hold_to_friday_pnl_usd", 0.0)),
                float(trial.get("hold_to_friday_return_pct", 0.0)),
                float(trial.get("ml_exit_alpha_usd", 0.0)),
                float(trial.get("benchmark_spy_return_pct", 0.0)),
                int(trial.get("exits_acertadas_count", 0)),
                float(trial.get("exit_accuracy_pct", 0.0)),
                trial.get("model_version", "v1"),
                trial.get("notes", ""),
            ),
        )
        cur = conn.execute("SELECT trial_id FROM weekly_trials WHERE week_code = ?", (trial["week_code"],))
        row = cur.fetchone()
        return int(row[0])


def upsert_trial_position(
    pos: Dict[str, Any],
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> int:
    """Inserta o actualiza una posición comprada en una prueba semanal y retorna su position_id."""
    conn = ensure_ml_schema(db_path)
    entry_feat = pos.get("entry_features_json")
    if isinstance(entry_feat, dict):
        entry_feat = json.dumps(entry_feat, ensure_ascii=False)
    exit_feat = pos.get("exit_features_json")
    if isinstance(exit_feat, dict):
        exit_feat = json.dumps(exit_feat, ensure_ascii=False)

    with conn:
        conn.execute(
            """
            INSERT INTO trial_positions (
                trial_id, week_code, ticker, asset_name, asset_type, sector, status,
                allocated_budget_usd, weight_pct, entry_date, entry_timestamp,
                entry_price, shares, invested_usd, alpaca_buy_order_id, alpaca_buy_status,
                exit_date, exit_timestamp, exit_price, exit_reason_code, exit_reason_detail,
                ml_exit_probability, alpaca_sell_order_id, alpaca_sell_status,
                current_price, realized_pnl_usd, realized_return_pct,
                friday_close_price, hold_to_friday_pnl_usd, hold_to_friday_return_pct,
                vs_friday_diff_usd, vs_friday_diff_pct,
                week_high_price, week_low_price,
                post_sale_high_price, post_sale_low_price, post_sale_end_price,
                post_sale_days_monitored, missed_upside_pct, avoided_drawdown_pct,
                exit_efficiency_pct, was_exit_accurate, exit_verdict_label,
                exit_audit_summary, entry_features_json, exit_features_json,
                carried_over_to_parallel, parallel_carry_id, updated_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?,
                ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, datetime('now')
            )
            ON CONFLICT(trial_id, ticker) DO UPDATE SET
                status = excluded.status,
                allocated_budget_usd = excluded.allocated_budget_usd,
                weight_pct = excluded.weight_pct,
                entry_date = excluded.entry_date,
                entry_timestamp = excluded.entry_timestamp,
                entry_price = excluded.entry_price,
                shares = excluded.shares,
                invested_usd = excluded.invested_usd,
                alpaca_buy_order_id = COALESCE(excluded.alpaca_buy_order_id, trial_positions.alpaca_buy_order_id),
                alpaca_buy_status = COALESCE(excluded.alpaca_buy_status, trial_positions.alpaca_buy_status),
                exit_date = excluded.exit_date,
                exit_timestamp = excluded.exit_timestamp,
                exit_price = excluded.exit_price,
                exit_reason_code = excluded.exit_reason_code,
                exit_reason_detail = excluded.exit_reason_detail,
                ml_exit_probability = excluded.ml_exit_probability,
                alpaca_sell_order_id = COALESCE(excluded.alpaca_sell_order_id, trial_positions.alpaca_sell_order_id),
                alpaca_sell_status = COALESCE(excluded.alpaca_sell_status, trial_positions.alpaca_sell_status),
                current_price = excluded.current_price,
                realized_pnl_usd = excluded.realized_pnl_usd,
                realized_return_pct = excluded.realized_return_pct,
                friday_close_price = excluded.friday_close_price,
                hold_to_friday_pnl_usd = excluded.hold_to_friday_pnl_usd,
                hold_to_friday_return_pct = excluded.hold_to_friday_return_pct,
                vs_friday_diff_usd = excluded.vs_friday_diff_usd,
                vs_friday_diff_pct = excluded.vs_friday_diff_pct,
                week_high_price = excluded.week_high_price,
                week_low_price = excluded.week_low_price,
                post_sale_high_price = excluded.post_sale_high_price,
                post_sale_low_price = excluded.post_sale_low_price,
                post_sale_end_price = excluded.post_sale_end_price,
                post_sale_days_monitored = excluded.post_sale_days_monitored,
                missed_upside_pct = excluded.missed_upside_pct,
                avoided_drawdown_pct = excluded.avoided_drawdown_pct,
                exit_efficiency_pct = excluded.exit_efficiency_pct,
                was_exit_accurate = excluded.was_exit_accurate,
                exit_verdict_label = excluded.exit_verdict_label,
                exit_audit_summary = excluded.exit_audit_summary,
                entry_features_json = COALESCE(excluded.entry_features_json, trial_positions.entry_features_json),
                exit_features_json = COALESCE(excluded.exit_features_json, trial_positions.exit_features_json),
                carried_over_to_parallel = excluded.carried_over_to_parallel,
                parallel_carry_id = COALESCE(excluded.parallel_carry_id, trial_positions.parallel_carry_id),
                updated_at = datetime('now');
            """,
            (
                int(pos["trial_id"]),
                pos["week_code"],
                pos["ticker"].strip().upper(),
                pos.get("asset_name", pos["ticker"]),
                pos.get("asset_type", "STOCK"),
                pos.get("sector", ""),
                pos.get("status", "OPEN"),
                float(pos.get("allocated_budget_usd", 0.0)),
                float(pos.get("weight_pct", 0.0)),
                pos["entry_date"],
                pos.get("entry_timestamp"),
                float(pos.get("entry_price", 0.0)),
                float(pos.get("shares", 0.0)),
                float(pos.get("invested_usd", 0.0)),
                pos.get("alpaca_buy_order_id"),
                pos.get("alpaca_buy_status"),
                pos.get("exit_date"),
                pos.get("exit_timestamp"),
                pos.get("exit_price"),
                pos.get("exit_reason_code"),
                pos.get("exit_reason_detail"),
                pos.get("ml_exit_probability"),
                pos.get("alpaca_sell_order_id"),
                pos.get("alpaca_sell_status"),
                pos.get("current_price"),
                float(pos.get("realized_pnl_usd", 0.0)),
                float(pos.get("realized_return_pct", 0.0)),
                pos.get("friday_close_price"),
                float(pos.get("hold_to_friday_pnl_usd", 0.0)),
                float(pos.get("hold_to_friday_return_pct", 0.0)),
                float(pos.get("vs_friday_diff_usd", 0.0)),
                float(pos.get("vs_friday_diff_pct", 0.0)),
                pos.get("week_high_price"),
                pos.get("week_low_price"),
                pos.get("post_sale_high_price"),
                pos.get("post_sale_low_price"),
                pos.get("post_sale_end_price"),
                int(pos.get("post_sale_days_monitored", 0)),
                float(pos.get("missed_upside_pct", 0.0)),
                float(pos.get("avoided_drawdown_pct", 0.0)),
                float(pos.get("exit_efficiency_pct", 0.0)),
                pos.get("was_exit_accurate"),
                pos.get("exit_verdict_label"),
                pos.get("exit_audit_summary"),
                entry_feat,
                exit_feat,
                1 if pos.get("carried_over_to_parallel") else 0,
                pos.get("parallel_carry_id"),
            ),
        )
        cur = conn.execute(
            "SELECT position_id FROM trial_positions WHERE trial_id = ? AND ticker = ?",
            (int(pos["trial_id"]), pos["ticker"].strip().upper()),
        )
        row = cur.fetchone()
        return int(row[0])


def save_surveillance_logs(
    logs: List[Dict[str, Any]],
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> int:
    """Persiste la serie diaria de tenencia y vigilancia post-venta para posiciones."""
    if not logs:
        return 0
    conn = ensure_ml_schema(db_path)
    count = 0
    with conn:
        for lg in logs:
            conn.execute(
                """
                INSERT INTO position_surveillance_logs (
                    position_id, trial_id, ticker, date, day_index, phase,
                    open_price, high_price, low_price, close_price,
                    return_from_entry_pct, delta_vs_exit_pct, ml_sell_prob,
                    action_taken, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(position_id, date) DO UPDATE SET
                    day_index = excluded.day_index,
                    phase = excluded.phase,
                    open_price = excluded.open_price,
                    high_price = excluded.high_price,
                    low_price = excluded.low_price,
                    close_price = excluded.close_price,
                    return_from_entry_pct = excluded.return_from_entry_pct,
                    delta_vs_exit_pct = excluded.delta_vs_exit_pct,
                    ml_sell_prob = excluded.ml_sell_prob,
                    action_taken = excluded.action_taken,
                    notes = excluded.notes;
                """,
                (
                    int(lg["position_id"]),
                    int(lg["trial_id"]),
                    lg["ticker"].strip().upper(),
                    lg["date"],
                    int(lg.get("day_index", 1)),
                    lg["phase"],
                    lg.get("open_price"),
                    lg.get("high_price"),
                    lg.get("low_price"),
                    float(lg["close_price"]),
                    lg.get("return_from_entry_pct"),
                    lg.get("delta_vs_exit_pct"),
                    lg.get("ml_sell_prob"),
                    lg.get("action_taken", "HOLD"),
                    lg.get("notes", ""),
                ),
            )
            count += 1
    return count


def save_ml_model_runs(
    runs: List[Dict[str, Any]],
    clear_previous_for_task: bool = True,
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> int:
    """Registra los resultados comparativos de entrenamiento y validación de modelos ML."""
    if not runs:
        return 0
    conn = ensure_ml_schema(db_path)
    with conn:
        if clear_previous_for_task:
            tasks = {r["task_type"] for r in runs}
            for t in tasks:
                conn.execute("DELETE FROM ml_model_runs WHERE task_type = ?", (t,))
        for r in runs:
            m_json = r["metrics_json"]
            if isinstance(m_json, dict):
                m_json = json.dumps(m_json, ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO ml_model_runs (
                    task_type, model_name, is_selected,
                    train_samples, val_samples, test_samples,
                    primary_metric_name, primary_metric_value,
                    metrics_json, artifact_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    r["task_type"],
                    r["model_name"],
                    1 if r.get("is_selected") else 0,
                    int(r.get("train_samples", 0)),
                    int(r.get("val_samples", 0)),
                    int(r.get("test_samples", 0)),
                    r["primary_metric_name"],
                    float(r["primary_metric_value"]),
                    m_json,
                    r.get("artifact_path"),
                ),
            )
    return len(runs)


def save_weekly_recommendations(
    recs: List[Dict[str, Any]],
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> int:
    """Guarda el ranking completo de recomendaciones ML para la siguiente semana."""
    if not recs:
        return 0
    conn = ensure_ml_schema(db_path)
    target_week = recs[0]["target_week_code"]
    with conn:
        conn.execute("DELETE FROM weekly_recommendations WHERE target_week_code = ?", (target_week,))
        for r in recs:
            f_json = r.get("features_json")
            if isinstance(f_json, dict):
                f_json = json.dumps(f_json, ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO weekly_recommendations (
                    target_week_code, target_monday, target_friday, rank_order,
                    ticker, asset_name, asset_type, sector,
                    market, currency, country, alpaca_tradable,
                    last_close_price, last_close_eur,
                    composite_ml_score, predicted_return_5d_pct, predicted_win_prob,
                    ci_low_5d_pct, ci_high_5d_pct, historical_trial_win_rate,
                    past_events_score, future_expectations_score,
                    is_top5_stock_buy, suggested_weight_pct,
                    suggested_allocation_usd, suggested_allocation_eur,
                    suggested_take_profit_pct, suggested_stop_loss_pct,
                    past_learning_summary, future_expectation_summary,
                    recommendation_action, features_json
                ) VALUES (
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?,
                    ?, ?,
                    ?, ?,
                    ?, ?,
                    ?, ?
                );
                """,
                (
                    r["target_week_code"],
                    r["target_monday"],
                    r["target_friday"],
                    int(r["rank_order"]),
                    r["ticker"].strip().upper(),
                    r.get("asset_name", r["ticker"]),
                    r.get("asset_type", "STOCK"),
                    r.get("sector", ""),
                    r.get("market", "US"),
                    r.get("currency", "USD"),
                    r.get("country", "Estados Unidos"),
                    1 if r.get("alpaca_tradable", True) else 0,
                    float(r["last_close_price"]),
                    float(r.get("last_close_eur") or r["last_close_price"]),
                    float(r["composite_ml_score"]),
                    float(r["predicted_return_5d_pct"]),
                    float(r["predicted_win_prob"]),
                    r.get("ci_low_5d_pct"),
                    r.get("ci_high_5d_pct"),
                    r.get("historical_trial_win_rate"),
                    r.get("past_events_score"),
                    r.get("future_expectations_score"),
                    1 if r.get("is_top5_stock_buy") else 0,
                    float(r.get("suggested_weight_pct", 0.0)),
                    float(r.get("suggested_allocation_usd", 0.0)),
                    float(r.get("suggested_allocation_eur", 0.0)),
                    r.get("suggested_take_profit_pct"),
                    r.get("suggested_stop_loss_pct"),
                    r.get("past_learning_summary", ""),
                    r.get("future_expectation_summary", ""),
                    r.get("recommendation_action", "VIGILAR / NEUTRAL"),
                    f_json,
                ),
            )
    return len(recs)


def upsert_alpaca_paper_order(
    order: Dict[str, Any],
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> None:
    """Registra o sincroniza una orden enviada a la cuenta Paper de Alpaca."""
    conn = ensure_ml_schema(db_path)
    raw = order.get("raw_json")
    if isinstance(raw, dict):
        raw = json.dumps(raw, ensure_ascii=False, default=str)
    with conn:
        conn.execute(
            """
            INSERT INTO alpaca_paper_orders (
                alpaca_order_id, trial_id, position_id, week_code,
                ticker, side, qty, notional_usd, order_type, time_in_force,
                status, submitted_at, filled_at, filled_avg_price, filled_qty,
                reason, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(alpaca_order_id) DO UPDATE SET
                status = excluded.status,
                filled_at = COALESCE(excluded.filled_at, alpaca_paper_orders.filled_at),
                filled_avg_price = COALESCE(excluded.filled_avg_price, alpaca_paper_orders.filled_avg_price),
                filled_qty = COALESCE(excluded.filled_qty, alpaca_paper_orders.filled_qty),
                raw_json = COALESCE(excluded.raw_json, alpaca_paper_orders.raw_json);
            """,
            (
                order["alpaca_order_id"],
                order.get("trial_id"),
                order.get("position_id"),
                order.get("week_code"),
                order["ticker"].strip().upper(),
                order["side"].upper(),
                float(order["qty"]),
                order.get("notional_usd"),
                order.get("order_type", "MARKET"),
                order.get("time_in_force", "DAY"),
                order["status"],
                order.get("submitted_at"),
                order.get("filled_at"),
                order.get("filled_avg_price"),
                order.get("filled_qty"),
                order.get("reason", ""),
                raw,
            ),
        )


# ============================================================================
# CONSULTAS ANALÍTICAS (CONJUNTO Y POR PRUEBA) PARA DASHBOARD Y REPORTES
# ============================================================================

def get_all_weekly_trials_df(
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> pd.DataFrame:
    """Devuelve todas las pruebas semanales con resumen concatenado de activos comprados."""
    conn = ensure_ml_schema(db_path)
    query = """
        SELECT
            t.*,
            COALESCE(
                (SELECT GROUP_CONCAT(p.ticker, ', ')
                 FROM trial_positions p
                 WHERE p.trial_id = t.trial_id
                 ORDER BY p.weight_pct DESC),
                ''
            ) AS tickers_bought
        FROM weekly_trials t
        ORDER BY t.monday_date ASC;
    """
    return pd.read_sql_query(query, conn)


def get_trial_positions_df(
    trial_id: Optional[int] = None,
    week_code: Optional[str] = None,
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> pd.DataFrame:
    """Devuelve las posiciones y métricas de vigilancia post-venta (por prueba o conjunto)."""
    conn = ensure_ml_schema(db_path)
    if trial_id is not None:
        return pd.read_sql_query(
            "SELECT * FROM trial_positions WHERE trial_id = ? ORDER BY invested_usd DESC, ticker ASC",
            conn,
            params=(int(trial_id),),
        )
    if week_code is not None:
        return pd.read_sql_query(
            "SELECT * FROM trial_positions WHERE week_code = ? ORDER BY invested_usd DESC, ticker ASC",
            conn,
            params=(week_code,),
        )
    return pd.read_sql_query(
        """
        SELECT p.*, t.monday_date, t.friday_date, t.execution_mode
        FROM trial_positions p
        JOIN weekly_trials t ON t.trial_id = p.trial_id
        ORDER BY t.monday_date DESC, p.invested_usd DESC;
        """,
        conn,
    )


def get_surveillance_logs_df(
    trial_id: Optional[int] = None,
    position_id: Optional[int] = None,
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> pd.DataFrame:
    """Devuelve la serie cronológica de precios durante tenencia y vigilancia post-venta."""
    conn = ensure_ml_schema(db_path)
    if position_id is not None:
        return pd.read_sql_query(
            "SELECT * FROM position_surveillance_logs WHERE position_id = ? ORDER BY date ASC",
            conn,
            params=(int(position_id),),
        )
    if trial_id is not None:
        return pd.read_sql_query(
            "SELECT * FROM position_surveillance_logs WHERE trial_id = ? ORDER BY ticker ASC, date ASC",
            conn,
            params=(int(trial_id),),
        )
    return pd.read_sql_query("SELECT * FROM position_surveillance_logs ORDER BY date ASC", conn)


def get_latest_recommendations_df(
    target_week_code: Optional[str] = None,
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> pd.DataFrame:
    """Obtiene el resumen ordenado de acciones y ETFs recomendados para la siguiente semana."""
    conn = ensure_ml_schema(db_path)
    if not target_week_code:
        cur = conn.execute(
            "SELECT target_week_code FROM weekly_recommendations ORDER BY target_monday DESC, generated_at DESC LIMIT 1"
        )
        row = cur.fetchone()
        if not row:
            return pd.DataFrame()
        target_week_code = row[0]

    return pd.read_sql_query(
        "SELECT * FROM weekly_recommendations WHERE target_week_code = ? ORDER BY rank_order ASC",
        conn,
        params=(target_week_code,),
    )


def get_top5_stocks_to_buy_df(
    target_week_code: Optional[str] = None,
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> pd.DataFrame:
    """Devuelve exactamente las 5 acciones recomendadas para comprar en la siguiente semana (US + Europa €)."""
    recs = get_latest_recommendations_df(target_week_code=target_week_code, db_path=db_path)
    if recs.empty:
        return recs
    if "is_top5_stock_buy" in recs.columns and (recs["is_top5_stock_buy"] == 1).any():
        return recs[recs["is_top5_stock_buy"] == 1].sort_values("rank_order").reset_index(drop=True)
    stocks_only = recs[recs["asset_type"] == "STOCK"].sort_values("rank_order").head(5).reset_index(drop=True)
    return stocks_only if not stocks_only.empty else recs.head(5).reset_index(drop=True)


def get_ml_model_runs_df(
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> pd.DataFrame:
    """Obtiene el historial y comparativa de modelos ML entrenados."""
    conn = ensure_ml_schema(db_path)
    return pd.read_sql_query("SELECT * FROM ml_model_runs ORDER BY task_type ASC, is_selected DESC, primary_metric_value DESC", conn)


def get_alpaca_paper_orders_df(
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> pd.DataFrame:
    """Obtiene el registro de órdenes de Alpaca Paper Trading."""
    conn = ensure_ml_schema(db_path)
    return pd.read_sql_query("SELECT * FROM alpaca_paper_orders ORDER BY id DESC", conn)


def upsert_parallel_carryover_position(
    pos: Dict[str, Any],
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> int:
    """Crea o actualiza una posición transferida a la Cartera Paralela de Prórroga ML."""
    conn = ensure_ml_schema(db_path)
    with conn:
        conn.execute(
            """
            INSERT INTO parallel_carryover_positions (
                origin_trial_id, origin_position_id, origin_week_code,
                ticker, asset_name, asset_type, sector, execution_mode, status,
                shares, original_entry_date, original_entry_price,
                friday_transfer_date, friday_transfer_price, invested_usd,
                current_price, peak_price, days_in_parallel, max_hold_days,
                carryover_reason, ml_sell_now_prob, ml_next_5d_return_est_pct,
                ml_next_5d_win_prob, estimated_days_to_sell, estimated_sell_date,
                estimated_target_sell_price, dynamic_trailing_stop_price,
                sell_guidance_label, sell_guidance_detail,
                exit_date, exit_price, exit_reason_code, exit_reason_detail,
                alpaca_sell_order_id, alpaca_sell_status,
                total_pnl_usd, total_return_pct,
                extra_pnl_vs_friday_usd, extra_return_vs_friday_pct,
                post_sale_high_price, post_sale_low_price,
                was_parallel_exit_accurate, parallel_audit_summary, updated_at
            ) VALUES (
                ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?,
                ?, ?,
                ?, ?, ?, ?,
                ?, ?,
                ?, ?,
                ?, ?,
                ?, ?,
                ?, ?, datetime('now')
            )
            ON CONFLICT(origin_trial_id, ticker) DO UPDATE SET
                status = excluded.status,
                current_price = excluded.current_price,
                peak_price = excluded.peak_price,
                days_in_parallel = excluded.days_in_parallel,
                max_hold_days = excluded.max_hold_days,
                carryover_reason = COALESCE(excluded.carryover_reason, parallel_carryover_positions.carryover_reason),
                ml_sell_now_prob = excluded.ml_sell_now_prob,
                ml_next_5d_return_est_pct = excluded.ml_next_5d_return_est_pct,
                ml_next_5d_win_prob = excluded.ml_next_5d_win_prob,
                estimated_days_to_sell = excluded.estimated_days_to_sell,
                estimated_sell_date = excluded.estimated_sell_date,
                estimated_target_sell_price = excluded.estimated_target_sell_price,
                dynamic_trailing_stop_price = excluded.dynamic_trailing_stop_price,
                sell_guidance_label = excluded.sell_guidance_label,
                sell_guidance_detail = excluded.sell_guidance_detail,
                exit_date = excluded.exit_date,
                exit_price = excluded.exit_price,
                exit_reason_code = excluded.exit_reason_code,
                exit_reason_detail = excluded.exit_reason_detail,
                alpaca_sell_order_id = COALESCE(excluded.alpaca_sell_order_id, parallel_carryover_positions.alpaca_sell_order_id),
                alpaca_sell_status = COALESCE(excluded.alpaca_sell_status, parallel_carryover_positions.alpaca_sell_status),
                total_pnl_usd = excluded.total_pnl_usd,
                total_return_pct = excluded.total_return_pct,
                extra_pnl_vs_friday_usd = excluded.extra_pnl_vs_friday_usd,
                extra_return_vs_friday_pct = excluded.extra_return_vs_friday_pct,
                post_sale_high_price = excluded.post_sale_high_price,
                post_sale_low_price = excluded.post_sale_low_price,
                was_parallel_exit_accurate = excluded.was_parallel_exit_accurate,
                parallel_audit_summary = excluded.parallel_audit_summary,
                updated_at = datetime('now');
            """,
            (
                int(pos["origin_trial_id"]),
                pos.get("origin_position_id"),
                pos["origin_week_code"],
                pos["ticker"].strip().upper(),
                pos.get("asset_name", pos["ticker"]),
                pos.get("asset_type", "STOCK"),
                pos.get("sector", ""),
                pos.get("execution_mode", "WALK_FORWARD_SIM"),
                pos.get("status", "HOLDING_PARALLEL"),
                float(pos["shares"]),
                pos["original_entry_date"],
                float(pos["original_entry_price"]),
                pos["friday_transfer_date"],
                float(pos["friday_transfer_price"]),
                float(pos["invested_usd"]),
                float(pos["current_price"]),
                float(pos.get("peak_price", max(float(pos["friday_transfer_price"]), float(pos["current_price"])))),
                int(pos.get("days_in_parallel", 0)),
                int(pos.get("max_hold_days", 15)),
                pos.get("carryover_reason", ""),
                float(pos.get("ml_sell_now_prob", 0.0)),
                float(pos.get("ml_next_5d_return_est_pct", 0.0)),
                float(pos.get("ml_next_5d_win_prob", 0.5)),
                int(pos.get("estimated_days_to_sell", 5)),
                pos.get("estimated_sell_date"),
                pos.get("estimated_target_sell_price"),
                pos.get("dynamic_trailing_stop_price"),
                pos.get("sell_guidance_label", ""),
                pos.get("sell_guidance_detail", ""),
                pos.get("exit_date"),
                pos.get("exit_price"),
                pos.get("exit_reason_code"),
                pos.get("exit_reason_detail"),
                pos.get("alpaca_sell_order_id"),
                pos.get("alpaca_sell_status"),
                float(pos.get("total_pnl_usd", 0.0)),
                float(pos.get("total_return_pct", 0.0)),
                float(pos.get("extra_pnl_vs_friday_usd", 0.0)),
                float(pos.get("extra_return_vs_friday_pct", 0.0)),
                pos.get("post_sale_high_price"),
                pos.get("post_sale_low_price"),
                pos.get("was_parallel_exit_accurate"),
                pos.get("parallel_audit_summary", ""),
            ),
        )
        cur = conn.execute(
            "SELECT carry_id FROM parallel_carryover_positions WHERE origin_trial_id = ? AND ticker = ?",
            (int(pos["origin_trial_id"]), pos["ticker"].strip().upper()),
        )
        row = cur.fetchone()
        return int(row[0])


def save_parallel_surveillance_logs(
    logs: List[Dict[str, Any]],
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> int:
    """Persiste el seguimiento diario de posiciones dentro de la Cartera Paralela."""
    if not logs:
        return 0
    conn = ensure_ml_schema(db_path)
    with conn:
        for lg in logs:
            conn.execute(
                """
                INSERT INTO parallel_surveillance_logs (
                    carry_id, ticker, date, day_in_parallel, phase,
                    close_price, estimated_target_price, trailing_stop_price,
                    ml_sell_prob, estimated_days_left, return_from_friday_pct,
                    action_taken, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(carry_id, date) DO UPDATE SET
                    day_in_parallel = excluded.day_in_parallel,
                    phase = excluded.phase,
                    close_price = excluded.close_price,
                    estimated_target_price = excluded.estimated_target_price,
                    trailing_stop_price = excluded.trailing_stop_price,
                    ml_sell_prob = excluded.ml_sell_prob,
                    estimated_days_left = excluded.estimated_days_left,
                    return_from_friday_pct = excluded.return_from_friday_pct,
                    action_taken = excluded.action_taken,
                    notes = excluded.notes;
                """,
                (
                    int(lg["carry_id"]),
                    lg["ticker"].strip().upper(),
                    lg["date"],
                    int(lg.get("day_in_parallel", 1)),
                    lg["phase"],
                    float(lg["close_price"]),
                    lg.get("estimated_target_price"),
                    lg.get("trailing_stop_price"),
                    lg.get("ml_sell_prob"),
                    lg.get("estimated_days_left"),
                    lg.get("return_from_friday_pct"),
                    lg.get("action_taken", "HOLD_PARALLEL"),
                    lg.get("notes", ""),
                ),
            )
    return len(logs)


def get_parallel_carryover_positions_df(
    status_filter: Optional[str] = None,
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> pd.DataFrame:
    """Devuelve las posiciones de la Cartera Paralela de Prórroga ML."""
    conn = ensure_ml_schema(db_path)
    if status_filter:
        return pd.read_sql_query(
            "SELECT * FROM parallel_carryover_positions WHERE status = ? ORDER BY friday_transfer_date DESC, ticker ASC",
            conn,
            params=(status_filter,),
        )
    return pd.read_sql_query(
        """
        SELECT * FROM parallel_carryover_positions
        ORDER BY CASE WHEN status = 'HOLDING_PARALLEL' THEN 0 ELSE 1 END,
                 friday_transfer_date DESC, ticker ASC;
        """,
        conn,
    )


def get_parallel_surveillance_logs_df(
    carry_id: Optional[int] = None,
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> pd.DataFrame:
    """Obtiene la curva diaria de precio, objetivo estimado y trailing stop de la Cartera Paralela."""
    conn = ensure_ml_schema(db_path)
    if carry_id is not None:
        return pd.read_sql_query(
            "SELECT * FROM parallel_surveillance_logs WHERE carry_id = ? ORDER BY date ASC",
            conn,
            params=(int(carry_id),),
        )
    return pd.read_sql_query("SELECT * FROM parallel_surveillance_logs ORDER BY carry_id ASC, date ASC", conn)


def compute_parallel_portfolio_kpis(
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> Dict[str, Any]:
    """Calcula los KPIs consolidados exclusivos de la Cartera Paralela de Prórroga ML."""
    df = get_parallel_carryover_positions_df(db_path=db_path)
    if df.empty:
        return {
            "total_carried": 0,
            "active_holding": 0,
            "closed_count": 0,
            "active_market_value_usd": 0.0,
            "total_pnl_usd": 0.0,
            "extra_pnl_vs_friday_usd": 0.0,
            "avg_extra_return_pct": 0.0,
            "positive_carry_rate_pct": 0.0,
            "exit_accuracy_pct": 0.0,
        }
    active = df[df["status"] == "HOLDING_PARALLEL"]
    closed = df[df["status"] != "HOLDING_PARALLEL"]
    active_val = float((active["shares"] * active["current_price"]).sum()) if not active.empty else 0.0
    tot_pnl = float(df["total_pnl_usd"].sum())
    extra_pnl = float(df["extra_pnl_vs_friday_usd"].sum())
    avg_extra_ret = float(df["extra_return_vs_friday_pct"].mean())
    pos_rate = float((df["extra_pnl_vs_friday_usd"] >= 0).mean() * 100.0)
    audited = df[df["was_parallel_exit_accurate"].notna()]
    acc = float(audited["was_parallel_exit_accurate"].mean() * 100.0) if not audited.empty else 0.0
    return {
        "total_carried": int(len(df)),
        "active_holding": int(len(active)),
        "closed_count": int(len(closed)),
        "active_market_value_usd": round(active_val, 2),
        "total_pnl_usd": round(tot_pnl, 2),
        "extra_pnl_vs_friday_usd": round(extra_pnl, 2),
        "avg_extra_return_pct": round(avg_extra_ret, 2),
        "positive_carry_rate_pct": round(pos_rate, 1),
        "exit_accuracy_pct": round(acc, 1),
    }


def compute_aggregate_trials_kpis(
    db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
) -> Dict[str, Any]:
    """Calcula KPIs consolidados del conjunto de todas las pruebas semanales."""
    trials_df = get_all_weekly_trials_df(db_path)
    pos_df = get_trial_positions_df(db_path=db_path)

    if trials_df.empty:
        return {
            "total_trials": 0,
            "completed_trials": 0,
            "active_trials": 0,
            "total_trades": 0,
            "cumulative_pnl_usd": 0.0,
            "cumulative_hold_pnl_usd": 0.0,
            "ml_exit_alpha_usd": 0.0,
            "avg_weekly_return_pct": 0.0,
            "trial_win_rate_pct": 0.0,
            "trade_win_rate_pct": 0.0,
            "exit_accuracy_pct": 0.0,
            "avg_exit_efficiency_pct": 0.0,
            "avg_avoided_drawdown_pct": 0.0,
            "avg_missed_upside_pct": 0.0,
            "sharpe_weekly_annualized": 0.0,
            "max_drawdown_usd": 0.0,
        }

    completed = trials_df[trials_df["status"] == "COMPLETED"].copy()
    eval_df = completed if not completed.empty else trials_df.copy()

    cum_pnl = float(eval_df["realized_pnl_usd"].sum())
    cum_hold_pnl = float(eval_df["hold_to_friday_pnl_usd"].sum())
    ml_alpha = float(eval_df["ml_exit_alpha_usd"].sum())
    avg_ret = float(eval_df["total_return_pct"].mean()) if len(eval_df) > 0 else 0.0
    trial_wins = float((eval_df["realized_pnl_usd"] > 0).mean() * 100.0) if len(eval_df) > 0 else 0.0

    # Sharpe anualizado sobre retornos semanales (52 semanas/año)
    if len(eval_df) > 2 and float(eval_df["total_return_pct"].std(ddof=1)) > 1e-8:
        sharpe = float((eval_df["total_return_pct"].mean() / eval_df["total_return_pct"].std(ddof=1)) * (52.0 ** 0.5))
    else:
        sharpe = 0.0

    # Max drawdown sobre curva acumulada de beneficios semanales (base 10.000 $)
    equity_curve = 10000.0 + eval_df["realized_pnl_usd"].cumsum()
    peaks = equity_curve.cummax()
    dd_usd = float((equity_curve - peaks).min()) if not equity_curve.empty else 0.0

    closed_pos = pos_df[pos_df["was_exit_accurate"].notna()].copy() if not pos_df.empty else pd.DataFrame()
    trade_wins = float((closed_pos["realized_pnl_usd"] > 0).mean() * 100.0) if not closed_pos.empty else 0.0
    exit_acc = float(closed_pos["was_exit_accurate"].astype(float).mean() * 100.0) if not closed_pos.empty else 0.0
    avg_eff = float(closed_pos["exit_efficiency_pct"].mean()) if not closed_pos.empty else 0.0
    avg_avoided = float(closed_pos["avoided_drawdown_pct"].mean()) if not closed_pos.empty else 0.0
    avg_missed = float(closed_pos["missed_upside_pct"].mean()) if not closed_pos.empty else 0.0

    return {
        "total_trials": int(len(trials_df)),
        "completed_trials": int(len(completed)),
        "active_trials": int((trials_df["status"] != "COMPLETED").sum()),
        "total_trades": int(len(pos_df)),
        "audited_trades": int(len(closed_pos)),
        "cumulative_pnl_usd": round(cum_pnl, 2),
        "cumulative_hold_pnl_usd": round(cum_hold_pnl, 2),
        "ml_exit_alpha_usd": round(ml_alpha, 2),
        "avg_weekly_return_pct": round(avg_ret, 3),
        "trial_win_rate_pct": round(trial_wins, 1),
        "trade_win_rate_pct": round(trade_wins, 1),
        "exit_accuracy_pct": round(exit_acc, 1),
        "avg_exit_efficiency_pct": round(avg_eff, 1),
        "avg_avoided_drawdown_pct": round(avg_avoided, 2),
        "avg_missed_upside_pct": round(avg_missed, 2),
        "sharpe_weekly_annualized": round(sharpe, 2),
        "max_drawdown_usd": round(dd_usd, 2),
    }
