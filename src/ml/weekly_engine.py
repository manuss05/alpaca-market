"""
src/ml/weekly_engine.py - Orquestador integral del Laboratorio Semanal de Machine Learning.

Implementa:
1. Sincronización masiva incremental del universo de 40 acciones populares y ETFs desde Alpaca IEX.
2. Ejecución Walk-Forward sin fuga temporal de pruebas semanales pasadas:
   - 1 prueba por semana (Lun-Vie, 5 días).
   - Compra aleatoria de hasta 5 acciones/ETFs con presupuesto de 10.000 $.
   - Venta automática durante la semana cuando el modelo ML (`ExitTimingModel`) detecta
     el momento óptimo (o cierre automático al final del viernes).
   - Vigilancia post-venta continua (durante el resto de la semana y +5 sesiones posteriores)
     para auditar si el momento de la venta fue acertado (`was_exit_accurate`).
3. Operativa en tiempo real sobre la cuenta Paper de Alpaca (`ALPACA_PAPER`):
   - Lanzamiento de la prueba semanal activa con órdenes reales en cuenta Paper (dinero simulado).
   - Ciclo de monitorización automática de ventas ML y vigilancia post-venta.
4. Reentrenamiento completo y generación del resumen de inversión para la siguiente semana.
"""

from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.db.ml_repository import (
    ensure_ml_schema,
    get_all_weekly_trials_df,
    get_parallel_carryover_positions_df,
    get_trial_positions_df,
    save_ml_model_runs,
    save_parallel_surveillance_logs,
    save_surveillance_logs,
    save_weekly_recommendations,
    upsert_alpaca_paper_order,
    upsert_parallel_carryover_position,
    upsert_trial_position,
    upsert_weekly_trial,
)
from src.db.repository import get_connection, insert_daily_fx_rates, insert_daily_prices, save_assets
from src.ml.advisor import generate_next_week_recommendations
from src.ml.features import (
    BENCHMARK_TICKER,
    build_exit_timing_dataset,
    build_weekly_alpha_dataset,
    compute_daily_feature_panel,
    iso_week_code_from_date,
    next_trading_week_from_date,
)
from src.ml.models import (
    DEFAULT_MODEL_BUNDLE_PATH,
    MLTradingModelBundle,
    estimate_parallel_exit_plan,
    evaluate_auto_exit_decision,
    evaluate_friday_carryover_decision,
    evaluate_post_sale_audit,
    load_model_bundle,
    train_and_evaluate_all_models,
)
from src.ml.universe import POPULAR_UNIVERSE, get_asset_metadata, sample_random_weekly_picks
from src.portfolio.models import AssetInfo
from src.trading.alpaca_paper import AlpacaPaperBroker

logger = logging.getLogger(__name__)


class WeeklyMLExperimentEngine:
    """Motor principal de experimentos semanales aleatorios, auto-venta ML y vigilancia post-venta."""

    def __init__(
        self,
        db_path: Union[str, Path, sqlite3.Connection] = "data/portfolio.db",
        broker: Optional[AlpacaPaperBroker] = None,
        model_bundle_path: Path = DEFAULT_MODEL_BUNDLE_PATH,
    ) -> None:
        self.db_path = db_path
        self.broker = broker or AlpacaPaperBroker()
        self.model_bundle_path = model_bundle_path
        ensure_ml_schema(self.db_path)

    def register_popular_universe_in_db(self) -> int:
        """Registra los 56 activos populares (40 EE. UU. en $ y 16 Europa en €) en la tabla `assets`."""
        assets_info = [
            AssetInfo(
                ticker=a.ticker,
                name=a.name,
                market=a.market,
                currency=a.currency,
                country=a.country,
                sector=a.sector,
                notes=f"{a.asset_type} - {a.category} ({'Alpaca' if a.alpaca_tradable else 'Europa €'})",
            )
            for a in POPULAR_UNIVERSE
        ]
        return save_assets(assets_info, self.db_path)

    def get_latest_eur_per_usd(self) -> float:
        """Obtiene el factor de conversión actual USD -> EUR (ej. ~0.92 € por cada 1 $) desde SQLite."""
        conn = get_connection(self.db_path)
        cur = conn.execute(
            """
            SELECT currency_pair, rate
            FROM daily_fx_rates
            WHERE currency_pair IN ('USDEUR', 'USDEUR=X', 'EURUSD', 'EURUSD=X')
            ORDER BY date DESC
            LIMIT 1;
            """
        )
        row = cur.fetchone()
        if row and float(row["rate"]) > 0:
            pair = str(row["currency_pair"]).upper()
            r = float(row["rate"])
            if pair.startswith("EURUSD"):
                return round(1.0 / r, 6)
            return round(r, 6)
        return 0.92

    def sync_universe_historical_data(
        self,
        start_date: str = "2024-06-01",
        end_date: Optional[str] = None,
        offline: bool = False,
        refresh_today: bool = False,
    ) -> int:
        """
        Descarga e inserta incrementalmente precios históricos diarios para todo el universo:
        - EE. UU. (USD $): vía Alpaca Market Data v2 (feed IEX).
        - Europa (EUR €) y tipo de cambio EUR/USD: vía Yahoo Finance (`yfinance`) en lote.
        Si `refresh_today=True`, vuelve a consultar el último día aunque ya exista vela intradía parcial.
        """
        self.register_popular_universe_in_db()
        if offline:
            return 0

        conn = get_connection(self.db_path)
        target_end = end_date or datetime.date.today().isoformat()
        us_tickers = [a.ticker for a in POPULAR_UNIVERSE if a.market == "US"]
        eu_tickers = [a.ticker for a in POPULAR_UNIVERSE if a.market == "EUROPE"]

        all_tickers = us_tickers + eu_tickers
        placeholders = ",".join("?" for _ in all_tickers)
        cur = conn.execute(
            f"SELECT ticker, MAX(date) as max_d, MIN(date) as min_d FROM daily_prices WHERE ticker IN ({placeholders}) GROUP BY ticker",
            all_tickers,
        )
        coverage = {r["ticker"]: (r["min_d"], r["max_d"]) for r in cur.fetchall()}

        inserted = 0

        start_buffer = (datetime.date.fromisoformat(start_date[:10]) + datetime.timedelta(days=10)).isoformat()

        # 1. Sincronización EE. UU. vía Alpaca IEX
        if self.broker.is_configured:
            need_full_us = [t for t in us_tickers if t not in coverage or coverage[t][0] > start_buffer]
            need_inc_us = [
                t for t in us_tickers
                if t in coverage and coverage[t][0] <= start_buffer
                and (coverage[t][1] < target_end or (refresh_today and coverage[t][1] <= target_end))
            ]

            if need_full_us:
                bars_full = self.broker.fetch_bulk_historical_bars(need_full_us, start_date=start_date, end_date=target_end)
                inserted += insert_daily_prices(bars_full, conn)

            if need_inc_us:
                min_max_d = min(coverage[t][1] for t in need_inc_us)
                if refresh_today and min_max_d == target_end:
                    inc_start = target_end
                else:
                    inc_start = (datetime.date.fromisoformat(min_max_d) + datetime.timedelta(days=1)).isoformat()
                    if refresh_today and inc_start > target_end:
                        inc_start = target_end
                if inc_start <= target_end:
                    bars_inc = self.broker.fetch_bulk_historical_bars(need_inc_us, start_date=inc_start, end_date=target_end)
                    inserted += insert_daily_prices(bars_inc, conn)

        # 2. Sincronización Mercados Europeos (EUR €) + Tipo de Cambio EUR/USD vía Yahoo Finance
        need_full_eu = [t for t in eu_tickers if t not in coverage or coverage[t][0] > start_buffer]
        need_inc_eu = [
            t for t in eu_tickers
            if t in coverage and coverage[t][0] <= start_buffer
            and (coverage[t][1] < target_end or (refresh_today and coverage[t][1] <= target_end))
        ]

        inserted += self._sync_europe_and_fx_yfinance(
            conn=conn,
            full_tickers=need_full_eu,
            inc_tickers=need_inc_eu,
            coverage=coverage,
            start_date=start_date,
            end_date=target_end,
            refresh_today=refresh_today,
        )

        return inserted

    def _sync_europe_and_fx_yfinance(
        self,
        conn: sqlite3.Connection,
        full_tickers: List[str],
        inc_tickers: List[str],
        coverage: Dict[str, Tuple[str, str]],
        start_date: str,
        end_date: str,
        refresh_today: bool = False,
    ) -> int:
        """Descarga en bloque cotizaciones europeas en Euros (€) y par EURUSD=X mediante yfinance."""
        try:
            import yfinance as yf
        except Exception:
            return 0

        end_excl = (datetime.date.fromisoformat(end_date[:10]) + datetime.timedelta(days=1)).isoformat()
        total_added = 0

        batches_to_fetch: List[Tuple[List[str], str]] = []
        if full_tickers:
            batches_to_fetch.append((full_tickers + ["EURUSD=X"], start_date))
        elif inc_tickers:
            min_max_eu = min(coverage[t][1] for t in inc_tickers)
            if refresh_today and min_max_eu == end_date:
                inc_start = end_date
            else:
                inc_start = (datetime.date.fromisoformat(min_max_eu) + datetime.timedelta(days=1)).isoformat()
                if refresh_today and inc_start > end_date:
                    inc_start = end_date
            if inc_start <= end_date:
                batches_to_fetch.append((inc_tickers + ["EURUSD=X"], inc_start))
        else:
            # Asegurar al menos tipo de cambio actualizado
            cur_fx = conn.execute("SELECT MAX(date) FROM daily_fx_rates WHERE currency_pair IN ('EURUSD=X', 'EURUSD')").fetchone()
            max_fx = cur_fx[0] if cur_fx and cur_fx[0] else None
            fx_start = start_date if not max_fx else (datetime.date.fromisoformat(max_fx) + datetime.timedelta(days=1)).isoformat()
            if fx_start <= end_date:
                batches_to_fetch.append((["EURUSD=X"], fx_start))

        for syms, s_date in batches_to_fetch:
            try:
                raw = yf.download(syms, start=s_date, end=end_excl, auto_adjust=False, progress=False, group_by="ticker")
                if raw is None or raw.empty:
                    continue

                eu_bars: List[Dict[str, Any]] = []
                fx_rows: List[Dict[str, Any]] = []

                is_multi = isinstance(raw.columns, pd.MultiIndex)
                for sym in syms:
                    if is_multi:
                        if sym not in raw.columns.get_level_values(0):
                            continue
                        sub = raw[sym].dropna(how="all")
                    else:
                        sub = raw.dropna(how="all")

                    for dt_idx, r in sub.iterrows():
                        d_str = dt_idx.strftime("%Y-%m-%d") if hasattr(dt_idx, "strftime") else str(dt_idx)[:10]
                        if d_str < s_date or d_str > end_date:
                            continue
                        c_val = r.get("Close")
                        if c_val is None or pd.isna(c_val) or float(c_val) <= 0:
                            continue
                        c_f = round(float(c_val), 4)

                        if sym == "EURUSD=X":
                            # Si 1 EUR = c_f USD, guardamos EURUSD=X y USDEUR=X
                            fx_rows.append(
                                {
                                    "currency_pair": "EURUSD=X",
                                    "date": d_str,
                                    "rate": c_f,
                                    "from_currency": "EUR",
                                    "to_currency": "USD",
                                    "source": "YFINANCE",
                                }
                            )
                            fx_rows.append(
                                {
                                    "currency_pair": "USDEUR=X",
                                    "date": d_str,
                                    "rate": round(1.0 / c_f, 6),
                                    "from_currency": "USD",
                                    "to_currency": "EUR",
                                    "source": "YFINANCE",
                                }
                            )
                        else:
                            o_f = round(float(r.get("Open", c_f) if pd.notna(r.get("Open")) else c_f), 4)
                            h_f = round(float(r.get("High", c_f) if pd.notna(r.get("High")) else c_f), 4)
                            l_f = round(float(r.get("Low", c_f) if pd.notna(r.get("Low")) else c_f), 4)
                            adj_f = round(float(r.get("Adj Close", c_f) if pd.notna(r.get("Adj Close")) else c_f), 4)
                            vol_f = float(r.get("Volume", 0.0) if pd.notna(r.get("Volume")) else 0.0)
                            eu_bars.append(
                                {
                                    "ticker": sym,
                                    "symbol": sym,
                                    "date": d_str,
                                    "open": o_f,
                                    "high": h_f,
                                    "low": l_f,
                                    "close": c_f,
                                    "adj_close": adj_f,
                                    "volume": vol_f,
                                    "source": "YFINANCE",
                                }
                            )

                if eu_bars:
                    total_added += insert_daily_prices(eu_bars, conn)
                if fx_rows:
                    insert_daily_fx_rates(fx_rows, conn)
            except Exception as e:
                logger.warning(f"Aviso en descarga Yahoo Finance Europa/FX: {e}")

        return total_added

    def load_universe_prices_df(self) -> pd.DataFrame:
        """Carga desde SQLite todo el histórico de precios del universo popular."""
        conn = get_connection(self.db_path)
        tickers = [a.ticker for a in POPULAR_UNIVERSE]
        placeholders = ",".join("?" for _ in tickers)
        df = pd.read_sql_query(
            f"""
            SELECT ticker, date, open, high, low, close, volume
            FROM daily_prices
            WHERE ticker IN ({placeholders})
            ORDER BY ticker ASC, date ASC;
            """,
            conn,
            params=tickers,
        )
        return df

    def run_walk_forward_weekly_trials(
        self,
        num_weeks: int = 24,
        budget_usd: float = 10000.0,
        max_assets: int = 5,
        min_assets: int = 3,
        base_seed: int = 202601,
        post_trial_watch_days: int = 5,
        retrain_every_n_weeks: int = 6,
    ) -> List[int]:
        """
        Ejecuta `num_weeks` pruebas semanales históricas (1 por semana ISO, Lun-Vie)
        mediante aprendizaje Walk-Forward estricto (el modelo ML que decide las ventas de la
        semana W solo se ha entrenado con semanas estrictamente anteriores a W).

        Para cada acción comprada:
        - Registra compra el lunes en apertura.
        - Evalúa venta automática día a día (Lun..Vie) con `ExitTimingModel`.
        - Tras vender, SIGUE VIGILANDO la acción el resto de la semana y durante
          `post_trial_watch_days` sesiones adicionales para verificar si fue el momento acertado.
        """
        prices_df = self.load_universe_prices_df()
        if prices_df.empty:
            raise RuntimeError("No hay precios históricos en SQLite para ejecutar las pruebas semanales.")

        panel = compute_daily_feature_panel(prices_df)
        weekday_panel = panel[panel["weekday"] <= 4].copy()

        # Identificar semanas completas disponibles (con al menos 3 días hábiles y >= 5 activos cotizando)
        week_stats = (
            weekday_panel.groupby("week_code")
            .agg(
                min_date=("date", "min"),
                max_date=("date", "max"),
                n_dates=("date", "nunique"),
                n_tickers=("ticker", "nunique"),
                max_wday=("weekday", "max"),
            )
            .reset_index()
        )
        valid_weeks = week_stats[
            (week_stats["n_dates"] >= 3) & (week_stats["n_tickers"] >= 3) & (week_stats["max_wday"] >= 3)
        ].sort_values("min_date")

        if valid_weeks.empty:
            return []

        selected_weeks = valid_weeks.tail(num_weeks).reset_index(drop=True)
        existing_df = get_all_weekly_trials_df(self.db_path)
        alpaca_paper_weeks = (
            set(existing_df[existing_df["execution_mode"] == "ALPACA_PAPER"]["week_code"].tolist())
            if not existing_df.empty
            else set()
        )
        created_trial_ids: List[int] = []
        current_bundle: Optional[MLTradingModelBundle] = None

        # Índice rápido por ticker para vigilancia post-semana
        by_ticker_panel: Dict[str, pd.DataFrame] = {
            t: g.sort_values("date").reset_index(drop=True) for t, g in weekday_panel.groupby("ticker")
        }

        # Retorno semanal de SPY como benchmark
        spy_df = by_ticker_panel.get(BENCHMARK_TICKER, pd.DataFrame())

        for w_idx, w_row in selected_weeks.iterrows():
            week_code = str(w_row["week_code"])
            if week_code in alpaca_paper_weeks:
                continue
            _, monday_iso, friday_iso = iso_week_code_from_date(str(w_row["min_date"]))
            cutoff_before_monday = (datetime.date.fromisoformat(monday_iso) - datetime.timedelta(days=1)).isoformat()

            # Reentrenamiento Walk-Forward estrictamente causal (< monday_iso)
            if current_bundle is None or (w_idx % max(1, retrain_every_n_weeks) == 0):
                exit_ds = build_exit_timing_dataset(panel, max_cutoff_date=cutoff_before_monday)
                weekly_ds, _ = build_weekly_alpha_dataset(panel, max_cutoff_date=cutoff_before_monday)
                if len(exit_ds) >= 40:
                    current_bundle = train_and_evaluate_all_models(
                        exit_df=exit_ds,
                        weekly_df=weekly_ds,
                        trained_until_date=cutoff_before_monday,
                        save_path=None,  # No sobrescribir bundle final durante pasos intermedios
                        fast_mode=True,
                    )

            # Activos con datos durante esa semana
            week_slice = weekday_panel[weekday_panel["week_code"] == week_code].copy()
            avail_open_prices: Dict[str, float] = {}
            ticker_week_bars: Dict[str, pd.DataFrame] = {}

            for tkr, g_t in week_slice.groupby("ticker"):
                g_t = g_t.sort_values("date").reset_index(drop=True)
                if len(g_t) >= 3:
                    open_px = float(g_t.iloc[0]["open"]) if float(g_t.iloc[0]["open"]) > 0 else float(g_t.iloc[0]["close"])
                    if open_px > 0:
                        avail_open_prices[str(tkr)] = open_px
                        ticker_week_bars[str(tkr)] = g_t

            if not avail_open_prices:
                continue

            week_seed = int(base_seed + w_idx * 37)
            picks = sample_random_weekly_picks(
                available_prices=avail_open_prices,
                budget_usd=budget_usd,
                min_assets=min(min_assets, len(avail_open_prices)),
                max_assets=min(max_assets, 5, len(avail_open_prices)),
                seed=week_seed,
                allow_fractional=True,
                only_alpaca_tradable=True,
            )

            # Calcular benchmark SPY de esa semana
            spy_ret_week = 0.0
            if not spy_df.empty:
                spy_w = spy_df[spy_df["week_code"] == week_code]
                if len(spy_w) >= 2:
                    s_open = float(spy_w.iloc[0]["open"]) or float(spy_w.iloc[0]["close"])
                    s_close = float(spy_w.iloc[-1]["close"])
                    if s_open > 0:
                        spy_ret_week = ((s_close - s_open) / s_open) * 100.0

            invested_total = round(sum(p.invested_usd for p in picks), 2)
            cash_rem = round(max(0.0, budget_usd - invested_total), 2)

            # Crear cabecera preliminar de la prueba semanal
            trial_id = upsert_weekly_trial(
                {
                    "week_code": week_code,
                    "monday_date": monday_iso,
                    "friday_date": friday_iso,
                    "execution_mode": "WALK_FORWARD_SIM",
                    "status": "COMPLETED",
                    "budget_usd": budget_usd,
                    "invested_usd": invested_total,
                    "cash_remaining_usd": cash_rem,
                    "num_assets": len(picks),
                    "random_seed": week_seed,
                    "benchmark_spy_return_pct": round(spy_ret_week, 4),
                    "model_version": current_bundle.version if current_bundle else "cold-start-v1",
                    "notes": f"Prueba semanal aleatoria Walk-Forward ({len(picks)} activos populares, presupuesto $10,000).",
                },
                self.db_path,
            )

            trial_realized_pnl = 0.0
            trial_hold_fri_pnl = 0.0
            accurate_exits = 0
            all_surv_logs: List[Dict[str, Any]] = []

            for pick in picks:
                tkr = pick.asset.ticker
                g_week = ticker_week_bars[tkr]
                entry_date = str(g_week.iloc[0]["date"])
                entry_price = float(pick.entry_price)
                shares = float(pick.shares)
                n_sess = len(g_week)

                sold = False
                exit_date = str(g_week.iloc[-1]["date"])
                exit_price = float(g_week.iloc[-1]["close"])
                exit_reason_code = "FRIDAY_CLOSE"
                exit_reason_detail = "Cierre al final de la ventana semanal (Viernes)."
                exit_ml_prob = 0.5
                exit_idx_in_week = n_sess - 1
                running_high = entry_price

                pos_daily_events: List[Dict[str, Any]] = []

                # Recorrer los 5 días (Lun-Vie): tenencia -> auto-venta -> vigilancia intra-semanal
                for d_idx in range(n_sess):
                    bar = g_week.iloc[d_idx]
                    b_date = str(bar["date"])
                    b_open = float(bar["open"])
                    b_high = float(bar["high"])
                    b_low = float(bar["low"])
                    b_close = float(bar["close"])
                    ret_from_entry = ((b_close - entry_price) / entry_price) * 100.0

                    if not sold:
                        running_high = max(running_high, b_high, b_close)
                        max_gain = ((running_high - entry_price) / entry_price) * 100.0
                        giveback = ((running_high - b_close) / running_high) * 100.0 if running_high > 0 else 0.0
                        atr_p = max(0.3, float(bar.get("atr_14_pct", 1.5) or 1.5))

                        state = bar.to_dict()
                        state.update(
                            {
                                "day_index": float(d_idx + 1),
                                "days_remaining": float(n_sess - 1 - d_idx),
                                "unrealized_return_pct": ret_from_entry,
                                "max_gain_so_far_pct": max_gain,
                                "giveback_from_peak_pct": giveback,
                                "return_in_atr_units": ret_from_entry / atr_p,
                            }
                        )
                        is_last_day = d_idx == (n_sess - 1)
                        carried_to_parallel_flag = False
                        carry_reason_str = ""
                        if is_last_day:
                            should_carry, c_reason, c_meta = evaluate_friday_carryover_decision(state, current_bundle)
                            if should_carry:
                                carried_to_parallel_flag = True
                                carry_reason_str = c_reason
                                sold = True
                                exit_date = b_date
                                exit_price = b_close
                                exit_reason_code = "CARRYOVER_TO_PARALLEL"
                                exit_reason_detail = c_reason
                                exit_ml_prob = c_meta["ml_sell_prob"]
                                exit_idx_in_week = d_idx
                                pos_daily_events.append(
                                    {
                                        "date": b_date,
                                        "day_index": d_idx + 1,
                                        "phase": "AUTO_EXIT",
                                        "open_price": b_open,
                                        "high_price": b_high,
                                        "low_price": b_low,
                                        "close_price": b_close,
                                        "return_from_entry_pct": round(ret_from_entry, 4),
                                        "delta_vs_exit_pct": 0.0,
                                        "ml_sell_prob": exit_ml_prob,
                                        "action_taken": "TRANSFER_PARALLEL",
                                        "notes": f"Traspasada a Cartera Paralela: {c_reason}",
                                    }
                                )

                        if not sold:
                            decision = evaluate_auto_exit_decision(state, current_bundle, is_friday_close=is_last_day)

                            if decision.should_sell:
                                sold = True
                                exit_date = b_date
                                exit_price = b_close
                                exit_reason_code = decision.reason_code
                                exit_reason_detail = decision.reason_detail
                                exit_ml_prob = decision.ml_sell_probability
                                exit_idx_in_week = d_idx
                                pos_daily_events.append(
                                    {
                                        "date": b_date,
                                        "day_index": d_idx + 1,
                                        "phase": "AUTO_EXIT",
                                        "open_price": b_open,
                                        "high_price": b_high,
                                        "low_price": b_low,
                                        "close_price": b_close,
                                        "return_from_entry_pct": round(ret_from_entry, 4),
                                        "delta_vs_exit_pct": 0.0,
                                        "ml_sell_prob": decision.ml_sell_probability,
                                        "action_taken": "FORCE_SELL_FRI" if is_last_day and decision.reason_code == "FRIDAY_CLOSE" else "AUTO_SELL",
                                        "notes": decision.reason_detail,
                                    }
                                )
                            else:
                                pos_daily_events.append(
                                    {
                                        "date": b_date,
                                        "day_index": d_idx + 1,
                                        "phase": "HOLDING",
                                        "open_price": b_open,
                                        "high_price": b_high,
                                        "low_price": b_low,
                                        "close_price": b_close,
                                        "return_from_entry_pct": round(ret_from_entry, 4),
                                        "delta_vs_exit_pct": None,
                                        "ml_sell_prob": decision.ml_sell_probability,
                                        "action_taken": "BUY_AND_HOLD" if d_idx == 0 else "HOLD",
                                        "notes": decision.reason_detail,
                                    }
                                )
                    else:
                        # YA VENDIDA: sigue vigilando la acción el resto de la semana (Lun-Vie)
                        delta_vs_exit = ((b_close - exit_price) / exit_price) * 100.0 if exit_price > 0 else 0.0
                        pos_daily_events.append(
                            {
                                "date": b_date,
                                "day_index": d_idx + 1,
                                "phase": "POST_SALE_WEEK",
                                "open_price": b_open,
                                "high_price": b_high,
                                "low_price": b_low,
                                "close_price": b_close,
                                "return_from_entry_pct": round(ret_from_entry, 4),
                                "delta_vs_exit_pct": round(delta_vs_exit, 4),
                                "ml_sell_prob": None,
                                "action_taken": "WATCH_POST_SALE",
                                "notes": f"Vigilancia post-venta (intra-semana): {delta_vs_exit:+.2f}% vs precio de venta (${exit_price:.2f}).",
                            }
                        )

                # Vigilancia extendida post-viernes (+5 sesiones posteriores para verificar seguimiento)
                full_tkr_df = by_ticker_panel[tkr]
                last_week_date = str(g_week.iloc[-1]["date"])
                after_fri = full_tkr_df[full_tkr_df["date"] > last_week_date].head(post_trial_watch_days)

                for extra_i, (_, af_bar) in enumerate(after_fri.iterrows(), 1):
                    af_close = float(af_bar["close"])
                    delta_vs_exit = ((af_close - exit_price) / exit_price) * 100.0 if exit_price > 0 else 0.0
                    ret_from_entry = ((af_close - entry_price) / entry_price) * 100.0
                    pos_daily_events.append(
                        {
                            "date": str(af_bar["date"]),
                            "day_index": n_sess + extra_i,
                            "phase": "POST_TRIAL_WATCH",
                            "open_price": float(af_bar["open"]),
                            "high_price": float(af_bar["high"]),
                            "low_price": float(af_bar["low"]),
                            "close_price": af_close,
                            "return_from_entry_pct": round(ret_from_entry, 4),
                            "delta_vs_exit_pct": round(delta_vs_exit, 4),
                            "ml_sell_prob": None,
                            "action_taken": "WATCH_POST_SALE",
                            "notes": f"Vigilancia post-prueba (+{extra_i}d): {delta_vs_exit:+.2f}% respecto a venta.",
                        }
                    )

                # Recopilar todas las barras posteriores a la venta para la auditoría de acierto
                post_sale_bars_for_audit: List[Dict[str, Any]] = []
                if exit_idx_in_week < n_sess - 1:
                    for rem_i in range(exit_idx_in_week + 1, n_sess):
                        rb = g_week.iloc[rem_i]
                        post_sale_bars_for_audit.append(
                            {"date": str(rb["date"]), "high": float(rb["high"]), "low": float(rb["low"]), "close": float(rb["close"])}
                        )
                for _, af_bar in after_fri.iterrows():
                    post_sale_bars_for_audit.append(
                        {"date": str(af_bar["date"]), "high": float(af_bar["high"]), "low": float(af_bar["low"]), "close": float(af_bar["close"])}
                    )

                friday_close_px = float(g_week.iloc[-1]["close"])
                week_high_px = float(g_week["high"].max())
                week_low_px = float(g_week["low"].min())

                audit = evaluate_post_sale_audit(
                    entry_price=entry_price,
                    exit_price=exit_price,
                    exit_date=exit_date,
                    friday_date=last_week_date,
                    friday_close_price=friday_close_px,
                    week_high_price=week_high_px,
                    week_low_price=week_low_px,
                    post_sale_bars=post_sale_bars_for_audit,
                    shares=shares,
                )

                entry_row0 = g_week.iloc[0]
                entry_feat_snapshot = {
                    "rsi_14": round(float(entry_row0.get("rsi_14", 50.0) or 50.0), 2),
                    "atr_14_pct": round(float(entry_row0.get("atr_14_pct", 1.5) or 1.5), 2),
                    "ret_5d_pct": round(float(entry_row0.get("ret_5d_pct", 0.0) or 0.0), 2),
                    "rel_strength_spy_5d": round(float(entry_row0.get("rel_strength_spy_5d", 0.0) or 0.0), 2),
                }

                pos_status = "CLOSED_AUDITED" if len(after_fri) >= 1 or exit_idx_in_week < n_sess - 1 or exit_reason_code == "CARRYOVER_TO_PARALLEL" else "SOLD_WATCHING"
                is_carried = exit_reason_code == "CARRYOVER_TO_PARALLEL"
                if is_carried:
                    audit["exit_verdict_label"] = "PRORROGADA_PARALELA"
                    audit["exit_audit_summary"] = (
                        f"🔁 Mantenida tras el viernes en Cartera Paralela (referencia viernes ${friday_close_px:.2f}, "
                        f"{audit['realized_return_pct']:+.2f}%). {exit_reason_detail}"
                    )

                pos_record = {
                    "trial_id": trial_id,
                    "week_code": week_code,
                    "ticker": tkr,
                    "asset_name": pick.asset.name,
                    "asset_type": pick.asset.asset_type,
                    "sector": pick.asset.sector,
                    "status": pos_status,
                    "allocated_budget_usd": pick.allocated_budget_usd,
                    "weight_pct": pick.target_weight_pct,
                    "entry_date": entry_date,
                    "entry_timestamp": f"{entry_date}T09:30:00-05:00",
                    "entry_price": entry_price,
                    "shares": shares,
                    "invested_usd": pick.invested_usd,
                    "exit_date": exit_date,
                    "exit_timestamp": f"{exit_date}T16:00:00-05:00",
                    "exit_price": exit_price,
                    "exit_reason_code": exit_reason_code,
                    "exit_reason_detail": exit_reason_detail,
                    "ml_exit_probability": exit_ml_prob,
                    "current_price": float(after_fri.iloc[-1]["close"]) if not after_fri.empty else friday_close_px,
                    "entry_features_json": entry_feat_snapshot,
                    "carried_over_to_parallel": 1 if is_carried else 0,
                    **audit,
                }
                position_id = upsert_trial_position(pos_record, self.db_path)

                if is_carried:
                    carry_id = self._simulate_historical_parallel_carryover(
                        trial_id=trial_id,
                        position_id=position_id,
                        week_code=week_code,
                        asset=pick.asset,
                        shares=shares,
                        entry_date=entry_date,
                        entry_price=entry_price,
                        friday_date=last_week_date,
                        friday_price=friday_close_px,
                        invested_usd=pick.invested_usd,
                        carry_reason=exit_reason_detail,
                        full_tkr_df=full_tkr_df,
                        bundle=current_bundle,
                        max_hold_days=15,
                    )
                    pos_record["parallel_carry_id"] = carry_id
                    upsert_trial_position(pos_record, self.db_path)

                for ev in pos_daily_events:
                    ev["position_id"] = position_id
                    ev["trial_id"] = trial_id
                    ev["ticker"] = tkr
                    all_surv_logs.append(ev)

                trial_realized_pnl += audit["realized_pnl_usd"]
                trial_hold_fri_pnl += audit["hold_to_friday_pnl_usd"]
                accurate_exits += int(audit["was_exit_accurate"])

            save_surveillance_logs(all_surv_logs, self.db_path)

            tot_ret_pct = (trial_realized_pnl / invested_total) * 100.0 if invested_total > 0 else 0.0
            hold_ret_pct = (trial_hold_fri_pnl / invested_total) * 100.0 if invested_total > 0 else 0.0
            ml_alpha_usd = trial_realized_pnl - trial_hold_fri_pnl
            acc_pct = (accurate_exits / len(picks)) * 100.0 if picks else 0.0

            # Actualizar cabecera con métricas auditadas definitivas
            upsert_weekly_trial(
                {
                    "week_code": week_code,
                    "monday_date": monday_iso,
                    "friday_date": friday_iso,
                    "execution_mode": "WALK_FORWARD_SIM",
                    "status": "COMPLETED",
                    "budget_usd": budget_usd,
                    "invested_usd": invested_total,
                    "cash_remaining_usd": cash_rem,
                    "num_assets": len(picks),
                    "random_seed": week_seed,
                    "realized_pnl_usd": round(trial_realized_pnl, 2),
                    "unrealized_pnl_usd": 0.0,
                    "total_return_pct": round(tot_ret_pct, 4),
                    "hold_to_friday_pnl_usd": round(trial_hold_fri_pnl, 2),
                    "hold_to_friday_return_pct": round(hold_ret_pct, 4),
                    "ml_exit_alpha_usd": round(ml_alpha_usd, 2),
                    "benchmark_spy_return_pct": round(spy_ret_week, 4),
                    "exits_acertadas_count": accurate_exits,
                    "exit_accuracy_pct": round(acc_pct, 2),
                    "model_version": current_bundle.version if current_bundle else "cold-start-v1",
                    "notes": (
                        f"Prueba Lun-Vie completada: P&L={trial_realized_pnl:+.2f} $ ({tot_ret_pct:+.2f}%) | "
                        f"Alpha ventas ML vs Viernes={ml_alpha_usd:+.2f} $ | Ventas acertadas={accurate_exits}/{len(picks)}."
                    ),
                },
                self.db_path,
            )
            created_trial_ids.append(trial_id)

        return created_trial_ids

    def _simulate_historical_parallel_carryover(
        self,
        trial_id: int,
        position_id: int,
        week_code: str,
        asset: Any,
        shares: float,
        entry_date: str,
        entry_price: float,
        friday_date: str,
        friday_price: float,
        invested_usd: float,
        carry_reason: str,
        full_tkr_df: pd.DataFrame,
        bundle: Optional[MLTradingModelBundle],
        max_hold_days: int = 15,
    ) -> int:
        """
        Simula en modo Walk-Forward la evolución diaria de una acción mantenida tras el viernes
        dentro de la **Cartera Paralela**, estimando en cada sesión cuándo vender y auditando el resultado.
        """
        future_bars = full_tkr_df[full_tkr_df["date"] > friday_date].reset_index(drop=True)
        fri_row = full_tkr_df[full_tkr_df["date"] == friday_date]
        init_state = fri_row.iloc[-1].to_dict() if not fri_row.empty else {"sector": asset.sector}

        init_plan = estimate_parallel_exit_plan(
            state_row=init_state,
            bundle=bundle,
            current_date_iso=friday_date,
            current_price=friday_price,
            original_entry_price=entry_price,
            friday_transfer_price=friday_price,
            peak_price=friday_price,
            days_in_parallel=0,
            max_hold_days=max_hold_days,
        )

        # Si no hay barras futuras aún (ej. viernes recién cerrado), queda abierta en HOLDING_PARALLEL
        if future_bars.empty:
            tot_pnl = round((friday_price - entry_price) * shares, 2)
            tot_ret = round(((friday_price - entry_price) / entry_price) * 100.0, 4) if entry_price > 0 else 0.0
            return upsert_parallel_carryover_position(
                {
                    "origin_trial_id": trial_id,
                    "origin_position_id": position_id,
                    "origin_week_code": week_code,
                    "ticker": asset.ticker,
                    "asset_name": asset.name,
                    "asset_type": asset.asset_type,
                    "sector": asset.sector,
                    "execution_mode": "WALK_FORWARD_SIM",
                    "status": "HOLDING_PARALLEL",
                    "shares": shares,
                    "original_entry_date": entry_date,
                    "original_entry_price": entry_price,
                    "friday_transfer_date": friday_date,
                    "friday_transfer_price": friday_price,
                    "invested_usd": invested_usd,
                    "current_price": friday_price,
                    "peak_price": friday_price,
                    "days_in_parallel": 0,
                    "max_hold_days": max_hold_days,
                    "carryover_reason": carry_reason,
                    "ml_sell_now_prob": init_plan["ml_sell_now_prob"],
                    "ml_next_5d_return_est_pct": init_plan["ml_next_5d_return_est_pct"],
                    "ml_next_5d_win_prob": init_plan["ml_next_5d_win_prob"],
                    "estimated_days_to_sell": init_plan["estimated_days_to_sell"],
                    "estimated_sell_date": init_plan["estimated_sell_date"],
                    "estimated_target_sell_price": init_plan["estimated_target_sell_price"],
                    "dynamic_trailing_stop_price": init_plan["dynamic_trailing_stop_price"],
                    "sell_guidance_label": init_plan["sell_guidance_label"],
                    "sell_guidance_detail": init_plan["sell_guidance_detail"],
                    "total_pnl_usd": tot_pnl,
                    "total_return_pct": tot_ret,
                    "extra_pnl_vs_friday_usd": 0.0,
                    "extra_return_vs_friday_pct": 0.0,
                },
                self.db_path,
            )

        peak_px = friday_price
        sold = False
        exit_idx = -1
        exit_dt = None
        exit_px = None
        exit_code = None
        exit_det = None
        last_plan = init_plan
        last_px = friday_price
        days_held = 0
        p_logs: List[Dict[str, Any]] = []

        horizon_bars = future_bars.head(max_hold_days + 5)
        for idx, (_, bar) in enumerate(horizon_bars.iterrows()):
            b_date = str(bar["date"])
            b_close = float(bar["close"])
            b_high = float(bar["high"])

            if not sold:
                days_held = idx + 1
                peak_px = max(peak_px, b_high, b_close)
                last_px = b_close
                plan = estimate_parallel_exit_plan(
                    state_row=bar.to_dict(),
                    bundle=bundle,
                    current_date_iso=b_date,
                    current_price=b_close,
                    original_entry_price=entry_price,
                    friday_transfer_price=friday_price,
                    peak_price=peak_px,
                    days_in_parallel=days_held,
                    max_hold_days=max_hold_days,
                )
                last_plan = plan
                ret_fri = ((b_close - friday_price) / friday_price) * 100.0 if friday_price > 0 else 0.0

                if plan["should_sell_now"]:
                    sold = True
                    exit_idx = idx
                    exit_dt = b_date
                    exit_px = b_close
                    exit_code = plan["exit_reason_code"]
                    exit_det = plan["exit_reason_detail"]
                    p_logs.append(
                        {
                            "date": b_date,
                            "day_in_parallel": days_held,
                            "phase": "PARALLEL_EXIT",
                            "close_price": b_close,
                            "estimated_target_price": plan["estimated_target_sell_price"],
                            "trailing_stop_price": plan["dynamic_trailing_stop_price"],
                            "ml_sell_prob": plan["ml_sell_now_prob"],
                            "estimated_days_left": 0,
                            "return_from_friday_pct": round(ret_fri, 4),
                            "action_taken": "PARALLEL_AUTO_SELL",
                            "notes": exit_det,
                        }
                    )
                else:
                    p_logs.append(
                        {
                            "date": b_date,
                            "day_in_parallel": days_held,
                            "phase": "HOLDING_PARALLEL",
                            "close_price": b_close,
                            "estimated_target_price": plan["estimated_target_sell_price"],
                            "trailing_stop_price": plan["dynamic_trailing_stop_price"],
                            "ml_sell_prob": plan["ml_sell_now_prob"],
                            "estimated_days_left": plan["estimated_days_to_sell"],
                            "return_from_friday_pct": round(ret_fri, 4),
                            "action_taken": "HOLD_PARALLEL",
                            "notes": plan["sell_guidance_detail"],
                        }
                    )
            else:
                # Vigilancia post-venta de la Cartera Paralela (hasta +5 días tras su venta)
                if idx - exit_idx <= 5:
                    ret_fri = ((b_close - friday_price) / friday_price) * 100.0 if friday_price > 0 else 0.0
                    delta_ex = ((b_close - float(exit_px)) / float(exit_px)) * 100.0 if exit_px else 0.0
                    p_logs.append(
                        {
                            "date": b_date,
                            "day_in_parallel": idx + 1,
                            "phase": "PARALLEL_POST_SALE",
                            "close_price": b_close,
                            "estimated_target_price": None,
                            "trailing_stop_price": None,
                            "ml_sell_prob": None,
                            "estimated_days_left": None,
                            "return_from_friday_pct": round(ret_fri, 4),
                            "action_taken": "WATCH_PARALLEL_POST_SALE",
                            "notes": f"Vigilancia tras venta paralela: {delta_ex:+.2f}% vs venta (${float(exit_px):.2f}).",
                        }
                    )

        ref_px = float(exit_px) if sold and exit_px is not None else last_px
        tot_pnl = round((ref_px - entry_price) * shares, 2)
        tot_ret = round(((ref_px - entry_price) / entry_price) * 100.0, 4) if entry_price > 0 else 0.0
        extra_pnl = round((ref_px - friday_price) * shares, 2)
        extra_ret = round(((ref_px - friday_price) / friday_price) * 100.0, 4) if friday_price > 0 else 0.0

        ps_high, ps_low, was_acc, audit_txt = None, None, None, ""
        if sold and exit_px is not None:
            after_sell = horizon_bars.iloc[exit_idx + 1 : exit_idx + 6]
            if not after_sell.empty:
                ps_high = round(float(after_sell["high"].max()), 4)
                ps_low = round(float(after_sell["low"].min()), 4)
                ps_end = float(after_sell.iloc[-1]["close"])
                was_acc = 1 if (exit_px >= ps_end * 0.995 or extra_ret >= 1.0) else 0
                audit_txt = (
                    f"{'✅ Venta paralela acertada' if was_acc else '⏳ Venta paralela mejorable'}: "
                    f"vendida a ${exit_px:.2f} ({extra_pnl:+.2f} $ / {extra_ret:+.2f}% extra sobre el viernes ${friday_price:.2f}); "
                    f"rango posterior [${ps_low:.2f}, ${ps_high:.2f}]."
                )
            else:
                was_acc = 1 if extra_ret >= 0 else 0
                audit_txt = f"Vendida en Cartera Paralela a ${exit_px:.2f} ({extra_pnl:+.2f} $ vs viernes)."
            c_status = "CLOSED_AUDITED" if not after_sell.empty else "SOLD_WATCHING"
        else:
            c_status = "HOLDING_PARALLEL"
            audit_txt = last_plan["sell_guidance_detail"]

        carry_id = upsert_parallel_carryover_position(
            {
                "origin_trial_id": trial_id,
                "origin_position_id": position_id,
                "origin_week_code": week_code,
                "ticker": asset.ticker,
                "asset_name": asset.name,
                "asset_type": asset.asset_type,
                "sector": asset.sector,
                "execution_mode": "WALK_FORWARD_SIM",
                "status": c_status,
                "shares": shares,
                "original_entry_date": entry_date,
                "original_entry_price": entry_price,
                "friday_transfer_date": friday_date,
                "friday_transfer_price": friday_price,
                "invested_usd": invested_usd,
                "current_price": ref_px,
                "peak_price": peak_px,
                "days_in_parallel": days_held,
                "max_hold_days": max_hold_days,
                "carryover_reason": carry_reason,
                "ml_sell_now_prob": last_plan["ml_sell_now_prob"],
                "ml_next_5d_return_est_pct": last_plan["ml_next_5d_return_est_pct"],
                "ml_next_5d_win_prob": last_plan["ml_next_5d_win_prob"],
                "estimated_days_to_sell": last_plan["estimated_days_to_sell"],
                "estimated_sell_date": last_plan["estimated_sell_date"],
                "estimated_target_sell_price": last_plan["estimated_target_sell_price"],
                "dynamic_trailing_stop_price": last_plan["dynamic_trailing_stop_price"],
                "sell_guidance_label": last_plan["sell_guidance_label"],
                "sell_guidance_detail": last_plan["sell_guidance_detail"],
                "exit_date": exit_dt,
                "exit_price": exit_px,
                "exit_reason_code": exit_code,
                "exit_reason_detail": exit_det,
                "total_pnl_usd": tot_pnl,
                "total_return_pct": tot_ret,
                "extra_pnl_vs_friday_usd": extra_pnl,
                "extra_return_vs_friday_pct": extra_ret,
                "post_sale_high_price": ps_high,
                "post_sale_low_price": ps_low,
                "was_parallel_exit_accurate": was_acc,
                "parallel_audit_summary": audit_txt,
            },
            self.db_path,
        )

        for lg in p_logs:
            lg["carry_id"] = carry_id
            lg["ticker"] = asset.ticker
        save_parallel_surveillance_logs(p_logs, self.db_path)
        return carry_id

    def train_production_models_and_recommendations(
        self,
        ref_date: Optional[datetime.date] = None,
        fetch_external_expectations: bool = False,
        fast_mode: bool = False,
    ) -> Tuple[MLTradingModelBundle, List[Dict[str, Any]]]:
        """
        Entrena los modelos ML de producción con todo el histórico disponible,
        guarda sus métricas comparativas en `ml_model_runs` y genera las recomendaciones
        clasificadas para invertir en la siguiente semana (`weekly_recommendations`).
        """
        prices_df = self.load_universe_prices_df()
        if prices_df.empty:
            raise RuntimeError("No hay precios en SQLite para entrenar los modelos ML.")

        panel = compute_daily_feature_panel(prices_df)
        max_date = str(panel["date"].max())
        exit_ds = build_exit_timing_dataset(panel)
        weekly_ds, latest_snap = build_weekly_alpha_dataset(panel)

        bundle = train_and_evaluate_all_models(
            exit_df=exit_ds,
            weekly_df=weekly_ds,
            trained_until_date=max_date,
            save_path=self.model_bundle_path,
            fast_mode=fast_mode,
        )
        if bundle.model_runs_records:
            save_ml_model_runs(bundle.model_runs_records, clear_previous_for_task=True, db_path=self.db_path)

        hist_positions = get_trial_positions_df(db_path=self.db_path)
        eur_per_usd = self.get_latest_eur_per_usd()
        recs = generate_next_week_recommendations(
            latest_snapshot_df=latest_snap,
            bundle=bundle,
            historical_positions_df=hist_positions,
            ref_date=ref_date,
            budget_usd=10000.0,
            eur_per_usd=eur_per_usd,
            top_n_portfolio=5,
            fetch_external_expectations=fetch_external_expectations,
        )
        if recs:
            save_weekly_recommendations(recs, db_path=self.db_path)

        return bundle, recs

    def launch_weekly_trial(
        self,
        target_date: Optional[datetime.date] = None,
        budget_usd: float = 10000.0,
        min_assets: int = 3,
        max_assets: int = 5,
        seed: Optional[int] = None,
        use_alpaca_paper: bool = True,
        force_replace: bool = False,
    ) -> Dict[str, Any]:
        """
        Inicia la prueba semanal oficial (1 por semana, Lun-Vie, máx 10.000 $, máx 5 activos).
        Si hoy es sábado o domingo, programa/abre la prueba para la semana entrante (Lun-Vie).
        Si `use_alpaca_paper=True` y existen credenciales Paper, envía las órdenes de COMPRA
        reales a la cuenta simulada de Alpaca (`paper=True`).
        """
        if budget_usd <= 0 or budget_usd > 10000.01:
            raise ValueError("El presupuesto de la prueba semanal no puede superar 10.000 $.")
        if max_assets < 1 or max_assets > 5:
            raise ValueError("Cada prueba semanal admite como máximo 5 acciones o ETFs.")

        d = target_date or datetime.date.today()
        if d.weekday() >= 5:
            week_code, monday_iso, friday_iso = next_trading_week_from_date(d)
        else:
            week_code, monday_iso, friday_iso = iso_week_code_from_date(d.isoformat())

        existing_trials = get_all_weekly_trials_df(self.db_path)
        if not existing_trials.empty and week_code in set(existing_trials["week_code"].tolist()):
            if not force_replace:
                row = existing_trials[existing_trials["week_code"] == week_code].iloc[0].to_dict()
                row["already_existed"] = True
                return row

        # Obtener precios más recientes (Alpaca en vivo -> fallback SQLite)
        latest_prices: Dict[str, float] = {}
        is_market_open = False
        can_use_paper = bool(use_alpaca_paper and self.broker.is_configured)

        if can_use_paper:
            try:
                clk = self.broker.get_market_clock()
                is_market_open = bool(clk.get("is_open", False))
                us_alpaca_syms = [a.ticker for a in POPULAR_UNIVERSE if a.alpaca_tradable]
                latest_prices = self.broker.get_latest_prices_bulk(us_alpaca_syms)
            except Exception as e:
                logger.warning(f"No se pudieron consultar precios en tiempo real de Alpaca, usando SQLite: {e}")

        if len(latest_prices) < 5:
            conn = get_connection(self.db_path)
            cur = conn.execute(
                """
                SELECT ticker, close
                FROM daily_prices
                WHERE (ticker, date) IN (
                    SELECT ticker, MAX(date) FROM daily_prices GROUP BY ticker
                );
                """
            )
            for r in cur.fetchall():
                if r["ticker"] not in latest_prices and float(r["close"]) > 0:
                    latest_prices[r["ticker"]] = float(r["close"])

        if not latest_prices:
            raise RuntimeError("No hay cotizaciones disponibles para seleccionar acciones aleatorias.")

        # Si enviamos órdenes a Alpaca con mercado cerrado, usar acciones enteras para que Alpaca las encole sin rechazo
        allow_frac = bool(is_market_open or not can_use_paper)
        if seed is None:
            seed = int( monday_iso.replace("-", "") ) % 1000000

        picks = sample_random_weekly_picks(
            available_prices=latest_prices,
            budget_usd=budget_usd,
            min_assets=min_assets,
            max_assets=max_assets,
            seed=seed,
            allow_fractional=allow_frac,
            only_alpaca_tradable=can_use_paper,
        )

        invested_total = round(sum(p.invested_usd for p in picks), 2)
        cash_rem = round(max(0.0, budget_usd - invested_total), 2)
        exec_mode = "ALPACA_PAPER" if can_use_paper else "LOCAL_SIM"
        trial_status = "ACTIVE" if is_market_open or not can_use_paper else "PENDING_OPEN"
        bundle = load_model_bundle(self.model_bundle_path)

        trial_id = upsert_weekly_trial(
            {
                "week_code": week_code,
                "monday_date": monday_iso,
                "friday_date": friday_iso,
                "execution_mode": exec_mode,
                "status": trial_status,
                "budget_usd": budget_usd,
                "invested_usd": invested_total,
                "cash_remaining_usd": cash_rem,
                "num_assets": len(picks),
                "random_seed": seed,
                "model_version": bundle.version if bundle else "ml-v2-live",
                "notes": (
                    f"Prueba semanal {week_code} ({monday_iso} a {friday_iso}) lanzada en modo {exec_mode} "
                    f"con {len(picks)} activos populares aleatorios (${invested_total:,.2f} / $10,000.00)."
                ),
            },
            self.db_path,
        )

        submitted_orders: List[Dict[str, Any]] = []
        active_parallel_df = get_parallel_carryover_positions_df(status_filter="HOLDING_PARALLEL", db_path=self.db_path)
        parallel_by_ticker = (
            {str(r["ticker"]).upper(): r for _, r in active_parallel_df.iterrows()}
            if not active_parallel_df.empty
            else {}
        )

        for pick in picks:
            tkr = pick.asset.ticker
            overlap_row = parallel_by_ticker.get(tkr.upper())
            overlap_note = (
                f" [Coincidencia con Cartera Paralela: lote nuevo independiente de {pick.shares} tít. sumado sin afectar "
                f"a los {overlap_row['shares']} tít. prorrogados de {overlap_row['origin_week_code']}]."
                if overlap_row is not None
                else ""
            )
            alpaca_oid = None
            alpaca_ostatus = None
            pos_status = "OPEN"

            if can_use_paper:
                try:
                    c_oid = f"ml-{week_code}-{tkr}-buy"
                    ord_info = self.broker.submit_paper_buy_order(
                        symbol=tkr,
                        qty=pick.shares,
                        client_order_id=c_oid,
                    )
                    alpaca_oid = ord_info["alpaca_order_id"]
                    alpaca_ostatus = ord_info["status"]
                    if ord_info.get("filled_avg_price"):
                        pick.entry_price = float(ord_info["filled_avg_price"])
                        pick.invested_usd = round(pick.shares * pick.entry_price, 2)
                    pos_status = "OPEN" if alpaca_ostatus == "FILLED" else "PENDING_BUY"
                    submitted_orders.append(ord_info)
                except Exception as e:
                    logger.warning(f"Aviso al enviar orden Paper BUY para {tkr}: {e}")
                    alpaca_ostatus = f"SIM_FALLBACK ({str(e)[:40]})"

            pos_id = upsert_trial_position(
                {
                    "trial_id": trial_id,
                    "week_code": week_code,
                    "ticker": tkr,
                    "asset_name": pick.asset.name,
                    "asset_type": pick.asset.asset_type,
                    "sector": pick.asset.sector,
                    "status": pos_status,
                    "allocated_budget_usd": pick.allocated_budget_usd,
                    "weight_pct": pick.target_weight_pct,
                    "entry_date": monday_iso,
                    "entry_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "entry_price": pick.entry_price,
                    "shares": pick.shares,
                    "invested_usd": pick.invested_usd,
                    "alpaca_buy_order_id": alpaca_oid,
                    "alpaca_buy_status": alpaca_ostatus or "SIMULATED_FILLED",
                    "current_price": pick.entry_price,
                    "exit_verdict_label": "ABIERTA",
                    "exit_audit_summary": f"Posición activa bajo vigilancia automática del motor ML (Lun-Vie).{overlap_note}",
                },
                self.db_path,
            )

            if alpaca_oid:
                for oi in submitted_orders:
                    if oi["alpaca_order_id"] == alpaca_oid:
                        oi["trial_id"] = trial_id
                        oi["position_id"] = pos_id
                        oi["week_code"] = week_code
                        oi["reason"] = f"Compra aleatoria inicial prueba semanal {week_code}"
                        upsert_alpaca_paper_order(oi, self.db_path)

            save_surveillance_logs(
                [
                    {
                        "position_id": pos_id,
                        "trial_id": trial_id,
                        "ticker": tkr,
                        "date": monday_iso,
                        "day_index": 1,
                        "phase": "HOLDING",
                        "open_price": pick.entry_price,
                        "high_price": pick.entry_price,
                        "low_price": pick.entry_price,
                        "close_price": pick.entry_price,
                        "return_from_entry_pct": 0.0,
                        "delta_vs_exit_pct": None,
                        "ml_sell_prob": 0.0,
                        "action_taken": "BUY_QUEUED" if pos_status == "PENDING_BUY" else "BUY_AND_HOLD",
                        "notes": f"Compra inicial registrada ({pick.shares} títulos a ${pick.entry_price:.2f}).",
                    }
                ],
                self.db_path,
            )

        return {
            "trial_id": trial_id,
            "week_code": week_code,
            "monday_date": monday_iso,
            "friday_date": friday_iso,
            "execution_mode": exec_mode,
            "status": trial_status,
            "invested_usd": invested_total,
            "num_assets": len(picks),
            "picks": [p.asset.ticker for p in picks],
            "alpaca_orders_submitted": len(submitted_orders),
            "already_existed": False,
        }

    def monitor_active_trials_and_surveillance(
        self,
        as_of_date: Optional[str] = None,
        use_alpaca_paper: bool = True,
    ) -> Dict[str, Any]:
        """
        Ejecuta un ciclo de vigilancia sobre pruebas en estado PENDING_OPEN, ACTIVE o SURVEILLANCE:
        1. Sincroniza órdenes pendientes en Alpaca Paper (compras ejecutadas en apertura).
        2. Evalúa posiciones abiertas (`OPEN`) con el modelo ML (`ExitTimingModel`) y ejecuta
           la venta automática cuando corresponde (o al cierre del viernes).
        3. Continúa vigilando las acciones YA VENDIDAS (`SOLD_WATCHING`) para comprobar y
           actualizar si la venta automática se realizó en el momento acertado.
        """
        today_iso = as_of_date or datetime.date.today().isoformat()
        can_paper = bool(use_alpaca_paper and self.broker.is_configured)
        prices_df = self.load_universe_prices_df()
        panel = compute_daily_feature_panel(prices_df) if not prices_df.empty else pd.DataFrame()
        bundle = load_model_bundle(self.model_bundle_path)

        trials_df = get_all_weekly_trials_df(self.db_path)
        active_trials = (
            trials_df[trials_df["status"].isin(["PENDING_OPEN", "ACTIVE", "SURVEILLANCE"])].copy()
            if not trials_df.empty
            else pd.DataFrame()
        )
        parallel_df = get_parallel_carryover_positions_df(db_path=self.db_path)
        active_parallel = (
            parallel_df[parallel_df["status"].isin(["HOLDING_PARALLEL", "SOLD_WATCHING"])].copy()
            if not parallel_df.empty
            else pd.DataFrame()
        )

        if active_trials.empty and active_parallel.empty:
            return {
                "checked_trials": 0,
                "auto_sells": 0,
                "post_sale_updates": 0,
                "carried_to_parallel": 0,
                "parallel_sells": 0,
            }

        live_quotes: Dict[str, float] = {}
        if can_paper:
            try:
                syms_set = set()
                if not active_trials.empty:
                    all_pos = get_trial_positions_df(db_path=self.db_path)
                    syms_set.update(all_pos[all_pos["trial_id"].isin(active_trials["trial_id"])]["ticker"].unique().tolist())
                if not active_parallel.empty:
                    syms_set.update(active_parallel["ticker"].unique().tolist())
                if syms_set:
                    live_quotes = self.broker.get_latest_prices_bulk(sorted(syms_set))
            except Exception:
                live_quotes = {}

        auto_sells = 0
        post_sale_updates = 0
        carried_to_parallel = 0

        for _, t_row in active_trials.iterrows():
            tid = int(t_row["trial_id"])
            w_code = str(t_row["week_code"])
            mon_d = str(t_row["monday_date"])
            fri_d = str(t_row["friday_date"])
            pos_df = get_trial_positions_df(trial_id=tid, db_path=self.db_path)

            if today_iso < mon_d:
                # La prueba está programada para el lunes entrante; sincronizar estado de órdenes en cola si existen
                if can_paper:
                    for _, p in pos_df.iterrows():
                        oid = p.get("alpaca_buy_order_id")
                        if oid:
                            o_sync = self.broker.get_order_by_id(str(oid))
                            if o_sync:
                                o_sync["trial_id"] = tid
                                o_sync["position_id"] = int(p["position_id"])
                                o_sync["week_code"] = w_code
                                upsert_alpaca_paper_order(o_sync, self.db_path)
                continue

            trial_realized = 0.0
            trial_unrealized = 0.0
            open_count = 0
            watching_count = 0
            accurate_count = 0

            for _, p in pos_df.iterrows():
                pid = int(p["position_id"])
                tkr = str(p["ticker"])
                p_status = str(p["status"])
                entry_px = float(p["entry_price"])
                shares = float(p["shares"])

                # 1. Sincronizar fill real de compra en Alpaca si estaba en PENDING_BUY
                alpaca_b_status = p.get("alpaca_buy_status")
                if p_status == "PENDING_BUY":
                    oid = p.get("alpaca_buy_order_id")
                    if can_paper and oid:
                        o_sync = self.broker.get_order_by_id(str(oid))
                        if o_sync:
                            alpaca_b_status = o_sync.get("status") or alpaca_b_status
                            if o_sync.get("filled_avg_price"):
                                entry_px = float(o_sync["filled_avg_price"])
                                shares = float(o_sync.get("filled_qty") or shares)
                                p_status = "OPEN"
                            o_sync["trial_id"] = tid
                            o_sync["position_id"] = pid
                            o_sync["week_code"] = w_code
                            upsert_alpaca_paper_order(o_sync, self.db_path)
                    elif today_iso >= mon_d:
                        p_status = "OPEN"

                # Obtener última fila de features y precio actual
                t_hist = panel[(panel["ticker"] == tkr) & (panel["date"] <= today_iso)] if not panel.empty else pd.DataFrame()
                curr_px = live_quotes.get(tkr)
                if not curr_px and not t_hist.empty:
                    curr_px = float(t_hist.iloc[-1]["close"])
                if not curr_px:
                    curr_px = entry_px

                # 2. Si está OPEN: evaluar si el modelo ML ordena vender automáticamente ahora
                if p_status == "OPEN":
                    w_hist = t_hist[(t_hist["date"] >= mon_d) & (t_hist["date"] <= fri_d)] if not t_hist.empty else pd.DataFrame()
                    w_high = max(float(w_hist["high"].max()) if not w_hist.empty else curr_px, curr_px, entry_px)
                    d_elapsed = max(1, len(w_hist)) if not w_hist.empty else 1
                    ret_pct = ((curr_px - entry_px) / entry_px) * 100.0 if entry_px > 0 else 0.0
                    max_gain = ((w_high - entry_px) / entry_px) * 100.0 if entry_px > 0 else 0.0
                    giveback = ((w_high - curr_px) / w_high) * 100.0 if w_high > 0 else 0.0

                    state = t_hist.iloc[-1].to_dict() if not t_hist.empty else {"sector": p["sector"], "is_etf": 1.0 if p["asset_type"] == "ETF" else 0.0}
                    atr_p = max(0.35, float(state.get("atr_14_pct", 1.5) or 1.5))
                    state.update(
                        {
                            "day_index": float(min(5, d_elapsed)),
                            "days_remaining": float(max(0, 5 - d_elapsed)),
                            "unrealized_return_pct": ret_pct,
                            "max_gain_so_far_pct": max_gain,
                            "giveback_from_peak_pct": giveback,
                            "return_in_atr_units": ret_pct / atr_p,
                        }
                    )
                    is_fri_or_past = today_iso >= fri_d
                    if is_fri_or_past:
                        should_carry, c_reason, c_meta = evaluate_friday_carryover_decision(state, bundle)
                        if should_carry:
                            # Traspasar a Cartera Paralela SIN vender las acciones en Alpaca Paper
                            plan = estimate_parallel_exit_plan(
                                state_row=state,
                                bundle=bundle,
                                current_date_iso=fri_d,
                                current_price=curr_px,
                                original_entry_price=entry_px,
                                friday_transfer_price=curr_px,
                                peak_price=w_high,
                                days_in_parallel=0,
                                max_hold_days=15,
                            )
                            pnl_fri = round((curr_px - entry_px) * shares, 2)
                            ret_fri = round(((curr_px - entry_px) / entry_px) * 100.0, 4) if entry_px > 0 else 0.0
                            carry_id = upsert_parallel_carryover_position(
                                {
                                    "origin_trial_id": tid,
                                    "origin_position_id": pid,
                                    "origin_week_code": w_code,
                                    "ticker": tkr,
                                    "asset_name": p["asset_name"],
                                    "asset_type": p["asset_type"],
                                    "sector": p["sector"],
                                    "execution_mode": t_row["execution_mode"],
                                    "status": "HOLDING_PARALLEL",
                                    "shares": shares,
                                    "original_entry_date": p["entry_date"],
                                    "original_entry_price": entry_px,
                                    "friday_transfer_date": fri_d,
                                    "friday_transfer_price": curr_px,
                                    "invested_usd": round(entry_px * shares, 2),
                                    "current_price": curr_px,
                                    "peak_price": w_high,
                                    "days_in_parallel": 0,
                                    "max_hold_days": 15,
                                    "carryover_reason": c_reason,
                                    "ml_sell_now_prob": plan["ml_sell_now_prob"],
                                    "ml_next_5d_return_est_pct": plan["ml_next_5d_return_est_pct"],
                                    "ml_next_5d_win_prob": plan["ml_next_5d_win_prob"],
                                    "estimated_days_to_sell": plan["estimated_days_to_sell"],
                                    "estimated_sell_date": plan["estimated_sell_date"],
                                    "estimated_target_sell_price": plan["estimated_target_sell_price"],
                                    "dynamic_trailing_stop_price": plan["dynamic_trailing_stop_price"],
                                    "sell_guidance_label": plan["sell_guidance_label"],
                                    "sell_guidance_detail": plan["sell_guidance_detail"],
                                    "total_pnl_usd": pnl_fri,
                                    "total_return_pct": ret_fri,
                                    "extra_pnl_vs_friday_usd": 0.0,
                                    "extra_return_vs_friday_pct": 0.0,
                                    "parallel_audit_summary": plan["sell_guidance_detail"],
                                },
                                self.db_path,
                            )
                            save_parallel_surveillance_logs(
                                [
                                    {
                                        "carry_id": carry_id,
                                        "ticker": tkr,
                                        "date": fri_d,
                                        "day_in_parallel": 0,
                                        "phase": "HOLDING_PARALLEL",
                                        "close_price": curr_px,
                                        "estimated_target_price": plan["estimated_target_sell_price"],
                                        "trailing_stop_price": plan["dynamic_trailing_stop_price"],
                                        "ml_sell_prob": plan["ml_sell_now_prob"],
                                        "estimated_days_left": plan["estimated_days_to_sell"],
                                        "return_from_friday_pct": 0.0,
                                        "action_taken": "TRANSFER_FROM_TRIAL",
                                        "notes": c_reason,
                                    }
                                ],
                                self.db_path,
                            )
                            p_upd = p.to_dict()
                            p_upd.update(
                                {
                                    "status": "CLOSED_AUDITED",
                                    "entry_price": entry_px,
                                    "shares": shares,
                                    "invested_usd": round(entry_px * shares, 2),
                                    "alpaca_buy_status": alpaca_b_status,
                                    "exit_date": fri_d,
                                    "exit_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                    "exit_price": curr_px,
                                    "exit_reason_code": "CARRYOVER_TO_PARALLEL",
                                    "exit_reason_detail": c_reason,
                                    "ml_exit_probability": c_meta["ml_sell_prob"],
                                    "current_price": curr_px,
                                    "realized_pnl_usd": pnl_fri,
                                    "realized_return_pct": ret_fri,
                                    "friday_close_price": curr_px,
                                    "hold_to_friday_pnl_usd": pnl_fri,
                                    "hold_to_friday_return_pct": ret_fri,
                                    "was_exit_accurate": 1,
                                    "exit_verdict_label": "PRORROGADA_PARALELA",
                                    "exit_audit_summary": (
                                        f"🔁 Mantenida tras el viernes en Cartera Paralela ({shares} tít. @ ${curr_px:.2f}, "
                                        f"venta estimada {plan['estimated_sell_date']} / obj. ${plan['estimated_target_sell_price']:.2f})."
                                    ),
                                    "carried_over_to_parallel": 1,
                                    "parallel_carry_id": carry_id,
                                }
                            )
                            upsert_trial_position(p_upd, self.db_path)
                            save_surveillance_logs(
                                [
                                    {
                                        "position_id": pid,
                                        "trial_id": tid,
                                        "ticker": tkr,
                                        "date": fri_d,
                                        "day_index": d_elapsed,
                                        "phase": "AUTO_EXIT",
                                        "open_price": curr_px,
                                        "high_price": curr_px,
                                        "low_price": curr_px,
                                        "close_price": curr_px,
                                        "return_from_entry_pct": ret_fri,
                                        "delta_vs_exit_pct": 0.0,
                                        "ml_sell_prob": c_meta["ml_sell_prob"],
                                        "action_taken": "TRANSFER_PARALLEL",
                                        "notes": c_reason,
                                    }
                                ],
                                self.db_path,
                            )
                            trial_realized += pnl_fri
                            accurate_count += 1
                            carried_to_parallel += 1
                            continue

                    decision = evaluate_auto_exit_decision(state, bundle, is_friday_close=is_fri_or_past)

                    if decision.should_sell:
                        sell_oid = None
                        sell_ostatus = "SIMULATED_FILLED"
                        if can_paper and t_row["execution_mode"] == "ALPACA_PAPER":
                            try:
                                s_ord = self.broker.submit_paper_sell_order(
                                    symbol=tkr,
                                    qty=shares,
                                    client_order_id=f"ml-{w_code}-{tkr}-s-{int(time.time())%100000}",
                                )
                                sell_oid = s_ord["alpaca_order_id"]
                                sell_ostatus = s_ord["status"]
                                if s_ord.get("filled_avg_price"):
                                    curr_px = float(s_ord["filled_avg_price"])
                                s_ord["trial_id"] = tid
                                s_ord["position_id"] = pid
                                s_ord["week_code"] = w_code
                                s_ord["reason"] = decision.reason_detail
                                upsert_alpaca_paper_order(s_ord, self.db_path)
                            except Exception as e:
                                logger.warning(f"Aviso en orden Paper SELL {tkr}: {e}")

                        pnl_usd = round((curr_px - entry_px) * shares, 2)
                        ret_real = round(((curr_px - entry_px) / entry_px) * 100.0, 4) if entry_px > 0 else 0.0
                        p_upd = p.to_dict()
                        p_upd.update(
                            {
                                "status": "SOLD_WATCHING",
                                "entry_price": entry_px,
                                "shares": shares,
                                "exit_date": today_iso,
                                "exit_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                "exit_price": curr_px,
                                "exit_reason_code": decision.reason_code,
                                "exit_reason_detail": decision.reason_detail,
                                "ml_exit_probability": decision.ml_sell_probability,
                                "alpaca_sell_order_id": sell_oid,
                                "alpaca_sell_status": sell_ostatus,
                                "current_price": curr_px,
                                "realized_pnl_usd": pnl_usd,
                                "realized_return_pct": ret_real,
                                "exit_verdict_label": "EN_VIGILANCIA",
                                "exit_audit_summary": (
                                    f"Vendida automáticamente a ${curr_px:.2f} ({ret_real:+.2f}%). "
                                    "En vigilancia post-venta activa para comprobar si fue el momento acertado."
                                ),
                            }
                        )
                        upsert_trial_position(p_upd, self.db_path)
                        save_surveillance_logs(
                            [
                                {
                                    "position_id": pid,
                                    "trial_id": tid,
                                    "ticker": tkr,
                                    "date": today_iso,
                                    "day_index": d_elapsed,
                                    "phase": "AUTO_EXIT",
                                    "open_price": curr_px,
                                    "high_price": curr_px,
                                    "low_price": curr_px,
                                    "close_price": curr_px,
                                    "return_from_entry_pct": ret_real,
                                    "delta_vs_exit_pct": 0.0,
                                    "ml_sell_prob": decision.ml_sell_probability,
                                    "action_taken": "AUTO_SELL",
                                    "notes": decision.reason_detail,
                                }
                            ],
                            self.db_path,
                        )
                        trial_realized += pnl_usd
                        watching_count += 1
                        auto_sells += 1
                    else:
                        latent_u = round((curr_px - entry_px) * shares, 2)
                        latent_pct = round(((curr_px - entry_px) / entry_px) * 100.0, 4) if entry_px > 0 else 0.0
                        p_upd = p.to_dict()
                        p_upd["status"] = "OPEN"
                        p_upd["entry_price"] = entry_px
                        p_upd["shares"] = shares
                        p_upd["invested_usd"] = round(entry_px * shares, 2)
                        p_upd["alpaca_buy_status"] = alpaca_b_status
                        p_upd["current_price"] = curr_px
                        p_upd["realized_pnl_usd"] = latent_u
                        p_upd["realized_return_pct"] = latent_pct
                        p_upd["exit_audit_summary"] = (
                            f"Posición abierta en Alpaca Paper: precio actual ${curr_px:.2f} "
                            f"(P&L latente {latent_u:+.2f} $ / {latent_pct:+.2f}%). {decision.reason_detail}"
                        )
                        upsert_trial_position(p_upd, self.db_path)
                        save_surveillance_logs(
                            [
                                {
                                    "position_id": pid,
                                    "trial_id": tid,
                                    "ticker": tkr,
                                    "date": today_iso,
                                    "day_index": d_elapsed,
                                    "phase": "HOLDING",
                                    "open_price": curr_px,
                                    "high_price": curr_px,
                                    "low_price": curr_px,
                                    "close_price": curr_px,
                                    "return_from_entry_pct": round(ret_pct, 4),
                                    "delta_vs_exit_pct": None,
                                    "ml_sell_prob": decision.ml_sell_probability,
                                    "action_taken": "HOLD",
                                    "notes": decision.reason_detail,
                                }
                            ],
                            self.db_path,
                        )
                        trial_unrealized += (curr_px - entry_px) * shares
                        open_count += 1

                # 3. Si está SOLD_WATCHING: actualizar vigilancia post-venta y auditar acierto
                elif p_status in ("SOLD_WATCHING", "CLOSED_AUDITED"):
                    exit_px = float(p["exit_price"] or curr_px)
                    exit_dt = str(p["exit_date"] or today_iso)
                    after_exit = t_hist[t_hist["date"] > exit_dt] if not t_hist.empty else pd.DataFrame()
                    post_bars = [
                        {"date": str(r["date"]), "high": float(r["high"]), "low": float(r["low"]), "close": float(r["close"])}
                        for _, r in after_exit.iterrows()
                    ]
                    if today_iso > exit_dt and (not post_bars or post_bars[-1]["date"] < today_iso):
                        post_bars.append({"date": today_iso, "high": curr_px, "low": curr_px, "close": curr_px})

                    w_hist = t_hist[(t_hist["date"] >= mon_d) & (t_hist["date"] <= fri_d)] if not t_hist.empty else pd.DataFrame()
                    fri_close_px = float(w_hist.iloc[-1]["close"]) if not w_hist.empty else curr_px
                    w_high_px = float(w_hist["high"].max()) if not w_hist.empty else max(entry_px, exit_px, curr_px)
                    w_low_px = float(w_hist["low"].min()) if not w_hist.empty else min(entry_px, exit_px, curr_px)

                    audit = evaluate_post_sale_audit(
                        entry_price=entry_px,
                        exit_price=exit_px,
                        exit_date=exit_dt,
                        friday_date=fri_d,
                        friday_close_price=fri_close_px,
                        week_high_price=w_high_px,
                        week_low_price=w_low_px,
                        post_sale_bars=post_bars,
                        shares=shares,
                    )
                    done_watching = today_iso > fri_d and len(post_bars) >= 3
                    p_upd = p.to_dict()
                    p_upd.update(audit)
                    p_upd["current_price"] = curr_px
                    p_upd["status"] = "CLOSED_AUDITED" if done_watching else "SOLD_WATCHING"
                    upsert_trial_position(p_upd, self.db_path)

                    if today_iso > exit_dt:
                        delta_exit = ((curr_px - exit_px) / exit_px) * 100.0 if exit_px > 0 else 0.0
                        save_surveillance_logs(
                            [
                                {
                                    "position_id": pid,
                                    "trial_id": tid,
                                    "ticker": tkr,
                                    "date": today_iso,
                                    "day_index": 5 + len(post_bars),
                                    "phase": "POST_SALE_WEEK" if today_iso <= fri_d else "POST_TRIAL_WATCH",
                                    "open_price": curr_px,
                                    "high_price": curr_px,
                                    "low_price": curr_px,
                                    "close_price": curr_px,
                                    "return_from_entry_pct": round(((curr_px - entry_px) / entry_px) * 100.0, 4),
                                    "delta_vs_exit_pct": round(delta_exit, 4),
                                    "ml_sell_prob": None,
                                    "action_taken": "WATCH_POST_SALE",
                                    "notes": f"Vigilancia post-venta: {delta_exit:+.2f}% respecto a venta (${exit_px:.2f}).",
                                }
                            ],
                            self.db_path,
                        )
                        post_sale_updates += 1

                    trial_realized += float(audit["realized_pnl_usd"])
                    accurate_count += int(audit["was_exit_accurate"])
                    if not done_watching:
                        watching_count += 1

            # Actualizar estado agregado de la prueba semanal
            new_t_status = "ACTIVE" if open_count > 0 else ("SURVEILLANCE" if watching_count > 0 and today_iso <= fri_d else "COMPLETED")
            inv_u = float(t_row["invested_usd"])
            t_upd = t_row.to_dict()
            t_upd.update(
                {
                    "status": new_t_status,
                    "realized_pnl_usd": round(trial_realized, 2),
                    "unrealized_pnl_usd": round(trial_unrealized, 2),
                    "total_return_pct": round(((trial_realized + trial_unrealized) / inv_u) * 100.0, 4) if inv_u > 0 else 0.0,
                    "exits_acertadas_count": accurate_count,
                    "exit_accuracy_pct": round((accurate_count / max(1, len(pos_df))) * 100.0, 2),
                }
            )
            upsert_weekly_trial(t_upd, self.db_path)

        parallel_sells = self._monitor_live_parallel_portfolio(
            today_iso=today_iso,
            panel=panel,
            bundle=bundle,
            live_quotes=live_quotes,
            can_paper=can_paper,
        )

        return {
            "checked_trials": int(len(active_trials)),
            "auto_sells": auto_sells,
            "post_sale_updates": post_sale_updates,
            "carried_to_parallel": carried_to_parallel,
            "parallel_sells": parallel_sells,
        }

    def _monitor_live_parallel_portfolio(
        self,
        today_iso: str,
        panel: pd.DataFrame,
        bundle: Optional[MLTradingModelBundle],
        live_quotes: Dict[str, float],
        can_paper: bool,
    ) -> int:
        """
        Actualiza diariamente las acciones en la **Cartera Paralela** (`HOLDING_PARALLEL`),
        recalculando cuándo se deben vender (`estimated_sell_date`), su precio objetivo y stop,
        y ejecutando la orden de venta por cantidad exacta (`shares`) cuando se activa la señal ML.
        """
        p_df = get_parallel_carryover_positions_df(db_path=self.db_path)
        if p_df.empty:
            return 0

        live_sub = p_df[
            (p_df["execution_mode"] != "WALK_FORWARD_SIM")
            & (p_df["status"].isin(["HOLDING_PARALLEL", "SOLD_WATCHING"]))
        ].copy()
        if live_sub.empty:
            return 0

        parallel_sells = 0
        for _, row in live_sub.iterrows():
            cid = int(row["carry_id"])
            tkr = str(row["ticker"])
            shares = float(row["shares"])
            orig_px = float(row["original_entry_price"])
            fri_dt = str(row["friday_transfer_date"])
            fri_px = float(row["friday_transfer_price"])

            t_hist = panel[(panel["ticker"] == tkr) & (panel["date"] <= today_iso)] if not panel.empty else pd.DataFrame()
            curr_px = live_quotes.get(tkr)
            if not curr_px and not t_hist.empty:
                curr_px = float(t_hist.iloc[-1]["close"])
            if not curr_px:
                curr_px = float(row["current_price"])

            after_fri = t_hist[t_hist["date"] > fri_dt] if not t_hist.empty else pd.DataFrame()
            days_in_par = len(after_fri)
            if today_iso > fri_dt and (after_fri.empty or str(after_fri.iloc[-1]["date"]) < today_iso):
                days_in_par += 1

            if row["status"] == "HOLDING_PARALLEL":
                hist_high = float(after_fri["high"].max()) if not after_fri.empty else curr_px
                peak_px = max(float(row["peak_price"]), hist_high, curr_px)
                state = t_hist.iloc[-1].to_dict() if not t_hist.empty else {"sector": row["sector"]}

                plan = estimate_parallel_exit_plan(
                    state_row=state,
                    bundle=bundle,
                    current_date_iso=today_iso,
                    current_price=curr_px,
                    original_entry_price=orig_px,
                    friday_transfer_price=fri_px,
                    peak_price=peak_px,
                    days_in_parallel=days_in_par,
                    max_hold_days=int(row["max_hold_days"] or 15),
                )

                upd = row.to_dict()
                tot_pnl = round((curr_px - orig_px) * shares, 2)
                tot_ret = round(((curr_px - orig_px) / orig_px) * 100.0, 4) if orig_px > 0 else 0.0
                extra_pnl = round((curr_px - fri_px) * shares, 2)
                extra_ret = round(((curr_px - fri_px) / fri_px) * 100.0, 4) if fri_px > 0 else 0.0

                if plan["should_sell_now"] and days_in_par >= 1:
                    sell_oid = None
                    sell_ostatus = "SIMULATED_FILLED"
                    if can_paper and row["execution_mode"] == "ALPACA_PAPER":
                        try:
                            # Vender EXCLUSIVAMENTE los títulos de este lote paralelo (sin afectar lotes nuevos)
                            s_ord = self.broker.submit_paper_sell_order(
                                symbol=tkr,
                                qty=shares,
                                client_order_id=f"par-{cid}-{tkr}-s-{int(time.time())%100000}",
                            )
                            sell_oid = s_ord["alpaca_order_id"]
                            sell_ostatus = s_ord["status"]
                            if s_ord.get("filled_avg_price"):
                                curr_px = float(s_ord["filled_avg_price"])
                                tot_pnl = round((curr_px - orig_px) * shares, 2)
                                extra_pnl = round((curr_px - fri_px) * shares, 2)
                            s_ord["week_code"] = f"PAR-{row['origin_week_code']}"
                            s_ord["reason"] = plan["exit_reason_detail"]
                            upsert_alpaca_paper_order(s_ord, self.db_path)
                        except Exception as e:
                            logger.warning(f"Aviso en orden Paper SELL Cartera Paralela {tkr}: {e}")

                    upd.update(
                        {
                            "status": "SOLD_WATCHING",
                            "current_price": curr_px,
                            "peak_price": peak_px,
                            "days_in_parallel": days_in_par,
                            "ml_sell_now_prob": plan["ml_sell_now_prob"],
                            "ml_next_5d_return_est_pct": plan["ml_next_5d_return_est_pct"],
                            "ml_next_5d_win_prob": plan["ml_next_5d_win_prob"],
                            "estimated_days_to_sell": 0,
                            "estimated_sell_date": today_iso,
                            "estimated_target_sell_price": curr_px,
                            "dynamic_trailing_stop_price": plan["dynamic_trailing_stop_price"],
                            "sell_guidance_label": "🔴 VENDIDA EN PARALELO",
                            "sell_guidance_detail": plan["exit_reason_detail"],
                            "exit_date": today_iso,
                            "exit_price": curr_px,
                            "exit_reason_code": plan["exit_reason_code"],
                            "exit_reason_detail": plan["exit_reason_detail"],
                            "alpaca_sell_order_id": sell_oid,
                            "alpaca_sell_status": sell_ostatus,
                            "total_pnl_usd": tot_pnl,
                            "total_return_pct": tot_ret,
                            "extra_pnl_vs_friday_usd": extra_pnl,
                            "extra_return_vs_friday_pct": extra_ret,
                            "parallel_audit_summary": f"Vendida en Cartera Paralela a ${curr_px:.2f} ({extra_pnl:+.2f} $ vs viernes). En vigilancia post-venta.",
                        }
                    )
                    upsert_parallel_carryover_position(upd, self.db_path)
                    save_parallel_surveillance_logs(
                        [
                            {
                                "carry_id": cid,
                                "ticker": tkr,
                                "date": today_iso,
                                "day_in_parallel": days_in_par,
                                "phase": "PARALLEL_EXIT",
                                "close_price": curr_px,
                                "estimated_target_price": curr_px,
                                "trailing_stop_price": plan["dynamic_trailing_stop_price"],
                                "ml_sell_prob": plan["ml_sell_now_prob"],
                                "estimated_days_left": 0,
                                "return_from_friday_pct": extra_ret,
                                "action_taken": "PARALLEL_AUTO_SELL",
                                "notes": plan["exit_reason_detail"],
                            }
                        ],
                        self.db_path,
                    )
                    parallel_sells += 1
                else:
                    upd.update(
                        {
                            "current_price": curr_px,
                            "peak_price": peak_px,
                            "days_in_parallel": days_in_par,
                            "ml_sell_now_prob": plan["ml_sell_now_prob"],
                            "ml_next_5d_return_est_pct": plan["ml_next_5d_return_est_pct"],
                            "ml_next_5d_win_prob": plan["ml_next_5d_win_prob"],
                            "estimated_days_to_sell": plan["estimated_days_to_sell"],
                            "estimated_sell_date": plan["estimated_sell_date"],
                            "estimated_target_sell_price": plan["estimated_target_sell_price"],
                            "dynamic_trailing_stop_price": plan["dynamic_trailing_stop_price"],
                            "sell_guidance_label": plan["sell_guidance_label"],
                            "sell_guidance_detail": plan["sell_guidance_detail"],
                            "total_pnl_usd": tot_pnl,
                            "total_return_pct": tot_ret,
                            "extra_pnl_vs_friday_usd": extra_pnl,
                            "extra_return_vs_friday_pct": extra_ret,
                            "parallel_audit_summary": plan["sell_guidance_detail"],
                        }
                    )
                    upsert_parallel_carryover_position(upd, self.db_path)
                    if today_iso > fri_dt:
                        save_parallel_surveillance_logs(
                            [
                                {
                                    "carry_id": cid,
                                    "ticker": tkr,
                                    "date": today_iso,
                                    "day_in_parallel": days_in_par,
                                    "phase": "HOLDING_PARALLEL",
                                    "close_price": curr_px,
                                    "estimated_target_price": plan["estimated_target_sell_price"],
                                    "trailing_stop_price": plan["dynamic_trailing_stop_price"],
                                    "ml_sell_prob": plan["ml_sell_now_prob"],
                                    "estimated_days_left": plan["estimated_days_to_sell"],
                                    "return_from_friday_pct": extra_ret,
                                    "action_taken": "HOLD_PARALLEL",
                                    "notes": plan["sell_guidance_detail"],
                                }
                            ],
                            self.db_path,
                        )
        return parallel_sells
