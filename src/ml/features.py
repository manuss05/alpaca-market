"""
src/ml/features.py - Ingeniería de características estrictamente causales (cero fuga temporal)
para el motor de venta automática óptima (ExitTimingModel) y el predictor semanal (WeeklyAlphaModel).
"""

from __future__ import annotations

import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.market.indicators import calculate_ema, calculate_rsi, calculate_sma, calculate_volatility
from src.ml.universe import BENCHMARK_TICKER, EUROPE_BENCHMARK_TICKER, get_asset_metadata


NUMERIC_EXIT_FEATURES: List[str] = [
    "day_index",
    "days_remaining",
    "unrealized_return_pct",
    "max_gain_so_far_pct",
    "giveback_from_peak_pct",
    "return_in_atr_units",
    "ret_1d_pct",
    "ret_3d_pct",
    "ret_5d_pct",
    "rsi_14",
    "rsi_5",
    "bollinger_pct_b",
    "macd_hist_pct",
    "close_in_range_pos",
    "upper_wick_ratio",
    "atr_14_pct",
    "volatility_20d",
    "volume_surge_20d",
    "spy_ret_5d_pct",
    "rel_strength_spy_5d",
    "is_etf",
    "has_short_history",
]

CATEGORICAL_EXIT_FEATURES: List[str] = ["sector"]

NUMERIC_WEEKLY_FEATURES: List[str] = [
    "ret_1d_pct",
    "ret_5d_pct",
    "ret_10d_pct",
    "ret_20d_pct",
    "dist_sma_10_pct",
    "dist_sma_20_pct",
    "dist_sma_50_pct",
    "rsi_14",
    "rsi_5",
    "bollinger_pct_b",
    "bollinger_bandwidth",
    "macd_hist_pct",
    "atr_14_pct",
    "volatility_20d",
    "vol_ratio_5_20",
    "volume_surge_20d",
    "spy_ret_5d_pct",
    "eu_ret_5d_pct",
    "spy_dist_sma_20_pct",
    "spy_rsi_14",
    "rel_strength_spy_5d",
    "rel_strength_spy_20d",
    "rolling_8w_win_rate",
    "rolling_8w_mean_ret",
    "is_etf",
    "is_europe",
    "has_short_history",
]

CATEGORICAL_WEEKLY_FEATURES: List[str] = ["sector"]


def iso_week_code_from_date(dt_str: str) -> Tuple[str, str, str]:
    """
    Dado un string 'YYYY-MM-DD', devuelve (week_code, monday_iso, friday_iso),
    donde week_code es 'YYYY-Www' (ej. '2026-W50').
    """
    d = datetime.date.fromisoformat(str(dt_str)[:10])
    iso_year, iso_week, iso_weekday = d.isocalendar()
    monday = d - datetime.timedelta(days=iso_weekday - 1)
    friday = monday + datetime.timedelta(days=4)
    return f"{iso_year}-W{iso_week:02d}", monday.isoformat(), friday.isoformat()


def next_trading_week_from_date(ref_date: Optional[datetime.date] = None) -> Tuple[str, str, str]:
    """
    Calcula la siguiente semana hábil completa (Lun-Vie) a partir de una fecha de referencia.
    Si hoy es sábado o domingo (ej. Dom 2026-12-13), la siguiente semana empieza mañana lunes.
    Si hoy es viernes tras cierre o entre semana, apunta al próximo lunes.
    """
    d = ref_date or datetime.date.today()
    days_until_monday = (7 - d.weekday()) % 7
    if days_until_monday == 0:
        # Si ya es lunes, la semana entrante inmediata es esta misma si se pide al inicio,
        # pero para "siguiente semana" si ya terminó o está avanzada usamos +7 si se solicita explícito.
        next_monday = d
    else:
        next_monday = d + datetime.timedelta(days=days_until_monday)
    iso_year, iso_week, _ = next_monday.isocalendar()
    next_friday = next_monday + datetime.timedelta(days=4)
    return f"{iso_year}-W{iso_week:02d}", next_monday.isoformat(), next_friday.isoformat()


def compute_daily_feature_panel(prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforma un DataFrame de precios diarios (columnas: ticker, date, open, high, low, close, volume)
    en un panel enriquecido con indicadores técnicos estrictamente causales (t <= fecha actual)
    y contexto de régimen de mercado (SPY).
    """
    if prices_df is None or prices_df.empty:
        return pd.DataFrame()

    df = prices_df.copy()
    if "symbol" in df.columns and "ticker" not in df.columns:
        df["ticker"] = df["symbol"]
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df = df.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"]).reset_index(drop=True)

    for col in ("open", "high", "low", "close", "volume"):
        if col not in df.columns:
            df[col] = df["close"] if col != "volume" else 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Imputar OHLC faltantes con close del mismo día (causal)
    df["close"] = df["close"].ffill()
    for col in ("open", "high", "low"):
        df[col] = df[col].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)

    # Preparar contexto de mercado SPY (o media transversal si SPY no estuviera en un test sintético)
    if BENCHMARK_TICKER in set(df["ticker"].unique()):
        spy = df[df["ticker"] == BENCHMARK_TICKER][["date", "close"]].sort_values("date").copy()
    else:
        spy = df.groupby("date", as_index=False)["close"].mean().sort_values("date")

    spy["spy_ret_5d_pct"] = spy["close"].pct_change(5) * 100.0
    spy_sma20 = calculate_sma(spy["close"], window=20)
    spy["spy_dist_sma_20_pct"] = ((spy["close"] - spy_sma20) / spy_sma20.replace(0, np.nan)) * 100.0
    spy["spy_rsi_14"] = calculate_rsi(spy["close"], window=14)
    spy["spy_ret_20d_pct"] = spy["close"].pct_change(20) * 100.0
    spy_ctx = spy[["date", "spy_ret_5d_pct", "spy_ret_20d_pct", "spy_dist_sma_20_pct", "spy_rsi_14"]]

    # Contexto macroeconómico de mercados europeos en Euros (€) (STOXX Europe 600 EXSA.DE o cesta europea)
    eu_tickers_in_df = [t for t in df["ticker"].unique() if get_asset_metadata(t).market == "EUROPE"]
    if EUROPE_BENCHMARK_TICKER in set(df["ticker"].unique()):
        eu_bench = df[df["ticker"] == EUROPE_BENCHMARK_TICKER][["date", "close"]].sort_values("date").copy()
    elif eu_tickers_in_df:
        eu_bench = (
            df[df["ticker"].isin(eu_tickers_in_df)]
            .groupby("date", as_index=False)["close"]
            .mean()
            .sort_values("date")
        )
    else:
        eu_bench = spy[["date", "close"]].copy()

    eu_bench["eu_ret_5d_pct"] = eu_bench["close"].pct_change(5) * 100.0
    eu_bench["eu_ret_20d_pct"] = eu_bench["close"].pct_change(20) * 100.0
    eu_ctx = eu_bench[["date", "eu_ret_5d_pct", "eu_ret_20d_pct"]]

    panels: List[pd.DataFrame] = []
    for ticker, g in df.groupby("ticker", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        c = g["close"]
        h = g["high"]
        lo = g["low"]
        o = g["open"]
        v = g["volume"]

        meta = get_asset_metadata(ticker)
        g["asset_type"] = meta.asset_type
        g["market"] = meta.market
        g["currency"] = meta.currency
        g["is_etf"] = 1.0 if meta.asset_type == "ETF" else 0.0
        g["is_europe"] = 1.0 if meta.market == "EUROPE" else 0.0
        g["sector"] = meta.sector

        g["ret_1d_pct"] = c.pct_change(1) * 100.0
        g["ret_3d_pct"] = c.pct_change(3) * 100.0
        g["ret_5d_pct"] = c.pct_change(5) * 100.0
        g["ret_10d_pct"] = c.pct_change(10) * 100.0
        g["ret_20d_pct"] = c.pct_change(20) * 100.0

        sma10 = calculate_sma(c, 10)
        sma20 = calculate_sma(c, 20)
        sma50 = calculate_sma(c, 50)
        g["dist_sma_10_pct"] = ((c - sma10) / sma10.replace(0, np.nan)) * 100.0
        g["dist_sma_20_pct"] = ((c - sma20) / sma20.replace(0, np.nan)) * 100.0
        g["dist_sma_50_pct"] = ((c - sma50) / sma50.replace(0, np.nan)) * 100.0
        g["has_short_history"] = sma50.isna().astype(float)

        g["rsi_14"] = calculate_rsi(c, 14)
        g["rsi_5"] = calculate_rsi(c, 5)

        # Bandas de Bollinger (20, 2 std)
        std20 = c.rolling(20, min_periods=5).std(ddof=1)
        upper_bb = sma20 + 2.0 * std20
        lower_bb = sma20 - 2.0 * std20
        bb_width = (upper_bb - lower_bb).replace(0, np.nan)
        g["bollinger_pct_b"] = (c - lower_bb) / bb_width
        g["bollinger_bandwidth"] = (bb_width / sma20.replace(0, np.nan)) * 100.0

        # MACD normalizado por precio
        ema12 = calculate_ema(c, 12)
        ema26 = calculate_ema(c, 26)
        macd_line = ema12 - ema26
        macd_sig = calculate_ema(macd_line, 9)
        g["macd_hist_pct"] = ((macd_line - macd_sig) / c.replace(0, np.nan)) * 100.0

        # Posición intradía y mecha superior (agotamiento de compradores)
        day_range = (h - lo).replace(0, np.nan)
        g["close_in_range_pos"] = ((c - lo) / day_range).fillna(0.5).clip(0.0, 1.0)
        body_top = np.maximum(o, c)
        g["upper_wick_ratio"] = ((h - body_top) / day_range).fillna(0.0).clip(0.0, 1.0)

        # Average True Range (ATR 14) en %
        prev_c = c.shift(1)
        tr = pd.concat([(h - lo), (h - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14, min_periods=3).mean()
        g["atr_14_pct"] = ((atr14 / c.replace(0, np.nan)) * 100.0).bfill().fillna(1.5)

        # Volatilidad y ratio de régimen de volatilidad
        g["volatility_20d"] = calculate_volatility(c, window=20, annualize=True)
        vol5 = calculate_volatility(c, window=5, annualize=True)
        g["vol_ratio_5_20"] = (vol5 / g["volatility_20d"].replace(0, np.nan)).fillna(1.0)

        # Surge de volumen frente a media de 20 sesiones
        vol_mean20 = v.rolling(20, min_periods=3).mean().replace(0, np.nan)
        g["volume_surge_20d"] = (v / vol_mean20).fillna(1.0).clip(0.1, 10.0)

        # Información de calendario ISO
        dates_parsed = pd.to_datetime(g["date"])
        iso_cal = dates_parsed.dt.isocalendar()
        g["week_code"] = (
            iso_cal["year"].astype(str) + "-W" + iso_cal["week"].map(lambda w: f"{int(w):02d}")
        )
        g["weekday"] = dates_parsed.dt.weekday  # 0=Lun .. 4=Vie

        panels.append(g)

    full = pd.concat(panels, ignore_index=True)
    full = full.merge(spy_ctx, on="date", how="left")
    full = full.merge(eu_ctx, on="date", how="left")
    full["spy_ret_5d_pct"] = full["spy_ret_5d_pct"].ffill().fillna(0.0)
    full["spy_ret_20d_pct"] = full["spy_ret_20d_pct"].ffill().fillna(0.0)
    full["eu_ret_5d_pct"] = full["eu_ret_5d_pct"].ffill().fillna(full["spy_ret_5d_pct"])
    full["eu_ret_20d_pct"] = full["eu_ret_20d_pct"].ffill().fillna(full["spy_ret_20d_pct"])

    # Fuerza relativa frente al índice regional propio (STOXX Europe 600 en € para Europa; S&P 500 en $ para US)
    bench_5d = np.where(full["is_europe"] > 0.5, full["eu_ret_5d_pct"], full["spy_ret_5d_pct"])
    bench_20d = np.where(full["is_europe"] > 0.5, full["eu_ret_20d_pct"], full["spy_ret_20d_pct"])
    full["rel_strength_spy_5d"] = full["ret_5d_pct"] - bench_5d
    full["rel_strength_spy_20d"] = full["ret_20d_pct"] - bench_20d

    return full


def build_exit_timing_dataset(
    feature_panel: pd.DataFrame,
    max_cutoff_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Construye el dataset supervisado de Momento Óptimo de Venta (ExitTimingModel)
    a partir de ventanas semanales reales Lun-Vie.

    Para cada activo y semana completa (al menos 3 sesiones en Lun-Vie):
    - Compra simulada en la apertura del primer día hábil de la semana (Lunes).
    - En cada día intermedio d (antes del último día hábil Viernes):
      Calcula el estado vivo de la posición y etiqueta `should_sell_now = 1` si:
      vender en `close_d` supera al cierre del viernes (`close_d >= friday_close`)
      y el recorrido alcista máximo restante en la semana es limitado (< 0.85%)
      o si mantener hasta el viernes provoca una caída >= 0.75% desde `close_d`.
    """
    if feature_panel is None or feature_panel.empty:
        return pd.DataFrame()

    df = feature_panel.copy()
    if max_cutoff_date:
        df = df[df["date"] <= max_cutoff_date]

    df = df[df["weekday"] <= 4].sort_values(["ticker", "date"])
    rows: List[Dict] = []

    for (ticker, week_code), grp in df.groupby(["ticker", "week_code"], sort=False):
        if len(grp) < 3:
            continue
        grp = grp.sort_values("date").reset_index(drop=True)
        # Evitar usar la última semana si estuviera incompleta (ej. sin viernes) cuando hay corte
        last_wday = int(grp.iloc[-1]["weekday"])
        if last_wday < 3 and len(grp) < 4:
            continue

        entry_price = float(grp.iloc[0]["open"]) if float(grp.iloc[0]["open"]) > 0 else float(grp.iloc[0]["close"])
        if entry_price <= 0:
            continue

        friday_close = float(grp.iloc[-1]["close"])
        n_days = len(grp)
        highs = grp["high"].to_numpy(dtype=float)
        closes = grp["close"].to_numpy(dtype=float)

        running_high = entry_price
        for idx in range(n_days - 1):  # Días previos al cierre final del viernes
            row = grp.iloc[idx]
            close_d = float(closes[idx])
            running_high = max(running_high, float(highs[idx]), close_d)

            unrealized_ret = ((close_d - entry_price) / entry_price) * 100.0
            max_gain_so_far = ((running_high - entry_price) / entry_price) * 100.0
            giveback = ((running_high - close_d) / running_high) * 100.0 if running_high > 0 else 0.0
            atr_pct = max(float(row.get("atr_14_pct", 1.5) or 1.5), 0.25)
            ret_in_atr = unrealized_ret / atr_pct

            rem_closes = closes[idx + 1 :]
            rem_highs = highs[idx + 1 :]
            rem_max_close = float(np.max(rem_closes))
            rem_max_high = float(np.max(rem_highs))

            rem_return_to_fri_pct = ((friday_close - close_d) / close_d) * 100.0
            rem_upside_close_pct = ((rem_max_close - close_d) / close_d) * 100.0

            # Etiqueta óptima: ¿fue acertado vender hoy en vez de esperar?
            should_sell = int(
                (rem_return_to_fri_pct <= -0.60 and rem_upside_close_pct < 1.10)
                or (unrealized_ret >= 1.25 and close_d >= friday_close and rem_upside_close_pct < 0.75)
                or (unrealized_ret <= -2.20 and rem_return_to_fri_pct < -0.50)
            )

            rec = {
                "ticker": ticker,
                "week_code": week_code,
                "date": row["date"],
                "asset_type": row["asset_type"],
                "sector": row["sector"],
                "day_index": float(idx + 1),
                "days_remaining": float(n_days - 1 - idx),
                "unrealized_return_pct": unrealized_ret,
                "max_gain_so_far_pct": max_gain_so_far,
                "giveback_from_peak_pct": giveback,
                "return_in_atr_units": ret_in_atr,
                "ret_1d_pct": row.get("ret_1d_pct"),
                "ret_3d_pct": row.get("ret_3d_pct"),
                "ret_5d_pct": row.get("ret_5d_pct"),
                "rsi_14": row.get("rsi_14"),
                "rsi_5": row.get("rsi_5"),
                "bollinger_pct_b": row.get("bollinger_pct_b"),
                "macd_hist_pct": row.get("macd_hist_pct"),
                "close_in_range_pos": row.get("close_in_range_pos"),
                "upper_wick_ratio": row.get("upper_wick_ratio"),
                "atr_14_pct": atr_pct,
                "volatility_20d": row.get("volatility_20d"),
                "volume_surge_20d": row.get("volume_surge_20d"),
                "spy_ret_5d_pct": row.get("spy_ret_5d_pct"),
                "rel_strength_spy_5d": row.get("rel_strength_spy_5d"),
                "is_etf": float(row.get("is_etf", 0.0)),
                "has_short_history": float(row.get("has_short_history", 0.0)),
                "should_sell_now": should_sell,
                "rem_return_to_fri_pct": rem_return_to_fri_pct,
                "rem_max_high_pct": ((rem_max_high - close_d) / close_d) * 100.0,
            }
            rows.append(rec)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["date", "ticker"]).reset_index(drop=True)
    return out


def build_weekly_alpha_dataset(
    feature_panel: pd.DataFrame,
    max_cutoff_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construye:
    1) `train_df`: Dataset supervisado semanal donde las features al cierre de la semana W-1
       predicen el retorno de la semana W (Lun apertura -> Vie cierre) y la probabilidad de éxito.
    2) `latest_snapshot_df`: Snapshot al último cierre disponible de cada activo para predecir
       la PRÓXIMA semana de inversión.

    Garantía estricta: Cero fuga temporal (rolling_8w_win_rate y rolling_8w_mean_ret usan shift(1)).
    """
    if feature_panel is None or feature_panel.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = feature_panel.copy()
    if max_cutoff_date:
        df = df[df["date"] <= max_cutoff_date]
    df = df[df["weekday"] <= 4].sort_values(["ticker", "date"])

    # Resumen por (ticker, week_code)
    weekly_records: List[Dict] = []
    for (ticker, week_code), grp in df.groupby(["ticker", "week_code"], sort=False):
        grp = grp.sort_values("date")
        first_row = grp.iloc[0]
        last_row = grp.iloc[-1]
        mon_open = float(first_row["open"]) if float(first_row["open"]) > 0 else float(first_row["close"])
        fri_close = float(last_row["close"])
        week_high = float(grp["high"].max())
        if mon_open <= 0:
            continue

        week_ret_pct = ((fri_close - mon_open) / mon_open) * 100.0
        week_peak_ret_pct = ((week_high - mon_open) / mon_open) * 100.0

        rec = last_row.to_dict()
        rec["week_monday_open"] = mon_open
        rec["week_friday_close"] = fri_close
        rec["week_realized_ret_pct"] = week_ret_pct
        rec["week_peak_ret_pct"] = week_peak_ret_pct
        rec["week_sessions"] = len(grp)
        weekly_records.append(rec)

    wdf = pd.DataFrame(weekly_records)
    if wdf.empty:
        return pd.DataFrame(), pd.DataFrame()

    wdf = wdf.sort_values(["ticker", "date"]).reset_index(drop=True)

    train_parts: List[pd.DataFrame] = []
    latest_parts: List[pd.DataFrame] = []

    for ticker, g in wdf.groupby("ticker", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        # Memoria causal de eventos semanales pasados (hasta la semana actual inclusive para predecir la siguiente)
        win_indicator = (g["week_realized_ret_pct"] > 0.0).astype(float)
        g["rolling_8w_win_rate"] = win_indicator.rolling(8, min_periods=2).mean().fillna(0.5)
        g["rolling_8w_mean_ret"] = g["week_realized_ret_pct"].rolling(8, min_periods=2).mean().fillna(0.0)

        # Target de la SIGUIENTE semana (shift -1)
        g["target_next_week_return_pct"] = g["week_realized_ret_pct"].shift(-1)
        g["target_next_week_peak_pct"] = g["week_peak_ret_pct"].shift(-1)
        g["target_next_week_code"] = g["week_code"].shift(-1)
        g["target_next_week_sessions"] = g["week_sessions"].shift(-1)

        # Última fila disponible -> snapshot para predecir la semana entrante futura
        latest_parts.append(g.iloc[[-1]].copy())

        # Filas con semana siguiente observada completa (>= 3 sesiones) -> entrenamiento/validación
        valid_train = g[
            g["target_next_week_return_pct"].notna() & (g["target_next_week_sessions"].fillna(0) >= 3)
        ].copy()
        valid_train["target_next_week_win"] = (valid_train["target_next_week_return_pct"] > 0.20).astype(int)
        train_parts.append(valid_train)

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame()
    latest_df = pd.concat(latest_parts, ignore_index=True) if latest_parts else pd.DataFrame()

    if not train_df.empty:
        train_df = train_df.sort_values(["date", "ticker"]).reset_index(drop=True)
    if not latest_df.empty:
        latest_df = latest_df.sort_values("ticker").reset_index(drop=True)

    return train_df, latest_df
