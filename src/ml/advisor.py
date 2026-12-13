"""
src/ml/advisor.py - Motor Recomendador Transatlántico para la Siguiente Semana (EE. UU. $ + Europa €).

Incorpora tanto acciones estadounidenses (operables en Alpaca Paper) como valores líderes de los
mercados europeos en Euros (€) (Madrid .MC, Fráncfort .DE, París .PA, Ámsterdam .AS, Milán .MI),
evaluando todo el universo bajo dos pilares:
1. Aprendizaje de Eventos Pasados (45%): memoria de pruebas semanales anteriores, tasa de semanas
   alcistas, fuerza relativa frente a su índice regional (S&P 500 o STOXX Europe 600 €) y estructura técnica.
2. Expectativas Futuras (55%): predicciones ML a 5 días, probabilidad alcista, banda al 95% y
   consenso prospectivo de analistas (precio objetivo y recomendación institucional).

Selecciona específicamente **las 5 mejores acciones (`STOCK`) para comprar** con diversificación
sectorial y presencia transatlántica (EE. UU. + Europa en €), valorando precios y asignaciones en € y $.
"""

from __future__ import annotations

import datetime
import json
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.ml.features import (
    CATEGORICAL_WEEKLY_FEATURES,
    NUMERIC_WEEKLY_FEATURES,
    next_trading_week_from_date,
)
from src.ml.models import MLTradingModelBundle, _safe_prob
from src.ml.universe import get_asset_metadata

logger = logging.getLogger(__name__)


def fetch_forward_market_expectations(
    tickers: List[str],
    offline: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Consulta expectativas prospectivas de mercado (consenso de analistas, precio objetivo
    en divisa nativa $ o € y recomendación institucional) tanto para EE. UU. como Europa.
    """
    expectations: Dict[str, Dict[str, Any]] = {}
    if offline or not tickers:
        return expectations

    try:
        import yfinance as yf
    except Exception:
        return expectations

    for ticker in tickers:
        try:
            t_obj = yf.Ticker(ticker)
            info = t_obj.fast_info if hasattr(t_obj, "fast_info") else {}
            full_info: Dict[str, Any] = {}
            try:
                full_info = t_obj.info or {}
            except Exception:
                full_info = {}

            current_px = full_info.get("currentPrice") or full_info.get("regularMarketPrice")
            if not current_px and hasattr(info, "last_price"):
                current_px = getattr(info, "last_price", None)

            target_px = full_info.get("targetMeanPrice")
            rec_mean = full_info.get("recommendationMean")
            rec_key = full_info.get("recommendationKey", "")
            fwd_pe = full_info.get("forwardPE")
            rev_growth = full_info.get("revenueGrowth")

            upside_pct = None
            if current_px and target_px and float(current_px) > 0:
                upside_pct = ((float(target_px) - float(current_px)) / float(current_px)) * 100.0

            expectations[ticker] = {
                "target_mean_price": float(target_px) if target_px else None,
                "analyst_upside_pct": round(float(upside_pct), 2) if upside_pct is not None else None,
                "recommendation_mean": float(rec_mean) if rec_mean else None,
                "recommendation_key": str(rec_key) if rec_key else "",
                "forward_pe": round(float(fwd_pe), 2) if fwd_pe else None,
                "revenue_growth_pct": round(float(rev_growth) * 100.0, 2) if rev_growth is not None else None,
            }
        except Exception as e:
            logger.debug(f"No se pudieron obtener expectativas externas para {ticker}: {e}")
            continue

    return expectations


def _percentile_rank_0_100(series: pd.Series) -> pd.Series:
    """Convierte una serie numérica en puntuación percentil suave entre 15 y 95."""
    if series.empty or series.nunique() <= 1:
        return pd.Series(50.0, index=series.index)
    ranks = series.rank(pct=True, method="average").fillna(0.5)
    return 15.0 + ranks * 80.0


def generate_next_week_recommendations(
    latest_snapshot_df: pd.DataFrame,
    bundle: Optional[MLTradingModelBundle],
    historical_positions_df: Optional[pd.DataFrame] = None,
    ref_date: Optional[datetime.date] = None,
    budget_usd: float = 10000.0,
    eur_per_usd: float = 0.92,
    top_n_portfolio: int = 5,
    fetch_external_expectations: bool = False,
    external_expectations: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Genera el ranking completo de acciones populares y ETFs (EE. UU. $ + Europa €) para la
    siguiente semana, seleccionando explícitamente las **5 mejores acciones (`STOCK`) para comprar**
    con valoración tanto en Euros (€) como en Dólares ($).
    """
    if latest_snapshot_df is None or latest_snapshot_df.empty:
        return []

    eur_rate = float(eur_per_usd) if eur_per_usd and eur_per_usd > 0 else 0.92
    budget_eur = round(budget_usd * eur_rate, 2)

    snap = latest_snapshot_df.copy().reset_index(drop=True)
    target_week_code, target_monday, target_friday = next_trading_week_from_date(ref_date)

    # 1. Inferencia de modelos ML supervisados (Expectativas Cuantitativas Futuras)
    feat_cols = NUMERIC_WEEKLY_FEATURES + CATEGORICAL_WEEKLY_FEATURES
    for col in feat_cols:
        if col not in snap.columns:
            snap[col] = 0.0 if col in NUMERIC_WEEKLY_FEATURES else "General"

    if bundle is not None and bundle.weekly_return_model is not None:
        pred_ret_5d = bundle.weekly_return_model.predict(snap[feat_cols]).astype(float)
        res_std = float(bundle.residual_std_5d_pct or 2.5)
    else:
        pred_ret_5d = (
            0.35 * snap["rolling_8w_mean_ret"].fillna(0.2)
            + 0.25 * snap["rel_strength_spy_20d"].fillna(0.0) / 4.0
            + 0.40 * ((55.0 - snap["rsi_14"].fillna(50.0)) * 0.03)
        ).to_numpy(dtype=float)
        res_std = 2.5

    if bundle is not None and bundle.weekly_win_model is not None:
        pred_win_prob = _safe_prob(bundle.weekly_win_model, snap[feat_cols]).astype(float)
    else:
        pred_win_prob = np.clip(0.50 + pred_ret_5d * 0.08, 0.20, 0.85)

    snap["pred_ret_5d"] = pred_ret_5d
    snap["pred_win_prob"] = pred_win_prob

    # 2. Memoria aprendida de pruebas semanales pasadas (por ticker y por sector transatlántico)
    ticker_trial_stats: Dict[str, Dict[str, float]] = {}
    sector_trial_stats: Dict[str, float] = {}
    if historical_positions_df is not None and not historical_positions_df.empty:
        closed_h = historical_positions_df[historical_positions_df["exit_price"].notna()].copy()
        if not closed_h.empty:
            for tkr, g in closed_h.groupby("ticker"):
                ticker_trial_stats[str(tkr).upper()] = {
                    "trades": float(len(g)),
                    "win_rate": float((g["realized_return_pct"] > 0).mean()),
                    "avg_ret": float(g["realized_return_pct"].mean()),
                    "exit_acc": float(g["was_exit_accurate"].fillna(0).mean()),
                    "exit_eff": float(g["exit_efficiency_pct"].fillna(50.0).mean()),
                }
            for sec, g in closed_h.groupby("sector"):
                if sec:
                    sector_trial_stats[str(sec)] = float(g["realized_return_pct"].mean())

    # 3. Expectativas externas de mercado (consenso analistas EE. UU. y Europa)
    ext_map = external_expectations or {}
    if fetch_external_expectations and not ext_map:
        ext_map = fetch_forward_market_expectations(snap["ticker"].tolist(), offline=False)

    # 4. Puntuación Eventos Pasados (45%) + Expectativas Futuras (55%)
    past_raw: List[float] = []
    future_raw: List[float] = []
    trial_win_rates: List[float] = []
    meta_list = [get_asset_metadata(str(r["ticker"])) for _, r in snap.iterrows()]

    for row_i, (_, row) in enumerate(snap.iterrows()):
        meta = meta_list[row_i]
        tkr = meta.ticker
        sec = meta.sector
        r8_win = float(row.get("rolling_8w_win_rate", 0.5) or 0.5)
        r8_ret = float(row.get("rolling_8w_mean_ret", 0.0) or 0.0)
        rs_20 = float(row.get("rel_strength_spy_20d", 0.0) or 0.0)
        dist_sma20 = float(row.get("dist_sma_20_pct", 0.0) or 0.0)
        rsi14 = float(row.get("rsi_14", 50.0) or 50.0)
        vol20 = max(0.08, float(row.get("volatility_20d", 0.22) or 0.22))

        t_stat = ticker_trial_stats.get(tkr)
        sec_bonus = sector_trial_stats.get(sec, 0.0)
        if t_stat and t_stat["trades"] >= 1:
            emp_win = 0.6 * t_stat["win_rate"] + 0.4 * r8_win
            trial_bonus = t_stat["avg_ret"] * 0.6 + (t_stat["exit_acc"] - 0.5) * 1.5
        else:
            # Los activos europeos heredan aprendizaje sectorial transatlántico de las pruebas + su propio historial
            emp_win = r8_win
            trial_bonus = sec_bonus * 0.35

        trial_win_rates.append(round(emp_win * 100.0, 1))

        rsi_health = -abs(rsi14 - 54.0) * 0.04 if rsi14 > 72 else (0.35 if 40 <= rsi14 <= 64 else 0.0)
        p_signal = (
            (emp_win - 0.5) * 4.5
            + (r8_ret / (vol20 * 10.0))
            + rs_20 * 0.08
            + np.clip(dist_sma20, -6.0, 6.0) * 0.06
            + trial_bonus
            + rsi_health
        )
        past_raw.append(float(p_signal))

        p_ret = float(row["pred_ret_5d"])
        p_win = float(row["pred_win_prob"])
        macd_h = float(row.get("macd_hist_pct", 0.0) or 0.0)
        ext = ext_map.get(tkr, {})
        analyst_up = ext.get("analyst_upside_pct")
        rec_mean = ext.get("recommendation_mean")

        analyst_boost = 0.0
        if analyst_up is not None:
            analyst_boost += float(np.clip(analyst_up, -15.0, 30.0)) * 0.035
        if rec_mean is not None:
            analyst_boost += (2.6 - float(rec_mean)) * 0.45

        risk_adj_pred = p_ret / max(0.8, vol20 * 4.0)
        f_signal = risk_adj_pred * 1.8 + (p_win - 0.5) * 6.0 + macd_h * 0.35 + analyst_boost
        future_raw.append(float(f_signal))

    snap["meta_obj"] = meta_list
    snap["market_str"] = [m.market for m in meta_list]
    snap["asset_type_str"] = [m.asset_type for m in meta_list]
    snap["sector_str"] = [m.sector for m in meta_list]
    snap["past_events_score"] = _percentile_rank_0_100(pd.Series(past_raw, index=snap.index))
    snap["future_expectations_score"] = _percentile_rank_0_100(pd.Series(future_raw, index=snap.index))
    snap["historical_trial_win_rate"] = trial_win_rates
    snap["composite_ml_score"] = (
        0.45 * snap["past_events_score"] + 0.55 * snap["future_expectations_score"]
    ).round(2)

    snap = snap.sort_values("composite_ml_score", ascending=False).reset_index(drop=True)

    # 5. Selección de las 5 MEJORES ACCIONES (STOCK) para comprar con diversificación US + Europa (€)
    target_k = min(top_n_portfolio, 5)
    stock_candidates = snap[snap["asset_type_str"] == "STOCK"].copy()
    if stock_candidates.empty:
        stock_candidates = snap.copy()

    has_europe_stocks = (stock_candidates["market_str"] == "EUROPE").any()
    has_us_stocks = (stock_candidates["market_str"] == "US").any()

    selected_indices: List[int] = []
    sector_counts: Dict[str, int] = {}

    # Si existen acciones europeas (€) y de EE. UU. ($), garantizar representación europea (al menos 1-2 líderes en €)
    if has_europe_stocks and has_us_stocks and target_k >= 3:
        eu_stocks = stock_candidates[stock_candidates["market_str"] == "EUROPE"]
        # Incluir las 2 mejores acciones europeas de sectores distintos si tienen buen score (>= mediana), o al menos la #1 europea
        eu_target = 2 if (len(eu_stocks) >= 2 and float(eu_stocks.iloc[1]["composite_ml_score"]) >= 55.0 and target_k >= 5) else 1
        for idx, r_eu in eu_stocks.iterrows():
            if len(selected_indices) >= eu_target:
                break
            sec = str(r_eu["sector_str"])
            if sector_counts.get(sec, 0) >= 1:
                continue
            selected_indices.append(int(idx))
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

    # Completar hasta 5 acciones con los mejores scores globales respetando diversificación sectorial (máx 2/sector)
    for idx, row in stock_candidates.iterrows():
        if len(selected_indices) >= target_k:
            break
        if int(idx) in selected_indices:
            continue
        sec = str(row["sector_str"])
        if sector_counts.get(sec, 0) >= 2 and len(stock_candidates) > target_k * 2:
            continue
        selected_indices.append(int(idx))
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    # Si aún faltara algún hueco por restricción sectorial, rellenar por ranking puro
    if len(selected_indices) < min(target_k, len(stock_candidates)):
        for idx, _ in stock_candidates.iterrows():
            if len(selected_indices) >= target_k:
                break
            if int(idx) not in selected_indices:
                selected_indices.append(int(idx))

    # Ordenar los 5 elegidos por su composite_ml_score descendente
    selected_indices = sorted(selected_indices, key=lambda i: float(snap.loc[i, "composite_ml_score"]), reverse=True)

    weights_map: Dict[int, float] = {}
    if selected_indices:
        sel_scores = np.array([max(10.0, float(snap.loc[i, "composite_ml_score"]) - 35.0) for i in selected_indices])
        norm_w = sel_scores / sel_scores.sum()
        for i, w in zip(selected_indices, norm_w):
            weights_map[i] = float(w)

    recommendations: List[Dict[str, Any]] = []
    for rank_idx, row in snap.iterrows():
        rank_num = int(rank_idx) + 1
        meta = row["meta_obj"]
        tkr = meta.ticker
        close_px = round(float(row["close"]), 2)
        close_eur = close_px if meta.currency == "EUR" else round(close_px * eur_rate, 2)
        curr_sym = "€" if meta.currency == "EUR" else "$"

        p_ret = round(float(row["pred_ret_5d"]), 2)
        p_win = round(float(row["pred_win_prob"]), 4)
        vol_scale = max(0.65, min(1.85, float(row.get("vol_ratio_5_20", 1.0) or 1.0)))
        half_width = round(1.645 * res_std * vol_scale, 2)
        ci_low = round(p_ret - half_width, 2)
        ci_high = round(p_ret + half_width, 2)

        atr_pct = max(0.6, float(row.get("atr_14_pct", 1.5) or 1.5))
        tp_pct = round(max(1.5, max(p_ret * 1.25, 1.65 * atr_pct)), 2)
        sl_pct = round(-max(1.8, min(4.8, 1.75 * atr_pct)), 2)

        is_top5 = int(rank_idx) in weights_map
        w_frac = weights_map.get(int(rank_idx), 0.0)
        w_pct = round(w_frac * 100.0, 2)
        alloc_usd = round(budget_usd * w_frac, 2)
        alloc_eur = round(budget_eur * w_frac, 2)

        comp_score = float(row["composite_ml_score"])
        if is_top5 and comp_score >= 70.0:
            action = "COMPRA FUERTE"
        elif is_top5 or comp_score >= 62.0:
            action = "COMPRA MODERADA"
        elif comp_score >= 42.0:
            action = "VIGILAR / NEUTRAL"
        else:
            action = "EVITAR"

        r8_win_pct = float(row.get("rolling_8w_win_rate", 0.5) or 0.5) * 100.0
        r8_mean = float(row.get("rolling_8w_mean_ret", 0.0) or 0.0)
        rs20 = float(row.get("rel_strength_spy_20d", 0.0) or 0.0)
        rsi14 = float(row.get("rsi_14", 50.0) or 50.0)
        t_stat = ticker_trial_stats.get(tkr)
        bench_name = "STOXX Europe 600 (€)" if meta.market == "EUROPE" else "S&P 500 ($)"

        past_parts = [
            f"Semanas alcistas (últ. 8): {r8_win_pct:.0f}% (media {r8_mean:+.2f}%/sem)",
            f"fuerza relativa 20d vs {bench_name}: {rs20:+.2f}% (RSI14={rsi14:.1f})",
        ]
        if t_stat and t_stat["trades"] >= 1:
            past_parts.append(
                f"en {int(t_stat['trades'])} prueba(s) previa(s) logró retorno medio {t_stat['avg_ret']:+.2f}% "
                f"y {t_stat['exit_acc']*100:.0f}% de ventas acertadas"
            )
        elif meta.market == "EUROPE":
            sec_r = sector_trial_stats.get(meta.sector)
            if sec_r is not None:
                past_parts.append(f"aprendizaje sectorial '{meta.sector}' en pruebas ML: {sec_r:+.2f}% medio")
        past_summary = "; ".join(past_parts) + "."

        ext = ext_map.get(tkr, {})
        venue_note = (
            f"cotiza en {meta.country} en euros ({close_eur:.2f} €, broker europeo — fuera de Alpaca)"
            if not meta.alpaca_tradable
            else f"operable en Alpaca Paper ({curr_sym}{close_px:.2f} ≈ {close_eur:.2f} €)"
        )
        fut_parts = [
            f"Ensamble ML estima {p_ret:+.2f}% en 5 días (Prob. ganancia {p_win*100:.0f}%, banda [{ci_low:+.1f}%, {ci_high:+.1f}%])",
            f"objetivo venta +{tp_pct:.1f}% / stop {sl_pct:.1f}% ({venue_note})",
        ]
        if ext.get("analyst_upside_pct") is not None:
            rec_lbl = ext.get("recommendation_key", "").upper().replace("_", " ")
            tag = f" ({rec_lbl})" if rec_lbl else ""
            fut_parts.append(f"consenso analistas proyecta {ext['analyst_upside_pct']:+.1f}% a precio objetivo{tag}")
        future_summary = "; ".join(fut_parts) + "."

        recommendations.append(
            {
                "target_week_code": target_week_code,
                "target_monday": target_monday,
                "target_friday": target_friday,
                "rank_order": rank_num,
                "ticker": tkr,
                "asset_name": meta.name,
                "asset_type": meta.asset_type,
                "sector": meta.sector,
                "market": meta.market,
                "currency": meta.currency,
                "country": meta.country,
                "alpaca_tradable": 1 if meta.alpaca_tradable else 0,
                "last_close_price": close_px,
                "last_close_eur": close_eur,
                "composite_ml_score": comp_score,
                "predicted_return_5d_pct": p_ret,
                "predicted_win_prob": p_win,
                "ci_low_5d_pct": ci_low,
                "ci_high_5d_pct": ci_high,
                "historical_trial_win_rate": float(row["historical_trial_win_rate"]),
                "past_events_score": round(float(row["past_events_score"]), 2),
                "future_expectations_score": round(float(row["future_expectations_score"]), 2),
                "is_top5_stock_buy": 1 if is_top5 else 0,
                "suggested_weight_pct": w_pct,
                "suggested_allocation_usd": alloc_usd,
                "suggested_allocation_eur": alloc_eur,
                "suggested_take_profit_pct": tp_pct,
                "suggested_stop_loss_pct": sl_pct,
                "past_learning_summary": past_summary,
                "future_expectation_summary": future_summary,
                "recommendation_action": action,
                "features_json": json.dumps(
                    {
                        "rsi_14": round(rsi14, 2),
                        "atr_14_pct": round(atr_pct, 2),
                        "rel_strength_20d": round(rs20, 2),
                        "eur_per_usd": round(eur_rate, 4),
                        "analyst_upside_pct": ext.get("analyst_upside_pct"),
                        "forward_pe": ext.get("forward_pe"),
                    },
                    ensure_ascii=False,
                ),
            }
        )

    top_recs = [r for r in recommendations if r["is_top5_stock_buy"] == 1]
    if top_recs:
        diff_usd = round(budget_usd - sum(r["suggested_allocation_usd"] for r in top_recs), 2)
        diff_eur = round(budget_eur - sum(r["suggested_allocation_eur"] for r in top_recs), 2)
        top_recs[0]["suggested_allocation_usd"] = round(top_recs[0]["suggested_allocation_usd"] + diff_usd, 2)
        top_recs[0]["suggested_allocation_eur"] = round(top_recs[0]["suggested_allocation_eur"] + diff_eur, 2)

    return recommendations
