"""
src/market/fx.py - Motor de tipos de cambio históricos y forward-fill (LOCF).

Descarga y procesa series de tipos de cambio diarios hacia EUR (ej. USDEUR=X, GBPEUR=X):
- Paridad EUR/EUR constante a 1.0 sin peticiones remotas.
- Algoritmo de Last Observation Carried Forward (LOCF) para fines de semana y festivos.
- Lookback buffer de 10 días para garantizar continuidad en feriados iniciales.
- Manejo defensivo de reintentos y capturas de error en la jerarquía MarketDataError.
"""

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
import yfinance as yf

from src.market.exceptions import MarketDataError, NetworkError, RateLimitError

logger = logging.getLogger(__name__)


def normalize_fx_pair(pair: str) -> str:
    """Normaliza el identificador de un par de divisas (ej. 'USDEUR' -> 'USDEUR=X')."""
    p = pair.strip().upper().replace("/", "").replace("_", "")
    if not p.endswith("=X") and len(p) == 6:
        p = f"{p}=X"
    return p


def get_daily_fx(
    pair: str,
    start_date: str,
    end_date: str,
    forward_fill: bool = True,
    max_retries: int = 3,
) -> List[Dict[str, Any]]:
    """
    Obtiene tipos de cambio diarios con soporte de relleno hacia adelante (LOCF).
    
    Args:
        pair: Identificador del par de divisas (ej. 'USDEUR=X', 'EURUSD=X', 'GBPEUR=X').
        start_date: Fecha inicial ISO 'YYYY-MM-DD'.
        end_date: Fecha final ISO 'YYYY-MM-DD'.
        forward_fill: Si es True, rellena festivos y fines de semana con el último valor conocido.
        max_retries: Número de reintentos ante caídas transitorias.
        
    Returns:
        Lista de diccionarios con el esquema canónico de tipos de cambio.
    """
    clean_pair = normalize_fx_pair(pair)
    if start_date > end_date:
        return []

    # Caso especial: paridad EUR a EUR (cero llamadas de red)
    if clean_pair in ("EUREUR=X", "EUREUR", "EUR=X") or clean_pair.startswith("EUR") and clean_pair.startswith("EUREUR"):
        target_dates = pd.date_range(start=start_date, end=end_date, freq="D").strftime("%Y-%m-%d")
        return [
            {
                "currency_pair": "EUREUR=X",
                "pair": "EUREUR=X",
                "date": d,
                "rate": 1.0,
                "from_currency": "EUR",
                "to_currency": "EUR",
                "source": "STATIC",
                "is_interpolated": False,
            }
            for d in target_dates
        ]

    # Determinación de divisas origen y destino
    raw_code = clean_pair.replace("=X", "")
    from_curr = raw_code[:3] if len(raw_code) >= 6 else "USD"
    to_curr = raw_code[3:6] if len(raw_code) >= 6 else "EUR"

    # Margen de seguridad (lookback buffer de 10 días para feriados previos)
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    except ValueError as ve:
        raise MarketDataError(f"Formato de fecha inválido en FX: {ve}") from ve

    fetch_start = (start_dt - timedelta(days=10)).strftime("%Y-%m-%d")
    fetch_end = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")

    df = pd.DataFrame()
    attempts = 0
    while attempts <= max_retries:
        try:
            ticker_obj = yf.Ticker(clean_pair)
            df = ticker_obj.history(start=fetch_start, end=fetch_end, auto_adjust=False)
            break
        except Exception as e:
            err_msg = str(e).lower()
            if "429" in err_msg or "rate limit" in err_msg:
                attempts += 1
                if attempts > max_retries:
                    raise RateLimitError(f"Rate limit en Yahoo Finance para par FX {clean_pair}") from e
                continue
            if any(kw in err_msg for kw in ["connection", "timeout", "timed out", "getaddrinfo"]):
                raise NetworkError(f"Error de conexión en consulta FX {clean_pair}: {e}") from e
            raise MarketDataError(f"Error al descargar FX {clean_pair}: {e}") from e

    if df is None or df.empty:
        # Intento de par inverso si se consultó EURUSD en vez de USDEUR
        if clean_pair == "USDEUR=X":
            inverted_pair = "EURUSD=X"
            try:
                inv_ticker = yf.Ticker(inverted_pair)
                df_inv = inv_ticker.history(start=fetch_start, end=fetch_end, auto_adjust=False)
                if df_inv is not None and not df_inv.empty:
                    df = df_inv.copy()
                    df["Close"] = 1.0 / df["Close"]
            except Exception:
                pass

    if df is None or df.empty:
        logger.warning(f"No se obtuvieron datos FX para {clean_pair} entre {start_date} y {end_date}.")
        return []

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    raw_series = df["Close"].copy()
    raw_series.index = pd.to_datetime(raw_series.index).strftime("%Y-%m-%d")
    raw_series = raw_series[~raw_series.index.duplicated(keep="last")]
    original_dates = set(raw_series.index)

    if forward_fill:
        full_range = pd.date_range(start=fetch_start, end=end_date, freq="D").strftime("%Y-%m-%d")
        filled_series = raw_series.reindex(full_range).ffill().bfill()
        target_dates = pd.date_range(start=start_date, end=end_date, freq="D").strftime("%Y-%m-%d")
        final_series = filled_series.reindex(target_dates).ffill().bfill()
    else:
        target_dates = [d for d in raw_series.index if start_date <= d <= end_date]
        final_series = raw_series.loc[target_dates]

    records = []
    for d_str, rate_val in final_series.items():
        if pd.isna(rate_val):
            continue
        val = round(float(rate_val), 6)
        is_interp = d_str not in original_dates
        records.append({
            "currency_pair": clean_pair,
            "pair": clean_pair,
            "date": str(d_str),
            "rate": val,
            "from_currency": from_curr,
            "to_currency": to_curr,
            "source": "YFINANCE",
            "is_interpolated": is_interp,
        })

    return records


def get_rate_to_eur(
    from_currency: str,
    start_date: str,
    end_date: str,
) -> List[Dict[str, Any]]:
    """
    Obtiene las tasas multiplicadoras directas hacia EUR para cualquier divisa.
    
    Para EUR retorna paridad 1.0 sin llamadas remotas.
    Para USD, GBP, CHF, etc., descarga o forward-fillea el par correspondiente hacia EUR.
    """
    curr = from_currency.strip().upper()
    if curr == "EUR":
        target_dates = pd.date_range(start=start_date, end=end_date, freq="D").strftime("%Y-%m-%d")
        return [
            {
                "currency_pair": "EUREUR=X",
                "pair": "EUREUR=X",
                "date": d,
                "rate": 1.0,
                "from_currency": "EUR",
                "to_currency": "EUR",
                "source": "STATIC",
                "is_interpolated": False,
            }
            for d in target_dates
        ]

    pair = f"{curr}EUR=X"
    return get_daily_fx(pair=pair, start_date=start_date, end_date=end_date, forward_fill=True)


class FXEngine:
    """Motor encapsulado para consulta y gestión de tipos de cambio con forward-fill."""

    def __init__(self, forward_fill: bool = True) -> None:
        self.forward_fill = forward_fill

    def get_daily_fx(self, pair: str, start_date: str, end_date: str) -> List[Dict[str, Any]]:
        return get_daily_fx(pair, start_date, end_date, forward_fill=self.forward_fill)

    def get_rate_to_eur(self, from_currency: str, start_date: str, end_date: str) -> List[Dict[str, Any]]:
        return get_rate_to_eur(from_currency, start_date, end_date)
