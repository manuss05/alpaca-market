"""
src/market/yfinance.py - Cliente desacoplado para Yahoo Finance (renta variable europea).

Implementa la consulta de barras diarias para plazas bursátiles europeas (.MC, .DE, .AS, etc.) con:
- Corrección de fecha final para compensar el límite exclusivo de yfinance.
- Normalización estricta de tickers y fechas a formato ISO YYYY-MM-DD.
- Mitigación de rate limits con retardo configurable y retroceso exponencial.
- Captura robusta de errores de red y traducción a la jerarquía MarketDataError.
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
import yfinance as yf

from src.market.exceptions import (
    MarketDataError,
    NetworkError,
    RateLimitError,
    SymbolNotFoundError,
)

logger = logging.getLogger(__name__)


class YFinanceMarketClient:
    """Cliente para obtener cotizaciones de valores europeos mediante Yahoo Finance."""

    def __init__(
        self,
        request_delay: float = 0.0,
        max_retries: int = 3,
        base_backoff: float = 1.0,
    ) -> None:
        """
        Inicializa el cliente de Yahoo Finance.
        
        Args:
            request_delay: Pausa de cortesía en segundos entre peticiones (0.0 por defecto para tests rápidos).
            max_retries: Número máximo de reintentos ante errores transitorios.
            base_backoff: Tiempo base en segundos para retroceso exponencial.
        """
        self.request_delay = request_delay
        self.max_retries = max_retries
        self.base_backoff = base_backoff

    def get_daily_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
    ) -> List[Dict[str, Any]]:
        """
        Descarga barras históricas diarias normalizadas para un símbolo europeo.
        
        Args:
            symbol: Ticker del activo con sufijo bursátil (ej. 'SAN.MC', 'ASML.AS', 'SAP.DE').
            start_date: Fecha de inicio en formato ISO 'YYYY-MM-DD'.
            end_date: Fecha de fin en formato ISO 'YYYY-MM-DD'.
            
        Returns:
            Lista de diccionarios con el esquema canónico de precios diarios.
        """
        normalized_symbol = symbol.strip().upper()
        if start_date > end_date:
            return []

        try:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            # yfinance interpreta end como exclusivo (< end), por lo que sumamos 1 día
            end_yf = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")
        except ValueError as ve:
            raise MarketDataError(f"Formato de fecha inválido (se requiere 'YYYY-MM-DD'): {ve}") from ve

        if self.request_delay > 0:
            time.sleep(self.request_delay)

        attempts = 0
        df = pd.DataFrame()

        while attempts <= self.max_retries:
            try:
                ticker_obj = yf.Ticker(normalized_symbol)
                df = ticker_obj.history(start=start_date, end=end_yf, auto_adjust=False)
                break
            except Exception as e:
                err_msg = str(e).lower()

                # Detección de rate limits (HTTP 429 o YFRateLimitError)
                if "429" in err_msg or "rate limit" in err_msg or "too many requests" in err_msg:
                    attempts += 1
                    if attempts > self.max_retries:
                        raise RateLimitError(
                            f"Límite de peticiones de Yahoo Finance excedido para {normalized_symbol} tras {self.max_retries} reintentos."
                        ) from e
                    wait_time = self.base_backoff * (2 ** (attempts - 1))
                    logger.warning(f"Rate limit en Yahoo Finance para {normalized_symbol}. Reintentando en {wait_time}s...")
                    time.sleep(wait_time)
                    continue

                # Detección de errores de red / conexión
                if any(
                    kw in err_msg
                    for kw in ["connection", "timeout", "timed out", "getaddrinfo", "dns", "failed to establish"]
                ):
                    raise NetworkError(f"Fallo de conexión o red con Yahoo Finance ({normalized_symbol}): {e}") from e

                raise MarketDataError(f"Error inesperado en Yahoo Finance para {normalized_symbol}: {e}") from e

        if df is None or df.empty:
            logger.warning(f"Yahoo Finance no devolvió datos para el símbolo '{normalized_symbol}' entre {start_date} y {end_date}.")
            return []

        # Asegurar filtrado inclusivo exacto por si yfinance devolvió días fuera de rango
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        date_strings = df.index.strftime("%Y-%m-%d")
        mask = (date_strings >= start_date) & (date_strings <= end_date)
        df_filtered = df[mask]

        bars = []
        for dt_idx, row in df_filtered.iterrows():
            d_str = dt_idx.strftime("%Y-%m-%d") if hasattr(dt_idx, "strftime") else str(dt_idx)[:10]

            open_val = round(float(row.get("Open", 0.0)), 4)
            high_val = round(float(row.get("High", 0.0)), 4)
            low_val = round(float(row.get("Low", 0.0)), 4)
            close_val = round(float(row.get("Close", 0.0)), 4)
            adj_close_val = round(float(row.get("Adj Close", close_val)), 4)
            volume_val = float(row.get("Volume", 0.0))

            bars.append({
                "ticker": normalized_symbol,
                "symbol": normalized_symbol,
                "date": d_str,
                "open": open_val,
                "high": high_val,
                "low": low_val,
                "close": close_val,
                "adj_close": adj_close_val,
                "volume": volume_val,
                "source": "YFINANCE",
            })

        return bars


# Alias de conveniencia
YFinanceClient = YFinanceMarketClient
