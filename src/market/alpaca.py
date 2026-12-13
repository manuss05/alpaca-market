"""
src/market/alpaca.py - Cliente desacoplado para Alpaca Market Data v2.

Implementa la consulta de barras diarias para el mercado estadounidense con:
- Cero efectos colaterales al importar (seguro en entornos sin .env ni credenciales).
- Forzado mandatorio de feed IEX (DataFeed.IEX) para compatibilidad con cuentas paper gratuitas.
- Corrección de fecha final inclusiva para capturar la vela del último día.
- Manejo defensivo de rate limits con retroceso exponencial.
- Captura y traducción de excepciones a la jerarquía MarketDataError.
"""

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.market.exceptions import (
    AuthenticationError,
    MarketDataError,
    NetworkError,
    RateLimitError,
    SymbolNotFoundError,
)

logger = logging.getLogger(__name__)


class AlpacaMarketClient:
    """Cliente desacoplado para obtener cotizaciones de EE. UU. desde Alpaca Market Data v2."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        paper: bool = True,
        max_retries: int = 3,
        base_backoff: float = 1.0,
    ) -> None:
        """
        Inicializa la configuración del cliente.
        
        Nota: No realiza ninguna llamada a red ni carga forzada de variables al instanciarse.
        La conexión real con Alpaca se difiere (lazy) hasta el primer uso de get_daily_bars.
        """
        self._api_key = api_key
        self._secret_key = secret_key
        self._paper = paper
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self._client: Optional[Any] = None

    def _get_client(self) -> Any:
        """Instancia de forma perezosa el cliente SDK de Alpaca resolviendo credenciales."""
        if self._client is not None:
            return self._client

        api_key = self._api_key
        secret_key = self._secret_key

        if not api_key or not secret_key:
            try:
                from dotenv import find_dotenv, load_dotenv
                load_dotenv(find_dotenv())
            except Exception as e:
                logger.debug(f"dotenv no pudo cargarse: {e}")

            api_key = api_key or os.getenv("APCA_API_KEY_ID") or os.getenv("API_KEY")
            secret_key = secret_key or os.getenv("APCA_API_SECRET_KEY") or os.getenv("SECRET_KEY")

        if not api_key or not secret_key:
            raise AuthenticationError(
                "Credenciales de Alpaca no configuradas. Proporciona api_key y secret_key "
                "o define API_KEY y SECRET_KEY en el entorno o archivo .env."
            )

        try:
            from alpaca.data.historical import StockHistoricalDataClient
            self._client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
            return self._client
        except Exception as e:
            raise MarketDataError(f"Error al instanciar StockHistoricalDataClient de Alpaca: {e}") from e

    def get_daily_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
    ) -> List[Dict[str, Any]]:
        """
        Obtiene barras históricas diarias normalizadas para un símbolo estadounidense.
        
        Args:
            symbol: Ticker del activo (ej. 'AAPL', 'NVDA').
            start_date: Fecha de inicio en formato ISO 'YYYY-MM-DD'.
            end_date: Fecha de fin en formato ISO 'YYYY-MM-DD'.
            
        Returns:
            Lista de diccionarios normalizados con claves:
            (ticker, symbol, date, open, high, low, close, adj_close, volume, source).
        """
        normalized_symbol = symbol.strip().upper()
        if start_date > end_date:
            return []

        try:
            start_dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            end_dt_inclusive = datetime.strptime(end_date, "%Y-%m-%d").replace(
                hour=23, minute=59, second=59, tzinfo=timezone.utc
            )
        except ValueError as ve:
            raise MarketDataError(f"Formato de fecha inválido (se requiere 'YYYY-MM-DD'): {ve}") from ve

        client = self._get_client()

        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        request_params = StockBarsRequest(
            symbol_or_symbols=normalized_symbol,
            timeframe=TimeFrame.Day,
            start=start_dt,
            end=end_dt_inclusive,
            feed=DataFeed.IEX,  # Forzado mandatorio para cuentas paper gratuitas
        )

        attempts = 0
        while attempts <= self.max_retries:
            try:
                bars_response = client.get_stock_bars(request_params)
                break
            except Exception as e:
                err_msg = str(e).lower()
                status_code = getattr(e, "status_code", None)

                # Detección de límite de peticiones (429)
                if status_code == 429 or "429" in err_msg or "too many requests" in err_msg or "rate limit" in err_msg:
                    attempts += 1
                    if attempts > self.max_retries:
                        raise RateLimitError(
                            f"Límite de peticiones de Alpaca excedido (429) para {normalized_symbol} tras {self.max_retries} reintentos."
                        ) from e
                    wait_time = self.base_backoff * (2 ** (attempts - 1))
                    logger.warning(f"Rate limit en Alpaca para {normalized_symbol}. Reintentando en {wait_time}s...")
                    time.sleep(wait_time)
                    continue

                # Detección de símbolo no encontrado
                if status_code == 400 or "invalid symbol" in err_msg or "not found" in err_msg:
                    logger.warning(f"Símbolo no encontrado en Alpaca: {normalized_symbol}")
                    raise SymbolNotFoundError(f"El símbolo '{normalized_symbol}' no existe en Alpaca: {e}") from e

                # Detección de errores de red y conexión
                if any(
                    err_sub in err_msg
                    for err_sub in ["connection", "timeout", "timed out", "getaddrinfo", "dns", "failed to establish"]
                ):
                    raise NetworkError(f"Fallo de conexión o red con Alpaca ({normalized_symbol}): {e}") from e

                # Otros errores de API o SDK
                raise MarketDataError(f"Error de Alpaca al consultar {normalized_symbol}: {e}") from e

        # Extracción y normalización de velas
        bars = []
        raw_bars = []
        if hasattr(bars_response, "data") and isinstance(bars_response.data, dict):
            raw_bars = bars_response.data.get(normalized_symbol, [])
        elif hasattr(bars_response, "__getitem__"):
            try:
                raw_bars = bars_response[normalized_symbol]
            except Exception:
                raw_bars = []

        for b in raw_bars:
            b_ts = getattr(b, "timestamp", None)
            if b_ts is None:
                continue
            if isinstance(b_ts, datetime):
                b_date = b_ts.strftime("%Y-%m-%d")
            else:
                b_date = str(b_ts)[:10]

            open_val = round(float(getattr(b, "open", 0.0)), 4)
            high_val = round(float(getattr(b, "high", 0.0)), 4)
            low_val = round(float(getattr(b, "low", 0.0)), 4)
            close_val = round(float(getattr(b, "close", 0.0)), 4)
            volume_val = float(getattr(b, "volume", 0.0))

            bars.append({
                "ticker": normalized_symbol,
                "symbol": normalized_symbol,
                "date": b_date,
                "open": open_val,
                "high": high_val,
                "low": low_val,
                "close": close_val,
                "adj_close": close_val,
                "volume": volume_val,
                "source": "ALPACA",
            })

        return bars


# Alias para máxima flexibilidad de importación según especificaciones
AlpacaClient = AlpacaMarketClient
