"""
src/trading/alpaca_paper.py - Broker seguro de Alpaca Paper Trading (100% dinero simulado)
y descargador masivo de barras históricas IEX para el universo de acciones populares y ETFs.

Salvaguardas críticas de seguridad:
- Fuerza `paper=True` de manera incondicional en `TradingClient` (jamás opera dinero real).
- Rechaza explícitamente endpoints de producción real (`api.alpaca.markets` sin `paper-api`).
- Nunca imprime ni expone claves API en logs o excepciones.
- Tolerante a entornos sin `.env` o sin conexión para permitir ejecución 100% offline en tests.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class AlpacaPaperBroker:
    """Cliente unificado para cuenta simulada (Paper Trading) y datos masivos IEX en Alpaca."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        max_retries: int = 3,
    ) -> None:
        self._api_key = api_key
        self._secret_key = secret_key
        self.max_retries = max_retries
        self._trading_client: Optional[Any] = None
        self._data_client: Optional[Any] = None

    def _resolve_credentials(self) -> tuple[Optional[str], Optional[str], str]:
        ak = self._api_key
        sk = self._secret_key
        if not ak or not sk:
            try:
                from dotenv import find_dotenv, load_dotenv
                load_dotenv(find_dotenv())
            except Exception:
                pass
            ak = ak or os.getenv("APCA_API_KEY_ID") or os.getenv("API_KEY")
            sk = sk or os.getenv("APCA_API_SECRET_KEY") or os.getenv("SECRET_KEY")
        endpoint = os.getenv("ENDPOINT") or os.getenv("APCA_API_BASE_URL") or "https://paper-api.alpaca.markets"

        # Guardia estricta: prohibido apuntar a cuenta live real
        if "api.alpaca.markets" in endpoint and "paper-api.alpaca.markets" not in endpoint:
            raise PermissionError(
                "Bloqueo de seguridad: El endpoint configurado no es 'paper-api.alpaca.markets'. "
                "Este proyecto opera exclusivamente con dinero simulado (Paper Trading)."
            )
        return ak, sk, endpoint

    @property
    def is_configured(self) -> bool:
        """Indica si existen credenciales configuradas en memoria o en `.env`."""
        try:
            ak, sk, _ = self._resolve_credentials()
            return bool(ak and sk)
        except Exception:
            return False

    def _get_trading_client(self) -> Any:
        if self._trading_client is not None:
            return self._trading_client
        ak, sk, _ = self._resolve_credentials()
        if not ak or not sk:
            raise RuntimeError("Credenciales de Alpaca Paper no disponibles en el entorno (.env).")
        from alpaca.trading.client import TradingClient
        # Forzado incondicional paper=True
        self._trading_client = TradingClient(api_key=ak, secret_key=sk, paper=True)
        return self._trading_client

    def _get_data_client(self) -> Any:
        if self._data_client is not None:
            return self._data_client
        ak, sk, _ = self._resolve_credentials()
        if not ak or not sk:
            raise RuntimeError("Credenciales de Alpaca Market Data no disponibles en el entorno (.env).")
        from alpaca.data.historical import StockHistoricalDataClient
        self._data_client = StockHistoricalDataClient(api_key=ak, secret_key=sk)
        return self._data_client

    def get_account_summary(self) -> Dict[str, Any]:
        """Obtiene el resumen de saldo simulado, equity y estado de la cuenta Paper."""
        tc = self._get_trading_client()
        acct = tc.get_account()
        return {
            "account_number": str(getattr(acct, "account_number", "PAPER")),
            "status": str(getattr(acct, "status", "UNKNOWN")).replace("AccountStatus.", ""),
            "currency": str(getattr(acct, "currency", "USD")),
            "cash": float(getattr(acct, "cash", 0.0)),
            "equity": float(getattr(acct, "equity", 0.0)),
            "buying_power": float(getattr(acct, "buying_power", 0.0)),
            "portfolio_value": float(getattr(acct, "portfolio_value", getattr(acct, "equity", 0.0))),
            "is_paper": True,
        }

    def get_market_clock(self) -> Dict[str, Any]:
        """Consulta el reloj bursátil estadounidense en Alpaca (abierto/cerrado y próxima apertura)."""
        tc = self._get_trading_client()
        clk = tc.get_clock()
        return {
            "is_open": bool(getattr(clk, "is_open", False)),
            "timestamp": str(getattr(clk, "timestamp", "")),
            "next_open": str(getattr(clk, "next_open", "")),
            "next_close": str(getattr(clk, "next_close", "")),
        }

    def get_open_positions(self) -> List[Dict[str, Any]]:
        """Lista todas las posiciones abiertas actualmente en la cuenta Paper de Alpaca."""
        tc = self._get_trading_client()
        positions = tc.get_all_positions()
        out = []
        for p in positions:
            out.append(
                {
                    "symbol": str(getattr(p, "symbol", "")),
                    "qty": float(getattr(p, "qty", 0.0)),
                    "avg_entry_price": float(getattr(p, "avg_entry_price", 0.0)),
                    "current_price": float(getattr(p, "current_price", 0.0)),
                    "market_value": float(getattr(p, "market_value", 0.0)),
                    "unrealized_pl": float(getattr(p, "unrealized_pl", 0.0)),
                    "unrealized_plpc": float(getattr(p, "unrealized_plpc", 0.0)) * 100.0,
                }
            )
        return out

    def get_recent_orders(self, limit: int = 30) -> List[Dict[str, Any]]:
        """Obtiene las órdenes recientes (abiertas, ejecutadas y canceladas) de la cuenta Paper."""
        tc = self._get_trading_client()
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        req = GetOrdersRequest(status=QueryOrderStatus.ALL, limit=limit)
        orders = tc.get_orders(filter=req)
        out = []
        for o in orders:
            out.append(self._serialize_order(o))
        return out

    def get_order_by_id(self, order_id: str) -> Optional[Dict[str, Any]]:
        """Consulta el estado actualizado de una orden específica en Alpaca Paper."""
        try:
            tc = self._get_trading_client()
            o = tc.get_order_by_id(order_id)
            return self._serialize_order(o)
        except Exception as e:
            logger.debug(f"No se pudo consultar la orden {order_id}: {e}")
            return None

    def cancel_paper_order(self, order_id: str) -> bool:
        """Cancela una orden aún no ejecutada (ej. ACCEPTED en fin de semana) en Alpaca Paper."""
        try:
            tc = self._get_trading_client()
            tc.cancel_order_by_id(order_id)
            return True
        except Exception as e:
            logger.debug(f"No se pudo cancelar la orden {order_id}: {e}")
            return False

    def _serialize_order(self, o: Any) -> Dict[str, Any]:
        f_px = getattr(o, "filled_avg_price", None)
        f_qty = getattr(o, "filled_qty", None)
        qty_val = getattr(o, "qty", None)
        notional_val = getattr(o, "notional", None)
        return {
            "alpaca_order_id": str(getattr(o, "id", "")),
            "client_order_id": str(getattr(o, "client_order_id", "")),
            "ticker": str(getattr(o, "symbol", "")),
            "side": str(getattr(o, "side", "")).replace("OrderSide.", "").upper(),
            "qty": float(qty_val) if qty_val is not None else (float(f_qty) if f_qty is not None else 0.0),
            "notional_usd": float(notional_val) if notional_val is not None else None,
            "order_type": str(getattr(o, "type", "MARKET")).replace("OrderType.", "").upper(),
            "time_in_force": str(getattr(o, "time_in_force", "DAY")).replace("TimeInForce.", "").upper(),
            "status": str(getattr(o, "status", "UNKNOWN")).replace("OrderStatus.", "").upper(),
            "submitted_at": str(getattr(o, "submitted_at", "")) if getattr(o, "submitted_at", None) else None,
            "filled_at": str(getattr(o, "filled_at", "")) if getattr(o, "filled_at", None) else None,
            "filled_avg_price": float(f_px) if f_px is not None else None,
            "filled_qty": float(f_qty) if f_qty is not None else None,
        }

    def submit_paper_buy_order(
        self,
        symbol: str,
        qty: float,
        client_order_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Envía una orden de COMPRA a mercado en la cuenta Paper de Alpaca.
        Si el mercado está cerrado y `qty` tuviera decimales, redondea hacia abajo a acciones
        enteras (`>= 1`) con `TimeInForce.DAY` para que Alpaca la acepte en cola para la apertura.
        """
        tc = self._get_trading_client()
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        clk = self.get_market_clock()
        final_qty = float(qty)
        if not clk["is_open"] and final_qty != int(final_qty):
            final_qty = float(max(1, int(final_qty)))

        kwargs: Dict[str, Any] = {
            "symbol": symbol.strip().upper(),
            "qty": final_qty,
            "side": OrderSide.BUY,
            "time_in_force": TimeInForce.DAY,
        }
        if client_order_id:
            kwargs["client_order_id"] = client_order_id[:48]

        req = MarketOrderRequest(**kwargs)
        order = tc.submit_order(order_data=req)
        return self._serialize_order(order)

    def submit_paper_sell_order(
        self,
        symbol: str,
        qty: float,
        client_order_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Envía una orden de VENTA automática a mercado en la cuenta Paper de Alpaca."""
        tc = self._get_trading_client()
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        clk = self.get_market_clock()
        final_qty = float(qty)
        if not clk["is_open"] and final_qty != int(final_qty):
            final_qty = float(max(1, int(final_qty)))

        kwargs: Dict[str, Any] = {
            "symbol": symbol.strip().upper(),
            "qty": final_qty,
            "side": OrderSide.SELL,
            "time_in_force": TimeInForce.DAY,
        }
        if client_order_id:
            kwargs["client_order_id"] = client_order_id[:48]

        req = MarketOrderRequest(**kwargs)
        order = tc.submit_order(order_data=req)
        return self._serialize_order(order)

    def get_latest_prices_bulk(self, symbols: List[str]) -> Dict[str, float]:
        """Obtiene el último precio negociado (IEX) para una lista de símbolos."""
        if not symbols:
            return {}
        dc = self._get_data_client()
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockLatestTradeRequest

        clean_syms = sorted({s.strip().upper() for s in symbols if s})
        req = StockLatestTradeRequest(symbol_or_symbols=clean_syms, feed=DataFeed.IEX)
        trades = dc.get_stock_latest_trade(req)
        prices: Dict[str, float] = {}
        for sym, tr in trades.items():
            px = float(getattr(tr, "price", 0.0) or 0.0)
            if px > 0:
                prices[sym] = round(px, 4)
        return prices

    def fetch_bulk_historical_bars(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        chunk_size: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Descarga barras históricas diarias en lotes multivariantes desde Alpaca IEX,
        normalizadas al esquema canónico de `daily_prices`.
        """
        if not symbols or start_date > end_date:
            return []

        dc = self._get_data_client()
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        start_dt = datetime.strptime(start_date[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt = datetime.strptime(end_date[:10], "%Y-%m-%d").replace(
            hour=23, minute=59, second=59, tzinfo=timezone.utc
        )

        clean_syms = sorted({s.strip().upper() for s in symbols if s})
        all_bars: List[Dict[str, Any]] = []

        for i in range(0, len(clean_syms), chunk_size):
            batch = clean_syms[i : i + chunk_size]
            req = StockBarsRequest(
                symbol_or_symbols=batch,
                timeframe=TimeFrame.Day,
                start=start_dt,
                end=end_dt,
                feed=DataFeed.IEX,
            )
            for attempt in range(self.max_retries + 1):
                try:
                    resp = dc.get_stock_bars(req)
                    data_map = getattr(resp, "data", {}) or {}
                    for sym, sym_bars in data_map.items():
                        for b in sym_bars:
                            ts = getattr(b, "timestamp", None)
                            if ts is None:
                                continue
                            d_str = ts.strftime("%Y-%m-%d") if isinstance(ts, datetime) else str(ts)[:10]
                            c_val = round(float(getattr(b, "close", 0.0)), 4)
                            all_bars.append(
                                {
                                    "ticker": sym,
                                    "symbol": sym,
                                    "date": d_str,
                                    "open": round(float(getattr(b, "open", c_val)), 4),
                                    "high": round(float(getattr(b, "high", c_val)), 4),
                                    "low": round(float(getattr(b, "low", c_val)), 4),
                                    "close": c_val,
                                    "adj_close": c_val,
                                    "volume": float(getattr(b, "volume", 0.0)),
                                    "source": "ALPACA",
                                }
                            )
                    break
                except Exception as e:
                    if attempt >= self.max_retries:
                        logger.warning(f"Error al descargar lote histórico de Alpaca ({batch[:3]}...): {e}")
                        break
                    time.sleep(1.0 * (2 ** attempt))

        return all_bars
