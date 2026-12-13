"""
src/market/sync.py - Orquestador de sincronización incremental y resiliencia de red.

Gestiona la descarga y actualización de precios y tipos de cambio con:
- Detección precisa de fechas faltantes mediante MAX(date) + 1 día.
- Inserción idempotente que evita duplicados de datos.
- Aislamiento total de errores por activo (un fallo no detiene la sincronización).
- Zero-Crash Guarantee: caídas de red o credenciales faltantes generan advertencias claras
  y mantienen operativos los datos locales de SQLite.
"""

import datetime
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.db.repository import (
    get_connection,
    get_max_fx_date,
    get_max_price_date,
    get_min_transaction_date,
    insert_daily_fx_rates,
    insert_daily_prices,
    log_sync_event,
)

logger = logging.getLogger(__name__)


@dataclass
class SyncReport:
    """Reporte estructurado del resultado de una sesión de sincronización."""
    updated_tickers: List[str] = field(default_factory=list)
    failed_tickers: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    total_records_added: int = 0
    fx_updated: List[str] = field(default_factory=list)
    is_offline: bool = False
    sync_time: str = ""

    @property
    def has_errors(self) -> bool:
        """True si al menos un ticker o recurso falló durante la sincronización."""
        return len(self.failed_tickers) > 0

    def summary(self) -> str:
        """Resumen textual estructurado para la interfaz o logs."""
        status = "CON ERRORES" if self.has_errors else ("OFFLINE" if self.is_offline else "ÉXITO")
        return (
            f"Sincronización [{status}]: {len(self.updated_tickers)} activos actualizados, "
            f"{len(self.failed_tickers)} fallidos, {self.total_records_added} barras de precio agregadas. "
            f"Pares FX actualizados: {len(self.fx_updated)}. Advertencias: {len(self.warnings)}."
        )

    def to_dict(self) -> Dict[str, Any]:
        """Representación serializable del reporte."""
        return {
            "has_errors": self.has_errors,
            "is_offline": self.is_offline,
            "updated_tickers": self.updated_tickers,
            "failed_tickers": self.failed_tickers,
            "warnings": self.warnings,
            "total_records_added": self.total_records_added,
            "fx_updated": self.fx_updated,
            "sync_time": self.sync_time,
            "summary": self.summary(),
        }


def sync_market_data(
    db_path: Union[str, Path, Any] = "data/portfolio.db",
    alpaca_client: Optional[Any] = None,
    yfinance_client: Optional[Any] = None,
    fx_engine: Optional[Any] = None,
    end_date: Optional[str] = None,
    today_str: Optional[str] = None,
    offline: bool = False,
) -> SyncReport:
    """
    Sincroniza incrementalmente las cotizaciones y tipos de cambio en SQLite.
    
    Args:
        db_path: Ruta a la base de datos o conexión SQLite.
        alpaca_client: Cliente de Alpaca (o None para lazy instancing).
        yfinance_client: Cliente de Yahoo Finance (o None para lazy instancing).
        fx_engine: Motor de FX (o None para lazy instancing).
        end_date: Fecha ISO final del intervalo (ej. '2026-01-20').
        today_str: Alias de end_date.
        offline: Si es True, no efectúa llamadas de red y utiliza exclusivamente los datos de SQLite.
        
    Returns:
        SyncReport con los resultados, avisos y métricas de la sincronización.
    """
    conn = get_connection(db_path)
    target_date = end_date or today_str or datetime.date.today().isoformat()
    now_iso = datetime.datetime.now().isoformat()
    report = SyncReport(sync_time=now_iso)

    if offline:
        report.is_offline = True
        warn_msg = (
            "Modo sin conexión (offline=True). Se omitió la consulta a APIs externas "
            "y se usan datos locales en SQLite."
        )
        report.warnings.append(warn_msg)
        logger.info(warn_msg)
        log_sync_event(conn, None, "SYSTEM", "WARNING", None, None, 0, warn_msg)
        return report

    # 1. Resolución diferida de clientes
    if alpaca_client is None:
        try:
            from src.market.alpaca import AlpacaClient
            alpaca_client = AlpacaClient()
        except Exception as e:
            logger.debug(f"No se pudo inicializar AlpacaClient: {e}")

    if yfinance_client is None:
        try:
            from src.market.yfinance import YFinanceClient
            yfinance_client = YFinanceClient()
        except Exception as e:
            logger.debug(f"No se pudo inicializar YFinanceClient: {e}")

    if fx_engine is None:
        try:
            from src.market.fx import FXEngine
            fx_engine = FXEngine()
        except Exception as e:
            logger.debug(f"No se pudo inicializar FXEngine: {e}")

    # 2. Obtención de activos
    cur = conn.execute("SELECT ticker, name, market, currency, source FROM assets ORDER BY ticker")
    assets = cur.fetchall()

    for a in assets:
        ticker = a["ticker"]
        source = a["source"]

        max_date = get_max_price_date(ticker, conn)
        if max_date is None:
            min_tx_date = get_min_transaction_date(ticker, conn)
            if min_tx_date:
                start_date = min_tx_date
            else:
                one_year_ago = (datetime.date.fromisoformat(target_date) - datetime.timedelta(days=365)).isoformat()
                start_date = one_year_ago
        else:
            next_date = (datetime.date.fromisoformat(max_date) + datetime.timedelta(days=1)).isoformat()
            if next_date > target_date:
                # Activo al día; no requiere petición de red
                report.updated_tickers.append(ticker)
                continue
            start_date = next_date

        req_end_date = target_date

        try:
            bars: List[Dict[str, Any]] = []
            if source == "ALPACA":
                if not alpaca_client:
                    warn = f"Credenciales o cliente de Alpaca no disponibles para {ticker}. Se omitió la actualización remota."
                    report.warnings.append(warn)
                    report.failed_tickers.append(ticker)
                    log_sync_event(conn, ticker, source, "WARNING", start_date, req_end_date, 0, warn)
                    continue
                bars = alpaca_client.get_daily_bars(symbol=ticker, start_date=start_date, end_date=req_end_date)
            else:
                if not yfinance_client:
                    warn = f"Cliente de Yahoo Finance no disponible para {ticker}."
                    report.warnings.append(warn)
                    report.failed_tickers.append(ticker)
                    log_sync_event(conn, ticker, source, "WARNING", start_date, req_end_date, 0, warn)
                    continue
                bars = yfinance_client.get_daily_bars(symbol=ticker, start_date=start_date, end_date=req_end_date)

            rows_inserted = insert_daily_prices(bars, conn)
            report.total_records_added += rows_inserted
            report.updated_tickers.append(ticker)
            log_sync_event(conn, ticker, source, "SUCCESS", start_date, req_end_date, rows_inserted, "Descarga e inserción exitosa")

        except Exception as e:
            warn = (
                f"Fallo de red/API al sincronizar {ticker} ({source}): {str(e)}. "
                "Se mantendrán los datos almacenados en SQLite."
            )
            logger.warning(warn)
            report.warnings.append(warn)
            report.failed_tickers.append(ticker)
            log_sync_event(conn, ticker, source, "ERROR", start_date, req_end_date, 0, str(e))

    # 3. Sincronización de tipos de cambio hacia EUR para divisas extranjeras
    cur = conn.execute(
        """
        SELECT DISTINCT currency FROM assets WHERE currency != 'EUR'
        UNION
        SELECT DISTINCT currency FROM transactions WHERE currency != 'EUR'
        """
    )
    currencies = [row[0] for row in cur.fetchall() if row[0]]

    for curr in currencies:
        pair = f"{curr}EUR=X"
        max_fx_date = get_max_fx_date(pair, conn)
        if max_fx_date is None:
            min_date = get_min_transaction_date(None, conn)
            start_date = min_date if min_date else (datetime.date.fromisoformat(target_date) - datetime.timedelta(days=365)).isoformat()
        else:
            next_date = (datetime.date.fromisoformat(max_fx_date) + datetime.timedelta(days=1)).isoformat()
            if next_date > target_date:
                continue
            start_date = next_date

        req_end_date = target_date

        try:
            rates: List[Dict[str, Any]] = []
            if yfinance_client is not None and hasattr(yfinance_client, "get_daily_fx"):
                rates = yfinance_client.get_daily_fx(pair=pair, start_date=start_date, end_date=req_end_date)
            elif fx_engine is not None and hasattr(fx_engine, "get_daily_fx"):
                rates = fx_engine.get_daily_fx(pair=pair, start_date=start_date, end_date=req_end_date)
            else:
                from src.market.fx import get_daily_fx
                rates = get_daily_fx(pair=pair, start_date=start_date, end_date=req_end_date)

            rows = insert_daily_fx_rates(rates, conn)
            report.fx_updated.append(pair)
            log_sync_event(conn, pair, "YFINANCE_FX", "SUCCESS", start_date, req_end_date, rows, "FX sincronizado")
        except Exception as e:
            warn = f"Error al sincronizar tipo de cambio {pair}: {str(e)}."
            logger.warning(warn)
            report.warnings.append(warn)
            log_sync_event(conn, pair, "YFINANCE_FX", "ERROR", start_date, req_end_date, 0, str(e))

    return report
