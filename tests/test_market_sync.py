"""
tests/test_market_sync.py - Suite de pruebas automatizadas para el Hito 2:
- Aislamiento 100% offline y sin .env.
- Verificación del esquema SQLite, claves foráneas e idempotencia DDL.
- Verificación de sincronización incremental e idempotencia (cero duplicados).
- Verificación de resiliencia ante caídas de red (ConnectionError, Timeout, HTTPError 429).
- Verificación de tipos de cambio FX y forward-fill (LOCF).
"""

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest

from src.db.repository import (
    get_all_assets,
    get_connection,
    get_max_fx_date,
    get_max_price_date,
    get_min_transaction_date,
    insert_daily_fx_rates,
    insert_daily_prices,
    save_assets,
    save_transactions,
)
from src.db.schema import init_db
from src.market.alpaca import AlpacaMarketClient
from src.market.exceptions import (
    AuthenticationError,
    MarketDataError,
    NetworkError,
    RateLimitError,
)
from src.market.fx import get_daily_fx, get_rate_to_eur
from src.market.sync import SyncReport, sync_market_data
from src.portfolio.models import AssetInfo, Transaction
from src.portfolio.validator import validate_portfolio_excel


# ============================================================================
# Test Doubles (Mocks Desacoplados de Red)
# ============================================================================

class MockAlpacaClient:
    """Doble de prueba para AlpacaMarketClient."""

    def __init__(
        self,
        canned_data: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        error_to_raise: Optional[Exception] = None,
    ):
        self.canned_data = canned_data or {}
        self.error_to_raise = error_to_raise
        self.call_history: List[Dict[str, Any]] = []

    def get_daily_bars(
        self, symbol: str, start_date: str, end_date: str
    ) -> List[Dict[str, Any]]:
        self.call_history.append({
            "symbol": symbol,
            "start_date": start_date,
            "end_date": end_date,
        })
        if self.error_to_raise:
            raise self.error_to_raise

        if symbol in self.canned_data:
            return [
                bar for bar in self.canned_data[symbol]
                if start_date <= bar["date"] <= end_date
            ]

        # Generador sintético por defecto de barras diarias
        start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
        bars = []
        curr = start_dt
        while curr <= end_dt:
            if curr.weekday() < 5:  # Lunes a viernes
                d_str = curr.strftime("%Y-%m-%d")
                bars.append({
                    "ticker": symbol,
                    "symbol": symbol,
                    "date": d_str,
                    "open": 150.0,
                    "high": 155.0,
                    "low": 149.0,
                    "close": 152.5,
                    "adj_close": 152.5,
                    "volume": 1000000.0,
                    "source": "ALPACA",
                })
            curr += timedelta(days=1)
        return bars


class MockYFinanceClient:
    """Doble de prueba para YFinanceMarketClient y motor FX."""

    def __init__(
        self,
        canned_data: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        canned_fx: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        error_to_raise: Optional[Exception] = None,
    ):
        self.canned_data = canned_data or {}
        self.canned_fx = canned_fx or {}
        self.error_to_raise = error_to_raise
        self.call_history: List[Dict[str, Any]] = []
        self.fx_call_history: List[Dict[str, Any]] = []

    def get_daily_bars(
        self, symbol: str, start_date: str, end_date: str
    ) -> List[Dict[str, Any]]:
        self.call_history.append({
            "symbol": symbol,
            "start_date": start_date,
            "end_date": end_date,
        })
        if self.error_to_raise:
            raise self.error_to_raise

        if symbol in self.canned_data:
            return [
                bar for bar in self.canned_data[symbol]
                if start_date <= bar["date"] <= end_date
            ]

        start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
        bars = []
        curr = start_dt
        while curr <= end_dt:
            if curr.weekday() < 5:
                d_str = curr.strftime("%Y-%m-%d")
                bars.append({
                    "ticker": symbol,
                    "symbol": symbol,
                    "date": d_str,
                    "open": 4.50,
                    "high": 4.60,
                    "low": 4.45,
                    "close": 4.55,
                    "adj_close": 4.55,
                    "volume": 500000.0,
                    "source": "YFINANCE",
                })
            curr += timedelta(days=1)
        return bars

    def get_daily_fx(
        self, pair: str, start_date: str, end_date: str
    ) -> List[Dict[str, Any]]:
        self.fx_call_history.append({
            "pair": pair,
            "start_date": start_date,
            "end_date": end_date,
        })
        if self.error_to_raise:
            raise self.error_to_raise

        if pair in self.canned_fx:
            return self.canned_fx[pair]

        start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
        rates = []
        curr = start_dt
        while curr <= end_dt:
            d_str = curr.strftime("%Y-%m-%d")
            rates.append({
                "currency_pair": pair,
                "pair": pair,
                "date": d_str,
                "from_currency": "USD",
                "to_currency": "EUR",
                "rate": 0.92,
                "source": "YFINANCE",
                "is_interpolated": curr.weekday() >= 5,
            })
            curr += timedelta(days=1)
        return rates


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(autouse=True)
def offline_isolation(monkeypatch):
    """Garantiza aislamiento estricto offline y sin variables .env."""
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.delenv("ENDPOINT", raising=False)
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    try:
        import dotenv
        monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    except Exception:
        pass


@pytest.fixture
def test_db_path(tmp_path: Path) -> str:
    """Crea una base de datos SQLite limpia con el esquema completo inicializado."""
    db_file = tmp_path / "test_portfolio.db"
    init_db(str(db_file))
    return str(db_file)


@pytest.fixture
def populated_db_path(test_db_path: str) -> str:
    """Base de datos con activos de prueba: AAPL (US, USD) y SAN.MC (EUROPE, EUR)."""
    assets = [
        AssetInfo(ticker="AAPL", name="Apple Inc.", market="US", currency="USD"),
        AssetInfo(ticker="SAN.MC", name="Banco Santander", market="EUROPE", currency="EUR"),
    ]
    save_assets(assets, test_db_path)
    return test_db_path


# ============================================================================
# Bloque A: Pruebas de Esquema, Claves Foráneas e Idempotencia DDL
# ============================================================================

def test_import_alpaca_without_env_does_not_crash():
    """Verifica que importar e instanciar AlpacaMarketClient nunca crashea sin .env."""
    import src.market.alpaca as alpaca_mod
    client = alpaca_mod.AlpacaMarketClient()
    assert client is not None
    # Verificar que pedir credenciales sin haberlas configurado eleva AuthenticationError de forma controlada
    with pytest.raises(AuthenticationError):
        client._get_client()


def test_init_db_creates_all_tables_and_indexes(test_db_path):
    """Verifica que init_db crea todas las tablas, claves e índices requeridos."""
    conn = sqlite3.connect(test_db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table', 'index')")
    objects = {row[0] for row in cursor.fetchall()}
    conn.close()

    required_tables = {"assets", "transactions", "daily_prices", "daily_fx_rates", "sync_log"}
    for t in required_tables:
        assert t in objects, f"Tabla requerida '{t}' no encontrada en SQLite"

    assert "idx_tx_ticker_date" in objects
    assert "idx_prices_ticker_date" in objects
    assert "idx_fx_date" in objects


def test_foreign_key_constraint_enforcement(test_db_path):
    """Verifica la obligatoriedad de integridad referencial de ticker en SQLite."""
    conn = sqlite3.connect(test_db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    cursor = conn.cursor()

    with pytest.raises(sqlite3.IntegrityError):
        cursor.execute(
            """
            INSERT INTO transactions (date, ticker, trans_type, quantity, price, currency)
            VALUES ('2026-01-15', 'TICKER_INEXISTENTE', 'COMPRA', 10.0, 100.0, 'USD')
            """
        )
        conn.commit()
    conn.close()


def test_daily_prices_composite_pk_and_upsert_idempotency(test_db_path):
    """Verifica que insertar precios para el mismo (ticker, date) actualiza y no duplica."""
    assets = [AssetInfo(ticker="AAPL", name="Apple", market="US", currency="USD")]
    save_assets(assets, test_db_path)

    # Inserción 1: close = 150.0
    bar_v1 = [{
        "ticker": "AAPL",
        "date": "2026-01-15",
        "open": 149.0,
        "high": 151.0,
        "low": 148.5,
        "close": 150.0,
        "volume": 1000.0,
        "source": "ALPACA",
    }]
    insert_daily_prices(bar_v1, test_db_path)

    # Inserción 2: close = 155.0 para la misma fecha (upsert)
    bar_v2 = [{
        "ticker": "AAPL",
        "date": "2026-01-15",
        "open": 149.0,
        "high": 156.0,
        "low": 148.5,
        "close": 155.0,
        "volume": 1200.0,
        "source": "ALPACA",
    }]
    insert_daily_prices(bar_v2, test_db_path)

    conn = sqlite3.connect(test_db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*), close FROM daily_prices WHERE ticker = 'AAPL' AND date = '2026-01-15'")
    row = cursor.fetchone()
    conn.close()

    assert row[0] == 1, "Debe existir exactamente 1 fila (cero duplicados)"
    assert row[1] == 155.0, "El precio de cierre debe haberse actualizado a 155.0"


def test_daily_fx_rates_composite_primary_key_and_upsert(test_db_path):
    """Verifica que insertar tipos de cambio para la misma fecha actualiza sin duplicar."""
    rate_v1 = [{
        "currency_pair": "USDEUR=X",
        "date": "2026-01-15",
        "rate": 0.91,
        "from_currency": "USD",
        "to_currency": "EUR",
        "source": "YFINANCE",
    }]
    insert_daily_fx_rates(rate_v1, test_db_path)

    rate_v2 = [{
        "currency_pair": "USDEUR=X",
        "date": "2026-01-15",
        "rate": 0.92,
        "from_currency": "USD",
        "to_currency": "EUR",
        "source": "YFINANCE",
    }]
    insert_daily_fx_rates(rate_v2, test_db_path)

    conn = sqlite3.connect(test_db_path)
    c = conn.cursor()
    c.execute("SELECT COUNT(*), rate FROM daily_fx_rates WHERE currency_pair = 'USDEUR=X' AND date = '2026-01-15'")
    row = c.fetchone()
    conn.close()

    assert row[0] == 1
    assert row[1] == 0.92


def test_save_cartera_ejemplo_idempotency(test_db_path):
    """Verifica la ingesta de data/cartera_ejemplo.xlsx e idempotencia total en re-ingesta."""
    cartera_path = Path("data/cartera_ejemplo.xlsx")
    if not cartera_path.exists():
        pytest.skip("data/cartera_ejemplo.xlsx no disponible")

    val_res = validate_portfolio_excel(cartera_path)
    assert val_res.is_valid is True

    # Ingesta inicial
    save_assets(val_res.assets, test_db_path)
    save_transactions(val_res.transactions, test_db_path)

    conn = sqlite3.connect(test_db_path)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM assets")
    assert c.fetchone()[0] == 12

    c.execute("SELECT COUNT(*) FROM transactions")
    assert c.fetchone()[0] == 55

    # Re-ingesta para validar idempotencia
    save_assets(val_res.assets, test_db_path)
    save_transactions(val_res.transactions, test_db_path)

    c.execute("SELECT COUNT(*) FROM assets")
    assert c.fetchone()[0] == 12, "Re-ingesta de activos generó duplicados"

    c.execute("SELECT COUNT(*) FROM transactions")
    assert c.fetchone()[0] == 55, "Re-ingesta de transacciones generó duplicados"
    conn.close()


# ============================================================================
# Bloque B: Pruebas de Sincronización Incremental e Idempotencia
# ============================================================================

def test_incremental_sync_requests_only_missing_dates(populated_db_path):
    """
    Test fundamental de incrementalidad:
    La base de datos contiene precios hasta '2026-01-15'.
    Al invocar sync_market_data, el mock debe ser llamado con start_date = '2026-01-16'.
    """
    # 1. Pre-cargar datos hasta 2026-01-15
    existing_bars = [
        {"ticker": "AAPL", "date": "2026-01-14", "open": 148.0, "high": 150.0, "low": 147.0, "close": 149.0, "volume": 1000.0, "source": "ALPACA"},
        {"ticker": "AAPL", "date": "2026-01-15", "open": 149.0, "high": 151.0, "low": 148.0, "close": 150.0, "volume": 1000.0, "source": "ALPACA"},
    ]
    insert_daily_prices(existing_bars, populated_db_path)
    assert get_max_price_date("AAPL", populated_db_path) == "2026-01-15"

    mock_alpaca = MockAlpacaClient()
    mock_yf = MockYFinanceClient()

    # 2. Ejecutar sync solicitando rango hasta 2026-01-20
    report = sync_market_data(
        db_path=populated_db_path,
        alpaca_client=mock_alpaca,
        yfinance_client=mock_yf,
        end_date="2026-01-20",
    )

    # 3. Comprobar que mock_alpaca fue llamado con start_date == '2026-01-16'
    aapl_calls = [c for c in mock_alpaca.call_history if c["symbol"] == "AAPL"]
    assert len(aapl_calls) == 1, "AAPL debió sincronizarse exactamente 1 vez"
    assert aapl_calls[0]["start_date"] == "2026-01-16", (
        f"start_date debió ser '2026-01-16' pero fue {aapl_calls[0]['start_date']}"
    )
    assert aapl_calls[0]["end_date"] == "2026-01-20"


def test_consecutive_syncs_produce_zero_duplicate_rows(populated_db_path):
    """
    Verifica que ejecutar la sincronización dos veces seguidas produce 0 filas
    duplicadas en SQLite y el recuento permanece constante.
    """
    mock_alpaca = MockAlpacaClient()
    mock_yf = MockYFinanceClient()

    # Primera sincronización
    sync_market_data(
        db_path=populated_db_path,
        alpaca_client=mock_alpaca,
        yfinance_client=mock_yf,
        end_date="2026-01-20",
    )

    conn = sqlite3.connect(populated_db_path)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM daily_prices")
    count_after_first = c.fetchone()[0]
    assert count_after_first > 0

    # Segunda sincronización idéntica
    sync_market_data(
        db_path=populated_db_path,
        alpaca_client=mock_alpaca,
        yfinance_client=mock_yf,
        end_date="2026-01-20",
    )

    c.execute("SELECT COUNT(*) FROM daily_prices")
    count_after_second = c.fetchone()[0]

    # Cero duplicados: el número total de filas no varió
    assert count_after_second == count_after_first, "La segunda sincronización generó filas duplicadas"

    c.execute("SELECT ticker, date, COUNT(*) FROM daily_prices GROUP BY ticker, date HAVING COUNT(*) > 1")
    duplicates = c.fetchall()
    conn.close()

    assert len(duplicates) == 0, f"Se encontraron filas duplicadas: {duplicates}"


def test_sync_from_scratch_uses_first_transaction_date(test_db_path):
    """
    Verifica que si no hay precios almacenados, se sincroniza a partir de la primera
    transacción contable del activo.
    """
    assets = [AssetInfo(ticker="SAN.MC", name="Santander", market="EUROPE", currency="EUR")]
    save_assets(assets, test_db_path)

    tx = [
        Transaction(
            id=None,
            date="2024-03-01",
            ticker="SAN.MC",
            trans_type="COMPRA",
            quantity=100.0,
            price=3.50,
            commission=2.0,
            currency="EUR",
        )
    ]
    save_transactions(tx, test_db_path)

    mock_yf = MockYFinanceClient()
    sync_market_data(
        db_path=test_db_path,
        yfinance_client=mock_yf,
        end_date="2024-03-10",
    )

    san_calls = [c for c in mock_yf.call_history if c["symbol"] == "SAN.MC"]
    assert len(san_calls) == 1
    assert san_calls[0]["start_date"] == "2024-03-01"


def test_sync_skips_ticker_if_already_up_to_date(populated_db_path):
    """Verifica que no se realizan llamadas de red si el activo ya está al día."""
    existing_bars = [
        {"ticker": "AAPL", "date": "2026-01-20", "open": 150.0, "high": 151.0, "low": 149.0, "close": 150.5, "volume": 1000.0, "source": "ALPACA"},
    ]
    insert_daily_prices(existing_bars, populated_db_path)

    mock_alpaca = MockAlpacaClient()
    mock_yf = MockYFinanceClient()

    sync_market_data(
        db_path=populated_db_path,
        alpaca_client=mock_alpaca,
        yfinance_client=mock_yf,
        end_date="2026-01-20",
    )

    aapl_calls = [c for c in mock_alpaca.call_history if c["symbol"] == "AAPL"]
    assert len(aapl_calls) == 0, "No debió llamarse a Alpaca para un activo ya actualizado"


# ============================================================================
# Bloque C: Pruebas de Resiliencia ante Fallos de Red y Errores de API
# ============================================================================

@pytest.mark.parametrize("network_exception", [
    ConnectionError("Failed to resolve host data.alpaca.markets"),
    TimeoutError("Socket read timed out after 10.0 seconds"),
    Exception("HTTP 429 Too Many Requests: Rate limit exceeded"),
])
def test_network_failure_resilience_alpaca_does_not_crash(populated_db_path, network_exception):
    """
    Verifica que ante ConnectionError, Timeout o HTTPError:
    - sync_market_data no crashea (Zero-Crash Guarantee).
    - Los datos almacenados previamente en SQLite permanecen intactos.
    - SyncReport contiene el ticker fallido y un aviso explicativo.
    """
    initial_bar = [{
        "ticker": "AAPL",
        "date": "2026-01-10",
        "open": 150.0,
        "high": 151.0,
        "low": 149.0,
        "close": 150.5,
        "volume": 1000.0,
        "source": "ALPACA",
    }]
    insert_daily_prices(initial_bar, populated_db_path)

    failing_alpaca = MockAlpacaClient(error_to_raise=network_exception)
    mock_yf = MockYFinanceClient()

    report = sync_market_data(
        db_path=populated_db_path,
        alpaca_client=failing_alpaca,
        yfinance_client=mock_yf,
        end_date="2026-01-20",
    )

    assert isinstance(report, SyncReport)
    assert "AAPL" in report.failed_tickers, "AAPL debió registrarse en failed_tickers"
    assert len(report.warnings) >= 1, "Debe existir al menos una advertencia explicativa"

    # Verificar integridad de SQLite
    conn = sqlite3.connect(populated_db_path)
    c = conn.cursor()
    c.execute("SELECT close FROM daily_prices WHERE ticker = 'AAPL' AND date = '2026-01-10'")
    row = c.fetchone()
    conn.close()

    assert row is not None
    assert row[0] == 150.5, "El dato histórico previo debe conservarse íntegro"


def test_partial_failure_isolation(populated_db_path):
    """
    Verifica que el fallo en un proveedor (Alpaca) no impide que el otro
    proveedor (Yahoo Finance) complete la sincronización de sus valores.
    """
    failing_alpaca = MockAlpacaClient(error_to_raise=ConnectionError("Alpaca offline"))
    healthy_yf = MockYFinanceClient()

    report = sync_market_data(
        db_path=populated_db_path,
        alpaca_client=failing_alpaca,
        yfinance_client=healthy_yf,
        end_date="2026-01-20",
    )

    assert "AAPL" in report.failed_tickers
    assert "SAN.MC" in report.updated_tickers
    assert len(report.warnings) >= 1

    conn = sqlite3.connect(populated_db_path)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM daily_prices WHERE ticker = 'SAN.MC'")
    san_count = c.fetchone()[0]
    conn.close()

    assert san_count > 0, "SAN.MC debió actualizarse a pesar del fallo en AAPL"


def test_empty_database_sync_returns_empty_report(test_db_path):
    """Verifica que una base de datos sin activos no falla y retorna un reporte limpio."""
    mock_alpaca = MockAlpacaClient()
    mock_yf = MockYFinanceClient()

    report = sync_market_data(
        db_path=test_db_path,
        alpaca_client=mock_alpaca,
        yfinance_client=mock_yf,
        end_date="2026-01-20",
    )

    assert len(report.updated_tickers) == 0
    assert len(report.failed_tickers) == 0
    assert report.total_records_added == 0


def test_audit_logging_in_sync_log_table(populated_db_path):
    """Verifica que cada sincronización registra eventos en sync_log."""
    mock_alpaca = MockAlpacaClient()
    mock_yf = MockYFinanceClient()

    sync_market_data(
        db_path=populated_db_path,
        alpaca_client=mock_alpaca,
        yfinance_client=mock_yf,
        end_date="2026-01-20",
    )

    conn = sqlite3.connect(populated_db_path)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM sync_log WHERE status = 'SUCCESS'")
    success_count = c.fetchone()[0]
    conn.close()

    assert success_count >= 1, "Deben existir eventos de SUCCESS en sync_log"


def test_sync_market_data_offline_mode(populated_db_path):
    """Verifica el comportamiento estricto en modo offline (cero llamadas de red)."""
    mock_alpaca = MockAlpacaClient()
    mock_yf = MockYFinanceClient()

    report = sync_market_data(
        db_path=populated_db_path,
        alpaca_client=mock_alpaca,
        yfinance_client=mock_yf,
        offline=True,
    )

    assert report.is_offline is True
    assert len(mock_alpaca.call_history) == 0
    assert len(mock_yf.call_history) == 0
    assert len(report.warnings) >= 1


# ============================================================================
# Bloque D: Pruebas de Tipos de Cambio FX y Forward-Fill LOCF
# ============================================================================

def test_fx_eur_returns_static_rate_without_network():
    """Verifica que para EUR la tasa es 1.0 constante sin llamadas remotas."""
    rates = get_rate_to_eur("EUR", "2026-01-01", "2026-01-05")
    assert len(rates) == 5
    for r in rates:
        assert r["rate"] == 1.0
        assert r["source"] == "STATIC"
        assert r["from_currency"] == "EUR"
        assert r["to_currency"] == "EUR"


def test_fx_forward_fill_locf_for_weekends(monkeypatch):
    """
    Verifica que get_daily_fx aplica forward-fill LOCF para sábados y domingos
    utilizando el valor del viernes anterior.
    """
    class MockTicker:
        def __init__(self, ticker_str):
            self.ticker_str = ticker_str

        def history(self, start, end, auto_adjust=False):
            # Simular cotizaciones solo de viernes (2026-01-16) y lunes (2026-01-19)
            dates = pd.to_datetime(["2026-01-16", "2026-01-19"])
            data = {"Close": [0.9150, 0.9200]}
            return pd.DataFrame(data, index=dates)

    monkeypatch.setattr("yfinance.Ticker", MockTicker)

    # Rango solicitando viernes a domingo (16 al 18)
    rates = get_daily_fx("USDEUR=X", "2026-01-16", "2026-01-18", forward_fill=True)
    rates_by_date = {r["date"]: r for r in rates}

    assert "2026-01-16" in rates_by_date
    assert "2026-01-17" in rates_by_date  # Sábado
    assert "2026-01-18" in rates_by_date  # Domingo

    # El sábado y domingo deben tener exactamente la tasa del viernes (0.9150)
    assert rates_by_date["2026-01-16"]["rate"] == 0.9150
    assert rates_by_date["2026-01-17"]["rate"] == 0.9150
    assert rates_by_date["2026-01-18"]["rate"] == 0.9150
    assert rates_by_date["2026-01-17"]["is_interpolated"] is True
    assert rates_by_date["2026-01-18"]["is_interpolated"] is True
