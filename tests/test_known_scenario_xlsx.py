"""
tests/test_known_scenario_xlsx.py - Verificación de extremo a extremo del archivo Excel con escenario conocido.

Carga 'data/known_scenario.xlsx', valida su contenido, lo persiste en SQLite y
contrasta las métricas financieras calculadas con los valores calculados a mano
(tolerancia <= 0.01).
"""

from __future__ import annotations

import math
from pathlib import Path
import pytest

from src.db.repository import (
    get_connection,
    insert_daily_fx_rates,
    insert_daily_prices,
    save_assets,
    save_transactions,
)
from src.portfolio.sql_engine import (
    calculate_portfolio_summary_kpis,
    get_portfolio_positions,
)
from src.portfolio.validator import validate_portfolio_excel


def test_known_scenario_xlsx_e2e_verification(tmp_path):
    """
    Verifica que data/known_scenario.xlsx se procesa y produce resultados contables
    idénticos a los cálculos manuales con tolerancia <= 0.01.
    """
    xlsx_path = Path("data/known_scenario.xlsx")
    assert xlsx_path.exists(), "El archivo data/known_scenario.xlsx debe existir"

    # 1. Validación del Excel
    val_res = validate_portfolio_excel(xlsx_path)
    assert val_res.is_valid, f"data/known_scenario.xlsx debe ser válido: {val_res.issues}"
    assert len(val_res.assets) == 2
    assert len(val_res.transactions) == 6

    # 2. Persistencia en SQLite
    db_file = tmp_path / "known_scenario.db"
    conn = get_connection(db_file)
    save_assets(val_res.assets, conn)
    save_transactions(val_res.transactions, conn)

    # 3. Precios y tipos de cambio para valoración al 2026-02-09
    prices = [
        {"ticker": "AAPL", "date": "2026-01-05", "open": 150.0, "high": 150.0, "low": 150.0, "close": 150.0, "volume": 1000, "source": "ALPACA"},
        {"ticker": "AAPL", "date": "2026-01-19", "open": 170.0, "high": 170.0, "low": 170.0, "close": 170.0, "volume": 1000, "source": "ALPACA"},
        {"ticker": "AAPL", "date": "2026-01-26", "open": 180.0, "high": 180.0, "low": 180.0, "close": 180.0, "volume": 1000, "source": "ALPACA"},
        {"ticker": "AAPL", "date": "2026-02-09", "open": 190.0, "high": 190.0, "low": 190.0, "close": 190.0, "volume": 1000, "source": "ALPACA"},
        {"ticker": "BBVA", "date": "2026-01-12", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 500, "source": "YFINANCE"},
        {"ticker": "BBVA", "date": "2026-02-09", "open": 11.5, "high": 11.5, "low": 11.5, "close": 11.5, "volume": 500, "source": "YFINANCE"},
    ]
    insert_daily_prices(prices, db_file)

    # Inserción de FX: rate hacia EUR = 1 / fx (ej. EURUSD=1.10 -> rate=0.9090909)
    fx_rates = [
        {"currency_pair": "USDEUR=X", "from_currency": "USD", "to_currency": "EUR", "date": "2026-01-05", "rate": 1.0 / 1.10, "source": "ECB"},
        {"currency_pair": "USDEUR=X", "from_currency": "USD", "to_currency": "EUR", "date": "2026-01-19", "rate": 1.0 / 1.08, "source": "ECB"},
        {"currency_pair": "USDEUR=X", "from_currency": "USD", "to_currency": "EUR", "date": "2026-01-26", "rate": 1.0 / 1.05, "source": "ECB"},
        {"currency_pair": "USDEUR=X", "from_currency": "USD", "to_currency": "EUR", "date": "2026-02-05", "rate": 1.0 / 1.06, "source": "ECB"},
        {"currency_pair": "USDEUR=X", "from_currency": "USD", "to_currency": "EUR", "date": "2026-02-09", "rate": 1.0 / 1.09, "source": "ECB"},
        {"currency_pair": "EUREUR=X", "from_currency": "EUR", "to_currency": "EUR", "date": "2026-01-01", "rate": 1.0, "source": "ECB"},
        {"currency_pair": "EUREUR=X", "from_currency": "EUR", "to_currency": "EUR", "date": "2026-02-09", "rate": 1.0, "source": "ECB"},
    ]
    insert_daily_fx_rates(fx_rates, db_file)

    # 4. Cálculo de posiciones
    positions_df = get_portfolio_positions(db_file)
    assert len(positions_df) == 2

    aapl = positions_df[positions_df["ticker"] == "AAPL"].iloc[0]
    bbva = positions_df[positions_df["ticker"] == "BBVA"].iloc[0]

    # Aserciones individuales con tolerancia <= 0.01
    assert math.isclose(aapl["shares"], 15.0, abs_tol=0.01)
    assert math.isclose(aapl["avg_cost_currency"], 160.00, abs_tol=0.01)
    assert math.isclose(aapl["avg_cost_eur"], 146.89, abs_tol=0.01)
    assert math.isclose(aapl["realized_pnl_eur"], 122.72, abs_tol=0.01)
    assert math.isclose(aapl["market_value_eur"], 2614.68, abs_tol=0.01)
    assert math.isclose(aapl["latent_pnl_eur"], 411.40, abs_tol=0.01)

    assert math.isclose(bbva["shares"], 100.0, abs_tol=0.01)
    assert math.isclose(bbva["avg_cost_currency"], 10.00, abs_tol=0.01)
    assert math.isclose(bbva["avg_cost_eur"], 10.00, abs_tol=0.01)
    assert math.isclose(bbva["market_value_eur"], 1150.00, abs_tol=0.01)
    assert math.isclose(bbva["latent_pnl_eur"], 150.00, abs_tol=0.01)

    # 5. Cálculo de KPIs consolidados
    kpis = calculate_portfolio_summary_kpis(positions_df)
    assert math.isclose(kpis["total_value_eur"], 3764.68, abs_tol=0.01)
    assert math.isclose(kpis["latent_pnl_eur"], 561.40, abs_tol=0.01)
    assert math.isclose(kpis["realized_pnl_eur"], 122.72, abs_tol=0.01)
    assert math.isclose(kpis["dividends_eur"], 32.08, abs_tol=0.01)
    assert math.isclose(kpis["fees_eur"], 11.53, abs_tol=0.01)
    assert math.isclose(kpis["total_pnl_eur"], 704.66, abs_tol=0.01)
