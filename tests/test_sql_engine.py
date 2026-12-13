"""
tests/test_sql_engine.py - Suite de pruebas exhaustiva para el motor analítico SQL (Hito M3).

Verifica:
1. Escenario patrón con cálculo manual documentado y tolerancia <= 0.01:
   - Compras parciales, venta parcial, dividendo, comisiones.
   - Un valor en USD (AAPL) y otro en EUR (BBVA).
   - Coste medio ponderado (PMP) en divisa y EUR.
   - P&L realizado en USD y EUR tras venta parcial.
   - P&L latente, valoración y rentabilidad total en EUR.
   - Conversión a EUR utilizando el tipo de cambio de la fecha correspondiente (Acceptance Criteria #38).
2. Base de datos poblada con data/cartera_ejemplo.xlsx y cotizaciones/FX sintéticas:
   - get_portfolio_positions con todas sus métricas.
   - get_portfolio_allocation por activo, país, sector y divisa (suman 100%).
   - get_portfolio_evolution con trayectoria diaria.
   - get_asset_history con indicadores técnicos adjuntos.
   - calculate_portfolio_summary_kpis con resumen consolidado.
3. Casos límite:
   - Base de datos vacía.
   - Venta total (saldo 0) y recompra posterior.
"""

import math
import sqlite3
from typing import Dict, List
import pandas as pd
import pytest

from src.db.repository import get_connection, save_assets, save_transactions
from src.db.schema import init_db
from src.portfolio.sql_engine import (
    calculate_portfolio_summary_kpis,
    get_asset_history,
    get_portfolio_allocation,
    get_portfolio_evolution,
    get_portfolio_positions,
)
from src.portfolio.validator import validate_portfolio_excel


# ============================================================================
# Fixture: Escenario Patrón de Verificación Matemática Exacta (Ground Truth)
# ============================================================================

@pytest.fixture
def known_scenario_db() -> sqlite3.Connection:
    """
    Crea una base de datos en memoria con el escenario exacto documentado en:
    - .agents/explorer_survey_3/analysis.md (§3.2)
    - .agents/spec_miner_survey_2/analysis.md (§3.7)
    
    Activos:
    - AAPL (US, USD)
    - BBVA (EU, EUR)

    Cronología FX (EUR/USD = Dólares por 1 EUR -> rate hacia EUR = 1 / fx):
    - 2026-01-05: 1 EUR = 1.10 USD (rate = 1 / 1.10 = 0.9090909)
    - 2026-01-19: 1 EUR = 1.08 USD (rate = 1 / 1.08 = 0.9259259)
    - 2026-01-26: 1 EUR = 1.05 USD (rate = 1 / 1.05 = 0.9523810)
    - 2026-02-05: 1 EUR = 1.06 USD (rate = 1 / 1.06 = 0.9433962)
    - 2026-02-09: 1 EUR = 1.09 USD (rate = 1 / 1.09 = 0.9174312)
    """
    conn = init_db(":memory:")

    # 1. Catálogo de activos
    conn.execute(
        "INSERT INTO assets (ticker, name, market, currency, source, country, sector) "
        "VALUES ('AAPL', 'Apple Inc.', 'US', 'USD', 'ALPACA', 'Estados Unidos', 'Tecnología');"
    )
    conn.execute(
        "INSERT INTO assets (ticker, name, market, currency, source, country, sector) "
        "VALUES ('BBVA', 'Banco Bilbao Vizcaya Argentaria', 'EU', 'EUR', 'YFINANCE', 'España', 'Finanzas');"
    )

    # 2. Tipos de cambio históricos hacia EUR
    fx_data = [
        ("USDEUR=X", "2026-01-05", 1.0 / 1.10, "USD", "EUR"),
        ("USDEUR=X", "2026-01-19", 1.0 / 1.08, "USD", "EUR"),
        ("USDEUR=X", "2026-01-26", 1.0 / 1.05, "USD", "EUR"),
        ("USDEUR=X", "2026-02-05", 1.0 / 1.06, "USD", "EUR"),
        ("USDEUR=X", "2026-02-09", 1.0 / 1.09, "USD", "EUR"),
        ("EUREUR=X", "2026-01-01", 1.0, "EUR", "EUR"),
        ("EUREUR=X", "2026-02-09", 1.0, "EUR", "EUR"),
    ]
    for pair, date, rate, from_c, to_c in fx_data:
        conn.execute(
            "INSERT INTO daily_fx_rates (currency_pair, date, rate, from_currency, to_currency, source) "
            "VALUES (?, ?, ?, ?, ?, 'MOCK');",
            (pair, date, rate, from_c, to_c),
        )

    # 3. Transacciones contables
    # Op 1: 2026-01-05: Compra 10 AAPL @ 150 USD, comisión 2 USD
    conn.execute(
        "INSERT INTO transactions (id, date, ticker, trans_type, quantity, price, gross_amount, commission, currency, excel_row) "
        "VALUES (1, '2026-01-05', 'AAPL', 'COMPRA', 10.0, 150.0, 1500.0, 2.0, 'USD', 2);"
    )
    # Op 2: 2026-01-12: Compra 100 BBVA @ 10 EUR, comisión 5 EUR
    conn.execute(
        "INSERT INTO transactions (id, date, ticker, trans_type, quantity, price, gross_amount, commission, currency, excel_row) "
        "VALUES (2, '2026-01-12', 'BBVA', 'COMPRA', 100.0, 10.0, 1000.0, 5.0, 'EUR', 3);"
    )
    # Op 3: 2026-01-19: Compra 10 AAPL @ 170 USD, comisión 2 USD
    conn.execute(
        "INSERT INTO transactions (id, date, ticker, trans_type, quantity, price, gross_amount, commission, currency, excel_row) "
        "VALUES (3, '2026-01-19', 'AAPL', 'COMPRA', 10.0, 170.0, 1700.0, 2.0, 'USD', 4);"
    )
    # Op 4: 2026-01-26: Venta 5 AAPL @ 180 USD, comisión 3 USD
    conn.execute(
        "INSERT INTO transactions (id, date, ticker, trans_type, quantity, price, gross_amount, commission, currency, excel_row) "
        "VALUES (4, '2026-01-26', 'AAPL', 'VENTA', 5.0, 180.0, 900.0, 3.0, 'USD', 5);"
    )
    # Op 5: 2026-02-02: Dividendo 100 BBVA @ 0.25 EUR
    conn.execute(
        "INSERT INTO transactions (id, date, ticker, trans_type, quantity, price, gross_amount, commission, currency, excel_row) "
        "VALUES (5, '2026-02-02', 'BBVA', 'DIVIDENDO', 100.0, 0.25, 25.0, 0.0, 'EUR', 6);"
    )
    # Op 6: 2026-02-05: Dividendo 15 AAPL @ 0.50 USD
    conn.execute(
        "INSERT INTO transactions (id, date, ticker, trans_type, quantity, price, gross_amount, commission, currency, excel_row) "
        "VALUES (6, '2026-02-05', 'AAPL', 'DIVIDENDO', 15.0, 0.50, 7.5, 0.0, 'USD', 7);"
    )

    # 4. Precios de mercado a fecha de evaluación (2026-02-09)
    conn.execute(
        "INSERT INTO daily_prices (ticker, date, open, high, low, close, adj_close, volume, source) "
        "VALUES ('AAPL', '2026-02-09', 188.0, 191.0, 187.0, 190.0, 190.0, 1000000.0, 'ALPACA');"
    )
    conn.execute(
        "INSERT INTO daily_prices (ticker, date, open, high, low, close, adj_close, volume, source) "
        "VALUES ('BBVA', '2026-02-09', 11.4, 11.6, 11.3, 11.50, 11.50, 5000000.0, 'YFINANCE');"
    )

    conn.commit()
    return conn


# ============================================================================
# 1. Verificación del Escenario Patrón (Tolerancia <= 0.01)
# ============================================================================

def test_known_scenario_cost_basis_and_pnl_exact_match(known_scenario_db):
    """
    Verifica las métricas contables y financieras contra los valores calculados a mano:
    - Coste medio AAPL: 160.00 USD, 146.89 EUR
    - P&L realizado AAPL: 122.72 EUR
    - Valoración AAPL: 2,614.68 EUR, P&L latente: 411.40 EUR
    - Coste medio BBVA: 10.00 EUR, Valoración: 1,150.00 EUR, P&L latente: 150.00 EUR
    - Totales: Cartera 3,764.68 EUR, P&L latente 561.40 EUR, P&L realizado 122.72 EUR,
      Dividendos 32.08 EUR, Comisiones 11.53 EUR, Retorno neto 704.66 EUR.
    """
    df = get_portfolio_positions(known_scenario_db, as_of_date="2026-02-09")
    assert len(df) == 2, "Debe haber exactamente 2 posiciones abiertas (AAPL y BBVA)"

    aapl = df[df["ticker"] == "AAPL"].iloc[0]
    bbva = df[df["ticker"] == "BBVA"].iloc[0]

    # --- Verificación AAPL ---
    assert aapl["shares"] == 15.0
    assert math.isclose(aapl["avg_cost_currency"], 160.00, abs_tol=0.01)
    assert math.isclose(aapl["avg_cost_eur"], 146.89, abs_tol=0.01)
    assert math.isclose(aapl["realized_pnl_eur"], 122.72, abs_tol=0.01)
    assert math.isclose(aapl["market_value_eur"], 2614.68, abs_tol=0.01)
    assert math.isclose(aapl["latent_pnl_eur"], 411.40, abs_tol=0.01)
    assert math.isclose(aapl["dividends_eur"], 7.08, abs_tol=0.01)
    # Comisiones AAPL: Op 1 (2/1.10 = 1.82) + Op 3 (2/1.08 = 1.85) + Op 4 (3/1.05 = 2.86) = 6.53 EUR
    assert math.isclose(aapl["fees_eur"], 6.53, abs_tol=0.01)

    # --- Verificación BBVA ---
    assert bbva["shares"] == 100.0
    assert math.isclose(bbva["avg_cost_currency"], 10.00, abs_tol=0.01)
    assert math.isclose(bbva["avg_cost_eur"], 10.00, abs_tol=0.01)
    assert math.isclose(bbva["realized_pnl_eur"], 0.00, abs_tol=0.01)
    assert math.isclose(bbva["market_value_eur"], 1150.00, abs_tol=0.01)
    assert math.isclose(bbva["latent_pnl_eur"], 150.00, abs_tol=0.01)
    assert math.isclose(bbva["dividends_eur"], 25.00, abs_tol=0.01)
    assert math.isclose(bbva["fees_eur"], 5.00, abs_tol=0.01)

    # --- Verificación de Totales Consolidados ---
    kpis = calculate_portfolio_summary_kpis(df)
    assert math.isclose(kpis["total_value_eur"], 3764.68, abs_tol=0.01)
    assert math.isclose(kpis["invested_capital"], 3203.28, abs_tol=0.01)
    assert math.isclose(kpis["latent_pnl"], 561.40, abs_tol=0.01)
    assert math.isclose(kpis["realized_pnl"], 122.72, abs_tol=0.01)
    assert math.isclose(kpis["dividends"], 32.08, abs_tol=0.01)
    assert math.isclose(kpis["fees"], 11.53, abs_tol=0.01)

    # Ganancia neta total = Latente + Realizado + Dividendos - Comisiones = 704.66 EUR
    expected_total_pnl = 561.3960 + 122.7153 + 32.0755 - 11.5272  # 704.6596
    assert math.isclose(kpis["total_pnl"], expected_total_pnl, abs_tol=0.01)


def test_multidate_fx_conversion_different_dates_distinct_rates(known_scenario_db):
    """
    Verifica que la conversión a EUR utiliza el tipo de cambio de la fecha
    correspondiente y no un tipo de cambio fijo o estático (Acceptance Criteria #38).
    
    Test con dos compras en fechas distintas con tipos de cambio diferentes:
    - Compra 1 (2026-01-05): 10 AAPL @ 150 USD, FX = 1.10 -> Coste EUR = 1,363.64 EUR
    - Compra 2 (2026-01-19): 10 AAPL @ 170 USD, FX = 1.08 -> Coste EUR = 1,574.07 EUR
    """
    # Consulta a fecha 2026-01-06 (solo existe la compra 1)
    df_step1 = get_portfolio_positions(known_scenario_db, as_of_date="2026-01-06")
    aapl_1 = df_step1[df_step1["ticker"] == "AAPL"].iloc[0]
    assert math.isclose(aapl_1["cost_basis_eur"], 1363.64, abs_tol=0.01)
    assert math.isclose(aapl_1["avg_cost_eur"], 136.36, abs_tol=0.01)

    # Consulta a fecha 2026-01-20 (tras la compra 2)
    df_step2 = get_portfolio_positions(known_scenario_db, as_of_date="2026-01-20")
    aapl_2 = df_step2[df_step2["ticker"] == "AAPL"].iloc[0]
    # Coste acumulado = 1363.6364 + 1574.0741 = 2937.71 EUR
    assert math.isclose(aapl_2["cost_basis_eur"], 2937.71, abs_tol=0.01)
    assert math.isclose(aapl_2["avg_cost_eur"], 146.89, abs_tol=0.01)


def test_portfolio_weights_sum_to_100_percent(known_scenario_db):
    """Verifica que los pesos porcentuales de las posiciones vivas suman 100%."""
    df = get_portfolio_positions(known_scenario_db, as_of_date="2026-02-09")
    total_weight = df["weight_pct"].sum()
    assert math.isclose(total_weight, 100.0, abs_tol=0.01)
    assert (df["weight_pct"] > 0).all()


# ============================================================================
# 2. Pruebas con Cartera de Ejemplo Real (data/cartera_ejemplo.xlsx)
# ============================================================================

@pytest.fixture
def cartera_ejemplo_db() -> sqlite3.Connection:
    """
    Inicializa una base de datos en memoria cargando los activos y movimientos
    reales de data/cartera_ejemplo.xlsx, e inserta cotizaciones y FX sintéticos.
    """
    conn = init_db(":memory:")
    res = validate_portfolio_excel("data/cartera_ejemplo.xlsx")
    assert res.is_valid, f"cartera_ejemplo.xlsx debe ser válido: {res.summary()}"

    save_assets(res.assets, conn)
    save_transactions(res.transactions, conn)

    # Insertar FX rates para USD y EUR
    for d in pd.date_range("2024-01-01", "2024-05-15", freq="D").strftime("%Y-%m-%d"):
        conn.execute(
            "INSERT OR REPLACE INTO daily_fx_rates (currency_pair, date, rate, from_currency, to_currency, source) "
            "VALUES ('USDEUR=X', ?, 0.92, 'USD', 'EUR', 'MOCK');",
            (d,),
        )
        conn.execute(
            "INSERT OR REPLACE INTO daily_fx_rates (currency_pair, date, rate, from_currency, to_currency, source) "
            "VALUES ('EUREUR=X', ?, 1.0, 'EUR', 'EUR', 'STATIC');",
            (d,),
        )

    # Insertar cotizaciones diarias mock para todos los activos
    tickers = [a.ticker for a in res.assets]
    mock_prices = {
        "AAPL": 195.0,
        "NVDA": 130.0,
        "AMZN": 180.0,
        "TTWO": 155.0,
        "KMI": 19.5,
        "MDB": 380.0,
        "SPCX": 26.0,
        "BBVA.MC": 10.2,
        "SAN.MC": 4.60,
        "ITX.MC": 44.0,
        "ASML.AS": 900.0,
        "SAP.DE": 180.0,
    }

    dates = pd.date_range("2024-01-15", "2024-05-10", freq="B").strftime("%Y-%m-%d")
    for t in tickers:
        base_px = mock_prices.get(t, 50.0)
        source = "ALPACA" if not t.endswith((".MC", ".AS", ".DE")) else "YFINANCE"
        for i, d in enumerate(dates):
            # Ligera variación determinista para permitir cálculo de indicadores
            px = base_px * (1.0 + 0.001 * (i % 10 - 5))
            conn.execute(
                "INSERT OR REPLACE INTO daily_prices (ticker, date, open, high, low, close, adj_close, volume, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 1000000.0, ?);",
                (t, d, px, px * 1.01, px * 0.99, px, px, source),
            )

    conn.commit()
    return conn


def test_cartera_ejemplo_positions(cartera_ejemplo_db):
    """Verifica get_portfolio_positions con la cartera de ejemplo migrada."""
    df = get_portfolio_positions(cartera_ejemplo_db)
    assert not df.empty
    assert len(df) >= 8, "Debe tener al menos los activos con compras vigentes"

    expected_cols = [
        "ticker", "name", "market", "currency", "country", "sector",
        "shares", "avg_cost_currency", "avg_cost_eur", "cost_basis_eur",
        "last_price_currency", "last_price_eur", "market_value_eur",
        "latent_pnl_eur", "latent_pnl_pct", "realized_pnl_eur",
        "dividends_eur", "fees_eur", "total_return_eur", "total_return_pct",
        "weight_pct"
    ]
    for c in expected_cols:
        assert c in df.columns, f"Columna {c} debe estar presente"

    # Todas las posiciones abiertas deben tener títulos > 0
    assert (df["shares"] > 0).all()
    # Los costes medios deben ser positivos
    assert (df["avg_cost_currency"] > 0).all()
    assert (df["avg_cost_eur"] > 0).all()
    # La suma de pesos debe ser 100%
    assert math.isclose(df["weight_pct"].sum(), 100.0, abs_tol=0.01)


def test_cartera_ejemplo_allocation_groupings(cartera_ejemplo_db):
    """Verifica get_portfolio_allocation en las 4 dimensiones (activo, país, sector, divisa)."""
    dimensions = ["asset", "country", "sector", "currency"]
    for dim in dimensions:
        alloc_df = get_portfolio_allocation(cartera_ejemplo_db, group_by=dim)
        assert not alloc_df.empty, f"La asignación por {dim} no debe estar vacía"
        assert dim in alloc_df.columns
        assert "market_value_eur" in alloc_df.columns
        assert "weight_pct" in alloc_df.columns

        # Debe estar ordenado de mayor a menor peso
        weights = alloc_df["weight_pct"].tolist()
        assert weights == sorted(weights, reverse=True)

        # Los pesos deben sumar 100%
        assert math.isclose(alloc_df["weight_pct"].sum(), 100.0, abs_tol=0.01)


def test_cartera_ejemplo_evolution_series(cartera_ejemplo_db):
    """Verifica get_portfolio_evolution generando la curva de patrimonio diaria."""
    evo_df = get_portfolio_evolution(cartera_ejemplo_db)
    assert not evo_df.empty
    expected_cols = [
        "date", "invested_capital_eur", "total_value_eur",
        "daily_pnl_eur", "total_pnl_eur", "cumulative_return_pct"
    ]
    for c in expected_cols:
        assert c in evo_df.columns

    # Las fechas deben ser cronológicas estrictas
    dates = evo_df["date"].tolist()
    assert dates == sorted(dates)
    # El capital invertido debe ser positivo en fechas con posiciones
    assert (evo_df["invested_capital_eur"] > 0).all()
    assert (evo_df["total_value_eur"] > 0).all()


def test_cartera_ejemplo_asset_history_with_indicators(cartera_ejemplo_db):
    """Verifica get_asset_history para un ticker con cálculo de indicadores técnicos."""
    hist_df = get_asset_history("AAPL", cartera_ejemplo_db)
    assert not hist_df.empty
    assert "close" in hist_df.columns
    assert "sma_20" in hist_df.columns
    assert "ema_20" in hist_df.columns
    assert "rsi_14" in hist_df.columns
    assert "volatility_30d" in hist_df.columns
    assert "drawdown_pct" in hist_df.columns


def test_cartera_ejemplo_summary_kpis(cartera_ejemplo_db):
    """Verifica calculate_portfolio_summary_kpis consolidando posiciones y evolución."""
    pos_df = get_portfolio_positions(cartera_ejemplo_db)
    evo_df = get_portfolio_evolution(cartera_ejemplo_db)
    kpis = calculate_portfolio_summary_kpis(pos_df, evo_df)

    assert kpis["total_value_eur"] > 0.0
    assert kpis["invested_capital"] > 0.0
    assert "total_pnl" in kpis
    assert "total_return_pct" in kpis
    assert "annualized_return_pct" in kpis
    assert "max_drawdown" in kpis
    assert isinstance(kpis["dividends"], float)
    assert isinstance(kpis["fees"], float)


# ============================================================================
# 3. Casos Límite y Robustez
# ============================================================================

def test_empty_database_handling():
    """Comprueba que una base de datos vacía no lanza excepciones y devuelve estructuras limpias."""
    conn = init_db(":memory:")
    pos_df = get_portfolio_positions(conn)
    assert pos_df.empty
    assert "ticker" in pos_df.columns

    evo_df = get_portfolio_evolution(conn)
    assert evo_df.empty

    alloc_df = get_portfolio_allocation(conn, group_by="country")
    assert alloc_df.empty

    kpis = calculate_portfolio_summary_kpis(pos_df, evo_df)
    assert kpis["total_value_eur"] == 0.0
    assert kpis["invested_capital"] == 0.0


def test_full_sale_and_rebuy_cost_basis_reset():
    """
    Verifica que vender el 100% de una posición reduce las acciones a 0,
    y una compra posterior arranca un coste medio limpio sin arrastrar el previo.
    """
    conn = init_db(":memory:")
    conn.execute("INSERT INTO assets VALUES ('XYZ', 'XYZ Corp', 'US', 'USD', 'ALPACA', 'USA', 'Tech', '', datetime('now'), datetime('now'));")

    # Compra 1: 10 @ 100 USD (Coste: 1000)
    conn.execute("INSERT INTO transactions (date, ticker, trans_type, quantity, price, commission, currency) VALUES ('2024-01-01', 'XYZ', 'COMPRA', 10.0, 100.0, 0.0, 'USD');")
    # Venta total: 10 @ 150 USD -> Realized P&L = 500 USD, saldo = 0 acciones
    conn.execute("INSERT INTO transactions (date, ticker, trans_type, quantity, price, commission, currency) VALUES ('2024-01-05', 'XYZ', 'VENTA', 10.0, 150.0, 0.0, 'USD');")
    
    # Comprobar que tras la venta total no aparece en posiciones abiertas
    df_sold = get_portfolio_positions(conn, as_of_date="2024-01-06")
    assert df_sold.empty

    # Recompra: 5 @ 200 USD
    conn.execute("INSERT INTO transactions (date, ticker, trans_type, quantity, price, commission, currency) VALUES ('2024-01-10', 'XYZ', 'COMPRA', 5.0, 200.0, 0.0, 'USD');")
    df_rebuy = get_portfolio_positions(conn, as_of_date="2024-01-11")
    assert len(df_rebuy) == 1
    xyz = df_rebuy.iloc[0]
    assert xyz["shares"] == 5.0
    # El nuevo coste medio debe ser exactamente 200.0 (no contaminado por la compra a 100)
    assert math.isclose(xyz["avg_cost_currency"], 200.0, abs_tol=1e-5)
    # El P&L realizado previo (500 USD) se mantiene acumulado
    assert math.isclose(xyz["realized_pnl_eur"], 500.0, abs_tol=1e-5)


def test_unsupported_allocation_dimension_raises_value_error():
    """Verifica que pasar una dimensión no soportada en get_portfolio_allocation lanza ValueError."""
    conn = init_db(":memory:")
    with pytest.raises(ValueError, match="no soportada"):
        get_portfolio_allocation(conn, group_by="color")
