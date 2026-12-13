"""
tests/test_indicators.py - Suite de pruebas unitarias para indicadores técnicos.

Verifica:
1. Serie de referencia patrón de 20 precios:
   - SMA(5) = 121.40
   - EMA(5) = 121.4357
   - Max Drawdown = -1.7391%
   - RSI(14) Wilder = 82.22 (82.2159)
   - Volatilidad diaria (0.017090) y anualizada (27.1295% / 0.2713)
2. Casos límite (edge cases):
   - Series vacías o con longitud menor que la ventana
   - Precios planos/constantes
   - Series monótonas crecientes y decrecientes
   - Nombres alternativos de columna ('close', 'Close', 'adj_close')
   - Parámetros inválidos (window <= 0)
"""

import math
import numpy as np
import pandas as pd
import pytest

from src.market.indicators import (
    add_all_indicators,
    calculate_drawdown,
    calculate_ema,
    calculate_rsi,
    calculate_sma,
    calculate_technical_indicators,
    calculate_volatility,
)


@pytest.fixture
def reference_20_prices() -> pd.Series:
    """Serie canónica fija de 20 precios documentada en explorer_survey_3."""
    return pd.Series([
        100.0, 102.0, 101.0, 105.0, 107.0, 106.0, 108.0, 110.0, 109.0, 112.0,
        115.0, 114.0, 113.0, 116.0, 118.0, 120.0, 119.0, 122.0, 121.0, 125.0
    ], name="close")


# ============================================================================
# 1. Pruebas contra la Serie de Referencia Patrón
# ============================================================================

def test_reference_sma_calculation(reference_20_prices):
    """Verifica SMA(5) = 121.40 en el último elemento de la serie fija."""
    sma = calculate_sma(reference_20_prices, window=5)
    assert len(sma) == 20
    assert pd.isna(sma.iloc[0])
    assert pd.isna(sma.iloc[3])
    # Últimos 5 precios: 120, 119, 122, 121, 125 -> Suma = 607 / 5 = 121.40
    assert math.isclose(sma.iloc[-1], 121.40, abs_tol=0.01)


def test_reference_ema_calculation(reference_20_prices):
    """Verifica EMA(5) = 121.4357 en el último elemento de la serie fija."""
    ema = calculate_ema(reference_20_prices, window=5)
    assert len(ema) == 20
    assert not pd.isna(ema.iloc[-1])
    assert math.isclose(ema.iloc[-1], 121.4357, abs_tol=0.01)


def test_reference_rsi_wilder_calculation(reference_20_prices):
    """Verifica RSI(14) de Wilder = 82.22 (82.2159) en el último elemento."""
    rsi = calculate_rsi(reference_20_prices, window=14)
    assert len(rsi) == 20
    # Primeros 14 valores no tienen RSI calculado (índices 0 a 13)
    assert pd.isna(rsi.iloc[13])
    # Índice 14 en adelante tiene valor
    assert not pd.isna(rsi.iloc[14])
    assert math.isclose(rsi.iloc[-1], 82.2159, abs_tol=0.01)
    assert math.isclose(rsi.iloc[-1], 82.22, abs_tol=0.01)


def test_reference_max_drawdown_calculation(reference_20_prices):
    """Verifica que el Max Drawdown es -1.7391% (caída de 115 a 113)."""
    dd_series, max_dd = calculate_drawdown(reference_20_prices, as_pct=True)
    assert len(dd_series) == 20
    assert dd_series.iloc[0] == 0.0
    # En el pico 115.0 (índice 10), dd = 0.0
    assert dd_series.iloc[10] == 0.0
    # En 113.0 (índice 12), dd = (113 - 115) / 115 = -2 / 115 = -1.7391304%
    assert math.isclose(dd_series.iloc[12], -1.73913, abs_tol=0.01)
    assert math.isclose(max_dd, -1.7391, abs_tol=0.01)


def test_reference_volatility_calculation(reference_20_prices):
    """Verifica la volatilidad diaria (0.017090) y anualizada (27.1295% / 0.2713)."""
    vol_daily = calculate_volatility(reference_20_prices, window=30, annualize=False)
    vol_ann = calculate_volatility(reference_20_prices, window=30, annualize=True)
    assert math.isclose(vol_daily.iloc[-1], 0.017090, abs_tol=0.0001)
    assert math.isclose(vol_ann.iloc[-1], 0.271295, abs_tol=0.001)


# ============================================================================
# 2. Casos Límite y Validaciones de Parámetros
# ============================================================================

def test_sma_edge_cases():
    """Comprueba SMA con series vacías, constantes o de longitud menor a la ventana."""
    empty_series = pd.Series([], dtype=float)
    assert calculate_sma(empty_series, 5).empty

    short_series = pd.Series([10.0, 11.0, 12.0])
    res = calculate_sma(short_series, 5)
    assert res.isna().all()

    constant_series = pd.Series([50.0] * 10)
    res_const = calculate_sma(constant_series, 5)
    assert math.isclose(res_const.iloc[-1], 50.0, abs_tol=1e-5)

    with pytest.raises(ValueError, match="entero positivo"):
        calculate_sma(constant_series, 0)


def test_ema_edge_cases():
    """Comprueba EMA con series vacías, constantes y parámetros erróneos."""
    empty_series = pd.Series([], dtype=float)
    assert calculate_ema(empty_series, 5).empty

    constant_series = pd.Series([100.0] * 20)
    ema = calculate_ema(constant_series, 10)
    assert math.isclose(ema.iloc[-1], 100.0, abs_tol=1e-5)

    with pytest.raises(ValueError, match="entero positivo"):
        calculate_ema(constant_series, -1)


def test_rsi_extremes_and_edge_cases():
    """Comprueba RSI en situaciones extremas: solo subidas, solo bajadas y precios planos."""
    # Monótonamente creciente -> RSI = 100.0
    uptrend = pd.Series(range(100, 130), dtype=float)
    rsi_up = calculate_rsi(uptrend, 14)
    assert math.isclose(rsi_up.iloc[-1], 100.0, abs_tol=1e-5)

    # Monótonamente decreciente -> RSI = 0.0
    downtrend = pd.Series(range(130, 100, -1), dtype=float)
    rsi_down = calculate_rsi(downtrend, 14)
    assert math.isclose(rsi_down.iloc[-1], 0.0, abs_tol=1e-5)

    # Precios constantes -> RSI = 50.0
    flat = pd.Series([100.0] * 30, dtype=float)
    rsi_flat = calculate_rsi(flat, 14)
    assert math.isclose(rsi_flat.iloc[-1], 50.0, abs_tol=1e-5)

    # Serie corta (< window) -> Todo NaN
    short = pd.Series([100.0, 102.0, 103.0])
    assert calculate_rsi(short, 14).isna().all()


def test_drawdown_extremes():
    """Comprueba Drawdown en series crecientes, decrecientes y decimal vs porcentaje."""
    # Precios en subida constante -> cero drawdown en todo momento
    uptrend = pd.Series([10.0, 12.0, 15.0, 20.0])
    dd_up, mdd_up = calculate_drawdown(uptrend, as_pct=True)
    assert (dd_up == 0.0).all()
    assert mdd_up == 0.0

    # Caída del 50%
    crash = pd.Series([100.0, 50.0])
    dd_crash, mdd_crash = calculate_drawdown(crash, as_pct=True)
    assert math.isclose(mdd_crash, -50.0, abs_tol=1e-5)

    # Formato decimal (as_pct=False)
    dd_dec, mdd_dec = calculate_drawdown(crash, as_pct=False)
    assert math.isclose(mdd_dec, -0.50, abs_tol=1e-5)

    # Serie vacía
    empty_dd, empty_mdd = calculate_drawdown(pd.Series([], dtype=float))
    assert empty_dd.empty
    assert empty_mdd == 0.0


def test_volatility_edge_cases():
    """Comprueba volatilidad con precios constantes y series cortas."""
    flat = pd.Series([100.0] * 20)
    vol = calculate_volatility(flat, window=10)
    assert math.isclose(vol.iloc[-1], 0.0, abs_tol=1e-5)

    single_price = pd.Series([100.0])
    assert calculate_volatility(single_price).isna().all()

    with pytest.raises(ValueError, match="entero positivo"):
        calculate_volatility(flat, window=-5)


def test_add_all_indicators_dataframe(reference_20_prices):
    """Verifica que add_all_indicators añade exactamente las 6 columnas especificadas."""
    df = pd.DataFrame({"close": reference_20_prices})
    enriched = add_all_indicators(df)

    expected_cols = ["sma_20", "sma_50", "ema_20", "rsi_14", "volatility_30d", "drawdown_pct"]
    for col in expected_cols:
        assert col in enriched.columns, f"Columna {col} ausente en el DataFrame"

    assert len(enriched) == len(df)
    # Comprobar alias calculate_technical_indicators
    alias_res = calculate_technical_indicators(df)
    pd.testing.assert_frame_equal(enriched, alias_res)


def test_add_all_indicators_various_column_names():
    """Verifica soporte para distintas nomenclaturas de columna de precio ('Close', 'adj_close', 'price')."""
    for col_name in ["Close", "adj_close", "Adj Close", "price", "Price"]:
        df = pd.DataFrame({col_name: [100.0 + i for i in range(25)]})
        enriched = add_all_indicators(df)
        assert "sma_20" in enriched.columns
        assert not pd.isna(enriched["sma_20"].iloc[-1])
