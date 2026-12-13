"""
src/market/indicators.py - Motor de cálculo matemático de indicadores técnicos.

Proporciona funciones para series temporales de precios:
- calculate_sma: Media Móvil Simple (SMA).
- calculate_ema: Media Móvil Exponencial (EMA).
- calculate_rsi: Índice de Fuerza Relativa (RSI) con suavizado clásico de Wilder.
- calculate_volatility: Volatilidad histórica móvil (diaria o anualizada por sqrt(252)).
- calculate_drawdown: Serie de drawdown y valor de drawdown máximo (MDD).
- add_all_indicators: Enriquecimiento de un DataFrame con todos los indicadores clave:
  sma_20, sma_50, ema_20, rsi_14, volatility_30d, drawdown_pct.
"""

from typing import Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd


def _to_series(series: Union[pd.Series, Sequence[float], np.ndarray], name: str = "close") -> pd.Series:
    """Convierte la entrada a un pd.Series de floats indexado limpiamente."""
    if isinstance(series, pd.Series):
        return series.astype(float).copy()
    return pd.Series(series, dtype=float, name=name)


def calculate_sma(
    series: Union[pd.Series, Sequence[float], np.ndarray],
    window: int = 20,
) -> pd.Series:
    """
    Calcula la Media Móvil Simple (SMA) sobre una serie de precios.

    Args:
        series: Serie o secuencia de precios.
        window: Tamaño de la ventana temporal (número de periodos).

    Returns:
        pd.Series con los valores de la media móvil. Los periodos iniciales < window son NaN.
    """
    s = _to_series(series)
    if window <= 0:
        raise ValueError("El tamaño de la ventana (window) debe ser un entero positivo mayor que cero.")
    if len(s) < window:
        return pd.Series(np.nan, index=s.index, dtype=float, name=f"sma_{window}")
    sma = s.rolling(window=window, min_periods=window).mean()
    sma.name = f"sma_{window}"
    return sma


def calculate_ema(
    series: Union[pd.Series, Sequence[float], np.ndarray],
    window: int = 20,
) -> pd.Series:
    """
    Calcula la Media Móvil Exponencial (EMA) sobre una serie de precios.
    
    Utiliza el factor de suavizado estándar alpha = 2 / (window + 1).

    Args:
        series: Serie o secuencia de precios.
        window: Número de periodos para el cálculo de la EMA.

    Returns:
        pd.Series con los valores calculados de la EMA.
    """
    s = _to_series(series)
    if window <= 0:
        raise ValueError("El tamaño de la ventana (window) debe ser un entero positivo mayor que cero.")
    if len(s) == 0:
        return pd.Series(dtype=float, name=f"ema_{window}")
    ema = s.ewm(span=window, adjust=False).mean()
    ema.name = f"ema_{window}"
    return ema


def calculate_rsi(
    series: Union[pd.Series, Sequence[float], np.ndarray],
    window: int = 14,
) -> pd.Series:
    """
    Calcula el Índice de Fuerza Relativa (RSI) con el suavizado clásico de Wilder (1978),
    coincidente con TA-Lib, TradingView y brokers profesionales.

    Fórmula:
    - delta = P_t - P_{t-1}
    - Ganancia U = max(delta, 0), Pérdida D = max(-delta, 0)
    - Inicialización en t = window con la media aritmética de los primeros 'window' cambios.
    - Suavizado recursivo: U_t = (U_{t-1} * (N - 1) + U_t) / N, D_t = (D_{t-1} * (N - 1) + D_t) / N
    - RS = U_t / D_t
    - RSI = 100 - (100 / (1 + RS))

    Args:
        series: Serie o secuencia de precios.
        window: Periodo de cálculo del RSI (por defecto 14).

    Returns:
        pd.Series con valores acotados entre 0.0 y 100.0.
    """
    s = _to_series(series)
    if window <= 0:
        raise ValueError("El tamaño de la ventana (window) debe ser un entero positivo mayor que cero.")
    
    rsi_series = pd.Series(np.nan, index=s.index, dtype=float, name=f"rsi_{window}")
    n = len(s)
    if n <= window:
        return rsi_series

    diff = s.diff()
    gain = diff.clip(lower=0.0)
    loss = (-diff).clip(lower=0.0)

    # Primer promedio simple sobre los primeros 'window' cambios (índices 1 a window)
    first_avg_gain = gain.iloc[1 : window + 1].mean()
    first_avg_loss = loss.iloc[1 : window + 1].mean()

    avg_gain = np.full(n, np.nan, dtype=float)
    avg_loss = np.full(n, np.nan, dtype=float)

    avg_gain[window] = first_avg_gain
    avg_loss[window] = first_avg_loss

    # Recursión de Wilder
    alpha_inv = float(window - 1)
    gain_vals = gain.to_numpy()
    loss_vals = loss.to_numpy()

    for i in range(window + 1, n):
        avg_gain[i] = (avg_gain[i - 1] * alpha_inv + gain_vals[i]) / window
        avg_loss[i] = (avg_loss[i - 1] * alpha_inv + loss_vals[i]) / window

    # Cálculo del RSI
    rsi_vals = np.full(n, np.nan, dtype=float)
    for i in range(window, n):
        ag = avg_gain[i]
        al = avg_loss[i]
        if np.isnan(ag) or np.isnan(al):
            continue
        if al == 0.0:
            if ag == 0.0:
                rsi_vals[i] = 50.0
            else:
                rsi_vals[i] = 100.0
        elif ag == 0.0:
            rsi_vals[i] = 0.0
        else:
            rs = ag / al
            rsi_vals[i] = 100.0 - (100.0 / (1.0 + rs))

    rsi_series.iloc[:] = rsi_vals
    return rsi_series


def calculate_volatility(
    series: Union[pd.Series, Sequence[float], np.ndarray],
    window: int = 30,
    annualize: bool = True,
) -> pd.Series:
    """
    Calcula la volatilidad móvil histórica a partir de rendimientos logarítmicos diarios.
    
    Fórmula:
    - r_t = ln(P_t / P_{t-1})
    - std = rolling_std(r_t, ddof=1)
    - Si annualize=True: std * sqrt(252)

    Args:
        series: Serie o secuencia de precios.
        window: Ventana de cálculo (por defecto 30 sesiones).
        annualize: Si es True, multiplica por sqrt(252) (252 días hábiles anuales).

    Returns:
        pd.Series con la volatilidad (en tanto por uno, ej. 0.2713 para 27.13%).
    """
    s = _to_series(series)
    if window <= 0:
        raise ValueError("El tamaño de la ventana (window) debe ser un entero positivo mayor que cero.")
    if len(s) < 2:
        return pd.Series(np.nan, index=s.index, dtype=float, name=f"volatility_{window}d")

    # Rendimientos logarítmicos
    ret = np.log(s / s.shift(1))
    min_periods = min(2, window)
    std_series = ret.rolling(window=window, min_periods=min_periods).std(ddof=1)

    factor = np.sqrt(252.0) if annualize else 1.0
    vol = std_series * factor
    vol.name = f"volatility_{window}d" if annualize else f"volatility_{window}d_daily"
    return vol


def calculate_drawdown(
    series: Union[pd.Series, Sequence[float], np.ndarray],
    as_pct: bool = True,
) -> Tuple[pd.Series, float]:
    """
    Calcula la serie de drawdown y el máximo drawdown (MDD) acumulado desde máximos históricos.

    Fórmula:
    - Peak_t = max_{tau <= t} P_tau
    - Drawdown_t = (P_t - Peak_t) / Peak_t
    - Si as_pct=True, expresado en porcentaje (ej. -1.7391 para -1.7391%).

    Args:
        series: Serie o secuencia de precios.
        as_pct: Si es True, multiplica por 100.0.

    Returns:
        Tupla (drawdown_series, max_drawdown_float).
        max_drawdown_float es el valor mínimo (más negativo) de la serie.
    """
    s = _to_series(series)
    if len(s) == 0:
        empty_s = pd.Series(dtype=float, name="drawdown_pct" if as_pct else "drawdown")
        return empty_s, 0.0

    peak = s.cummax()
    # Evitar división por cero
    drawdown = (s - peak) / peak.replace(0.0, np.nan)
    drawdown = drawdown.fillna(0.0)

    if as_pct:
        drawdown = drawdown * 100.0
        drawdown.name = "drawdown_pct"
    else:
        drawdown.name = "drawdown"

    max_dd = float(drawdown.min())
    return drawdown, max_dd


def add_all_indicators(df_prices: pd.DataFrame) -> pd.DataFrame:
    """
    Enriquece un DataFrame de precios históricos con los indicadores técnicos requeridos:
    - sma_20: Media móvil simple de 20 sesiones.
    - sma_50: Media móvil simple de 50 sesiones.
    - ema_20: Media móvil exponencial de 20 sesiones.
    - rsi_14: Índice de fuerza relativa Wilder de 14 sesiones.
    - volatility_30d: Volatilidad anualizada a 30 sesiones.
    - drawdown_pct: Serie de drawdown en porcentaje desde máximos.

    Args:
        df_prices: DataFrame con una columna de precios ('close', 'Close', 'adj_close', etc.).

    Returns:
        Copia del DataFrame enriquecido con las nuevas columnas calculadas.
    """
    if df_prices is None or df_prices.empty:
        return pd.DataFrame() if df_prices is None else df_prices.copy()

    df = df_prices.copy()

    # Identificar columna de precios de cierre
    candidates = ["close", "Close", "adj_close", "Adj Close", "price", "Price", "valor", "Valor"]
    target_col = None
    for c in candidates:
        if c in df.columns:
            target_col = c
            break

    if target_col is None:
        # Buscar la primera columna numérica
        num_cols = df.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0:
            target_col = num_cols[0]
        else:
            raise ValueError("No se encontró ninguna columna numérica de precios en el DataFrame.")

    prices = df[target_col].astype(float)

    df["sma_20"] = calculate_sma(prices, window=20)
    df["sma_50"] = calculate_sma(prices, window=50)
    df["ema_20"] = calculate_ema(prices, window=20)
    df["rsi_14"] = calculate_rsi(prices, window=14)
    df["volatility_30d"] = calculate_volatility(prices, window=30, annualize=True)
    dd_series, _ = calculate_drawdown(prices, as_pct=True)
    df["drawdown_pct"] = dd_series

    return df


# Alias de compatibilidad según PROJECT.md
calculate_technical_indicators = add_all_indicators
