"""
src/dashboard/views/history.py - Vista 3: Consulta Histórica y Análisis Técnico de Activos.

Permite consultar cotizaciones históricas de cualquier activo de la cartera con selector
de rango de fechas, gráficos de velas (candlestick) o líneas, y superposición de indicadores
técnicos matemáticos (SMA 20, SMA 50, EMA 20, RSI 14, Volatilidad 30d y Drawdown).
"""

from __future__ import annotations

import datetime
from typing import List, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.db.repository import get_connection
from src.portfolio.sql_engine import get_asset_history


def _get_available_tickers(db_path: str) -> List[str]:
    """Obtiene la lista consolidada de símbolos bursátiles disponibles en la base de datos."""
    try:
        conn = get_connection(db_path)
        cur = conn.execute(
            """
            SELECT DISTINCT ticker FROM assets
            UNION
            SELECT DISTINCT ticker FROM daily_prices
            ORDER BY ticker ASC;
            """
        )
        return [row[0] for row in cur.fetchall() if row[0]]
    except Exception:
        return []


def render_history_view(db_path: str) -> None:
    """
    Renderiza la vista de análisis técnico y precios históricos por activo.
    
    Args:
        db_path: Ruta a la base de datos SQLite.
    """
    st.subheader("📈 Consulta Histórica y Análisis Técnico")
    st.caption("Gráficos interactivos OHLCV e indicadores técnicos matemáticos deterministas.")

    available_tickers = _get_available_tickers(db_path)

    if not available_tickers:
        st.info("No se han registrado cotizaciones en la base de datos. Cargue una cartera y ejecute la sincronización de mercado.")
        return

    # Controles superiores
    c_ticker, c_dates, c_type = st.columns([1.5, 2, 1])

    with c_ticker:
        selected_ticker = st.selectbox("Seleccionar Activo:", options=available_tickers, index=0)

    # Rango de fechas por defecto (último año o todo)
    today = datetime.date.today()
    one_year_ago = today - datetime.timedelta(days=365)

    with c_dates:
        date_range = st.date_input(
            "Rango de Fechas:",
            value=(one_year_ago, today),
            max_value=today,
        )

    start_date: Optional[str] = None
    end_date: Optional[str] = None
    if isinstance(date_range, (list, tuple)) and len(date_range) > 0:
        start_date = date_range[0].isoformat()
        if len(date_range) > 1:
            end_date = date_range[1].isoformat()

    with c_type:
        chart_mode = st.radio("Tipo de Gráfico:", options=["Velas (OHLC)", "Línea de Cierre"], horizontal=True)

    # Interruptores de Indicadores Técnicos
    st.markdown("**Indicadores Técnicos a Visualizar:**")
    ind_cols = st.columns(6)
    with ind_cols[0]:
        show_sma20 = st.checkbox("SMA 20", value=True)
    with ind_cols[1]:
        show_sma50 = st.checkbox("SMA 50", value=True)
    with ind_cols[2]:
        show_ema20 = st.checkbox("EMA 20", value=False)
    with ind_cols[3]:
        show_rsi = st.checkbox("RSI 14", value=True)
    with ind_cols[4]:
        show_vol = st.checkbox("Volatilidad 30d", value=False)
    with ind_cols[5]:
        show_dd = st.checkbox("Drawdown", value=False)

    try:
        df = get_asset_history(selected_ticker, db_path, start_date=start_date, end_date=end_date)
    except Exception as e:
        st.error(f"Error al obtener histórico para {selected_ticker}: {e}")
        return

    if df.empty:
        st.warning(f"No se encontraron precios para {selected_ticker} en el rango seleccionado.")
        return

    # Construcción de subplots en Plotly si hay osciladores activos
    rows = 1
    row_heights = [0.65]
    specs = [[{"secondary_y": False}]]

    if show_rsi:
        rows += 1
        row_heights.append(0.2)
        specs.append([{"secondary_y": False}])
    if show_vol or show_dd:
        rows += 1
        row_heights.append(0.2)
        specs.append([{"secondary_y": False}])

    # Normalizar alturas relativas
    total_h = sum(row_heights)
    norm_heights = [h / total_h for h in row_heights]

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=norm_heights,
        specs=specs,
    )

    # 1. Gráfico Principal de Precios (Fila 1)
    if chart_mode == "Velas (OHLC)" and "open" in df.columns and "high" in df.columns and "low" in df.columns:
        fig.add_trace(
            go.Candlestick(
                x=df["date"],
                open=df["open"],
                high=df["high"],
                low=df["low"],
                close=df["close"],
                name=f"{selected_ticker} Velas",
                increasing_line_color="#26A69A",
                decreasing_line_color="#EF5350",
            ),
            row=1, col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["close"],
                mode="lines",
                name=f"{selected_ticker} Cierre",
                line=dict(color="#1F77B4", width=2),
            ),
            row=1, col=1,
        )

    # Medias Móviles en Fila 1
    if show_sma20 and "sma_20" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["sma_20"], mode="lines", name="SMA 20", line=dict(color="#FF9800", width=1.5)),
            row=1, col=1,
        )
    if show_sma50 and "sma_50" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["sma_50"], mode="lines", name="SMA 50", line=dict(color="#2196F3", width=1.5)),
            row=1, col=1,
        )
    if show_ema20 and "ema_20" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["ema_20"], mode="lines", name="EMA 20", line=dict(color="#9C27B0", width=1.5, dash="dot")),
            row=1, col=1,
        )

    current_row = 2

    # 2. Oscilador RSI 14
    if show_rsi and "rsi_14" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["rsi_14"], mode="lines", name="RSI (14)", line=dict(color="#673AB7", width=1.5)),
            row=current_row, col=1,
        )
        # Bandas de sobrecompra (70) y sobreventa (30)
        fig.add_hline(y=70, line_dash="dash", line_color="rgba(255, 82, 82, 0.6)", row=current_row, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="rgba(76, 175, 80, 0.6)", row=current_row, col=1)
        fig.update_yaxes(title_text="RSI 14", range=[0, 100], row=current_row, col=1)
        current_row += 1

    # 3. Volatilidad o Drawdown
    if (show_vol or show_dd) and current_row <= rows:
        if show_vol and "volatility_30d" in df.columns:
            fig.add_trace(
                go.Scatter(x=df["date"], y=df["volatility_30d"] * 100.0, mode="lines", name="Volatilidad 30d (%)", line=dict(color="#E91E63", width=1.5)),
                row=current_row, col=1,
            )
        if show_dd and "drawdown_pct" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["date"], y=df["drawdown_pct"], mode="lines", name="Drawdown (%)",
                    line=dict(color="#F44336", width=1.5), fill="tozeroy", fillcolor="rgba(244, 67, 54, 0.2)"
                ),
                row=current_row, col=1,
            )
        fig.update_yaxes(title_text="Riesgo (%)", row=current_row, col=1)

    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=600 if rows > 1 else 450,
    )

    st.plotly_chart(fig, use_container_width=True)

    # Tabla resumen de las últimas sesiones
    with st.expander(f"Ver últimas cotizaciones registradas de {selected_ticker}"):
        tail_df = df.tail(10).iloc[::-1]
        st.dataframe(tail_df, use_container_width=True)
