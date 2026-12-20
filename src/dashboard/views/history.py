"""
src/dashboard/views/history.py - Vista 6: Análisis Técnico por Activo.
Consulta de precios históricos OHLCV en su divisa nativa ($ USD o € EUR),
selector compacto de indicadores y tabla limpia localizada en español.
"""

from __future__ import annotations

import datetime
from typing import List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.dashboard.copy_helpers import format_friendly_error
from src.dashboard.theme import PALETTE, style_plotly_figure
from src.db.repository import get_connection
from src.ml.universe import get_asset_metadata
from src.portfolio.sql_engine import get_asset_history


def _get_available_tickers(db_path: str) -> List[str]:
    """Obtiene la lista ordenada de símbolos con cotizaciones disponibles en SQLite."""
    try:
        conn = get_connection(db_path)
        cur = conn.execute(
            """
            SELECT DISTINCT ticker FROM daily_prices
            UNION
            SELECT DISTINCT ticker FROM assets
            ORDER BY ticker ASC;
            """
        )
        return [row[0] for row in cur.fetchall() if row[0]]
    except Exception:
        return []


def _resolve_ticker_label_and_currency(ticker: str) -> Tuple[str, str]:
    """Devuelve etiqueta descriptiva y símbolo de divisa nativa para el activo."""
    try:
        meta = get_asset_metadata(ticker)
        curr = "€ EUR" if meta.currency == "EUR" else "$ USD"
        return f"{meta.ticker} — {meta.name} ({curr})", meta.currency
    except Exception:
        is_eu = ticker.upper().endswith((".MC", ".DE", ".PA", ".AS", ".MI"))
        return ticker, ("EUR" if is_eu else "USD")


def render_history_view(db_path: str) -> None:
    """Renderiza el gráfico técnico interactivo e histórico de sesiones del activo elegido."""
    st.title("Análisis Técnico por Activo")
    st.caption(
        "Inspección de velas diarias (OHLCV), medias móviles, fuerza relativa (RSI-14), "
        "volatilidad anualizada y caída desde máximos (drawdown) en la divisa nativa del valor."
    )

    available_tickers = _get_available_tickers(db_path)
    if not available_tickers:
        st.info(
            "Todavía no hay cotizaciones diarias almacenadas en SQLite. "
            "Pulse 'Actualizar cotizaciones de hoy' en la barra lateral o ejecute `python run.py --bootstrap`."
        )
        return

    # Respetar ticker preseleccionado si se saltó desde Selección Próxima Semana
    default_idx = 0
    pre_tkr = st.session_state.get("selected_history_ticker")
    if pre_tkr and pre_tkr in available_tickers:
        default_idx = available_tickers.index(pre_tkr)

    c_ticker, c_dates, c_type = st.columns([1.6, 1.8, 1.1])
    with c_ticker:
        selected_ticker = st.selectbox(
            "Activo:",
            options=available_tickers,
            index=default_idx,
            format_func=lambda t: _resolve_ticker_label_and_currency(t)[0],
        )
        st.session_state["selected_history_ticker"] = selected_ticker

    _, native_curr = _resolve_ticker_label_and_currency(selected_ticker)
    curr_fmt = "%.2f €" if native_curr == "EUR" else "$%.2f"
    price_axis_label = "Precio (€ EUR)" if native_curr == "EUR" else "Precio ($ USD)"

    today = datetime.date.today()
    one_year_ago = today - datetime.timedelta(days=365)

    with c_dates:
        date_range = st.date_input(
            "Intervalo temporal:",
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
        chart_mode = st.radio(
            "Serie principal:",
            options=["Velas (OHLC)", "Cierre diario"],
            horizontal=True,
        )

    # Selector multi-opción sin truncamientos horizontales (sustituye la fila apretada de 6 checkboxes)
    indicator_options = ["SMA 20", "SMA 50", "EMA 20", "RSI 14", "Volatilidad 30d", "Drawdown (%)"]
    default_inds = ["SMA 20", "SMA 50", "RSI 14"]
    if hasattr(st, "pills"):
        active_inds = st.pills(
            "Indicadores superpuestos:",
            options=indicator_options,
            default=default_inds,
            selection_mode="multi",
        ) or []
    else:
        active_inds = st.multiselect(
            "Indicadores superpuestos:",
            options=indicator_options,
            default=default_inds,
        )

    show_sma20 = "SMA 20" in active_inds
    show_sma50 = "SMA 50" in active_inds
    show_ema20 = "EMA 20" in active_inds
    show_rsi = "RSI 14" in active_inds
    show_vol = "Volatilidad 30d" in active_inds
    show_dd = "Drawdown (%)" in active_inds

    try:
        df = get_asset_history(selected_ticker, db_path, start_date=start_date, end_date=end_date)
    except Exception as exc:
        st.error(format_friendly_error(exc, f"la lectura del histórico de {selected_ticker}"))
        return

    if df.empty:
        st.warning(
            f"No hay sesiones registradas para **{selected_ticker}** en el rango seleccionado. "
            "Amplíe las fechas de inicio/fin o actualice las cotizaciones desde el panel lateral."
        )
        return

    rows = 1
    row_heights = [0.65]
    specs = [[{"secondary_y": False}]]

    if show_rsi:
        rows += 1
        row_heights.append(0.20)
        specs.append([{"secondary_y": False}])
    if show_vol or show_dd:
        rows += 1
        row_heights.append(0.20)
        specs.append([{"secondary_y": False}])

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

    if chart_mode == "Velas (OHLC)" and {"open", "high", "low"}.issubset(df.columns):
        fig.add_trace(
            go.Candlestick(
                x=df["date"],
                open=df["open"],
                high=df["high"],
                low=df["low"],
                close=df["close"],
                name=f"{selected_ticker} (OHLC)",
                increasing_line_color=PALETTE["positive"],
                decreasing_line_color=PALETTE["negative"],
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["close"],
                mode="lines",
                name=f"{selected_ticker} Cierre",
                line=dict(color=PALETTE["primary"], width=2.0),
            ),
            row=1,
            col=1,
        )

    if show_sma20 and "sma_20" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["sma_20"], mode="lines", name="SMA 20", line=dict(color=PALETTE["warning"], width=1.4)),
            row=1,
            col=1,
        )
    if show_sma50 and "sma_50" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["sma_50"], mode="lines", name="SMA 50", line=dict(color=PALETTE["primary"], width=1.4)),
            row=1,
            col=1,
        )
    if show_ema20 and "ema_20" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["ema_20"], mode="lines", name="EMA 20", line=dict(color=PALETTE["secondary"], width=1.4, dash="dot")),
            row=1,
            col=1,
        )
    fig.update_yaxes(title_text=price_axis_label, automargin=True, row=1, col=1)

    current_row = 2
    if show_rsi and "rsi_14" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["rsi_14"], mode="lines", name="RSI 14", line=dict(color=PALETTE["secondary"], width=1.5)),
            row=current_row,
            col=1,
        )
        fig.add_hline(y=70, line_dash="dash", line_color="rgba(190, 18, 60, 0.45)", row=current_row, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="rgba(15, 118, 110, 0.45)", row=current_row, col=1)
        fig.update_yaxes(title_text="RSI (14)", range=[0, 100], automargin=True, row=current_row, col=1)
        current_row += 1

    if (show_vol or show_dd) and current_row <= rows:
        if show_vol and "volatility_30d" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["date"],
                    y=df["volatility_30d"] * 100.0,
                    mode="lines",
                    name="Volatilidad 30d (%)",
                    line=dict(color=PALETTE["warning"], width=1.5),
                ),
                row=current_row,
                col=1,
            )
        if show_dd and "drawdown_pct" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["date"],
                    y=df["drawdown_pct"],
                    mode="lines",
                    name="Drawdown (%)",
                    line=dict(color=PALETTE["negative"], width=1.5),
                    fill="tozeroy",
                    fillcolor=PALETTE["negative_fill"],
                ),
                row=current_row,
                col=1,
            )
        fig.update_yaxes(title_text="Riesgo (%)", automargin=True, row=current_row, col=1)

    fig.update_layout(xaxis_rangeslider_visible=False)
    style_plotly_figure(fig, height=560 if rows > 1 else 420, legend_y=1.08)

    st.plotly_chart(fig, use_container_width=True)

    # Tabla limpia localizada sin columnas snake_case ni índice Pandas invertido
    with st.expander(f"Últimas 15 sesiones registradas de {selected_ticker}", expanded=False):
        tail_raw = df.tail(15).iloc[::-1].reset_index(drop=True)
        clean_hist = pd.DataFrame(
            {
                "Fecha": tail_raw["date"],
                "Apertura": pd.to_numeric(tail_raw.get("open"), errors="coerce").round(2),
                "Máximo": pd.to_numeric(tail_raw.get("high"), errors="coerce").round(2),
                "Mínimo": pd.to_numeric(tail_raw.get("low"), errors="coerce").round(2),
                "Cierre": pd.to_numeric(tail_raw.get("close"), errors="coerce").round(2),
                "Volumen": pd.to_numeric(tail_raw.get("volume"), errors="coerce").fillna(0).astype(int),
                "SMA 20": pd.to_numeric(tail_raw.get("sma_20"), errors="coerce").round(2),
                "RSI 14": pd.to_numeric(tail_raw.get("rsi_14"), errors="coerce").round(1),
                "Drawdown (%)": pd.to_numeric(tail_raw.get("drawdown_pct"), errors="coerce").round(2),
            }
        )
        st.dataframe(
            clean_hist,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Apertura": st.column_config.NumberColumn("Apertura", format=curr_fmt),
                "Máximo": st.column_config.NumberColumn("Máximo", format=curr_fmt),
                "Mínimo": st.column_config.NumberColumn("Mínimo", format=curr_fmt),
                "Cierre": st.column_config.NumberColumn("Cierre", format=curr_fmt),
                "Volumen": st.column_config.NumberColumn("Volumen", format="%d"),
                "SMA 20": st.column_config.NumberColumn("SMA 20", format=curr_fmt),
                "RSI 14": st.column_config.NumberColumn("RSI 14", format="%.1f"),
                "Drawdown (%)": st.column_config.NumberColumn("Drawdown (%)", format="%.2f%%"),
            },
        )
