"""
src/dashboard/views/overview.py - Vista 1: Resumen Ejecutivo y Evolución de Cartera.

Presenta tarjetas de KPIs (Valor Total EUR, Capital Invertido, P&L Total, Rentabilidad Total %,
Rentabilidad Anualizada CAGR y Máximo Drawdown) junto con un gráfico interactivo en Plotly
de la evolución temporal del valor de la cartera en EUR frente al capital invertido.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.portfolio.sql_engine import (
    calculate_portfolio_summary_kpis,
    get_portfolio_evolution,
    get_portfolio_positions,
)


def render_overview_view(db_path: str) -> None:
    """
    Renderiza la vista principal de resumen y evolución del patrimonio.
    
    Args:
        db_path: Ruta a la base de datos SQLite.
    """
    st.subheader("📊 Resumen Ejecutivo y Evolución del Patrimonio")
    st.caption("Visión global consolidada en EUR con conversión de tipos de cambio históricos.")

    try:
        positions_df = get_portfolio_positions(db_path)
    except Exception as e:
        st.warning(f"No se pudieron consultar las posiciones: {e}")
        positions_df = pd.DataFrame()

    try:
        evolution_df = get_portfolio_evolution(db_path)
    except Exception as e:
        st.warning(f"No se pudo consultar la evolución histórica: {e}")
        evolution_df = pd.DataFrame()

    kpis = calculate_portfolio_summary_kpis(positions_df, evolution_df)

    # 1. Fila de KPIs Principales
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            label="Valor Total Cartera (€)",
            value=f"{kpis['total_value_eur']:,.2f} €",
            help="Valoración de mercado actual de todas las posiciones vivas en EUR.",
        )
    with col2:
        st.metric(
            label="Capital Invertido (€)",
            value=f"{kpis['invested_capital_eur']:,.2f} €",
            help="Coste base de adquisición acumulado en EUR de las posiciones vivas.",
        )
    with col3:
        pnl_val = kpis["total_pnl_eur"]
        ret_pct = kpis["total_return_pct"]
        st.metric(
            label="P&L Total Neto (€)",
            value=f"{pnl_val:+,.2f} €",
            delta=f"{ret_pct:+.2f} %",
            help="Beneficio neto total (latente + realizado + dividendos - comisiones).",
        )

    # 2. Fila de Métricas de Rentabilidad
    c4, c5, c6 = st.columns(3)
    with c4:
        st.metric(
            label="Rentabilidad Total",
            value=f"{kpis['total_return_pct']:+.2f} %",
            help="Retorno total relativo frente al capital invertido.",
        )
    with c5:
        st.metric(
            label="Rentabilidad Anualizada (CAGR)",
            value=f"{kpis['annualized_return_pct']:+.2f} %",
            help="Tasa de crecimiento anual compuesta según el histórico disponible.",
        )
    with c6:
        st.metric(
            label="Máximo Drawdown (MDD)",
            value=f"{kpis['max_drawdown_pct']:.2f} %",
            help="Mayor caída porcentual experimentada desde el máximo patrimonial previo.",
        )

    st.markdown("---")

    # 3. Gráfico de Evolución Temporal
    st.markdown("#### 📈 Evolución Histórica del Valor de la Cartera en EUR")
    if not evolution_df.empty and "date" in evolution_df.columns and len(evolution_df) > 1:
        fig = go.Figure()

        # Línea de Capital Invertido
        fig.add_trace(
            go.Scatter(
                x=evolution_df["date"],
                y=evolution_df["invested_capital_eur"],
                mode="lines",
                name="Capital Invertido (€)",
                line=dict(color="#FF7F0E", width=2, dash="dash"),
                hovertemplate="Fecha: %{x}<br>Capital Invertido: %{y:,.2f} €<extra></extra>",
            )
        )

        # Línea de Valor Total de la Cartera
        fig.add_trace(
            go.Scatter(
                x=evolution_df["date"],
                y=evolution_df["total_value_eur"],
                mode="lines",
                name="Valor Total (€)",
                line=dict(color="#1F77B4", width=2.5),
                fill="tonexty" if "invested_capital_eur" in evolution_df.columns else "tozeroy",
                fillcolor="rgba(31, 119, 180, 0.1)",
                hovertemplate="Fecha: %{x}<br>Valor Cartera: %{y:,.2f} €<extra></extra>",
            )
        )

        fig.update_layout(
            template="plotly_white",
            hovermode="x unified",
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(title="Fecha", showgrid=True, gridcolor="#EAEAEA"),
            yaxis=dict(title="Importe en EUR (€)", showgrid=True, gridcolor="#EAEAEA"),
            height=450,
        )

        st.plotly_chart(fig, use_container_width=True)
    elif not evolution_df.empty:
        st.info("Solo se dispone de una fecha de cotización. Se mostrarán curvas continuas a medida que se sincronicen más sesiones de mercado.")
    else:
        st.info("No hay datos históricos registrados para generar el gráfico de evolución patrimonial. Cargue una cartera y sincronice cotizaciones de mercado.")
