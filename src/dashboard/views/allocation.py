"""
src/dashboard/views/allocation.py - Vista 4: Distribución y Asignación de Activos.

Genera gráficos interactivos tipo dónut (pie) y barras de la exposición patrimonial
en las 4 dimensiones exigidas: por activo (ticker), por país, por sector y por divisa.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.portfolio.sql_engine import get_portfolio_allocation


def render_allocation_view(db_path: str) -> None:
    """
    Renderiza la vista de distribución y diversificación patrimonial.
    
    Args:
        db_path: Ruta a la base de datos SQLite.
    """
    st.subheader("🥧 Distribución y Diversificación de la Cartera")
    st.caption("Desglose porcentual del capital por activo, país de origen, sector económico y divisa de cotización.")

    dimensions = {
        "Por Activo": "asset",
        "Por País": "country",
        "Por Sector": "sector",
        "Por Divisa": "currency",
    }

    tabs = st.tabs(list(dimensions.keys()))

    for tab, (label, dim_key) in zip(tabs, dimensions.items()):
        with tab:
            try:
                df = get_portfolio_allocation(db_path, group_by=dim_key)
            except Exception as e:
                st.error(f"Error al calcular la distribución {label.lower()}: {e}")
                continue

            if df.empty or df["market_value_eur"].sum() <= 0.0001:
                st.info(f"No hay posiciones abiertas para desglosar la distribución {label.lower()}.")
                continue

            c_pie, c_bar = st.columns(2)

            with c_pie:
                fig_pie = px.pie(
                    df,
                    values="market_value_eur",
                    names=dim_key,
                    title=f"Distribución {label} (Dónut)",
                    hole=0.45,
                    template="plotly_white",
                )
                fig_pie.update_traces(
                    textposition="inside",
                    textinfo="percent+label",
                    hovertemplate="%{label}<br>Valor: %{value:,.2f} €<br>Peso: %{percent}<extra></extra>",
                )
                fig_pie.update_layout(
                    margin=dict(l=20, r=20, t=40, b=20),
                    height=380,
                    showlegend=True,
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with c_bar:
                fig_bar = px.bar(
                    df,
                    x=dim_key,
                    y="market_value_eur",
                    color=dim_key,
                    title=f"Exposición en Euros (€) {label}",
                    text_auto=".2s",
                    template="plotly_white",
                )
                fig_bar.update_layout(
                    xaxis_title=label.replace("Por ", ""),
                    yaxis_title="Valor de Mercado en EUR (€)",
                    margin=dict(l=20, r=20, t=40, b=20),
                    height=380,
                    showlegend=False,
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            # Tabla complementaria detallada
            with st.expander(f"Ver desglose numérico {label.lower()}"):
                table_df = df.copy()
                table_df["Valor (€)"] = table_df["market_value_eur"].map(lambda x: f"{x:,.2f} €")
                table_df["Peso (%)"] = table_df["weight_pct"].map(lambda x: f"{x:.2f} %")
                dim_col_name = label.replace("Por ", "")
                table_df = table_df.rename(columns={dim_key: dim_col_name})
                st.dataframe(
                    table_df[[dim_col_name, "Valor (€)", "Peso (%)"]],
                    use_container_width=True,
                    hide_index=True,
                )
