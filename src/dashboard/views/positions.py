"""
src/dashboard/views/positions.py - Vista 2: Tabla Detallada de Posiciones Actuales.

Muestra la relación de posiciones abiertas con coste medio (divisa local y EUR),
último precio, valor actual de mercado, P&L latente (EUR y %), P&L realizado,
dividendos, comisiones, retorno total y ponderación porcentual en cartera.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.portfolio.sql_engine import get_portfolio_positions


def render_positions_view(db_path: str) -> None:
    """
    Renderiza la tabla detallada de posiciones vivas de la cartera.
    
    Args:
        db_path: Ruta a la base de datos SQLite.
    """
    st.subheader("📋 Posiciones Actuales en Cartera")
    st.caption("Detalle por activo con desglose de coste medio, precios de cierre, plusvalías y pesos.")

    try:
        df = get_portfolio_positions(db_path)
    except Exception as e:
        st.error(f"Error al cargar las posiciones de la cartera: {e}")
        df = pd.DataFrame()

    if df.empty:
        st.info("Actualmente no hay posiciones vivas en la cartera. Puede cargar una cartera en formato Excel desde el menú lateral.")
        return

    # Filtros y controles rápidos
    c_search, c_market, c_sort = st.columns([2, 1, 1])
    with c_search:
        search_query = st.text_input("🔍 Buscar por símbolo o nombre:", value="").strip().lower()
    with c_market:
        markets = ["Todos"] + sorted(list(df["market"].dropna().unique()))
        selected_market = st.selectbox("Mercado:", options=markets)
    with c_sort:
        sort_options = {
            "Mayor Valor (€)": ("market_value_eur", False),
            "Mayor Peso (%)": ("weight_pct", False),
            "Mayor P&L Latente (€)": ("latent_pnl_eur", False),
            "Mayor Retorno Total (€)": ("total_return_eur", False),
            "Símbolo (A-Z)": ("ticker", True),
        }
        selected_sort = st.selectbox("Ordenar por:", options=list(sort_options.keys()))

    # Aplicar filtros
    filtered_df = df.copy()
    if search_query:
        filtered_df = filtered_df[
            filtered_df["ticker"].str.lower().str.contains(search_query, na=False)
            | filtered_df["name"].str.lower().str.contains(search_query, na=False)
        ]
    if selected_market != "Todos":
        filtered_df = filtered_df[filtered_df["market"] == selected_market]

    sort_col, sort_asc = sort_options[selected_sort]
    if sort_col in filtered_df.columns:
        filtered_df = filtered_df.sort_values(by=sort_col, ascending=sort_asc)

    # Métricas resumen de la selección
    total_pos_val = filtered_df["market_value_eur"].sum() if "market_value_eur" in filtered_df.columns else 0.0
    total_latent = filtered_df["latent_pnl_eur"].sum() if "latent_pnl_eur" in filtered_df.columns else 0.0
    st.write(
        f"Mostrando **{len(filtered_df)}** posiciones activas | "
        f"Valor sumado: **{total_pos_val:,.2f} €** | "
        f"P&L Latente: **{total_latent:+,.2f} €**"
    )

    # Preparar DataFrame formateado para presentación visual
    display_df = pd.DataFrame()
    display_df["Símbolo"] = filtered_df["ticker"]
    display_df["Nombre"] = filtered_df["name"]
    display_df["Mercado"] = filtered_df["market"]
    display_df["Divisa"] = filtered_df["currency"]
    display_df["Títulos"] = filtered_df["shares"].map(lambda x: f"{x:,.2f}")
    display_df["Coste Medio (Div)"] = filtered_df["avg_cost_currency"].map(lambda x: f"{x:,.2f}")
    display_df["Coste Medio (€)"] = filtered_df["avg_cost_eur"].map(lambda x: f"{x:,.2f} €")
    display_df["Último Precio"] = filtered_df["last_price_currency"].map(lambda x: f"{x:,.2f}")
    display_df["Último Precio (€)"] = filtered_df["last_price_eur"].map(lambda x: f"{x:,.2f} €")
    display_df["Valor Mercado (€)"] = filtered_df["market_value_eur"].map(lambda x: f"{x:,.2f} €")
    display_df["P&L Latente (€)"] = filtered_df["latent_pnl_eur"].map(lambda x: f"{x:+,.2f} €")
    display_df["P&L Latente (%)"] = filtered_df["latent_pnl_pct"].map(lambda x: f"{x:+.2f} %")
    display_df["P&L Realizado (€)"] = filtered_df["realized_pnl_eur"].map(lambda x: f"{x:+,.2f} €")
    display_df["Dividendos (€)"] = filtered_df["dividends_eur"].map(lambda x: f"{x:,.2f} €")
    display_df["Comisiones (€)"] = filtered_df["fees_eur"].map(lambda x: f"{x:,.2f} €")
    display_df["Retorno Total (€)"] = filtered_df["total_return_eur"].map(lambda x: f"{x:+,.2f} €")
    display_df["Rentabilidad (%)"] = filtered_df["total_return_pct"].map(lambda x: f"{x:+.2f} %")
    display_df["Peso (%)"] = filtered_df["weight_pct"].map(lambda x: f"{x:.2f} %")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )
