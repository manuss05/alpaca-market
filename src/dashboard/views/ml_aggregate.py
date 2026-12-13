"""
src/dashboard/views/ml_aggregate.py - Vista Conjunto: Rendimiento consolidado de todas
las pruebas semanales aleatorias (Lun-Vie, $10,000, máx 5 activos) y auditoría global de ventas ML.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.db.ml_repository import (
    compute_aggregate_trials_kpis,
    get_all_weekly_trials_df,
    get_trial_positions_df,
)


def render_ml_aggregate_view(db_path: str) -> None:
    """Renderiza el dashboard global del conjunto de todas las pruebas semanales."""
    st.subheader("🌐 Visión Conjunto — Todas las Pruebas Semanales de Machine Learning")
    st.caption(
        "Evaluación agregada de experimentos semanales (1 prueba/semana, Lun–Vie, máx. 5 acciones/ETFs populares, "
        "10.000 $ simulados por prueba) comparando la Venta Automática ML frente a mantener hasta el viernes."
    )

    trials_df = get_all_weekly_trials_df(db_path)
    positions_df = get_trial_positions_df(db_path=db_path)
    kpis = compute_aggregate_trials_kpis(db_path)

    if trials_df.empty:
        st.info(
            "Aún no hay pruebas semanales registradas en la base de datos. "
            "Ejecute `python scripts/run_weekly_cycle.py --bootstrap` o pulse el botón de inicialización en la barra lateral."
        )
        return

    # 1. KPIs Principales del Conjunto
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "Pruebas Semanales",
            f"{kpis['total_trials']}",
            delta=f"{kpis['completed_trials']} cerradas / {kpis['active_trials']} activa",
            help="Total de experimentos semanales (Lun–Vie) registrados.",
        )
    with c2:
        st.metric(
            "P&L Neto Acumulado (ML)",
            f"${kpis['cumulative_pnl_usd']:+,.2f}",
            delta=f"{kpis['avg_weekly_return_pct']:+.2f}% media/sem",
            help="Beneficio neto total obtenido con salidas automáticas guiadas por ML.",
        )
    with c3:
        st.metric(
            "Alpha de Venta Automática ML",
            f"${kpis['ml_exit_alpha_usd']:+,.2f}",
            delta=f"vs ${kpis['cumulative_hold_pnl_usd']:+,.2f} hold viernes",
            help="Dinero extra ganado o pérdidas evitadas al vender en el momento óptimo frente a esperar siempre al cierre del viernes.",
        )
    with c4:
        st.metric(
            "Acierto en Momento de Venta",
            f"{kpis['exit_accuracy_pct']:.1f}%",
            delta=f"Eficiencia {kpis['avg_exit_efficiency_pct']:.0f}% rango",
            help="Porcentaje de ventas automáticas confirmadas como acertadas tras vigilar el precio posterior de la acción.",
        )

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.metric("Semanas Ganadoras", f"{kpis['trial_win_rate_pct']:.1f}%")
    with c6:
        st.metric("Operaciones Ganadoras", f"{kpis['trade_win_rate_pct']:.1f}%", delta=f"{kpis['total_trades']} compras")
    with c7:
        st.metric("Caída Media Evitada Post-Venta", f"-{kpis['avg_avoided_drawdown_pct']:.2f}%")
    with c8:
        st.metric("Sharpe Semanal Anualizado", f"{kpis['sharpe_weekly_annualized']:.2f}")

    st.markdown("---")

    # 2. Curva Acumulada de Beneficios: Venta Automática ML vs Mantener a Viernes
    completed_df = trials_df[trials_df["status"] == "COMPLETED"].sort_values("monday_date").copy()
    plot_df = completed_df if not completed_df.empty else trials_df.sort_values("monday_date").copy()

    col_chart1, col_chart2 = st.columns([2, 1])
    with col_chart1:
        st.markdown("#### 📈 Evolución Acumulada: Venta Automática ML vs Mantener hasta Viernes")
        if not plot_df.empty:
            plot_df["cum_ml_pnl"] = plot_df["realized_pnl_usd"].cumsum()
            plot_df["cum_hold_pnl"] = plot_df["hold_to_friday_pnl_usd"].cumsum()

            fig_cum = go.Figure()
            fig_cum.add_trace(
                go.Scatter(
                    x=plot_df["week_code"],
                    y=plot_df["cum_hold_pnl"],
                    mode="lines+markers",
                    name="Pasivo: Mantener hasta Viernes ($)",
                    line=dict(color="#94A3B8", width=2, dash="dash"),
                )
            )
            fig_cum.add_trace(
                go.Scatter(
                    x=plot_df["week_code"],
                    y=plot_df["cum_ml_pnl"],
                    mode="lines+markers",
                    name="Activo: Venta Automática ML ($)",
                    line=dict(color="#0F766E", width=3),
                    fill="tonexty",
                    fillcolor="rgba(15, 118, 110, 0.12)",
                )
            )
            fig_cum.update_layout(
                template="plotly_white",
                hovermode="x unified",
                height=370,
                margin=dict(l=20, r=20, t=20, b=20),
                legend=dict(orientation="h", y=1.08, x=0),
                xaxis_title="Semana ISO (Lun–Vie)",
                yaxis_title="P&L Acumulado ($ USD)",
            )
            st.plotly_chart(fig_cum, use_container_width=True)

    with col_chart2:
        st.markdown("#### 👁️ Auditoría Post-Venta")
        if not positions_df.empty and "exit_verdict_label" in positions_df.columns:
            vc = positions_df["exit_verdict_label"].fillna("ABIERTA").value_counts().reset_index()
            vc.columns = ["veredicto", "conteo"]
            color_map = {
                "ACERTADO_OPTIMO": "#10B981",
                "ACERTADO_PROTECCION": "#0EA5E9",
                "PREMATURO": "#F59E0B",
                "TARDIO": "#EF4444",
                "EN_VIGILANCIA": "#8B5CF6",
                "ABIERTA": "#64748B",
            }
            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=vc["veredicto"],
                        values=vc["conteo"],
                        hole=0.48,
                        marker=dict(colors=[color_map.get(v, "#64748B") for v in vc["veredicto"]]),
                    )
                ]
            )
            fig_pie.update_layout(
                template="plotly_white",
                height=370,
                margin=dict(l=10, r=10, t=20, b=20),
                legend=dict(orientation="h", y=-0.12),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

    # 3. Gráfico de Barras por Semana Individual
    if not plot_df.empty:
        st.markdown("#### 📊 Resultado Semana a Semana ($10.000 por prueba)")
        fig_bars = go.Figure()
        fig_bars.add_trace(
            go.Bar(
                x=plot_df["week_code"],
                y=plot_df["realized_pnl_usd"],
                name="P&L Auto-Venta ML ($)",
                marker_color=["#10B981" if v >= 0 else "#EF4444" for v in plot_df["realized_pnl_usd"]],
            )
        )
        fig_bars.add_trace(
            go.Scatter(
                x=plot_df["week_code"],
                y=plot_df["hold_to_friday_pnl_usd"],
                mode="markers+lines",
                name="P&L Cierre Viernes ($)",
                line=dict(color="#334155", width=1.5, dash="dot"),
            )
        )
        fig_bars.update_layout(
            template="plotly_white",
            height=300,
            margin=dict(l=20, r=20, t=15, b=20),
            hovermode="x unified",
            yaxis_title="P&L Semanal ($ USD)",
        )
        st.plotly_chart(fig_bars, use_container_width=True)

    # 4. Tabla Cómoda de Todas las Pruebas Semanales
    st.markdown("#### 📋 Registro Histórico de Pruebas Semanales")
    f_col1, f_col2 = st.columns([1, 2])
    with f_col1:
        mode_filter = st.selectbox(
            "Filtrar por modo:",
            options=["Todos"] + sorted(trials_df["execution_mode"].dropna().unique().tolist()),
        )
    with f_col2:
        tkr_query = st.text_input("Filtrar por ticker comprado (ej. NVDA, SPY, AAPL):", value="").strip().upper()

    disp = trials_df.sort_values("monday_date", ascending=False).copy()
    if mode_filter != "Todos":
        disp = disp[disp["execution_mode"] == mode_filter]
    if tkr_query:
        disp = disp[disp["tickers_bought"].str.upper().str.contains(tkr_query, na=False)]

    clean_tbl = pd.DataFrame(
        {
            "Semana": disp["week_code"],
            "Lunes": disp["monday_date"],
            "Viernes": disp["friday_date"],
            "Modo": disp["execution_mode"],
            "Estado": disp["status"],
            "Nº Activos": disp["num_assets"],
            "Acciones / ETFs Comprados": disp["tickers_bought"],
            "Invertido ($)": disp["invested_usd"].map(lambda x: f"${x:,.2f}"),
            "P&L Auto-Venta ($)": disp["realized_pnl_usd"].map(lambda x: f"${x:+,.2f}"),
            "Retorno (%)": disp["total_return_pct"].map(lambda x: f"{x:+.2f}%"),
            "Alpha ML vs Viernes ($)": disp["ml_exit_alpha_usd"].map(lambda x: f"${x:+,.2f}"),
            "SPY (%)": disp["benchmark_spy_return_pct"].map(lambda x: f"{x:+.2f}%"),
            "Ventas Acertadas": disp.apply(
                lambda r: f"{int(r['exits_acertadas_count'])}/{int(r['num_assets'])} ({r['exit_accuracy_pct']:.0f}%)",
                axis=1,
            ),
        }
    )
    st.dataframe(clean_tbl, use_container_width=True, hide_index=True)
