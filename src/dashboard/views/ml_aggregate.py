"""
src/dashboard/views/ml_aggregate.py - Vista 1: Visión Conjunto (Pruebas Semanales).
Rendimiento consolidado de los experimentos semanales ($10,000 USD, máx. 5 activos) y auditoría de salidas ML.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.copy_helpers import (
    EXECUTION_MODE_LABELS,
    EXIT_VERDICT_LABELS,
    TRIAL_STATUS_LABELS,
    fmt_usd,
    format_friendly_error,
    humanize_code,
)
from src.dashboard.theme import PALETTE, VERDICT_COLORS, style_plotly_figure
from src.db.ml_repository import (
    compute_aggregate_trials_kpis,
    get_all_weekly_trials_df,
    get_trial_positions_df,
)
from src.ml.weekly_engine import WeeklyMLExperimentEngine


def render_ml_aggregate_view(db_path: str) -> None:
    """Renderiza el resumen consolidado de todas las pruebas semanales y acceso directo al detalle."""
    st.title("Visión Conjunto (Pruebas Semanales)")
    st.caption(
        "Comparativa acumulada de la política de venta automática ML frente a mantener las posiciones "
        "hasta el cierre del viernes (presupuesto de $10,000 USD simulados por semana, hasta 5 activos)."
    )

    trials_df = get_all_weekly_trials_df(db_path)
    positions_df = get_trial_positions_df(db_path=db_path)
    kpis = compute_aggregate_trials_kpis(db_path)

    if trials_df.empty:
        st.info(
            "Todavía no hay pruebas semanales registradas en la base de datos local. "
            "Puede inicializar el historial walk-forward y entrenar los modelos ML ahora mismo "
            "o ejecutar `python run.py --bootstrap` desde la terminal."
        )
        if st.button("Inicializar historial y entrenar modelos ML", type="primary"):
            with st.spinner("Generando pruebas históricas walk-forward y entrenando modelos..."):
                try:
                    engine = WeeklyMLExperimentEngine(db_path=db_path)
                    engine.run_walk_forward_weekly_trials(num_weeks=8, budget_usd=10000.0, max_assets=5, min_assets=3)
                    engine.train_production_models_and_recommendations(fetch_external_expectations=False, fast_mode=True)
                    st.rerun()
                except Exception as exc:
                    st.error(format_friendly_error(exc, "la inicialización del laboratorio ML"))
        return

    # 1. Indicadores clave con semántica cromática estricta (verde/rojo solo para ganancias/pérdidas reales)
    st.markdown("## Rendimiento consolidado")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "P&L Neto Venta ML",
            fmt_usd(kpis["cumulative_pnl_usd"], signed=True),
            delta=f"{kpis['avg_weekly_return_pct']:+.2f}% media semanal",
            delta_color="normal",
            help="Resultado neto acumulado aplicando las salidas automáticas del modelo ML.",
        )
    with c2:
        st.metric(
            "Alpha Salida ML",
            fmt_usd(kpis["ml_exit_alpha_usd"], signed=True),
            delta=f"Pasivo viernes: {fmt_usd(kpis['cumulative_hold_pnl_usd'], signed=True)}",
            delta_color="off",
            help="Diferencia en dólares frente a haber mantenido todas las posiciones hasta el cierre del viernes.",
        )
    with c3:
        st.metric(
            "Acierto Post-Venta",
            f"{kpis['exit_accuracy_pct']:.1f}%",
            delta=f"Eficiencia {kpis['avg_exit_efficiency_pct']:.0f}% del rango",
            delta_color="off",
            help="Porcentaje de ventas confirmadas como óptimas o protectoras tras vigilar el activo los días posteriores.",
        )
    with c4:
        st.metric(
            "Pruebas Auditadas",
            f"{kpis['total_trials']}",
            delta=f"{kpis['completed_trials']} cerradas · {kpis['active_trials']} en curso",
            delta_color="off",
            help="Total de semanas experimentales registradas (lunes a viernes).",
        )

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.metric(
            "Semanas en Positivo",
            f"{kpis['trial_win_rate_pct']:.1f}%",
            help="Porcentaje de semanas cerradas con beneficio neto positivo.",
        )
    with c6:
        st.metric(
            "Operaciones Ganadoras",
            f"{kpis['trade_win_rate_pct']:.1f}%",
            delta=f"{kpis['total_trades']} posiciones totales",
            delta_color="off",
        )
    with c7:
        st.metric(
            "Caída Evitada Media",
            f"{kpis['avg_avoided_drawdown_pct']:.2f}%",
            help="Retroceso posterior medio que se evitó tras ejecutar la venta automática.",
        )
    with c8:
        st.metric(
            "Ratio de Sharpe (Anual.)",
            f"{kpis['sharpe_weekly_annualized']:.2f}",
            help="Retorno ajustado al riesgo anualizado a partir de los rendimientos semanales.",
        )

    st.divider()

    # 2. Evolución acumulada y desglose de veredictos post-venta
    completed_df = trials_df[trials_df["status"] == "COMPLETED"].sort_values("monday_date").copy()
    plot_df = completed_df if not completed_df.empty else trials_df.sort_values("monday_date").copy()

    col_chart1, col_chart2 = st.columns([1.85, 1.15])
    with col_chart1:
        st.markdown("## Curva acumulada: Venta ML frente a cierre del viernes")
        if not plot_df.empty:
            plot_df["cum_ml_pnl"] = plot_df["realized_pnl_usd"].cumsum()
            plot_df["cum_hold_pnl"] = plot_df["hold_to_friday_pnl_usd"].cumsum()

            fig_cum = go.Figure()
            fig_cum.add_trace(
                go.Scatter(
                    x=plot_df["week_code"],
                    y=plot_df["cum_hold_pnl"],
                    mode="lines+markers",
                    name="Mantener hasta viernes ($)",
                    line=dict(color=PALETTE["baseline"], width=1.8, dash="dash"),
                )
            )
            fig_cum.add_trace(
                go.Scatter(
                    x=plot_df["week_code"],
                    y=plot_df["cum_ml_pnl"],
                    mode="lines+markers",
                    name="Venta automática ML ($)",
                    line=dict(color=PALETTE["positive"], width=2.4),
                    fill="tonexty",
                    fillcolor=PALETTE["positive_fill"],
                )
            )
            fig_cum.update_xaxes(title_text="Semana ISO")
            fig_cum.update_yaxes(title_text="P&L acumulado ($ USD)")
            style_plotly_figure(fig_cum, height=340)
            st.plotly_chart(fig_cum, use_container_width=True)

    with col_chart2:
        st.markdown("## Veredictos de vigilancia post-venta")
        if not positions_df.empty and "exit_verdict_label" in positions_df.columns:
            raw_counts = positions_df["exit_verdict_label"].fillna("ABIERTA").value_counts().reset_index()
            raw_counts.columns = ["code", "conteo"]
            total_pos = max(1, int(raw_counts["conteo"].sum()))
            raw_counts["etiqueta"] = raw_counts["code"].map(lambda c: humanize_code(c, EXIT_VERDICT_LABELS))
            raw_counts["pct"] = (raw_counts["conteo"] / total_pos) * 100.0
            raw_counts = raw_counts.iloc[::-1]

            fig_verdict = go.Figure(
                go.Bar(
                    x=raw_counts["conteo"],
                    y=raw_counts["etiqueta"],
                    orientation="h",
                    text=[f"{int(c)} ({p:.0f}%)" for c, p in zip(raw_counts["conteo"], raw_counts["pct"])],
                    textposition="auto",
                    marker_color=[VERDICT_COLORS.get(c, PALETTE["baseline"]) for c in raw_counts["code"]],
                )
            )
            fig_verdict.update_xaxes(title_text="Número de posiciones")
            style_plotly_figure(fig_verdict, height=340, show_legend=False, hovermode="y")
            st.plotly_chart(fig_verdict, use_container_width=True)

    # 3. Resultado semana a semana
    if not plot_df.empty:
        st.markdown("## Resultado neto por semana ($10,000 USD por prueba)")
        fig_bars = go.Figure()
        fig_bars.add_trace(
            go.Bar(
                x=plot_df["week_code"],
                y=plot_df["realized_pnl_usd"],
                name="P&L Venta ML ($)",
                marker_color=[PALETTE["positive"] if v >= 0 else PALETTE["negative"] for v in plot_df["realized_pnl_usd"]],
            )
        )
        fig_bars.add_trace(
            go.Scatter(
                x=plot_df["week_code"],
                y=plot_df["hold_to_friday_pnl_usd"],
                mode="markers+lines",
                name="P&L Cierre Viernes ($)",
                line=dict(color=PALETTE["baseline"], width=1.5, dash="dot"),
            )
        )
        fig_bars.update_yaxes(title_text="P&L semanal ($ USD)")
        style_plotly_figure(fig_bars, height=280, legend_y=1.14)
        st.plotly_chart(fig_bars, use_container_width=True)

    # 4. Registro histórico con columnas numéricas reales y clic directo a inspección de semana
    st.markdown("## Registro histórico de pruebas semanales")
    st.caption("Ordene por cualquier columna numérica o seleccione una fila para abrir su inspección post-venta.")

    mode_codes = sorted(trials_df["execution_mode"].dropna().unique().tolist())
    mode_options = ["Todos"] + mode_codes

    f_col1, f_col2 = st.columns([1, 2])
    with f_col1:
        mode_filter = st.selectbox(
            "Modo de ejecución:",
            options=mode_options,
            format_func=lambda m: "Todos los modos" if m == "Todos" else humanize_code(m, EXECUTION_MODE_LABELS),
        )
    with f_col2:
        tkr_query = st.text_input(
            "Buscar por ticker incluido en la semana:",
            value="",
            placeholder="Ej.: NVDA, AAPL, SPY",
        ).strip().upper()

    disp = trials_df.sort_values("monday_date", ascending=False).reset_index(drop=True)
    if mode_filter != "Todos":
        disp = disp[disp["execution_mode"] == mode_filter].reset_index(drop=True)
    if tkr_query:
        disp = disp[disp["tickers_bought"].str.upper().str.contains(tkr_query, na=False)].reset_index(drop=True)

    clean_tbl = pd.DataFrame(
        {
            "Semana": disp["week_code"],
            "Ventana": disp["monday_date"].astype(str) + " → " + disp["friday_date"].astype(str),
            "Modo": disp["execution_mode"].map(lambda c: humanize_code(c, EXECUTION_MODE_LABELS)),
            "Estado": disp["status"].map(lambda c: humanize_code(c, TRIAL_STATUS_LABELS)),
            "Cartera seleccionada": disp["tickers_bought"],
            "Invertido ($)": disp["invested_usd"].astype(float).round(2),
            "P&L ML ($)": disp["realized_pnl_usd"].astype(float).round(2),
            "Retorno (%)": disp["total_return_pct"].astype(float).round(2),
            "Alpha vs Viernes ($)": disp["ml_exit_alpha_usd"].astype(float).round(2),
            "Acierto salidas (%)": disp["exit_accuracy_pct"].astype(float).round(0),
        }
    )

    event = st.dataframe(
        clean_tbl,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "Invertido ($)": st.column_config.NumberColumn("Invertido ($)", format="$%.2f"),
            "P&L ML ($)": st.column_config.NumberColumn("P&L ML ($)", format="$%.2f"),
            "Retorno (%)": st.column_config.NumberColumn("Retorno (%)", format="%+.2f%%"),
            "Alpha vs Viernes ($)": st.column_config.NumberColumn(
                "Alpha vs Viernes ($)",
                format="$%.2f",
                help="Beneficio adicional obtenido al vender con el modelo ML respecto al cierre del viernes.",
            ),
            "Acierto salidas (%)": st.column_config.NumberColumn("Acierto salidas (%)", format="%.0f%%"),
        },
    )

    selected_rows = event.selection.rows if event and hasattr(event, "selection") else []
    if selected_rows:
        chosen_week = str(disp.iloc[int(selected_rows[0])]["week_code"])
        c_jump_info, c_jump_btn = st.columns([3, 1.4])
        with c_jump_info:
            st.info(f"Semana seleccionada: **{chosen_week}** ({disp.iloc[int(selected_rows[0])]['tickers_bought']}).")
        with c_jump_btn:
            if st.button(f"Inspeccionar {chosen_week} →", type="primary", use_container_width=True):
                st.session_state["selected_trial_week_code"] = chosen_week
                st.session_state["pending_nav_view"] = "Inspección por Prueba y Vigilancia"
                st.rerun()
