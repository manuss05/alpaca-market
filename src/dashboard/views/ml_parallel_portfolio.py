"""
src/dashboard/views/ml_parallel_portfolio.py - Vista de la Cartera Paralela de Prórroga ML:
Acciones que al llegar el viernes mantienen tendencia y expectativa favorable, conservándose en
un lote aislado sin interferir con el presupuesto de $10,000 USD de la semana siguiente y
estimando dinámicamente cuándo se deben vender, su precio objetivo y su stop dinámico.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.copy_helpers import (
    EXECUTION_MODE_LABELS,
    escape_markdown_dollars,
    fmt_usd,
    humanize_code,
)
from src.dashboard.theme import PALETTE, style_plotly_figure
from src.db.ml_repository import (
    compute_parallel_portfolio_kpis,
    get_parallel_carryover_positions_df,
    get_parallel_surveillance_logs_df,
)


def render_ml_parallel_portfolio_view(db_path: str) -> None:
    """Renderiza la Cartera Paralela de acciones mantenidas tras el viernes y su estimador ML de venta."""
    st.title("Cartera Paralela (Prórroga Post-Viernes)")
    st.caption(
        "Posiciones que al cierre del viernes mantienen impulso sólido y expectativa ML favorable. "
        "Se gestionan por lote exacto de acciones en paralelo —sin restar presupuesto al nuevo simulacro "
        "semanal de $10,000 USD— estimando cada sesión su fecha óptima de venta, precio objetivo y stop dinámico."
    )

    par_df = get_parallel_carryover_positions_df(db_path=db_path)
    kpis = compute_parallel_portfolio_kpis(db_path=db_path)

    # 1. Tarjetas KPI
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric(
            "Abiertas en paralelo",
            f"{kpis['active_holding']}",
            delta=f"Valor: {fmt_usd(kpis['active_market_value_usd'])}",
            help="Lotes actualmente mantenidos más allá de su viernes original.",
        )
    with c2:
        st.metric(
            "Total prorrogadas",
            f"{kpis['total_carried']}",
            delta=f"{kpis['closed_count']} cerradas",
        )
    with c3:
        st.metric(
            "Alpha extra post-viernes",
            fmt_usd(kpis["extra_pnl_vs_friday_usd"], signed=True),
            delta=f"{kpis['avg_extra_return_pct']:+.2f}% medio extra",
            help="Beneficio adicional obtenido por mantener en la Cartera Paralela frente a haber vendido el viernes.",
        )
    with c4:
        st.metric(
            "P&L total lotes paralelos",
            fmt_usd(kpis["total_pnl_usd"], signed=True),
            help="Resultado acumulado desde el precio original de compra del lunes.",
        )
    with c5:
        st.metric(
            "Prórrogas favorables",
            f"{kpis['positive_carry_rate_pct']:.1f}%",
            delta=f"Acierto salida: {kpis['exit_accuracy_pct']:.0f}%",
        )

    st.divider()

    if par_df.empty:
        st.info("Todavía no se ha transferido ninguna posición a la Cartera Paralela tras el cierre de un viernes.")
        return

    # 2. Estimador ML en Vivo para Posiciones Abiertas Hoy
    active_df = par_df[par_df["status"] == "HOLDING_PARALLEL"].copy()
    st.subheader("Estimador ML de Venta — Posiciones Vivas en Cartera Paralela")
    if not active_df.empty:
        act_tbl = pd.DataFrame(
            {
                "Ticker": active_df["ticker"],
                "Semana origen": active_df["origin_week_code"],
                "Modo": active_df["execution_mode"].map(lambda m: humanize_code(m, EXECUTION_MODE_LABELS)),
                "Lote (títulos)": active_df["shares"].map(lambda x: f"{x:,.4f}".rstrip("0").rstrip(".")),
                "Compra lunes": active_df["original_entry_price"].map(fmt_usd),
                "Cierre viernes": active_df["friday_transfer_price"].map(fmt_usd),
                "Precio actual": active_df["current_price"].map(fmt_usd),
                "Extra vs viernes": active_df.apply(
                    lambda r: f"{fmt_usd(r['extra_pnl_vs_friday_usd'], signed=True)} ({r['extra_return_vs_friday_pct']:+.2f}%)",
                    axis=1,
                ),
                "Fecha venta estimada": active_df.apply(
                    lambda r: f"{r['estimated_sell_date']} (~{int(r['estimated_days_to_sell'])} ses.)", axis=1
                ),
                "Precio objetivo ML": active_df["estimated_target_sell_price"].map(fmt_usd),
                "Stop dinámico": active_df["dynamic_trailing_stop_price"].map(fmt_usd),
                "Prob. techo hoy": active_df["ml_sell_now_prob"].map(lambda x: f"{x*100:.0f}%"),
                "Guía actual": active_df["sell_guidance_label"],
            }
        )
        st.dataframe(act_tbl, use_container_width=True, hide_index=True)

        for _, r in active_df.iterrows():
            msg = (
                f"**{r['ticker']}** ({r['asset_name']} · lote aislado de {r['shares']:g} títulos desde `{r['origin_week_code']}`) — "
                f"P&L acumulado: **{fmt_usd(r['total_pnl_usd'], signed=True)} ({r['total_return_pct']:+.2f}%)** · "
                f"{r['sell_guidance_detail']}"
            )
            st.info(escape_markdown_dollars(msg))
    else:
        st.caption("No hay posiciones abiertas en prórroga en este instante; consulte debajo el histórico de prórrogas cerradas.")

    st.divider()

    # 3. Curva Interactiva: Precio vs Objetivo ML vs Trailing Stop Dinámico
    st.subheader("Trayectoria Post-Viernes, Precio Objetivo ML y Stop Dinámico")
    labels = [
        f"{r['ticker']} · Origen {r['origin_week_code']} · {r['status']} · "
        f"Extra vs Vie: {fmt_usd(r['extra_pnl_vs_friday_usd'], signed=True)} · "
        f"Salida/Est.: {r['exit_date'] or r['estimated_sell_date']}"
        for _, r in par_df.iterrows()
    ]
    sel_i = st.selectbox("Posición en Cartera Paralela:", options=list(range(len(labels))), format_func=lambda i: labels[i])
    sel_row = par_df.iloc[int(sel_i)]
    cid = int(sel_row["carry_id"])

    logs_df = get_parallel_surveillance_logs_df(carry_id=cid, db_path=db_path)
    if not logs_df.empty:
        fig = go.Figure()

        hold_p = logs_df[logs_df["phase"].isin(["HOLDING_PARALLEL", "PARALLEL_EXIT"])]
        if not hold_p.empty:
            fig.add_trace(
                go.Scatter(
                    x=hold_p["date"],
                    y=hold_p["close_price"],
                    mode="lines+markers",
                    name="Cotización en Cartera Paralela",
                    line=dict(color=PALETTE["positive"], width=3),
                )
            )
            if hold_p["estimated_target_price"].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=hold_p["date"],
                        y=hold_p["estimated_target_price"],
                        mode="lines",
                        name="Precio Objetivo Estimado ML",
                        line=dict(color=PALETTE["primary"], width=2, dash="dot"),
                    )
                )
            if hold_p["trailing_stop_price"].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=hold_p["date"],
                        y=hold_p["trailing_stop_price"],
                        mode="lines",
                        name="Trailing Stop Dinámico",
                        line=dict(color=PALETTE["warning"], width=2, dash="dash"),
                    )
                )

        ex_p = logs_df[logs_df["phase"] == "PARALLEL_EXIT"]
        if not ex_p.empty:
            ex_r = ex_p.iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=[ex_r["date"]],
                    y=[ex_r["close_price"]],
                    mode="markers+text",
                    name="Venta Automática Paralela",
                    text=["VENTA ML"],
                    textposition="top center",
                    marker=dict(color=PALETTE["negative"], size=13, symbol="star"),
                )
            )

        post_p = logs_df[logs_df["phase"].isin(["PARALLEL_EXIT", "PARALLEL_POST_SALE"])]
        if len(post_p) >= 2:
            fig.add_trace(
                go.Scatter(
                    x=post_p["date"],
                    y=post_p["close_price"],
                    mode="lines+markers",
                    name="Vigilancia Post-Venta Paralela",
                    line=dict(color=PALETTE["secondary"], width=2, dash="dash"),
                )
            )

        fig.add_hline(
            y=float(sel_row["friday_transfer_price"]),
            line_dash="dot",
            line_color=PALETTE["baseline"],
            annotation_text=f"Referencia Viernes ({fmt_usd(sel_row['friday_transfer_price'])})",
        )

        style_plotly_figure(fig, height=380)
        fig.update_yaxes(title_text="Precio ($ USD)")
        fig.update_xaxes(title_text="Sesiones tras el traspaso del viernes")
        st.plotly_chart(fig, use_container_width=True)

    # 4. Libro Histórico Completo de la Cartera Paralela
    st.subheader("Histórico Completo de Lotes Prorrogados")
    hist_tbl = pd.DataFrame(
        {
            "Origen": par_df["origin_week_code"],
            "Ticker": par_df["ticker"],
            "Estado": par_df["status"],
            "Títulos": par_df["shares"].map(lambda x: f"{x:g}"),
            "Compra lunes": par_df.apply(lambda r: f"{r['original_entry_date']} @ {fmt_usd(r['original_entry_price'])}", axis=1),
            "Traspaso viernes": par_df.apply(lambda r: f"{r['friday_transfer_date']} @ {fmt_usd(r['friday_transfer_price'])}", axis=1),
            "Sesiones extra": par_df["days_in_parallel"],
            "Venta / Estimación ML": par_df.apply(
                lambda r: f"Vendida {r['exit_date']} @ {fmt_usd(r['exit_price'])}"
                if pd.notna(r["exit_price"]) and r["exit_price"]
                else f"Est. {r['estimated_sell_date']} (Obj. {fmt_usd(r['estimated_target_sell_price'])})",
                axis=1,
            ),
            "P&L total": par_df.apply(lambda r: f"{fmt_usd(r['total_pnl_usd'], signed=True)} ({r['total_return_pct']:+.2f}%)", axis=1),
            "Extra vs viernes": par_df.apply(
                lambda r: f"{fmt_usd(r['extra_pnl_vs_friday_usd'], signed=True)} ({r['extra_return_vs_friday_pct']:+.2f}%)", axis=1
            ),
            "Señal / Motivo": par_df.apply(lambda r: r["exit_reason_code"] or r["sell_guidance_label"], axis=1),
        }
    )
    st.dataframe(hist_tbl, use_container_width=True, hide_index=True)
