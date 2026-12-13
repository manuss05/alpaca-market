"""
src/dashboard/views/ml_trial_detail.py - Vista Por Prueba Individual:
Inspección detallada de una semana concreta (Lun-Vie), compras realizadas, momento de
venta automática ML y curvas de vigilancia post-venta para comprobar si fue acertado.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.db.ml_repository import (
    get_all_weekly_trials_df,
    get_surveillance_logs_df,
    get_trial_positions_df,
)


def render_ml_trial_detail_view(db_path: str) -> None:
    """Renderiza el inspector interactivo de una prueba semanal individual y su vigilancia post-venta."""
    st.subheader("🔬 Inspección por Prueba Semanal & Vigilancia Post-Venta")
    st.caption(
        "Seleccione cualquier prueba semanal para revisar qué acciones/ETFs se compraron aleatoriamente, "
        "cuándo decidió vender automáticamente el modelo ML y qué ocurrió después con la acción."
    )

    trials_df = get_all_weekly_trials_df(db_path)
    if trials_df.empty:
        st.info("No hay pruebas semanales disponibles todavía.")
        return

    trials_sorted = trials_df.sort_values("monday_date", ascending=False).reset_index(drop=True)
    options_labels = [
        f"{r['week_code']} ({r['monday_date']} a {r['friday_date']}) | {r['execution_mode']} | {r['status']} | "
        f"P&L: ${r['realized_pnl_usd']:+,.2f} [{r['tickers_bought']}]"
        for _, r in trials_sorted.iterrows()
    ]
    sel_idx = st.selectbox("📅 Seleccione la Prueba Semanal:", options=range(len(options_labels)), format_func=lambda i: options_labels[i])
    trial = trials_sorted.iloc[int(sel_idx)]
    trial_id = int(trial["trial_id"])

    pos_df = get_trial_positions_df(trial_id=trial_id, db_path=db_path)
    surv_df = get_surveillance_logs_df(trial_id=trial_id, db_path=db_path)

    # 1. Tarjetas de Resumen de la Prueba Seleccionada
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric("Presupuesto / Invertido", f"${trial['invested_usd']:,.2f}", delta=f"de ${trial['budget_usd']:,.0f} máx")
    with k2:
        st.metric("Activos Aleatorios", f"{int(trial['num_assets'])} / 5", delta=str(trial["status"]))
    with k3:
        st.metric("P&L Auto-Venta ML", f"${trial['realized_pnl_usd']:+,.2f}", delta=f"{trial['total_return_pct']:+.2f}%")
    with k4:
        st.metric("Alpha vs Hold Viernes", f"${trial['ml_exit_alpha_usd']:+,.2f}", delta=f"Hold: ${trial['hold_to_friday_pnl_usd']:+,.2f}")
    with k5:
        st.metric(
            "Ventas Acertadas",
            f"{int(trial['exits_acertadas_count'])} / {int(trial['num_assets'])}",
            delta=f"{trial['exit_accuracy_pct']:.0f}% acierto",
        )

    st.markdown("---")

    if pos_df.empty:
        st.warning("Esta prueba no contiene posiciones registradas.")
        return

    # 2. Tabla Detallada de Compras, Ventas Automáticas y Veredicto Post-Venta
    st.markdown(f"#### 🧾 Compras Aleatorias, Ventas Automáticas y Auditoría Post-Venta (`{trial['week_code']}`)")
    tbl = pd.DataFrame(
        {
            "Ticker": pos_df["ticker"],
            "Nombre": pos_df["asset_name"],
            "Tipo": pos_df["asset_type"],
            "Compra (Lun)": pos_df.apply(lambda r: f"{r['entry_date']} @ ${r['entry_price']:.2f}", axis=1),
            "Títulos": pos_df["shares"].map(lambda x: f"{x:,.4f}".rstrip("0").rstrip(".")),
            "Invertido ($)": pos_df["invested_usd"].map(lambda x: f"${x:,.2f}"),
            "Venta Auto ML": pos_df.apply(
                lambda r: f"{r['exit_date']} @ ${r['exit_price']:.2f}" if pd.notna(r["exit_price"]) and r["exit_price"] else "En cartera / Cola",
                axis=1,
            ),
            "Motivo Salida": pos_df["exit_reason_code"].fillna("VIGILANDO"),
            "P&L ($ / %)": pos_df.apply(lambda r: f"${r['realized_pnl_usd']:+,.2f} ({r['realized_return_pct']:+.2f}%)", axis=1),
            "Cierre Viernes": pos_df["friday_close_price"].map(lambda x: f"${x:.2f}" if pd.notna(x) and x else "-"),
            "Máx / Mín Post-Venta": pos_df.apply(
                lambda r: f"${r['post_sale_high_price']:.2f} / ${r['post_sale_low_price']:.2f}"
                if pd.notna(r["post_sale_high_price"]) and r["post_sale_high_price"]
                else "-",
                axis=1,
            ),
            "Eficiencia Rango": pos_df["exit_efficiency_pct"].map(lambda x: f"{x:.0f}%"),
            "¿Fue Acertado?": pos_df["exit_verdict_label"].fillna("ABIERTA"),
        }
    )
    st.dataframe(tbl, use_container_width=True, hide_index=True)

    # 3. Explicación legible de cada auditoría post-venta
    with st.expander("📖 Ver justificación detallada de cada venta y vigilancia post-venta", expanded=True):
        for _, p in pos_df.iterrows():
            badge = "🟢" if str(p.get("exit_verdict_label", "")).startswith("ACERTADO") else (
                "🟡" if p.get("exit_verdict_label") in ("PREMATURO", "TARDIO") else "🔵"
            )
            order_tag = f" | Orden Alpaca Paper: `{p['alpaca_buy_order_id']}` (`{p['alpaca_buy_status']}`)" if p.get("alpaca_buy_order_id") else ""
            st.markdown(
                f"- {badge} **`{p['ticker']}` ({p['asset_name']} — {p['asset_type']})**: "
                f"Comprada a **${p['entry_price']:.2f}** (${p['invested_usd']:,.2f}){order_tag}. "
                f"{p.get('exit_reason_detail') or ''} → **{p.get('exit_audit_summary') or ''}**"
            )

    # 4. Gráfico Interactivo de Tenencia + Vigilancia Post-Venta
    st.markdown("#### 👁️ Curva de Precio: Tenencia → Venta Automática → Vigilancia Post-Venta")
    if not surv_df.empty:
        c_sel, c_info = st.columns([1, 2])
        with c_sel:
            tickers_in_trial = pos_df["ticker"].tolist()
            chosen_tkr = st.selectbox("Seleccione activo para inspeccionar su trayectoria:", options=tickers_in_trial)

        p_row = pos_df[pos_df["ticker"] == chosen_tkr].iloc[0]
        s_tkr = surv_df[surv_df["ticker"] == chosen_tkr].sort_values("date").copy()

        with c_info:
            st.info(
                f"**{chosen_tkr}** | Compra: **${p_row['entry_price']:.2f}** ({p_row['entry_date']}) | "
                f"Venta Auto: **{('$' + format(p_row['exit_price'], '.2f')) if pd.notna(p_row['exit_price']) and p_row['exit_price'] else 'Pendiente'}** "
                f"({p_row['exit_date'] or 'Activa'}) | Veredicto: **{p_row['exit_verdict_label']}**"
            )

        if not s_tkr.empty:
            fig = go.Figure()

            # Tramo en cartera (HOLDING + AUTO_EXIT)
            hold_part = s_tkr[s_tkr["phase"].isin(["HOLDING", "AUTO_EXIT"])]
            if not hold_part.empty:
                fig.add_trace(
                    go.Scatter(
                        x=hold_part["date"],
                        y=hold_part["close_price"],
                        mode="lines+markers",
                        name="En Cartera (Tenencia Activa)",
                        line=dict(color="#0284C7", width=3),
                        marker=dict(size=8),
                    )
                )

            # Punto exacto de Venta Automática
            exit_part = s_tkr[s_tkr["phase"] == "AUTO_EXIT"]
            if not exit_part.empty:
                ex_r = exit_part.iloc[0]
                fig.add_trace(
                    go.Scatter(
                        x=[ex_r["date"]],
                        y=[ex_r["close_price"]],
                        mode="markers+text",
                        name="Venta Automática ML",
                        text=["VENTA ML"],
                        textposition="top center",
                        marker=dict(color="#DC2626", size=14, symbol="star"),
                    )
                )

            # Tramo de Vigilancia Post-Venta (unido desde el punto de venta para continuidad visual)
            watch_part = s_tkr[s_tkr["phase"].isin(["AUTO_EXIT", "POST_SALE_WEEK", "POST_TRIAL_WATCH"])]
            if len(watch_part) >= 2:
                fig.add_trace(
                    go.Scatter(
                        x=watch_part["date"],
                        y=watch_part["close_price"],
                        mode="lines+markers",
                        name="Vigilancia Post-Venta (¿Fue acertado?)",
                        line=dict(color="#9333EA", width=2.5, dash="dash"),
                        marker=dict(size=7, symbol="diamond"),
                    )
                )

            # Línea horizontal de referencia del precio de venta
            if pd.notna(p_row.get("exit_price")) and p_row.get("exit_price"):
                fig.add_hline(
                    y=float(p_row["exit_price"]),
                    line_dash="dot",
                    line_color="#DC2626",
                    annotation_text=f"Precio Venta (${float(p_row['exit_price']):.2f})",
                    annotation_position="bottom right",
                )

            fig.add_hline(
                y=float(p_row["entry_price"]),
                line_dash="dot",
                line_color="#16A34A",
                annotation_text=f"Precio Compra (${float(p_row['entry_price']):.2f})",
                annotation_position="top left",
            )

            fig.update_layout(
                template="plotly_white",
                height=400,
                hovermode="x unified",
                margin=dict(l=20, r=20, t=25, b=20),
                xaxis_title="Fecha (Tenencia Lun–Vie + Vigilancia Posterior)",
                yaxis_title="Precio ($ USD)",
                legend=dict(orientation="h", y=1.08, x=0),
            )
            st.plotly_chart(fig, use_container_width=True)
