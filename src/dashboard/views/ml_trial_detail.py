"""
src/dashboard/views/ml_trial_detail.py - Vista 2: Inspección por Prueba y Vigilancia.
Detalle de compras semanales ($10,000 USD), momento exacto de salida ML y curva contrafactual post-venta.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.copy_helpers import (
    ASSET_TYPE_LABELS,
    EXECUTION_MODE_LABELS,
    EXIT_REASON_LABELS,
    EXIT_VERDICT_LABELS,
    TRIAL_STATUS_LABELS,
    escape_markdown_dollars,
    fmt_usd,
    humanize_code,
)
from src.dashboard.theme import PALETTE, style_plotly_figure
from src.db.ml_repository import (
    get_all_weekly_trials_df,
    get_surveillance_logs_df,
    get_trial_positions_df,
)


def render_ml_trial_detail_view(db_path: str) -> None:
    """Renderiza el inspector de una semana individual con auditoría y curvas post-venta."""
    st.title("Inspección por Prueba y Vigilancia")
    st.caption(
        "Revise las posiciones abiertas el lunes, el motivo exacto de cada venta automática ML "
        "y la trayectoria posterior de la cotización para verificar si el momento de salida fue óptimo."
    )

    trials_df = get_all_weekly_trials_df(db_path)
    if trials_df.empty:
        st.info(
            "No hay pruebas semanales registradas todavía. "
            "Inicie el historial desde 'Visión Conjunto (Pruebas Semanales)' o ejecute `python run.py --bootstrap`."
        )
        return

    trials_sorted = trials_df.sort_values("monday_date", ascending=False).reset_index(drop=True)

    # Preselección si el usuario saltó desde una fila de Visión Conjunto
    default_idx = 0
    preselected_week = st.session_state.get("selected_trial_week_code")
    if preselected_week:
        matches = trials_sorted.index[trials_sorted["week_code"] == preselected_week].tolist()
        if matches:
            default_idx = int(matches[0])

    options_labels = [
        f"{r['week_code']} · {r['monday_date']} a {r['friday_date']} · "
        f"{humanize_code(r['status'], TRIAL_STATUS_LABELS)} · {fmt_usd(r['realized_pnl_usd'], signed=True)}"
        for _, r in trials_sorted.iterrows()
    ]

    sel_idx = st.selectbox(
        "Prueba semanal:",
        options=list(range(len(options_labels))),
        index=default_idx,
        format_func=lambda i: options_labels[i],
    )
    trial = trials_sorted.iloc[int(sel_idx)]
    st.session_state["selected_trial_week_code"] = str(trial["week_code"])
    trial_id = int(trial["trial_id"])

    mode_lbl = humanize_code(trial["execution_mode"], EXECUTION_MODE_LABELS)
    status_lbl = humanize_code(trial["status"], TRIAL_STATUS_LABELS)
    st.caption(
        f"**Modo:** {mode_lbl} · **Estado:** {status_lbl} · "
        f"**Activos en cartera ({int(trial['num_assets'])}):** `{trial['tickers_bought']}`"
    )

    pos_df = get_trial_positions_df(trial_id=trial_id, db_path=db_path)
    surv_df = get_surveillance_logs_df(trial_id=trial_id, db_path=db_path)

    # 1. KPIs en rejilla de 4 columnas (sin truncamientos '...' ni flechas verdes falsas)
    is_active_trial = str(trial["status"]).upper() == "ACTIVE"
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            "Capital Invertido",
            fmt_usd(trial["invested_usd"]),
            delta=f"Presupuesto máx. {fmt_usd(trial['budget_usd'], decimals=0)} ({int(trial['num_assets'])}/5 activos)",
            delta_color="off",
        )
    with k2:
        st.metric(
            "P&L Venta ML",
            fmt_usd(trial["realized_pnl_usd"], signed=True),
            delta=f"{float(trial['total_return_pct']):+.2f}%",
            delta_color="normal" if abs(float(trial["total_return_pct"])) > 1e-6 else "off",
        )
    with k3:
        st.metric(
            "Alpha frente a Viernes",
            fmt_usd(trial["ml_exit_alpha_usd"], signed=True),
            delta=f"Pasivo viernes: {fmt_usd(trial['hold_to_friday_pnl_usd'], signed=True)}",
            delta_color="off",
        )
    with k4:
        acc_subtitle = (
            "En vigilancia activa"
            if is_active_trial and int(trial["exits_acertadas_count"]) == 0
            else f"{float(trial['exit_accuracy_pct']):.0f}% de acierto verificado"
        )
        st.metric(
            "Salidas Acertadas",
            f"{int(trial['exits_acertadas_count'])} de {int(trial['num_assets'])}",
            delta=acc_subtitle,
            delta_color="off",
        )

    st.divider()

    if pos_df.empty:
        st.warning("Esta prueba semanal no tiene posiciones registradas en SQLite.")
        return

    # 2. Tabla limpia con columnas numéricas reales (8 columnas esenciales sin desbordar)
    st.markdown(f"## Posiciones y auditoría de salida ({trial['week_code']})")
    tbl = pd.DataFrame(
        {
            "Ticker": pos_df["ticker"],
            "Instrumento": pos_df["asset_name"] + " (" + pos_df["asset_type"].map(lambda c: humanize_code(c, ASSET_TYPE_LABELS)) + ")",
            "Compra ($)": pos_df["entry_price"].astype(float).round(2),
            "Invertido ($)": pos_df["invested_usd"].astype(float).round(2),
            "Precio Venta ($)": pos_df["exit_price"].where(pos_df["exit_price"].notna() & (pos_df["exit_price"] > 0), pd.NA),
            "Señal de Salida": pos_df["exit_reason_code"].fillna("VIGILANDO").map(lambda c: humanize_code(c, EXIT_REASON_LABELS)),
            "P&L ($)": pos_df["realized_pnl_usd"].astype(float).round(2),
            "Retorno (%)": pos_df["realized_return_pct"].astype(float).round(2),
            "Cierre Viernes ($)": pos_df["friday_close_price"].where(pos_df["friday_close_price"].notna() & (pos_df["friday_close_price"] > 0), pd.NA),
            "Veredicto Post-Venta": pos_df["exit_verdict_label"].fillna("ABIERTA").map(lambda c: humanize_code(c, EXIT_VERDICT_LABELS)),
        }
    )
    st.dataframe(
        tbl,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Compra ($)": st.column_config.NumberColumn("Compra ($)", format="$%.2f"),
            "Invertido ($)": st.column_config.NumberColumn("Invertido ($)", format="$%.2f"),
            "Precio Venta ($)": st.column_config.NumberColumn("Venta ML ($)", format="$%.2f", help="Vacío si la posición sigue abierta en cartera."),
            "P&L ($)": st.column_config.NumberColumn("P&L ($)", format="$%.2f"),
            "Retorno (%)": st.column_config.NumberColumn("Retorno (%)", format="%+.2f%%"),
            "Cierre Viernes ($)": st.column_config.NumberColumn("Cierre Viernes ($)", format="$%.2f"),
        },
    )

    # 3. Gráfico interactivo de trayectoria: Tenencia -> Venta ML -> Vigilancia Post-Venta (arriba del fold)
    st.markdown("## Trayectoria contrafactual: Tenencia → Venta ML → Vigilancia Post-Venta")
    if not surv_df.empty:
        c_sel, c_info = st.columns([1, 2.2])
        with c_sel:
            tickers_in_trial = pos_df["ticker"].tolist()
            chosen_tkr = st.selectbox("Activo a inspeccionar:", options=tickers_in_trial)

        p_row = pos_df[pos_df["ticker"] == chosen_tkr].iloc[0]
        s_tkr = surv_df[surv_df["ticker"] == chosen_tkr].sort_values("date").copy()

        has_exit = pd.notna(p_row.get("exit_price")) and float(p_row.get("exit_price") or 0) > 0
        exit_str = f"{fmt_usd(p_row['exit_price'])} ({p_row['exit_date']})" if has_exit else "En cartera (pendiente)"
        verdict_lbl = humanize_code(p_row.get("exit_verdict_label") or "ABIERTA", EXIT_VERDICT_LABELS)

        with c_info:
            summary_msg = (
                f"**{chosen_tkr}** · Entrada: **{fmt_usd(p_row['entry_price'])}** ({p_row['entry_date']}) · "
                f"Salida ML: **{exit_str}** · Veredicto: **{verdict_lbl}**"
            )
            st.markdown("")
            st.caption(escape_markdown_dollars(summary_msg))

        if not s_tkr.empty:
            fig = go.Figure()

            hold_part = s_tkr[s_tkr["phase"].isin(["HOLDING", "AUTO_EXIT"])]
            if not hold_part.empty:
                fig.add_trace(
                    go.Scatter(
                        x=hold_part["date"],
                        y=hold_part["close_price"],
                        mode="lines+markers",
                        name="Tenencia activa",
                        line=dict(color=PALETTE["primary"], width=2.4),
                        marker=dict(size=7),
                    )
                )

            exit_part = s_tkr[s_tkr["phase"] == "AUTO_EXIT"]
            if not exit_part.empty:
                ex_r = exit_part.iloc[0]
                fig.add_trace(
                    go.Scatter(
                        x=[ex_r["date"]],
                        y=[ex_r["close_price"]],
                        mode="markers+text",
                        name="Disparo Venta ML",
                        text=["VENTA ML"],
                        textposition="top center",
                        marker=dict(color=PALETTE["negative"], size=13, symbol="star"),
                    )
                )

            watch_part = s_tkr[s_tkr["phase"].isin(["AUTO_EXIT", "POST_SALE_WEEK", "POST_TRIAL_WATCH"])]
            if len(watch_part) >= 2:
                fig.add_trace(
                    go.Scatter(
                        x=watch_part["date"],
                        y=watch_part["close_price"],
                        mode="lines+markers",
                        name="Vigilancia post-venta (+5 sesiones)",
                        line=dict(color=PALETTE["secondary"], width=2, dash="dash"),
                        marker=dict(size=6, symbol="diamond"),
                    )
                )

            if has_exit:
                fig.add_hline(
                    y=float(p_row["exit_price"]),
                    line_dash="dot",
                    line_color=PALETTE["negative"],
                    annotation_text=f"Venta ({fmt_usd(p_row['exit_price'])})",
                    annotation_position="bottom right",
                )

            fig.add_hline(
                y=float(p_row["entry_price"]),
                line_dash="dot",
                line_color=PALETTE["positive"],
                annotation_text=f"Compra ({fmt_usd(p_row['entry_price'])})",
                annotation_position="top left",
            )

            fig.update_xaxes(title_text="Sesiones (tenencia semanal y vigilancia posterior)")
            fig.update_yaxes(title_text="Precio de cierre ($ USD)")
            style_plotly_figure(fig, height=380)
            st.plotly_chart(fig, use_container_width=True)

    # 4. Justificación textual detallada con todos los símbolos '$' escapados (cero colisión KaTeX)
    with st.expander("Desglose narrativo de cada posición y auditoría post-venta", expanded=False):
        for _, p in pos_df.iterrows():
            v_lbl = humanize_code(p.get("exit_verdict_label") or "ABIERTA", EXIT_VERDICT_LABELS)
            t_lbl = humanize_code(p.get("asset_type"), ASSET_TYPE_LABELS)
            order_tag = (
                f" · Orden Paper: `{p['alpaca_buy_order_id']}` ({p['alpaca_buy_status']})"
                if p.get("alpaca_buy_order_id")
                else ""
            )
            raw_reason = str(p.get("exit_reason_detail") or "").strip()
            raw_audit = str(p.get("exit_audit_summary") or "").strip()
            # Limpiar iconos redundantes al inicio del resumen automático
            for lead in ("✅ ", "🛡️ ", "⏳ ", "⚠️ "):
                if raw_audit.startswith(lead):
                    raw_audit = raw_audit[len(lead):]

            line_text = (
                f"- **[{v_lbl}] `{p['ticker']}` — {p['asset_name']} ({t_lbl})**: "
                f"Entrada a **{fmt_usd(p['entry_price'])}** (capital {fmt_usd(p['invested_usd'])}){order_tag}. "
                f"{raw_reason}"
                + (f" → **{raw_audit}**" if raw_audit else "")
            )
            st.markdown(escape_markdown_dollars(line_text))
