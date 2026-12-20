"""
src/dashboard/views/ml_next_week.py - Vista 3: Selección Próxima Semana (IA).
Ranking transatlántico en divisa nativa de ejecución (EE. UU. en $ USD y Europa en € EUR)
con equivalencia explícita de tipo de cambio, Top 5 acciones sugeridas y envío de boletín.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.dashboard.copy_helpers import (
    ASSET_TYPE_LABELS,
    MARKET_LABELS,
    RECOMMENDATION_ACTION_LABELS,
    escape_markdown_dollars,
    extract_eur_per_usd_from_recs,
    fmt_eur,
    fmt_native_price,
    fmt_usd,
    humanize_code,
)
from src.dashboard.theme import PALETTE, style_plotly_figure
from src.db.ml_repository import get_latest_recommendations_df, get_top5_stocks_to_buy_df
from src.notifications.email_sender import (
    build_top5_stocks_email_payload,
    resolve_recipient_email,
    send_top5_stocks_email,
)


@st.dialog("Confirmar envío por correo electrónico")
def _confirm_send_email_dialog(db_path: str, recipient_email: str, week_code: str) -> None:
    st.write(
        f"Se enviará el boletín con las **5 acciones seleccionadas para la semana {week_code}** "
        f"a la dirección:"
    )
    st.code(recipient_email, language=None)
    c_cancel, c_send = st.columns(2)
    with c_cancel:
        if st.button("Cancelar", use_container_width=True):
            st.rerun()
    with c_send:
        if st.button("Enviar boletín ahora", type="primary", use_container_width=True):
            res = send_top5_stocks_email(db_path=db_path, recipient_email=recipient_email)
            st.session_state["last_email_result"] = (res.sent, res.is_draft, res.message)
            st.rerun()


def render_ml_next_week_view(db_path: str) -> None:
    """Renderiza la selección Top 5 y ranking transatlántico respetando la divisa nativa de cada mercado."""
    st.title("Selección Próxima Semana (IA)")
    st.caption(
        "Puntuación combinada de comportamiento histórico (45%) y expectativas cuantitativas a 5 sesiones (55%). "
        "Cada activo muestra su precio y asignación en su divisa real de cotización ($ USD en EE. UU., € EUR en Europa)."
    )

    recs_df = get_latest_recommendations_df(db_path=db_path)
    if recs_df.empty:
        st.info(
            "Todavía no hay recomendaciones calculadas para la próxima semana. "
            "Abra 'Operativa Paper y Exportación' y ejecute el entrenamiento de modelos para generarlas."
        )
        return

    top5 = get_top5_stocks_to_buy_df(db_path=db_path)
    w_code = str(recs_df.iloc[0]["target_week_code"])
    t_mon = str(recs_df.iloc[0]["target_monday"])
    t_fri = str(recs_df.iloc[0]["target_friday"])

    eur_per_usd = extract_eur_per_usd_from_recs(recs_df)
    usd_per_eur = (1.0 / eur_per_usd) if eur_per_usd > 0 else 1.087

    n_eu = int((recs_df["market"] == "EUROPE").sum()) if "market" in recs_df.columns else 0
    n_us = len(recs_df) - n_eu

    st.caption(
        escape_markdown_dollars(
            f"**Horizonte objetivo: Semana `{w_code}`** (Lunes `{t_mon}` → Viernes `{t_fri}`, 5 sesiones) · "
            f"Universo evaluado: **{len(recs_df)} activos** ({n_us} EE. UU. en `$ USD` · "
            f"{n_eu} Europa en `€ EUR`) · **Cambio aplicado:** `1 USD = {eur_per_usd:.4f} EUR` "
            f"(`1 EUR = ${usd_per_eur:.4f} USD`)."
        )
    )

    # Mostrar resultado pendiente de envío de correo si se acaba de confirmar
    email_res = st.session_state.pop("last_email_result", None)
    if email_res:
        sent, is_draft, msg = email_res
        if sent:
            st.success(msg)
        elif is_draft:
            st.info(msg)
        else:
            st.warning(msg)

    # 1. Top 5 Acciones Seleccionadas (rejilla 3 + 2 para cero truncamientos y divisa nativa clara)
    st.markdown("## Top 5 acciones seleccionadas para compra")
    if not top5.empty:
        top5_rows = list(top5.iterrows())
        row_Slices = [top5_rows[:3], top5_rows[3:]]
        rank_counter = 1
        for row_group in row_Slices:
            if not row_group:
                continue
            cols = st.columns(3)
            for col_idx, (_, r) in enumerate(row_group):
                is_eu = str(r.get("market", "US")).upper() == "EUROPE"
                curr = str(r.get("currency", "EUR" if is_eu else "USD")).upper()
                venue_lbl = f"Europa · {r.get('country', 'UE')} (EUR)" if is_eu else "EE. UU. · Alpaca Paper (USD)"
                px_native = float(r["last_close_price"])
                px_eur = float(r.get("last_close_eur") or px_native)
                alloc_usd = float(r.get("suggested_allocation_usd") or 0.0)
                alloc_eur = float(r.get("suggested_allocation_eur") or 0.0)

                primary_alloc = fmt_eur(alloc_eur, decimals=0) if curr == "EUR" else fmt_usd(alloc_usd, decimals=0)
                secondary_alloc = f"≈ {fmt_usd(alloc_usd, decimals=0)} USD" if curr == "EUR" else f"≈ {fmt_eur(alloc_eur, decimals=0)}"
                price_line = (
                    fmt_eur(px_eur)
                    if curr == "EUR"
                    else f"{fmt_usd(px_native)} ({fmt_eur(px_eur)})"
                )

                with cols[col_idx]:
                    with st.container(border=True):
                        st.metric(
                            label=f"#{rank_counter} {r['ticker']} — {r['asset_name']}",
                            value=f"{primary_alloc} ({float(r.get('suggested_weight_pct', 0.0)):.1f}%)",
                            delta=f"{float(r['predicted_return_5d_pct']):+.2f}% esp. 5d",
                            delta_color="normal",
                            help=f"{venue_lbl} · Sector: {r['sector']} · Equivalencia: {secondary_alloc}",
                        )
                        st.caption(
                            escape_markdown_dollars(
                                f"**Mercado:** {venue_lbl}\n\n"
                                f"**Cotización cierre:** {price_line} · **Equiv. asignación:** {secondary_alloc}\n\n"
                                f"**Score ML:** `{float(r['composite_ml_score']):.1f}/100` · "
                                f"**Prob. alcista:** `{float(r['predicted_win_prob'])*100:.0f}%` · "
                                f"**Objetivo / Stop:** `+{float(r['suggested_take_profit_pct']):.1f}%` / `{float(r['suggested_stop_loss_pct']):.1f}%`"
                            )
                        )
                rank_counter += 1

    # 2. Tesis cuantitativa por acción (colapsada tras la #1 para evitar fatiga de scroll)
    with st.expander("Ver tesis detallada del Top 5 (eventos pasados vs. expectativas futuras)", expanded=False):
        for idx, (_, r) in enumerate(top5.iterrows(), 1):
            is_eu = str(r.get("market", "US")).upper() == "EUROPE"
            curr = str(r.get("currency", "EUR" if is_eu else "USD")).upper()
            action_lbl = humanize_code(r.get("recommendation_action"), RECOMMENDATION_ACTION_LABELS)
            alloc_str = (
                f"{fmt_eur(r.get('suggested_allocation_eur', 0))} (≈ {fmt_usd(r.get('suggested_allocation_usd', 0), decimals=0)})"
                if curr == "EUR"
                else f"{fmt_usd(r.get('suggested_allocation_usd', 0), decimals=0)} (≈ {fmt_eur(r.get('suggested_allocation_eur', 0), decimals=0)})"
            )
            st.markdown(
                escape_markdown_dollars(
                    f"**#{idx} `{r['ticker']}` — {r['asset_name']}** ({action_lbl} · Asignación: {alloc_str})"
                )
            )
            c_past, c_fut = st.columns(2)
            with c_past:
                st.caption(
                    escape_markdown_dollars(
                        f"**Comportamiento histórico ({float(r['past_events_score']):.1f}/100):** {r['past_learning_summary']}"
                    )
                )
            with c_fut:
                st.caption(
                    escape_markdown_dollars(
                        f"**Expectativas a 5 sesiones ({float(r['future_expectations_score']):.1f}/100):** {r['future_expectation_summary']}"
                    )
                )
            if idx < len(top5):
                st.divider()

    # 3. Envío por correo electrónico con validación y confirmación previa (sin correo personal hardcodeado)
    with st.expander("Enviar boletín semanal del Top 5 por correo electrónico", expanded=False):
        c_mail, c_btn, c_prev = st.columns([2.2, 1.1, 1])
        with c_mail:
            dest_email = st.text_input(
                "Dirección de correo destinataria:",
                value=resolve_recipient_email(),
                placeholder="nombre@ejemplo.com",
                help="Configure EMAIL_TO o SMTP_USER en .env para recordar su dirección habitual.",
            ).strip()
        is_valid_email = bool(dest_email and "@" in dest_email and "." in dest_email.split("@")[-1])
        with c_btn:
            st.write("")
            if st.button(
                "Preparar envío...",
                type="primary",
                use_container_width=True,
                disabled=not is_valid_email,
            ):
                _confirm_send_email_dialog(db_path=db_path, recipient_email=dest_email, week_code=w_code)
            if dest_email and not is_valid_email:
                st.caption("Introduzca un correo con formato válido (`usuario@dominio.com`).")
        with c_prev:
            st.write("")
            show_html_preview = st.checkbox("Previsualizar boletín HTML", value=False)

        if show_html_preview:
            payload = build_top5_stocks_email_payload(
                db_path=db_path,
                recipient_email=dest_email or "vista_previa@local",
            )
            components.html(payload["html_body"], height=500, scrolling=True)

    st.divider()

    # 4. Mapa estratégico limpio (solo Top 5 etiquetado fijo, resto en hover) + barras horizontales de reparto
    c_map, c_alloc = st.columns([1.85, 1.15])
    with c_map:
        st.markdown("## Mapa estratégico: Historial vs. Expectativas ML")
        top5_set = set(top5["ticker"].tolist()) if not top5.empty else set()
        fig_sc = go.Figure()

        for mkt_code, mkt_name, mkt_color in [("US", "EE. UU. (USD)", PALETTE["primary"]), ("EUROPE", "Europa (EUR)", PALETTE["warning"])]:
            sub_m = recs_df[recs_df.get("market", "US") == mkt_code].copy() if "market" in recs_df.columns else (recs_df if mkt_code == "US" else pd.DataFrame())
            if sub_m.empty:
                continue
            labels_text = [t if t in top5_set else "" for t in sub_m["ticker"]]
            marker_sizes = [13 if t in top5_set else 7 for t in sub_m["ticker"]]
            hover_texts = [
                f"<b>{r['ticker']}</b> — {r['asset_name']}<br>"
                f"Cotización nativa: {fmt_native_price(r['last_close_price'], r.get('currency', 'USD'))}<br>"
                f"Score total: {float(r['composite_ml_score']):.1f}/100 · Ret. 5d esp.: {float(r['predicted_return_5d_pct']):+.2f}%"
                for _, r in sub_m.iterrows()
            ]
            fig_sc.add_trace(
                go.Scatter(
                    x=sub_m["past_events_score"],
                    y=sub_m["future_expectations_score"],
                    mode="markers+text",
                    name=mkt_name,
                    text=labels_text,
                    textposition="top center",
                    hovertext=hover_texts,
                    hoverinfo="text",
                    marker=dict(color=mkt_color, size=marker_sizes, opacity=0.85, line=dict(width=1, color="#FFFFFF")),
                )
            )

        fig_sc.add_hline(y=50, line_dash="dot", line_color=PALETTE["grid"])
        fig_sc.add_vline(x=50, line_dash="dot", line_color=PALETTE["grid"])
        fig_sc.update_xaxes(title_text="Puntuación eventos pasados (0–100)")
        fig_sc.update_yaxes(title_text="Expectativas futuras ML (0–100)")
        style_plotly_figure(fig_sc, height=360, hovermode="closest")
        st.plotly_chart(fig_sc, use_container_width=True)

    with c_alloc:
        st.markdown("## Ponderación sugerida del Top 5")
        if not top5.empty:
            bar_df = top5.iloc[::-1].copy()
            bar_labels = [
                f"{r['ticker']} ({humanize_code(r.get('market', 'US'), MARKET_LABELS)})"
                for _, r in bar_df.iterrows()
            ]
            bar_texts = [
                f"{float(r['suggested_weight_pct']):.1f}% · "
                + (
                    fmt_eur(r.get("suggested_allocation_eur", 0), decimals=0)
                    if str(r.get("currency", "USD")).upper() == "EUR"
                    else fmt_usd(r.get("suggested_allocation_usd", 0), decimals=0)
                )
                for _, r in bar_df.iterrows()
            ]
            fig_w = go.Figure(
                go.Bar(
                    x=bar_df["suggested_weight_pct"],
                    y=bar_labels,
                    orientation="h",
                    text=bar_texts,
                    textposition="auto",
                    marker_color=[PALETTE["warning"] if str(m) == "EUROPE" else PALETTE["primary"] for m in bar_df.get("market", "US")],
                )
            )
            fig_w.update_xaxes(title_text="Peso en cartera (%)")
            style_plotly_figure(fig_w, height=360, show_legend=False, hovermode="y")
            st.plotly_chart(fig_w, use_container_width=True)

    # 5. Tabla única unificada (sin duplicar la tabla europea) con precios nativos + equivalente EUR ordenables
    st.markdown("## Ranking completo del universo transatlántico")
    st.caption(
        "Filtre por región, instrumento o sector. Seleccione cualquier fila para abrir su gráfico técnico e indicadores."
    )

    f0, f1, f2 = st.columns(3)
    with f0:
        mkt_f = st.selectbox(
            "Región / Mercado:",
            options=["Todos", "US", "EUROPE"],
            format_func=lambda m: "Todos (EE. UU. y Europa)" if m == "Todos" else (
                "EE. UU. — Alpaca Paper ($ USD)" if m == "US" else "Europa — Bolsas UE (€ EUR)"
            ),
        )
    with f1:
        type_f = st.selectbox(
            "Tipo de instrumento:",
            options=["Todos", "STOCK", "ETF"],
            format_func=lambda t: "Acciones y ETFs" if t == "Todos" else humanize_code(t, ASSET_TYPE_LABELS),
        )
    with f2:
        sec_f = st.selectbox("Sector:", options=["Todos"] + sorted(recs_df["sector"].dropna().unique().tolist()))

    f_df = recs_df.copy()
    if mkt_f != "Todos" and "market" in f_df.columns:
        f_df = f_df[f_df["market"] == mkt_f]
    if type_f != "Todos":
        f_df = f_df[f_df["asset_type"] == type_f]
    if sec_f != "Todos":
        f_df = f_df[f_df["sector"] == sec_f]
    f_df = f_df.reset_index(drop=True)

    disp_recs = pd.DataFrame(
        {
            "Rank": f_df["rank_order"].astype(int),
            "Ticker": f_df["ticker"],
            "Activo": f_df["asset_name"],
            "Mercado": f_df.apply(
                lambda r: f"EE. UU. (Alpaca)" if bool(r.get("alpaca_tradable", 1)) else f"Europa ({r.get('country', 'UE')})",
                axis=1,
            ),
            "Divisa": f_df.get("currency", "USD"),
            "Precio Nativo": f_df.apply(
                lambda r: fmt_native_price(r["last_close_price"], r.get("currency", "USD")),
                axis=1,
            ),
            "Equiv. (€)": f_df.apply(
                lambda r: float(r.get("last_close_eur") or r["last_close_price"]),
                axis=1,
            ).round(2),
            "Score ML": f_df["composite_ml_score"].astype(float).round(1),
            "Ret. 5d Esp. (%)": f_df["predicted_return_5d_pct"].astype(float).round(2),
            "Prob. Alcista (%)": (f_df["predicted_win_prob"].astype(float) * 100.0).round(0),
            "Señal": f_df["recommendation_action"].map(lambda c: humanize_code(c, RECOMMENDATION_ACTION_LABELS)),
        }
    )

    rec_event = st.dataframe(
        disp_recs,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "Rank": st.column_config.NumberColumn("#", format="%d"),
            "Precio Nativo": st.column_config.TextColumn(
                "Precio (Divisa Nativa)",
                help="Cotización de cierre en la moneda real de negociación del activo ($ USD en EE. UU., € EUR en Europa).",
            ),
            "Equiv. (€)": st.column_config.NumberColumn(
                "Equiv. (€)",
                format="%.2f €",
                help=f"Valoración homogeneizada en euros al cambio 1 USD = {eur_per_usd:.4f} EUR.",
            ),
            "Score ML": st.column_config.NumberColumn("Score ML", format="%.1f"),
            "Ret. 5d Esp. (%)": st.column_config.NumberColumn("Ret. 5d Esp.", format="%+.2f%%"),
            "Prob. Alcista (%)": st.column_config.NumberColumn("Prob. Alcista", format="%.0f%%"),
        },
    )

    sel_rec_rows = rec_event.selection.rows if rec_event and hasattr(rec_event, "selection") else []
    if sel_rec_rows:
        chosen_ticker = str(f_df.iloc[int(sel_rec_rows[0])]["ticker"])
        c_t_info, c_t_btn = st.columns([3, 1.4])
        with c_t_info:
            st.info(f"Activo seleccionado: **{chosen_ticker}** — {f_df.iloc[int(sel_rec_rows[0])]['asset_name']}.")
        with c_t_btn:
            if st.button(f"Abrir gráfico de {chosen_ticker} →", type="primary", use_container_width=True):
                st.session_state["selected_history_ticker"] = chosen_ticker
                st.session_state["pending_nav_view"] = "Análisis Técnico por Activo"
                st.rerun()
