"""
src/dashboard/views/ml_next_week.py - Vista Resumen e Inversión para la Siguiente Semana:
Incorpora mercados de EE. UU. ($) y mercados europeos en Euros (€), destaca las 5 acciones
que se deberían comprar y permite previsualizar o enviar el resumen directamente por correo.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.db.ml_repository import get_latest_recommendations_df, get_top5_stocks_to_buy_df
from src.notifications.email_sender import (
    build_top5_stocks_email_payload,
    resolve_recipient_email,
    send_top5_stocks_email,
)


def render_ml_next_week_view(db_path: str) -> None:
    """Renderiza el panel transatlántico (EE. UU. $ + Europa €) y envío por correo del Top 5."""
    st.subheader("🔮 Las 5 Acciones para Comprar en la Siguiente Semana (EE. UU. $ y Europa €)")
    st.caption(
        "Combina el aprendizaje de eventos pasados (45%) y expectativas futuras (55%) evaluando tanto "
        "acciones estadounidenses (operables en Alpaca Paper) como acciones europeas cotizadas en Euros (€)."
    )

    recs_df = get_latest_recommendations_df(db_path=db_path)
    if recs_df.empty:
        st.info("Aún no se han generado recomendaciones para la siguiente semana.")
        return

    top5 = get_top5_stocks_to_buy_df(db_path=db_path)
    w_code = recs_df.iloc[0]["target_week_code"]
    t_mon = recs_df.iloc[0]["target_monday"]
    t_fri = recs_df.iloc[0]["target_friday"]

    n_eu = int((recs_df["market"] == "EUROPE").sum()) if "market" in recs_df.columns else 0
    n_us = len(recs_df) - n_eu

    st.success(
        f"📅 **Horizonte Objetivo: Semana `{w_code}` (Lunes `{t_mon}` → Viernes `{t_fri}`, 5 sesiones)** | "
        f"Universo analizado: **{len(recs_df)}** activos (**{n_us}** EE. UU. en `$` + **{n_eu}** Europa en `€`)."
    )

    # 1. Tarjetas Top 5 Acciones Recomendadas para Comprar (con precios e inversión en €)
    st.markdown("#### 🏆 Las 5 Acciones que Deberías Comprar (Diversificación EE. UU. + Mercados Europeos en €)")
    if not top5.empty:
        cols = st.columns(len(top5))
        for idx, (col, (_, r)) in enumerate(zip(cols, top5.iterrows()), 1):
            is_eu = str(r.get("market", "US")) == "EUROPE"
            flag = "🇪🇺 €" if is_eu else "🇺🇸 Alpaca"
            alloc_eur = float(r.get("suggested_allocation_eur") or r.get("suggested_allocation_usd", 0.0))
            px_eur = float(r.get("last_close_eur") or r["last_close_price"])
            with col:
                st.metric(
                    label=f"#{idx} {r['ticker']} [{flag}]",
                    value=f"{alloc_eur:,.0f} €",
                    delta=f"{r['predicted_return_5d_pct']:+.2f}% esp. | Win {r['predicted_win_prob']*100:.0f}%",
                    help=f"{r['asset_name']} ({r['sector']} - {r.get('country', '')}) | Cotización: {px_eur:,.2f} €",
                )
                st.caption(
                    f"**Precio:** `{px_eur:,.2f} €` | **Score:** `{r['composite_ml_score']:.1f}` | "
                    f"**TP/SL:** `+{r['suggested_take_profit_pct']:.1f}%` / `{r['suggested_stop_loss_pct']:.1f}%`"
                )

    # 2. Envío Directo del Resumen Top 5 por Correo Electrónico
    with st.expander("📧 Enviar Resumen de estas 5 Acciones a mi Correo Electrónico", expanded=False):
        c_mail, c_btn, c_prev = st.columns([2, 1, 1])
        with c_mail:
            dest_email = st.text_input("Correo destinatario:", value=resolve_recipient_email())
        with c_btn:
            st.write("")
            if st.button("📨 Enviar Ahora a mi Correo", type="primary", use_container_width=True):
                res = send_top5_stocks_email(db_path=db_path, recipient_email=dest_email)
                if res.sent:
                    st.success(res.message)
                elif res.is_draft:
                    st.info(res.message)
                else:
                    st.warning(res.message)
        with c_prev:
            st.write("")
            show_html_preview = st.checkbox("👁️ Previsualizar HTML", value=False)

        if show_html_preview:
            payload = build_top5_stocks_email_payload(db_path=db_path, recipient_email=dest_email)
            components.html(payload["html_body"], height=520, scrolling=True)

    # 3. Justificación Pasado + Futuro de las 5 Acciones
    st.markdown("#### 🧠 Síntesis de Aprendizaje de las 5 Acciones (Eventos Pasados vs. Expectativas Futuras)")
    for idx, (_, r) in enumerate(top5.iterrows(), 1):
        is_eu = str(r.get("market", "US")) == "EUROPE"
        mkt_tag = f"🇪🇺 Mercado Europeo en € ({r.get('country', 'Europa')} — Fuera de Alpaca)" if is_eu else "🇺🇸 EE. UU. (Operable en Alpaca Paper)"
        alloc_eur = float(r.get("suggested_allocation_eur") or 0.0)
        with st.expander(
            f"#{idx} {r['ticker']} — {r['asset_name']} [{mkt_tag}] | "
            f"{r['recommendation_action']} | Inversión: {alloc_eur:,.2f} € (${r['suggested_allocation_usd']:,.0f})",
            expanded=idx <= 3,
        ):
            c_past, c_fut = st.columns(2)
            with c_past:
                st.markdown(f"**📚 Aprendizaje de Eventos Pasados (Score: `{r['past_events_score']:.1f}/100`)**")
                st.write(r["past_learning_summary"])
            with c_fut:
                st.markdown(f"**🔭 Expectativas Futuras (Score: `{r['future_expectations_score']:.1f}/100`)**")
                st.write(r["future_expectation_summary"])

    st.markdown("---")

    # 4. Panorama Específico de Mercados Europeos (Moneda €)
    if "market" in recs_df.columns and (recs_df["market"] == "EUROPE").any():
        st.markdown("#### 🇪🇺 Radar Específico de Mercados Europeos (Moneda € — Madrid, Fráncfort, París, Ámsterdam, Milán)")
        eu_df = recs_df[recs_df["market"] == "EUROPE"].copy()
        eu_tbl = pd.DataFrame(
            {
                "Rank Global": eu_df["rank_order"],
                "Ticker": eu_df["ticker"],
                "Empresa / ETF": eu_df["asset_name"],
                "País": eu_df["country"],
                "Tipo": eu_df["asset_type"],
                "Sector": eu_df["sector"],
                "Precio (€)": eu_df["last_close_eur"].map(lambda x: f"{x:,.2f} €"),
                "Score ML": eu_df["composite_ml_score"].map(lambda x: f"{x:.1f}"),
                "Retorno 5d Esp.": eu_df["predicted_return_5d_pct"].map(lambda x: f"{x:+.2f}%"),
                "Prob. Alcista": eu_df["predicted_win_prob"].map(lambda x: f"{x*100:.0f}%"),
                "En Top 5 Compra": eu_df["is_top5_stock_buy"].map(lambda x: "🏆 SÍ" if int(x) == 1 else "-"),
            }
        )
        st.dataframe(eu_tbl, use_container_width=True, hide_index=True)
        st.markdown("---")

    # 5. Mapa Cuadrante y Reparto en Euros (€)
    c_map, c_alloc = st.columns([2, 1])
    with c_map:
        st.markdown("#### 🎯 Mapa Estratégico Transatlántico: Eventos Pasados vs. Expectativas Futuras")
        fig_sc = px.scatter(
            recs_df,
            x="past_events_score",
            y="future_expectations_score",
            color="market" if "market" in recs_df.columns else "recommendation_action",
            size="predicted_win_prob",
            hover_name="ticker",
            hover_data=["asset_name", "asset_type", "sector", "last_close_eur", "predicted_return_5d_pct", "composite_ml_score"],
            text="ticker",
            color_discrete_map={"US": "#0284C7", "EUROPE": "#D97706"},
            labels={
                "past_events_score": "Score Aprendizaje Eventos Pasados (0-100)",
                "future_expectations_score": "Score Expectativas Futuras ML (0-100)",
                "market": "Región",
            },
        )
        fig_sc.update_traces(textposition="top center")
        fig_sc.update_layout(template="plotly_white", height=400, margin=dict(l=15, r=15, t=20, b=15))
        st.plotly_chart(fig_sc, use_container_width=True)

    with c_alloc:
        st.markdown("#### 🥧 Reparto Top 5 Acciones (€)")
        if not top5.empty:
            val_col = "suggested_allocation_eur" if "suggested_allocation_eur" in top5.columns else "suggested_allocation_usd"
            fig_d = go.Figure(
                data=[
                    go.Pie(
                        labels=top5["ticker"] + " (" + top5.get("market", "US") + ")",
                        values=top5[val_col],
                        hole=0.45,
                    )
                ]
            )
            fig_d.update_layout(template="plotly_white", height=400, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_d, use_container_width=True)

    # 6. Ranking Completo Filtrable (EE. UU. y Europa)
    st.markdown("#### 📊 Ranking Completo del Universo Transatlántico (Acciones y ETFs)")
    f0, f1, f2 = st.columns(3)
    with f0:
        mkt_f = st.selectbox("Mercado:", options=["Todos", "EUROPE", "US"])
    with f1:
        type_f = st.selectbox("Tipo de activo:", options=["Todos", "STOCK", "ETF"])
    with f2:
        sec_f = st.selectbox("Sector:", options=["Todos"] + sorted(recs_df["sector"].dropna().unique().tolist()))

    f_df = recs_df.copy()
    if mkt_f != "Todos" and "market" in f_df.columns:
        f_df = f_df[f_df["market"] == mkt_f]
    if type_f != "Todos":
        f_df = f_df[f_df["asset_type"] == type_f]
    if sec_f != "Todos":
        f_df = f_df[f_df["sector"] == sec_f]

    disp_recs = pd.DataFrame(
        {
            "#": f_df["rank_order"],
            "Ticker": f_df["ticker"],
            "Nombre": f_df["asset_name"],
            "Mercado": f_df.get("market", "US"),
            "Divisa": f_df.get("currency", "USD"),
            "Tipo": f_df["asset_type"],
            "Precio (€)": f_df.apply(lambda r: f"{float(r.get('last_close_eur') or r['last_close_price']):,.2f} €", axis=1),
            "Alpaca": f_df.apply(lambda r: "Sí" if bool(r.get("alpaca_tradable", 1)) else "No (UE €)", axis=1),
            "Score Total": f_df["composite_ml_score"].map(lambda x: f"{x:.1f}"),
            "Retorno 5d Esp.": f_df["predicted_return_5d_pct"].map(lambda x: f"{x:+.2f}%"),
            "Prob. Alcista": f_df["predicted_win_prob"].map(lambda x: f"{x*100:.0f}%"),
            "Top 5 Compra (€)": f_df.apply(
                lambda r: f"{float(r.get('suggested_allocation_eur', 0.0)):,.0f} €" if float(r.get("suggested_allocation_usd", 0.0)) > 0 else "-",
                axis=1,
            ),
        }
    )
    st.dataframe(disp_recs, use_container_width=True, hide_index=True)
