"""
src/dashboard/views/ml_operations.py - Vista de Operativa en Cuenta Simulada Alpaca Paper
y Centro Cómodo de Exportación de Informes (Excel .xlsx, CSV UTF-8-sig, PDF y Markdown).
"""

from __future__ import annotations

import datetime
import pandas as pd
import streamlit as st

from src.db.ml_repository import (
    compute_aggregate_trials_kpis,
    get_all_weekly_trials_df,
    get_alpaca_paper_orders_df,
    get_latest_recommendations_df,
    get_ml_model_runs_df,
    get_trial_positions_df,
)
from src.export.ml_export import (
    generate_ml_csv_report,
    generate_ml_excel_workbook,
    generate_ml_pdf_report,
    generate_next_week_markdown_digest,
)
from src.ml.weekly_engine import WeeklyMLExperimentEngine


def render_ml_operations_view(db_path: str) -> None:
    """Renderiza el panel de cuenta Alpaca Paper en vivo, controles de automatización y descargas."""
    st.subheader("⚡ Cuenta Simulada Alpaca Paper & Centro de Exportación")
    st.caption(
        "Conexión directa con Alpaca Paper Trading (100% dinero de prueba), ejecución de ciclos de "
        "vigilancia/venta automática y descarga de informes listos para revisar cómodamente."
    )

    engine = WeeklyMLExperimentEngine(db_path=db_path)

    # 1. Estado de la Cuenta Simulada Alpaca Paper
    st.markdown("#### 🏦 Estado de la Cuenta Alpaca Paper Trading (Dinero Simulado)")
    if engine.broker.is_configured:
        try:
            acct = engine.broker.get_account_summary()
            clk = engine.broker.get_market_clock()
            open_pos = engine.broker.get_open_positions()

            a1, a2, a3, a4 = st.columns(4)
            with a1:
                st.metric("Estado Cuenta Paper", acct["status"], delta="100% Dinero Prueba")
            with a2:
                st.metric("Efectivo Simulado", f"${acct['cash']:,.2f}")
            with a3:
                st.metric("Patrimonio (Equity)", f"${acct['equity']:,.2f}")
            with a4:
                st.metric(
                    "Mercado EE. UU.",
                    "🟢 ABIERTO" if clk["is_open"] else "🕒 CERRADO",
                    delta=f"Próx. apertura: {str(clk['next_open'])[:16]}",
                )

            if open_pos:
                st.markdown("**Posiciones vivas actualmente en Alpaca Paper:**")
                st.dataframe(pd.DataFrame(open_pos), use_container_width=True, hide_index=True)
        except Exception as e:
            st.warning(f"No se pudo conectar en vivo a Alpaca Paper en este instante (usando base local SQLite): {e}")
    else:
        st.info("Credenciales de Alpaca Paper no detectadas en `.env`. El sistema opera en simulación local SQLite.")

    # 2. Controles Interactivos de Prueba Semanal y Vigilancia
    st.markdown("#### 🤖 Controles de Operativa Semanal Automática")
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("🎲 Lanzar / Verificar Prueba de Esta Semana ($10.000)", use_container_width=True, type="primary"):
            with st.spinner("Seleccionando hasta 5 activos populares aleatorios y registrando en Alpaca Paper..."):
                res = engine.launch_weekly_trial(budget_usd=10000.0, min_assets=3, max_assets=5, use_alpaca_paper=True)
                if res.get("already_existed"):
                    st.info(f"La prueba de la semana `{res['week_code']}` ya está registrada (regla: 1 prueba por semana).")
                else:
                    st.success(
                        f"✅ Prueba `{res['week_code']}` creada ({res['execution_mode']}): "
                        f"{res['num_assets']} activos ({', '.join(res.get('picks', []))}) por ${res['invested_usd']:,.2f}."
                    )
                    st.rerun()
    with b2:
        if st.button("👁️ Ejecutar Vigilancia & Venta Automática ML", use_container_width=True):
            with st.spinner("Evaluando señales de venta ML y actualizando vigilancia post-venta..."):
                mon = engine.monitor_active_trials_and_surveillance(use_alpaca_paper=True)
                st.success(
                    f"Ciclo completado: {mon['checked_trials']} prueba(s) revisada(s), "
                    f"{mon['auto_sells']} venta(s) automática(s), {mon['post_sale_updates']} actualización(es) post-venta."
                )
                st.rerun()
    with b3:
        if st.button("🧠 Reentrenar Modelos & Actualizar Próxima Semana", use_container_width=True):
            with st.spinner("Reentrenando modelos ML y recalculando cartera sugerida..."):
                bundle, recs = engine.train_production_models_and_recommendations(
                    fetch_external_expectations=False,
                    fast_mode=True,
                )
                st.success(f"Modelos actualizados (`{bundle.version}`) y {len(recs)} recomendaciones generadas.")
                st.rerun()

    # Registro de órdenes enviadas a Alpaca Paper
    orders_df = get_alpaca_paper_orders_df(db_path)
    if not orders_df.empty:
        with st.expander(f"📜 Ver Historial de Órdenes Enviadas a Alpaca Paper ({len(orders_df)} órdenes)", expanded=True):
            disp_o = orders_df[
                ["week_code", "ticker", "side", "qty", "order_type", "status", "submitted_at", "filled_avg_price", "alpaca_order_id", "reason"]
            ].copy()
            st.dataframe(disp_o, use_container_width=True, hide_index=True)

    st.markdown("---")

    # 3. Centro de Descarga Cómoda para Revisar Después
    st.markdown("#### 📥 Descargar Informes para Revisión Cómoda (Excel, CSV, PDF y Resumen Markdown)")
    trials_df = get_all_weekly_trials_df(db_path)
    positions_df = get_trial_positions_df(db_path=db_path)
    recs_df = get_latest_recommendations_df(db_path=db_path)
    models_df = get_ml_model_runs_df(db_path)
    kpis = compute_aggregate_trials_kpis(db_path)
    tag = datetime.datetime.now().strftime("%Y%m%d_%H%M")

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        xlsx_b = generate_ml_excel_workbook(trials_df, positions_df, recs_df, models_df, kpis)
        st.download_button(
            "📊 Excel Completo (.xlsx)",
            data=xlsx_b,
            file_name=f"pruebas_ml_alpaca_{tag}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            help="Incluye 5 pestañas: Resumen Conjunto, Pruebas Semanales, Compras/Ventas/Vigilancia, Próxima Semana y Modelos ML.",
        )
    with d2:
        csv_b = generate_ml_csv_report(positions_df, as_bytes=True)
        st.download_button(
            "📄 Operaciones y Vigilancia (.csv)",
            data=csv_b,
            file_name=f"operaciones_vigilancia_{tag}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d3:
        pdf_b = generate_ml_pdf_report(trials_df, positions_df, recs_df, kpis)
        st.download_button(
            "📑 Informe Ejecutivo (.pdf)",
            data=pdf_b,
            file_name=f"informe_ml_alpaca_{tag}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with d4:
        md_txt = generate_next_week_markdown_digest(trials_df, positions_df, recs_df, models_df, kpis)
        st.download_button(
            "📝 Resumen Próxima Semana (.md)",
            data=md_txt.encode("utf-8"),
            file_name=f"resumen_proxima_semana_{tag}.md",
            mime="text/markdown",
            use_container_width=True,
        )
