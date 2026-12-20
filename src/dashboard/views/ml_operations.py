"""
src/dashboard/views/ml_operations.py - Vista 5: Operativa Paper y Exportación.
Estado de cuenta simulada Alpaca Paper, acciones operativas con confirmación previa,
tablas localizadas sin snake_case ni ruido decimal y generación eficiente de informes.
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

from src.dashboard.copy_helpers import (
    EXECUTION_MODE_LABELS,
    EXIT_REASON_LABELS,
    ORDER_SIDE_LABELS,
    ORDER_STATUS_LABELS,
    TRIAL_STATUS_LABELS,
    escape_markdown_dollars,
    fmt_timestamp_clean,
    fmt_usd,
    format_friendly_error,
    humanize_code,
)
from src.db.ml_repository import (
    compute_aggregate_trials_kpis,
    get_all_weekly_trials_df,
    get_alpaca_paper_orders_df,
    get_latest_recommendations_df,
    get_ml_model_runs_df,
    get_parallel_carryover_positions_df,
    get_trial_positions_df,
)
from src.export.ml_export import (
    generate_ml_csv_report,
    generate_ml_excel_workbook,
    generate_ml_pdf_report,
    generate_next_week_markdown_digest,
)
from src.ml.weekly_engine import WeeklyMLExperimentEngine


@st.cache_data(ttl=180, show_spinner=False)
def _build_cached_export_bundle(db_path: str, cache_token: str) -> Tuple[bytes, bytes, bytes, bytes, int]:
    """Construye y cachea en memoria los 4 formatos de exportación evitando recalcularlos en cada render."""
    _ = cache_token
    trials_df = get_all_weekly_trials_df(db_path)
    positions_df = get_trial_positions_df(db_path=db_path)
    recs_df = get_latest_recommendations_df(db_path=db_path)
    models_df = get_ml_model_runs_df(db_path)
    parallel_df = get_parallel_carryover_positions_df(db_path=db_path)
    kpis = compute_aggregate_trials_kpis(db_path)

    xlsx_b = generate_ml_excel_workbook(trials_df, positions_df, recs_df, models_df, kpis, parallel_df=parallel_df)
    csv_b = generate_ml_csv_report(positions_df, as_bytes=True)
    pdf_b = generate_ml_pdf_report(trials_df, positions_df, recs_df, kpis)
    md_b = generate_next_week_markdown_digest(trials_df, positions_df, recs_df, models_df, kpis).encode("utf-8")
    return xlsx_b, csv_b, pdf_b, md_b, len(trials_df)


@st.dialog("Confirmar lanzamiento de prueba semanal ($10,000 USD)")
def _confirm_launch_trial_dialog(db_path: str) -> None:
    st.write(
        "Esta acción verificará si existe prueba para la semana en curso. Si aún no se ha creado, "
        "seleccionará aleatoriamente entre **3 y 5 activos estadounidenses líquidos** y registrará "
        "órdenes de compra con hasta **$10,000 USD de dinero simulado** en Alpaca Paper."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Cancelar", use_container_width=True):
            st.rerun()
    with c2:
        if st.button("Confirmar y lanzar prueba", type="primary", use_container_width=True):
            engine = WeeklyMLExperimentEngine(db_path=db_path)
            res = engine.launch_weekly_trial(budget_usd=10000.0, min_assets=3, max_assets=5, use_alpaca_paper=True)
            st.session_state["ops_feedback_msg"] = (
                "info" if res.get("already_existed") else "success",
                (
                    f"La semana `{res['week_code']}` ya tenía una prueba activa o cerrada (límite: 1 prueba por semana)."
                    if res.get("already_existed")
                    else (
                        f"Prueba `{res['week_code']}` creada ({humanize_code(res['execution_mode'], EXECUTION_MODE_LABELS)}): "
                        f"{res['num_assets']} activos ({', '.join(res.get('picks', []))}) por {fmt_usd(res['invested_usd'])}."
                    )
                ),
            )
            st.cache_data.clear()
            st.rerun()


@st.dialog("Confirmar ciclo de vigilancia y venta automática ML")
def _confirm_surveillance_dialog(db_path: str) -> None:
    st.write(
        "El motor evaluará todas las posiciones abiertas frente al modelo calibrado de salida ML y "
        "enviará órdenes de **venta simulada** en Alpaca Paper para aquellas que hayan alcanzado techo o stop, "
        "actualizando además la vigilancia post-venta (+5 sesiones) de las ya vendidas."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Cancelar", use_container_width=True):
            st.rerun()
    with c2:
        if st.button("Ejecutar vigilancia y ventas ML", type="primary", use_container_width=True):
            engine = WeeklyMLExperimentEngine(db_path=db_path)
            mon = engine.monitor_active_trials_and_surveillance(use_alpaca_paper=True)
            st.session_state["ops_feedback_msg"] = (
                "success",
                (
                    f"Vigilancia completada: {mon['checked_trials']} prueba(s) evaluada(s), "
                    f"{mon['auto_sells']} venta(s) automática(s), "
                    f"{mon.get('carried_to_parallel', 0)} traspaso(s) a Cartera Paralela, "
                    f"{mon.get('parallel_sells', 0)} venta(s) paralela(s) y "
                    f"{mon['post_sale_updates']} registro(s) post-venta actualizados."
                ),
            )
            st.cache_data.clear()
            st.rerun()


@st.dialog("Confirmar reentrenamiento de modelos ML")
def _confirm_retrain_dialog(db_path: str) -> None:
    st.write(
        "Se volverán a entrenar y calibrar los tres modelos supervisados (momento óptimo de venta, "
        "retorno semanal a 5 días y probabilidad alcista) con división cronológica sin fuga temporal, "
        "reemplazando el paquete activo en producción y recalculando el Top 5 de la próxima semana."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Cancelar", use_container_width=True):
            st.rerun()
    with c2:
        if st.button("Reentrenar modelos ahora", type="primary", use_container_width=True):
            engine = WeeklyMLExperimentEngine(db_path=db_path)
            bundle, recs = engine.train_production_models_and_recommendations(
                fetch_external_expectations=False,
                fast_mode=True,
            )
            st.session_state["ops_feedback_msg"] = (
                "success",
                f"Paquete `{bundle.version}` actualizado (umbral salida `{bundle.exit_threshold:.2f}`) y {len(recs)} activos clasificados.",
            )
            st.cache_data.clear()
            st.rerun()


def _format_live_positions_df(open_pos: list[Dict[str, Any]]) -> pd.DataFrame:
    """Normaliza las posiciones vivas de Alpaca Paper eliminando snake_case y ruido flotante."""
    raw = pd.DataFrame(open_pos)
    if raw.empty:
        return raw

    def _num(col: str, scale: float = 1.0) -> pd.Series:
        if col not in raw.columns:
            return pd.Series([0.0] * len(raw))
        return pd.to_numeric(raw[col], errors="coerce").fillna(0.0) * scale

    # Alpaca unrealized_plpc suele venir como fracción decimal (ej. -0.00801 = -0.80%) o ya escalado
    plpc_series = _num("unrealized_plpc")
    if not plpc_series.empty and plpc_series.abs().max() <= 1.5:
        plpc_pct = (plpc_series * 100.0).round(2)
    else:
        plpc_pct = plpc_series.round(2)

    return pd.DataFrame(
        {
            "Ticker": raw.get("symbol", raw.get("ticker", "")),
            "Títulos": _num("qty").round(4),
            "Precio Entrada ($)": _num("avg_entry_price").round(2),
            "Precio Actual ($)": _num("current_price").round(2),
            "Valor Mercado ($)": _num("market_value").round(2),
            "P&L Latente ($)": _num("unrealized_pl").round(2),
            "P&L Latente (%)": plpc_pct,
        }
    )


def render_ml_operations_view(db_path: str) -> None:
    """Renderiza el estado de Alpaca Paper, controles protegidos y descargas cacheadas."""
    st.title("Operativa Paper y Exportación")
    st.caption(
        "Supervisión de la cuenta simulada Alpaca Paper Trading (100% capital de prueba), "
        "ejecución controlada de ciclos semanales y descarga de informes consolidados."
    )

    fb = st.session_state.pop("ops_feedback_msg", None)
    if fb:
        kind, msg = fb
        if kind == "info":
            st.info(escape_markdown_dollars(msg))
        else:
            st.success(escape_markdown_dollars(msg))

    engine = WeeklyMLExperimentEngine(db_path=db_path)

    # 1. Estado de la cuenta Alpaca Paper (tarjetas limpias sin truncamientos ni flechas verdes falsas)
    st.markdown("## Estado de la cuenta Alpaca Paper Trading")
    if engine.broker.is_configured:
        try:
            acct = engine.broker.get_account_summary()
            clk = engine.broker.get_market_clock()
            open_pos = engine.broker.get_open_positions()

            status_clean = humanize_code(acct.get("status"), TRIAL_STATUS_LABELS, default=str(acct.get("status", "Activa")))
            next_open_clean = fmt_timestamp_clean(clk.get("next_open"))

            a1, a2, a3, a4 = st.columns(4)
            with a1:
                st.metric(
                    "Cuenta Simulada",
                    status_clean,
                    delta="Capital 100% Paper",
                    delta_color="off",
                )
            with a2:
                st.metric("Efectivo Disponible", fmt_usd(acct.get("cash", 0.0)))
            with a3:
                st.metric("Patrimonio Total", fmt_usd(acct.get("equity", 0.0)))
            with a4:
                st.metric(
                    "Sesión EE. UU.",
                    "Abierta" if clk.get("is_open") else "Cerrada",
                    delta=f"Próx. apertura: {next_open_clean}",
                    delta_color="off",
                )

            if open_pos:
                st.markdown("### Posiciones abiertas actualmente en Alpaca Paper")
                clean_pos = _format_live_positions_df(open_pos)
                st.dataframe(
                    clean_pos,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Títulos": st.column_config.NumberColumn("Títulos", format="%.4f"),
                        "Precio Entrada ($)": st.column_config.NumberColumn("Entrada ($)", format="$%.2f"),
                        "Precio Actual ($)": st.column_config.NumberColumn("Cotización ($)", format="$%.2f"),
                        "Valor Mercado ($)": st.column_config.NumberColumn("Valor ($)", format="$%.2f"),
                        "P&L Latente ($)": st.column_config.NumberColumn("P&L Latente ($)", format="$%.2f"),
                        "P&L Latente (%)": st.column_config.NumberColumn("P&L Latente (%)", format="%+.2f%%"),
                    },
                )
        except Exception as exc:
            st.warning(format_friendly_error(exc, "la consulta en vivo de Alpaca Paper"))
            with st.expander("Ver detalle técnico del error de conexión", expanded=False):
                st.code(str(exc), language=None)
    else:
        st.info(
            "No se detectaron credenciales `API_KEY` y `SECRET_KEY` en `.env`. "
            "El laboratorio funciona con normalidad sobre el motor de simulación local en SQLite."
        )

    st.divider()

    # 2. Controles operativos con verbos específicos, sin truncamiento y con confirmación previa
    st.markdown("## Ejecución de ciclos semanales y modelos")
    st.caption("Cada acción solicita confirmación previa antes de enviar órdenes simuladas o actualizar modelos.")

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Iniciar prueba semanal ($10,000)", use_container_width=True, type="primary"):
            _confirm_launch_trial_dialog(db_path)
    with b2:
        if st.button("Evaluar salidas y vigilancia ML", use_container_width=True):
            _confirm_surveillance_dialog(db_path)
    with b3:
        if st.button("Reentrenar modelos y Top 5", use_container_width=True):
            _confirm_retrain_dialog(db_path)

    # Historial de órdenes limpio, traducido y colapsado por defecto
    orders_df = get_alpaca_paper_orders_df(db_path)
    if not orders_df.empty:
        with st.expander(f"Registro de órdenes enviadas a Alpaca Paper ({len(orders_df)} órdenes)", expanded=False):
            clean_orders = pd.DataFrame(
                {
                    "Semana": orders_df["week_code"],
                    "Ticker": orders_df["ticker"],
                    "Operación": orders_df["side"].map(lambda s: humanize_code(s, ORDER_SIDE_LABELS)),
                    "Títulos": pd.to_numeric(orders_df["qty"], errors="coerce").round(4),
                    "Estado": orders_df["status"].map(lambda s: humanize_code(s, ORDER_STATUS_LABELS)),
                    "Fecha y Hora (UTC)": orders_df["submitted_at"].map(fmt_timestamp_clean),
                    "Precio Ejecución ($)": pd.to_numeric(orders_df["filled_avg_price"], errors="coerce").round(2),
                    "Motivo": orders_df["reason"].map(lambda r: humanize_code(r, EXIT_REASON_LABELS, default=str(r or "Compra inicial"))),
                    "ID Orden": orders_df["alpaca_order_id"].fillna("—"),
                }
            )
            st.dataframe(
                clean_orders,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Títulos": st.column_config.NumberColumn("Títulos", format="%.4f"),
                    "Precio Ejecución ($)": st.column_config.NumberColumn("Precio ($)", format="$%.2f"),
                },
            )

    st.divider()

    # 3. Centro de exportación en rejilla 2x2 (cero botones cortados y binarios cacheados)
    st.markdown("## Exportación de informes de auditoría")
    trials_snapshot = get_all_weekly_trials_df(db_path)
    cache_token = f"{len(trials_snapshot)}_{trials_snapshot['realized_pnl_usd'].sum() if not trials_snapshot.empty else 0:.2f}"
    xlsx_b, csv_b, pdf_b, md_b, n_trials = _build_cached_export_bundle(db_path, cache_token)
    tag = datetime.datetime.now().strftime("%Y%m%d_%H%M")

    st.caption(f"Paquete generado sobre **{n_trials} semanas registradas** listo para descarga inmediata:")

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        st.download_button(
            "Descargar libro Excel completo (.xlsx — 6 hojas)",
            data=xlsx_b,
            file_name=f"auditoria_ml_alpaca_{tag}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            help="Incluye Resumen Conjunto, Pruebas Semanales, Posiciones y Vigilancia, Próxima Semana, Métricas ML y Cartera Paralela.",
        )
    with r1_c2:
        st.download_button(
            "Descargar informe ejecutivo imprimible (.pdf)",
            data=pdf_b,
            file_name=f"informe_ejecutivo_ml_{tag}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        st.download_button(
            "Descargar operaciones y vigilancia (.csv UTF-8)",
            data=csv_b,
            file_name=f"operaciones_vigilancia_{tag}.csv",
            mime="text/csv",
            use_container_width=True,
            help="Codificado con BOM UTF-8 para abrir directamente en Excel en español con tildes y símbolos intactos.",
        )
    with r2_c2:
        st.download_button(
            "Descargar boletín de próxima semana (.md)",
            data=md_b,
            file_name=f"seleccion_proxima_semana_{tag}.md",
            mime="text/markdown",
            use_container_width=True,
        )
