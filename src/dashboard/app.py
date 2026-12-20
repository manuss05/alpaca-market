"""
src/dashboard/app.py - Entrada principal del Laboratorio Cuantitativo de Pruebas Semanales ML.

Permite auditar de forma clara (por prueba individual o sobre el histórico completo):
1. Rendimiento consolidado de las pruebas semanales aleatorias (Lun–Vie, $10,000 USD, máx. 5 activos).
2. Inspección por prueba: compras ejecutadas, momento de venta automática ML y curvas de vigilancia post-venta.
3. Selección e inversión recomendada para la próxima semana en divisa nativa (EE. UU. en $ USD y Europa en € EUR).
4. Diagnóstico y métricas comparativas de los modelos de Machine Learning.
5. Operativa simulada en Alpaca Paper Trading y centro de exportación (Excel, CSV, PDF y Markdown).
6. Consulta histórica y análisis técnico por activo.
"""

from __future__ import annotations

import datetime
import os
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FAVICON_PATH = ASSETS_DIR / "favicon.png"
LOGO_SIDEBAR_PATH = ASSETS_DIR / "logo_sidebar.svg"
ICON_MARK_PATH = ASSETS_DIR / "icon_mark.svg"

from src.dashboard.copy_helpers import fmt_usd, format_friendly_error
from src.dashboard.theme import apply_quiet_theme_css
from src.dashboard.views import (
    render_history_view,
    render_ml_aggregate_view,
    render_ml_models_lab_view,
    render_ml_next_week_view,
    render_ml_operations_view,
    render_ml_parallel_portfolio_view,
    render_ml_trial_detail_view,
)
from src.db.ml_repository import compute_aggregate_trials_kpis, compute_parallel_portfolio_kpis, ensure_ml_schema
from src.db.repository import get_connection
from src.ml.weekly_engine import WeeklyMLExperimentEngine

NAV_VIEWS = [
    "Visión Conjunto (Pruebas Semanales)",
    "Inspección por Prueba y Vigilancia",
    "Cartera Paralela (Post-Viernes)",
    "Selección Próxima Semana (IA)",
    "Diagnóstico de Modelos ML",
    "Operativa Paper y Exportación",
    "Análisis Técnico por Activo",
]

# Mapa de compatibilidad para selección programática o tests que usen etiquetas anteriores
LEGACY_NAV_ALIASES = {
    "🌐 Visión Conjunto (Todas las Pruebas)": "Visión Conjunto (Pruebas Semanales)",
    "🔬 Detalle por Prueba & Vigilancia": "Inspección por Prueba y Vigilancia",
    "🔁 Cartera Paralela (Post-Viernes)": "Cartera Paralela (Post-Viernes)",
    "🔮 Invertir Próxima Semana (IA)": "Selección Próxima Semana (IA)",
    "🧠 Modelos ML y Métricas": "Diagnóstico de Modelos ML",
    "⚡ Alpaca Paper & Exportación": "Operativa Paper y Exportación",
    "📈 Gráfico Técnico por Activo": "Análisis Técnico por Activo",
}


def _get_db_max_price_date(db_path: str) -> str:
    try:
        conn = get_connection(db_path)
        row = conn.execute("SELECT MAX(date) FROM daily_prices").fetchone()
        return str(row[0]) if row and row[0] else "Sin cotizaciones"
    except Exception:
        return "Sin cotizaciones"


def _run_visible_startup_sync_if_needed(db_path: str) -> None:
    """
    Sincroniza con aviso visible al abrir la sesión cuando faltan cotizaciones del día actual,
    sin congelar la pantalla en blanco ni silenciar errores de red.
    """
    if os.getenv("PORTFOLIO_DB_PATH"):
        return
    if st.session_state.get("auto_synced_on_open"):
        return

    st.session_state["auto_synced_on_open"] = True
    today_iso = datetime.date.today().isoformat()
    max_d = _get_db_max_price_date(db_path)

    if max_d == "Sin cotizaciones" or max_d < today_iso:
        with st.sidebar.status("Sincronizando mercado hasta la sesión de hoy...", expanded=False) as status:
            try:
                engine = WeeklyMLExperimentEngine(db_path=db_path)
                added = engine.sync_universe_historical_data(start_date="2024-06-01", refresh_today=True)
                mon = engine.monitor_active_trials_and_surveillance(use_alpaca_paper=True)
                status.update(
                    label=f"Mercado al día ({added} barras nuevas, {mon['auto_sells']} ventas ML)",
                    state="complete",
                )
                st.session_state.pop("startup_sync_error", None)
            except Exception as exc:
                msg = format_friendly_error(exc, "la sincronización automática de apertura")
                st.session_state["startup_sync_error"] = msg
                status.update(label="Sincronización parcial (usando caché SQLite)", state="error")


def init_app_state() -> str:
    """Inicializa la configuración de página de Streamlit, icono, logotipo y esquema SQLite."""
    page_icon_val = str(FAVICON_PATH) if FAVICON_PATH.exists() else "📈"
    st.set_page_config(
        page_title="Alpaca ML Weekly Lab — Estación Cuantitativa",
        page_icon=page_icon_val,
        layout="wide",
        initial_sidebar_state="auto",
    )
    if LOGO_SIDEBAR_PATH.exists():
        icon_img = str(ICON_MARK_PATH) if ICON_MARK_PATH.exists() else None
        st.logo(str(LOGO_SIDEBAR_PATH), size="large", icon_image=icon_img)

    apply_quiet_theme_css()

    db_path = os.getenv("PORTFOLIO_DB_PATH", str(PROJECT_ROOT / "data" / "portfolio.db"))
    if db_path != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)

    ensure_ml_schema(db_path)
    return db_path


def render_sidebar(db_path: str) -> str:
    """Renderiza la navegación lateral, estado de datos de mercado y resumen clave."""
    if not LOGO_SIDEBAR_PATH.exists():
        st.sidebar.markdown("**ALPACA ML WEEKLY LAB**")
    st.sidebar.caption("Pruebas semanales ($10,000 USD), auto-venta ML y vigilancia.")

    _run_visible_startup_sync_if_needed(db_path)
    if st.session_state.get("startup_sync_error"):
        st.sidebar.warning(st.session_state["startup_sync_error"])

    # Resolver redirecciones cruzadas desde tablas/tarjetas (ej. clic en semana o ticker)
    pending_nav = st.session_state.pop("pending_nav_view", None)
    if pending_nav in NAV_VIEWS:
        st.session_state["active_nav_radio"] = pending_nav

    st.sidebar.markdown("## Secciones")
    selected_view = st.sidebar.radio(
        "Ir a la sección:",
        options=NAV_VIEWS,
        index=0,
        key="active_nav_radio",
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.markdown("## Datos de mercado")
    max_date_str = _get_db_max_price_date(db_path)
    st.sidebar.caption(f"Último cierre en SQLite: **{max_date_str}**")
    if st.sidebar.button("Actualizar cotizaciones de hoy", use_container_width=True):
        with st.sidebar.status("Descargando cierres y evaluando posiciones abiertas...", expanded=True) as status:
            try:
                engine = WeeklyMLExperimentEngine(db_path=db_path)
                added = engine.sync_universe_historical_data(start_date="2024-06-01", refresh_today=True)
                mon = engine.monitor_active_trials_and_surveillance(use_alpaca_paper=True)
                st.session_state.pop("startup_sync_error", None)
                status.update(
                    label=f"Completado: {added} barras añadidas · {mon['auto_sells']} ventas ejecutadas",
                    state="complete",
                )
                st.rerun()
            except Exception as exc:
                status.update(label="Fallo al conectar con mercado", state="error")
                st.sidebar.error(format_friendly_error(exc, "la actualización manual de cotizaciones"))

    st.sidebar.divider()
    kpis = compute_aggregate_trials_kpis(db_path)
    p_kpis = compute_parallel_portfolio_kpis(db_path)
    st.sidebar.markdown("## Resumen acumulado")
    st.sidebar.caption(
        f"Pruebas: **{kpis['total_trials']}** · "
        f"P&L ML: **{fmt_usd(kpis['cumulative_pnl_usd'], signed=True)}**\n\n"
        f"Alpha salida: **{fmt_usd(kpis['ml_exit_alpha_usd'], signed=True)}** · "
        f"Acierto: **{kpis['exit_accuracy_pct']:.1f}%**\n\n"
        f"Cartera Paralela: **{p_kpis['active_holding']} vivas** ({fmt_usd(p_kpis['extra_pnl_vs_friday_usd'], signed=True)} extra)"
    )
    st.sidebar.caption("Parámetros: $10,000 USD simulados/semana · máx. 5 activos · Alpaca Paper.")
    return LEGACY_NAV_ALIASES.get(selected_view, selected_view)


def main() -> None:
    """Punto de entrada principal del dashboard web."""
    db_path = init_app_state()
    selected_view = render_sidebar(db_path)

    if selected_view == "Visión Conjunto (Pruebas Semanales)":
        render_ml_aggregate_view(db_path)
    elif selected_view == "Inspección por Prueba y Vigilancia":
        render_ml_trial_detail_view(db_path)
    elif selected_view == "Cartera Paralela (Post-Viernes)":
        render_ml_parallel_portfolio_view(db_path)
    elif selected_view == "Selección Próxima Semana (IA)":
        render_ml_next_week_view(db_path)
    elif selected_view == "Diagnóstico de Modelos ML":
        render_ml_models_lab_view(db_path)
    elif selected_view == "Operativa Paper y Exportación":
        render_ml_operations_view(db_path)
    elif selected_view == "Análisis Técnico por Activo":
        render_history_view(db_path)


if __name__ == "__main__":
    main()
