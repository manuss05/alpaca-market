"""
src/dashboard/app.py - Entrada principal del Dashboard Web de Machine Learning en Streamlit.

Permite visualizar de forma cómoda (por prueba individual o en conjunto):
1. Rendimiento global de las pruebas semanales aleatorias (Lun-Vie, $10,000, máx 5 activos).
2. Detalle por prueba: acciones/ETFs comprados, momento exacto de venta automática ML y
   curvas de vigilancia post-venta para comprobar si la venta fue acertada.
3. Resumen e inversión recomendada para la siguiente semana (aprendiendo de eventos pasados
   y expectativas futuras).
4. Laboratorio y métricas comparativas de los modelos de Machine Learning.
5. Operativa en cuenta simulada Alpaca Paper Trading y exportación en Excel, CSV, PDF y Markdown.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.views import (
    render_history_view,
    render_ml_aggregate_view,
    render_ml_models_lab_view,
    render_ml_next_week_view,
    render_ml_operations_view,
    render_ml_trial_detail_view,
)
from src.db.ml_repository import compute_aggregate_trials_kpis, ensure_ml_schema


def init_app_state() -> str:
    """Inicializa la configuración visual de Streamlit y garantiza el esquema SQLite ML."""
    st.set_page_config(
        page_title="Alpaca ML Weekly Lab — Trading Simulado & IA",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    db_path = os.getenv("PORTFOLIO_DB_PATH", str(PROJECT_ROOT / "data" / "portfolio.db"))
    if db_path != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)

    ensure_ml_schema(db_path)
    return db_path


def render_sidebar(db_path: str) -> str:
    """Renderiza el menú lateral de navegación y resumen rápido de estado."""
    st.sidebar.title("🧠 Alpaca ML Lab")
    st.sidebar.caption("Pruebas Semanales Aleatorias ($10k), Auto-Venta ML & Vigilancia Post-Venta")

    st.sidebar.markdown("### 🧭 Navegación")
    nav_options = [
        "🌐 Visión Conjunto (Todas las Pruebas)",
        "🔬 Detalle por Prueba & Vigilancia",
        "🔮 Invertir Próxima Semana (IA)",
        "🧠 Modelos ML y Métricas",
        "⚡ Alpaca Paper & Exportación",
        "📈 Gráfico Técnico por Activo",
    ]
    selected_view = st.sidebar.radio("Seleccione vista:", options=nav_options, index=0)

    st.sidebar.markdown("---")
    kpis = compute_aggregate_trials_kpis(db_path)
    st.sidebar.markdown("### 📌 Resumen Rápido")
    st.sidebar.write(f"• **Pruebas registradas:** `{kpis['total_trials']}`")
    st.sidebar.write(f"• **P&L Auto-Venta ML:** `${kpis['cumulative_pnl_usd']:+,.2f}`")
    st.sidebar.write(f"• **Alpha Salida ML:** `${kpis['ml_exit_alpha_usd']:+,.2f}`")
    st.sidebar.write(f"• **Ventas Acertadas:** `{kpis['exit_accuracy_pct']:.1f}%`")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Reglas activas: 10.000 $ simulados/prueba • Máx. 5 acciones/ETFs populares • "
        "1 prueba/semana (Lun–Vie) • Dinero 100% simulado (Alpaca Paper)."
    )
    return selected_view


def main() -> None:
    """Punto de entrada principal de la interfaz web Streamlit."""
    db_path = init_app_state()
    selected_view = render_sidebar(db_path)

    if selected_view == "🌐 Visión Conjunto (Todas las Pruebas)":
        render_ml_aggregate_view(db_path)
    elif selected_view == "🔬 Detalle por Prueba & Vigilancia":
        render_ml_trial_detail_view(db_path)
    elif selected_view == "🔮 Invertir Próxima Semana (IA)":
        render_ml_next_week_view(db_path)
    elif selected_view == "🧠 Modelos ML y Métricas":
        render_ml_models_lab_view(db_path)
    elif selected_view == "⚡ Alpaca Paper & Exportación":
        render_ml_operations_view(db_path)
    elif selected_view == "📈 Gráfico Técnico por Activo":
        render_history_view(db_path)


if __name__ == "__main__":
    main()
