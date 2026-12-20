"""
tests/test_dashboard_headless.py - Pruebas automatizadas headless del Dashboard ML en Streamlit.

Verifica que el dashboard reconvertido a Machine Learning arranca con AppTest sin interfaz gráfica,
renderiza la vista Conjunto, la vista Por Prueba + Vigilancia Post-Venta, el Recomendador de la
Siguiente Semana, el Laboratorio de Modelos ML, el Panel Alpaca Paper/Exportación y el Gráfico Técnico
sin lanzar ninguna excepción.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.db.repository import get_connection, insert_daily_prices, save_assets
from src.ml.weekly_engine import WeeklyMLExperimentEngine
from src.portfolio.models import AssetInfo


@pytest.fixture
def populated_ml_dashboard_db(tmp_path):
    """Crea una base de datos SQLite temporal poblada con histórico, pruebas semanales ML y recomendaciones."""
    db_file = tmp_path / "ml_dashboard_test.db"
    conn = get_connection(db_file)

    rng = np.random.default_rng(123)
    tickers = ["AAPL", "MSFT", "NVDA", "SPY", "QQQ", "XLE"]
    assets = [
        AssetInfo(ticker=t, name=f"{t} Asset", market="US", currency="USD", country="USA", sector="Tecnología")
        for t in tickers
    ]
    save_assets(assets, conn)

    import pandas as pd
    dates = pd.bdate_range("2026-06-01", "2026-10-16").strftime("%Y-%m-%d").tolist()
    bars = []
    for i, t in enumerate(tickers):
        px = 100.0 + i * 25.0
        for d_str in dates:
            ret = rng.normal(0.0012, 0.015)
            o_px = px
            c_px = max(10.0, px * (1.0 + ret))
            h_px = max(o_px, c_px) * (1.0 + abs(rng.normal(0.004, 0.003)))
            l_px = min(o_px, c_px) * (1.0 - abs(rng.normal(0.004, 0.003)))
            bars.append(
                {
                    "ticker": t,
                    "date": d_str,
                    "open": round(o_px, 2),
                    "high": round(h_px, 2),
                    "low": round(l_px, 2),
                    "close": round(c_px, 2),
                    "volume": 1_500_000,
                    "source": "ALPACA",
                }
            )
            px = c_px
    insert_daily_prices(bars, db_file)

    engine = WeeklyMLExperimentEngine(db_path=db_file, model_bundle_path=tmp_path / "bundle.joblib")
    engine.run_walk_forward_weekly_trials(num_weeks=4, budget_usd=10000.0, max_assets=4, min_assets=3)
    engine.train_production_models_and_recommendations(fetch_external_expectations=False, fast_mode=True)

    return str(db_file)


def test_dashboard_headless_render_ml_aggregate(populated_ml_dashboard_db, monkeypatch):
    """Verifica que la vista principal Conjunto ML renderiza métricas y gráficos sin excepciones."""
    monkeypatch.setenv("PORTFOLIO_DB_PATH", populated_ml_dashboard_db)

    app_path = Path(__file__).resolve().parent.parent / "src" / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert len(at.exception) == 0, f"Excepciones en vista Conjunto ML: {at.exception}"
    assert len(at.metric) >= 4


def test_dashboard_headless_all_ml_views_navigation(populated_ml_dashboard_db, monkeypatch):
    """Verifica navegación sin errores por las 6 vistas del Dashboard ML."""
    monkeypatch.setenv("PORTFOLIO_DB_PATH", populated_ml_dashboard_db)

    app_path = Path(__file__).resolve().parent.parent / "src" / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    views_to_test = [
        "Inspección por Prueba y Vigilancia",
        "Cartera Paralela (Post-Viernes)",
        "Selección Próxima Semana (IA)",
        "Diagnóstico de Modelos ML",
        "Operativa Paper y Exportación",
        "Análisis Técnico por Activo",
    ]

    for view_name in views_to_test:
        at.sidebar.radio[0].set_value(view_name).run()
        assert len(at.exception) == 0, f"Excepción al renderizar '{view_name}': {at.exception}"
