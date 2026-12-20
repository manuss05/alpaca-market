"""
src/dashboard/views/__init__.py - Exportación de vistas activas del Laboratorio ML Semanal.
"""

from src.dashboard.views.history import render_history_view
from src.dashboard.views.ml_aggregate import render_ml_aggregate_view
from src.dashboard.views.ml_models_lab import render_ml_models_lab_view
from src.dashboard.views.ml_next_week import render_ml_next_week_view
from src.dashboard.views.ml_operations import render_ml_operations_view
from src.dashboard.views.ml_parallel_portfolio import render_ml_parallel_portfolio_view
from src.dashboard.views.ml_trial_detail import render_ml_trial_detail_view

__all__ = [
    "render_ml_aggregate_view",
    "render_ml_trial_detail_view",
    "render_ml_parallel_portfolio_view",
    "render_ml_next_week_view",
    "render_ml_models_lab_view",
    "render_ml_operations_view",
    "render_history_view",
]
