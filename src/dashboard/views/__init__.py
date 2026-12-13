"""
src/dashboard/views/__init__.py - Exportación unificada de vistas del Dashboard ML y técnico.
"""

from src.dashboard.views.allocation import render_allocation_view
from src.dashboard.views.export import render_export_view
from src.dashboard.views.history import render_history_view
from src.dashboard.views.ml_aggregate import render_ml_aggregate_view
from src.dashboard.views.ml_models_lab import render_ml_models_lab_view
from src.dashboard.views.ml_next_week import render_ml_next_week_view
from src.dashboard.views.ml_operations import render_ml_operations_view
from src.dashboard.views.ml_trial_detail import render_ml_trial_detail_view
from src.dashboard.views.overview import render_overview_view
from src.dashboard.views.positions import render_positions_view

__all__ = [
    "render_ml_aggregate_view",
    "render_ml_trial_detail_view",
    "render_ml_next_week_view",
    "render_ml_models_lab_view",
    "render_ml_operations_view",
    "render_history_view",
    "render_overview_view",
    "render_positions_view",
    "render_allocation_view",
    "render_export_view",
]
