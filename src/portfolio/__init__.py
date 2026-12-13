"""
Módulo portfolio: Modelos, plantilla, lector y validador de carteras Excel.
"""

from src.portfolio.models import (
    AssetInfo,
    Transaction,
    ValidationIssue,
    ValidationResult,
    SummaryString,
)
from src.portfolio.template import (
    ACTIVOS_HEADERS,
    MOVIMIENTOS_HEADERS,
    SAMPLE_ACTIVOS,
    SAMPLE_MOVIMIENTOS,
    create_empty_template,
    create_sample_portfolio,
    generate_portfolio_template,
)
from src.portfolio.parser import (
    normalize_file_input,
    parse_date_value,
    parse_float_value,
    parse_excel_raw,
    SUPPORTED_CURRENCIES,
    SUPPORTED_MARKETS,
    VALID_TRANS_TYPES,
)
from src.portfolio.validator import (
    validate_portfolio_excel,
)
from src.portfolio.sql_engine import (
    calculate_portfolio_summary_kpis,
    get_asset_history,
    get_portfolio_allocation,
    get_portfolio_evolution,
    get_portfolio_positions,
)

__all__ = [
    "AssetInfo",
    "Transaction",
    "ValidationIssue",
    "ValidationResult",
    "SummaryString",
    "ACTIVOS_HEADERS",
    "MOVIMIENTOS_HEADERS",
    "SAMPLE_ACTIVOS",
    "SAMPLE_MOVIMIENTOS",
    "create_empty_template",
    "create_sample_portfolio",
    "generate_portfolio_template",
    "normalize_file_input",
    "parse_date_value",
    "parse_float_value",
    "parse_excel_raw",
    "SUPPORTED_CURRENCIES",
    "SUPPORTED_MARKETS",
    "VALID_TRANS_TYPES",
    "validate_portfolio_excel",
    "get_portfolio_positions",
    "get_portfolio_evolution",
    "get_portfolio_allocation",
    "get_asset_history",
    "calculate_portfolio_summary_kpis",
]
