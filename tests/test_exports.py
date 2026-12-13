"""
tests/test_exports.py - Pruebas automatizadas de los motores de exportación (Excel, CSV, PDF).

Verifica que las exportaciones se generan sin errores, no están vacías,
tienen la estructura esperada y contienen las posiciones y métricas de cartera.
"""

from __future__ import annotations

import csv
import io
import openpyxl
import pandas as pd
import pytest

from src.export import (
    export_portfolio_to_excel,
    export_portfolio_to_pdf,
    export_positions_to_csv,
    generate_csv_report,
    generate_excel_report,
    generate_pdf_report,
)


@pytest.fixture
def sample_export_data():
    """Genera datos sintéticos de posiciones y resumen para las pruebas de exportación."""
    positions_df = pd.DataFrame([
        {
            "ticker": "AAPL",
            "name": "Apple Inc.",
            "market": "US",
            "currency": "USD",
            "country": "USA",
            "sector": "Tecnología",
            "shares": 15.0,
            "avg_cost_currency": 160.0,
            "avg_cost_eur": 146.89,
            "last_price_currency": 190.0,
            "last_price_eur": 174.31,
            "market_value_eur": 2614.68,
            "latent_pnl_eur": 411.40,
            "latent_pnl_pct": 18.67,
            "realized_pnl_eur": 122.72,
            "dividends_eur": 7.08,
            "fees_eur": 6.53,
            "total_return_eur": 534.67,
            "total_return_pct": 24.27,
            "weight_pct": 69.45,
        },
        {
            "ticker": "BBVA",
            "name": "Banco Bilbao Vizcaya",
            "market": "EUROPE",
            "currency": "EUR",
            "country": "España",
            "sector": "Financiero",
            "shares": 100.0,
            "avg_cost_currency": 10.0,
            "avg_cost_eur": 10.0,
            "last_price_currency": 11.50,
            "last_price_eur": 11.50,
            "market_value_eur": 1150.00,
            "latent_pnl_eur": 150.00,
            "latent_pnl_pct": 15.00,
            "realized_pnl_eur": 0.0,
            "dividends_eur": 25.0,
            "fees_eur": 5.0,
            "total_return_eur": 170.00,
            "total_return_pct": 17.00,
            "weight_pct": 30.55,
        },
    ])

    summary_dict = {
        "total_value_eur": 3764.68,
        "invested_capital_eur": 3203.28,
        "latent_pnl_eur": 561.40,
        "realized_pnl_eur": 122.72,
        "dividends_eur": 32.08,
        "fees_eur": 11.53,
        "total_pnl_eur": 704.65,
        "total_return_pct": 22.00,
        "annualized_return_pct": 18.50,
        "max_drawdown_pct": -4.25,
    }

    return positions_df, summary_dict


def test_excel_export_generation(sample_export_data):
    """Verifica que la exportación Excel genera un archivo .xlsx válido y no vacío."""
    positions_df, summary_dict = sample_export_data
    excel_bytes = generate_excel_report(positions_df, summary_dict)

    assert isinstance(excel_bytes, bytes)
    assert len(excel_bytes) > 1000

    # Abrir y verificar contenido con openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(excel_bytes))
    assert "Resumen_Cartera" in wb.sheetnames
    assert "Posiciones_Actuales" in wb.sheetnames

    ws_pos = wb["Posiciones_Actuales"]
    rows = list(ws_pos.iter_rows(values_only=True))
    assert len(rows) >= 3  # Header + 2 posiciones

    tickers_in_sheet = [r[0] for r in rows[1:]]
    assert "AAPL" in tickers_in_sheet
    assert "BBVA" in tickers_in_sheet


def test_csv_export_generation(sample_export_data):
    """Verifica que la exportación CSV genera UTF-8-sig con BOM y datos legibles."""
    positions_df, _ = sample_export_data
    csv_bytes = generate_csv_report(positions_df, as_bytes=True)

    assert isinstance(csv_bytes, bytes)
    assert len(csv_bytes) > 100
    # Comprobar Byte Order Mark (BOM) UTF-8
    assert csv_bytes.startswith(b"\xef\xbb\xbf")

    # Parsear contenido
    text = csv_bytes.decode("utf-8-sig")
    reader = list(csv.reader(io.StringIO(text)))
    assert len(reader) == 3  # Header + 2 filas
    header = reader[0]
    assert "Ticker" in header
    assert "Valor_Mercado_EUR" in header

    tickers = [row[0] for row in reader[1:]]
    assert "AAPL" in tickers
    assert "BBVA" in tickers


def test_pdf_export_generation(sample_export_data):
    """Verifica que la exportación PDF genera un archivo binario válido que empieza por %PDF-."""
    positions_df, summary_dict = sample_export_data
    pdf_bytes = generate_pdf_report(positions_df, summary_dict)

    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    assert pdf_bytes.startswith(b"%PDF-")


def test_export_empty_data():
    """Verifica resiliencia cuando la cartera no contiene posiciones."""
    empty_df = pd.DataFrame()
    empty_summary = {}

    excel_bytes = generate_excel_report(empty_df, empty_summary)
    assert isinstance(excel_bytes, bytes)
    assert len(excel_bytes) > 500

    csv_bytes = generate_csv_report(empty_df, as_bytes=True)
    assert isinstance(csv_bytes, bytes)
    assert len(csv_bytes) > 0

    pdf_bytes = generate_pdf_report(empty_df, empty_summary)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 500
    assert pdf_bytes.startswith(b"%PDF-")
