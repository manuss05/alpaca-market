"""
src/export - Módulo de generación y exportación de informes financieros.

Proporciona tres motores de exportación en memoria en Python puro:
1. excel_export: openpyxl (.xlsx) con hojas de Resumen y Posiciones formateadas.
2. csv_export: csv con codificación UTF-8-sig (con BOM) para compatibilidad con Excel.
3. pdf_export: fpdf2 (.pdf) con maquetación formal y tablas financieras.
"""

from src.export.csv_export import export_positions_to_csv, generate_csv_report
from src.export.excel_export import export_portfolio_to_excel, generate_excel_report
from src.export.pdf_export import export_portfolio_to_pdf, generate_pdf_report

__all__ = [
    "generate_excel_report",
    "export_portfolio_to_excel",
    "generate_csv_report",
    "export_positions_to_csv",
    "generate_pdf_report",
    "export_portfolio_to_pdf",
]
