"""
src/export/excel_export.py - Motor de exportación a Microsoft Excel (.xlsx) en memoria.

Genera libros de trabajo con openpyxl conteniendo:
1. Hoja 'Resumen_Cartera': KPIs ejecutivos y métricas financieras formateadas.
2. Hoja 'Posiciones_Actuales': Tabla detallada de posiciones vivas con formato monetario y porcentual.
"""

from __future__ import annotations

import datetime
import io
from typing import Any, Dict, Optional, Union

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd


def generate_excel_report(
    positions_df: Optional[pd.DataFrame] = None,
    summary_dict: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Genera un informe completo en formato Excel (.xlsx) en memoria y retorna sus bytes.
    
    Args:
        positions_df: DataFrame con las posiciones de la cartera (de sql_engine.get_portfolio_positions).
        summary_dict: Diccionario de métricas y KPIs (de sql_engine.calculate_portfolio_summary_kpis).
        
    Returns:
        bytes: Contenido binario del archivo .xlsx generado.
    """
    wb = openpyxl.Workbook()
    # Eliminar hoja por defecto inicial
    wb.remove(wb.active)

    # 1. Hoja Resumen_Cartera
    ws_summary = wb.create_sheet(title="Resumen_Cartera")
    ws_summary.views.sheetView[0].showGridLines = True

    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="1F497D")
    bold_font = Font(name="Calibri", size=11, bold=True)
    normal_font = Font(name="Calibri", size=11)
    kpi_val_font = Font(name="Calibri", size=11, bold=True, color="002060")

    thin_border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )

    # Título y metadatos
    ws_summary["A1"] = "INFORME RESUMEN DE CARTERA DE INVERSIÓN"
    ws_summary["A1"].font = title_font

    ws_summary["A2"] = f"Fecha de generación: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    ws_summary["A2"].font = Font(name="Calibri", size=9, italic=True, color="595959")
    ws_summary["A3"] = "Divisa base: EUR (€)"
    ws_summary["A3"].font = Font(name="Calibri", size=9, italic=True, color="595959")

    # Tabla de KPIs
    ws_summary["A5"] = "Métrica / KPI"
    ws_summary["B5"] = "Valor Consolidado"
    ws_summary["C5"] = "Unidad"
    for col in ("A5", "B5", "C5"):
        ws_summary[col].fill = header_fill
        ws_summary[col].font = header_font
        ws_summary[col].alignment = Alignment(horizontal="center", vertical="center")

    summary = summary_dict or {}
    kpis = [
        ("Valor Total de la Cartera", summary.get("total_value_eur", 0.0), "#,##0.00 €", "EUR"),
        ("Capital Invertido", summary.get("invested_capital_eur", summary.get("invested_capital", 0.0)), "#,##0.00 €", "EUR"),
        ("P&L Latente Total", summary.get("latent_pnl_eur", summary.get("latent_pnl", 0.0)), "#,##0.00 €", "EUR"),
        ("P&L Realizado Total", summary.get("realized_pnl_eur", summary.get("realized_pnl", 0.0)), "#,##0.00 €", "EUR"),
        ("Dividendos Acumulados", summary.get("dividends_eur", summary.get("dividends", 0.0)), "#,##0.00 €", "EUR"),
        ("Comisiones y Gastos", summary.get("fees_eur", summary.get("fees", 0.0)), "#,##0.00 €", "EUR"),
        ("P&L Total Neto", summary.get("total_pnl_eur", summary.get("total_pnl", 0.0)), "#,##0.00 €", "EUR"),
        ("Rentabilidad Total Neta", (summary.get("total_return_pct", 0.0) / 100.0), "0.00%", "%"),
        ("Rentabilidad Anualizada (CAGR)", (summary.get("annualized_return_pct", summary.get("cagr_pct", 0.0)) / 100.0), "0.00%", "%"),
        ("Máximo Drawdown Histórico", (summary.get("max_drawdown_pct", summary.get("max_drawdown", 0.0)) / 100.0), "0.00%", "%"),
    ]

    row_idx = 6
    for label, val, num_fmt, unit in kpis:
        cell_lbl = ws_summary.cell(row=row_idx, column=1, value=label)
        cell_val = ws_summary.cell(row=row_idx, column=2, value=float(val) if val is not None else 0.0)
        cell_unit = ws_summary.cell(row=row_idx, column=3, value=unit)

        cell_lbl.font = normal_font
        cell_val.font = kpi_val_font
        cell_unit.font = normal_font

        cell_lbl.border = thin_border
        cell_val.border = thin_border
        cell_unit.border = thin_border

        cell_val.number_format = num_fmt
        cell_val.alignment = Alignment(horizontal="right")
        cell_unit.alignment = Alignment(horizontal="center")
        row_idx += 1

    # Autoajustar columnas en Resumen
    for col in ws_summary.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_summary.column_dimensions[col_letter].width = max(max_len + 4, 15)

    # 2. Hoja Posiciones_Actuales
    ws_pos = wb.create_sheet(title="Posiciones_Actuales")
    ws_pos.views.sheetView[0].showGridLines = True

    headers = [
        "Ticker", "Nombre", "Mercado", "Divisa", "País", "Sector",
        "Títulos", "Coste Medio Divisa", "Coste Medio EUR",
        "Último Precio Divisa", "Último Precio EUR", "Valor Mercado EUR",
        "P&L Latente EUR", "P&L Latente %", "P&L Realizado EUR",
        "Dividendos EUR", "Comisiones EUR", "Retorno Total EUR",
        "Rentabilidad Total %", "Peso %"
    ]

    for col_idx, h in enumerate(headers, 1):
        cell = ws_pos.cell(row=1, column=col_idx, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    if positions_df is not None and not positions_df.empty:
        for r_idx, row in enumerate(positions_df.itertuples(index=False), 2):
            row_dict = row._asdict() if hasattr(row, "_asdict") else dict(zip(positions_df.columns, row))
            
            ticker = str(row_dict.get("ticker", "")).strip()
            name = str(row_dict.get("name", ""))
            market = str(row_dict.get("market", ""))
            currency = str(row_dict.get("currency", ""))
            country = str(row_dict.get("country", ""))
            sector = str(row_dict.get("sector", ""))
            shares = float(row_dict.get("shares", 0.0))
            avg_cost_curr = float(row_dict.get("avg_cost_currency", 0.0))
            avg_cost_eur = float(row_dict.get("avg_cost_eur", 0.0))
            last_px_curr = float(row_dict.get("last_price_currency", 0.0))
            last_px_eur = float(row_dict.get("last_price_eur", 0.0))
            market_val_eur = float(row_dict.get("market_value_eur", 0.0))
            latent_pnl_eur = float(row_dict.get("latent_pnl_eur", 0.0))
            latent_pnl_pct = float(row_dict.get("latent_pnl_pct", 0.0)) / 100.0
            realized_pnl_eur = float(row_dict.get("realized_pnl_eur", 0.0))
            div_eur = float(row_dict.get("dividends_eur", 0.0))
            fees_eur = float(row_dict.get("fees_eur", 0.0))
            tot_ret_eur = float(row_dict.get("total_return_eur", 0.0))
            tot_ret_pct = float(row_dict.get("total_return_pct", 0.0)) / 100.0
            weight_pct = float(row_dict.get("weight_pct", 0.0)) / 100.0

            values = [
                ticker, name, market, currency, country, sector,
                shares, avg_cost_curr, avg_cost_eur,
                last_px_curr, last_px_eur, market_val_eur,
                latent_pnl_eur, latent_pnl_pct, realized_pnl_eur,
                div_eur, fees_eur, tot_ret_eur, tot_ret_pct, weight_pct
            ]

            formats = [
                None, None, None, None, None, None,
                "#,##0.00", "#,##0.00", "#,##0.00 €",
                "#,##0.00", "#,##0.00 €", "#,##0.00 €",
                "#,##0.00 €", "0.00%", "#,##0.00 €",
                "#,##0.00 €", "#,##0.00 €", "#,##0.00 €", "0.00%", "0.00%"
            ]

            for c_idx, (v, fmt) in enumerate(zip(values, formats), 1):
                c = ws_pos.cell(row=r_idx, column=c_idx, value=v)
                c.font = normal_font
                c.border = thin_border
                if fmt:
                    c.number_format = fmt
                    c.alignment = Alignment(horizontal="right")
                elif isinstance(v, (int, float)):
                    c.alignment = Alignment(horizontal="right")
                else:
                    c.alignment = Alignment(horizontal="left" if c_idx == 2 else "center")
    else:
        # Fila indicativa de cartera vacía
        ws_pos.cell(row=2, column=1, value="Sin posiciones abiertas actualmente").font = normal_font

    # Autoajustar columnas en Posiciones
    for col in ws_pos.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_pos.column_dimensions[col_letter].width = max(max_len + 3, 11)

    # Exportar a buffer en memoria
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


# Alias de compatibilidad
export_portfolio_to_excel = generate_excel_report
