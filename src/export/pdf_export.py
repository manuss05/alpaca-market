"""
src/export/pdf_export.py - Motor de exportación a PDF formal en Python puro mediante fpdf2.

Genera un documento PDF estructurado y estilizado conteniendo:
1. Encabezado institucional con metadatos y fecha de corte.
2. Resumen ejecutivo de KPIs financieros consolidados.
3. Tabla limpia de posiciones abiertas con costes medios, valoración y rentabilidades.
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, Optional

from fpdf import FPDF
import pandas as pd


class PortfolioPDF(FPDF):
    """Clase personalizada de FPDF para informes de cartera con cabecera y pie de página."""

    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(31, 73, 125)  # Navy blue
        self.cell(0, 8, "INFORME DE CARTERA DE INVERSION", new_x="LMARGIN", new_y="NEXT", align="C")
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 5, "Valoracion patrimonial y analisis de rendimiento financiero", new_x="LMARGIN", new_y="NEXT", align="C")
        self.ln(3)
        self.set_draw_color(31, 73, 125)
        self.set_line_width(0.5)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.set_draw_color(200, 200, 200)
        self.set_line_width(0.2)
        self.line(self.l_margin, self.get_y() - 2, self.w - self.r_margin, self.get_y() - 2)
        self.cell(0, 10, f"Pagina {self.page_no()} | Generado automaticamente por Alpaca Market Dashboard", align="C")


def _clean_text(val: Any) -> str:
    """Sanea el texto para compatibilidad absoluta con fuentes estandar Latin-1 / ASCII."""
    if val is None:
        return ""
    text = str(val).strip()
    text = text.replace("€", "EUR").replace("’", "'").replace("–", "-")
    return text


def generate_pdf_report(
    positions_df: Optional[pd.DataFrame] = None,
    summary_dict: Optional[Dict[str, Any]] = None,
    charts_bytes: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Genera un informe completo en formato PDF en memoria y retorna sus bytes.
    
    Args:
        positions_df: DataFrame con las posiciones de la cartera (de sql_engine.get_portfolio_positions).
        summary_dict: Diccionario de métricas y KPIs (de sql_engine.calculate_portfolio_summary_kpis).
        charts_bytes: Diccionario opcional con gráficos en bytes (opcional).
        
    Returns:
        bytes: Archivo PDF generado que comienza por %PDF-.
    """
    summary = summary_dict or {}
    pdf = PortfolioPDF(orientation="landscape", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # Metadatos del informe
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(40, 5, "Fecha de Emision:")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(60, 5, now_str)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(30, 5, "Divisa Base:")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(40, 5, "EUR (Euros)")
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(35, 5, "Total Posiciones:")
    pdf.set_font("Helvetica", "", 9)
    num_pos = len(positions_df) if positions_df is not None and not positions_df.empty else 0
    pdf.cell(30, 5, str(num_pos), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # 1. SECCIÓN: Resumen Ejecutivo (KPIs)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(31, 73, 125)
    pdf.cell(0, 6, "1. RESUMEN FINANCIERO EJECUTIVO", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

    tot_val = summary.get("total_value_eur", 0.0)
    inv_cap = summary.get("invested_capital_eur", summary.get("invested_capital", 0.0))
    lat_pnl = summary.get("latent_pnl_eur", summary.get("latent_pnl", 0.0))
    real_pnl = summary.get("realized_pnl_eur", summary.get("realized_pnl", 0.0))
    div_eur = summary.get("dividends_eur", summary.get("dividends", 0.0))
    fees_eur = summary.get("fees_eur", summary.get("fees", 0.0))
    tot_pnl = summary.get("total_pnl_eur", summary.get("total_pnl", 0.0))
    tot_ret_pct = summary.get("total_return_pct", 0.0)
    cagr_pct = summary.get("annualized_return_pct", summary.get("cagr_pct", 0.0))
    mdd_pct = summary.get("max_drawdown_pct", summary.get("max_drawdown", 0.0))

    kpi_grid = [
        ("Valor Total Cartera:", f"{tot_val:,.2f} EUR", "P&L Latente Total:", f"{lat_pnl:+,.2f} EUR"),
        ("Capital Invertido:", f"{inv_cap:,.2f} EUR", "P&L Realizado Total:", f"{real_pnl:+,.2f} EUR"),
        ("Dividendos Cobrados:", f"{div_eur:,.2f} EUR", "Comisiones y Gastos:", f"{fees_eur:,.2f} EUR"),
        ("P&L Total Neto:", f"{tot_pnl:+,.2f} EUR", "Rentabilidad Total:", f"{tot_ret_pct:+.2f} %"),
        ("Rentabilidad CAGR:", f"{cagr_pct:+.2f} %", "Maximo Drawdown:", f"{mdd_pct:.2f} %"),
    ]

    pdf.set_font("Helvetica", size=9)
    with pdf.table(col_widths=(45, 50, 45, 50), text_align=("L", "R", "L", "R")) as table:
        for k1, v1, k2, v2 in kpi_grid:
            row = table.row()
            row.cell(k1)
            row.cell(v1)
            row.cell(k2)
            row.cell(v2)

    pdf.ln(4)

    # 2. SECCIÓN: Detalle de Posiciones
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(31, 73, 125)
    pdf.cell(0, 6, "2. DETALLE DE POSICIONES EN CARTERA", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

    table_headers = [
        "Ticker", "Nombre", "Mercado", "Titulos", "Coste Med (EUR)",
        "Ult. Precio (EUR)", "Valor Mercado (EUR)", "P&L Latente (EUR)",
        "Rentab %", "Peso %"
    ]
    # Anchuras aproximadas sumando 270 mm (A4 landscape usable ~ 277 mm)
    col_widths = (22, 50, 24, 22, 28, 28, 35, 33, 20, 18)

    pdf.set_font("Helvetica", size=8)
    with pdf.table(col_widths=col_widths, text_align=("C", "L", "C", "R", "R", "R", "R", "R", "R", "R")) as table:
        hdr_row = table.row()
        for h in table_headers:
            hdr_row.cell(h)

        if positions_df is not None and not positions_df.empty:
            for _, row in positions_df.iterrows():
                r_dict = row.to_dict()
                t_row = table.row()
                t_row.cell(_clean_text(r_dict.get("ticker", "")))
                name_str = _clean_text(r_dict.get("name", ""))
                t_row.cell(name_str[:25] if len(name_str) > 25 else name_str)
                t_row.cell(_clean_text(r_dict.get("market", "")))
                shares_val = float(r_dict.get("shares", 0.0))
                t_row.cell(f"{shares_val:,.2f}")
                cost_eur = float(r_dict.get("avg_cost_eur", 0.0))
                t_row.cell(f"{cost_eur:,.2f}")
                last_eur = float(r_dict.get("last_price_eur", 0.0))
                t_row.cell(f"{last_eur:,.2f}")
                val_eur = float(r_dict.get("market_value_eur", 0.0))
                t_row.cell(f"{val_eur:,.2f}")
                lat_pnl_val = float(r_dict.get("latent_pnl_eur", 0.0))
                t_row.cell(f"{lat_pnl_val:+,.2f}")
                ret_pct = float(r_dict.get("total_return_pct", r_dict.get("latent_pnl_pct", 0.0)))
                t_row.cell(f"{ret_pct:+.2f}%")
                wt_pct = float(r_dict.get("weight_pct", 0.0))
                t_row.cell(f"{wt_pct:.2f}%")
        else:
            empty_row = table.row()
            empty_row.cell("Sin posiciones")
            empty_row.cell("No hay posiciones vivas registradas en la cartera.")
            for _ in range(len(table_headers) - 2):
                empty_row.cell("-")

    return bytes(pdf.output())


# Alias de compatibilidad
export_portfolio_to_pdf = generate_pdf_report
