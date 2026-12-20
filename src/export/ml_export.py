"""
src/export/ml_export.py - Exportadores cómodos multi-formato (Excel .xlsx multi-pestaña,
CSV UTF-8-sig, PDF ejecutivo y resumen Markdown) para el Laboratorio Semanal de Machine Learning.
"""

from __future__ import annotations

import csv
import datetime
import io
from typing import Any, Dict, Optional, Union

from fpdf import FPDF
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd


def _auto_fit_worksheet(ws, max_width: int = 52) -> None:
    for col in ws.columns:
        max_len = max((len(str(cell.value or "")) for cell in col), default=10)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 11), max_width)


def generate_ml_excel_workbook(
    trials_df: pd.DataFrame,
    positions_df: pd.DataFrame,
    recs_df: pd.DataFrame,
    models_df: pd.DataFrame,
    kpis: Dict[str, Any],
    parallel_df: Optional[pd.DataFrame] = None,
) -> bytes:
    """
    Genera un libro Excel (.xlsx) institucional con 5 pestañas para revisar cómodamente
    tanto el conjunto de pruebas como cada operación, su vigilancia post-venta y la próxima semana.
    """
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    hdr_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    green_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    amber_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    blue_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")

    hdr_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="1B365D")
    normal_font = Font(name="Calibri", size=10)
    bold_font = Font(name="Calibri", size=10, bold=True)

    border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )

    # 1. Hoja Resumen_Conjunto
    ws1 = wb.create_sheet("Resumen_Conjunto")
    ws1["A1"] = "LABORATORIO ML SEMANAL — RESUMEN GLOBAL DE PRUEBAS (ALPACA PAPER)"
    ws1["A1"].font = title_font
    ws1["A2"] = f"Generado: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Presupuesto por prueba: $10,000 USD (máx. 5 activos, Lun-Vie)"
    ws1["A2"].font = Font(name="Calibri", size=9, italic=True, color="595959")

    for col_i, h in enumerate(["Indicador Clave (KPI)", "Valor", "Interpretación"], 1):
        c = ws1.cell(row=4, column=col_i, value=h)
        c.fill = hdr_fill
        c.font = hdr_font

    kpi_rows = [
        ("Total Pruebas Semanales Registradas", kpis.get("total_trials", 0), "1 prueba por semana (Lun-Vie)"),
        ("Pruebas Completadas Auditadas", kpis.get("completed_trials", 0), "Con cierre y vigilancia post-venta"),
        ("Total Operaciones Aleatorias Ejecutadas", kpis.get("total_trades", 0), "Máx. 5 acciones/ETFs populares por semana"),
        ("Beneficio Neto Acumulado (Auto-Venta ML)", f"${kpis.get('cumulative_pnl_usd', 0.0):+,.2f}", "Resultado real de ventas automáticas ML"),
        ("Beneficio Pasivo (Mantener hasta Viernes)", f"${kpis.get('cumulative_hold_pnl_usd', 0.0):+,.2f}", "Contrafactual sin venta anticipada ML"),
        ("Valor Añadido por Venta Automática (Alpha ML)", f"${kpis.get('ml_exit_alpha_usd', 0.0):+,.2f}", "Diferencia ganada/ahorrada frente a cierre viernes"),
        ("Rentabilidad Media Semanal", f"{kpis.get('avg_weekly_return_pct', 0.0):+.2f}%", "Retorno medio por prueba de 5 días"),
        ("Tasa de Semanas Ganadoras", f"{kpis.get('trial_win_rate_pct', 0.0):.1f}%", "% de semanas con P&L neto positivo"),
        ("Tasa de Acierto en Momento de Venta", f"{kpis.get('exit_accuracy_pct', 0.0):.1f}%", "Verificado mediante vigilancia post-venta"),
        ("Eficiencia Media de Salida en Rango Semanal", f"{kpis.get('avg_exit_efficiency_pct', 0.0):.1f}%", "Posición del precio de venta entre mínimo y máximo"),
        ("Caída Media Evitada Tras Vender", f"-{kpis.get('avg_avoided_drawdown_pct', 0.0):.2f}%", "Retroceso posterior evitado gracias a la venta"),
        ("Ratio de Sharpe Anualizado", f"{kpis.get('sharpe_weekly_annualized', 0.0):.2f}", "Rentabilidad ajustada al riesgo semanal"),
    ]
    for idx, (k_lbl, k_val, k_desc) in enumerate(kpi_rows, 5):
        c1 = ws1.cell(row=idx, column=1, value=k_lbl)
        c2 = ws1.cell(row=idx, column=2, value=k_val)
        c3 = ws1.cell(row=idx, column=3, value=k_desc)
        c1.font, c2.font, c3.font = normal_font, bold_font, normal_font
        c1.border = c2.border = c3.border = border
        c2.alignment = Alignment(horizontal="right")
    _auto_fit_worksheet(ws1)

    # 2. Hoja Pruebas_Semanales
    ws2 = wb.create_sheet("Pruebas_Semanales")
    t_headers = [
        "Semana", "Lunes", "Viernes", "Modo", "Estado", "Nº Activos",
        "Acciones / ETFs Comprados", "Invertido ($)", "P&L Auto-Venta ($)",
        "Retorno (%)", "P&L Hold Viernes ($)", "Alpha Salida ML ($)",
        "SPY Semana (%)", "Ventas Acertadas", "% Acierto Venta"
    ]
    for col_i, h in enumerate(t_headers, 1):
        c = ws2.cell(row=1, column=col_i, value=h)
        c.fill = hdr_fill
        c.font = hdr_font

    if trials_df is not None and not trials_df.empty:
        for r_i, (_, r) in enumerate(trials_df.sort_values("monday_date", ascending=False).iterrows(), 2):
            vals = [
                r.get("week_code", ""),
                r.get("monday_date", ""),
                r.get("friday_date", ""),
                r.get("execution_mode", ""),
                r.get("status", ""),
                int(r.get("num_assets", 0)),
                r.get("tickers_bought", ""),
                round(float(r.get("invested_usd", 0.0)), 2),
                round(float(r.get("realized_pnl_usd", 0.0)), 2),
                round(float(r.get("total_return_pct", 0.0)), 2),
                round(float(r.get("hold_to_friday_pnl_usd", 0.0)), 2),
                round(float(r.get("ml_exit_alpha_usd", 0.0)), 2),
                round(float(r.get("benchmark_spy_return_pct", 0.0)), 2),
                f"{int(r.get('exits_acertadas_count', 0))}/{int(r.get('num_assets', 0))}",
                round(float(r.get("exit_accuracy_pct", 0.0)), 1),
            ]
            for c_i, v in enumerate(vals, 1):
                cell = ws2.cell(row=r_i, column=c_i, value=v)
                cell.font = normal_font
                cell.border = border
    _auto_fit_worksheet(ws2)

    # 3. Hoja Compras_Ventas_y_Vigilancia
    ws3 = wb.create_sheet("Compras_Ventas_y_Vigilancia")
    p_headers = [
        "Semana", "Ticker", "Tipo", "Sector", "Estado",
        "Fecha Compra", "Precio Compra ($)", "Títulos", "Invertido ($)",
        "Fecha Venta Auto", "Precio Venta ($)", "Motivo Venta ML",
        "P&L ($)", "Retorno (%)", "Cierre Viernes ($)", "Dif. vs Viernes ($)",
        "Máx. Post-Venta ($)", "Mín. Post-Venta ($)", "Caída Evitada (%)",
        "Subida Perdida (%)", "Eficiencia Salida (%)", "¿Momento Acertado?", "Explicación Vigilancia Post-Venta"
    ]
    for col_i, h in enumerate(p_headers, 1):
        c = ws3.cell(row=1, column=col_i, value=h)
        c.fill = hdr_fill
        c.font = hdr_font

    if positions_df is not None and not positions_df.empty:
        for r_i, (_, p) in enumerate(positions_df.iterrows(), 2):
            verdict = str(p.get("exit_verdict_label") or "ABIERTA")
            vals = [
                p.get("week_code", ""),
                p.get("ticker", ""),
                p.get("asset_type", ""),
                p.get("sector", ""),
                p.get("status", ""),
                p.get("entry_date", ""),
                round(float(p.get("entry_price", 0.0) or 0.0), 2),
                round(float(p.get("shares", 0.0) or 0.0), 4),
                round(float(p.get("invested_usd", 0.0) or 0.0), 2),
                p.get("exit_date") or "-",
                round(float(p["exit_price"]), 2) if pd.notna(p.get("exit_price")) and p.get("exit_price") else "-",
                p.get("exit_reason_code") or "EN_TENENCIA",
                round(float(p.get("realized_pnl_usd", 0.0) or 0.0), 2),
                round(float(p.get("realized_return_pct", 0.0) or 0.0), 2),
                round(float(p["friday_close_price"]), 2) if pd.notna(p.get("friday_close_price")) and p.get("friday_close_price") else "-",
                round(float(p.get("vs_friday_diff_usd", 0.0) or 0.0), 2),
                round(float(p["post_sale_high_price"]), 2) if pd.notna(p.get("post_sale_high_price")) and p.get("post_sale_high_price") else "-",
                round(float(p["post_sale_low_price"]), 2) if pd.notna(p.get("post_sale_low_price")) and p.get("post_sale_low_price") else "-",
                round(float(p.get("avoided_drawdown_pct", 0.0) or 0.0), 2),
                round(float(p.get("missed_upside_pct", 0.0) or 0.0), 2),
                round(float(p.get("exit_efficiency_pct", 0.0) or 0.0), 1),
                verdict,
                p.get("exit_audit_summary") or "",
            ]
            row_fill = green_fill if verdict.startswith("ACERTADO") else (amber_fill if verdict in ("PREMATURO", "TARDIO") else None)
            for c_i, v in enumerate(vals, 1):
                cell = ws3.cell(row=r_i, column=c_i, value=v)
                cell.font = normal_font
                cell.border = border
                if row_fill and c_i == 22:
                    cell.fill = row_fill
                    cell.font = bold_font
    _auto_fit_worksheet(ws3, max_width=60)

    # 4. Hoja Invertir_Proxima_Semana
    ws4 = wb.create_sheet("Invertir_Proxima_Semana")
    r_headers = [
        "Ranking", "Semana Objetivo", "Ticker", "Nombre", "Mercado", "Divisa", "Alpaca",
        "Tipo", "Sector", "Precio (€)", "Precio Nativo", "Acción Recomendada",
        "Score ML Total (0-100)", "Score Pasado", "Score Futuro",
        "Retorno Esperado 5d (%)", "Prob. Ganancia (%)",
        "Asignación (€)", "Asignación ($10k)", "Peso Cartera (%)",
        "Take-Profit Sugerido (%)", "Stop-Loss Sugerido (%)",
        "Aprendizaje de Eventos Pasados", "Expectativas Futuras"
    ]
    for col_i, h in enumerate(r_headers, 1):
        c = ws4.cell(row=1, column=col_i, value=h)
        c.fill = hdr_fill
        c.font = hdr_font

    if recs_df is not None and not recs_df.empty:
        for r_i, (_, rc) in enumerate(recs_df.iterrows(), 2):
            alloc = float(rc.get("suggested_allocation_usd", 0.0) or 0.0)
            alloc_eur = float(rc.get("suggested_allocation_eur", alloc) or 0.0)
            px_nat = round(float(rc.get("last_close_price", 0.0)), 2)
            px_eur = round(float(rc.get("last_close_eur") or px_nat), 2)
            vals = [
                int(rc.get("rank_order", r_i - 1)),
                f"{rc.get('target_week_code', '')} ({rc.get('target_monday', '')} a {rc.get('target_friday', '')})",
                rc.get("ticker", ""),
                rc.get("asset_name", ""),
                rc.get("market", "US"),
                rc.get("currency", "USD"),
                "Sí" if bool(rc.get("alpaca_tradable", 1)) else "No (Europa €)",
                rc.get("asset_type", ""),
                rc.get("sector", ""),
                px_eur,
                px_nat,
                rc.get("recommendation_action", ""),
                round(float(rc.get("composite_ml_score", 0.0)), 2),
                round(float(rc.get("past_events_score", 0.0) or 0.0), 1),
                round(float(rc.get("future_expectations_score", 0.0) or 0.0), 1),
                round(float(rc.get("predicted_return_5d_pct", 0.0)), 2),
                round(float(rc.get("predicted_win_prob", 0.0)) * 100.0, 1),
                round(alloc_eur, 2),
                round(alloc, 2),
                round(float(rc.get("suggested_weight_pct", 0.0)), 2),
                round(float(rc.get("suggested_take_profit_pct", 0.0) or 0.0), 2),
                round(float(rc.get("suggested_stop_loss_pct", 0.0) or 0.0), 2),
                rc.get("past_learning_summary", ""),
                rc.get("future_expectation_summary", ""),
            ]
            for c_i, v in enumerate(vals, 1):
                cell = ws4.cell(row=r_i, column=c_i, value=v)
                cell.font = bold_font if alloc > 0 and c_i in (1, 3, 12, 18) else normal_font
                cell.border = border
                if alloc > 0:
                    cell.fill = blue_fill
    _auto_fit_worksheet(ws4, max_width=65)

    # 5. Hoja Modelos_ML_Metricas
    ws5 = wb.create_sheet("Modelos_ML_Metricas")
    m_headers = [
        "Tarea ML", "Algoritmo", "Seleccionado Producción",
        "Muestras Train", "Muestras Val", "Muestras Test",
        "Métrica Principal", "Valor Test", "Detalle JSON"
    ]
    for col_i, h in enumerate(m_headers, 1):
        c = ws5.cell(row=1, column=col_i, value=h)
        c.fill = hdr_fill
        c.font = hdr_font

    if models_df is not None and not models_df.empty:
        for r_i, (_, m) in enumerate(models_df.iterrows(), 2):
            sel = bool(m.get("is_selected"))
            vals = [
                m.get("task_type", ""),
                m.get("model_name", ""),
                "SÍ (GANADOR)" if sel else "No (Benchmark)",
                int(m.get("train_samples", 0)),
                int(m.get("val_samples", 0)),
                int(m.get("test_samples", 0)),
                m.get("primary_metric_name", ""),
                round(float(m.get("primary_metric_value", 0.0)), 4),
                str(m.get("metrics_json", ""))[:220],
            ]
            for c_i, v in enumerate(vals, 1):
                cell = ws5.cell(row=r_i, column=c_i, value=v)
                cell.font = bold_font if sel else normal_font
                cell.border = border
                if sel:
                    cell.fill = green_fill
    _auto_fit_worksheet(ws5, max_width=55)

    # 6. Hoja opcional Cartera_Paralela (si se proporciona parallel_df)
    if parallel_df is not None:
        ws6 = wb.create_sheet("Cartera_Paralela")
        par_headers = [
            "Semana Origen", "Ticker", "Nombre", "Modo", "Estado", "Títulos",
            "Fecha Compra Lunes", "Precio Compra ($)", "Viernes Traspaso", "Precio Viernes ($)",
            "Precio Actual / Salida ($)", "Sesiones en Paralelo",
            "Fecha Venta Estimada ML", "Precio Objetivo ML ($)", "Trailing Stop ($)",
            "P&L Total ($)", "Extra vs Viernes ($)", "Extra vs Viernes (%)", "Guía / Auditoría ML"
        ]
        for col_i, h in enumerate(par_headers, 1):
            c = ws6.cell(row=1, column=col_i, value=h)
            c.fill = hdr_fill
            c.font = hdr_font

        if not parallel_df.empty:
            for r_i, (_, pr) in enumerate(parallel_df.iterrows(), 2):
                is_open = pr.get("status") == "HOLDING_PARALLEL"
                vals = [
                    pr.get("origin_week_code", ""),
                    pr.get("ticker", ""),
                    pr.get("asset_name", ""),
                    pr.get("execution_mode", ""),
                    pr.get("status", ""),
                    round(float(pr.get("shares", 0.0)), 4),
                    pr.get("original_entry_date", ""),
                    round(float(pr.get("original_entry_price", 0.0)), 2),
                    pr.get("friday_transfer_date", ""),
                    round(float(pr.get("friday_transfer_price", 0.0)), 2),
                    round(float(pr.get("exit_price") or pr.get("current_price", 0.0)), 2),
                    int(pr.get("days_in_parallel", 0)),
                    pr.get("exit_date") or pr.get("estimated_sell_date", ""),
                    round(float(pr.get("estimated_target_sell_price") or 0.0), 2),
                    round(float(pr.get("dynamic_trailing_stop_price") or 0.0), 2),
                    round(float(pr.get("total_pnl_usd", 0.0)), 2),
                    round(float(pr.get("extra_pnl_vs_friday_usd", 0.0)), 2),
                    round(float(pr.get("extra_return_vs_friday_pct", 0.0)), 2),
                    pr.get("parallel_audit_summary") or pr.get("sell_guidance_detail", ""),
                ]
                for c_i, v in enumerate(vals, 1):
                    cell = ws6.cell(row=r_i, column=c_i, value=v)
                    cell.font = bold_font if is_open and c_i in (2, 5, 13, 14) else normal_font
                    cell.border = border
                    if is_open:
                        cell.fill = blue_fill
        _auto_fit_worksheet(ws6, max_width=65)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def generate_ml_csv_report(
    positions_df: pd.DataFrame,
    as_bytes: bool = True,
) -> Union[bytes, str]:
    """Exporta todas las compras, ventas automáticas y vigilancia post-venta en CSV UTF-8-sig."""
    cols = [
        "week_code", "ticker", "asset_name", "asset_type", "sector", "status",
        "entry_date", "entry_price", "shares", "invested_usd",
        "exit_date", "exit_price", "exit_reason_code", "realized_pnl_usd", "realized_return_pct",
        "friday_close_price", "vs_friday_diff_usd", "post_sale_high_price", "post_sale_low_price",
        "avoided_drawdown_pct", "missed_upside_pct", "exit_efficiency_pct",
        "was_exit_accurate", "exit_verdict_label", "exit_audit_summary",
    ]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(cols)

    if positions_df is not None and not positions_df.empty:
        for _, r in positions_df.iterrows():
            writer.writerow([r.get(c, "") if pd.notna(r.get(c)) else "" for c in cols])

    txt = out.getvalue()
    return txt.encode("utf-8-sig") if as_bytes else txt


class _MLReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(27, 54, 93)
        self.cell(0, 7, "INFORME EJECUTIVO - LABORATORIO ML SEMANAL (ALPACA PAPER)", new_x="LMARGIN", new_y="NEXT", align="C")
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(95, 95, 95)
        self.cell(
            0, 5,
            "Pruebas semanales aleatorias ($10,000, max 5 activos, Lun-Vie), auto-venta ML, vigilancia post-venta y recomendador",
            new_x="LMARGIN", new_y="NEXT", align="C",
        )
        self.ln(2)
        self.set_draw_color(27, 54, 93)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def footer(self):
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Pagina {self.page_no()} | Alpaca ML Weekly Lab (Dinero Simulado Paper Trading)", align="C")


def _ascii_safe(text: Any) -> str:
    if text is None:
        return ""
    s = str(text)
    replacements = {
        "€": "EUR", "—": "-", "–": "-", "“": '"', "”": '"', "’": "'",
        "✅": "[OK]", "🛡️": "[PROT]", "⏳": "[PREM]", "⚠️": "[TARD]",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def generate_ml_pdf_report(
    trials_df: pd.DataFrame,
    positions_df: pd.DataFrame,
    recs_df: pd.DataFrame,
    kpis: Dict[str, Any],
) -> bytes:
    """Genera un PDF formal con métricas del conjunto, Top 5 de la próxima semana y últimas pruebas."""
    pdf = _MLReportPDF(orientation="landscape", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # 1. KPIs Globales
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(27, 54, 93)
    pdf.cell(0, 6, "1. RENDIMIENTO CONSOLIDADO Y AUDITORIA DE VENTAS AUTOMATICAS ML", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(30, 30, 30)

    grid = [
        ("Pruebas Semanales:", str(kpis.get("total_trials", 0)), "P&L Neto Auto-Venta ML:", f"${kpis.get('cumulative_pnl_usd', 0.0):+,.2f}"),
        ("Total Operaciones:", str(kpis.get("total_trades", 0)), "Alpha ML vs Hold Viernes:", f"${kpis.get('ml_exit_alpha_usd', 0.0):+,.2f}"),
        ("Semanas Ganadoras:", f"{kpis.get('trial_win_rate_pct', 0.0):.1f}%", "% Ventas Acertadas (Vigilancia):", f"{kpis.get('exit_accuracy_pct', 0.0):.1f}%"),
        ("Retorno Medio / Sem:", f"{kpis.get('avg_weekly_return_pct', 0.0):+.2f}%", "Eficiencia Media de Salida:", f"{kpis.get('avg_exit_efficiency_pct', 0.0):.1f}%"),
    ]
    with pdf.table(col_widths=(48, 42, 55, 45), text_align=("L", "R", "L", "R")) as tbl:
        for a, b, c, d in grid:
            r = tbl.row()
            r.cell(a); r.cell(b); r.cell(c); r.cell(d)

    pdf.ln(4)

    # 2. Recomendaciones para la Siguiente Semana
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(27, 54, 93)
    w_tag = recs_df.iloc[0]["target_week_code"] if recs_df is not None and not recs_df.empty else "PROXIMA SEMANA"
    pdf.cell(0, 6, f"2. CARTERA RECOMENDADA ML PARA LA SIGUIENTE SEMANA ({_ascii_safe(w_tag)} - $10,000)", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(30, 30, 30)
    top_recs = recs_df[recs_df["suggested_allocation_usd"] > 0] if recs_df is not None and not recs_df.empty else pd.DataFrame()
    with pdf.table(
        col_widths=(14, 18, 42, 16, 22, 22, 22, 26, 95),
        text_align=("C", "C", "L", "C", "R", "R", "R", "R", "L"),
    ) as tbl:
        hr = tbl.row()
        for h in ("Rank", "Ticker", "Activo", "Tipo", "Score ML", "Ret 5d Esp", "Prob Win", "Asignacion", "Sintesis Pasado + Futuro"):
            hr.cell(h)
        if not top_recs.empty:
            for _, rc in top_recs.iterrows():
                r = tbl.row()
                r.cell(str(int(rc["rank_order"])))
                r.cell(_ascii_safe(rc["ticker"]))
                r.cell(_ascii_safe(rc["asset_name"])[:24])
                r.cell(_ascii_safe(rc["asset_type"]))
                r.cell(f"{float(rc['composite_ml_score']):.1f}")
                r.cell(f"{float(rc['predicted_return_5d_pct']):+.2f}%")
                r.cell(f"{float(rc['predicted_win_prob'])*100:.0f}%")
                r.cell(f"${float(rc['suggested_allocation_usd']):,.2f}")
                synth = f"{rc.get('past_learning_summary', '')[:58]} | {rc.get('future_expectation_summary', '')[:58]}"
                r.cell(_ascii_safe(synth))
        else:
            er = tbl.row()
            er.cell("-"); er.cell("N/A"); er.cell("Sin recomendaciones"); er.cell("-"); er.cell("-"); er.cell("-"); er.cell("-"); er.cell("-"); er.cell("-")

    pdf.ln(4)

    # 3. Últimas Pruebas Semanales
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(27, 54, 93)
    pdf.cell(0, 6, "3. ULTIMAS PRUEBAS SEMANALES (LUN-VIE) Y PRECISION DE SALIDA", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(30, 30, 30)

    with pdf.table(
        col_widths=(22, 24, 24, 30, 58, 26, 26, 24, 24, 19),
        text_align=("C", "C", "C", "C", "L", "R", "R", "R", "R", "C"),
    ) as tbl:
        hr = tbl.row()
        for h in ("Semana", "Lunes", "Viernes", "Modo", "Activos Comprados", "Invertido", "P&L ML", "Ret %", "Alpha ML", "Acierto"):
            hr.cell(h)
        if trials_df is not None and not trials_df.empty:
            for _, tr in trials_df.sort_values("monday_date", ascending=False).head(10).iterrows():
                r = tbl.row()
                r.cell(_ascii_safe(tr["week_code"]))
                r.cell(_ascii_safe(tr["monday_date"]))
                r.cell(_ascii_safe(tr["friday_date"]))
                r.cell(_ascii_safe(tr["execution_mode"]))
                r.cell(_ascii_safe(tr.get("tickers_bought", ""))[:32])
                r.cell(f"${float(tr['invested_usd']):,.0f}")
                r.cell(f"${float(tr['realized_pnl_usd']):+,.2f}")
                r.cell(f"{float(tr['total_return_pct']):+.2f}%")
                r.cell(f"${float(tr['ml_exit_alpha_usd']):+,.2f}")
                r.cell(f"{float(tr['exit_accuracy_pct']):.0f}%")

    return bytes(pdf.output())


def generate_next_week_markdown_digest(
    trials_df: pd.DataFrame,
    positions_df: pd.DataFrame,
    recs_df: pd.DataFrame,
    models_df: pd.DataFrame,
    kpis: Dict[str, Any],
) -> str:
    """Genera un informe Markdown muy legible en español para consulta rápida."""
    lines = [
        "# 🧠 Informe Ejecutivo — Laboratorio ML Semanal & Recomendaciones",
        "",
        f"- **Fecha de actualización:** `{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        "- **Regla experimental:** 1 prueba por semana (`Lunes a Viernes`, 5 días), compra aleatoria de **máx. 5 acciones populares o ETFs** con **10.000 $ simulados** (Alpaca Paper).",
        "- **Gestión activa:** Venta automática guiada por Machine Learning + **vigilancia post-venta** continua para auditar si el momento de salida fue acertado.",
        "",
        "## 1. Resumen Consolidado del Conjunto de Pruebas",
        "",
        "| Métrica Global | Valor |",
        "|---|---|",
        f"| Pruebas semanales registradas | **{kpis.get('total_trials', 0)}** ({kpis.get('completed_trials', 0)} completadas, {kpis.get('active_trials', 0)} en curso) |",
        f"| Total compras ejecutadas | **{kpis.get('total_trades', 0)}** posiciones |",
        f"| Beneficio Neto Acumulado (Auto-Venta ML) | **${kpis.get('cumulative_pnl_usd', 0.0):+,.2f} USD** |",
        f"| Beneficio Contrafactual (Mantener a Viernes) | **${kpis.get('cumulative_hold_pnl_usd', 0.0):+,.2f} USD** |",
        f"| Valor Añadido por Auto-Venta (Alpha ML) | **${kpis.get('ml_exit_alpha_usd', 0.0):+,.2f} USD** |",
        f"| Tasa de Semanas Ganadoras | **{kpis.get('trial_win_rate_pct', 0.0):.1f}%** |",
        f"| Precisión en Momento de Venta (Vigilancia Post-Venta) | **{kpis.get('exit_accuracy_pct', 0.0):.1f}%** ventas acertadas |",
        f"| Eficiencia Media de Salida en Rango Semanal | **{kpis.get('avg_exit_efficiency_pct', 0.0):.1f}%** |",
        "",
    ]

    if recs_df is not None and not recs_df.empty:
        w_code = recs_df.iloc[0]["target_week_code"]
        t_mon = recs_df.iloc[0]["target_monday"]
        t_fri = recs_df.iloc[0]["target_friday"]
        lines.extend(
            [
                f"## 2. Las 5 Acciones Recomendadas para Comprar en la Siguiente Semana (`{w_code}`: {t_mon} → {t_fri})",
                "",
                "### 🏆 Top 5 Acciones (EE. UU. $ + Mercados Europeos en € — Eventos Pasados + Expectativas Futuras)",
                "",
                "| # | Ticker | Nombre | Mercado | Precio (€) | Score ML | Ret. Esp. 5d | Prob. Win | Inversión (€ / $) | TP / SL |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        top5 = recs_df[recs_df["suggested_allocation_usd"] > 0]
        for idx_r, (_, r) in enumerate(top5.iterrows(), 1):
            mkt_lbl = f"🇪🇺 {r.get('country', 'Europa')} (€)" if str(r.get("market", "US")) == "EUROPE" else "🇺🇸 EE. UU. (Alpaca)"
            px_e = float(r.get("last_close_eur") or r["last_close_price"])
            al_e = float(r.get("suggested_allocation_eur") or r["suggested_allocation_usd"])
            lines.append(
                f"| {idx_r} | **{r['ticker']}** | {r['asset_name']} | {mkt_lbl} | `{px_e:,.2f} €` | "
                f"**{r['composite_ml_score']:.1f}/100** | `{r['predicted_return_5d_pct']:+.2f}%` | `{r['predicted_win_prob']*100:.0f}%` | "
                f"**{al_e:,.2f} €** (${r['suggested_allocation_usd']:,.0f}) | "
                f"`+{r['suggested_take_profit_pct']:.1f}%` / `{r['suggested_stop_loss_pct']:.1f}%` |"
            )

        lines.extend(["", "### 🔍 Justificación Detallada (Aprendizaje del Pasado vs Expectativas Futuras)", ""])
        for _, r in top5.iterrows():
            lines.append(f"#### {int(r['rank_order'])}. `{r['ticker']}` — {r['asset_name']} ({r['recommendation_action']})")
            lines.append(f"- **Aprendizaje de eventos pasados (Score {r['past_events_score']:.1f}/100):** {r['past_learning_summary']}")
            lines.append(f"- **Expectativas futuras (Score {r['future_expectations_score']:.1f}/100):** {r['future_expectation_summary']}")
            lines.append("")

    return "\n".join(lines)
