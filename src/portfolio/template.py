"""
Módulo: src/portfolio/template.py
Responsabilidad: Generación y formateo de plantillas Excel (vacías y de ejemplo)
usando openpyxl, aplicando estilos visuales, validaciones desplegables y formatos contables.
"""

from typing import Union, BinaryIO, Optional, List, Any
from pathlib import Path
import datetime
import io
import openpyxl
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# Constantes de diseño visual y cabeceras
HEADER_BG = "1F4E78"
HEADER_FONT_COLOR = "FFFFFF"
BORDER_COLOR = "D9D9D9"

HEADER_FILL = PatternFill(start_color=HEADER_BG, end_color=HEADER_BG, fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color=HEADER_FONT_COLOR)
DATA_FONT = Font(name="Calibri", size=10, bold=False, color="000000")

THIN_BORDER = Border(
    left=Side(style="thin", color=BORDER_COLOR),
    right=Side(style="thin", color=BORDER_COLOR),
    top=Side(style="thin", color=BORDER_COLOR),
    bottom=Side(style="thin", color=BORDER_COLOR)
)

ALIGN_CENTER = Alignment(horizontal="center", vertical="center")
ALIGN_LEFT = Alignment(horizontal="left", vertical="center")
ALIGN_RIGHT = Alignment(horizontal="right", vertical="center")
ALIGN_HEADER = Alignment(horizontal="center", vertical="center", wrap_text=True)

ACTIVOS_HEADERS = ["Ticker", "Nombre", "Mercado", "Divisa", "Pais", "Sector", "Notas"]
MOVIMIENTOS_HEADERS = ["Fecha", "Ticker", "Tipo", "Cantidad", "Precio", "Comision", "Divisa", "Notas"]

# Dataset oficial de la cartera de ejemplo migrada (12 activos)
SAMPLE_ACTIVOS = [
    ["AAPL", "Apple Inc.", "US", "USD", "Estados Unidos", "Tecnología", "Hardware de consumo, servicios y software de ecosistema"],
    ["NVDA", "NVIDIA Corporation", "US", "USD", "Estados Unidos", "Semiconductores", "Aceleradores de IA, arquitectura GPU y computación paralela"],
    ["AMZN", "Amazon.com, Inc.", "US", "USD", "Estados Unidos", "Consumo Discrecional", "Comercio electrónico global e infraestructura AWS Cloud"],
    ["TTWO", "Take-Two Interactive Software, Inc.", "US", "USD", "Estados Unidos", "Videojuegos / Software", "Creador de franquicias globales de entretenimiento interactivo"],
    ["KMI", "Kinder Morgan, Inc.", "US", "USD", "Estados Unidos", "Energía", "Infraestructura de transporte y almacenamiento de gas natural"],
    ["MDB", "MongoDB, Inc.", "US", "USD", "Estados Unidos", "Software Cloud", "Base de datos moderna documental de alto rendimiento"],
    ["SPCX", "CrossingBridge Pre-Merger SPAC ETF", "US", "USD", "Estados Unidos", "Fondos / ETFs", "ETF de gestión activa especializado en instrumentos SPAC de bajo riesgo"],
    ["BBVA.MC", "Banco Bilbao Vizcaya Argentaria, S.A.", "EUROPE", "EUR", "España", "Finanzas / Banca", "Entidad bancaria internacional con gran presencia en España y México"],
    ["SAN.MC", "Banco Santander, S.A.", "EUROPE", "EUR", "España", "Finanzas / Banca", "Grupo financiero global con franquicias líderes en Europa y América"],
    ["ITX.MC", "Industria de Diseño Textil, S.A. (Inditex)", "EUROPE", "EUR", "España", "Consumo / Moda", "Líder mundial en distribución textil y comercio digital integrado"],
    ["ASML.AS", "ASML Holding N.V.", "EUROPE", "EUR", "Países Bajos", "Semiconductores", "Monopolio de litografía ultravioleta extrema (EUV) para semiconductores"],
    ["SAP.DE", "SAP SE", "EUROPE", "EUR", "Alemania", "Software Empresarial", "Plataforma líder global de planificación de recursos empresariales (ERP)"],
]

# Dataset oficial de 55 transacciones verificadas (enero 2024 - junio 2026)
SAMPLE_MOVIMIENTOS = [
    ["2024-01-15", "AAPL", "COMPRA", 10.00, 185.00, 1.50, "USD", "Compra inicial 10 acc Apple"],
    ["2024-01-18", "SAN.MC", "COMPRA", 500.00, 3.80, 4.00, "EUR", "Entrada en Santander 500 acc"],
    ["2024-01-22", "NVDA", "COMPRA", 15.00, 120.00, 1.50, "USD", "Compra inicial Nvidia 15 acc"],
    ["2024-02-05", "ITX.MC", "COMPRA", 50.00, 39.50, 3.00, "EUR", "Compra inicial Inditex 50 acc"],
    ["2024-02-15", "AMZN", "COMPRA", 15.00, 170.00, 1.50, "USD", "Compra inicial Amazon 15 acc"],
    ["2024-03-01", "AAPL", "COMPRA", 10.00, 175.00, 1.50, "USD", "Segunda compra Apple 10 acc (promedio a la baja)"],
    ["2024-03-05", "ASML.AS", "COMPRA", 5.00, 860.00, 5.00, "EUR", "Compra ASML Amsterdam 5 acc"],
    ["2024-03-12", "TTWO", "COMPRA", 20.00, 148.00, 1.50, "USD", "Compra Take-Two 20 acc"],
    ["2024-03-20", "KMI", "COMPRA", 100.00, 18.20, 1.50, "USD", "Compra Kinder Morgan 100 acc"],
    ["2024-04-05", "MDB", "COMPRA", 10.00, 365.00, 1.50, "USD", "Compra MongoDB 10 acc"],
    ["2024-04-12", "BBVA.MC", "COMPRA", 150.00, 10.20, 3.00, "EUR", "Compra BBVA en Bolsa de Madrid 150 acc"],
    ["2024-04-18", "SPCX", "COMPRA", 80.00, 25.50, 1.50, "USD", "Compra SPAC ETF SPCX 80 acc"],
    ["2024-04-25", "SAP.DE", "COMPRA", 15.00, 168.00, 4.00, "EUR", "Compra SAP Frankfurt 15 acc"],
    ["2024-05-02", "SAN.MC", "DIVIDENDO", 500.00, 0.095, 0.00, "EUR", "Cobro dividendo complementario Santander"],
    ["2024-05-03", "ITX.MC", "DIVIDENDO", 50.00, 0.77, 0.00, "EUR", "Cobro dividendo Inditex"],
    ["2024-05-08", "ASML.AS", "DIVIDENDO", 5.00, 1.75, 0.00, "EUR", "Cobro dividendo ASML"],
    ["2024-05-15", "AAPL", "DIVIDENDO", 20.00, 0.25, 0.00, "USD", "Cobro dividendo trimestral Apple (20 acc)"],
    ["2024-05-15", "KMI", "DIVIDENDO", 100.00, 0.2875, 0.00, "USD", "Cobro dividendo KMI"],
    ["2024-05-20", "SAP.DE", "DIVIDENDO", 15.00, 2.20, 0.00, "EUR", "Cobro dividendo anual SAP"],
    ["2024-06-18", "NVDA", "COMPRA", 10.00, 130.00, 1.50, "USD", "Segunda compra Nvidia 10 acc"],
    ["2024-06-28", "AAPL", "COMISION", 0.00, 0.00, 2.00, "USD", "Comisión semestral custodia cuenta US"],
    ["2024-07-10", "AAPL", "VENTA", 5.00, 225.00, 1.50, "USD", "Venta parcial 5 acc Apple con beneficio"],
    ["2024-08-15", "KMI", "DIVIDENDO", 100.00, 0.2875, 0.00, "USD", "Cobro dividendo KMI"],
    ["2024-08-20", "MDB", "VENTA", 4.00, 310.00, 1.50, "USD", "Venta parcial 4 acc MongoDB"],
    ["2024-09-20", "SAN.MC", "VENTA", 200.00, 4.60, 3.50, "EUR", "Venta parcial 200 acc Santander con beneficio"],
    ["2024-10-10", "BBVA.MC", "DIVIDENDO", 150.00, 0.29, 0.00, "EUR", "Cobro dividendo BBVA a cuenta"],
    ["2024-10-15", "ASML.AS", "COMPRA", 3.00, 720.00, 4.00, "EUR", "Aumento posición ASML en corrección 3 acc"],
    ["2024-11-04", "ITX.MC", "DIVIDENDO", 50.00, 0.77, 0.00, "EUR", "Cobro dividendo extraordinario Inditex"],
    ["2024-11-04", "SAN.MC", "DIVIDENDO", 300.00, 0.10, 0.00, "EUR", "Cobro dividendo Santander sobre 300 acc vivas"],
    ["2024-11-15", "AAPL", "DIVIDENDO", 15.00, 0.25, 0.00, "USD", "Cobro dividendo Apple sobre 15 acc vivas"],
    ["2024-11-15", "KMI", "DIVIDENDO", 100.00, 0.2875, 0.00, "USD", "Cobro dividendo trimestral KMI"],
    ["2024-12-10", "NVDA", "VENTA", 5.00, 145.00, 1.50, "USD", "Venta parcial 5 acc Nvidia con beneficio"],
    ["2024-12-20", "SPCX", "DIVIDENDO", 80.00, 0.15, 0.00, "USD", "Dividendo distribución SPCX"],
    ["2024-12-30", "SAN.MC", "COMISION", 0.00, 0.00, 5.00, "EUR", "Comisión mantenimiento custodia broker BME"],
    ["2025-01-20", "ITX.MC", "COMPRA", 25.00, 48.00, 2.50, "EUR", "Aumento posición Inditex 25 acc"],
    ["2025-02-10", "AMZN", "COMPRA", 10.00, 210.00, 1.50, "USD", "Segunda compra Amazon 10 acc"],
    ["2025-02-15", "KMI", "DIVIDENDO", 100.00, 0.2875, 0.00, "USD", "Cobro dividendo KMI"],
    ["2025-03-25", "NVDA", "DIVIDENDO", 20.00, 0.01, 0.00, "USD", "Cobro dividendo trimestral Nvidia"],
    ["2025-04-10", "BBVA.MC", "DIVIDENDO", 150.00, 0.39, 0.00, "EUR", "Cobro dividendo complementario BBVA"],
    ["2025-04-10", "TTWO", "COMPRA", 10.00, 162.00, 1.50, "USD", "Segunda compra Take-Two 10 acc"],
    ["2025-05-05", "SAN.MC", "DIVIDENDO", 300.00, 0.105, 0.00, "EUR", "Cobro dividendo Santander"],
    ["2025-05-15", "AAPL", "DIVIDENDO", 15.00, 0.26, 0.00, "USD", "Cobro dividendo trimestral Apple incrementado"],
    ["2025-06-15", "SAP.DE", "COMPRA", 10.00, 180.00, 3.50, "EUR", "Segunda compra SAP 10 acc"],
    ["2025-06-30", "SAN.MC", "COMISION", 0.00, 0.00, 5.00, "EUR", "Custodia semestral broker BME"],
    ["2025-08-15", "KMI", "DIVIDENDO", 100.00, 0.29, 0.00, "USD", "Cobro dividendo trimestral KMI"],
    ["2025-09-15", "AAPL", "COMPRA", 5.00, 215.00, 1.50, "USD", "Aumento posición Apple 5 acc"],
    ["2025-10-10", "BBVA.MC", "DIVIDENDO", 150.00, 0.32, 0.00, "EUR", "Cobro dividendo BBVA a cuenta"],
    ["2025-11-03", "ITX.MC", "DIVIDENDO", 75.00, 0.80, 0.00, "EUR", "Cobro dividendo Inditex sobre 75 acc vivas"],
    ["2025-12-22", "SPCX", "DIVIDENDO", 80.00, 0.16, 0.00, "USD", "Dividendo distribución SPCX"],
    ["2026-01-15", "SAN.MC", "DIVIDENDO", 300.00, 0.11, 0.00, "EUR", "Cobro dividendo Santander a cuenta"],
    ["2026-02-18", "AAPL", "DIVIDENDO", 20.00, 0.26, 0.00, "USD", "Cobro dividendo trimestral Apple"],
    ["2026-03-10", "BBVA.MC", "DIVIDENDO", 150.00, 0.41, 0.00, "EUR", "Cobro dividendo BBVA complementario"],
    ["2026-04-15", "NVDA", "COMPRA", 5.00, 135.00, 1.50, "USD", "Aumento posición Nvidia 5 acc"],
    ["2026-05-18", "ITX.MC", "DIVIDENDO", 75.00, 0.85, 0.00, "EUR", "Cobro dividendo Inditex"],
    ["2026-06-30", "SAN.MC", "COMISION", 0.00, 0.00, 5.00, "EUR", "Custodia semestral broker BME 2026"],
]


def _apply_activos_styles_and_validation(ws: Any) -> None:
    """Configura cabeceras, estilos y reglas de validación en la hoja Activos."""
    ws.views.sheetView[0].showGridLines = True
    ws.row_dimensions[1].height = 26

    for col_idx, h in enumerate(ACTIVOS_HEADERS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = ALIGN_HEADER

    # Regla de validación: Mercado
    dv_mercado = DataValidation(type="list", formula1='"US,EUROPE"', allow_blank=False)
    dv_mercado.promptTitle = "Mercado"
    dv_mercado.prompt = "Seleccione 'US' o 'EUROPE'"
    dv_mercado.errorTitle = "Entrada inválida"
    dv_mercado.error = "Debe ser US o EUROPE"
    ws.add_data_validation(dv_mercado)
    dv_mercado.add("C2:C1000")

    # Regla de validación: Divisa
    dv_divisa = DataValidation(type="list", formula1='"USD,EUR"', allow_blank=False)
    dv_divisa.promptTitle = "Divisa"
    dv_divisa.prompt = "Seleccione 'USD' o 'EUR'"
    dv_divisa.errorTitle = "Entrada inválida"
    dv_divisa.error = "Debe ser USD o EUR"
    ws.add_data_validation(dv_divisa)
    dv_divisa.add("D2:D1000")


def _apply_movimientos_styles_and_validation(ws: Any) -> None:
    """Configura cabeceras, estilos y reglas de validación en la hoja Movimientos."""
    ws.views.sheetView[0].showGridLines = True
    ws.row_dimensions[1].height = 26

    for col_idx, h in enumerate(MOVIMIENTOS_HEADERS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = ALIGN_HEADER

    # Regla de validación: Tipo de Movimiento
    dv_tipo = DataValidation(type="list", formula1='"COMPRA,VENTA,DIVIDENDO,COMISION"', allow_blank=False)
    dv_tipo.promptTitle = "Tipo de Movimiento"
    dv_tipo.prompt = "Seleccione COMPRA, VENTA, DIVIDENDO o COMISION"
    dv_tipo.errorTitle = "Tipo Inválido"
    dv_tipo.error = "Debe ser COMPRA, VENTA, DIVIDENDO o COMISION"
    ws.add_data_validation(dv_tipo)
    dv_tipo.add("C2:C1000")

    # Regla de validación: Divisa
    dv_divisa = DataValidation(type="list", formula1='"USD,EUR"', allow_blank=False)
    dv_divisa.promptTitle = "Divisa"
    dv_divisa.prompt = "Seleccione USD o EUR"
    dv_divisa.errorTitle = "Divisa Inválida"
    dv_divisa.error = "Debe ser USD o EUR"
    ws.add_data_validation(dv_divisa)
    dv_divisa.add("G2:G1000")


def _auto_adjust_columns(ws: Any) -> None:
    """Ajusta dinámicamente el ancho de columnas según el contenido de las celdas."""
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = 0
        for cell in col:
            if cell.value is not None:
                if isinstance(cell.value, (datetime.date, datetime.datetime)):
                    val_len = 10
                elif isinstance(cell.value, float):
                    val_len = len(f"{cell.value:,.2f}") + 3
                else:
                    val_len = len(str(cell.value))
                max_len = max(max_len, val_len)
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 45)


def _populate_activos_data(ws: Any, rows: List[List[Any]]) -> None:
    """Inserta y formatea las filas de datos en la hoja Activos."""
    for r_idx, row_data in enumerate(rows, start=2):
        ws.row_dimensions[r_idx].height = 20
        for c_idx, val in enumerate(row_data, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = DATA_FONT
            cell.border = THIN_BORDER
            # Alineación por columna
            if c_idx in (1, 3, 4):  # Ticker, Mercado, Divisa
                cell.alignment = ALIGN_CENTER
            else:  # Nombre, Pais, Sector, Notas
                cell.alignment = ALIGN_LEFT


def _populate_movimientos_data(ws: Any, rows: List[List[Any]]) -> None:
    """Inserta y formatea las filas de datos en la hoja Movimientos."""
    for r_idx, row_data in enumerate(rows, start=2):
        ws.row_dimensions[r_idx].height = 20
        currency = str(row_data[6]).strip().upper() if len(row_data) > 6 else "USD"
        curr_fmt = '#,##0.00 $' if currency == "USD" else '#,##0.00 €'

        for c_idx, val in enumerate(row_data, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = DATA_FONT
            cell.border = THIN_BORDER

            # Alineación y formato numérico por columna
            if c_idx == 1:  # Fecha
                cell.alignment = ALIGN_CENTER
                cell.number_format = 'YYYY-MM-DD'
            elif c_idx in (2, 3, 7):  # Ticker, Tipo, Divisa
                cell.alignment = ALIGN_CENTER
            elif c_idx == 4:  # Cantidad
                cell.alignment = ALIGN_RIGHT
                cell.number_format = '#,##0.00'
            elif c_idx in (5, 6):  # Precio, Comisión
                cell.alignment = ALIGN_RIGHT
                cell.number_format = curr_fmt
            else:  # Notas
                cell.alignment = ALIGN_LEFT


def create_empty_template(destination: Optional[Union[str, Path, BinaryIO]] = None) -> openpyxl.Workbook:
    """
    Crea una plantilla limpia con hojas Activos y Movimientos, validaciones y estilos, sin datos.
    """
    wb = openpyxl.Workbook()
    ws_activos = wb.active
    ws_activos.title = "Activos"
    _apply_activos_styles_and_validation(ws_activos)
    _auto_adjust_columns(ws_activos)

    ws_movs = wb.create_sheet(title="Movimientos")
    _apply_movimientos_styles_and_validation(ws_movs)
    _auto_adjust_columns(ws_movs)

    if destination:
        if isinstance(destination, (str, Path)):
            Path(destination).parent.mkdir(parents=True, exist_ok=True)
        wb.save(destination)

    return wb


def create_sample_portfolio(destination: Optional[Union[str, Path, BinaryIO]] = None) -> openpyxl.Workbook:
    """
    Genera la cartera de ejemplo completa con los 12 activos (8 migrados + 4 europeos)
    y las 55 transacciones verificadas, formateadas y listas para su uso.
    """
    wb = openpyxl.Workbook()

    # 1. Hoja Activos
    ws_activos = wb.active
    ws_activos.title = "Activos"
    _apply_activos_styles_and_validation(ws_activos)
    _populate_activos_data(ws_activos, SAMPLE_ACTIVOS)
    _auto_adjust_columns(ws_activos)

    # 2. Hoja Movimientos
    ws_movs = wb.create_sheet(title="Movimientos")
    _apply_movimientos_styles_and_validation(ws_movs)
    _populate_movimientos_data(ws_movs, SAMPLE_MOVIMIENTOS)
    _auto_adjust_columns(ws_movs)

    if destination:
        if isinstance(destination, (str, Path)):
            Path(destination).parent.mkdir(parents=True, exist_ok=True)
        wb.save(destination)

    return wb


def generate_portfolio_template(
    output_path: Optional[Union[str, Path]] = None,
    sample: bool = False
) -> bytes:
    """
    Genera el archivo binario Excel (.xlsx) de la plantilla.
    Si sample=True, rellena la cartera con los 12 activos y 55 movimientos.
    Si sample=False, retorna la plantilla vacía.
    Si output_path se proporciona, persiste el archivo en disco.
    Retorna siempre los bytes del libro generado.
    """
    if sample:
        wb = create_sample_portfolio()
    else:
        wb = create_empty_template()

    buf = io.BytesIO()
    wb.save(buf)
    content = buf.getvalue()

    if output_path:
        dest_path = Path(output_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(content)

    return content
