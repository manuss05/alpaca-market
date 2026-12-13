"""
Módulo: src/portfolio/parser.py
Responsabilidad: Lectura sintáctica y normalización de archivos Excel de cartera (.xlsx).
Soporta formatos en disco (str, Path), flujos en memoria (io.BytesIO) y bytes crudos.
Soporta tanto la estructura canónica ('Activos' y 'Movimientos') como el diseño multi-pestaña legacy.
"""

from datetime import datetime, date
import io
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import openpyxl
from openpyxl.utils.datetime import from_excel

from src.portfolio.models import ValidationIssue

SUPPORTED_CURRENCIES = {"USD", "EUR", "GBP", "CHF"}
SUPPORTED_MARKETS = {"US", "EU", "EUROPE"}
VALID_TRANS_TYPES = {"COMPRA", "VENTA", "DIVIDENDO", "COMISION", "BUY", "SELL", "DIVIDEND", "FEE"}

TYPE_TRANSLATION = {
    "BUY": "COMPRA",
    "SELL": "VENTA",
    "DIVIDEND": "DIVIDENDO",
    "FEE": "COMISION",
    "COMISIÓN": "COMISION",
}


def normalize_file_input(
    file_input: Union[str, Path, io.BytesIO, bytes, Any]
) -> Tuple[Optional[io.BytesIO], Optional[str]]:
    """
    Normaliza rutas en disco, flujos en memoria o bytes a un io.BytesIO seguro.
    Retorna (stream, error_msg).
    Garantiza que nunca se produce un crash por tipo no soportado o archivo corrupto.
    """
    if file_input is None:
        return None, "No se ha proporcionado ningún archivo para analizar."

    if isinstance(file_input, bytes):
        if len(file_input) == 0:
            return None, "El archivo Excel está vacío (0 bytes)."
        return io.BytesIO(file_input), None

    if hasattr(file_input, "read"):
        try:
            if hasattr(file_input, "seek") and callable(getattr(file_input, "seek", None)):
                try:
                    file_input.seek(0)
                except Exception:
                    pass

            content = file_input.read()

            if hasattr(file_input, "seek") and callable(getattr(file_input, "seek", None)):
                try:
                    file_input.seek(0)
                except Exception:
                    pass
        except Exception as e:
            return None, f"Error al leer el flujo: {e}"

        if content is None:
            return None, "El flujo de datos no devolvió contenido."

        if isinstance(content, str):
            content = content.encode("utf-8")
        elif not isinstance(content, (bytes, bytearray)):
            return None, f"Tipo de datos devuelto por el flujo no soportado: {type(content).__name__}."

        if len(content) == 0:
            return None, "El archivo Excel está vacío (0 bytes)."
        return io.BytesIO(content), None

    if isinstance(file_input, (str, Path)):
        path = Path(file_input)
        if not path.exists():
            return None, f"El archivo especificado no existe: '{path}'."
        if path.is_dir():
            return None, f"La ruta especificada es un directorio, no un archivo: '{path}'."
        try:
            content = path.read_bytes()
            if len(content) == 0:
                return None, "El archivo Excel está vacío (0 bytes)."
            return io.BytesIO(content), None
        except Exception as e:
            return None, f"Error al abrir el archivo en disco: {e}"

    return None, f"Tipo de entrada no soportado: {type(file_input).__name__}."


def parse_date_value(val: Any) -> Tuple[Optional[str], Optional[str]]:
    """
    Convierte celdas con fechas nativas de Excel, números de serie o texto a ISO YYYY-MM-DD.
    Retorna (fecha_iso, error_msg).
    """
    if val is None or str(val).strip() == "":
        return None, "La fecha no puede estar vacía."

    if isinstance(val, (datetime, date)):
        return val.strftime("%Y-%m-%d"), None

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        try:
            dt = from_excel(val)
            return dt.strftime("%Y-%m-%d"), None
        except Exception:
            return None, f"Número de serie de Excel inválido para fecha: {val}"

    s = str(val).strip()
    formats = ["%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d", "%d.%m.%Y"]
    for fmt in formats:
        try:
            dt = datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%d"), None
        except ValueError:
            pass

    return None, f"Formato de fecha inválido '{s}'. Se esperaba 'YYYY-MM-DD' o fecha Excel válida."


def parse_float_value(val: Any, default: Optional[float] = None) -> Tuple[Optional[float], Optional[str]]:
    """
    Convierte enteros, flotantes o cadenas con signos de moneda y comas a float.
    Rechaza valores no finitos (NaN, Infinity).
    Retorna (valor_float, error_msg).
    """
    if val is None or str(val).strip() == "":
        if default is not None:
            if isinstance(default, (int, float)) and not isinstance(default, bool):
                if math.isnan(default) or math.isinf(default):
                    return None, "El valor por defecto no es un número finito válido."
            return default, None
        return None, "El valor numérico no puede estar vacío."

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        val_f = float(val)
        if math.isnan(val_f) or math.isinf(val_f):
            return None, f"Valor '{val}' no es un número finito válido."
        return val_f, None

    s = str(val).strip().replace("€", "").replace("$", "").replace("£", "").strip()

    # Rechazo explícito de tokens de texto no finitos
    if s.lower().replace("+", "").replace("-", "") in ("nan", "inf", "infinity"):
        return None, f"Valor '{val}' no es un número finito válido."

    try:
        if "," in s and "." in s:
            if s.rfind(",") > s.rfind("."):
                # Formato europeo: 1.250,50 o 1.250.000,50
                s = s.replace(".", "").replace(",", ".")
            else:
                # Formato anglosajón: 1,250.50
                s = s.replace(",", "")
        elif "," in s:
            s = s.replace(",", ".")
        elif "." in s:
            # Separador de miles europeo con punto: ej. '1.000' o '1.250.000'
            if re.match(r"^\d{1,3}(\.\d{3})+$", s):
                s = s.replace(".", "")

        val_float = float(s)
        if math.isnan(val_float) or math.isinf(val_float):
            return None, f"Valor '{val}' no es un número finito válido."
        return val_float, None
    except ValueError:
        return None, f"Valor '{val}' no es un número válido."


def _clean_header_key(val: Any) -> str:
    """Normaliza un nombre de cabecera a minúsculas sin acentos ni espacios."""
    if val is None:
        return ""
    s = str(val).strip().lower()
    replacements = {"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ü": "u"}
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s


def parse_excel_raw(
    wb: openpyxl.Workbook
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[ValidationIssue]]:
    """
    Extrae los registros crudos de las hojas 'Activos' y 'Movimientos' (o multi-pestaña legacy),
    preservando el número físico de fila (1-indexed) de Excel.
    """
    issues: List[ValidationIssue] = []
    raw_assets: List[Dict[str, Any]] = []
    raw_transactions: List[Dict[str, Any]] = []

    sheet_names = wb.sheetnames

    # 1. Procesar Hoja Activos (si existe)
    activos_sheet_name = next(
        (s for s in sheet_names if _clean_header_key(s) in ("activos", "valores", "assets")),
        None
    )

    if activos_sheet_name:
        ws_activos = wb[activos_sheet_name]
        headers: Dict[str, int] = {}
        for col_idx in range(1, ws_activos.max_column + 1):
            cell_val = ws_activos.cell(row=1, column=col_idx).value
            if cell_val is not None:
                clean_h = _clean_header_key(cell_val)
                # Mapear sinónimos
                if clean_h in ("simbolo", "ticker"):
                    clean_h = "ticker"
                elif clean_h in ("nombre", "name", "descripcion"):
                    clean_h = "nombre"
                elif clean_h in ("mercado", "market"):
                    clean_h = "mercado"
                elif clean_h in ("divisa", "moneda", "currency"):
                    clean_h = "divisa"
                elif clean_h in ("pais", "country"):
                    clean_h = "pais"
                elif clean_h in ("sector", "industria"):
                    clean_h = "sector"
                elif clean_h in ("notas", "notes", "comentarios"):
                    clean_h = "notas"
                headers[clean_h] = col_idx

        req_asset_cols = ["ticker", "nombre", "mercado", "divisa"]
        missing_asset_cols = [c for c in req_asset_cols if c not in headers]
        if missing_asset_cols:
            issues.append(ValidationIssue(
                row=1,
                column="Cabecera",
                reason=f"Hoja '{activos_sheet_name}': Faltan las siguientes columnas obligatorias: {missing_asset_cols}.",
                severity="ERROR",
                sheet=activos_sheet_name,
                code="ERR_MISSING_COLUMNS",
            ))
        else:
            for r in range(2, ws_activos.max_row + 1):
                row_vals = [ws_activos.cell(row=r, column=c).value for c in range(1, ws_activos.max_column + 1)]
                if all(v is None or str(v).strip() == "" for v in row_vals):
                    continue

                raw_assets.append({
                    "row": r,
                    "sheet": activos_sheet_name,
                    "ticker": ws_activos.cell(row=r, column=headers["ticker"]).value,
                    "nombre": ws_activos.cell(row=r, column=headers["nombre"]).value,
                    "mercado": ws_activos.cell(row=r, column=headers["mercado"]).value,
                    "divisa": ws_activos.cell(row=r, column=headers["divisa"]).value,
                    "pais": ws_activos.cell(row=r, column=headers["pais"]).value if "pais" in headers else "",
                    "sector": ws_activos.cell(row=r, column=headers["sector"]).value if "sector" in headers else "",
                    "notas": ws_activos.cell(row=r, column=headers["notas"]).value if "notas" in headers else "",
                })

    # 2. Procesar Hoja Movimientos o Multi-hoja Legacy
    mov_sheet_name = next(
        (s for s in sheet_names if _clean_header_key(s) in ("movimientos", "transacciones", "transactions", "ledger")),
        None
    )

    if mov_sheet_name:
        ws_mov = wb[mov_sheet_name]
        headers = {}
        for col_idx in range(1, ws_mov.max_column + 1):
            cell_val = ws_mov.cell(row=1, column=col_idx).value
            if cell_val is not None:
                clean_h = _clean_header_key(cell_val)
                # Mapear sinónimos
                if clean_h in ("fecha", "date"):
                    clean_h = "fecha"
                elif clean_h in ("ticker", "simbolo"):
                    clean_h = "ticker"
                elif clean_h in ("tipo", "type", "operacion"):
                    clean_h = "tipo"
                elif clean_h in ("cantidad", "titulos", "shares", "volumen"):
                    clean_h = "cantidad"
                elif clean_h in ("precio", "price", "cotizacion"):
                    clean_h = "precio"
                elif clean_h in ("comision", "fee", "gastos", "corretaje"):
                    clean_h = "comision"
                elif clean_h in ("divisa", "moneda", "currency"):
                    clean_h = "divisa"
                elif clean_h in ("notas", "notes", "concepto", "comentarios"):
                    clean_h = "notas"
                headers[clean_h] = col_idx

        req_mov_cols = ["fecha", "ticker", "tipo", "cantidad", "precio", "divisa"]
        missing_mov_cols = [c for c in req_mov_cols if c not in headers]
        if missing_mov_cols:
            issues.append(ValidationIssue(
                row=1,
                column="Cabecera",
                reason=f"Hoja '{mov_sheet_name}': Faltan las siguientes columnas obligatorias: {missing_mov_cols}.",
                severity="ERROR",
                sheet=mov_sheet_name,
                code="ERR_MISSING_COLUMNS",
            ))
        else:
            for r in range(2, ws_mov.max_row + 1):
                row_vals = [ws_mov.cell(row=r, column=c).value for c in range(1, ws_mov.max_column + 1)]
                if all(v is None or str(v).strip() == "" for v in row_vals):
                    continue

                raw_transactions.append({
                    "row": r,
                    "sheet": mov_sheet_name,
                    "fecha": ws_mov.cell(row=r, column=headers["fecha"]).value,
                    "ticker": ws_mov.cell(row=r, column=headers["ticker"]).value,
                    "tipo": ws_mov.cell(row=r, column=headers["tipo"]).value,
                    "cantidad": ws_mov.cell(row=r, column=headers["cantidad"]).value,
                    "precio": ws_mov.cell(row=r, column=headers["precio"]).value,
                    "comision": ws_mov.cell(row=r, column=headers["comision"]).value if "comision" in headers else 0.0,
                    "divisa": ws_mov.cell(row=r, column=headers["divisa"]).value,
                    "notas": ws_mov.cell(row=r, column=headers["notas"]).value if "notas" in headers else "",
                })
    else:
        # Modo Multi-Hoja Legacy: Comprobar hojas segregadas ('Compras', 'Ventas', 'Dividendos', 'Comisiones')
        legacy_sheets = [s for s in sheet_names if _clean_header_key(s) in ("compras", "ventas", "dividendos", "comisiones")]
        if not legacy_sheets:
            issues.append(ValidationIssue(
                row=None,
                column="Hojas",
                reason=f"No se encontró la hoja requerida 'Movimientos' (ni hojas alternativas 'Compras'/'Ventas'). Hojas encontradas: {sheet_names}.",
                severity="ERROR",
                code="ERR_MISSING_SHEETS",
            ))
        else:
            # Procesar cada hoja legacy encontrada
            for sheet_name in sheet_names:
                clean_s = _clean_header_key(sheet_name)
                if clean_s not in ("compras", "ventas", "dividendos", "comisiones"):
                    continue

                ws_leg = wb[sheet_name]
                l_headers = {}
                for col_idx in range(1, ws_leg.max_column + 1):
                    val = ws_leg.cell(row=1, column=col_idx).value
                    if val is not None:
                        l_headers[_clean_header_key(val)] = col_idx

                for r in range(2, ws_leg.max_row + 1):
                    row_vals = [ws_leg.cell(row=r, column=c).value for c in range(1, ws_leg.max_column + 1)]
                    if all(v is None or str(v).strip() == "" for v in row_vals):
                        continue

                    # Determinar tipo y valores según la hoja
                    if clean_s == "compras":
                        t_type = "COMPRA"
                        qty = ws_leg.cell(row=r, column=l_headers.get("cantidad", 3)).value
                        px = ws_leg.cell(row=r, column=l_headers.get("precio", 4)).value
                        comm = ws_leg.cell(row=r, column=l_headers["comision"]).value if "comision" in l_headers else 0.0
                    elif clean_s == "ventas":
                        t_type = "VENTA"
                        qty = ws_leg.cell(row=r, column=l_headers.get("cantidad", 3)).value
                        px = ws_leg.cell(row=r, column=l_headers.get("precio", 4)).value
                        comm = ws_leg.cell(row=r, column=l_headers["comision"]).value if "comision" in l_headers else 0.0
                    elif clean_s == "dividendos":
                        t_type = "DIVIDENDO"
                        if "importe" in l_headers or "total" in l_headers or "neto" in l_headers:
                            imp_col = l_headers.get("importe") or l_headers.get("total") or l_headers.get("neto", 4)
                            qty = 1.0
                            px = ws_leg.cell(row=r, column=imp_col).value
                        else:
                            qty = ws_leg.cell(row=r, column=l_headers.get("cantidad", 3)).value
                            px = ws_leg.cell(row=r, column=l_headers.get("precio", 4)).value
                        comm = ws_leg.cell(row=r, column=l_headers["comision"]).value if "comision" in l_headers else 0.0
                    else:  # comisiones
                        t_type = "COMISION"
                        imp_col = l_headers.get("importe") or l_headers.get("comision") or l_headers.get("gastos", 3)
                        qty = 0.0
                        px = 0.0
                        comm = ws_leg.cell(row=r, column=imp_col).value

                    raw_transactions.append({
                        "row": r,
                        "sheet": sheet_name,
                        "fecha": ws_leg.cell(row=r, column=l_headers.get("fecha", 1)).value,
                        "ticker": ws_leg.cell(row=r, column=l_headers.get("ticker", 2)).value,
                        "tipo": t_type,
                        "cantidad": qty,
                        "precio": px,
                        "comision": comm,
                        "divisa": ws_leg.cell(row=r, column=l_headers.get("divisa", 5)).value if "divisa" in l_headers else "EUR",
                        "notas": ws_leg.cell(row=r, column=l_headers["notas"]).value if "notas" in l_headers else "",
                    })

    return raw_assets, raw_transactions, issues
