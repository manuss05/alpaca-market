"""
Módulo: src/portfolio/validator.py
Responsabilidad: Motor de validación exhaustivo para archivos Excel de cartera.
Aplica las 12 reglas de validación sintáctica, semántica y cronológica.
Garantía absoluta de no-caída (zero-crash): siempre retorna un ValidationResult estructurado.
"""

from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import openpyxl

from src.portfolio.models import (
    AssetInfo,
    Transaction,
    ValidationIssue,
    ValidationResult,
)
from src.portfolio.parser import (
    normalize_file_input,
    parse_date_value,
    parse_float_value,
    parse_excel_raw,
    SUPPORTED_CURRENCIES,
    SUPPORTED_MARKETS,
    TYPE_TRANSLATION,
)


def _validate_portfolio_excel_impl(file_input: Union[str, Path, Any]) -> ValidationResult:
    """
    Lógica interna exhaustiva de validación de archivo de cartera Excel.
    """
    issues: List[ValidationIssue] = []

    # 1. Normalización de entrada
    stream, err = normalize_file_input(file_input)
    if err:
        return ValidationResult(
            is_valid=False,
            issues=[
                ValidationIssue(
                    row=None,
                    column="Archivo",
                    reason=err,
                    severity="ERROR",
                    code="ERR_FILE",
                )
            ],
            assets=[],
            transactions=[],
        )

    # 2. Cargar libro en memoria con openpyxl
    try:
        wb = openpyxl.load_workbook(stream, data_only=True)
    except Exception as e:
        return ValidationResult(
            is_valid=False,
            issues=[
                ValidationIssue(
                    row=None,
                    column="Archivo",
                    reason=f"El archivo no es un libro Excel (.xlsx) válido o está dañado: {e}",
                    severity="ERROR",
                    code="ERR_CORRUPT_FILE",
                )
            ],
            assets=[],
            transactions=[],
        )

    # 3. Extracción de filas crudas
    raw_assets, raw_transactions, raw_issues = parse_excel_raw(wb)
    issues.extend(raw_issues)

    # Si hay errores bloqueantes estructurales a nivel de archivo/hoja, abortar anticipadamente
    if any(i.severity == "ERROR" for i in issues):
        return ValidationResult(
            is_valid=False,
            issues=issues,
            assets=[],
            transactions=[],
        )

    # 4. Validación de filas de la hoja Activos
    assets: List[AssetInfo] = []
    assets_catalog: Dict[str, AssetInfo] = {}

    for item in raw_assets:
        r = item["row"]
        sheet = item["sheet"]
        ticker_raw = item["ticker"]
        name_raw = item["nombre"]
        market_raw = item["mercado"]
        curr_raw = item["divisa"]

        if ticker_raw is None or str(ticker_raw).strip() == "":
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Ticker",
                    reason=f"Fila {r}: El ticker no puede estar vacío.",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_EMPTY_TICKER",
                )
            )
            continue

        ticker = str(ticker_raw).strip().upper()
        if ticker in assets_catalog:
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Ticker",
                    reason=f"Fila {r}: Ticker '{ticker}' duplicado en el catálogo de activos (hoja '{sheet}').",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_DUPLICATE_ASSET",
                )
            )
            continue

        name = str(name_raw).strip() if name_raw else ticker

        if market_raw is None or str(market_raw).strip().upper() not in SUPPORTED_MARKETS:
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Mercado",
                    reason=f"Fila {r}: Mercado '{market_raw}' inválido para el activo '{ticker}'. Permitidos: US, EUROPE, EU.",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_INVALID_MARKET",
                )
            )
            market = "US"
        else:
            market = str(market_raw).strip().upper()
            if market == "EUROPE":
                market = "EU"

        if curr_raw is None or str(curr_raw).strip().upper() not in SUPPORTED_CURRENCIES:
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Divisa",
                    reason=f"Fila {r}: Divisa '{curr_raw}' no soportada para el activo '{ticker}'. Permitidas: USD, EUR, GBP, CHF.",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_UNSUPPORTED_CURRENCY",
                )
            )
            curr = "EUR"
        else:
            curr = str(curr_raw).strip().upper()

        asset = AssetInfo(
            ticker=ticker,
            name=name,
            market=market,
            currency=curr,
            country=str(item.get("pais", "")).strip() if item.get("pais") else "",
            sector=str(item.get("sector", "")).strip() if item.get("sector") else "",
            notes=str(item.get("notas", "")).strip() if item.get("notas") else "",
        )
        assets.append(asset)
        assets_catalog[ticker] = asset

    # 5. Validación de filas de Movimientos
    valid_transactions: List[Transaction] = []
    has_asset_catalog = len(assets_catalog) > 0
    today_str = date.today().strftime("%Y-%m-%d")

    for item in raw_transactions:
        r = item["row"]
        sheet = item["sheet"]
        row_has_error = False

        # 5.1 Ticker
        ticker_val = item["ticker"]
        if ticker_val is None or str(ticker_val).strip() == "":
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Ticker",
                    reason=f"Fila {r}: El ticker no puede estar vacío (símbolo de activo requerido).",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_EMPTY_TICKER",
                )
            )
            row_has_error = True
            ticker = ""
        else:
            ticker = str(ticker_val).strip().upper()
            if has_asset_catalog and ticker not in assets_catalog:
                issues.append(
                    ValidationIssue(
                        row=r,
                        column="Ticker",
                        reason=f"Fila {r}: El ticker '{ticker}' no está registrado en el catálogo de la hoja 'Activos'.",
                        severity="ERROR",
                        sheet=sheet,
                        code="ERR_UNKNOWN_TICKER",
                    )
                )
                row_has_error = True

        # 5.2 Fecha
        date_iso, date_err = parse_date_value(item["fecha"])
        if date_err:
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Fecha",
                    reason=f"Fila {r}: {date_err}",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_INVALID_DATE",
                    value=item["fecha"],
                )
            )
            row_has_error = True
        elif date_iso and date_iso > today_str:
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Fecha",
                    reason=f"Fila {r}: La fecha '{date_iso}' es futura (posterior a la fecha actual {today_str}).",
                    severity="WARNING",
                    sheet=sheet,
                    code="ERR_FUTURE_DATE",
                    value=date_iso,
                )
            )

        # 5.3 Tipo de Operación
        tipo_raw = item["tipo"]
        if tipo_raw is None or str(tipo_raw).strip() == "":
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Tipo",
                    reason=f"Fila {r}: El tipo de operación no puede estar vacío. Valores permitidos: COMPRA, VENTA, DIVIDENDO, COMISION.",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_INVALID_TYPE",
                )
            )
            row_has_error = True
            trans_type = "COMPRA"
        else:
            norm_type = str(tipo_raw).strip().upper()
            norm_type = TYPE_TRANSLATION.get(norm_type, norm_type)
            if norm_type not in ("COMPRA", "VENTA", "DIVIDENDO", "COMISION"):
                issues.append(
                    ValidationIssue(
                        row=r,
                        column="Tipo",
                        reason=f"Fila {r}: Tipo de operación inválido '{tipo_raw}'. Valores permitidos: COMPRA, VENTA, DIVIDENDO, COMISION.",
                        severity="ERROR",
                        sheet=sheet,
                        code="ERR_INVALID_TYPE",
                        value=tipo_raw,
                    )
                )
                row_has_error = True
            trans_type = norm_type

        # 5.4 Cantidad
        qty, qty_err = parse_float_value(item["cantidad"])
        if qty_err:
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Cantidad",
                    reason=f"Fila {r}: La cantidad '{item['cantidad']}' no es un número válido.",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_NON_NUMERIC_QTY",
                    value=item["cantidad"],
                )
            )
            row_has_error = True
            qty = 0.0
        else:
            if trans_type in ("COMPRA", "VENTA") and qty <= 0.0:
                issues.append(
                    ValidationIssue(
                        row=r,
                        column="Cantidad",
                        reason=f"Fila {r}: La cantidad en una operación de {trans_type} debe ser estrictamente positiva mayor que cero (> 0) (recibido: {qty}).",
                        severity="ERROR",
                        sheet=sheet,
                        code="ERR_NEGATIVE_QTY",
                        value=qty,
                    )
                )
                row_has_error = True
            elif qty < 0.0:
                issues.append(
                    ValidationIssue(
                        row=r,
                        column="Cantidad",
                        reason=f"Fila {r}: La cantidad no puede ser negativa (recibido: {qty}).",
                        severity="ERROR",
                        sheet=sheet,
                        code="ERR_NEGATIVE_QTY",
                        value=qty,
                    )
                )
                row_has_error = True

        # 5.5 Precio
        px, px_err = parse_float_value(item["precio"])
        if px_err:
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Precio",
                    reason=f"Fila {r}: El precio '{item['precio']}' no es un número válido.",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_NON_NUMERIC_PRICE",
                    value=item["precio"],
                )
            )
            row_has_error = True
            px = 0.0
        else:
            if px < 0.0:
                issues.append(
                    ValidationIssue(
                        row=r,
                        column="Precio",
                        reason=f"Fila {r}: El precio no puede ser negativo (debe ser mayor o igual a cero, recibido: {px}).",
                        severity="ERROR",
                        sheet=sheet,
                        code="ERR_NEGATIVE_PRICE",
                        value=px,
                    )
                )
                row_has_error = True
            elif trans_type in ("COMPRA", "VENTA") and px == 0.0:
                issues.append(
                    ValidationIssue(
                        row=r,
                        column="Precio",
                        reason=f"Fila {r}: El precio en una operación de {trans_type} debe ser estrictamente positivo mayor que cero (recibido: {px}).",
                        severity="ERROR",
                        sheet=sheet,
                        code="ERR_ZERO_PRICE",
                        value=px,
                    )
                )
                row_has_error = True

        # 5.6 Comisión
        comm, comm_err = parse_float_value(item.get("comision"), default=0.0)
        if comm_err:
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Comision",
                    reason=f"Fila {r}: La comisión '{item.get('comision')}' no es un número válido.",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_NON_NUMERIC_COMM",
                    value=item.get("comision"),
                )
            )
            row_has_error = True
            comm = 0.0
        elif comm < 0.0:
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Comision",
                    reason=f"Fila {r}: La comisión no puede ser negativa (debe ser >= 0, recibido: {comm}).",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_NEGATIVE_COMMISSION",
                    value=comm,
                )
            )
            row_has_error = True

        # 5.7 Divisa
        curr_val = item["divisa"]
        if curr_val is None or str(curr_val).strip() == "":
            issues.append(
                ValidationIssue(
                    row=r,
                    column="Divisa",
                    reason=f"Fila {r}: La divisa no puede estar vacía.",
                    severity="ERROR",
                    sheet=sheet,
                    code="ERR_EMPTY_CURRENCY",
                )
            )
            row_has_error = True
            curr = "EUR"
        else:
            curr = str(curr_val).strip().upper()
            if curr not in SUPPORTED_CURRENCIES:
                issues.append(
                    ValidationIssue(
                        row=r,
                        column="Divisa",
                        reason=f"Fila {r}: Divisa '{curr}' no soportada. Permitidas: USD, EUR, GBP, CHF.",
                        severity="ERROR",
                        sheet=sheet,
                        code="ERR_UNSUPPORTED_CURRENCY",
                        value=curr,
                    )
                )
                row_has_error = True
            elif has_asset_catalog and ticker in assets_catalog:
                asset_curr = assets_catalog[ticker].currency
                if curr != asset_curr:
                    issues.append(
                        ValidationIssue(
                            row=r,
                            column="Divisa",
                            reason=f"Fila {r}: Discrepancia (mismatch) de divisa para el ticker '{ticker}': la operación especifica '{curr}' pero el activo está registrado con '{asset_curr}' en 'Activos' (no coincide con la moneda declarada).",
                            severity="ERROR",
                            sheet=sheet,
                            code="ERR_CURRENCY_MISMATCH",
                            value=curr,
                        )
                    )
                    row_has_error = True

        if not row_has_error and date_iso is not None:
            tx = Transaction(
                id=None,
                date=date_iso,
                ticker=ticker,
                trans_type=trans_type,
                quantity=qty,
                price=px,
                commission=comm,
                currency=curr,
                notes=str(item.get("notas", "")).strip() if item.get("notas") else "",
                excel_row=r,
            )
            valid_transactions.append(tx)

    # 6. Inferencia de activos si no se proveyó hoja Activos
    if not has_asset_catalog and valid_transactions:
        inferred: Dict[str, AssetInfo] = {}
        for tx in valid_transactions:
            if tx.ticker and tx.ticker not in inferred:
                mkt = "EU" if any(tx.ticker.endswith(sfx) for sfx in (".MC", ".DE", ".AS", ".PA", ".L", ".MI", ".SW")) else "US"
                inferred[tx.ticker] = AssetInfo(
                    ticker=tx.ticker,
                    name=tx.ticker,
                    market=mkt,
                    currency=tx.currency,
                    country="España" if ".MC" in tx.ticker else ("Alemania" if ".DE" in tx.ticker else "Estados Unidos"),
                    sector="General",
                )
        assets = list(inferred.values())

    # 7. Comprobación de Cronología y Estado Contable (Sobreventas)
    # 7.1 Advertencia de orden cronológico físico en el archivo
    for idx in range(1, len(valid_transactions)):
        prev_tx = valid_transactions[idx - 1]
        curr_tx = valid_transactions[idx]
        if curr_tx.date < prev_tx.date:
            issues.append(
                ValidationIssue(
                    row=curr_tx.excel_row,
                    column="Fecha",
                    reason=f"Fila {curr_tx.excel_row}: La fecha '{curr_tx.date}' no sigue orden cronológico respecto a la fila anterior '{prev_tx.date}'. Se ordenará cronológicamente para el cálculo de saldos.",
                    severity="WARNING",
                    sheet="Movimientos",
                    code="WARN_CHRONOLOGY",
                )
            )

    # 7.2 Simulación de posición acumulada por activo
    # Prioridad intradía: COMPRA (0) -> DIVIDENDO (1) -> COMISION (2) -> VENTA (3)
    type_priority = {"COMPRA": 0, "DIVIDENDO": 1, "COMISION": 2, "VENTA": 3}
    sorted_txs = sorted(
        valid_transactions,
        key=lambda t: (t.date, type_priority.get(t.trans_type, 1), t.excel_row or 0)
    )

    positions = defaultdict(float)

    for tx in sorted_txs:
        t_sym = tx.ticker
        cur_pos = positions[t_sym]

        if tx.trans_type == "COMPRA":
            positions[t_sym] += tx.quantity

        elif tx.trans_type == "VENTA":
            if cur_pos <= 1e-9:
                issues.append(
                    ValidationIssue(
                        row=tx.excel_row,
                        column="Cantidad",
                        reason=f"Fila {tx.excel_row}: Venta en descubierto no permitida: la posición actual es 0 (o inexistente) para el ticker {t_sym} en fecha {tx.date}.",
                        severity="ERROR",
                        sheet="Movimientos",
                        code="ERR_OVERSELLING",
                        value=tx.quantity,
                    )
                )
                positions[t_sym] = max(0.0, cur_pos - tx.quantity)
            elif tx.quantity > cur_pos + 1e-6:
                issues.append(
                    ValidationIssue(
                        row=tx.excel_row,
                        column="Cantidad",
                        reason=f"Fila {tx.excel_row}: Cantidad de venta ({tx.quantity}) supera la posición acumulada disponible ({cur_pos}) para el ticker {t_sym} en fecha {tx.date} (venta en descubierto no permitida).",
                        severity="ERROR",
                        sheet="Movimientos",
                        code="ERR_OVERSELLING",
                        value=tx.quantity,
                    )
                )
                positions[t_sym] = max(0.0, cur_pos - tx.quantity)
            else:
                positions[t_sym] -= tx.quantity
                if abs(positions[t_sym]) < 1e-9:
                    positions[t_sym] = 0.0

        elif tx.trans_type == "DIVIDENDO":
            if cur_pos <= 1e-9:
                issues.append(
                    ValidationIssue(
                        row=tx.excel_row,
                        column="Cantidad",
                        reason=f"Fila {tx.excel_row}: Se ha registrado un dividendo para '{t_sym}' en fecha {tx.date}, pero la posición acumulada calculada es de 0 acciones.",
                        severity="WARNING",
                        sheet="Movimientos",
                        code="WARN_DIVIDEND_ZERO",
                    )
                )

    # Validez global: True si no existe ningún issue con severidad ERROR
    has_errors = any(i.severity.upper() == "ERROR" for i in issues)

    return ValidationResult(
        is_valid=(not has_errors),
        issues=issues,
        assets=assets,
        transactions=valid_transactions,
    )


def validate_portfolio_excel(file_input: Union[str, Path, Any]) -> ValidationResult:
    """
    Función pública principal. Valida exhaustivamente un archivo de cartera Excel.
    Garantía absoluta de no caída (zero-crash): NUNCA lanza excepciones no capturadas.
    Retorna un ValidationResult con is_valid, issues, assets y transactions.
    """
    try:
        return _validate_portfolio_excel_impl(file_input)
    except Exception as e:
        return ValidationResult(
            is_valid=False,
            issues=[
                ValidationIssue(
                    row=1,
                    column="Archivo",
                    reason=f"Error inesperado al validar archivo: {e}",
                    severity="ERROR",
                    code="ERR_FILE",
                )
            ],
            assets=[],
            transactions=[],
        )
