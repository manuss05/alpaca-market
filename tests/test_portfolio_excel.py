"""
Suite de Pruebas Automatizadas para el Motor de Validación y Plantillas Excel de Cartera (Hito 1).

Cubre:
- Generación de plantilla limpia y validación de su estructura y estilos openpyxl.
- Validación completa de la cartera de ejemplo migrada (8 tickers de seguimiento + Europa).
- Matriz completa de errores fila/motivo (casos a - i).
- Robustez, normalización de espacios/mayúsculas, acumulación de múltiples errores y soporte legacy.
- Soporte para polimorfismo de entradas: rutas físicas (str, Path), bytes y flujos io.BytesIO.
- 100% de ejecución offline y sin credenciales.
"""

import io
import datetime
import openpyxl
import pytest
from pathlib import Path
from typing import Any, Dict, List, Optional

# Módulos bajo prueba (Hito 1)
from src.portfolio.models import (
    AssetInfo,
    Transaction,
    ValidationIssue,
    ValidationResult,
)
from src.portfolio.template import (
    ACTIVOS_HEADERS,
    MOVIMIENTOS_HEADERS,
    generate_portfolio_template,
    create_empty_template,
    create_sample_portfolio,
)
from src.portfolio.validator import validate_portfolio_excel


# ============================================================================
# Helper de Generación de Excel en Memoria (ExcelTestBuilder)
# ============================================================================

DEFAULT_ACTIVOS_HEADERS = list(ACTIVOS_HEADERS)
DEFAULT_MOVIMIENTOS_HEADERS = list(MOVIMIENTOS_HEADERS)


class ExcelTestBuilder:
    """Builder fluido para generar libros Excel en memoria durante los tests."""

    def __init__(self):
        self.activos_headers: List[str] = list(DEFAULT_ACTIVOS_HEADERS)
        self.movimientos_headers: List[str] = list(DEFAULT_MOVIMIENTOS_HEADERS)
        self.activos_rows: Optional[List[List[Any]]] = []
        self.movimientos_rows: Optional[List[List[Any]]] = []
        self.custom_sheets: Dict[str, List[List[Any]]] = {}

    def with_default_activos(self) -> "ExcelTestBuilder":
        """Pre-carga un catálogo de activos representativos para las pruebas."""
        self.activos_rows = [
            ["AAPL", "Apple Inc.", "US", "USD", "Estados Unidos", "Tecnología", "Tech leader"],
            ["NVDA", "NVIDIA Corporation", "US", "USD", "Estados Unidos", "Semiconductores", "AI hardware"],
            ["BBVA.MC", "Banco Bilbao Vizcaya Argentaria", "EUROPE", "EUR", "España", "Finanzas", "Banco español"],
            ["SAN.MC", "Banco Santander", "EUROPE", "EUR", "España", "Finanzas", "Banco español"],
            ["AMZN", "Amazon.com Inc.", "US", "USD", "Estados Unidos", "Consumo", "E-commerce"],
        ]
        return self

    def add_activo(
        self,
        ticker: Any,
        nombre: Any = "Test Asset",
        mercado: Any = "US",
        divisa: Any = "USD",
        pais: Any = "Estados Unidos",
        sector: Any = "Tecnología",
        notas: Any = "",
    ) -> "ExcelTestBuilder":
        if self.activos_rows is None:
            self.activos_rows = []
        self.activos_rows.append([ticker, nombre, mercado, divisa, pais, sector, notas])
        return self

    def add_movimiento(
        self,
        fecha: Any,
        ticker: Any,
        tipo: Any,
        cantidad: Any,
        precio: Any,
        comision: Any = 0.0,
        divisa: Any = "USD",
        notas: Any = "",
    ) -> "ExcelTestBuilder":
        if self.movimientos_rows is None:
            self.movimientos_rows = []
        self.movimientos_rows.append([fecha, ticker, tipo, cantidad, precio, comision, divisa, notas])
        return self

    def set_activos_headers(self, headers: List[str]) -> "ExcelTestBuilder":
        self.activos_headers = headers
        return self

    def set_movimientos_headers(self, headers: List[str]) -> "ExcelTestBuilder":
        self.movimientos_headers = headers
        return self

    def omit_activos_sheet(self) -> "ExcelTestBuilder":
        self.activos_rows = None
        return self

    def omit_movimientos_sheet(self) -> "ExcelTestBuilder":
        self.movimientos_rows = None
        return self

    def add_custom_sheet(self, sheet_name: str, rows: List[List[Any]]) -> "ExcelTestBuilder":
        self.custom_sheets[sheet_name] = rows
        return self

    def build_bytes(self) -> bytes:
        wb = openpyxl.Workbook()
        wb.remove(wb.active)  # Quitar hoja por defecto

        if self.activos_rows is not None:
            ws_activos = wb.create_sheet(title="Activos")
            ws_activos.append(self.activos_headers)
            for row in self.activos_rows:
                ws_activos.append(row)

        if self.movimientos_rows is not None:
            ws_movs = wb.create_sheet(title="Movimientos")
            ws_movs.append(self.movimientos_headers)
            for row in self.movimientos_rows:
                ws_movs.append(row)

        for sheet_name, rows in self.custom_sheets.items():
            ws = wb.create_sheet(title=sheet_name)
            for row in rows:
                ws.append(row)

        if len(wb.sheetnames) == 0:
            wb.create_sheet(title="Vacia")

        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    def build_file(self, tmp_path: Path, filename: str = "test.xlsx") -> Path:
        path = tmp_path / filename
        path.write_bytes(self.build_bytes())
        return path


# ============================================================================
# Bloque 1: Generación y Validación de Plantilla Limpia
# ============================================================================

def test_generate_clean_template_creates_valid_workbook():
    """Verifica que la plantilla vacía tiene la estructura, hojas y cabeceras esperadas."""
    content = generate_portfolio_template(sample=False)
    assert isinstance(content, bytes)
    assert len(content) > 500

    wb = openpyxl.load_workbook(io.BytesIO(content))
    assert "Activos" in wb.sheetnames
    assert "Movimientos" in wb.sheetnames

    activos_headers = [c.value for c in wb["Activos"][1]]
    movs_headers = [c.value for c in wb["Movimientos"][1]]

    assert activos_headers == DEFAULT_ACTIVOS_HEADERS
    assert movs_headers == DEFAULT_MOVIMIENTOS_HEADERS

    # No debe tener filas de datos
    assert wb["Activos"].max_row == 1
    assert wb["Movimientos"].max_row == 1

    # Reglas de validación presentes
    assert len(wb["Activos"].data_validations.dataValidation) >= 2
    assert len(wb["Movimientos"].data_validations.dataValidation) >= 2


def test_clean_template_validation_roundtrip():
    """Verifica que la plantilla limpia vacía se valida sin errores fatales."""
    content = generate_portfolio_template(sample=False)
    result = validate_portfolio_excel(content)

    assert result.is_valid is True
    assert len(result.errors) == 0
    assert len(result.assets) == 0
    assert len(result.transactions) == 0


def test_generate_template_to_file_path(tmp_path):
    """Verifica la persistencia de la plantilla en disco."""
    dest = tmp_path / "plantilla.xlsx"
    generate_portfolio_template(output_path=str(dest), sample=False)

    assert dest.exists()
    assert dest.stat().st_size > 0
    res = validate_portfolio_excel(str(dest))
    assert res.is_valid is True


# ============================================================================
# Bloque 2: Validación de la Cartera de Ejemplo Migrada
# ============================================================================

def test_validate_cartera_ejemplo_migrated_tickers_and_europe():
    """
    Verifica que la cartera de ejemplo migra los 8 tickers de listado_seguimiento.xlsx
    más las acciones europeas, con cero errores de validación.
    """
    sample_bytes = generate_portfolio_template(sample=True)
    result = validate_portfolio_excel(sample_bytes)

    assert result.is_valid is True, f"Errores encontrados: {[e.reason for e in result.errors]}"
    assert len(result.errors) == 0

    tickers = {a.ticker for a in result.assets}

    # 8 tickers de listado_seguimiento.xlsx
    expected_migrated = {"TTWO", "BBVA.MC", "SPCX", "KMI", "NVDA", "AMZN", "AAPL", "MDB"}
    for t in expected_migrated:
        assert t in tickers, f"Ticker migrado '{t}' no encontrado en Activos"

    # Acciones europeas adicionales
    expected_europe = {"SAN.MC", "ITX.MC", "ASML.AS", "SAP.DE"}
    for t in expected_europe:
        assert t in tickers, f"Acción europea '{t}' no encontrada en Activos"

    # Verificación de transacciones
    assert len(result.transactions) == 55
    trans_types = {tx.trans_type for tx in result.transactions}
    assert "COMPRA" in trans_types
    assert "VENTA" in trans_types
    assert "DIVIDENDO" in trans_types
    assert "COMISION" in trans_types


def test_validate_cartera_ejemplo_static_file():
    """Valida el archivo estático data/cartera_ejemplo.xlsx si ya existe."""
    static_file = Path("data/cartera_ejemplo.xlsx")
    if not static_file.exists():
        pytest.skip("data/cartera_ejemplo.xlsx aún no existe en el repositorio.")

    result = validate_portfolio_excel(static_file)
    assert result.is_valid is True
    assert len(result.errors) == 0
    assert len(result.assets) == 12
    assert len(result.transactions) == 55


# ============================================================================
# Bloque 3: Taxonomía Exhaustiva de Errores (Casos a - i Requeridos)
# ============================================================================

@pytest.mark.parametrize("bad_ticker", ["", "   ", None])
def test_error_empty_ticker_reports_exact_row_and_reason(bad_ticker):
    """Caso a): Ticker vacío en Movimientos reporta fila exacta 2 y motivo."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-15", bad_ticker, "COMPRA", 10.0, 150.0, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue = next((i for i in result.errors if i.row == 2), None)
    assert issue is not None, "No se reportó error en la fila física 2"
    assert issue.column.lower() == "ticker"
    assert any(k in issue.reason.lower() for k in ["vacío", "vacio", "ticker", "símbolo", "simbolo"])


@pytest.mark.parametrize("bad_date", ["invalid_date", "31/02/2026", "2026-99-99", "99999", ""])
def test_error_invalid_date_format_reports_exact_row_and_reason(bad_date):
    """Caso b): Formato de fecha inválido reporta fila exacta 3 y motivo."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-10", "AAPL", "COMPRA", 10.0, 150.0, 1.0, "USD")  # Fila 2 (OK)
        .add_movimiento(bad_date, "AAPL", "COMPRA", 5.0, 160.0, 1.0, "USD")       # Fila 3 (Fallo)
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue = next((i for i in result.errors if i.row == 3), None)
    assert issue is not None, "No se reportó error en la fila física 3"
    assert issue.column.lower() == "fecha"
    assert any(k in issue.reason.lower() for k in ["fecha", "formato", "yyyy-mm-dd", "inválid", "invalid"])


@pytest.mark.parametrize("bad_qty", [-10.0, -1, -0.001, 0.0])
def test_error_negative_quantity_on_purchase_reports_exact_row_and_reason(bad_qty):
    """Caso c): Cantidad negativa o cero en compra reporta fila exacta 2 y motivo."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-15", "AAPL", "COMPRA", bad_qty, 150.0, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue = next((i for i in result.errors if i.row == 2), None)
    assert issue is not None, "No se reportó error en la fila física 2"
    assert issue.column.lower() == "cantidad"
    assert any(k in issue.reason.lower() for k in ["cantidad", "positiv", "mayor que cero", "> 0", ">0"])


def test_error_sale_exceeds_position_reports_exact_row_and_reason():
    """Caso d): Venta que supera la posición disponible reporta fila exacta 3 y motivo."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-10", "AAPL", "COMPRA", 10.0, 150.0, 1.0, "USD")  # Fila 2: +10 AAPL
        .add_movimiento("2026-01-15", "AAPL", "VENTA", 15.0, 160.0, 1.0, "USD")   # Fila 3: -15 AAPL (Fallo)
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue = next((i for i in result.errors if i.row == 3), None)
    assert issue is not None, "No se reportó error en la fila física 3"
    assert issue.column.lower() in ("cantidad", "movimientos", "tipo")
    assert any(k in issue.reason.lower() for k in ["supera", "excede", "posición", "posicion", "disponible", "corto", "descubierto"])
    assert "aapl" in issue.reason.lower()


@pytest.mark.parametrize("bad_price", [-150.0, -0.01])
def test_error_negative_price_reports_exact_row_and_reason(bad_price):
    """Caso e): Precio negativo en transacción reporta fila exacta 2 y motivo."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-15", "AAPL", "COMPRA", 10.0, bad_price, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue = next((i for i in result.errors if i.row == 2), None)
    assert issue is not None, "No se reportó error en la fila física 2"
    assert issue.column.lower() == "precio"
    assert any(k in issue.reason.lower() for k in ["precio", "negativo", "mayor", "positivo"])


@pytest.mark.parametrize("bad_type", ["HOLD", "TRANSFERENCIA", "SWAP", "OTRO", ""])
def test_error_unknown_transaction_type_reports_exact_row_and_reason(bad_type):
    """Caso f): Tipo de transacción desconocido reporta fila exacta 2 y motivo."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-15", "AAPL", bad_type, 10.0, 150.0, 0.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue = next((i for i in result.errors if i.row == 2), None)
    assert issue is not None, "No se reportó error en la fila física 2"
    assert issue.column.lower() == "tipo"
    assert any(k in issue.reason.lower() for k in ["tipo", "permitido", "inválido", "invalido", "compra", "venta"])


def test_error_currency_mismatch_reports_exact_row_and_reason():
    """Caso g): Discordancia de divisa (EUR en transacción para un activo en USD) reporta fila 2 y motivo."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()  # AAPL declarado con Divisa="USD"
        .add_movimiento("2026-01-15", "AAPL", "COMPRA", 10.0, 150.0, 1.0, "EUR")  # Divisa errónea EUR
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue = next((i for i in result.errors if i.row == 2), None)
    assert issue is not None, "No se reportó error en la fila física 2"
    assert issue.column.lower() == "divisa"
    assert any(k in issue.reason.lower() for k in ["divisa", "moneda", "mismatch", "coincide", "usd", "declarad"])


def test_error_missing_required_sheet_movimientos():
    """Caso h.1): Libro sin la hoja obligatoria Movimientos reporta error a nivel de archivo sin romperse."""
    content = ExcelTestBuilder().with_default_activos().omit_movimientos_sheet().build_bytes()
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    assert len(result.errors) >= 1
    assert any("movimientos" in err.reason.lower() for err in result.errors)


def test_error_missing_required_columns():
    """Caso h.2): Hoja Movimientos carente de columnas obligatorias reporta error sin romperse."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .set_movimientos_headers(["Fecha", "Ticker", "Tipo", "Divisa"])  # Faltan Precio y Cantidad
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    assert len(result.errors) >= 1
    reasons = " ".join([e.reason.lower() for e in result.errors])
    assert "precio" in reasons or "cantidad" in reasons


@pytest.mark.parametrize("corrupt_input", [
    b"",
    b"not an excel file",
    b"PK\x03\x04corrupted zip payload",
    "archivo_inexistente_12345.xlsx",
])
def test_error_corrupt_or_empty_bytes_graceful_handling(corrupt_input):
    """Caso i): Archivos corruptos, bytes vacíos o rutas inexistentes se manejan elegantemente sin excepciones."""
    result = validate_portfolio_excel(corrupt_input)

    assert isinstance(result, ValidationResult)
    assert result.is_valid is False
    assert len(result.errors) >= 1
    assert len(result.assets) == 0
    assert len(result.transactions) == 0


# ============================================================================
# Bloque 4: Robustez y Casos Límite Avanzados (Edge Cases)
# ============================================================================

def test_error_ticker_not_in_activos():
    """Transacción con ticker no declarado en Activos reporta fila y motivo."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-15", "TSLA", "COMPRA", 10.0, 200.0, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue = next((i for i in result.errors if i.row == 2), None)
    assert issue is not None
    assert issue.column.lower() == "ticker"
    assert any(k in issue.reason.lower() for k in ["activos", "catálogo", "catalogo", "registrado", "declarado"])


def test_error_negative_commission():
    """Comisión negativa reporta error en fila 2."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-15", "AAPL", "COMPRA", 10.0, 150.0, -5.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue = next((i for i in result.errors if i.row == 2), None)
    assert issue is not None
    assert issue.column.lower() == "comision"
    assert any(k in issue.reason.lower() for k in ["comisión", "comision", "negativa", ">= 0", ">=0"])


def test_warning_dividend_on_zero_position():
    """Cobro de dividendo sobre activo sin títulos vivos genera advertencia."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-15", "AAPL", "DIVIDENDO", 10.0, 0.25, 0.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    # Debe ser válido pero con advertencia
    assert result.is_valid is True
    assert result.warning_count >= 1
    warn = next((w for w in result.warnings if w.code == "WARN_DIVIDEND_ZERO"), None)
    assert warn is not None
    assert "0 acciones" in warn.reason


def test_validation_accumulates_multiple_errors():
    """Verifica que el validador no se detiene en el primer error y acumula múltiples fallos."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-10", "", "COMPRA", 10.0, 150.0, 1.0, "USD")        # Fila 2: Ticker vacío
        .add_movimiento("fecha_falsa", "AAPL", "COMPRA", 10.0, 150.0, 1.0, "USD")   # Fila 3: Fecha inválida
        .add_movimiento("2026-01-12", "AAPL", "COMPRA", -5.0, 150.0, 1.0, "USD")   # Fila 4: Cantidad negativa
        .add_movimiento("2026-01-13", "AAPL", "COMPRA", 10.0, -150.0, 1.0, "USD")  # Fila 5: Precio negativo
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    error_rows = {e.row for e in result.errors}
    assert {2, 3, 4, 5}.issubset(error_rows), f"Filas esperadas no encontradas en {error_rows}"


def test_whitespace_and_case_normalization():
    """Verifica que el parser limpia espacios y normaliza mayúsculas en tickers."""
    content = (
        ExcelTestBuilder()
        .add_activo("  aapl  ", "Apple", "US", "USD")
        .add_movimiento("2026-01-15", " aapl ", "COMPRA", 10.0, 150.0, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is True
    assert result.assets[0].ticker == "AAPL"
    assert result.transactions[0].ticker == "AAPL"


def test_datetime_objects_support():
    """Verifica la compatibilidad con celdas de fecha tipo datetime de Excel."""
    dt = datetime.date(2026, 1, 15)
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento(dt, "AAPL", "COMPRA", 10.0, 150.0, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is True
    assert result.transactions[0].date == "2026-01-15"


def test_legacy_multisheet_layout_support():
    """Verifica que un libro con hojas Compras y Ventas separadas se procesa correctamente."""
    builder = ExcelTestBuilder().with_default_activos()
    builder.omit_movimientos_sheet()
    builder.add_custom_sheet(
        "Compras",
        [
            ["Fecha", "Ticker", "Cantidad", "Precio", "Comision", "Divisa"],
            ["2026-01-10", "AAPL", 10.0, 150.0, 1.0, "USD"],
        ]
    )
    builder.add_custom_sheet(
        "Ventas",
        [
            ["Fecha", "Ticker", "Cantidad", "Precio", "Comision", "Divisa"],
            ["2026-01-20", "AAPL", 5.0, 160.0, 1.0, "USD"],
        ]
    )
    result = validate_portfolio_excel(builder.build_bytes())

    assert result.is_valid is True
    assert len(result.transactions) == 2
    assert result.transactions[0].trans_type == "COMPRA"
    assert result.transactions[1].trans_type == "VENTA"


def test_fractional_shares_and_floating_point_epsilon():
    """Verifica que posiciones fraccionarias no disparan sobreventa por redondeo float."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-10", "AAPL", "COMPRA", 10.333333, 150.0, 1.0, "USD")
        .add_movimiento("2026-01-15", "AAPL", "VENTA", 10.333333, 160.0, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is True
    assert len(result.errors) == 0


def test_exact_full_sale_reaches_zero():
    """Verifica que vender el 100% de la posición deja el saldo en 0 sin errores."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-10", "AAPL", "COMPRA", 10.0, 150.0, 1.0, "USD")
        .add_movimiento("2026-01-15", "AAPL", "VENTA", 10.0, 160.0, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is True
    assert len(result.errors) == 0


def test_intraday_same_day_buy_and_sell_order():
    """Verifica que compras y ventas en el mismo día no generan sobreventas falsas."""
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        # Venta primero en el orden físico del archivo pero con la misma fecha
        .add_movimiento("2026-01-15", "AAPL", "VENTA", 5.0, 160.0, 1.0, "USD")
        .add_movimiento("2026-01-15", "AAPL", "COMPRA", 5.0, 150.0, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    # Debido a la prioridad intradía (COMPRA antes que VENTA), no debe haber sobreventa
    assert result.is_valid is True
    assert len(result.errors) == 0


# ============================================================================
# Bloque 5: Polimorfismo de Entrada y Contratos de Dominio
# ============================================================================

def test_validator_accepts_multiple_input_types(tmp_path):
    """Verifica que el validador acepta indistintamente str, Path, bytes y io.BytesIO."""
    builder = ExcelTestBuilder().with_default_activos().add_movimiento("2026-01-15", "AAPL", "COMPRA", 10.0, 150.0)
    bytes_data = builder.build_bytes()
    path_data = builder.build_file(tmp_path, "test_types.xlsx")

    r_bytes = validate_portfolio_excel(bytes_data)
    r_buffer = validate_portfolio_excel(io.BytesIO(bytes_data))
    r_path = validate_portfolio_excel(path_data)
    r_str = validate_portfolio_excel(str(path_data))

    assert r_bytes.is_valid == r_buffer.is_valid == r_path.is_valid == r_str.is_valid is True
    assert len(r_bytes.transactions) == len(r_str.transactions) == 1


def test_validation_result_summary_and_filtering():
    """Verifica los métodos y propiedades de ValidationResult."""
    issue_err = ValidationIssue(row=2, column="Ticker", reason="Error de ticker", severity="ERROR")
    issue_warn = ValidationIssue(row=3, column="Divisa", reason="Aviso de divisa", severity="WARNING")

    res = ValidationResult(is_valid=False, issues=[issue_err, issue_warn])

    assert len(res.errors) == 1
    assert len(res.warnings) == 1
    assert res.error_count == 1
    assert res.warning_count == 1

    summary_text = res.summary()
    assert "INVÁLIDO" in summary_text
    assert "Error de ticker" in summary_text
    assert "Aviso de divisa" in summary_text
    # Probar acceso como propiedad de texto
    assert str(res.summary) == summary_text

    # Probar to_dict
    d = res.to_dict()
    assert d["is_valid"] is False
    assert d["error_count"] == 1
    assert len(d["issues"]) == 2

    # Probar issues_to_dataframe
    df = res.issues_to_dataframe()
    assert len(df) == 2
    assert "Motivo" in df.columns


def test_transaction_gross_and_net_amount():
    """Verifica los cálculos contables brutos y netos de Transaction."""
    tx_buy = Transaction(id=1, date="2026-01-15", ticker="AAPL", trans_type="COMPRA", quantity=10.0, price=150.0, commission=5.0)
    assert tx_buy.gross_amount == 1500.0
    assert tx_buy.net_amount == -1505.0

    tx_sell = Transaction(id=2, date="2026-01-20", ticker="AAPL", trans_type="VENTA", quantity=5.0, price=160.0, commission=5.0)
    assert tx_sell.gross_amount == 800.0
    assert tx_sell.net_amount == 795.0

    tx_div = Transaction(id=3, date="2026-02-01", ticker="AAPL", trans_type="DIVIDENDO", quantity=10.0, price=0.25, commission=0.0)
    assert tx_div.gross_amount == 2.50
    assert tx_div.net_amount == 2.50

    tx_fee = Transaction(id=4, date="2026-02-15", ticker="AAPL", trans_type="COMISION", quantity=0.0, price=0.0, commission=10.0)
    assert tx_fee.gross_amount == 0.0
    assert tx_fee.net_amount == -10.0


def test_asset_info_source_property():
    """Verifica la resolución de fuente de cotización según mercado en AssetInfo."""
    asset_us = AssetInfo(ticker="AAPL", name="Apple", market="US", currency="USD")
    assert asset_us.source == "ALPACA"

    asset_eu = AssetInfo(ticker="SAN.MC", name="Santander", market="EUROPE", currency="EUR")
    assert asset_eu.source == "YFINANCE"


# ============================================================================
# Bloque 6: Casos Adversarios Incorporados (Hito 1 Hardening - Challenger 1)
# ============================================================================

def test_error_stringio_text_stream_graceful_handling():
    """
    Caso A13: Entrada de flujo de texto io.StringIO.
    Garantía Zero-Crash: El validador nunca debe propagar TypeError al recibir flujos de texto.
    Debe normalizar o rechazar estructuradamente con is_valid=False y código ERR_FILE o ERR_CORRUPT_FILE.
    """
    sio = io.StringIO("Contenido simulado de texto plano no binario")
    result = validate_portfolio_excel(sio)

    assert isinstance(result, ValidationResult)
    assert result.is_valid is False
    assert len(result.errors) >= 1
    assert any(i.code in ("ERR_FILE", "ERR_CORRUPT_FILE") for i in result.errors)


def test_error_faulty_stream_raising_oserror_graceful_handling():
    """
    Caso A14: Entrada de flujo defectuoso que eleva OSError durante .read().
    Garantía Zero-Crash: Errores de lectura física de E/S deben ser atrapados y
    reportados estructuradamente sin lanzar excepciones no controladas.
    """
    class FaultyStream:
        def read(self):
            raise OSError("Fallo simulado de E/S en disco o socket")

    result = validate_portfolio_excel(FaultyStream())

    assert isinstance(result, ValidationResult)
    assert result.is_valid is False
    assert len(result.errors) >= 1
    assert any(i.code == "ERR_FILE" for i in result.errors)


@pytest.mark.parametrize("micro_qty", [0.0000001, 0.0000005, 1e-7, 5e-7, 1e-6])
def test_error_micro_share_short_selling_when_balance_is_zero(micro_qty):
    """
    Casos C04 y C05: Venta en descubierto de micro-acciones (<= 1e-6) con saldo disponible cero.
    Regla de negocio: Vender títulos sin poseer posición previa debe bloquearse siempre
    con ERR_OVERSELLING independientemente de la escala infinitesimal del lote.
    """
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-15", "AAPL", "VENTA", micro_qty, 150.0, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue = next((i for i in result.errors if i.row == 2), None)
    assert issue is not None, "No se reportó error en la fila física 2"
    assert issue.code == "ERR_OVERSELLING"
    assert issue.column.lower() == "cantidad"
    assert any(k in issue.reason.lower() for k in ["supera", "excede", "descubierto", "disponible", "posición", "posicion"])


@pytest.mark.parametrize("bad_val", ["NaN", "nan", "NAN", "inf", "-inf", "Infinity", "-Infinity"])
def test_error_nan_and_inf_quantity_rejected(bad_val):
    """
    Casos C10 y C11: Inyección de tokens NaN e Infinito en columna Cantidad.
    Integridad aritmética: Valores no finitos deben rechazarse con ERR_NON_NUMERIC_QTY
    y no deben propagarse al cálculo de posición ni anular validaciones de ventas posteriores.
    """
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-10", "AAPL", "COMPRA", bad_val, 150.0, 1.0, "USD")
        .add_movimiento("2026-01-15", "AAPL", "VENTA", 1000000.0, 160.0, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue_qty = next((i for i in result.errors if i.row == 2), None)
    assert issue_qty is not None, "Fila 2 debió ser rechazada por cantidad no finita"
    assert issue_qty.code in ("ERR_NON_NUMERIC_QTY", "ERR_INVALID_NUMBER")
    assert issue_qty.column.lower() == "cantidad"


@pytest.mark.parametrize("bad_val", ["NaN", "nan", "inf", "-inf", "Infinity"])
def test_error_nan_and_inf_price_rejected(bad_val):
    """
    Caso C12: Inyección de tokens NaN e Infinito en columna Precio.
    Debe rechazarse estrictamente con ERR_NON_NUMERIC_PRICE en la fila física correspondiente.
    """
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-15", "AAPL", "COMPRA", 10.0, bad_val, 1.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue_px = next((i for i in result.errors if i.row == 2), None)
    assert issue_px is not None
    assert issue_px.code in ("ERR_NON_NUMERIC_PRICE", "ERR_INVALID_NUMBER")
    assert issue_px.column.lower() == "precio"


@pytest.mark.parametrize("bad_val", ["NaN", "nan", "inf", "-inf", "Infinity"])
def test_error_nan_and_inf_commission_rejected(bad_val):
    """
    Caso C13: Inyección de tokens NaN e Infinito en columna Comisión.
    Debe rechazarse con ERR_NON_NUMERIC_COMM en la fila física correspondiente.
    """
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-15", "AAPL", "COMPRA", 10.0, 150.0, bad_val, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is False
    issue_comm = next((i for i in result.errors if i.row == 2), None)
    assert issue_comm is not None
    assert issue_comm.code in ("ERR_NON_NUMERIC_COMM", "ERR_INVALID_NUMBER")
    assert issue_comm.column.lower() == "comision"


def test_micro_share_dividend_no_false_warning():
    """
    Caso C14: Cobro de dividendos sobre posiciones de micro-acciones (ej. 1e-7 títulos).
    Verifica que no se emite la advertencia falsa WARN_DIVIDEND_ZERO cuando la posición real es > 0.
    """
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-10", "AAPL", "COMPRA", 0.0000001, 150.0, 0.0, "USD")
        .add_movimiento("2026-01-15", "AAPL", "DIVIDENDO", 0.0000001, 0.25, 0.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is True
    has_dividend_zero_warn = any(i.code == "WARN_DIVIDEND_ZERO" for i in result.warnings)
    assert not has_dividend_zero_warn, "Se emitió falsamente WARN_DIVIDEND_ZERO para una posición de 1e-7 títulos"


def test_european_number_formatting_with_thousand_dots():
    """
    Caso D02: Formato numérico español/europeo con punto para miles y coma para decimales ('1.000', '150,50', '2,50 €').
    Verifica que cadenas numéricas europeas se interpretan en su orden de magnitud real:
    '1.000' -> 1000.0, '150,50' -> 150.5, '2,50 €' -> 2.5.
    """
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-10", "AAPL", "COMPRA", "1.000", "150,50", "2,50 €", "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is True
    assert len(result.transactions) == 1
    tx = result.transactions[0]
    assert tx.quantity == 1000.0, f"Cantidad esperada 1000.0, recibida {tx.quantity}"
    assert tx.price == 150.5, f"Precio esperado 150.5, recibido {tx.price}"
    assert tx.commission == 2.5, f"Comisión esperada 2.5, recibida {tx.commission}"


def test_micro_fractional_legitimate_full_and_partial_sale():
    """
    Verifica la compra, venta parcial, cobro de dividendos y venta total
    de posiciones micro-fraccionarias (5e-7 -> venta 2e-7 -> dividendo -> venta 3e-7) sin errores espurios.
    """
    content = (
        ExcelTestBuilder()
        .with_default_activos()
        .add_movimiento("2026-01-10", "AAPL", "COMPRA", 0.0000005, 150.0, 0.0, "USD")
        .add_movimiento("2026-01-11", "AAPL", "VENTA", 0.0000002, 160.0, 0.0, "USD")
        .add_movimiento("2026-01-12", "AAPL", "DIVIDENDO", 0.0000003, 0.50, 0.0, "USD")
        .add_movimiento("2026-01-13", "AAPL", "VENTA", 0.0000003, 170.0, 0.0, "USD")
        .build_bytes()
    )
    result = validate_portfolio_excel(content)

    assert result.is_valid is True
    assert len(result.transactions) == 4
    assert not any(i.code == "WARN_DIVIDEND_ZERO" for i in result.warnings)
