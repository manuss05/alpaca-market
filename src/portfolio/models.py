"""
Módulo de modelos de dominio para cartera de inversión y validación Excel.
Desacoplado de la persistencia (SQLite) y de la interfaz web (Streamlit).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import pandas as pd


@dataclass
class AssetInfo:
    """Ficha descriptiva de un activo financiero del catálogo de cartera."""
    ticker: str            # Símbolo normalizado (ej. "AAPL", "BBVA.MC")
    name: str              # Nombre descriptivo de la empresa o ETF
    market: str            # Mercado normalizado: "US" o "EUROPE" / "EU"
    currency: str          # Divisa nativa de cotización: "USD", "EUR", etc.
    country: str = ""      # País de origen fiscal o cotización principal
    sector: str = ""       # Sector económico o categoría
    notes: str = ""        # Notas adicionales libres

    @property
    def source(self) -> str:
        """Determina la fuente de datos de mercado para cotizaciones."""
        return "ALPACA" if self.market.upper() == "US" else "YFINANCE"


@dataclass
class Transaction:
    """Representa una operación contable en la cartera."""
    id: Optional[int]              # ID de persistencia (None al leer de Excel)
    date: str                      # Fecha normalizada en formato ISO "YYYY-MM-DD"
    ticker: str                    # Símbolo en mayúsculas sin espacios
    trans_type: str                # Tipo: 'COMPRA', 'VENTA', 'DIVIDENDO', 'COMISION'
    quantity: float                # Número de títulos / participaciones (>= 0.0)
    price: float                   # Precio unitario o dividendo por acción (>= 0.0)
    commission: float = 0.0        # Comisión o coste del broker (>= 0.0)
    currency: str = "EUR"          # Divisa de la operación ('USD', 'EUR', etc.)
    notes: str = ""                # Comentarios o notas de la orden
    excel_row: Optional[int] = None # Fila física 1-indexed en el archivo Excel

    @property
    def gross_amount(self) -> float:
        """Importe bruto de la operación en su divisa nativa."""
        return self.quantity * self.price

    @property
    def net_amount(self) -> float:
        """
        Impacto neto en la liquidez de la cuenta:
        - COMPRA: salida de efectivo (importe bruto + comisión)
        - VENTA: entrada de efectivo (importe bruto - comisión)
        - DIVIDENDO: entrada de efectivo (importe bruto - comisión)
        - COMISION: salida de efectivo (-comisión)
        """
        if self.trans_type == "COMPRA":
            return -(self.gross_amount + self.commission)
        elif self.trans_type == "VENTA":
            return self.gross_amount - self.commission
        elif self.trans_type == "DIVIDENDO":
            return self.gross_amount - self.commission
        elif self.trans_type == "COMISION":
            return -self.commission
        return 0.0


@dataclass
class ValidationIssue:
    """Incidencia o defecto reportado durante el análisis sintáctico o semántico de Excel."""
    row: Optional[int] = None          # Fila física 1-indexed en Excel (None para errores globales)
    column: str = ""                   # Columna afectada (o "Archivo", "Cabecera", "Hojas")
    reason: str = ""                   # Motivo detallado en español
    severity: str = "ERROR"            # "ERROR" (bloqueante) o "WARNING" (advertencia)
    sheet: Optional[str] = None        # Hoja donde se detectó la incidencia
    code: Optional[str] = None         # Código canónico (ej. 'ERR_EMPTY_TICKER', 'ERR_OVERSELLING')
    value: Any = None                  # Valor problemático recibido

    def __str__(self) -> str:
        loc = f"Fila {self.row}, Columna '{self.column}'" if self.row else f"Columna '{self.column}'"
        sheet_info = f" [Hoja '{self.sheet}']" if self.sheet else ""
        return f"[{self.severity}]{sheet_info} {loc}: {self.reason}"


class SummaryString(str):
    """
    Subclase de str que permite acceder a result.summary como atributo de texto
    o invocarlo como método result.summary() sin romper llamadas existentes.
    """
    def __call__(self) -> str:
        return str(self)


@dataclass
class ValidationResult:
    """Resultado estructurado de la validación de un archivo Excel de cartera."""
    is_valid: bool                                           # True si no hay errores de severidad ERROR
    issues: List[ValidationIssue] = field(default_factory=list)
    assets: List[AssetInfo] = field(default_factory=list)
    transactions: List[Transaction] = field(default_factory=list)

    @property
    def errors(self) -> List[ValidationIssue]:
        """Lista de incidencias bloqueantes (severidad ERROR)."""
        return [i for i in self.issues if i.severity.upper() == "ERROR"]

    @property
    def warnings(self) -> List[ValidationIssue]:
        """Lista de incidencias informativas (severidad WARNING)."""
        return [i for i in self.issues if i.severity.upper() == "WARNING"]

    @property
    def error_count(self) -> int:
        """Número de errores bloqueantes detectados."""
        return len(self.errors)

    @property
    def warning_count(self) -> int:
        """Número de advertencias detectadas."""
        return len(self.warnings)

    @property
    def summary(self) -> SummaryString:
        """Informe de texto estructurado en español apto para logs y pantalla."""
        lines = []
        status_text = "VÁLIDO" if self.is_valid else "INVÁLIDO"
        if self.is_valid and self.warning_count > 0:
            status_text = "VÁLIDO CON ADVERTENCIAS"

        lines.append("=" * 60)
        lines.append(f"REPORTE DE VALIDACIÓN DE CARTERA: {status_text}")
        lines.append("=" * 60)
        lines.append(f"Activos detectados: {len(self.assets)}")
        lines.append(f"Transacciones procesadas: {len(self.transactions)}")
        lines.append(f"Errores bloqueantes: {self.error_count}")
        lines.append(f"Advertencias: {self.warning_count}")

        if self.errors:
            lines.append("")
            lines.append(f"--- ERRORES DETECTADOS ({self.error_count}) ---")
            for idx, err in enumerate(self.errors, 1):
                sheet_tag = f"[{err.sheet}] " if err.sheet else ""
                row_tag = f"Fila {err.row}: " if err.row else ""
                lines.append(f"{idx}. {sheet_tag}{row_tag}{err.reason} (Columna: '{err.column}')")

        if self.warnings:
            lines.append("")
            lines.append(f"--- ADVERTENCIAS ({self.warning_count}) ---")
            for idx, warn in enumerate(self.warnings, 1):
                sheet_tag = f"[{warn.sheet}] " if warn.sheet else ""
                row_tag = f"Fila {warn.row}: " if warn.row else ""
                lines.append(f"{idx}. {sheet_tag}{row_tag}{warn.reason} (Columna: '{warn.column}')")

        lines.append("=" * 60)
        return SummaryString("\n".join(lines))

    def to_dict(self) -> Dict[str, Any]:
        """Convierte el resultado a un diccionario serializable."""
        return {
            "is_valid": self.is_valid,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "assets_count": len(self.assets),
            "transactions_count": len(self.transactions),
            "issues": [
                {
                    "row": i.row,
                    "column": i.column,
                    "severity": i.severity,
                    "reason": i.reason,
                    "sheet": i.sheet,
                    "code": i.code,
                }
                for i in self.issues
            ],
        }

    def issues_to_dataframe(self) -> pd.DataFrame:
        """Convierte las incidencias a un DataFrame de pandas para la UI."""
        data = []
        for i in self.issues:
            data.append({
                "Severidad": i.severity,
                "Hoja": i.sheet or "General",
                "Fila": i.row if i.row is not None else "-",
                "Columna": i.column,
                "Motivo": i.reason,
            })
        return pd.DataFrame(data, columns=["Severidad", "Hoja", "Fila", "Columna", "Motivo"])
