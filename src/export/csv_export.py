"""
src/export/csv_export.py - Motor de exportación a CSV con codificación UTF-8-sig (con BOM).

Garantiza compatibilidad universal inmediata con Microsoft Excel y herramientas analíticas
al incluir el Byte Order Mark (BOM: \xef\xbb\xbf), evitando errores de codificación
en tildes, caracteres internacionales y símbolos de moneda.
"""

from __future__ import annotations

import csv
import io
from typing import Optional, Union

import pandas as pd


CSV_COLUMNS_MAPPING = [
    ("ticker", "Ticker"),
    ("name", "Nombre"),
    ("market", "Mercado"),
    ("currency", "Divisa"),
    ("country", "Pais"),
    ("sector", "Sector"),
    ("shares", "Titulos"),
    ("avg_cost_currency", "Coste_Medio_Divisa"),
    ("avg_cost_eur", "Coste_Medio_EUR"),
    ("last_price_currency", "Ultimo_Precio_Divisa"),
    ("last_price_eur", "Ultimo_Precio_EUR"),
    ("market_value_eur", "Valor_Mercado_EUR"),
    ("latent_pnl_eur", "PnL_Latente_EUR"),
    ("latent_pnl_pct", "PnL_Latente_Pct"),
    ("realized_pnl_eur", "PnL_Realizado_EUR"),
    ("dividends_eur", "Dividendos_EUR"),
    ("fees_eur", "Comisiones_EUR"),
    ("total_return_eur", "Retorno_Total_EUR"),
    ("total_return_pct", "Rentabilidad_Total_Pct"),
    ("weight_pct", "Peso_Pct"),
]


def generate_csv_report(
    positions_df: Optional[pd.DataFrame] = None,
    as_bytes: bool = True,
) -> Union[bytes, str]:
    """
    Genera un informe en CSV compatible con UTF-8-sig a partir del DataFrame de posiciones.
    
    Args:
        positions_df: DataFrame devuelto por sql_engine.get_portfolio_positions.
        as_bytes: Si es True, retorna bytes codificados en 'utf-8-sig'; si es False, retorna str.
        
    Returns:
        Union[bytes, str]: Archivo CSV con cabeceras y posiciones.
    """
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")

    headers = [label for _, label in CSV_COLUMNS_MAPPING]
    writer.writerow(headers)

    if positions_df is not None and not positions_df.empty:
        for _, row in positions_df.iterrows():
            row_dict = row.to_dict()
            csv_row = []
            for col_key, _ in CSV_COLUMNS_MAPPING:
                val = row_dict.get(col_key, "")
                if isinstance(val, (int, float)):
                    # Formateo numérico limpio
                    csv_row.append(f"{val:.4f}" if isinstance(val, float) else str(val))
                else:
                    csv_row.append(str(val) if val is not None else "")
            writer.writerow(csv_row)

    csv_text = output.getvalue()
    if as_bytes:
        return csv_text.encode("utf-8-sig")
    return csv_text


# Alias de compatibilidad
export_positions_to_csv = generate_csv_report
