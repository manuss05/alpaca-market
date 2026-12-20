"""
src/dashboard/copy_helpers.py - Glosario terminológico institucional, traducción de códigos
internos y formateo financiero/tabular coherente para todas las vistas del Dashboard ML.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Optional


# ============================================================================
# Glosario canónico de estados, mercados, tipos y motivos del motor ML
# ============================================================================

EXECUTION_MODE_LABELS: Dict[str, str] = {
    "WALK_FORWARD_SIM": "Simulación histórica",
    "ALPACA_PAPER": "Alpaca Paper (vivo)",
    "LOCAL_PAPER_SIM": "Simulación local",
}

TRIAL_STATUS_LABELS: Dict[str, str] = {
    "COMPLETED": "Cerrada",
    "ACTIVE": "En curso",
    "PENDING": "Pendiente",
    "CANCELLED": "Cancelada",
}

EXIT_VERDICT_LABELS: Dict[str, str] = {
    "ACERTADO_OPTIMO": "Óptimo",
    "ACERTADO_PROTECCION": "Protección",
    "PREMATURO": "Prematuro",
    "TARDIO": "Tardío",
    "PRORROGADA_PARALELA": "Prorrogada a Cartera Paralela",
    "EN_VIGILANCIA": "En vigilancia",
    "ABIERTA": "Posición abierta",
}

EXIT_REASON_LABELS: Dict[str, str] = {
    "ML_OPTIMAL_PEAK": "Techo óptimo ML",
    "ML_MOMENTUM_EXHAUSTION": "Agotamiento técnico ML",
    "ML_TRAILING_PROTECT": "Protección de ganancia",
    "ML_STOP_LOSS": "Corte defensivo (Stop)",
    "FRIDAY_CLOSE": "Cierre de viernes",
    "CARRYOVER_TO_PARALLEL": "Prórroga a Cartera Paralela",
    "HOLD": "En cartera",
    "VIGILANDO": "En vigilancia activa",
}

ASSET_TYPE_LABELS: Dict[str, str] = {
    "STOCK": "Acción",
    "ETF": "ETF",
}

MARKET_LABELS: Dict[str, str] = {
    "US": "EE. UU.",
    "EUROPE": "Europa",
    "EU": "Europa",
}

RECOMMENDATION_ACTION_LABELS: Dict[str, str] = {
    "COMPRA FUERTE": "Compra prioritaria",
    "COMPRA MODERADA": "Compra moderada",
    "VIGILAR / NEUTRAL": "Mantener en observación",
    "EVITAR": "Evitar entrada",
}

ORDER_SIDE_LABELS: Dict[str, str] = {
    "BUY": "Compra",
    "SELL": "Venta",
    "buy": "Compra",
    "sell": "Venta",
}

ORDER_STATUS_LABELS: Dict[str, str] = {
    "filled": "Ejecutada",
    "accepted": "Aceptada",
    "new": "Enviada",
    "pending_new": "Pendiente",
    "partially_filled": "Parcial",
    "canceled": "Cancelada",
    "cancelled": "Cancelada",
    "expired": "Expirada",
    "rejected": "Rechazada",
    "SIMULATED_FILLED": "Ejecutada (simulada)",
}

SLICE_LABELS: Dict[str, str] = {
    "STOCK": "Acciones",
    "ETF": "ETFs",
    "LowVol": "Volatilidad baja (≤ mediana)",
    "HighVol": "Volatilidad alta (> mediana)",
}

FEATURE_LABELS: Dict[str, str] = {
    "day_index": "Día de la semana (1=Lun … 5=Vie)",
    "days_remaining": "Sesiones restantes hasta viernes",
    "unrealized_return_pct": "Retorno latente acumulado (%)",
    "max_gain_so_far_pct": "Ganancia máxima alcanzada (%)",
    "giveback_from_peak_pct": "Retroceso desde máximo semanal (%)",
    "intraday_range_pct": "Rango intradía (%)",
    "ret_1d_pct": "Retorno 1 sesión (%)",
    "ret_3d_pct": "Retorno 3 sesiones (%)",
    "ret_5d_pct": "Retorno 5 sesiones (%)",
    "ret_10d_pct": "Retorno 10 sesiones (%)",
    "ret_20d_pct": "Retorno 20 sesiones (%)",
    "rsi_5": "RSI corto (5 sesiones)",
    "rsi_14": "RSI estándar (14 sesiones)",
    "atr_14_pct": "Rango medio verdadero ATR-14 (%)",
    "volatility_20d": "Volatilidad anualizada 20d",
    "vol_ratio_5_20": "Ratio de volumen 5d / 20d",
    "dist_sma_20_pct": "Distancia a media SMA-20 (%)",
    "dist_sma_50_pct": "Distancia a media SMA-50 (%)",
    "macd_hist_pct": "Histograma MACD normalizado (%)",
    "rel_strength_spy_20d": "Fuerza relativa 20d vs índice (%)",
    "rolling_8w_mean_ret": "Retorno semanal medio (8 sem)",
    "rolling_8w_win_rate": "Tasa semanas alcistas (8 sem)",
    "asset_type": "Tipo de instrumento",
    "sector": "Sector económico",
    "market": "Mercado regional",
}


def humanize_code(val: Any, mapping: Dict[str, str], default: str = "—") -> str:
    """Traduce un código interno al español legible sin exponer constantes crudas."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    raw = str(val).strip()
    if not raw:
        return default
    return mapping.get(raw, mapping.get(raw.upper(), raw.replace("_", " ").capitalize()))


def humanize_feature_name(feat: Any) -> str:
    """Convierte nombres técnicos de variables ML en etiquetas claras en español."""
    raw = str(feat or "").strip()
    return FEATURE_LABELS.get(raw, raw.replace("_", " "))


def escape_markdown_dollars(text: Any) -> str:
    """
    Escapa todos los signos '$' literales en textos destinados a st.markdown
    para impedir que KaTeX interprete precios en dólares como ecuaciones matemáticas.
    """
    if text is None:
        return ""
    s = str(text)
    # Evitar doble escape si ya estuviera escapado
    return s.replace("\\$", "$").replace("$", "\\$")


def fmt_usd(val: Any, signed: bool = False, decimals: int = 2) -> str:
    """Formatea dólares con el signo antes del símbolo monetario (+$1,194.88 / -$709.72)."""
    try:
        num = float(val or 0.0)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(num):
        return "—"
    abs_str = f"{abs(num):,.{decimals}f}"
    if num < -1e-9:
        return f"-${abs_str}"
    if signed and num > 1e-9:
        return f"+${abs_str}"
    if signed:
        return f"${abs_str}"
    return f"${abs_str}"


def fmt_eur(val: Any, signed: bool = False, decimals: int = 2) -> str:
    """Formatea euros con formato claro (+1,194.88 € / -709.72 €)."""
    try:
        num = float(val or 0.0)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(num):
        return "—"
    abs_str = f"{abs(num):,.{decimals}f} €"
    if num < -1e-9:
        return f"-{abs_str}"
    if signed and num > 1e-9:
        return f"+{abs_str}"
    return abs_str


def fmt_native_price(price_native: Any, currency: str = "USD", decimals: int = 2) -> str:
    """Formatea un precio unitario respetando estrictamente su divisa nativa ($ o €)."""
    curr = str(currency or "USD").strip().upper()
    if curr == "EUR":
        return fmt_eur(price_native, signed=False, decimals=decimals)
    return fmt_usd(price_native, signed=False, decimals=decimals)


def fmt_timestamp_clean(ts: Any) -> str:
    """Recorta microsegundos y zonas horarias crudas dejando 'YYYY-MM-DD HH:MM'."""
    if ts is None:
        return "—"
    s = str(ts).strip()
    if not s or s.lower() in ("none", "nan", "nat"):
        return "—"
    s = s.replace("T", " ")
    return s[:16]


def extract_eur_per_usd_from_recs(recs_df) -> float:
    """Extrae el tipo de cambio EUR/USD efectivo registrado en las recomendaciones."""
    if recs_df is None or recs_df.empty:
        return 0.92
    if "features_json" in recs_df.columns:
        for val in recs_df["features_json"].dropna().head(5):
            try:
                parsed = json.loads(val) if isinstance(val, str) else val
                rate = float(parsed.get("eur_per_usd") or 0.0)
                if 0.4 < rate < 2.0:
                    return rate
            except Exception:
                continue
    us_rows = recs_df[recs_df.get("currency", "USD") == "USD"] if "currency" in recs_df.columns else recs_df
    for _, r in us_rows.head(5).iterrows():
        px_usd = float(r.get("last_close_price") or 0.0)
        px_eur = float(r.get("last_close_eur") or 0.0)
        if px_usd > 0 and px_eur > 0:
            ratio = px_eur / px_usd
            if 0.4 < ratio < 2.0:
                return round(ratio, 4)
    return 0.92


def format_friendly_error(exc: Exception, context: str) -> str:
    """
    Construye un mensaje de error accionable en tres partes:
    1) Qué falló, 2) Causa probable si es identificable, 3) Cómo recuperarse.
    """
    raw = str(exc or "").strip()
    low = raw.lower()
    if "api_key" in low or "secret" in low or "unauthorized" in low or "401" in low or "403" in low:
        return (
            f"No se pudo completar {context}: credenciales de Alpaca rechazadas o ausentes. "
            "Revise `API_KEY` y `SECRET_KEY` en su archivo `.env` y vuelva a intentarlo."
        )
    if "locked" in low or "sqlite" in low or "database" in low:
        return (
            f"No se pudo completar {context}: la base de datos local SQLite está ocupada temporalmente. "
            "Espere unos segundos y pulse actualizar para reintentar la lectura."
        )
    if "timeout" in low or "connection" in low or "network" in low or "dns" in low or "host" in low:
        return (
            f"No se pudo conectar con el proveedor externo durante {context}. "
            "El panel sigue operativo con las cotizaciones guardadas en SQLite; compruebe su conexión y reintente."
        )
    return (
        f"No se pudo completar {context} en este intento. "
        "Los datos locales siguen intactos; puede reintentar la operación o abrir los detalles técnicos abajo."
    )
