"""
src/dashboard/theme.py - Sistema cromático vibrante y estructurado para el Laboratorio ML Semanal.

Estrategia de color:
- Barra lateral en azul marino profundo (#0F172A) con tipografía clara de alto contraste y acentos azul cielo (#7DD3FC).
- Lienzo principal luminoso (#F8FAFC) con tarjetas métricas elevadas sobre blanco (#FFFFFF) y bordes tintados (#DBEAFE).
- Semántica financiera viva y diferenciable: esmeralda (#059669) para ganancias, carmesí (#E11D48) para ventas/pérdidas,
  azul cobalto (#2563EB) para EE. UU./tenencia, ámbar (#D97706) para Europa/volatilidad y violeta (#7C3AED) para vigilancia ML/RSI.
"""

from __future__ import annotations

from typing import Dict

import plotly.graph_objects as go
import streamlit as st


# ============================================================================
# Tokens cromáticos vibrantes (WCAG AA >= 4.5:1 en texto y >= 3:1 en controles)
# ============================================================================

PALETTE: Dict[str, str] = {
    # Acentos financieros vivos
    "primary": "#2563EB",       # Azul cobalto vivo (EE. UU. / tenencia / acción primaria)
    "primary_dark": "#1E3A8A",  # Azul marino intenso (títulos principales)
    "positive": "#059669",      # Esmeralda vivo (ganancias / óptimo)
    "positive_fill": "rgba(5, 150, 105, 0.16)",
    "negative": "#E11D48",      # Carmesí vivo (pérdidas / disparo venta ML / drawdown)
    "negative_fill": "rgba(225, 29, 72, 0.14)",
    "warning": "#D97706",       # Ámbar brillante (Europa / prematuro / volatilidad)
    "secondary": "#7C3AED",     # Violeta IA (vigilancia post-venta / RSI)
    # Superficies y neutros tintados
    "ink": "#0F172A",           # Texto primario
    "ink_muted": "#334155",     # Texto secundario (>= 9:1 sobre blanco)
    "baseline": "#64748B",      # Series de referencia / pasivo
    "grid": "#E2E8F0",          # Rejilla sutil
    "border_tint": "#DBEAFE",   # Borde suave tintado de azul
    "surface": "#FFFFFF",       # Tarjetas elevadas
    "canvas": "#F8FAFC",        # Fondo general tintado
    "sidebar_bg": "#0F172A",    # Fondo oscuro de la barra lateral
    "sidebar_ink": "#F1F5F9",   # Texto claro en barra lateral
    "sidebar_accent": "#7DD3FC",# Etiquetas de sección en barra lateral
}

VERDICT_COLORS: Dict[str, str] = {
    "ACERTADO_OPTIMO": PALETTE["positive"],
    "ACERTADO_PROTECCION": PALETTE["primary"],
    "PREMATURO": PALETTE["warning"],
    "TARDIO": PALETTE["negative"],
    "EN_VIGILANCIA": PALETTE["secondary"],
    "ABIERTA": PALETTE["baseline"],
}


def apply_quiet_theme_css() -> None:
    """
    Aplica el sistema cromático vibrante y legible en Streamlit:
    - Sidebar en azul marino profundo con texto claro de alto contraste.
    - Tarjetas métricas con superficie blanca elevada, borde azul suave y números tabulares.
    - Encabezados con acento cobalto, foco de teclado visible y contraste WCAG AA garantizado.
    """
    st.markdown(
        f"""
        <style>
        /* Números tabulares en toda cifra financiera */
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"],
        [data-testid="stDataFrame"],
        code {{
            font-variant-numeric: tabular-nums;
        }}

        /* Fondo del lienzo principal con tinte frío luminoso */
        [data-testid="stAppViewContainer"] {{
            background-color: {PALETTE["canvas"]} !important;
        }}

        /* Barra lateral en azul marino profundo con alto contraste */
        [data-testid="stSidebar"] {{
            background-color: {PALETTE["sidebar_bg"]} !important;
            border-right: 1px solid #1E293B !important;
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
            color: {PALETTE["sidebar_ink"]} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: #CBD5E1 !important;
            opacity: 1 !important;
        }}
        [data-testid="stSidebar"] h2 {{
            font-size: 0.80rem !important;
            font-weight: 700 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.06em !important;
            color: {PALETTE["sidebar_accent"]} !important;
            margin-top: 0.85rem !important;
            margin-bottom: 0.30rem !important;
        }}
        [data-testid="stSidebar"] hr {{
            border-color: #1E293B !important;
            margin: 1rem 0 !important;
        }}
        [data-testid="stSidebar"] button {{
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border: 1px solid #334155 !important;
        }}
        [data-testid="stSidebar"] button:hover {{
            background-color: {PALETTE["primary"]} !important;
            border-color: {PALETTE["primary"]} !important;
            color: #FFFFFF !important;
        }}

        /* Jerarquía tipográfica principal con acento azul cobalto */
        [data-testid="stMain"] h1 {{
            font-size: 1.8rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em !important;
            color: {PALETTE["primary_dark"]} !important;
            margin-bottom: 0.25rem !important;
        }}
        [data-testid="stMain"] h2 {{
            font-size: 1.15rem !important;
            font-weight: 600 !important;
            letter-spacing: -0.01em !important;
            color: #1D4ED8 !important;
            margin-top: 1.25rem !important;
            margin-bottom: 0.35rem !important;
        }}
        [data-testid="stMain"] h3 {{
            font-size: 0.98rem !important;
            font-weight: 600 !important;
            color: {PALETTE["ink_muted"]} !important;
            margin-top: 0.85rem !important;
        }}

        /* Prevención de palabras huérfanas y contraste WCAG AA en subtítulos del área principal */
        p {{
            text-wrap: pretty;
        }}
        [data-testid="stMain"] [data-testid="stCaptionContainer"],
        [data-testid="stMain"] [data-testid="stCaptionContainer"] p {{
            color: {PALETTE["ink_muted"]} !important;
            opacity: 1 !important;
            line-height: 1.45 !important;
        }}

        /* Tarjetas métricas elevadas con superficie blanca y borde tintado */
        [data-testid="stMain"] [data-testid="stMetric"] {{
            background-color: {PALETTE["surface"]} !important;
            border: 1px solid {PALETTE["border_tint"]} !important;
            border-radius: 10px !important;
            padding: 0.85rem 1rem !important;
            box-shadow: 0 1px 3px rgba(37, 99, 235, 0.06) !important;
        }}
        [data-testid="stMetricValue"] {{
            font-size: 1.45rem !important;
            font-weight: 700 !important;
            line-height: 1.25 !important;
            color: {PALETTE["ink"]} !important;
        }}
        [data-testid="stMetricLabel"] p {{
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            color: {PALETTE["ink_muted"]} !important;
        }}
        [data-testid="stMetricDelta"] {{
            font-size: 0.80rem !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMetricDelta"] > div {{
            color: #334155 !important;
        }}

        /* Indicador de foco visible para navegación por teclado (WCAG AA) */
        button:focus-visible,
        input:focus-visible,
        [role="radio"]:focus-visible,
        [role="tab"]:focus-visible,
        summary:focus-visible {{
            outline: 2px solid {PALETTE["primary"]} !important;
            outline-offset: 2px !important;
        }}

        /* Divisores y contenedores tintados */
        [data-testid="stMain"] hr {{
            border-color: {PALETTE["border_tint"]} !important;
            margin: 1.25rem 0 !important;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {PALETTE["surface"]} !important;
            border-color: {PALETTE["border_tint"]} !important;
            border-radius: 10px !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(
    fig: go.Figure,
    *,
    height: int = 360,
    show_legend: bool = True,
    legend_y: float = 1.12,
    hovermode: str = "x unified",
) -> go.Figure:
    """Aplica estilo colorido, nítido y coherente a cualquier gráfico Plotly del dashboard."""
    fig.update_layout(
        height=height,
        hovermode=hovermode,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=PALETTE["ink"], size=12),
        margin=dict(l=14, r=14, t=36 if show_legend else 20, b=22),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            y=legend_y,
            x=0,
            bgcolor="rgba(255,255,255,0.85)",
            font=dict(size=12, color=PALETTE["ink_muted"]),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=PALETTE["grid"],
        tickfont=dict(color=PALETTE["ink_muted"], size=12),
        title_font=dict(color=PALETTE["ink_muted"], size=12),
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=PALETTE["grid"],
        gridwidth=1,
        zerolinecolor="#CBD5E1",
        tickfont=dict(color=PALETTE["ink_muted"], size=12),
        title_font=dict(color=PALETTE["ink_muted"], size=12),
        automargin=True,
    )
    return fig
