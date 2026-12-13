"""
src/dashboard/views/export.py - Vista 5: Centro de Informes y Descarga de Exportaciones.

Permite a los usuarios generar y descargar bajo demanda informes completos de la cartera
en tres formatos estándar en memoria sin depender de archivos temporales:
1. Microsoft Excel (.xlsx) enriquecido con hojas de Resumen y Posiciones.
2. Archivo CSV con codificación UTF-8-sig (con BOM) para compatibilidad universal.
3. Documento PDF formal maquetado con tablas financieras y KPIs consolidados.
"""

from __future__ import annotations

import datetime
import pandas as pd
import streamlit as st

from src.export import (
    generate_csv_report,
    generate_excel_report,
    generate_pdf_report,
)
from src.portfolio.sql_engine import (
    calculate_portfolio_summary_kpis,
    get_portfolio_evolution,
    get_portfolio_positions,
)


def render_export_view(db_path: str) -> None:
    """
    Renderiza el centro de exportación e informes con botones directos de descarga.
    
    Args:
        db_path: Ruta a la base de datos SQLite.
    """
    st.subheader("📥 Centro de Informes y Exportación")
    st.caption("Genere y descargue instantáneamente copias de seguridad e informes analíticos de su patrimonio.")

    try:
        positions_df = get_portfolio_positions(db_path)
    except Exception as e:
        st.warning(f"No se pudieron consultar las posiciones para exportación: {e}")
        positions_df = pd.DataFrame()

    try:
        evolution_df = get_portfolio_evolution(db_path)
    except Exception as e:
        evolution_df = pd.DataFrame()

    summary_dict = calculate_portfolio_summary_kpis(positions_df, evolution_df)
    now_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M")

    num_pos = len(positions_df) if positions_df is not None and not positions_df.empty else 0
    tot_val = summary_dict.get("total_value_eur", 0.0)

    st.info(
        f"Informe preparado con **{num_pos}** posiciones activas y una valoración total consolidada "
        f"de **{tot_val:,.2f} €**."
    )

    col_excel, col_csv, col_pdf = st.columns(3)

    # 1. Exportación Excel (.xlsx)
    with col_excel:
        st.markdown("### 📊 Microsoft Excel")
        st.write("Libro de cálculo interactivo con formato institucional:")
        st.markdown("- Hoja **Resumen_Cartera** con KPIs y métricas.")
        st.markdown("- Hoja **Posiciones_Actuales** con formato monetario.")

        try:
            excel_bytes = generate_excel_report(positions_df, summary_dict)
            st.download_button(
                label="📥 Descargar Excel (.xlsx)",
                data=excel_bytes,
                file_name=f"informe_cartera_{now_tag}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Error al generar Excel: {e}")

    # 2. Exportación CSV (.csv)
    with col_csv:
        st.markdown("### 📄 Formato CSV")
        st.write("Fichero estructurado en texto plano con BOM UTF-8:")
        st.markdown("- Compatible con Microsoft Excel en español.")
        st.markdown("- Separador por comas estándar y campos normalizados.")

        try:
            csv_bytes = generate_csv_report(positions_df, as_bytes=True)
            st.download_button(
                label="📥 Descargar CSV (.csv)",
                data=csv_bytes,
                file_name=f"posiciones_cartera_{now_tag}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Error al generar CSV: {e}")

    # 3. Exportación PDF (.pdf)
    with col_pdf:
        st.markdown("### 📑 Documento PDF")
        st.write("Informe formal listo para impresión o archivado:")
        st.markdown("- Encabezado y numeración de páginas.")
        st.markdown("- Tablas ejecutivas limpias de KPIs y posiciones.")

        try:
            pdf_bytes = generate_pdf_report(positions_df, summary_dict)
            st.download_button(
                label="📥 Descargar PDF (.pdf)",
                data=pdf_bytes,
                file_name=f"informe_cartera_{now_tag}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Error al generar PDF: {e}")

    st.markdown("---")
    st.caption("Nota: Todas las exportaciones se generan en memoria de forma segura sin almacenar archivos temporales en disco.")
