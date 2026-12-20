"""
src/dashboard/views/ml_models_lab.py - Vista 4: Diagnóstico de Modelos ML.
Comparativa cronológica sin fuga temporal (60% Train / 20% Val / 20% Test), intervalos Bootstrap 95%,
matrices de confusión etiquetadas por tarea, subgrupos (slices) y explicabilidad por permutación.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.copy_helpers import SLICE_LABELS, humanize_code, humanize_feature_name
from src.dashboard.theme import PALETTE, style_plotly_figure
from src.db.ml_repository import get_ml_model_runs_df

TASK_SPECS: Dict[str, Dict[str, Any]] = {
    "EXIT_TIMING_CLF": {
        "title": "Clasificador de momento óptimo de venta",
        "subtitle": (
            "Estima cada sesión la probabilidad de que vender hoy supere esperar al cierre del viernes. "
            "En operativa real combina este umbral probabilístico con bloqueo dinámico de beneficios (ATR) y stop defensivo."
        ),
        "cm_rows": ["Real: Mantener posición (0)", "Real: Vender hoy (1)"],
        "cm_cols": ["Pred: Mantener (0)", "Pred: Vender hoy (1)"],
    },
    "WEEKLY_RETURN_REG": {
        "title": "Regresor de retorno esperado a 5 sesiones",
        "subtitle": (
            "Proyecta la variación porcentual esperada entre apertura del lunes y cierre del viernes "
            "para jerarquizar oportunidades antes de iniciar la semana."
        ),
        "cm_rows": [],
        "cm_cols": [],
    },
    "WEEKLY_WIN_CLF": {
        "title": "Clasificador de probabilidad alcista semanal",
        "subtitle": (
            "Estima la probabilidad calibrada de que un activo cierre la semana de 5 sesiones con retorno positivo (> 0%)."
        ),
        "cm_rows": ["Real: Semana plana / bajista (0)", "Real: Semana alcista (1)"],
        "cm_cols": ["Pred: Plana / bajista (0)", "Pred: Semana alcista (1)"],
    },
}


def _normalize_2x2_cm(cm: Any) -> List[List[int]]:
    """Garantiza una matriz 2x2 íntegra [ [TN, FP], [FN, TP] ] sin columnas perdidas."""
    if not isinstance(cm, list) or len(cm) == 0:
        return [[0, 0], [0, 0]]
    if len(cm) == 1:
        r0 = cm[0] if isinstance(cm[0], list) else [int(cm[0]), 0]
        return [[int(r0[0]), int(r0[1]) if len(r0) > 1 else 0], [0, 0]]
    row0 = cm[0] if isinstance(cm[0], list) else [0, 0]
    row1 = cm[1] if isinstance(cm[1], list) else [0, 0]
    return [
        [int(row0[0]) if len(row0) > 0 else 0, int(row0[1]) if len(row0) > 1 else 0],
        [int(row1[0]) if len(row1) > 0 else 0, int(row1[1]) if len(row1) > 1 else 0],
    ]


def render_ml_models_lab_view(db_path: str) -> None:
    """Renderiza el laboratorio de validación fuera de muestra y diagnóstico de modelos ML."""
    st.title("Diagnóstico de Modelos ML")
    st.caption(
        "Evaluación estrictamente cronológica (60% entrenamiento · 20% validación · 20% test fuera de muestra) "
        "con preprocesado ajustado solo sobre entrenamiento e intervalos de confianza Bootstrap al 95%."
    )

    runs_df = get_ml_model_runs_df(db_path)
    if runs_df.empty:
        st.info(
            "Todavía no hay ejecuciones de entrenamiento ML registradas en SQLite. "
            "Puede entrenarlas desde 'Operativa Paper y Exportación' o ejecutando `python run.py --bootstrap`."
        )
        return

    for task_code, spec in TASK_SPECS.items():
        sub = runs_df[runs_df["task_type"] == task_code].copy()
        if sub.empty:
            continue

        st.markdown(f"## {spec['title']}")
        st.caption(spec["subtitle"])

        rows_disp = []
        winner_metrics: Dict[str, Any] = {}
        winner_name = ""

        for _, r in sub.iterrows():
            m = json.loads(r["metrics_json"]) if isinstance(r["metrics_json"], str) else (r["metrics_json"] or {})
            is_sel = bool(r["is_selected"])
            if is_sel:
                winner_metrics = m
                winner_name = str(r["model_name"])

            ci = m.get("test_pr_auc_ci95") or m.get("test_mae_ci95") or m.get("test_roc_auc_ci95") or ["-", "-"]
            ci_str = f"[{ci[0]}, {ci[1]}]" if isinstance(ci, list) and len(ci) == 2 else "—"

            row_d: Dict[str, Any] = {
                "Algoritmo": str(r["model_name"]),
                "Rol": "En producción" if is_sel else "Referencia",
                "Muestras (Tr / Val / Te)": f"{int(r['train_samples'])} / {int(r['val_samples'])} / {int(r['test_samples'])}",
                "Métrica Principal": float(r["primary_metric_value"]),
                "IC 95% Bootstrap": ci_str,
            }
            if task_code == "EXIT_TIMING_CLF":
                row_d["Umbral Calibrado"] = float(m.get("threshold", 0.50))
                row_d["ROC-AUC"] = float(m.get("test_roc_auc", 0.0))
                row_d["F1 (Umbral)"] = float(m.get("test_f1", 0.0))
                row_d["Precisión"] = float(m.get("test_precision", 0.0))
                row_d["Brier Loss"] = float(m.get("test_brier", 0.0))
            elif task_code == "WEEKLY_RETURN_REG":
                row_d["RMSE (%)"] = float(m.get("test_rmse", 0.0))
                row_d["Acierto Direccional (%)"] = float(m.get("test_directional_acc_pct", 0.0))
                row_d["Rank IC (Spearman)"] = float(m.get("test_rank_ic", 0.0))
            else:
                row_d["F1 (Umbral 0.50)"] = float(m.get("test_f1", 0.0))
                row_d["Brier Loss"] = float(m.get("test_brier", 0.0))

            rows_disp.append(row_d)

        primary_col_label = str(sub.iloc[0]["primary_metric_name"])
        col_cfg: Dict[str, Any] = {
            "Métrica Principal": st.column_config.NumberColumn(
                primary_col_label,
                format="%.4f",
                help=(
                    "Métrica de selección evaluada sobre el conjunto Test fuera de muestra "
                    "(PR-AUC y ROC-AUC: mayor es mejor; MAE %: menor error es mejor)."
                ),
            ),
            "IC 95% Bootstrap": st.column_config.TextColumn(
                "IC 95% Bootstrap",
                help="Rango al 95% de confianza estimado por remuestreo bootstrap sobre Test.",
            ),
            "Umbral Calibrado": st.column_config.NumberColumn(
                "Umbral Prob.",
                format="%.2f",
                help="Probabilidad mínima calibrada en validación para disparar señal de venta ML directa.",
            ),
            "ROC-AUC": st.column_config.NumberColumn(
                "ROC-AUC",
                format="%.4f",
                help="Capacidad de discriminación global (0.50 = azar, 1.00 = separación perfecta).",
            ),
            "F1 (Umbral)": st.column_config.NumberColumn(
                "F1",
                format="%.4f",
                help="Media armónica entre precisión y sensibilidad al umbral calibrado.",
            ),
            "F1 (Umbral 0.50)": st.column_config.NumberColumn(
                "F1",
                format="%.4f",
                help="Media armónica entre precisión y sensibilidad con corte probabilístico 0.50.",
            ),
            "Precisión": st.column_config.NumberColumn(
                "Precisión",
                format="%.4f",
                help="Proporción de señales positivas predichas que resultaron verdaderas en Test.",
            ),
            "Brier Loss": st.column_config.NumberColumn(
                "Brier Loss",
                format="%.4f",
                help="Error cuadrático medio de calibración de probabilidades (menor es mejor; 0 = ideal).",
            ),
            "RMSE (%)": st.column_config.NumberColumn(
                "RMSE (%)",
                format="%.4f",
                help="Raíz del error cuadrático medio en puntos porcentuales de retorno semanal (menor es mejor).",
            ),
            "Acierto Direccional (%)": st.column_config.NumberColumn(
                "Acierto Direccional",
                format="%.1f%%",
                help="Porcentaje de semanas en Test donde el signo predicho (+ o -) coincidió con el signo real.",
            ),
            "Rank IC (Spearman)": st.column_config.NumberColumn(
                "Rank IC",
                format="%+.4f",
                help="Correlación de rangos de Spearman entre el orden predicho y el retorno real (> +0.03 es señal útil en renta variable).",
            ),
        }

        st.dataframe(
            pd.DataFrame(rows_disp),
            use_container_width=True,
            hide_index=True,
            column_config=col_cfg,
        )

        # Explicación contextual explícita si el clasificador de salida calibró un umbral conservador con 0 disparos puros en Test
        top_feats = winner_metrics.get("top_features", [])
        cm_raw = winner_metrics.get("confusion_matrix")
        slices = winner_metrics.get("slices", {})

        if task_code == "EXIT_TIMING_CLF" and cm_raw:
            cm_2x2 = _normalize_2x2_cm(cm_raw)
            pred_positives = cm_2x2[0][1] + cm_2x2[1][1]
            th_val = float(winner_metrics.get("threshold", 0.60))
            if pred_positives == 0:
                st.info(
                    f"**Nota sobre calibración conservadora (`{winner_name}`, umbral `{th_val:.2f}`):** "
                    f"El modelo se seleccionó por su capacidad de ordenación probabilística (**PR-AUC = {winner_metrics.get('test_pr_auc', 0):.4f}**, "
                    f"**ROC-AUC = {winner_metrics.get('test_roc_auc', 0):.4f}**). En la partición Test pura ninguna sesión superó en solitario el corte "
                    f"estricto de `{th_val:.2f}` (por eso `Pred: Vender hoy = 0` y `F1 = 0` en el corte fijo), evitando ventas prematuras por ruido; "
                    "en producción las salidas combinan esta probabilidad continua con las reglas adaptativas ATR/RSI. "
                    "Si desea recalibrar con el cuantíl adaptativo actualizado, pulse **Reentrenar modelos** en 'Operativa Paper y Exportación'."
                )

        c_left, c_right = st.columns(2)
        with c_left:
            if top_feats:
                st.markdown(f"### Variables con mayor peso en `{winner_name}` (Permutación)")
                fdf = pd.DataFrame(top_feats).iloc[:10].iloc[::-1].copy()
                fdf["label"] = fdf["feature"].map(humanize_feature_name)
                fig_imp = go.Figure(
                    go.Bar(
                        x=fdf["importance"],
                        y=fdf["label"],
                        orientation="h",
                        marker_color=PALETTE["primary"],
                    )
                )
                fig_imp.update_xaxes(title_text="Impacto medio al permutar en Test")
                style_plotly_figure(fig_imp, height=290, show_legend=False, hovermode="y")
                st.plotly_chart(fig_imp, use_container_width=True)
            elif cm_raw and spec["cm_rows"]:
                _render_clean_confusion_matrix(cm_raw, winner_name, spec["cm_rows"], spec["cm_cols"])

        with c_right:
            if slices:
                st.markdown(f"### Desempeño por subgrupos en Test (`{winner_name}`)")
                sl_rows = []
                for k, v in slices.items():
                    item: Dict[str, Any] = {
                        "Subgrupo": humanize_code(k, SLICE_LABELS),
                        "Muestras": int(v.get("samples", 0)),
                    }
                    if "mae" in v:
                        item["MAE (%)"] = float(v["mae"])
                        item["Acierto Direccional (%)"] = float(v.get("directional_acc_pct", 0.0))
                    else:
                        item["F1"] = float(v.get("f1", 0.0))
                        item["Precisión"] = float(v.get("precision", 0.0))
                    sl_rows.append(item)
                st.dataframe(
                    pd.DataFrame(sl_rows),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "MAE (%)": st.column_config.NumberColumn("MAE (%)", format="%.4f"),
                        "Acierto Direccional (%)": st.column_config.NumberColumn("Acierto Direccional", format="%.1f%%"),
                        "F1": st.column_config.NumberColumn("F1", format="%.4f"),
                        "Precisión": st.column_config.NumberColumn("Precisión", format="%.4f"),
                    },
                )

            if top_feats and cm_raw and spec["cm_rows"]:
                _render_clean_confusion_matrix(cm_raw, winner_name, spec["cm_rows"], spec["cm_cols"])

        st.divider()


def _render_clean_confusion_matrix(
    cm_raw: Any,
    winner_name: str,
    row_labels: List[str],
    col_labels: List[str],
) -> None:
    """Renderiza una matriz de confusión 2x2 completa sin truncamiento horizontal de columnas."""
    st.markdown(f"### Matriz de confusión en Test (`{winner_name}`)")
    cm_2x2 = _normalize_2x2_cm(cm_raw)
    total_n = max(1, sum(cm_2x2[0]) + sum(cm_2x2[1]))
    cm_tbl = pd.DataFrame(
        [
            {
                "Clase Real": row_labels[0],
                col_labels[0]: f"{cm_2x2[0][0]:,} ({cm_2x2[0][0] / total_n * 100:.1f}%)",
                col_labels[1]: f"{cm_2x2[0][1]:,} ({cm_2x2[0][1] / total_n * 100:.1f}%)",
            },
            {
                "Clase Real": row_labels[1],
                col_labels[0]: f"{cm_2x2[1][0]:,} ({cm_2x2[1][0] / total_n * 100:.1f}%)",
                col_labels[1]: f"{cm_2x2[1][1]:,} ({cm_2x2[1][1] / total_n * 100:.1f}%)",
            },
        ]
    )
    st.dataframe(cm_tbl, use_container_width=True, hide_index=True)
