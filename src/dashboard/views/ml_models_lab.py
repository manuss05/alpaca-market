"""
src/dashboard/views/ml_models_lab.py - Vista Laboratorio de Modelos ML:
Comparativa rigurosa sin fuga temporal (Train / Validation / Test cronológicos),
intervalos de confianza Bootstrap 95%, matrices de confusión, análisis por slices
e importancia de variables por permutación.
"""

from __future__ import annotations

import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.db.ml_repository import get_ml_model_runs_df


TASK_TITLES = {
    "EXIT_TIMING_CLF": "1️⃣ Clasificador de Momento Óptimo de Venta (`EXIT_TIMING_CLF`)",
    "WEEKLY_RETURN_REG": "2️⃣ Regresor de Retorno Semanal a 5 Días (`WEEKLY_RETURN_REG`)",
    "WEEKLY_WIN_CLF": "3️⃣ Clasificador de Probabilidad Alcista Semanal (`WEEKLY_WIN_CLF`)",
}


def render_ml_models_lab_view(db_path: str) -> None:
    """Renderiza el laboratorio de auditoría, comparativa y explicabilidad de modelos ML."""
    st.subheader("🧠 Laboratorio y Diagnóstico de Modelos de Machine Learning")
    st.caption(
        "Comparativa de algoritmos entrenados con división estrictamente cronológica (60% Train / 20% Val / 20% Test), "
        "escalado e imputación ajustados exclusivamente sobre Train, intervalos Bootstrap al 95% y análisis por subgrupos."
    )

    runs_df = get_ml_model_runs_df(db_path)
    if runs_df.empty:
        st.info("Aún no hay ejecuciones de entrenamiento ML registradas en la base de datos.")
        return

    for task_code, task_label in TASK_TITLES.items():
        sub = runs_df[runs_df["task_type"] == task_code].copy()
        if sub.empty:
            continue

        st.markdown(f"### {task_label}")
        rows_disp = []
        winner_metrics = {}
        winner_name = ""

        for _, r in sub.iterrows():
            m = json.loads(r["metrics_json"]) if isinstance(r["metrics_json"], str) else (r["metrics_json"] or {})
            is_sel = bool(r["is_selected"])
            if is_sel:
                winner_metrics = m
                winner_name = str(r["model_name"])

            ci = m.get("test_pr_auc_ci95") or m.get("test_mae_ci95") or m.get("test_roc_auc_ci95") or ["-", "-"]
            ci_str = f"[{ci[0]}, {ci[1]}]" if isinstance(ci, list) and len(ci) == 2 else "-"

            row_d = {
                "Modelo": f"🏆 {r['model_name']}" if is_sel else str(r["model_name"]),
                "Estado": "SELECCIONADO" if is_sel else "Benchmark",
                "Train / Val / Test": f"{int(r['train_samples'])} / {int(r['val_samples'])} / {int(r['test_samples'])}",
                r["primary_metric_name"]: f"{float(r['primary_metric_value']):.4f}",
                "IC 95% Bootstrap": ci_str,
            }
            if task_code == "EXIT_TIMING_CLF":
                row_d["ROC-AUC (Test)"] = f"{m.get('test_roc_auc', 0.0):.4f}"
                row_d["F1-Score"] = f"{m.get('test_f1', 0.0):.4f}"
                row_d["Precisión"] = f"{m.get('test_precision', 0.0):.4f}"
                row_d["Brier Loss"] = f"{m.get('test_brier', 0.0):.4f}"
            elif task_code == "WEEKLY_RETURN_REG":
                row_d["RMSE (%)"] = f"{m.get('test_rmse', 0.0):.4f}"
                row_d["Acierto Direccional (%)"] = f"{m.get('test_directional_acc_pct', 0.0):.1f}%"
                row_d["Rank IC (Spearman)"] = f"{m.get('test_rank_ic', 0.0):+.4f}"
            else:
                row_d["F1-Score"] = f"{m.get('test_f1', 0.0):.4f}"
                row_d["Brier Loss"] = f"{m.get('test_brier', 0.0):.4f}"

            rows_disp.append(row_d)

        st.dataframe(pd.DataFrame(rows_disp), use_container_width=True, hide_index=True)

        # Paneles de importancia de variables, matriz de confusión y slices del ganador
        top_feats = winner_metrics.get("top_features", [])
        cm = winner_metrics.get("confusion_matrix")
        slices = winner_metrics.get("slices", {})

        c_left, c_right = st.columns(2)
        with c_left:
            if top_feats:
                st.markdown(f"**🔍 Variables Más Importantes (`{winner_name}` — Permutación)**")
                fdf = pd.DataFrame(top_feats).iloc[:10].iloc[::-1]
                fig_imp = go.Figure(
                    go.Bar(
                        x=fdf["importance"],
                        y=fdf["feature"],
                        orientation="h",
                        marker_color="#1D4ED8",
                    )
                )
                fig_imp.update_layout(
                    template="plotly_white",
                    height=290,
                    margin=dict(l=10, r=15, t=10, b=15),
                    xaxis_title="Importancia Media por Permutación",
                )
                st.plotly_chart(fig_imp, use_container_width=True)
            elif cm:
                st.markdown(f"**🧮 Matriz de Confusión en Test (`{winner_name}`)**")
                cm_df = pd.DataFrame(
                    cm,
                    index=["Real: Mantener / No", "Real: Vender / Sí"],
                    columns=["Pred: Mantener / No", "Pred: Vender / Sí"],
                )
                st.dataframe(cm_df, use_container_width=True)

        with c_right:
            if slices:
                st.markdown(f"**🧩 Rendimiento por Subgrupos / Slices (`{winner_name}`)**")
                sl_rows = [{"Subgrupo": k, **v} for k, v in slices.items()]
                st.dataframe(pd.DataFrame(sl_rows), use_container_width=True, hide_index=True)
            if top_feats and cm:
                st.markdown(f"**🧮 Matriz de Confusión en Test (`{winner_name}`)**")
                cm_df = pd.DataFrame(
                    cm,
                    index=["Real: Mantener (0)", "Real: Vender Óptimo (1)"],
                    columns=["Pred: Mantener (0)", "Pred: Vender Óptimo (1)"],
                )
                st.dataframe(cm_df, use_container_width=True)

        st.markdown("---")
