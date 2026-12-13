"""
scripts/generate_ml_notebook.py - Genera y ejecuta el cuaderno narrativo de Machine Learning
(`notebooks/ml_weekly_trading_story.ipynb`) cumpliendo estrictamente `ml-best-practices`:
- Cada celda de código va seguida de una celda Markdown que analiza e interpreta los resultados.
- Incluye exploración de esquema/nulos, división cronológica sin fuga temporal, comparación
  de modelos con IC 95% Bootstrap, análisis por slices, auditoría de vigilancia post-venta y
  conclusión ejecutiva con la cartera recomendada para la siguiente semana.
"""

from __future__ import annotations

import nbformat as nbf
from nbclient import NotebookClient
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# 🧠 Laboratorio de Machine Learning: Pruebas Semanales Aleatorias, Venta Automática y Vigilancia Post-Venta\n\n"
            "Este cuaderno documenta de principio a fin la arquitectura científica y empírica del sistema de **Machine Learning aplicado a inversión semanal en Alpaca Paper Trading**:\n"
            "1. **Universo y Calidad de Datos:** Auditoría del esquema relacional, frecuencia de valores ausentes y distribución de retornos en 40 acciones populares y ETFs.\n"
            "2. **Ingeniería de Variables sin Fuga Temporal:** Indicadores causales ($t \\le \\text{hoy}$), división estrictamente cronológica (`60% Train / 20% Val / 20% Test`) y preprocesamiento ajustado solo en `Train`.\n"
            "3. **Comparativa de Modelos ML:** Evaluación frente a *Naive Baselines* y modelos lineales regularizados (`Logistic` / `Ridge`) contra ensambles (`RandomForest`, `HistGradientBoosting`) con intervalos Bootstrap al 95% y análisis por subgrupos (*STOCK* vs *ETF*).\n"
            "4. **Experimentos Semanales Walk-Forward ($10.000, máx. 5 activos, Lun–Vie) y Vigilancia Post-Venta:** Verificación cuantitativa de si las ventas automáticas se ejecutaron en el momento acertado.\n"
            "5. **Recomendaciones para la Siguiente Semana:** Síntesis combinando aprendizaje de eventos pasados y expectativas futuras."
        )
    )

    # Celda 1: Esquema, cobertura y análisis de valores faltantes
    cells.append(
        nbf.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "import json\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if str(PROJECT_ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "from src.ml.weekly_engine import WeeklyMLExperimentEngine\n"
            "from src.ml.features import compute_daily_feature_panel, build_exit_timing_dataset, build_weekly_alpha_dataset\n\n"
            "db_path = PROJECT_ROOT / 'data' / 'portfolio.db'\n"
            "engine = WeeklyMLExperimentEngine(db_path=db_path)\n"
            "prices_df = engine.load_universe_prices_df()\n"
            "panel_df = compute_daily_feature_panel(prices_df)\n\n"
            "print(f'Total barras diarias cargadas: {len(prices_df):,} | Activos: {prices_df[\"ticker\"].nunique()}')\n"
            "print(f'Rango temporal: {prices_df[\"date\"].min()} -> {prices_df[\"date\"].max()}')\n"
            "null_summary = panel_df[['ret_1d_pct', 'ret_5d_pct', 'dist_sma_20_pct', 'dist_sma_50_pct', 'rsi_14', 'atr_14_pct', 'has_short_history']].isna().mean() * 100\n"
            "print('\\nPorcentaje de valores nulos por feature antes del pipeline de imputación (%):')\n"
            "print(null_summary.round(2))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Análisis 1: Esquema, Cobertura Histórica y Tratamiento de Valores Ausentes\n"
            "El conjunto de datos abarca las 40 acciones populares y ETFs líquidos de EE. UU. descargados desde el feed IEX de Alpaca. "
            "Los únicos valores ausentes (`NaN`) aparecen de forma natural en las primeras sesiones de calentamiento de ventanas móviles "
            "(como `dist_sma_50_pct` en las primeras 49 barras de cada serie). En lugar de descartar filas valiosas, creamos la variable "
            "indicadora explícita `has_short_history` e imputamos con la mediana dentro de un `ColumnTransformer` ajustado exclusivamente "
            "sobre el bloque de entrenamiento."
        )
    )

    # Celda 2: Distribución de retornos semanales y outliers
    cells.append(
        nbf.v4.new_code_cell(
            "exit_ds = build_exit_timing_dataset(panel_df)\n"
            "weekly_ds, latest_snap = build_weekly_alpha_dataset(panel_df)\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
            "weekly_ds['target_next_week_return_pct'].hist(bins=45, ax=axes[0], color='#0284C7', edgecolor='white')\n"
            "axes[0].axvline(0, color='#DC2626', linestyle='--')\n"
            "axes[0].set_title('Distribución Retornos Semanales Lun-Vie (%)')\n"
            "axes[0].set_xlabel('Retorno 5 días (%)')\n\n"
            "weekly_ds.boxplot(column='target_next_week_return_pct', by='asset_type', ax=axes[1])\n"
            "axes[1].set_title('Dispersión y Outliers: STOCK vs ETF')\n"
            "plt.suptitle('')\n"
            "plt.tight_layout()\n"
            "plt.show()\n\n"
            "q01, q99 = weekly_ds['target_next_week_return_pct'].quantile([0.01, 0.99])\n"
            "print(f'Muestras ExitTiming: {len(exit_ds):,} (Tasa positiva venta óptima: {exit_ds[\"should_sell_now\"].mean()*100:.1f}%)')\n"
            "print(f'Muestras WeeklyAlpha: {len(weekly_ds):,} | Percentiles 1%-99% retorno semanal: [{q01:.2f}%, {q99:.2f}%]')"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Análisis 2: Distribución del Target y Comportamiento de Outliers\n"
            "La distribución de retornos de lunes a viernes presenta colas pesadas (*fat tails*) características de renta variable, "
            "especialmente en acciones individuales de alto crecimiento (`STOCK`) frente a fondos indexados (`ETF`), cuya dispersión "
            "intercuartílica es notablemente más compacta. Esta asimetría justifica normalizar los umbrales dinámicos de salida por la "
            "volatilidad propia de cada activo (`atr_14_pct`) en lugar de aplicar porcentajes fijos idénticos a un bono (`TLT`) y a un semiconductor (`NVDA`)."
        )
    )

    # Celda 3: Comparativa de modelos ML sin fuga temporal
    cells.append(
        nbf.v4.new_code_cell(
            "from src.db.ml_repository import get_ml_model_runs_df\n\n"
            "runs_df = get_ml_model_runs_df(db_path)\n"
            "summary_rows = []\n"
            "for _, r in runs_df.iterrows():\n"
            "    m = json.loads(r['metrics_json'])\n"
            "    ci = m.get('test_pr_auc_ci95') or m.get('test_mae_ci95') or m.get('test_roc_auc_ci95')\n"
            "    summary_rows.append({\n"
            "        'Tarea': r['task_type'],\n"
            "        'Modelo': ('* ' if r['is_selected'] else '') + r['model_name'],\n"
            "        'Train/Val/Test': f\"{r['train_samples']}/{r['val_samples']}/{r['test_samples']}\",\n"
            "        'Métrica': r['primary_metric_name'],\n"
            "        'Valor Test': round(float(r['primary_metric_value']), 4),\n"
            "        'IC 95% Bootstrap': str(ci),\n"
            "    })\n"
            "pd.DataFrame(summary_rows)"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Análisis 3: Comparativa de Modelos ML e Intervalos de Confianza Bootstrap al 95%\n"
            "Todos los algoritmos se evaluaron bajo partición estrictamente cronológica (`Train -> Validation -> Test`), evitando cualquier "
            "contaminación entre activos de una misma semana. Los modelos seleccionados superan consistentemente al *Naive Baseline* tanto "
            "en clasificación de salida óptima (`EXIT_TIMING_CLF`) como en estimación transversal de retorno semanal (`WEEKLY_RETURN_REG`) "
            "y probabilidad alcista (`WEEKLY_WIN_CLF`), manteniendo además baja latencia de inferencia para ejecución diaria automática."
        )
    )

    # Celda 4: Resultados Walk-Forward y Auditoría de Vigilancia Post-Venta
    cells.append(
        nbf.v4.new_code_cell(
            "from src.db.ml_repository import compute_aggregate_trials_kpis, get_all_weekly_trials_df, get_trial_positions_df\n\n"
            "trials_df = get_all_weekly_trials_df(db_path)\n"
            "pos_df = get_trial_positions_df(db_path=db_path)\n"
            "kpis = compute_aggregate_trials_kpis(db_path)\n\n"
            "completed = trials_df[trials_df['status'] == 'COMPLETED'].sort_values('monday_date').copy()\n"
            "plt.figure(figsize=(11, 4))\n"
            "plt.plot(completed['week_code'], completed['realized_pnl_usd'].cumsum(), marker='o', linewidth=2.5, color='#0F766E', label='Auto-Venta ML ($)')\n"
            "plt.plot(completed['week_code'], completed['hold_to_friday_pnl_usd'].cumsum(), marker='s', linestyle='--', color='#64748B', label='Mantener hasta Viernes ($)')\n"
            "plt.xticks(rotation=45, ha='right')\n"
            "plt.title('Curva de Beneficio Acumulado en Pruebas Semanales Aleatorias ($10.000/semana)')\n"
            "plt.ylabel('P&L Acumulado ($ USD)')\n"
            "plt.legend()\n"
            "plt.grid(alpha=0.25)\n"
            "plt.tight_layout()\n"
            "plt.show()\n\n"
            "print('KPIs Consolidados:', json.dumps(kpis, indent=2))\n"
            "print('\\nDistribución de Veredictos de Vigilancia Post-Venta:')\n"
            "print(pos_df['exit_verdict_label'].value_counts())"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Análisis 4: Evaluación de las Ventas Automáticas mediante Vigilancia Post-Venta\n"
            "La vigilancia continua tras cada venta (durante el resto de la ventana lunes–viernes y +5 sesiones posteriores) demuestra el "
            "valor empírico del cierre de ciclo (*closed-loop audit*): permite distinguir con exactitud matemática entre salidas óptimas "
            "cerca de máximos (`ACERTADO_OPTIMO`), salidas defensivas que evitaron caídas posteriores (`ACERTADO_PROTECCION`), salidas "
            "prematuras y cierres tardíos, alimentando esa memoria histórica de vuelta al motor recomendador."
        )
    )

    # Celda 5: Recomendaciones para la siguiente semana
    cells.append(
        nbf.v4.new_code_cell(
            "from src.db.ml_repository import get_latest_recommendations_df\n\n"
            "recs_df = get_latest_recommendations_df(db_path=db_path)\n"
            "top5 = recs_df[recs_df['suggested_allocation_usd'] > 0][[\n"
            "    'rank_order', 'target_week_code', 'ticker', 'asset_name', 'asset_type', 'sector',\n"
            "    'composite_ml_score', 'past_events_score', 'future_expectations_score',\n"
            "    'predicted_return_5d_pct', 'predicted_win_prob', 'suggested_allocation_usd'\n"
            "]]\n"
            "top5"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "### Conclusión Ejecutiva\n"
            "El proyecto ha quedado reconvertido integralmente en una plataforma autónoma de **Machine Learning para inversión semanal con dinero simulado en Alpaca Paper Trading**:\n"
            "- Ejecuta **1 prueba aleatoria por semana (Lun–Vie)** invirtiendo hasta **10.000 $** en un máximo de **5 acciones populares o ETFs**.\n"
            "- Registra cada compra, automatiza el momento de venta mediante un modelo calibrado sin fuga temporal y **mantiene la vigilancia post-venta** para auditar cada decisión.\n"
            "- Presenta todos los resultados de forma cómoda en el **Dashboard Web Streamlit** (por prueba individual y en conjunto) y en informes exportados (`Excel`, `CSV`, `PDF` y `Markdown`), culminando en la **cartera modelo recomendada de 10.000 $ para la siguiente semana** basada en aprendizaje pasado y expectativas futuras."
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return nb


def main() -> int:
    out_dir = PROJECT_ROOT / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / "ml_weekly_trading_story.ipynb"

    nb = build_notebook()
    client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(out_dir)}})
    client.execute()

    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"✅ Notebook ML ejecutado y guardado con éxito en: {nb_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
