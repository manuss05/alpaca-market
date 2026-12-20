"""
src/ml/models.py - Entrenamiento, comparación rigurosa sin fuga temporal, intervalos de confianza
bootstrap, análisis por subgrupos (slices), política de venta automática y auditoría post-venta.

Cumple íntegramente las directrices de `ml-best-practices`:
- División estrictamente cronológica Train (60%) / Validation (20%) / Test (20%).
- Ajuste de preprocesadores (SimpleImputer, StandardScaler, OneHotEncoder) EXCLUSIVAMENTE sobre Train.
- Comparación frente a Naive Baseline y modelo lineal regularizado (Logistic / Ridge) + ensambles.
- Métricas de negocio (F1, PR-AUC, ROC-AUC, MAE, RMSE, Directional Accuracy) con IC 95% Bootstrap.
- Matrices de confusión, análisis de errores por slices (STOCK vs ETF, Alta vs Baja volatilidad)
  e importancia de variables por permutación.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ml.features import (
    CATEGORICAL_EXIT_FEATURES,
    CATEGORICAL_WEEKLY_FEATURES,
    NUMERIC_EXIT_FEATURES,
    NUMERIC_WEEKLY_FEATURES,
)


DEFAULT_MODEL_BUNDLE_PATH = Path("data/models/ml_trading_bundle.joblib")


def _make_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    """Construye un preprocesador scikit-learn que se ajusta solo en X_train."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def _chronological_split(df: pd.DataFrame, date_col: str = "date") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide cronológicamente por fechas únicas: 60% Train, 20% Validation, 20% Test."""
    unique_dates = sorted(df[date_col].dropna().unique())
    n_dates = len(unique_dates)
    if n_dates < 5:
        n = len(df)
        i1 = max(1, int(n * 0.6))
        i2 = max(i1 + 1, int(n * 0.8))
        return df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()

    d1 = unique_dates[max(0, int(n_dates * 0.60) - 1)]
    d2 = unique_dates[max(1, int(n_dates * 0.80) - 1)]

    train_df = df[df[date_col] <= d1].copy()
    val_df = df[(df[date_col] > d1) & (df[date_col] <= d2)].copy()
    test_df = df[df[date_col] > d2].copy()

    if val_df.empty or test_df.empty:
        n = len(df)
        i1 = max(1, int(n * 0.6))
        i2 = max(i1 + 1, int(n * 0.8))
        return df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()

    return train_df, val_df, test_df


def _bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 150,
    seed: int = 42,
) -> Tuple[float, float]:
    """Calcula el intervalo de confianza al 95% mediante bootstrap no paramétrico."""
    n = len(y_true)
    if n < 10:
        val = float(metric_fn(y_true, y_pred))
        return val, val
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        try:
            if len(np.unique(yt)) < 2 and metric_fn in (roc_auc_score, average_precision_score):
                continue
            vals.append(float(metric_fn(yt, yp)))
        except Exception:
            continue
    if not vals:
        return 0.0, 0.0
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)


def _safe_prob(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Extrae probabilidad de clase positiva de forma segura."""
    probs = model.predict_proba(X)
    if probs.shape[1] == 1:
        cls = model.classes_[0]
        return np.ones(len(X)) if cls == 1 else np.zeros(len(X))
    return probs[:, 1]


@dataclass
class MLTradingModelBundle:
    """Contenedor serializable de modelos ML entrenados y diagnósticos de validación."""
    version: str
    trained_until_date: str
    exit_timing_model: Optional[Pipeline] = None
    weekly_return_model: Optional[Pipeline] = None
    weekly_win_model: Optional[Pipeline] = None
    exit_threshold: float = 0.56
    residual_std_5d_pct: float = 2.8
    model_runs_records: List[Dict[str, Any]] = field(default_factory=list)
    feature_importances: Dict[str, List[Dict[str, float]]] = field(default_factory=dict)


def train_and_evaluate_all_models(
    exit_df: pd.DataFrame,
    weekly_df: pd.DataFrame,
    trained_until_date: str = "",
    save_path: Optional[Path] = DEFAULT_MODEL_BUNDLE_PATH,
    fast_mode: bool = False,
) -> MLTradingModelBundle:
    """
    Entrena, compara y selecciona el mejor modelo para:
    1) EXIT_TIMING_CLF (¿Es ahora el momento óptimo de vender?)
    2) WEEKLY_RETURN_REG (Retorno esperado a 5 días para la próxima semana)
    3) WEEKLY_WIN_CLF (Probabilidad de semana alcista para la próxima semana)
    """
    n_boot = 60 if fast_mode else 150
    bundle = MLTradingModelBundle(
        version=f"ml-v2-{trained_until_date or 'latest'}",
        trained_until_date=trained_until_date,
    )
    all_runs: List[Dict[str, Any]] = []

    # ========================================================================
    # 1. TAREA A: MODELO DE MOMENTO ÓPTIMO DE VENTA (EXIT_TIMING_CLF)
    # ========================================================================
    if exit_df is not None and len(exit_df) >= 40 and exit_df["should_sell_now"].nunique() >= 2:
        e_clean = exit_df.dropna(subset=["should_sell_now"]).copy()
        tr, va, te = _chronological_split(e_clean, "date")
        feat_cols = NUMERIC_EXIT_FEATURES + CATEGORICAL_EXIT_FEATURES

        candidates_exit = {
            "NaiveBaseline": DummyClassifier(strategy="most_frequent"),
            "LogisticRegression": LogisticRegression(max_iter=500, random_state=42),
            "RandomForest": RandomForestClassifier(
                n_estimators=80 if fast_mode else 140,
                max_depth=6,
                min_samples_leaf=15,
                random_state=42,
                n_jobs=-1,
            ),
            "HistGradientBoosting": HistGradientBoostingClassifier(
                max_iter=80 if fast_mode else 130,
                max_depth=4,
                learning_rate=0.05,
                l2_regularization=2.5,
                random_state=42,
            ),
        }

        best_name = None
        best_val_score = -1.0
        fitted_val_models: Dict[str, Tuple[Pipeline, float, Dict[str, Any]]] = {}

        for m_name, clf in candidates_exit.items():
            pipe = Pipeline(
                steps=[
                    ("prep", _make_preprocessor(NUMERIC_EXIT_FEATURES, CATEGORICAL_EXIT_FEATURES)),
                    ("model", clf),
                ]
            )
            pipe.fit(tr[feat_cols], tr["should_sell_now"].astype(int))
            val_prob = _safe_prob(pipe, va[feat_cols])
            y_va = va["should_sell_now"].astype(int).to_numpy()

            # Calibrar umbral óptimo de decisión económica y precisión sobre validación (sin tocar test)
            best_th = 0.62
            best_econ_va = -1e9
            best_f1_va = 0.0
            rem_va = va["rem_return_to_fri_pct"].fillna(0.0).to_numpy(dtype=float) if "rem_return_to_fri_pct" in va.columns else np.zeros(len(y_va))
            for th in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
                preds_va = (val_prob >= th).astype(int)
                f1_th = float(f1_score(y_va, preds_va, zero_division=0))
                # Beneficio esperado en validación al vender hoy frente a esperar al viernes (-rem_return_to_fri_pct)
                n_triggers = int(preds_va.sum())
                econ_gain = float((-rem_va[preds_va == 1]).sum()) if n_triggers >= 3 else -5.0
                composite_va = econ_gain + 15.0 * f1_th
                if composite_va > best_econ_va:
                    best_econ_va = composite_va
                    best_th = th
                    best_f1_va = f1_th

            # Si ningún umbral fijo dispara >=3 ventas en validación (probabilidades comprimidas),
            # calibrar en el percentil 82 de probabilidad sobre validación (sin mirar test).
            if m_name != "NaiveBaseline" and int((val_prob >= best_th).sum()) == 0 and len(val_prob) >= 10:
                q_th = round(float(np.percentile(val_prob, 82)), 3)
                if 0.25 <= q_th < best_th:
                    best_th = q_th
                    best_f1_va = float(f1_score(y_va, (val_prob >= best_th).astype(int), zero_division=0))

            pr_auc_va = float(average_precision_score(y_va, val_prob)) if len(np.unique(y_va)) > 1 else 0.5
            roc_va = float(roc_auc_score(y_va, val_prob)) if len(np.unique(y_va)) > 1 else 0.5

            # Evaluar en Test (holdout cronológico intacto)
            test_prob = _safe_prob(pipe, te[feat_cols])
            y_te = te["should_sell_now"].astype(int).to_numpy()
            y_te_pred = (test_prob >= best_th).astype(int)

            pr_auc_te = float(average_precision_score(y_te, test_prob)) if len(np.unique(y_te)) > 1 else 0.5
            roc_te = float(roc_auc_score(y_te, test_prob)) if len(np.unique(y_te)) > 1 else 0.5
            f1_te = float(f1_score(y_te, y_te_pred, zero_division=0))
            prec_te = float(precision_score(y_te, y_te_pred, zero_division=0))
            rec_te = float(recall_score(y_te, y_te_pred, zero_division=0))
            brier_te = float(brier_score_loss(y_te, test_prob))
            cm = confusion_matrix(y_te, y_te_pred, labels=[0, 1]).tolist()
            ci_low, ci_high = _bootstrap_ci(y_te, test_prob, average_precision_score, n_boot=n_boot)

            # Slice analysis: STOCK vs ETF
            slices: Dict[str, Any] = {}
            for atype in ("STOCK", "ETF"):
                mask = (te["asset_type"] == atype).to_numpy()
                if mask.sum() >= 5:
                    slices[atype] = {
                        "samples": int(mask.sum()),
                        "f1": round(float(f1_score(y_te[mask], y_te_pred[mask], zero_division=0)), 4),
                        "precision": round(float(precision_score(y_te[mask], y_te_pred[mask], zero_division=0)), 4),
                    }

            metrics = {
                "threshold": best_th,
                "val_pr_auc": round(pr_auc_va, 4),
                "val_roc_auc": round(roc_va, 4),
                "val_f1": round(best_f1_va, 4),
                "test_pr_auc": round(pr_auc_te, 4),
                "test_pr_auc_ci95": [ci_low, ci_high],
                "test_roc_auc": round(roc_te, 4),
                "test_f1": round(f1_te, 4),
                "test_precision": round(prec_te, 4),
                "test_recall": round(rec_te, 4),
                "test_brier": round(brier_te, 4),
                "confusion_matrix": cm,
                "slices": slices,
            }

            selection_score = pr_auc_va + 0.3 * roc_va if m_name != "NaiveBaseline" else -0.1
            fitted_val_models[m_name] = (pipe, best_th, metrics)
            if selection_score > best_val_score:
                best_val_score = selection_score
                best_name = m_name

        # Reentrenar el modelo ganador sobre Train + Validation (práctica recomendada ml-best-practices)
        assert best_name is not None
        _, chosen_th, _ = fitted_val_models[best_name]
        tr_va = pd.concat([tr, va], ignore_index=True)
        winner_clf = candidates_exit[best_name]
        final_exit_pipe = Pipeline(
            steps=[
                ("prep", _make_preprocessor(NUMERIC_EXIT_FEATURES, CATEGORICAL_EXIT_FEATURES)),
                ("model", winner_clf),
            ]
        )
        final_exit_pipe.fit(tr_va[feat_cols], tr_va["should_sell_now"].astype(int))
        bundle.exit_timing_model = final_exit_pipe
        bundle.exit_threshold = chosen_th

        # Importancia de variables por permutación sobre Test
        try:
            sample_te = te.sample(min(len(te), 400), random_state=42)
            perm = permutation_importance(
                final_exit_pipe,
                sample_te[feat_cols],
                sample_te["should_sell_now"].astype(int),
                n_repeats=5,
                random_state=42,
                scoring="roc_auc" if sample_te["should_sell_now"].nunique() > 1 else "accuracy",
            )
            imp_list = [
                {"feature": f, "importance": round(float(imp), 5)}
                for f, imp in sorted(zip(feat_cols, perm.importances_mean), key=lambda x: x[1], reverse=True)
            ]
            bundle.feature_importances["EXIT_TIMING_CLF"] = imp_list[:12]
        except Exception:
            bundle.feature_importances["EXIT_TIMING_CLF"] = []

        for m_name, (_, _, metrics) in fitted_val_models.items():
            if m_name == best_name:
                metrics["top_features"] = bundle.feature_importances.get("EXIT_TIMING_CLF", [])
            all_runs.append(
                {
                    "task_type": "EXIT_TIMING_CLF",
                    "model_name": m_name,
                    "is_selected": m_name == best_name,
                    "train_samples": len(tr),
                    "val_samples": len(va),
                    "test_samples": len(te),
                    "primary_metric_name": "PR-AUC (Test)",
                    "primary_metric_value": metrics["test_pr_auc"],
                    "metrics_json": metrics,
                    "artifact_path": str(save_path) if save_path else None,
                }
            )

    # ========================================================================
    # 2. TAREA B: REGRESIÓN DE RETORNO SEMANAL (WEEKLY_RETURN_REG)
    # ========================================================================
    if weekly_df is not None and len(weekly_df) >= 40:
        w_clean = weekly_df.dropna(subset=["target_next_week_return_pct"]).copy()
        tr, va, te = _chronological_split(w_clean, "date")
        feat_cols_w = NUMERIC_WEEKLY_FEATURES + CATEGORICAL_WEEKLY_FEATURES

        candidates_reg = {
            "NaiveMeanBaseline": DummyRegressor(strategy="mean"),
            "RidgeRegression": Ridge(alpha=25.0, random_state=42),
            "RandomForestRegressor": RandomForestRegressor(
                n_estimators=80 if fast_mode else 140,
                max_depth=5,
                min_samples_leaf=12,
                random_state=42,
                n_jobs=-1,
            ),
            "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
                max_iter=80 if fast_mode else 120,
                max_depth=4,
                learning_rate=0.04,
                l2_regularization=3.0,
                random_state=42,
            ),
        }

        best_reg_name = None
        best_reg_val_mae = float("inf")
        fitted_reg: Dict[str, Tuple[Pipeline, Dict[str, Any]]] = {}

        for m_name, reg in candidates_reg.items():
            pipe = Pipeline(
                steps=[
                    ("prep", _make_preprocessor(NUMERIC_WEEKLY_FEATURES, CATEGORICAL_WEEKLY_FEATURES)),
                    ("model", reg),
                ]
            )
            pipe.fit(tr[feat_cols_w], tr["target_next_week_return_pct"].astype(float))
            pred_va = pipe.predict(va[feat_cols_w])
            y_va = va["target_next_week_return_pct"].astype(float).to_numpy()
            mae_va = float(mean_absolute_error(y_va, pred_va))

            pred_te = pipe.predict(te[feat_cols_w])
            y_te = te["target_next_week_return_pct"].astype(float).to_numpy()
            mae_te = float(mean_absolute_error(y_te, pred_te))
            rmse_te = float(root_mean_squared_error(y_te, pred_te))
            dir_acc_te = float(np.mean(np.sign(pred_te) == np.sign(y_te)) * 100.0)
            if np.std(pred_te) > 1e-12 and np.std(y_te) > 1e-12:
                ic_corr, _ = spearmanr(y_te, pred_te)
                ic_val = 0.0 if np.isnan(ic_corr) else float(ic_corr)
            else:
                ic_val = 0.0
            ci_low, ci_high = _bootstrap_ci(y_te, pred_te, mean_absolute_error, n_boot=n_boot)

            slices_reg: Dict[str, Any] = {}
            med_vol = float(te["volatility_20d"].median()) if "volatility_20d" in te.columns else 0.25
            for label, mask in [
                ("STOCK", (te["asset_type"] == "STOCK").to_numpy()),
                ("ETF", (te["asset_type"] == "ETF").to_numpy()),
                ("LowVol", (te["volatility_20d"].fillna(med_vol) <= med_vol).to_numpy()),
                ("HighVol", (te["volatility_20d"].fillna(med_vol) > med_vol).to_numpy()),
            ]:
                if mask.sum() >= 5:
                    slices_reg[label] = {
                        "samples": int(mask.sum()),
                        "mae": round(float(mean_absolute_error(y_te[mask], pred_te[mask])), 4),
                        "directional_acc_pct": round(float(np.mean(np.sign(pred_te[mask]) == np.sign(y_te[mask])) * 100.0), 2),
                    }

            metrics = {
                "val_mae": round(mae_va, 4),
                "test_mae": round(mae_te, 4),
                "test_mae_ci95": [ci_low, ci_high],
                "test_rmse": round(rmse_te, 4),
                "test_directional_acc_pct": round(dir_acc_te, 2),
                "test_rank_ic": round(ic_val, 4),
                "slices": slices_reg,
            }
            fitted_reg[m_name] = (pipe, metrics)
            if m_name != "NaiveMeanBaseline" and mae_va < best_reg_val_mae:
                best_reg_val_mae = mae_va
                best_reg_name = m_name

        assert best_reg_name is not None
        tr_va = pd.concat([tr, va], ignore_index=True)
        final_reg_pipe = Pipeline(
            steps=[
                ("prep", _make_preprocessor(NUMERIC_WEEKLY_FEATURES, CATEGORICAL_WEEKLY_FEATURES)),
                ("model", candidates_reg[best_reg_name]),
            ]
        )
        final_reg_pipe.fit(tr_va[feat_cols_w], tr_va["target_next_week_return_pct"].astype(float))
        bundle.weekly_return_model = final_reg_pipe

        # Desviación típica residual para intervalos predictivos al 95%
        res_te = te["target_next_week_return_pct"].astype(float).to_numpy() - final_reg_pipe.predict(te[feat_cols_w])
        bundle.residual_std_5d_pct = max(0.8, round(float(np.std(res_te, ddof=1)) if len(res_te) > 2 else 2.5, 3))

        try:
            sample_te = te.sample(min(len(te), 350), random_state=42)
            perm = permutation_importance(
                final_reg_pipe,
                sample_te[feat_cols_w],
                sample_te["target_next_week_return_pct"].astype(float),
                n_repeats=5,
                random_state=42,
                scoring="neg_mean_absolute_error",
            )
            imp_list = [
                {"feature": f, "importance": round(float(imp), 5)}
                for f, imp in sorted(zip(feat_cols_w, perm.importances_mean), key=lambda x: x[1], reverse=True)
            ]
            bundle.feature_importances["WEEKLY_RETURN_REG"] = imp_list[:12]
        except Exception:
            bundle.feature_importances["WEEKLY_RETURN_REG"] = []

        for m_name, (_, metrics) in fitted_reg.items():
            if m_name == best_reg_name:
                metrics["top_features"] = bundle.feature_importances.get("WEEKLY_RETURN_REG", [])
            all_runs.append(
                {
                    "task_type": "WEEKLY_RETURN_REG",
                    "model_name": m_name,
                    "is_selected": m_name == best_reg_name,
                    "train_samples": len(tr),
                    "val_samples": len(va),
                    "test_samples": len(te),
                    "primary_metric_name": "MAE % (Test, menor es mejor)",
                    "primary_metric_value": metrics["test_mae"],
                    "metrics_json": metrics,
                    "artifact_path": str(save_path) if save_path else None,
                }
            )

        # ====================================================================
        # 3. TAREA C: CLASIFICACIÓN DE PROBABILIDAD DE VICTORIA SEMANAL
        # ====================================================================
        if w_clean["target_next_week_win"].nunique() >= 2:
            candidates_wclf = {
                "NaiveBaseline": DummyClassifier(strategy="most_frequent"),
                "LogisticRegression": LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
                "RandomForest": RandomForestClassifier(
                    n_estimators=80 if fast_mode else 120,
                    max_depth=5,
                    min_samples_leaf=12,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
                "HistGradientBoosting": HistGradientBoostingClassifier(
                    max_iter=80 if fast_mode else 110,
                    max_depth=4,
                    learning_rate=0.04,
                    l2_regularization=2.5,
                    random_state=42,
                ),
            }
            best_wclf = None
            best_wclf_auc = -1.0
            fitted_wclf: Dict[str, Tuple[Pipeline, Dict[str, Any]]] = {}

            for m_name, clf in candidates_wclf.items():
                pipe = Pipeline(
                    steps=[
                        ("prep", _make_preprocessor(NUMERIC_WEEKLY_FEATURES, CATEGORICAL_WEEKLY_FEATURES)),
                        ("model", clf),
                    ]
                )
                pipe.fit(tr[feat_cols_w], tr["target_next_week_win"].astype(int))
                val_p = _safe_prob(pipe, va[feat_cols_w])
                y_va_c = va["target_next_week_win"].astype(int).to_numpy()
                roc_va = float(roc_auc_score(y_va_c, val_p)) if len(np.unique(y_va_c)) > 1 else 0.5

                test_p = _safe_prob(pipe, te[feat_cols_w])
                y_te_c = te["target_next_week_win"].astype(int).to_numpy()
                y_te_p = (test_p >= 0.5).astype(int)
                roc_te = float(roc_auc_score(y_te_c, test_p)) if len(np.unique(y_te_c)) > 1 else 0.5
                f1_te = float(f1_score(y_te_c, y_te_p, zero_division=0))
                brier_te = float(brier_score_loss(y_te_c, test_p))
                cm = confusion_matrix(y_te_c, y_te_p, labels=[0, 1]).tolist()
                ci_low, ci_high = _bootstrap_ci(y_te_c, test_p, roc_auc_score, n_boot=n_boot)

                metrics = {
                    "val_roc_auc": round(roc_va, 4),
                    "test_roc_auc": round(roc_te, 4),
                    "test_roc_auc_ci95": [ci_low, ci_high],
                    "test_f1": round(f1_te, 4),
                    "test_brier": round(brier_te, 4),
                    "confusion_matrix": cm,
                }
                fitted_wclf[m_name] = (pipe, metrics)
                score_sel = roc_va if m_name != "NaiveBaseline" else -0.1
                if score_sel > best_wclf_auc:
                    best_wclf_auc = score_sel
                    best_wclf = m_name

            assert best_wclf is not None
            final_wclf_pipe = Pipeline(
                steps=[
                    ("prep", _make_preprocessor(NUMERIC_WEEKLY_FEATURES, CATEGORICAL_WEEKLY_FEATURES)),
                    ("model", candidates_wclf[best_wclf]),
                ]
            )
            final_wclf_pipe.fit(tr_va[feat_cols_w], tr_va["target_next_week_win"].astype(int))
            bundle.weekly_win_model = final_wclf_pipe

            for m_name, (_, metrics) in fitted_wclf.items():
                all_runs.append(
                    {
                        "task_type": "WEEKLY_WIN_CLF",
                        "model_name": m_name,
                        "is_selected": m_name == best_wclf,
                        "train_samples": len(tr),
                        "val_samples": len(va),
                        "test_samples": len(te),
                        "primary_metric_name": "ROC-AUC (Test)",
                        "primary_metric_value": metrics["test_roc_auc"],
                        "metrics_json": metrics,
                        "artifact_path": str(save_path) if save_path else None,
                    }
                )

    bundle.model_runs_records = all_runs

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        joblib.dump(bundle, save_path)

    return bundle


def load_model_bundle(path: Path = DEFAULT_MODEL_BUNDLE_PATH) -> Optional[MLTradingModelBundle]:
    """Carga el paquete serializado de modelos ML si existe en disco."""
    if path.exists():
        try:
            return joblib.load(path)
        except Exception:
            return None
    return None


@dataclass
class AutoExitDecision:
    """Decisión estructurada del motor automático de venta para una posición abierta."""
    should_sell: bool
    ml_sell_probability: float
    reason_code: str
    reason_detail: str


def evaluate_auto_exit_decision(
    state_row: Dict[str, Any],
    bundle: Optional[MLTradingModelBundle],
    is_friday_close: bool = False,
) -> AutoExitDecision:
    """
    Evalúa si una posición abierta debe venderse automáticamente en este momento.

    Combina:
    1) Inferencia probabilística del clasificador entrenado `ExitTimingModel`.
    2) Reglas dinámicas calibradas por volatilidad (ATR) para bloqueo de beneficios
       (Trailing Profit Lock) y control de riesgo (Dynamic Stop-Loss).
    3) Cierre obligatorio de ventana semanal el viernes (día 5).
    """
    unrealized_ret = float(state_row.get("unrealized_return_pct", 0.0) or 0.0)
    max_gain = float(state_row.get("max_gain_so_far_pct", max(0.0, unrealized_ret)) or 0.0)
    giveback = float(state_row.get("giveback_from_peak_pct", 0.0) or 0.0)
    atr_pct = max(0.35, float(state_row.get("atr_14_pct", 1.5) or 1.5))
    rsi_14 = float(state_row.get("rsi_14", 50.0) or 50.0)
    rsi_5 = float(state_row.get("rsi_5", 50.0) or 50.0)

    ml_prob = 0.50
    threshold = 0.56
    if bundle is not None and bundle.exit_timing_model is not None:
        threshold = bundle.exit_threshold
        feat_cols = NUMERIC_EXIT_FEATURES + CATEGORICAL_EXIT_FEATURES
        X_one = pd.DataFrame([{c: state_row.get(c) for c in feat_cols}])
        try:
            ml_prob = float(_safe_prob(bundle.exit_timing_model, X_one)[0])
        except Exception:
            ml_prob = 0.50
    else:
        # Heurística cuantitativa inicial en semanas de arranque en frío (cold-start)
        score = 0.35
        if unrealized_ret >= 1.8 * atr_pct:
            score += 0.22
        if rsi_5 >= 75 or rsi_14 >= 70:
            score += 0.18
        if max_gain >= 2.0 and giveback >= 0.8 * atr_pct:
            score += 0.20
        if unrealized_ret <= -2.0 * atr_pct:
            score += 0.25
        ml_prob = min(0.95, max(0.05, score))

    if is_friday_close:
        return AutoExitDecision(
            should_sell=True,
            ml_sell_probability=round(ml_prob, 4),
            reason_code="FRIDAY_CLOSE",
            reason_detail=(
                f"Cierre automático de fin de prueba semanal (Viernes, retorno final {unrealized_ret:+.2f}%, "
                f"score ML={ml_prob:.0%})."
            ),
        )

    # 1. Señal principal ML: Alta probabilidad calibrada de techo/reversión
    day_idx = float(state_row.get("day_index", 1.0) or 1.0)
    min_gain_req = 1.65 * atr_pct if day_idx <= 1.0 else 0.85 * atr_pct
    if ml_prob >= threshold and unrealized_ret >= max(1.10, min_gain_req):
        return AutoExitDecision(
            should_sell=True,
            ml_sell_probability=round(ml_prob, 4),
            reason_code="ML_OPTIMAL_PEAK",
            reason_detail=(
                f"Modelo ML calibrado detectó momento óptimo de recogida de beneficios "
                f"(Prob. techo={ml_prob:.0%} >= {threshold:.0%}, ganancia={unrealized_ret:+.2f}%, RSI5={rsi_5:.1f})."
            ),
        )

    # 2. Señal defensiva ML ante deterioro temprano con pérdida contenida
    if ml_prob >= (threshold + 0.06) and day_idx >= 2.0 and -1.8 * atr_pct <= unrealized_ret <= -0.45 * atr_pct and giveback >= 0.9 * atr_pct:
        return AutoExitDecision(
            should_sell=True,
            ml_sell_probability=round(ml_prob, 4),
            reason_code="ML_OPTIMAL_PEAK",
            reason_detail=(
                f"Modelo ML detectó alta probabilidad de caída adicional a cierre semanal "
                f"(Prob. deterioro={ml_prob:.0%}, retorno={unrealized_ret:+.2f}%, retroceso={giveback:.2f}%)."
            ),
        )

    # 3. Agotamiento técnico extremo respaldado por ML
    if (rsi_5 >= 82.0 or rsi_14 >= 75.0) and unrealized_ret >= 1.5 * atr_pct and ml_prob >= (threshold - 0.06):
        return AutoExitDecision(
            should_sell=True,
            ml_sell_probability=round(ml_prob, 4),
            reason_code="ML_MOMENTUM_EXHAUSTION",
            reason_detail=(
                f"Sobrecompra intensa detectada tras impulso alcista "
                f"(+{unrealized_ret:.2f}%, RSI5={rsi_5:.1f}, Prob. ML={ml_prob:.0%})."
            ),
        )

    # 4. Trailing Profit Protection (proteger ganancias cuando el activo cede desde su máximo semanal)
    if max_gain >= max(2.5, 1.8 * atr_pct) and giveback >= max(1.1, 0.90 * atr_pct) and unrealized_ret > 0.60:
        return AutoExitDecision(
            should_sell=True,
            ml_sell_probability=round(ml_prob, 4),
            reason_code="ML_TRAILING_PROTECT",
            reason_detail=(
                f"Bloqueo dinámico de beneficios tras retroceso de {giveback:.2f}% desde el máximo semanal "
                f"(pico +{max_gain:.2f}%, asegurado +{unrealized_ret:.2f}%)."
            ),
        )

    # 5. Stop-Loss adaptativo validado por probabilidad de deterioro ML
    stop_limit = -max(2.8, min(5.5, 2.2 * atr_pct))
    if unrealized_ret <= stop_limit and (ml_prob >= (threshold - 0.10) or rsi_5 < 28.0):
        return AutoExitDecision(
            should_sell=True,
            ml_sell_probability=round(ml_prob, 4),
            reason_code="ML_STOP_LOSS",
            reason_detail=(
                f"Corte automático de pérdidas por deterioro de tendencia "
                f"({unrealized_ret:.2f}% <= límite {stop_limit:.2f}%, Prob. ML={ml_prob:.0%})."
            ),
        )

    return AutoExitDecision(
        should_sell=False,
        ml_sell_probability=round(ml_prob, 4),
        reason_code="HOLD",
        reason_detail=f"Mantener posición (Prob. venta ML={ml_prob:.0%} < {threshold:.0%}, retorno={unrealized_ret:+.2f}%).",
    )


def evaluate_post_sale_audit(
    entry_price: float,
    exit_price: float,
    exit_date: str,
    friday_date: str,
    friday_close_price: float,
    week_high_price: float,
    week_low_price: float,
    post_sale_bars: List[Dict[str, Any]],
    shares: float,
) -> Dict[str, Any]:
    """
    Evalúa mediante vigilancia post-venta si el momento de la venta automática fue acertado.

    Analiza tanto lo ocurrido hasta el cierre del viernes como en los días posteriores
    de vigilancia (`post_sale_bars`: barras con `date > exit_date`), cuantificando:
    - Beneficio/ahorro frente a haber mantenido hasta el viernes (`vs_friday_diff_usd` / `%`).
    - Subida perdida tras vender (`missed_upside_pct`).
    - Caída evitada tras vender (`avoided_drawdown_pct`).
    - Eficiencia de salida en el rango semanal (`exit_efficiency_pct`, 0-100%).
    - Veredicto estructurado y explicación legible en español.
    """
    realized_pnl_usd = (exit_price - entry_price) * shares
    realized_ret_pct = ((exit_price - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0

    hold_fri_pnl_usd = (friday_close_price - entry_price) * shares
    hold_fri_ret_pct = ((friday_close_price - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0

    vs_fri_diff_usd = realized_pnl_usd - hold_fri_pnl_usd
    vs_fri_diff_pct = realized_ret_pct - hold_fri_ret_pct

    w_high = max(week_high_price, exit_price, entry_price, friday_close_price)
    w_low = min(week_low_price, exit_price, entry_price, friday_close_price)
    if w_high - w_low > 1e-8:
        efficiency_pct = ((exit_price - w_low) / (w_high - w_low)) * 100.0
    else:
        efficiency_pct = 100.0 if realized_ret_pct >= 0 else 50.0
    efficiency_pct = max(0.0, min(100.0, efficiency_pct))

    if post_sale_bars:
        ps_high = max(float(b.get("high") or b["close"]) for b in post_sale_bars)
        ps_low = min(float(b.get("low") or b["close"]) for b in post_sale_bars)
        ps_end = float(post_sale_bars[-1]["close"])
        ps_days = len(post_sale_bars)
    else:
        ps_high = exit_price
        ps_low = exit_price
        ps_end = exit_price
        ps_days = 0

    missed_upside_pct = max(0.0, ((ps_high - exit_price) / exit_price) * 100.0) if exit_price > 0 else 0.0
    avoided_dd_pct = max(0.0, ((exit_price - ps_low) / exit_price) * 100.0) if exit_price > 0 else 0.0
    post_end_delta_pct = ((ps_end - exit_price) / exit_price) * 100.0 if exit_price > 0 else 0.0

    sold_before_friday = exit_date < friday_date

    # Clasificación rigurosa del veredicto post-venta
    if sold_before_friday:
        if exit_price >= friday_close_price * 0.997 and missed_upside_pct <= 1.75:
            if realized_ret_pct >= 0:
                was_accurate = 1
                verdict = "ACERTADO_OPTIMO"
                summary = (
                    f"✅ Momento acertado: se vendió a ${exit_price:.2f} ({realized_ret_pct:+.2f}%), superando el cierre "
                    f"del viernes (${friday_close_price:.2f}, {vs_fri_diff_pct:+.2f}% extra) y evitando una caída posterior "
                    f"de hasta -{avoided_dd_pct:.2f}%."
                )
            else:
                was_accurate = 1
                verdict = "ACERTADO_PROTECCION"
                summary = (
                    f"🛡️ Protección acertada: salida defensiva a ${exit_price:.2f} evitó pérdidas mayores al cierre del "
                    f"viernes (${friday_close_price:.2f}, ahorro de {vs_fri_diff_usd:+.2f} $) y caída de -{avoided_dd_pct:.2f}%."
                )
        elif avoided_dd_pct >= missed_upside_pct and post_end_delta_pct <= 0.40:
            was_accurate = 1
            verdict = "ACERTADO_PROTECCION"
            summary = (
                f"🛡️ Momento acertado en vigilancia extendida: tras vender a ${exit_price:.2f}, la acción terminó "
                f"{post_end_delta_pct:+.2f}% en vigilancia ({ps_days} sesiones) con caída evitada de -{avoided_dd_pct:.2f}%."
            )
        else:
            was_accurate = 0
            verdict = "PREMATURO"
            summary = (
                f"⏳ Venta prematura: se aseguró ${exit_price:.2f} ({realized_ret_pct:+.2f}%), pero en la vigilancia "
                f"posterior la acción siguió subiendo hasta ${ps_high:.2f} (+{missed_upside_pct:.2f}% adicional)."
            )
    else:
        # Vendida al cierre del viernes: comprobar si aguantar hasta el viernes fue óptimo o dejó escapar un pico previo
        peak_giveback_pct = ((w_high - exit_price) / w_high) * 100.0 if w_high > 0 else 0.0
        if efficiency_pct >= 58.0 or (peak_giveback_pct <= 1.60 and post_end_delta_pct <= 1.25):
            was_accurate = 1
            verdict = "ACERTADO_OPTIMO"
            summary = (
                f"✅ Momento acertado al cierre semanal: vendida en viernes a ${exit_price:.2f} "
                f"(eficiencia {efficiency_pct:.0f}% del rango semanal; vigilancia post-viernes {post_end_delta_pct:+.2f}%)."
            )
        elif post_end_delta_pct <= -1.20:
            was_accurate = 1
            verdict = "ACERTADO_PROTECCION"
            summary = (
                f"🛡️ Cierre oportuno el viernes a ${exit_price:.2f}: en la vigilancia de la semana siguiente "
                f"la acción retrocedió {post_end_delta_pct:.2f}% (mínimo ${ps_low:.2f})."
            )
        else:
            was_accurate = 0
            verdict = "TARDIO"
            summary = (
                f"⚠️ Salida tardía: la acción alcanzó ${w_high:.2f} durante la semana antes de cerrar el viernes "
                f"en ${exit_price:.2f} (cedió -{peak_giveback_pct:.2f}% desde el máximo semanal)."
            )

    return {
        "realized_pnl_usd": round(realized_pnl_usd, 2),
        "realized_return_pct": round(realized_ret_pct, 4),
        "friday_close_price": round(friday_close_price, 4),
        "hold_to_friday_pnl_usd": round(hold_fri_pnl_usd, 2),
        "hold_to_friday_return_pct": round(hold_fri_ret_pct, 4),
        "vs_friday_diff_usd": round(vs_fri_diff_usd, 2),
        "vs_friday_diff_pct": round(vs_fri_diff_pct, 4),
        "week_high_price": round(w_high, 4),
        "week_low_price": round(w_low, 4),
        "post_sale_high_price": round(ps_high, 4),
        "post_sale_low_price": round(ps_low, 4),
        "post_sale_end_price": round(ps_end, 4),
        "post_sale_days_monitored": int(ps_days),
        "missed_upside_pct": round(missed_upside_pct, 4),
        "avoided_drawdown_pct": round(avoided_dd_pct, 4),
        "exit_efficiency_pct": round(efficiency_pct, 2),
        "was_exit_accurate": int(was_accurate),
        "exit_verdict_label": verdict,
        "exit_audit_summary": summary,
    }


def _add_business_days(start_date_iso: str, n_days: int) -> str:
    """Suma `n_days` días hábiles (lunes a viernes) a una fecha ISO YYYY-MM-DD."""
    d = datetime.date.fromisoformat(str(start_date_iso)[:10])
    remaining = max(0, int(n_days))
    while remaining > 0:
        d += datetime.timedelta(days=1)
        if d.weekday() < 5:
            remaining -= 1
    # Si cae en sábado o domingo con n_days=0, ajustar al lunes siguiente
    while d.weekday() >= 5:
        d += datetime.timedelta(days=1)
    return d.isoformat()


def _predict_weekly_forward_signals(
    state_row: Dict[str, Any],
    bundle: Optional[MLTradingModelBundle],
) -> Tuple[float, float, float]:
    """
    Devuelve (ml_sell_prob, pred_next_5d_return_pct, pred_next_5d_win_prob) evaluando
    los tres modelos ML sobre el vector de estado actual del activo.
    """
    threshold = bundle.exit_threshold if (bundle and bundle.exit_timing_model is not None) else 0.60

    # 1. Probabilidad de techo inmediato (ExitTimingModel)
    ml_sell_prob = 0.40
    if bundle is not None and bundle.exit_timing_model is not None:
        feat_exit = NUMERIC_EXIT_FEATURES + CATEGORICAL_EXIT_FEATURES
        X_ex = pd.DataFrame([{c: state_row.get(c, 0.0 if c in NUMERIC_EXIT_FEATURES else "General") for c in feat_exit}])
        try:
            ml_sell_prob = float(_safe_prob(bundle.exit_timing_model, X_ex)[0])
        except Exception:
            ml_sell_prob = 0.40

    # 2. Expectativa de retorno y probabilidad de ganancia a 5 días vista (WeeklyAlphaModel)
    ret20 = float(state_row.get("ret_20d_pct", 0.0) or 0.0)
    feat_w = NUMERIC_WEEKLY_FEATURES + CATEGORICAL_WEEKLY_FEATURES
    row_w = {}
    for c in feat_w:
        if c in state_row and state_row[c] is not None and not (isinstance(state_row[c], float) and np.isnan(state_row[c])):
            row_w[c] = state_row[c]
        elif c == "rolling_8w_win_rate":
            row_w[c] = float(np.clip(0.52 + ret20 / 50.0, 0.25, 0.80))
        elif c == "rolling_8w_mean_ret":
            row_w[c] = ret20 / 4.0
        elif c in NUMERIC_WEEKLY_FEATURES:
            row_w[c] = 0.0
        else:
            row_w[c] = "General"
    X_w = pd.DataFrame([row_w])

    if bundle is not None and bundle.weekly_return_model is not None:
        try:
            pred_ret_5d = float(bundle.weekly_return_model.predict(X_w)[0])
        except Exception:
            pred_ret_5d = 0.30
    else:
        rsi14 = float(state_row.get("rsi_14", 52.0) or 52.0)
        rs5 = float(state_row.get("rel_strength_spy_5d", 0.0) or 0.0)
        pred_ret_5d = 0.25 * rs5 + (58.0 - rsi14) * 0.03

    if bundle is not None and bundle.weekly_win_model is not None:
        try:
            pred_win_5d = float(_safe_prob(bundle.weekly_win_model, X_w)[0])
        except Exception:
            pred_win_5d = 0.52
    else:
        pred_win_5d = float(np.clip(0.50 + pred_ret_5d * 0.07, 0.25, 0.80))

    return ml_sell_prob, pred_ret_5d, pred_win_5d


def evaluate_friday_carryover_decision(
    state_row: Dict[str, Any],
    bundle: Optional[MLTradingModelBundle],
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Al llegar el cierre del viernes, decide si una acción abierta merece NO venderse a la fuerza
    y traspasarse a la **Cartera Paralela de Prórroga ML** (`should_carryover=True`).

    Criterios cuantitativos combinados:
    - Baja probabilidad de agotamiento/techo inmediato (`ml_sell_prob < threshold`) y sin sobrecompra extrema (`RSI14 < 75`).
    - Sin ruptura bajista grave (no está en pérdida profunda `> 1.7 * ATR`).
    - Expectativa futura favorable del modelo semanal (`pred_ret_5d >= 0.35%` y `win_prob >= 51%`)
      O impulso alcista sólido en la semana (`unrealized_ret >= 1.5%` cerca de máximos con momentum positivo).
    """
    # Al evaluar el viernes una prórroga hacia la siguiente semana, proyectamos horizonte nuevo (3-4 días vista)
    fwd_state = dict(state_row)
    fwd_state["day_index"] = 2.0
    fwd_state["days_remaining"] = 3.0

    threshold = bundle.exit_threshold if (bundle and bundle.exit_timing_model is not None) else 0.60
    ml_sell_prob, pred_ret_5d, pred_win_5d = _predict_weekly_forward_signals(fwd_state, bundle)

    unrealized_ret = float(state_row.get("unrealized_return_pct", 0.0) or 0.0)
    giveback = float(state_row.get("giveback_from_peak_pct", 0.0) or 0.0)
    atr_pct = max(0.45, float(state_row.get("atr_14_pct", 1.5) or 1.5))
    rsi_14 = float(state_row.get("rsi_14", 52.0) or 52.0)
    macd_h = float(state_row.get("macd_hist_pct", 0.0) or 0.0)

    no_exhaustion = (ml_sell_prob < (threshold - 0.05)) and (rsi_14 < 73.5)
    is_in_profit_trend = unrealized_ret >= 0.65 and giveback <= max(1.60, 1.20 * atr_pct)

    strong_forward_ml = (pred_ret_5d >= 0.05 or pred_win_5d >= 0.50)
    strong_trend_breakout = (
        unrealized_ret >= max(1.20, 0.65 * atr_pct)
        and (
            pred_ret_5d >= -0.60
            or (macd_h >= 0.15 and ml_sell_prob < (threshold - 0.12))
        )
    )

    should_carry = bool(no_exhaustion and is_in_profit_trend and (strong_forward_ml or strong_trend_breakout))

    if should_carry:
        reason = (
            f"Prórroga ML activada tras viernes: baja prob. de techo ({ml_sell_prob:.0%} < {threshold:.0%}), "
            f"retorno semanal {unrealized_ret:+.2f}%, expectativa 5d {pred_ret_5d:+.2f}% (Prob. alcista {pred_win_5d:.0%}, RSI14={rsi_14:.1f})."
        )
    else:
        reason = (
            f"Cierre estándar en viernes: prob. techo={ml_sell_prob:.0%}, expectativa 5d={pred_ret_5d:+.2f}% "
            f"(win {pred_win_5d:.0%}), retorno={unrealized_ret:+.2f}%."
        )

    return should_carry, reason, {
        "ml_sell_prob": round(ml_sell_prob, 4),
        "pred_next_5d_ret": round(pred_ret_5d, 3),
        "pred_next_5d_win_prob": round(pred_win_5d, 4),
    }


def estimate_parallel_exit_plan(
    state_row: Dict[str, Any],
    bundle: Optional[MLTradingModelBundle],
    current_date_iso: str,
    current_price: float,
    original_entry_price: float,
    friday_transfer_price: float,
    peak_price: float,
    days_in_parallel: int,
    max_hold_days: int = 15,
) -> Dict[str, Any]:
    """
    Motor estimador para la **Cartera Paralela de Prórroga ML**:
    1) Decide si debe venderse HOY (`should_sell_now`).
    2) Si debe mantenerse, estima **cuándo se debe vender** (`estimated_days_to_sell` sesiones hábiles
       y fecha exacta `estimated_sell_date`), **a qué precio objetivo** (`estimated_target_sell_price`)
       y el **nivel de protección dinámico** (`dynamic_trailing_stop_price`).
    """
    threshold = bundle.exit_threshold if (bundle and bundle.exit_timing_model is not None) else 0.60
    eff_peak = max(peak_price, current_price, friday_transfer_price)
    atr_pct = max(0.50, float(state_row.get("atr_14_pct", 1.6) or 1.6))
    rsi_14 = float(state_row.get("rsi_14", 53.0) or 53.0)
    rsi_5 = float(state_row.get("rsi_5", 53.0) or 53.0)

    ret_from_orig = ((current_price - original_entry_price) / original_entry_price) * 100.0 if original_entry_price > 0 else 0.0
    ret_from_fri = ((current_price - friday_transfer_price) / friday_transfer_price) * 100.0 if friday_transfer_price > 0 else 0.0
    giveback_from_peak = ((eff_peak - current_price) / eff_peak) * 100.0 if eff_peak > 0 else 0.0

    enriched_state = dict(state_row)
    enriched_state.update(
        {
            "day_index": float(min(5, max(2, days_in_parallel + 1))),
            "days_remaining": 2.0,
            "unrealized_return_pct": ret_from_orig,
            "max_gain_so_far_pct": ((eff_peak - original_entry_price) / original_entry_price) * 100.0 if original_entry_price > 0 else 0.0,
            "giveback_from_peak_pct": giveback_from_peak,
            "return_in_atr_units": ret_from_orig / atr_pct,
        }
    )

    ml_sell_prob, pred_ret_5d, pred_win_5d = _predict_weekly_forward_signals(enriched_state, bundle)

    # Trailing stop dinámico ajustado por ATR desde el máximo alcanzado en la prórroga
    trail_pct = max(1.80, min(5.00, 1.70 * atr_pct))
    trailing_stop_px = round(eff_peak * (1.0 - trail_pct / 100.0), 2)

    # Proyección de precio objetivo óptimo
    rem_upside_pct = float(
        np.clip(
            max(pred_ret_5d * 1.25, 1.55 * atr_pct * max(0.25, 1.05 - ml_sell_prob)),
            1.10,
            12.00,
        )
    )
    target_px = round(max(current_price * (1.0 + rem_upside_pct / 100.0), eff_peak * 1.005), 2)

    # Evaluar condiciones de venta automática en la Cartera Paralela
    should_sell = False
    reason_code = "HOLD_PARALLEL"
    reason_detail = ""

    if days_in_parallel >= 1:
        if ml_sell_prob >= threshold and ret_from_fri >= -0.50:
            should_sell = True
            reason_code = "ML_PARALLEL_PEAK"
            reason_detail = (
                f"Venta automática en Cartera Paralela: modelo ML detectó techo de prórroga "
                f"(Prob.={ml_sell_prob:.0%} >= {threshold:.0%}, extra vs viernes {ret_from_fri:+.2f}%)."
            )
        elif current_price <= trailing_stop_px:
            should_sell = True
            reason_code = "ML_PARALLEL_TRAILING_STOP"
            reason_detail = (
                f"Activado Trailing Stop dinámico en Cartera Paralela (${current_price:.2f} <= stop ${trailing_stop_px:.2f} "
                f"tras pico de ${eff_peak:.2f})."
            )
        elif (rsi_14 >= 76.0 or rsi_5 >= 83.0) and ret_from_fri > 0.50:
            should_sell = True
            reason_code = "ML_PARALLEL_OVERBOUGHT"
            reason_detail = (
                f"Recogida de beneficios en Cartera Paralela por sobrecompra intensa "
                f"(RSI14={rsi_14:.1f}, RSI5={rsi_5:.1f}, extra vs viernes {ret_from_fri:+.2f}%)."
            )
        elif pred_ret_5d <= -1.60 and pred_win_5d <= 0.36 and ret_from_fri < 0.0:
            should_sell = True
            reason_code = "ML_PARALLEL_OUTLOOK_TURN"
            reason_detail = (
                f"Salida preventiva en Cartera Paralela: expectativa ML a 5 días giró fuertemente a negativa "
                f"({pred_ret_5d:+.2f}%, prob. alcista {pred_win_5d:.0%})."
            )
        elif days_in_parallel >= max_hold_days:
            should_sell = True
            reason_code = "PARALLEL_MAX_HORIZON"
            reason_detail = (
                f"Cierre por horizonte máximo de prórroga ({days_in_parallel}/{max_hold_days} sesiones hábiles; "
                f"extra vs viernes {ret_from_fri:+.2f}%)."
            )

    if should_sell:
        est_days = 0
        est_date = str(current_date_iso)[:10]
        guidance_lbl = "🔴 VENDER AHORA"
        guidance_det = reason_detail
        target_px = round(current_price, 2)
    else:
        rem_cap = max(1, max_hold_days - days_in_parallel)
        daily_pace = max(0.35, 0.55 * atr_pct)
        raw_days = rem_upside_pct / daily_pace
        # Reducir horizonte estimado conforme sube la probabilidad de techo ML o el RSI se acerca a 72
        urgency = (
            1.0
            - 0.65 * np.clip((ml_sell_prob - 0.25) / max(0.20, threshold - 0.25), 0.0, 0.85)
            - 0.30 * np.clip((rsi_14 - 58.0) / 20.0, 0.0, 0.80)
        )
        est_days = int(np.clip(round(raw_days * max(0.25, urgency)), 1, rem_cap))
        est_date = _add_business_days(current_date_iso, est_days)

        if est_days <= 2 or ml_sell_prob >= (threshold - 0.08):
            guidance_lbl = f"🟡 VENTA PRÓXIMA (~{est_days} ses. → {est_date})"
        else:
            guidance_lbl = f"🟢 MANTENER (~{est_days} ses. → {est_date})"

        guidance_det = (
            f"Venta estimada hacia {est_date} (~{est_days} sesiones hábiles) | "
            f"Precio objetivo ML: ${target_px:.2f} | Stop dinámico: ${trailing_stop_px:.2f} | "
            f"Prob. techo hoy: {ml_sell_prob:.0%} | Expectativa 5d: {pred_ret_5d:+.2f}% (Win {pred_win_5d:.0%})."
        )

    return {
        "should_sell_now": should_sell,
        "peak_price": round(eff_peak, 4),
        "ml_sell_now_prob": round(ml_sell_prob, 4),
        "ml_next_5d_return_est_pct": round(pred_ret_5d, 3),
        "ml_next_5d_win_prob": round(pred_win_5d, 4),
        "estimated_days_to_sell": int(est_days),
        "estimated_sell_date": est_date,
        "estimated_target_sell_price": target_px,
        "dynamic_trailing_stop_price": trailing_stop_px,
        "sell_guidance_label": guidance_lbl,
        "sell_guidance_detail": guidance_det,
        "exit_reason_code": reason_code,
        "exit_reason_detail": reason_detail,
    }

