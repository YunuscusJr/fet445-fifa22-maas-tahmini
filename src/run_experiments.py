"""FET445 Final Projesi — Modelleme Aşaması Uçtan Uca Deney Betiği.

Yeni Değerlendirme Ölçütleri (Dr. Yıldız Karadayı) ile %100 uyumludur:
  - Katmanlı (maaş dilimine göre) %80/%20 eğitim/test bölmesi ve katmanlı 5-katlı ÇD (indeksler data/splits/ altında saklanır)
  - 4 ortak ölçüt: RMSE (birincil), MAE, R², MAPE (%) + Eğitim-ÇD aşırı öğrenme farkı + eğitim süresi
  - 4 öznitelik seçimi yolu (Pipeline içinde): Tüm Öznitelikler (referans), Filtre (ANOVA F), Gömülü (L1/Lasso), PCA
  - Kukla -> Temel (en az 2) -> Topluluk (en az 2: Rastgele Orman, HistGradientBoosting, Ekstra Ağaçlar)
  - Nihai test kümesi yalnızca en sonda, seçilen en iyi model ve kukla referansı için bir kez kullanılır.

Kullanım (depo kök dizininden):
    python src/run_experiments.py
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    make_scorer,
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

# Ensure project root is importable when executed as `python src/run_experiments.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing import (
    ATT_COLS,
    DEF_COLS,
    GK_COLS,
    MOV_COLS,
    RANDOM_STATE,
    RAW_NUM_COLS,
    SKILL_COLS,
    TARGET_COL,
    build_feature_selector,
    build_preprocessor,
    create_or_load_splits,
    load_data,
)

warnings.filterwarnings("ignore")

DATA_PATH = REPO_ROOT / "data" / "fifa_openml_45012.csv"
SPLITS_DIR = REPO_ROOT / "data" / "splits"
FIGURES_DIR = REPO_ROOT / "figures"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def mape_pct(y_true, y_pred) -> float:
    return float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)


SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
    "mape": make_scorer(mape_pct, greater_is_better=False),
}


def make_pipeline(model, scale_numeric: bool, use_fe: bool, fs_method: str, log_target: bool = False):
    steps = [
        ("prep", build_preprocessor(scale_numeric=scale_numeric, use_fe=use_fe, min_frequency=50)),
    ]
    if fs_method != "all":
        steps.append(("fs", build_feature_selector(fs_method)))
    steps.append(("model", model))
    pipe = Pipeline(steps)
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def get_selected_feature_count(fitted_estimator, X_sample: pd.DataFrame) -> tuple[int, list[str]]:
    """Eğitilmiş pipeline'dan seçilen öznitelik sayısını ve adlarını döndürür."""
    est = fitted_estimator.regressor_ if isinstance(fitted_estimator, TransformedTargetRegressor) else fitted_estimator
    if "prep" not in est.named_steps:
        return 0, []
    ct = est.named_steps["prep"].named_steps["ct"]
    names = list(ct.get_feature_names_out())
    if "fs" not in est.named_steps or est.named_steps["fs"] == "passthrough":
        return len(names), names
    fs = est.named_steps["fs"]
    if hasattr(fs, "get_support"):
        mask = fs.get_support()
        selected = [n for n, m in zip(names, mask) if m]
        return len(selected), selected
    if hasattr(fs, "n_components_"):
        n_c = int(fs.n_components_)
        return n_c, [f"PC{i + 1}" for i in range(n_c)]
    return len(names), names


def run_all():
    t_global = time.time()
    df = load_data(DATA_PATH)
    train_idx, test_idx, cv_splits = create_or_load_splits(df, splits_dir=SPLITS_DIR)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train, y_train = X.iloc[train_idx].reset_index(drop=True), y.iloc[train_idx].reset_index(drop=True)
    X_test, y_test = X.iloc[test_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)

    # -----------------------------------------------------------------------
    # 1. EDA Statistics (Strict: target relationships on TRAIN ONLY)
    # -----------------------------------------------------------------------
    y_all = df[TARGET_COL]
    q1, med, q3 = np.percentile(y_all, [25, 50, 75])
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    n_outliers_iqr = int((y_all > upper_fence).sum())

    pearson_corr = X_train[RAW_NUM_COLS].corrwith(y_train).sort_values(ascending=False)
    spearman_corr = X_train[RAW_NUM_COLS].corrwith(y_train, method="spearman").sort_values(ascending=False)
    mi_vals = mutual_info_regression(X_train[RAW_NUM_COLS], y_train, random_state=RANDOM_STATE)
    mi_series = pd.Series(mi_vals, index=RAW_NUM_COLS).sort_values(ascending=False)

    # Multicollinearity check on train numeric features
    corr_matrix = X_train[RAW_NUM_COLS].corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr_pairs = []
    for col in upper_tri.columns:
        for row_name, val in upper_tri[col].dropna().items():
            if val >= 0.85:
                high_corr_pairs.append({"f1": row_name, "f2": col, "r": round(float(val), 4)})
    high_corr_pairs.sort(key=lambda d: -d["r"])

    gk_mean_all = df[GK_COLS].mean(axis=1)
    is_gk_all = gk_mean_all > 45.0
    age_bins = [15, 21, 25, 29, 33, 60]
    age_labels = ["16-21", "22-25", "26-29", "30-33", "34+"]
    age_groups_train = pd.cut(X_train["age"], bins=age_bins, labels=age_labels)

    eda_stats = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_features": int(df.shape[1] - 1),
        "n_numeric_features": len(RAW_NUM_COLS),
        "n_categorical_features": 1,
        "n_nulls": int(df.isna().sum().sum()),
        "n_dups_exact": int(df.duplicated().sum()),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_wage_mean": round(float(y_train.mean()), 2),
        "test_wage_mean": round(float(y_test.mean()), 2),
        "train_wage_median": round(float(y_train.median()), 2),
        "test_wage_median": round(float(y_test.median()), 2),
        "wage_min": float(y_all.min()),
        "wage_q1": float(q1),
        "wage_median": float(med),
        "wage_mean": float(y_all.mean()),
        "wage_std": float(y_all.std()),
        "wage_q3": float(q3),
        "wage_p90": float(np.percentile(y_all, 90)),
        "wage_p95": float(np.percentile(y_all, 95)),
        "wage_p99": float(np.percentile(y_all, 99)),
        "wage_max": float(y_all.max()),
        "wage_skew": float(y_all.skew()),
        "wage_kurt": float(y_all.kurt()),
        "wage_iqr_upper": float(upper_fence),
        "wage_n_outliers_iqr": n_outliers_iqr,
        "wage_pct_outliers_iqr": round(float(100.0 * n_outliers_iqr / len(df)), 2),
        "n_nationalities": int(df["nationality_name"].nunique()),
        "nationalities_lt_10": int((df["nationality_name"].value_counts() < 10).sum()),
        "nationalities_ge_50": int((df["nationality_name"].value_counts() >= 50).sum()),
        "age_min": int(df["age"].min()),
        "age_max": int(df["age"].max()),
        "age_mean": round(float(df["age"].mean()), 2),
        "age_std": round(float(df["age"].std()), 2),
        "overall_min": int(df["overall"].min()),
        "overall_max": int(df["overall"].max()),
        "n_gk_profile": int(is_gk_all.sum()),
        "pct_gk_profile": round(float(100.0 * is_gk_all.mean()), 2),
        "gk_mean_wage": round(float(df.loc[is_gk_all, TARGET_COL].mean()), 2),
        "outfield_mean_wage": round(float(df.loc[~is_gk_all, TARGET_COL].mean()), 2),
        "age_group_wage_mean": {
            str(k): round(float(v), 2) for k, v in y_train.groupby(age_groups_train, observed=False).mean().items()
        },
        "top_pearson": {k: round(float(v), 4) for k, v in pearson_corr.head(10).items()},
        "top_spearman": {k: round(float(v), 4) for k, v in spearman_corr.head(10).items()},
        "top_mi": {k: round(float(v), 4) for k, v in mi_series.head(10).items()},
        "n_high_corr_pairs_ge_085": len(high_corr_pairs),
        "top_high_corr_pairs": high_corr_pairs[:8],
    }

    # -----------------------------------------------------------------------
    # 2. Model Ladder: Kukla -> Temel -> Topluluk across Feature Selection Paths
    # -----------------------------------------------------------------------
    experiments = [
        # --- KUKLA (DUMMY) ---
        {
            "key": "dummy_mean",
            "category": "Kukla",
            "model_name": "DummyRegressor (Ortalama)",
            "fs_label": "Yok (0)",
            "fs_method": "none",
            "estimator": Pipeline([("model", DummyRegressor(strategy="mean"))]),
            "param_grid": None,
        },
        {
            "key": "dummy_median",
            "category": "Kukla",
            "model_name": "DummyRegressor (Medyan)",
            "fs_label": "Yok (0)",
            "fs_method": "none",
            "estimator": Pipeline([("model", DummyRegressor(strategy="median"))]),
            "param_grid": None,
        },
        # --- TEMEL MODELLER ---
        {
            "key": "ols_raw",
            "category": "Temel",
            "model_name": "Doğrusal Regresyon (OLS)",
            "fs_label": "Ham Öznitelikler",
            "fs_method": "raw",
            "estimator": make_pipeline(LinearRegression(), scale_numeric=True, use_fe=False, fs_method="all"),
            "param_grid": None,
        },
        {
            "key": "ridge_all",
            "category": "Temel",
            "model_name": "Ridge Regresyon",
            "fs_label": "Tüm Öznitelikler (ÖM)",
            "fs_method": "all",
            "estimator": make_pipeline(Ridge(), scale_numeric=True, use_fe=True, fs_method="all"),
            "param_grid": {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
        },
        {
            "key": "ridge_pca",
            "category": "Temel",
            "model_name": "Ridge Regresyon",
            "fs_label": "PCA (%95 Varyans)",
            "fs_method": "pca",
            "estimator": make_pipeline(Ridge(), scale_numeric=True, use_fe=True, fs_method="pca"),
            "param_grid": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        },
        {
            "key": "log_ridge_all",
            "category": "Temel",
            "model_name": "Log-Ridge Regresyon",
            "fs_label": "Tüm Öznitelikler (ÖM)",
            "fs_method": "all",
            "estimator": make_pipeline(Ridge(), scale_numeric=True, use_fe=True, fs_method="all", log_target=True),
            "param_grid": {"regressor__model__alpha": [1.0, 10.0, 50.0, 100.0, 300.0]},
        },
        {
            "key": "log_ridge_filter",
            "category": "Temel",
            "model_name": "Log-Ridge Regresyon",
            "fs_label": "Filtre: ANOVA F (k=25)",
            "fs_method": "filter_f",
            "estimator": make_pipeline(Ridge(), scale_numeric=True, use_fe=True, fs_method="filter_f", log_target=True),
            "param_grid": {"regressor__model__alpha": [1.0, 10.0, 50.0, 100.0, 300.0]},
        },
        {
            "key": "log_ridge_lasso",
            "category": "Temel",
            "model_name": "Log-Ridge Regresyon",
            "fs_label": "Gömülü: L1/Lasso",
            "fs_method": "embedded_lasso",
            "estimator": make_pipeline(Ridge(), scale_numeric=True, use_fe=True, fs_method="embedded_lasso", log_target=True),
            "param_grid": {"regressor__model__alpha": [1.0, 10.0, 50.0, 100.0, 300.0]},
        },
        {
            "key": "knn_filter",
            "category": "Temel",
            "model_name": "k-NN Regresörü",
            "fs_label": "Filtre: ANOVA F (k=25)",
            "fs_method": "filter_f",
            "estimator": make_pipeline(KNeighborsRegressor(), scale_numeric=True, use_fe=True, fs_method="filter_f"),
            "param_grid": {"model__n_neighbors": [5, 11, 21, 31], "model__weights": ["uniform", "distance"]},
        },
        {
            "key": "dt_all",
            "category": "Temel",
            "model_name": "Regresyon Ağacı (DT)",
            "fs_label": "Tüm Öznitelikler (ÖM)",
            "fs_method": "all",
            "estimator": make_pipeline(DecisionTreeRegressor(random_state=RANDOM_STATE), scale_numeric=False, use_fe=True, fs_method="all"),
            "param_grid": {
                "model__max_depth": [5, 6, 8, 10, 12],
                "model__min_samples_leaf": [10, 20, 40],
                "model__min_samples_split": [20, 50],
            },
        },
        # --- TOPLULUK MODELLERİ (3 farklı topluluk ailesi) ---
        {
            "key": "rf_all",
            "category": "Topluluk",
            "model_name": "Rastgele Orman (RF)",
            "fs_label": "Tüm Öznitelikler (ÖM)",
            "fs_method": "all",
            "estimator": make_pipeline(
                RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
                scale_numeric=False,
                use_fe=True,
                fs_method="all",
            ),
            "param_grid": {
                "model__max_depth": [12, 18, None],
                "model__min_samples_leaf": [2, 5],
                "model__max_features": ["sqrt", 0.5],
            },
        },
        {
            "key": "rf_filter",
            "category": "Topluluk",
            "model_name": "Rastgele Orman (RF)",
            "fs_label": "Filtre: ANOVA F (k=25)",
            "fs_method": "filter_f",
            "estimator": make_pipeline(
                RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
                scale_numeric=False,
                use_fe=True,
                fs_method="filter_f",
            ),
            "param_grid": {
                "model__max_depth": [12, None],
                "model__min_samples_leaf": [2, 5],
                "model__max_features": ["sqrt", 0.6],
            },
        },
        {
            "key": "rf_lasso",
            "category": "Topluluk",
            "model_name": "Rastgele Orman (RF)",
            "fs_label": "Gömülü: L1/Lasso",
            "fs_method": "embedded_lasso",
            "estimator": make_pipeline(
                RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
                scale_numeric=True,
                use_fe=True,
                fs_method="embedded_lasso",
            ),
            "param_grid": {
                "model__max_depth": [12, None],
                "model__min_samples_leaf": [2, 5],
                "model__max_features": ["sqrt", 0.6],
            },
        },
        {
            "key": "hgb_all",
            "category": "Topluluk",
            "model_name": "Gradyan Artırma (HGB)",
            "fs_label": "Tüm Öznitelikler (ÖM)",
            "fs_method": "all",
            "estimator": make_pipeline(
                HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                scale_numeric=False,
                use_fe=True,
                fs_method="all",
            ),
            "param_grid": {
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_leaf_nodes": [15, 31, 63],
                "model__min_samples_leaf": [20, 40],
                "model__l2_regularization": [0.0, 1.0, 5.0],
            },
        },
        {
            "key": "hgb_filter",
            "category": "Topluluk",
            "model_name": "Gradyan Artırma (HGB)",
            "fs_label": "Filtre: ANOVA F (k=25)",
            "fs_method": "filter_f",
            "estimator": make_pipeline(
                HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                scale_numeric=False,
                use_fe=True,
                fs_method="filter_f",
            ),
            "param_grid": {
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_leaf_nodes": [15, 31],
                "model__min_samples_leaf": [20, 40],
            },
        },
        {
            "key": "et_all",
            "category": "Topluluk",
            "model_name": "Ekstra Ağaçlar (ET)",
            "fs_label": "Tüm Öznitelikler (ÖM)",
            "fs_method": "all",
            "estimator": make_pipeline(
                ExtraTreesRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
                scale_numeric=False,
                use_fe=True,
                fs_method="all",
            ),
            "param_grid": {
                "model__max_depth": [14, None],
                "model__min_samples_leaf": [2, 5],
                "model__max_features": ["sqrt", 0.5],
            },
        },
    ]

    results_list = []
    fitted_estimators = {}
    feature_subsets_report = {}

    for exp in experiments:
        t0 = time.time()
        if exp["param_grid"]:
            gs = GridSearchCV(
                exp["estimator"],
                param_grid=exp["param_grid"],
                cv=cv_splits,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            gs.fit(X_train, y_train)
            best_est = gs.best_estimator_
            best_p = gs.best_params_
        else:
            best_est = exp["estimator"]
            best_est.fit(X_train, y_train)
            best_p = {}
        tuning_time = time.time() - t0

        # Evaluate best configuration on shared 5-fold CV (both train & val scores!)
        cv_out = cross_validate(
            best_est,
            X_train,
            y_train,
            cv=cv_splits,
            scoring=SCORING,
            return_train_score=True,
            n_jobs=-1,
        )

        # Fit once on full train to measure exact single-fit duration and selected feature count
        t_fit0 = time.time()
        best_est.fit(X_train, y_train)
        fit_time_s = time.time() - t_fit0

        n_feats_used, feat_names = get_selected_feature_count(best_est, X_train)
        if exp["fs_label"] not in feature_subsets_report and n_feats_used > 0:
            feature_subsets_report[exp["fs_label"]] = {
                "n_features": n_feats_used,
                "sample_features": feat_names[:15],
            }

        cv_rmse = -cv_out["test_rmse"]
        tr_rmse = -cv_out["train_rmse"]
        cv_mae = -cv_out["test_mae"]
        cv_r2 = cv_out["test_r2"]
        tr_r2 = cv_out["train_r2"]
        cv_mape = -cv_out["test_mape"]

        row = {
            "key": exp["key"],
            "category": exp["category"],
            "model_name": exp["model_name"],
            "fs_label": exp["fs_label"],
            "n_features": n_feats_used,
            "best_params": best_p,
            "cv_rmse_mean": float(cv_rmse.mean()),
            "cv_rmse_std": float(cv_rmse.std(ddof=1)),
            "train_rmse_mean": float(tr_rmse.mean()),
            "overfit_rmse_gap": float(cv_rmse.mean() - tr_rmse.mean()),
            "cv_mae_mean": float(cv_mae.mean()),
            "cv_mae_std": float(cv_mae.std(ddof=1)),
            "cv_r2_mean": float(cv_r2.mean()),
            "cv_r2_std": float(cv_r2.std(ddof=1)),
            "train_r2_mean": float(tr_r2.mean()),
            "cv_mape_mean": float(cv_mape.mean()),
            "cv_mape_std": float(cv_mape.std(ddof=1)),
            "fit_time_s": round(fit_time_s, 3),
            "tuning_time_s": round(tuning_time, 2),
        }
        results_list.append(row)
        fitted_estimators[exp["key"]] = best_est

        print(
            f"[{row['category']:8s}] {row['model_name']:26s} | {row['fs_label']:22s} ({n_feats_used:2d}) | "
            f"RMSE={row['cv_rmse_mean']:8.1f}±{row['cv_rmse_std']:5.1f} (Tr:{row['train_rmse_mean']:7.1f}) | "
            f"MAE={row['cv_mae_mean']:6.1f} | R2={row['cv_r2_mean']:.4f} | MAPE={row['cv_mape_mean']:5.1f}% | {fit_time_s:.2f}s"
        )

    # OLS negative predictions check on train
    ols_preds_tr = fitted_estimators["ols_raw"].predict(X_train)
    eda_stats["ols_raw_neg_pred_pct"] = round(float(100.0 * (ols_preds_tr < 0).mean()), 2)

    # -----------------------------------------------------------------------
    # 3. SINGLE FINAL TEST SET EVALUATION (Winning model + Dummy reference)
    # -----------------------------------------------------------------------
    non_dummy = [r for r in results_list if r["category"] != "Kukla"]
    best_row = min(non_dummy, key=lambda r: r["cv_rmse_mean"])
    best_key = best_row["key"]
    best_est = fitted_estimators[best_key]

    y_pred_test = best_est.predict(X_test)
    y_pred_dummy = fitted_estimators["dummy_mean"].predict(X_test)

    test_metrics = {
        "selected_key": best_key,
        "selected_model": f"{best_row['model_name']} [{best_row['fs_label']}]",
        "selected_n_features": best_row["n_features"],
        "selected_rmse": float(root_mean_squared_error(y_test, y_pred_test)),
        "selected_mae": float(mean_absolute_error(y_test, y_pred_test)),
        "selected_medae": float(median_absolute_error(y_test, y_pred_test)),
        "selected_r2": float(r2_score(y_test, y_pred_test)),
        "selected_mape": mape_pct(y_test, y_pred_test),
        "dummy_rmse": float(root_mean_squared_error(y_test, y_pred_dummy)),
        "dummy_mae": float(mean_absolute_error(y_test, y_pred_dummy)),
        "dummy_r2": float(r2_score(y_test, y_pred_dummy)),
        "dummy_mape": mape_pct(y_test, y_pred_dummy),
    }
    test_metrics["rmse_reduction_vs_dummy_pct"] = round(
        100.0 * (1.0 - test_metrics["selected_rmse"] / test_metrics["dummy_rmse"]), 2
    )
    test_metrics["mae_reduction_vs_dummy_pct"] = round(
        100.0 * (1.0 - test_metrics["selected_mae"] / test_metrics["dummy_mae"]), 2
    )

    print("\n=== NİHAİ TEST KÜMESİ SONUCU (TEK SEFERLİK) ===")
    print(json.dumps(test_metrics, indent=2, ensure_ascii=False))

    # Save clean CSV comparison table
    comp_rows = []
    for r in results_list:
        t_rmse = (
            f"{test_metrics['selected_rmse']:.1f}"
            if r["key"] == best_key
            else (f"{test_metrics['dummy_rmse']:.1f}" if r["key"] == "dummy_mean" else "—")
        )
        t_mae = (
            f"{test_metrics['selected_mae']:.1f}"
            if r["key"] == best_key
            else (f"{test_metrics['dummy_mae']:.1f}" if r["key"] == "dummy_mean" else "—")
        )
        t_r2 = (
            f"{test_metrics['selected_r2']:.4f}"
            if r["key"] == best_key
            else (f"{test_metrics['dummy_r2']:.4f}" if r["key"] == "dummy_mean" else "—")
        )
        t_mape = (
            f"{test_metrics['selected_mape']:.1f}"
            if r["key"] == best_key
            else (f"{test_metrics['dummy_mape']:.1f}" if r["key"] == "dummy_mean" else "—")
        )
        comp_rows.append({
            "Kategori": r["category"],
            "Model": r["model_name"],
            "Öznitelik Alt Kümesi": f"{r['fs_label']} ({r['n_features']})",
            "ÇD RMSE (€)": f"{r['cv_rmse_mean']:.1f} ± {r['cv_rmse_std']:.1f}",
            "Eğitim RMSE (€)": f"{r['train_rmse_mean']:.1f}",
            "ÇD MAE (€)": f"{r['cv_mae_mean']:.1f} ± {r['cv_mae_std']:.1f}",
            "ÇD R²": f"{r['cv_r2_mean']:.4f} ± {r['cv_r2_std']:.4f}",
            "ÇD MAPE (%)": f"{r['cv_mape_mean']:.1f} ± {r['cv_mape_std']:.1f}",
            "Test RMSE (€)": t_rmse,
            "Test MAE (€)": t_mae,
            "Test R²": t_r2,
            "Test MAPE (%)": t_mape,
            "Eğitim Süresi (sn)": r["fit_time_s"],
        })
    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "model_comparison_table.csv", index=False)

    # -----------------------------------------------------------------------
    # 4. Error Analysis & Subgroup / Ethics Evaluation on Test Set
    # -----------------------------------------------------------------------
    test_df = X_test.copy()
    test_df["y_true"] = y_test.values
    test_df["y_pred"] = y_pred_test
    test_df["residual"] = test_df["y_true"] - test_df["y_pred"]
    test_df["abs_err"] = np.abs(test_df["residual"])
    test_df["ape"] = 100.0 * test_df["abs_err"] / test_df["y_true"]

    wage_bins = [0, 2000, 10000, 50000, 400000]
    wage_labels = ["Düşük (≤2K €)", "Orta (2K–10K €)", "Yüksek (10K–50K €)", "Elit (>50K €)"]
    test_df["wage_tier"] = pd.cut(test_df["y_true"], bins=wage_bins, labels=wage_labels)
    tier_stats = {
        str(lbl): {
            "n": int(len(grp)),
            "mean_wage": round(float(grp["y_true"].mean()), 1),
            "mae": round(float(grp["abs_err"].mean()), 1),
            "rmse": round(float(np.sqrt(np.mean(grp["residual"] ** 2))), 1),
            "mape": round(float(grp["ape"].mean()), 1),
            "mean_bias": round(float(grp["residual"].mean()), 1),
        }
        for lbl, grp in test_df.groupby("wage_tier", observed=False)
    }

    test_df["age_group"] = pd.cut(test_df["age"], bins=age_bins, labels=age_labels)
    age_err_stats = {
        str(lbl): {
            "n": int(len(grp)),
            "mean_wage": round(float(grp["y_true"].mean()), 1),
            "mae": round(float(grp["abs_err"].mean()), 1),
            "rmse": round(float(np.sqrt(np.mean(grp["residual"] ** 2))), 1),
            "mape": round(float(grp["ape"].mean()), 1),
        }
        for lbl, grp in test_df.groupby("age_group", observed=False)
    }

    top5_nats = X_train["nationality_name"].value_counts().head(5).index.tolist()
    test_df["nat_group"] = test_df["nationality_name"].apply(lambda x: x if x in top5_nats else "Diğer (158 Ülke)")
    nat_err_stats = {
        str(lbl): {
            "n": int(len(grp)),
            "mean_wage": round(float(grp["y_true"].mean()), 1),
            "mae": round(float(grp["abs_err"].mean()), 1),
            "rmse": round(float(np.sqrt(np.mean(grp["residual"] ** 2))), 1),
            "mape": round(float(grp["ape"].mean()), 1),
        }
        for lbl, grp in test_df.groupby("nat_group")
    }

    test_df["role"] = np.where(test_df[GK_COLS].mean(axis=1) > 45.0, "Kaleci", "Saha Oyuncusu")
    role_err_stats = {
        str(lbl): {
            "n": int(len(grp)),
            "mean_wage": round(float(grp["y_true"].mean()), 1),
            "mae": round(float(grp["abs_err"].mean()), 1),
            "rmse": round(float(np.sqrt(np.mean(grp["residual"] ** 2))), 1),
            "mape": round(float(grp["ape"].mean()), 1),
        }
        for lbl, grp in test_df.groupby("role")
    }

    # -----------------------------------------------------------------------
    # 5. Permutation Importance on Test Set & Log-Ridge Coefficients
    # -----------------------------------------------------------------------
    perm = permutation_importance(
        best_est,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)

    log_ridge_est = fitted_estimators["log_ridge_all"]
    lr_names = log_ridge_est.regressor_.named_steps["prep"].named_steps["ct"].get_feature_names_out()
    lr_coefs = log_ridge_est.regressor_.named_steps["model"].coef_
    coef_df = pd.DataFrame({"feature": lr_names, "coef": lr_coefs})
    coef_df["abs_coef"] = coef_df["coef"].abs()
    top_lr_coefs = coef_df.sort_values("abs_coef", ascending=False).head(10).to_dict(orient="records")

    # -----------------------------------------------------------------------
    # 6. Publication-Quality Turkish Figures (300 DPI, titled, labeled + units)
    # -----------------------------------------------------------------------
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    C_BLUE = "#1f4e79"
    C_TEAL = "#2b8cbe"
    C_ORANGE = "#d95f02"
    C_GRAY = "#7f7f7f"
    C_GREEN = "#2ca02c"

    # Fig 1: Target distribution & overall nonlinearity
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=300)
    axes[0].hist(y_train / 1000.0, bins=50, color=C_BLUE, edgecolor="white", alpha=0.88)
    axes[0].axvline(y_train.mean() / 1000.0, color=C_ORANGE, ls="--", lw=1.6, label=f"Ort: {y_train.mean()/1000:.1f}K €")
    axes[0].axvline(y_train.median() / 1000.0, color=C_GREEN, ls=":", lw=1.8, label=f"Medyan: {y_train.median()/1000:.1f}K €")
    axes[0].set_title("(a) Haftalık Maaş Dağılımı (Ham)", fontweight="bold")
    axes[0].set_xlabel("Haftalık Maaş (Bin €)")
    axes[0].set_ylabel("Oyuncu Sayısı (Kişi)")
    axes[0].legend(fontsize=8.5)

    axes[1].hist(np.log10(y_train), bins=35, color=C_TEAL, edgecolor="white", alpha=0.88)
    axes[1].set_title("(b) log10(Maaş) Dağılımı", fontweight="bold")
    axes[1].set_xlabel("log10(Haftalık Maaş, €)")
    axes[1].set_ylabel("Oyuncu Sayısı (Kişi)")

    sample_idx = X_train.sample(n=4000, random_state=RANDOM_STATE).index
    axes[2].scatter(X_train.loc[sample_idx, "overall"], y_train.loc[sample_idx] / 1000.0, alpha=0.24, s=12, color=C_BLUE, edgecolors="none")
    ov_curve = y_train.groupby(X_train["overall"]).mean() / 1000.0
    axes[2].plot(ov_curve.index, ov_curve.values, color=C_ORANGE, lw=2.2, label="Ortalama Maaş")
    axes[2].set_title("(c) Genel Puan (overall) vs. Maaş", fontweight="bold")
    axes[2].set_xlabel("Genel Puan (0–99 Puan)")
    axes[2].set_ylabel("Haftalık Maaş (Bin €)")
    axes[2].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_eda_target.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 2: Pearson vs Spearman & Age Group Boxplot
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=300)
    top12_feats = spearman_corr.abs().sort_values(ascending=False).head(12).index.tolist()[::-1]
    y_pos = np.arange(len(top12_feats))
    bh = 0.36
    axes[0].barh(y_pos + bh / 2, [pearson_corr[f] for f in top12_feats], height=bh, color=C_BLUE, label="Pearson r")
    axes[0].barh(y_pos - bh / 2, [spearman_corr[f] for f in top12_feats], height=bh, color=C_ORANGE, label="Spearman ρ")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top12_feats, fontsize=8.8)
    axes[0].set_xlabel("Korelasyon Katsayısı (Birim Yok)")
    axes[0].set_title("(a) Maaş ile En Güçlü İlişkili 12 Öznitelik", fontweight="bold")
    axes[0].legend(fontsize=8.8, loc="lower right")
    axes[0].axvline(0, color="black", lw=0.7)

    age_plot_df = pd.DataFrame({"Yaş Grubu (Yıl)": age_groups_train, "Maaş (€)": y_train})
    sns.boxplot(data=age_plot_df, x="Yaş Grubu (Yıl)", y="Maaş (€)", ax=axes[1], color=C_TEAL, fliersize=2, width=0.55)
    axes[1].set_yscale("log")
    axes[1].set_title("(b) Yaş Gruplarına Göre Maaş Dağılımı (Log Ölçek)", fontweight="bold")
    axes[1].set_xlabel("Yaş Grubu (Yıl)")
    axes[1].set_ylabel("Haftalık Maaş (€, Log Ölçek)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_eda_corr_age.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 3: Multicollinearity Heatmap (Sub-group averages + key vars)
    mc_df = pd.DataFrame({
        "overall": X_train["overall"],
        "potential": X_train["potential"],
        "age": X_train["age"],
        "attacking_ort": X_train[ATT_COLS].mean(axis=1),
        "skill_ort": X_train[SKILL_COLS].mean(axis=1),
        "movement_ort": X_train[MOV_COLS].mean(axis=1),
        "defending_ort": X_train[DEF_COLS].mean(axis=1),
        "goalkeeping_ort": X_train[GK_COLS].mean(axis=1),
        "wage_eur": y_train,
    })
    fig, ax = plt.subplots(figsize=(7.6, 5.4), dpi=300)
    sns.heatmap(mc_df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.4, cbar_kws={"label": "Pearson r"}, ax=ax, annot_kws={"size": 8.5})
    ax.set_title("Öznitelik Grupları Arası Çoklu Doğrusallık ve Hedef Korelasyonu (Eğitim Kümesi)", fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_eda_multicollinearity.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 4: Model Comparison (CV RMSE ± std & Train vs CV Overfitting Check)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300)
    labels_short = [f"{r['model_name']}\n[{r['fs_label']}]" for r in results_list]
    cv_rmses = [r["cv_rmse_mean"] / 1000.0 for r in results_list]
    cv_stds = [r["cv_rmse_std"] / 1000.0 for r in results_list]
    tr_rmses = [r["train_rmse_mean"] / 1000.0 for r in results_list]
    y_i = np.arange(len(results_list))
    bar_cols = [
        C_GRAY if r["category"] == "Kukla" else (C_ORANGE if r["key"] == best_key else (C_TEAL if r["category"] == "Topluluk" else C_BLUE))
        for r in results_list
    ]

    axes[0].barh(y_i, cv_rmses, xerr=cv_stds, color=bar_cols, alpha=0.92, capsize=2.5)
    axes[0].set_yticks(y_i)
    axes[0].set_yticklabels(labels_short, fontsize=7.6)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("5-Katlı ÇD RMSE (Bin €) — Düşük Daha İyi")
    axes[0].set_title("(a) Kukla → Temel → Topluluk ÇD RMSE", fontweight="bold")
    for idx_b, (m, s) in enumerate(zip(cv_rmses, cv_stds)):
        axes[0].text(m + s + 0.35, idx_b, f"{m:.2f}K", va="center", fontsize=7.6)
    axes[0].set_xlim(0, max(cv_rmses) * 1.24)

    # Panel (b): Train RMSE vs CV RMSE (Overfitting check)
    bh2 = 0.36
    axes[1].barh(y_i - bh2 / 2, tr_rmses, height=bh2, color="#9ecae1", label="Eğitim RMSE")
    axes[1].barh(y_i + bh2 / 2, cv_rmses, height=bh2, color=C_BLUE, label="5-Katlı ÇD RMSE")
    axes[1].set_yticks(y_i)
    axes[1].set_yticklabels([""] * len(results_list))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("RMSE (Bin €)")
    axes[1].set_title("(b) Aşırı Öğrenme Kontrolü: Eğitim vs. ÇD RMSE", fontweight="bold")
    axes[1].legend(fontsize=8.5, loc="lower right")
    axes[1].set_xlim(0, max(cv_rmses) * 1.15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 5: Error Analysis on Test Set
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), dpi=300)
    axes[0].scatter(y_test / 1000.0, y_pred_test / 1000.0, alpha=0.3, s=12, color=C_BLUE, edgecolors="none")
    lim_max = max(y_test.max(), y_pred_test.max()) / 1000.0 * 1.05
    axes[0].plot([0, lim_max], [0, lim_max], color=C_ORANGE, ls="--", lw=1.6, label="Mükemmel Tahmin (y=x)")
    axes[0].set_title("(a) Gerçek vs. Tahmin (Test Kümesi)", fontweight="bold")
    axes[0].set_xlabel("Gerçek Maaş (Bin €)")
    axes[0].set_ylabel("Tahmin Edilen Maaş (Bin €)")
    axes[0].legend(fontsize=8.5)

    axes[1].scatter(y_pred_test / 1000.0, (y_test - y_pred_test) / 1000.0, alpha=0.3, s=12, color=C_TEAL, edgecolors="none")
    axes[1].axhline(0, color=C_ORANGE, ls="--", lw=1.5)
    axes[1].set_title("(b) Artık (Residual) Grafiği", fontweight="bold")
    axes[1].set_xlabel("Tahmin Edilen Maaş (Bin €)")
    axes[1].set_ylabel("Artık: Gerçek − Tahmin (Bin €)")

    tier_names = list(tier_stats.keys())
    tier_maes = [tier_stats[t]["mae"] / 1000.0 for t in tier_names]
    axes[2].bar(range(len(tier_names)), tier_maes, color=[C_TEAL, C_BLUE, "#386cb0", C_ORANGE], width=0.58)
    axes[2].set_xticks(range(len(tier_names)))
    axes[2].set_xticklabels(["≤2K €", "2K–10K €", "10K–50K €", ">50K €"], fontsize=8.8)
    axes[2].set_title("(c) Maaş Dilimine Göre Test MAE", fontweight="bold")
    axes[2].set_xlabel("Gerçek Maaş Dilimi (€)")
    axes[2].set_ylabel("MAE (Bin €)")
    for i_t, v in enumerate(tier_maes):
        axes[2].text(i_t, v + 0.6, f"{v:.1f}K €", ha="center", fontsize=8.5, fontweight="bold")
    axes[2].set_ylim(0, max(tier_maes) * 1.18)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_error_analysis.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Fig 6: Permutation Importance
    fig, ax = plt.subplots(figsize=(8.8, 4.3), dpi=300)
    top12_p = perm_df.head(12).iloc[::-1]
    ax.barh(top12_p["feature"], top12_p["importance_mean"] / 1000.0,
            xerr=top12_p["importance_std"] / 1000.0, color=C_BLUE, alpha=0.92, capsize=3)
    ax.set_xlabel("Permütasyon Önemi: Test RMSE Artışı (Bin €)")
    ax.set_title(f"{best_row['model_name']} [{best_row['fs_label']}] — En Önemli 12 Öznitelik", fontweight="bold")
    for i_p, (val, std) in enumerate(zip(top12_p["importance_mean"] / 1000.0, top12_p["importance_std"] / 1000.0)):
        ax.text(val + std + 0.15, i_p, f"+{val:.2f}K €", va="center", fontsize=8.4)
    ax.set_xlim(0, (top12_p["importance_mean"].max() / 1000.0) * 1.24)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Schema summary
    schema_info = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            schema_info[col] = {
                "dtype": str(df[col].dtype),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "missing_pct": float(100.0 * df[col].isna().mean()),
            }
        else:
            schema_info[col] = {
                "dtype": "categorical",
                "nunique": int(df[col].nunique()),
                "top": str(df[col].mode()[0]),
                "missing_pct": float(100.0 * df[col].isna().mean()),
            }

    total_runtime = round(time.time() - t_global, 2)
    summary = {
        "environment": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "cpu": platform.processor() or platform.machine(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
            "random_state": RANDOM_STATE,
            "total_runtime_s": total_runtime,
        },
        "eda": eda_stats,
        "schema": schema_info,
        "feature_subsets": feature_subsets_report,
        "experiments": results_list,
        "test_metrics": test_metrics,
        "error_analysis": {
            "wage_tiers": tier_stats,
            "age_groups": age_err_stats,
            "nationality_groups": nat_err_stats,
            "roles": role_err_stats,
        },
        "permutation_importance_top12": perm_df.head(12).to_dict(orient="records"),
        "log_ridge_top10_coefs": top_lr_coefs,
    }
    with open(RESULTS_DIR / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nTamamlandı ({total_runtime} sn). Çıktılar: results/results_summary.json, results/model_comparison_table.csv ve figures/.")


if __name__ == "__main__":
    run_all()
