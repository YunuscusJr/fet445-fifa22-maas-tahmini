"""Modüler modelleme, hiperparametre ayarı, değerlendirme ve hata analizi kütüphanesi.

Bu modül hem Jupyter not defterleri (`_FET445_1.ipynb`, `_FET445_2.ipynb`) hem de
`src/run_experiments.py` tarafından ortak kullanılır.
"""

from __future__ import annotations

import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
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

from src.preprocessing import (
    GK_COLS,
    RANDOM_STATE,
    build_feature_selector,
    build_preprocessor,
)


def mape_pct(y_true, y_pred) -> float:
    return float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)


SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
    "mape": make_scorer(mape_pct, greater_is_better=False),
}


def make_model_pipeline(
    model,
    scale_numeric: bool,
    use_fe: bool,
    fs_method: str,
    log_target: bool = False,
    memory: str | None = None,
):
    """Ön işleme, öznitelik seçimi ve modeli tek bir sızıntısız Pipeline içinde birleştirir."""
    steps = [
        ("prep", build_preprocessor(scale_numeric=scale_numeric, use_fe=use_fe, min_frequency=50)),
    ]
    if fs_method != "all":
        steps.append(("fs", build_feature_selector(fs_method)))
    steps.append(("model", model))
    pipe = Pipeline(steps, memory=memory)
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def get_experiment_specs(group: str = "all") -> list[dict[str, Any]]:
    """Kukla, Temel ve Topluluk model merdiveni tanımlarını döndürür.

    group: 'dummy' | 'base' | 'ensemble' | 'all'
    """
    dummy_specs = [
        {
            "key": "dummy_mean",
            "category": "Kukla",
            "model_name": "DummyRegressor (Ortalama)",
            "fs_label": "Yok (0)",
            "fs_method": "none",
            "builder": lambda mem=None: Pipeline([("model", DummyRegressor(strategy="mean"))]),
            "param_grid": None,
        },
        {
            "key": "dummy_median",
            "category": "Kukla",
            "model_name": "DummyRegressor (Medyan)",
            "fs_label": "Yok (0)",
            "fs_method": "none",
            "builder": lambda mem=None: Pipeline([("model", DummyRegressor(strategy="median"))]),
            "param_grid": None,
        },
    ]

    base_specs = [
        {
            "key": "ols_raw",
            "category": "Temel",
            "model_name": "Doğrusal Regresyon (OLS)",
            "fs_label": "Ham Öznitelikler",
            "fs_method": "raw",
            "builder": lambda mem=None: make_model_pipeline(
                LinearRegression(), scale_numeric=True, use_fe=False, fs_method="all", memory=mem
            ),
            "param_grid": None,
        },
        {
            "key": "ridge_all",
            "category": "Temel",
            "model_name": "Ridge Regresyon",
            "fs_label": "Tüm Öznitelikler (ÖM)",
            "fs_method": "all",
            "builder": lambda mem=None: make_model_pipeline(
                Ridge(), scale_numeric=True, use_fe=True, fs_method="all", memory=mem
            ),
            "param_grid": {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
        },
        {
            "key": "ridge_pca",
            "category": "Temel",
            "model_name": "Ridge Regresyon",
            "fs_label": "PCA (%95 Varyans)",
            "fs_method": "pca",
            "builder": lambda mem=None: make_model_pipeline(
                Ridge(), scale_numeric=True, use_fe=True, fs_method="pca", memory=mem
            ),
            "param_grid": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        },
        {
            "key": "log_ridge_all",
            "category": "Temel",
            "model_name": "Log-Ridge Regresyon",
            "fs_label": "Tüm Öznitelikler (ÖM)",
            "fs_method": "all",
            "builder": lambda mem=None: make_model_pipeline(
                Ridge(), scale_numeric=True, use_fe=True, fs_method="all", log_target=True, memory=mem
            ),
            "param_grid": {"regressor__model__alpha": [1.0, 10.0, 50.0, 100.0, 300.0]},
        },
        {
            "key": "log_ridge_filter",
            "category": "Temel",
            "model_name": "Log-Ridge Regresyon",
            "fs_label": "Filtre: ANOVA F (k=25)",
            "fs_method": "filter_f",
            "builder": lambda mem=None: make_model_pipeline(
                Ridge(), scale_numeric=True, use_fe=True, fs_method="filter_f", log_target=True, memory=mem
            ),
            "param_grid": {"regressor__model__alpha": [1.0, 10.0, 50.0, 100.0, 300.0]},
        },
        {
            "key": "log_ridge_lasso",
            "category": "Temel",
            "model_name": "Log-Ridge Regresyon",
            "fs_label": "Gömülü: L1/Lasso",
            "fs_method": "embedded_lasso",
            "builder": lambda mem=None: make_model_pipeline(
                Ridge(), scale_numeric=True, use_fe=True, fs_method="embedded_lasso", log_target=True, memory=mem
            ),
            "param_grid": {"regressor__model__alpha": [1.0, 10.0, 50.0, 100.0, 300.0]},
        },
        {
            "key": "knn_filter",
            "category": "Temel",
            "model_name": "k-NN Regresörü",
            "fs_label": "Filtre: ANOVA F (k=25)",
            "fs_method": "filter_f",
            "builder": lambda mem=None: make_model_pipeline(
                KNeighborsRegressor(), scale_numeric=True, use_fe=True, fs_method="filter_f", memory=mem
            ),
            "param_grid": {"model__n_neighbors": [5, 11, 21, 31], "model__weights": ["uniform", "distance"]},
        },
        {
            "key": "dt_all",
            "category": "Temel",
            "model_name": "Regresyon Ağacı (DT)",
            "fs_label": "Tüm Öznitelikler (ÖM)",
            "fs_method": "all",
            "builder": lambda mem=None: make_model_pipeline(
                DecisionTreeRegressor(random_state=RANDOM_STATE),
                scale_numeric=False,
                use_fe=True,
                fs_method="all",
                memory=mem,
            ),
            "param_grid": {
                "model__max_depth": [5, 6, 8, 10, 12],
                "model__min_samples_leaf": [10, 20, 40],
                "model__min_samples_split": [20, 50],
            },
        },
    ]

    ensemble_specs = [
        {
            "key": "rf_all",
            "category": "Topluluk",
            "model_name": "Rastgele Orman (RF)",
            "fs_label": "Tüm Öznitelikler (ÖM)",
            "fs_method": "all",
            "builder": lambda mem=None: make_model_pipeline(
                RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
                scale_numeric=False,
                use_fe=True,
                fs_method="all",
                memory=mem,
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
            "builder": lambda mem=None: make_model_pipeline(
                RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
                scale_numeric=False,
                use_fe=True,
                fs_method="filter_f",
                memory=mem,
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
            "builder": lambda mem=None: make_model_pipeline(
                RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
                scale_numeric=True,
                use_fe=True,
                fs_method="embedded_lasso",
                memory=mem,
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
            "builder": lambda mem=None: make_model_pipeline(
                HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                scale_numeric=False,
                use_fe=True,
                fs_method="all",
                memory=mem,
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
            "builder": lambda mem=None: make_model_pipeline(
                HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                scale_numeric=False,
                use_fe=True,
                fs_method="filter_f",
                memory=mem,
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
            "builder": lambda mem=None: make_model_pipeline(
                ExtraTreesRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
                scale_numeric=False,
                use_fe=True,
                fs_method="all",
                memory=mem,
            ),
            "param_grid": {
                "model__max_depth": [14, None],
                "model__min_samples_leaf": [2, 5],
                "model__max_features": ["sqrt", 0.5],
            },
        },
    ]

    if group == "dummy":
        return dummy_specs
    if group == "base":
        return base_specs
    if group == "ensemble":
        return ensemble_specs
    if group == "all":
        return dummy_specs + base_specs + ensemble_specs
    raise ValueError(f"Geçersiz grup: {group}")


def get_selected_feature_info(fitted_estimator) -> tuple[int, list[str]]:
    """Eğitilmiş Pipeline'dan seçilen öznitelik sayısını ve adlarını döndürür."""
    est = (
        fitted_estimator.regressor_
        if isinstance(fitted_estimator, TransformedTargetRegressor)
        else fitted_estimator
    )
    if "prep" not in est.named_steps:
        return 0, []
    names = list(est.named_steps["prep"].named_steps["ct"].get_feature_names_out())
    if "fs" not in est.named_steps or est.named_steps["fs"] == "passthrough":
        return len(names), names
    fs = est.named_steps["fs"]
    if hasattr(fs, "get_support"):
        selected = [n for n, m in zip(names, fs.get_support()) if m]
        return len(selected), selected
    if hasattr(fs, "n_components_"):
        n_c = int(fs.n_components_)
        return n_c, [f"PC{i + 1}" for i in range(n_c)]
    return len(names), names


def train_and_evaluate_group(
    specs: list[dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: list,
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    """Verilen model grubunu yalnızca eğitim kümesinde 5-katlı ÇD ile ayarlar ve değerlendirir."""
    results_list: list[dict[str, Any]] = []
    fitted_estimators: dict[str, Any] = {}
    feature_subsets: dict[str, dict[str, Any]] = {}

    for spec in specs:
        t0 = time.time()
        with tempfile.TemporaryDirectory() as cache_dir:
            est_cached = spec["builder"](cache_dir)
            if spec["param_grid"]:
                gs = GridSearchCV(
                    est_cached,
                    param_grid=spec["param_grid"],
                    cv=cv_splits,
                    scoring="neg_root_mean_squared_error",
                    n_jobs=-1,
                )
                gs.fit(X_train, y_train)
                best_p = gs.best_params_
            else:
                best_p = {}
        tuning_time = time.time() - t0

        # Temiz (önbelleksiz) en iyi modeli oluştur, ÇD ve tek-eğitim süresini ölç
        clean_est = spec["builder"](None)
        if best_p:
            clean_est.set_params(**best_p)

        cv_out = cross_validate(
            clean_est,
            X_train,
            y_train,
            cv=cv_splits,
            scoring=SCORING,
            return_train_score=True,
            n_jobs=-1,
        )

        t_fit0 = time.time()
        clean_est.fit(X_train, y_train)
        fit_time_s = time.time() - t_fit0

        n_feats, feat_names = get_selected_feature_info(clean_est)
        if spec["fs_label"] not in feature_subsets and n_feats > 0:
            feature_subsets[spec["fs_label"]] = {
                "n_features": n_feats,
                "sample_features": feat_names[:15],
            }

        cv_rmse = -cv_out["test_rmse"]
        tr_rmse = -cv_out["train_rmse"]
        cv_mae = -cv_out["test_mae"]
        cv_r2 = cv_out["test_r2"]
        tr_r2 = cv_out["train_r2"]
        cv_mape = -cv_out["test_mape"]

        row = {
            "key": spec["key"],
            "category": spec["category"],
            "model_name": spec["model_name"],
            "fs_label": spec["fs_label"],
            "n_features": n_feats,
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
        fitted_estimators[spec["key"]] = clean_est

        if verbose:
            print(
                f"[{row['category']:8s}] {row['model_name']:26s} | {row['fs_label']:22s} ({n_feats:2d}) | "
                f"RMSE={row['cv_rmse_mean']:8.1f}±{row['cv_rmse_std']:5.1f} (Tr:{row['train_rmse_mean']:7.1f}) | "
                f"MAE={row['cv_mae_mean']:6.1f} | R2={row['cv_r2_mean']:.4f} | MAPE={row['cv_mape_mean']:5.1f}% | {fit_time_s:.2f}s"
            )

    return results_list, fitted_estimators, feature_subsets


def evaluate_final_test(
    results_list: list[dict[str, Any]],
    fitted_estimators: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, Any], np.ndarray]:
    """ÇD RMSE'ye göre en iyi modeli seçip kilitli test kümesinde YALNIZCA BİR KEZ değerlendirir."""
    non_dummy = [r for r in results_list if r["category"] != "Kukla"]
    best_row = min(non_dummy, key=lambda r: r["cv_rmse_mean"])
    best_key = best_row["key"]

    y_pred_test = fitted_estimators[best_key].predict(X_test)
    y_pred_dummy = fitted_estimators["dummy_mean"].predict(X_test)

    tm = {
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
    tm["rmse_reduction_vs_dummy_pct"] = round(
        100.0 * (1.0 - tm["selected_rmse"] / tm["dummy_rmse"]), 2
    )
    tm["mae_reduction_vs_dummy_pct"] = round(
        100.0 * (1.0 - tm["selected_mae"] / tm["dummy_mae"]), 2
    )
    return tm, y_pred_test


def build_comparison_table(
    results_list: list[dict[str, Any]],
    test_metrics: dict[str, Any] | None = None,
    mark_best: bool = True,
) -> pd.DataFrame:
    """Ölçüt §6 ile uyumlu karşılaştırma tablosunu (en iyi değerler ★ işaretli) döndürür."""
    best_rmse = min(r["cv_rmse_mean"] for r in results_list)
    best_mae = min(r["cv_mae_mean"] for r in results_list)
    best_r2 = max(r["cv_r2_mean"] for r in results_list)
    best_mape = min(r["cv_mape_mean"] for r in results_list)
    best_key = test_metrics["selected_key"] if test_metrics else None

    rows = []
    for r in results_list:
        star_r = " ★" if (mark_best and r["cv_rmse_mean"] == best_rmse) else ""
        star_m = " ★" if (mark_best and r["cv_mae_mean"] == best_mae) else ""
        star_2 = " ★" if (mark_best and r["cv_r2_mean"] == best_r2) else ""
        star_p = " ★" if (mark_best and r["cv_mape_mean"] == best_mape) else ""

        if test_metrics and r["key"] == best_key:
            t_str = (
                f"RMSE:{test_metrics['selected_rmse']:,.1f} | "
                f"MAE:{test_metrics['selected_mae']:,.1f} | "
                f"R²:{test_metrics['selected_r2']:.4f} | "
                f"MAPE:{test_metrics['selected_mape']:.1f}%"
            )
        elif test_metrics and r["key"] == "dummy_mean":
            t_str = (
                f"RMSE:{test_metrics['dummy_rmse']:,.1f} | "
                f"MAE:{test_metrics['dummy_mae']:,.1f} | "
                f"R²:{test_metrics['dummy_r2']:.4f} | "
                f"MAPE:{test_metrics['dummy_mape']:.1f}%"
            )
        else:
            t_str = "—"

        rows.append({
            "Kategori": r["category"],
            "Model": r["model_name"],
            "Öznitelik Alt Kümesi (n)": f"{r['fs_label']} ({r['n_features']})",
            "ÇD RMSE (€)": f"{r['cv_rmse_mean']:,.1f} ± {r['cv_rmse_std']:,.1f}{star_r}",
            "Eğitim RMSE (€)": f"{r['train_rmse_mean']:,.1f}",
            "ÇD MAE (€)": f"{r['cv_mae_mean']:,.1f} ± {r['cv_mae_std']:,.1f}{star_m}",
            "ÇD R²": f"{r['cv_r2_mean']:.4f} ± {r['cv_r2_std']:.4f}{star_2}",
            "ÇD MAPE (%)": f"{r['cv_mape_mean']:.1f} ± {r['cv_mape_std']:.1f}{star_p}",
            "Nihai Test Skoru": t_str,
            "Eğitim Süresi (sn)": r["fit_time_s"],
        })
    return pd.DataFrame(rows)


def compute_error_analysis(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred_test: np.ndarray,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Maaş dilimi, yaş, uyruk ve kaleci/saha alt gruplarında test hata & adalet analizi."""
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

    age_bins = [15, 21, 25, 29, 33, 60]
    age_labels = ["16-21", "22-25", "26-29", "30-33", "34+"]
    test_df["age_group"] = pd.cut(test_df["age"], bins=age_bins, labels=age_labels)
    age_stats = {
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
    test_df["nat_group"] = test_df["nationality_name"].apply(
        lambda x: x if x in top5_nats else "Diğer (158 Ülke)"
    )
    nat_stats = {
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
    role_stats = {
        str(lbl): {
            "n": int(len(grp)),
            "mean_wage": round(float(grp["y_true"].mean()), 1),
            "mae": round(float(grp["abs_err"].mean()), 1),
            "rmse": round(float(np.sqrt(np.mean(grp["residual"] ** 2))), 1),
            "mape": round(float(grp["ape"].mean()), 1),
        }
        for lbl, grp in test_df.groupby("role")
    }

    return {
        "wage_tiers": tier_stats,
        "age_groups": age_stats,
        "nationality_groups": nat_stats,
        "roles": role_stats,
    }


def compute_permutation_importance(
    best_est,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 10,
) -> pd.DataFrame:
    """Seçilen model için test kümesinde permütasyon öznitelik önemini hesaplar."""
    perm = permutation_importance(
        best_est,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return (
        pd.DataFrame({
            "feature": X_test.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
