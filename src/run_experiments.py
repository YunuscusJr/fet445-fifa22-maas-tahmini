"""FET445 Final Projesi — Komut Satırından Uçtan Uca Deney Çalıştırıcısı.

Ortak `src.preprocessing`, `src.modeling` ve `src.visualization` kütüphanelerini çağırarak
tüm 16 deneyi çalıştırır, `results/` ve `figures/` çıktılarını üretir.

Kullanım (depo kök dizininden):
    python src/run_experiments.py
"""

from __future__ import annotations

import json
import platform
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.feature_selection import mutual_info_regression

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modeling import (
    build_comparison_table,
    compute_error_analysis,
    compute_permutation_importance,
    evaluate_final_test,
    get_experiment_specs,
    train_and_evaluate_group,
)
from src.preprocessing import (
    GK_COLS,
    RANDOM_STATE,
    RAW_NUM_COLS,
    TARGET_COL,
    create_or_load_splits,
    load_data,
)
from src.visualization import (
    plot_correlations_and_age,
    plot_error_analysis,
    plot_feature_importance,
    plot_model_comparison,
    plot_multicollinearity,
    plot_target_and_nonlinearity,
)

warnings.filterwarnings("ignore")

DATA_PATH = REPO_ROOT / "data" / "fifa_openml_45012.csv"
SPLITS_DIR = REPO_ROOT / "data" / "splits"
FIGURES_DIR = REPO_ROOT / "figures"
RESULTS_DIR = REPO_ROOT / "results"


def run_all():
    t_global = time.time()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(DATA_PATH)
    train_idx, test_idx, cv_splits = create_or_load_splits(df, splits_dir=SPLITS_DIR)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train, y_train = X.iloc[train_idx].reset_index(drop=True), y.iloc[train_idx].reset_index(drop=True)
    X_test, y_test = X.iloc[test_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)

    # 1. EDA istatistikleri (yalnızca eğitim kümesi)
    y_all = df[TARGET_COL]
    q1, med, q3 = np.percentile(y_all, [25, 50, 75])
    upper_fence = q3 + 1.5 * (q3 - q1)
    n_outliers_iqr = int((y_all > upper_fence).sum())

    pearson_corr = X_train[RAW_NUM_COLS].corrwith(y_train).sort_values(ascending=False)
    spearman_corr = X_train[RAW_NUM_COLS].corrwith(y_train, method="spearman").sort_values(ascending=False)
    mi_series = pd.Series(
        mutual_info_regression(X_train[RAW_NUM_COLS], y_train, random_state=RANDOM_STATE),
        index=RAW_NUM_COLS,
    ).sort_values(ascending=False)

    corr_mat = X_train[RAW_NUM_COLS].corr().abs()
    upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
    high_corr_pairs = sorted(
        [{"f1": rn, "f2": col, "r": round(float(val), 4)} for col in upper.columns for rn, val in upper[col].dropna().items() if val >= 0.85],
        key=lambda d: -d["r"],
    )

    is_gk_all = df[GK_COLS].mean(axis=1) > 45.0
    age_groups_train = pd.cut(X_train["age"], bins=[15, 21, 25, 29, 33, 60], labels=["16-21", "22-25", "26-29", "30-33", "34+"])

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

    # 2. Kukla -> Temel -> Topluluk eğitimi
    results_list, fitted_estimators, feature_subsets = train_and_evaluate_group(
        get_experiment_specs("all"), X_train, y_train, cv_splits, verbose=True
    )
    eda_stats["ols_raw_neg_pred_pct"] = round(
        float(100.0 * (fitted_estimators["ols_raw"].predict(X_train) < 0).mean()), 2
    )

    # 3. Tek seferlik nihai test değerlendirmesi
    test_metrics, y_pred_test = evaluate_final_test(results_list, fitted_estimators, X_test, y_test)
    comp_df = build_comparison_table(results_list, test_metrics, mark_best=False)
    comp_df.to_csv(RESULTS_DIR / "model_comparison_table.csv", index=False)

    # 4. Hata/adalet analizi ve permütasyon önemi
    ea = compute_error_analysis(X_train, X_test, y_test, y_pred_test)
    perm_df = compute_permutation_importance(fitted_estimators[test_metrics["selected_key"]], X_test, y_test)

    lr_est = fitted_estimators["log_ridge_all"]
    lr_names = lr_est.regressor_.named_steps["prep"].named_steps["ct"].get_feature_names_out()
    lr_coefs = lr_est.regressor_.named_steps["model"].coef_
    top_lr_coefs = (
        pd.DataFrame({"feature": lr_names, "coef": lr_coefs, "abs_coef": np.abs(lr_coefs)})
        .sort_values("abs_coef", ascending=False)
        .head(10)
        .to_dict(orient="records")
    )

    # 5. 300 DPI grafikler
    plot_target_and_nonlinearity(X_train, y_train, save_path=FIGURES_DIR / "fig1_eda_target.png", show=False)
    plot_correlations_and_age(X_train, y_train, save_path=FIGURES_DIR / "fig2_eda_corr_age.png", show=False)
    plot_multicollinearity(X_train, y_train, save_path=FIGURES_DIR / "fig3_eda_multicollinearity.png", show=False)
    plot_model_comparison(results_list, test_metrics["selected_key"], save_path=FIGURES_DIR / "fig4_model_comparison.png", show=False)
    plot_error_analysis(y_test, y_pred_test, ea["wage_tiers"], save_path=FIGURES_DIR / "fig5_error_analysis.png", show=False)
    plot_feature_importance(perm_df, test_metrics["selected_model"], save_path=FIGURES_DIR / "fig6_feature_importance.png", show=False)

    # 6. Şema özeti ve JSON kaydı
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
        "feature_subsets": feature_subsets,
        "experiments": results_list,
        "test_metrics": test_metrics,
        "error_analysis": ea,
        "permutation_importance_top12": perm_df.head(12).to_dict(orient="records"),
        "log_ridge_top10_coefs": top_lr_coefs,
    }
    with open(RESULTS_DIR / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nTamamlandı ({total_runtime} sn). Kazanan: {test_metrics['selected_model']} | Test RMSE={test_metrics['selected_rmse']:.1f} € | R²={test_metrics['selected_r2']:.4f}")


if __name__ == "__main__":
    run_all()
