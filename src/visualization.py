"""Yüksek çözünürlüklü Türkçe EDA, model karşılaştırma ve hata analizi grafik kütüphanesi.

Hem Jupyter not defterlerinde satır içi görüntüleme hem de `figures/` altına 300 DPI
PNG kaydı için ortak kullanılır.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing import ATT_COLS, DEF_COLS, GK_COLS, MOV_COLS, RANDOM_STATE, RAW_NUM_COLS, SKILL_COLS

C_BLUE = "#1f4e79"
C_TEAL = "#2b8cbe"
C_ORANGE = "#d95f02"
C_GRAY = "#7f7f7f"
C_GREEN = "#2ca02c"


def _finalize(fig, save_path: Path | str | None, show: bool):
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_target_and_nonlinearity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    save_path: Path | str | None = None,
    show: bool = True,
):
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160 if show else 300)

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

    _finalize(fig, save_path, show)


def plot_correlations_and_age(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    save_path: Path | str | None = None,
    show: bool = True,
):
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    pearson_corr = X_train[RAW_NUM_COLS].corrwith(y_train)
    spearman_corr = X_train[RAW_NUM_COLS].corrwith(y_train, method="spearman")
    top12_feats = spearman_corr.abs().sort_values(ascending=False).head(12).index.tolist()[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=160 if show else 300)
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

    age_groups = pd.cut(X_train["age"], bins=[15, 21, 25, 29, 33, 60], labels=["16-21", "22-25", "26-29", "30-33", "34+"])
    age_df = pd.DataFrame({"Yaş Grubu (Yıl)": age_groups, "Maaş (€)": y_train})
    sns.boxplot(data=age_df, x="Yaş Grubu (Yıl)", y="Maaş (€)", ax=axes[1], color=C_TEAL, fliersize=2, width=0.55)
    axes[1].set_yscale("log")
    axes[1].set_title("(b) Yaş Gruplarına Göre Maaş Dağılımı (Log Ölçek)", fontweight="bold")
    axes[1].set_xlabel("Yaş Grubu (Yıl)")
    axes[1].set_ylabel("Haftalık Maaş (€, Log Ölçek)")

    _finalize(fig, save_path, show)


def plot_multicollinearity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    save_path: Path | str | None = None,
    show: bool = True,
):
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.10)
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
    fig, ax = plt.subplots(figsize=(7.6, 5.4), dpi=160 if show else 300)
    sns.heatmap(
        mc_df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.4, cbar_kws={"label": "Pearson r"}, ax=ax, annot_kws={"size": 8.5},
    )
    ax.set_title("Öznitelik Grupları Arası Çoklu Doğrusallık ve Hedef Korelasyonu (Eğitim Kümesi)", fontweight="bold", pad=10)
    _finalize(fig, save_path, show)


def plot_model_comparison(
    results_list: list[dict],
    best_key: str,
    save_path: Path | str | None = None,
    show: bool = True,
):
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.10)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=160 if show else 300)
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

    _finalize(fig, save_path, show)


def plot_error_analysis(
    y_test: pd.Series,
    y_pred_test: np.ndarray,
    tier_stats: dict,
    save_path: Path | str | None = None,
    show: bool = True,
):
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), dpi=160 if show else 300)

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

    _finalize(fig, save_path, show)


def plot_feature_importance(
    perm_df: pd.DataFrame,
    model_label: str,
    save_path: Path | str | None = None,
    show: bool = True,
):
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    fig, ax = plt.subplots(figsize=(8.8, 4.3), dpi=160 if show else 300)
    top12_p = perm_df.head(12).iloc[::-1]
    ax.barh(
        top12_p["feature"],
        top12_p["importance_mean"] / 1000.0,
        xerr=top12_p["importance_std"] / 1000.0,
        color=C_BLUE,
        alpha=0.92,
        capsize=3,
    )
    ax.set_xlabel("Permütasyon Önemi: Test RMSE Artışı (Bin €)")
    ax.set_title(f"{model_label} — En Önemli 12 Öznitelik", fontweight="bold")
    for i_p, (val, std) in enumerate(zip(top12_p["importance_mean"] / 1000.0, top12_p["importance_std"] / 1000.0)):
        ax.text(val + std + 0.15, i_p, f"+{val:.2f}K €", va="center", fontsize=8.4)
    ax.set_xlim(0, (top12_p["importance_mean"].max() / 1000.0) * 1.24)
    _finalize(fig, save_path, show)
