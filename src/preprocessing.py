"""Ortak veri yükleme, katmanlı bölme ve sızıntısız Pipeline bileşenleri.

Bu modül hem Jupyter notebook'lar hem de deney betiği tarafından ortak kullanılır;
böylece veri bölmesi, öznitelik mühendisliği ve ön işleme tüm modellerde birebir aynıdır.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_regression
from sklearn.linear_model import LassoCV
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET_COL = "wage_eur"
N_STRATA = 5
N_FOLDS = 5

GK_COLS = [
    "goalkeeping_diving",
    "goalkeeping_handling",
    "goalkeeping_kicking",
    "goalkeeping_positioning",
    "goalkeeping_reflexes",
]
ATT_COLS = [
    "attacking_crossing",
    "attacking_finishing",
    "attacking_heading_accuracy",
    "attacking_short_passing",
    "attacking_volleys",
]
SKILL_COLS = [
    "skill_dribbling",
    "skill_curve",
    "skill_fk_accuracy",
    "skill_long_passing",
    "skill_ball_control",
]
MOV_COLS = [
    "movement_acceleration",
    "movement_sprint_speed",
    "movement_agility",
    "movement_reactions",
    "movement_balance",
]
DEF_COLS = [
    "defending_standing_tackle",
    "defending_sliding_tackle",
]

RAW_NUM_COLS = [
    "age",
    "height_cm",
    "weight_kg",
    "overall",
    "potential",
    *ATT_COLS,
    *SKILL_COLS,
    *MOV_COLS,
    *DEF_COLS,
    *GK_COLS,
]
RAW_CAT_COLS = ["nationality_name"]

ENG_ADDED_COLS = [
    "potential_gap",
    "bmi",
    "gk_mean",
    "attacking_mean",
    "skill_mean",
    "movement_mean",
    "defending_mean",
    "is_gk_profile",
    "overall_sq",
]
ENG_NUM_COLS = RAW_NUM_COLS + ENG_ADDED_COLS


class FifaFeatureEngineer(BaseEstimator, TransformerMixin):
    """Alan bilgisine dayalı, hedeften bağımsız (stateless) öznitelik türetici."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        if not self.enabled:
            return X_out
        X_out["potential_gap"] = X_out["potential"] - X_out["overall"]
        X_out["bmi"] = X_out["weight_kg"] / ((X_out["height_cm"] / 100.0) ** 2)
        X_out["gk_mean"] = X_out[GK_COLS].mean(axis=1)
        X_out["attacking_mean"] = X_out[ATT_COLS].mean(axis=1)
        X_out["skill_mean"] = X_out[SKILL_COLS].mean(axis=1)
        X_out["movement_mean"] = X_out[MOV_COLS].mean(axis=1)
        X_out["defending_mean"] = X_out[DEF_COLS].mean(axis=1)
        X_out["is_gk_profile"] = (X_out["gk_mean"] > 45.0).astype(float)
        X_out["overall_sq"] = X_out["overall"] ** 2
        return X_out


def load_data(data_path: Path | str = Path("data/fifa_openml_45012.csv")) -> pd.DataFrame:
    return pd.read_csv(data_path)


def create_or_load_splits(
    df: pd.DataFrame,
    splits_dir: Path | str = Path("data/splits"),
    test_size: float = 0.20,
    n_folds: int = N_FOLDS,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, list[Tuple[np.ndarray, np.ndarray]]]:
    """Katmanlı (maaş dilimine göre) eğitim/test bölmesi ve 5-katlı ÇD indekslerini üretir veya yükler.

    İndeksler depoda saklanır (data/splits/) böylece tüm modeller ve not defterleri
    birebir aynı eğitim/test ayrımı ve aynı ÇD katmanlarını kullanır.
    """
    splits_path = Path(splits_dir)
    splits_path.mkdir(parents=True, exist_ok=True)
    json_file = splits_path / "split_indices.json"

    if json_file.exists():
        with open(json_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        train_idx = np.array(payload["train_idx"], dtype=int)
        test_idx = np.array(payload["test_idx"], dtype=int)
        cv_splits = [
            (np.array(fold["train"], dtype=int), np.array(fold["val"], dtype=int))
            for fold in payload["cv_folds"]
        ]
        return train_idx, test_idx, cv_splits

    y = df[TARGET_COL]
    y_strata = pd.qcut(y, q=N_STRATA, labels=False, duplicates="drop")
    all_idx = np.arange(len(df))

    train_idx, test_idx = train_test_split(
        all_idx,
        test_size=test_size,
        random_state=random_state,
        stratify=y_strata,
    )

    # Eğitim kümesi içinde hedef dilimlerine göre katmanlı 5-katlı ÇD
    y_train_strata = pd.qcut(y.iloc[train_idx], q=N_STRATA, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    cv_splits = [(tr_rel, val_rel) for tr_rel, val_rel in skf.split(np.zeros(len(train_idx)), y_train_strata)]

    payload = {
        "random_state": random_state,
        "test_size": test_size,
        "n_strata": N_STRATA,
        "n_folds": n_folds,
        "train_idx": train_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "cv_folds": [{"train": tr.tolist(), "val": va.tolist()} for tr, va in cv_splits],
    }
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    pd.DataFrame({"row_index": train_idx}).to_csv(splits_path / "train_indices.csv", index=False)
    pd.DataFrame({"row_index": test_idx}).to_csv(splits_path / "test_indices.csv", index=False)
    return train_idx, test_idx, cv_splits


def build_preprocessor(scale_numeric: bool = True, use_fe: bool = True, min_frequency: int = 50) -> Pipeline:
    """Sızıntısız ön işleme Pipeline'ı (yalnızca eğitim katmanlarında öğrenilir)."""
    num_cols = ENG_NUM_COLS if use_fe else RAW_NUM_COLS
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    ct = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            (
                "cat",
                OneHotEncoder(
                    min_frequency=min_frequency,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                RAW_CAT_COLS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline([("fe", FifaFeatureEngineer(enabled=use_fe)), ("ct", ct)])


def build_feature_selector(method: str, k_filter: int = 25, pca_var: float = 0.95):
    """Pipeline içinde kullanılacak öznitelik seçimi / boyut indirgeme adımı."""
    if method == "all":
        return "passthrough"
    if method == "filter_f":
        return SelectKBest(score_func=f_regression, k=k_filter)
    if method == "embedded_lasso":
        # L1 (LassoCV) gömülü seçim: hem ham hem log ölçekli hedefe otomatik uyum sağlar
        return SelectFromModel(
            LassoCV(cv=3, max_iter=3000, random_state=RANDOM_STATE),
            max_features=30,
        )
    if method == "pca":
        return PCA(n_components=pca_var, random_state=RANDOM_STATE)
    raise ValueError(f"Bilinmeyen öznitelik seçimi yöntemi: {method}")
