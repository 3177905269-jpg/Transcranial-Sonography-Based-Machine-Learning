from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

warnings.filterwarnings("ignore")


# =========================================================
# 0. 全局配置
# =========================================================
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 3
POSITIVE_LABEL = "PD"
REFIT_METRIC = "roc_auc"  # 可切换为 "balanced_accuracy" 或 "f1"
N_JOBS = -1
USE_ITERATIVE_IMPUTER_FOR_CLINICAL = False
SAVE_PLOTS = True

# 性能增强但不放松严谨性的开关
ENABLE_THRESHOLD_TUNING = True
THRESHOLD_METRIC = "balanced_accuracy"  # 可改为 "f1" / "youden"
THRESHOLD_GRID = np.round(np.linspace(0.20, 0.80, 61), 3)

# 说明：
# 1) 外层CV只做最终泛化评估。
# 2) 内层CV只做调参；阈值优化也仅用外层训练折内部的信息完成。
# 3) 插补、标准化、特征选择、超参数优化、阈值优化都不看外层测试折，避免 data leakage。


# =========================================================
# 1. 输入文件配置
# =========================================================
@dataclass
class ModelGroupConfig:
    name: str
    feature_file: str
    class_file: str
    clinical_file: Optional[str] = None
    feature_orientation: str = "rows_are_features"
    k_grid: Tuple[int, ...] = (5, 10)
    active: bool = True


MODEL_GROUPS: Dict[str, ModelGroupConfig] = {
    "dl": ModelGroupConfig(
        name="ResNet50_features_Clinical_Lab",
        feature_file="DL特征图片归一化.csv",
        class_file="分类.csv",
        clinical_file="临床特征.csv",
        feature_orientation="rows_are_features",
        k_grid=(10, 20, 50, 100, 200),
        active=True,
    ),
    "radiomics": ModelGroupConfig(
        name="Handcrafted_Radiomics_features_Clinical_Lab",
        feature_file="归一化特征.csv",
        class_file="分类.csv",
        clinical_file="临床特征.csv",
        feature_orientation="rows_are_features",
        k_grid=(10, 20, 30, 50, 100),
        active=True,
    ),
    "conventional": ModelGroupConfig(
        name="Conventional_TCS_measures_Clinical_Lab",
        feature_file="临床特征2.csv",
        class_file="分类.csv",
        clinical_file=None,
        feature_orientation="rows_are_samples",
        k_grid=(3, 5, 8, 10, 15, 20),
        active=True,
    ),
}


# =========================================================
# 2. 工具函数
# =========================================================
def load_csv_pandas(file_name: str) -> pd.DataFrame:
    try:
        return pd.read_csv(file_name, index_col=0, header=0)
    except UnicodeDecodeError:
        for encoding in ["gbk", "gb18030", "big5", "utf-8", "latin1"]:
            try:
                return pd.read_csv(file_name, index_col=0, header=0, encoding=encoding)
            except Exception:
                continue
    return pd.read_csv(file_name, index_col=0, header=0, encoding="utf-8", errors="ignore")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# =========================================================
# 3. 自定义 feature selector 组件
# =========================================================
def binary_ttest_score(X: np.ndarray, y: np.ndarray):
    y = np.asarray(y)
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("binary_ttest_score only supports binary classification.")

    g1 = X[y == classes[0]]
    g2 = X[y == classes[1]]
    t_vals = np.zeros(X.shape[1], dtype=float)
    p_vals = np.ones(X.shape[1], dtype=float)

    for j in range(X.shape[1]):
        t_stat, p_val = ttest_ind(g1[:, j], g2[:, j], equal_var=False, nan_policy="omit")
        t_vals[j] = 0.0 if np.isnan(t_stat) else abs(t_stat)
        p_vals[j] = 1.0 if np.isnan(p_val) else p_val
    return t_vals, p_vals


class IdentityTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


# =========================================================
# 4. 数据读取与对齐
# =========================================================
def load_model_group_data(cfg: ModelGroupConfig) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    class_df = load_csv_pandas(cfg.class_file)
    if "Class" not in class_df.columns:
        raise ValueError(f"'{cfg.class_file}' must contain a column named 'Class'.")
    y = class_df["Class"].copy()

    feature_df = load_csv_pandas(cfg.feature_file)
    if cfg.feature_orientation == "rows_are_features":
        feature_df = feature_df.T
    elif cfg.feature_orientation != "rows_are_samples":
        raise ValueError("feature_orientation must be 'rows_are_features' or 'rows_are_samples'.")

    feature_df.index = feature_df.index.astype(str)
    y.index = y.index.astype(str)
    primary_feature_cols = feature_df.columns.tolist()
    clinical_cols: List[str] = []

    if cfg.clinical_file is not None:
        clinical_df = load_csv_pandas(cfg.clinical_file)
        clinical_df.index = clinical_df.index.astype(str)
        clinical_cols = clinical_df.columns.tolist()

        common_ids = feature_df.index.intersection(clinical_df.index).intersection(y.index)
        feature_df = feature_df.loc[common_ids].copy()
        clinical_df = clinical_df.loc[common_ids].copy()
        y = y.loc[common_ids].copy()
        X_all = pd.concat([feature_df, clinical_df], axis=1)
    else:
        common_ids = feature_df.index.intersection(y.index)
        feature_df = feature_df.loc[common_ids].copy()
        y = y.loc[common_ids].copy()
        X_all = feature_df.copy()

    keep_mask = y.notna()
    X_all = X_all.loc[keep_mask].copy()
    y = y.loc[keep_mask].copy()

    for col in X_all.columns:
        X_all[col] = pd.to_numeric(X_all[col], errors="coerce")

    return X_all, y, primary_feature_cols, clinical_cols


# =========================================================
# 5. 预处理、selector、classifier 构建
# =========================================================
def build_preprocessor(primary_cols: List[str], clinical_cols: List[str]) -> ColumnTransformer:
    transformers = [
        (
            "primary",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ]),
            primary_cols,
        )
    ]

    if clinical_cols:
        if USE_ITERATIVE_IMPUTER_FOR_CLINICAL:
            clinical_imputer = IterativeImputer(
                estimator=ExtraTreesRegressor(
                    n_estimators=100,
                    max_depth=None,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
                max_iter=15,
                initial_strategy="median",
                random_state=RANDOM_STATE,
            )
        else:
            clinical_imputer = SimpleImputer(strategy="median")

        transformers.append(
            (
                "clinical",
                Pipeline([
                    ("imputer", clinical_imputer),
                ]),
                clinical_cols,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0,
        verbose_feature_names_out=False,
    )


def build_selector(selector_name: str, k_default: int = 10):
    selector_name = selector_name.lower()
    if selector_name == "ttest":
        return SelectKBest(score_func=binary_ttest_score, k=k_default)
    if selector_name == "rfe":
        return RFE(
            estimator=LinearSVC(
                C=1.0,
                class_weight="balanced",
                dual="auto",
                max_iter=8000,
                random_state=RANDOM_STATE,
            ),
            n_features_to_select=k_default,
            step=0.1,
        )
    if selector_name == "lasso":
        return SelectFromModel(
            estimator=LogisticRegression(
                penalty="l1",
                solver="liblinear",
                class_weight="balanced",
                max_iter=8000,
                random_state=RANDOM_STATE,
            ),
            threshold=-np.inf,
            max_features=k_default,
        )
    raise ValueError(f"Unknown selector: {selector_name}")


def build_classifier(clf_name: str):
    clf_name = clf_name.lower()
    if clf_name == "svm":
        return SVC(
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    if clf_name == "rf":
        return RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if clf_name == "nb":
        return GaussianNB()
    if clf_name == "enet":
        return LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            class_weight="balanced",
            max_iter=8000,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown classifier: {clf_name}")


def make_pipeline_and_param_grid(
    primary_cols: List[str],
    clinical_cols: List[str],
    selector_name: str,
    clf_name: str,
    k_grid: Tuple[int, ...],
) -> Tuple[Pipeline, List[Dict]]:
    preprocessor = build_preprocessor(primary_cols, clinical_cols)
    selector = build_selector(selector_name, k_default=min(k_grid))
    classifier = build_classifier(clf_name)

    pipe = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("scaler", StandardScaler()),
            ("selector", selector),
            ("clf", classifier),
        ]
    )

    k_grid_valid = sorted(set(int(k) for k in k_grid if k >= 1))
    if not k_grid_valid:
        k_grid_valid = [1]

    selector_name_l = selector_name.lower()
    clf_name_l = clf_name.lower()

    if selector_name_l == "ttest":
        selector_grid = {"selector__k": k_grid_valid}
    elif selector_name_l == "rfe":
        selector_grid = {"selector__n_features_to_select": k_grid_valid}
    elif selector_name_l == "lasso":
        selector_grid = {
            "selector__max_features": k_grid_valid,
            "selector__estimator__C": [0.01, 0.1, 1.0, 10.0],
        }
    else:
        raise ValueError(selector_name)

    if clf_name_l == "svm":
        param_grid = [
            {
                **selector_grid,
                "clf__kernel": ["linear"],
                "clf__C": [0.01, 0.1, 1, 10, 50],
            },
            {
                **selector_grid,
                "clf__kernel": ["rbf"],
                "clf__C": [0.1, 1, 10, 50],
                "clf__gamma": [0.001, 0.01, 0.1, 1, "scale"],
            },
        ]
    elif clf_name_l == "rf":
        param_grid = [{
            **selector_grid,
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [None, 5, 10, 20],
            "clf__max_features": ["sqrt", 0.3, 0.5, None],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
        }]
    elif clf_name_l == "nb":
        param_grid = [{
            **selector_grid,
            "clf__var_smoothing": [1e-10, 1e-9, 1e-8, 1e-7],
        }]
    elif clf_name_l == "enet":
        param_grid = [{
            **selector_grid,
            "clf__C": [0.01, 0.1, 1, 10],
            "clf__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        }]
    else:
        raise ValueError(clf_name)

    return pipe, param_grid


# =========================================================
# 6. 评价与阈值优化函数
# =========================================================
def encode_binary_y(y: pd.Series, positive_label: str = POSITIVE_LABEL) -> np.ndarray:
    values = y.astype(str).values
    uniques = sorted(pd.unique(values))
    if len(uniques) != 2:
        raise ValueError(f"Only binary classification is supported. Found classes: {uniques}")
    if positive_label not in uniques:
        raise ValueError(f"positive_label='{positive_label}' not found in classes: {uniques}")
    return np.array([1 if v == positive_label else 0 for v in values], dtype=int)


def get_proba_for_positive_class(estimator: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba[:, 1]
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
        scores = np.asarray(scores, dtype=float)
        return 1 / (1 + np.exp(-scores))
    raise ValueError("Estimator has neither predict_proba nor decision_function.")


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_score),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 2000, seed: int = RANDOM_STATE) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        aucs.append(roc_auc_score(y_b, y_score[idx]))
    if not aucs:
        return np.nan, np.nan
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def evaluate_threshold_metric(y_true: np.ndarray, y_score: np.ndarray, threshold: float, metric: str) -> float:
    y_pred = (y_score >= threshold).astype(int)
    if metric == "balanced_accuracy":
        return balanced_accuracy_score(y_true, y_pred)
    if metric == "f1":
        return f1_score(y_true, y_pred, zero_division=0)
    if metric == "youden":
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        return sens + spec - 1.0
    raise ValueError(f"Unknown threshold metric: {metric}")


def get_inner_oof_scores(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    inner_cv: StratifiedKFold,
) -> np.ndarray:
    scores = np.zeros(len(y_train), dtype=float)
    for inner_tr_idx, inner_val_idx in inner_cv.split(X_train, y_train):
        est = clone(estimator)
        est.fit(X_train.iloc[inner_tr_idx], y_train[inner_tr_idx])
        scores[inner_val_idx] = get_proba_for_positive_class(est, X_train.iloc[inner_val_idx])
    return scores


def tune_threshold_from_inner_cv(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    inner_cv: StratifiedKFold,
    threshold_grid: Sequence[float] = THRESHOLD_GRID,
    metric: str = THRESHOLD_METRIC,
) -> Tuple[float, pd.DataFrame]:
    inner_oof_scores = get_inner_oof_scores(estimator, X_train, y_train, inner_cv)

    rows = []
    best_threshold = 0.50
    best_value = -np.inf
    for thr in threshold_grid:
        value = evaluate_threshold_metric(y_train, inner_oof_scores, float(thr), metric)
        rows.append({"threshold": float(thr), "metric": metric, "score": float(value)})
        if value > best_value:
            best_value = value
            best_threshold = float(thr)

    return best_threshold, pd.DataFrame(rows)


# =========================================================
# 7. 提取被选中的特征名
# =========================================================
def get_selected_feature_names(fitted_estimator: Pipeline, original_feature_names: List[str]) -> List[str]:
    preprocess = fitted_estimator.named_steps["preprocess"]
    selector = fitted_estimator.named_steps["selector"]

    try:
        transformed_names = list(preprocess.get_feature_names_out(original_feature_names))
    except Exception:
        transformed_names = original_feature_names

    if hasattr(selector, "get_support"):
        mask = selector.get_support()
        if len(mask) == len(transformed_names):
            return [name for name, keep in zip(transformed_names, mask) if keep]
    return []


# =========================================================
# 8. nested CV 主过程
# =========================================================
def run_nested_cv_for_one_combo(
    X: pd.DataFrame,
    y_raw: pd.Series,
    primary_cols: List[str],
    clinical_cols: List[str],
    selector_name: str,
    clf_name: str,
    k_grid: Tuple[int, ...],
    output_dir: Path,
    combo_prefix: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = encode_binary_y(y_raw, positive_label=POSITIVE_LABEL)

    outer_cv = StratifiedKFold(
        n_splits=OUTER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    inner_cv = StratifiedKFold(
        n_splits=INNER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_pred = np.zeros(len(y), dtype=int)
    oof_score = np.zeros(len(y), dtype=float)

    fold_metrics_rows = []
    fold_params_rows = []
    threshold_rows = []
    selected_feature_rows = []

    for fold_id, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]

        pipe, param_grid = make_pipeline_and_param_grid(
            primary_cols=primary_cols,
            clinical_cols=clinical_cols,
            selector_name=selector_name,
            clf_name=clf_name,
            k_grid=k_grid,
        )

        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring={
                "roc_auc": "roc_auc",
                "accuracy": "accuracy",
                "balanced_accuracy": "balanced_accuracy",
                "f1": "f1",
            },
            refit=REFIT_METRIC,
            cv=inner_cv,
            n_jobs=N_JOBS,
            verbose=0,
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_

        if ENABLE_THRESHOLD_TUNING:
            best_threshold, threshold_curve_df = tune_threshold_from_inner_cv(
                estimator=best_model,
                X_train=X_train,
                y_train=y_train,
                inner_cv=inner_cv,
                threshold_grid=THRESHOLD_GRID,
                metric=THRESHOLD_METRIC,
            )
            threshold_rows.append(
                {
                    "fold": fold_id,
                    "selector": selector_name,
                    "classifier": clf_name,
                    "threshold_metric": THRESHOLD_METRIC,
                    "best_threshold": best_threshold,
                }
            )
            threshold_curve_df.insert(0, "fold", fold_id)
            threshold_curve_df.insert(1, "selector", selector_name)
            threshold_curve_df.insert(2, "classifier", clf_name)
            threshold_curve_df.to_csv(output_dir / f"{combo_prefix}_fold{fold_id}_threshold_curve.csv", index=False)
        else:
            best_threshold = 0.50
            threshold_rows.append(
                {
                    "fold": fold_id,
                    "selector": selector_name,
                    "classifier": clf_name,
                    "threshold_metric": "fixed_0.5",
                    "best_threshold": best_threshold,
                }
            )

        best_model.fit(X_train, y_train)
        y_score = get_proba_for_positive_class(best_model, X_test)
        y_pred = (y_score >= best_threshold).astype(int)

        oof_pred[test_idx] = y_pred
        oof_score[test_idx] = y_score

        metrics = compute_binary_metrics(y_test, y_pred, y_score)
        metrics["fold"] = fold_id
        metrics["selector"] = selector_name
        metrics["classifier"] = clf_name
        metrics["decision_threshold"] = best_threshold
        fold_metrics_rows.append(metrics)

        params_row = {
            "fold": fold_id,
            "selector": selector_name,
            "classifier": clf_name,
            "best_score_inner_cv": search.best_score_,
            "decision_threshold": best_threshold,
        }
        params_row.update(search.best_params_)
        fold_params_rows.append(params_row)

        selected_names = get_selected_feature_names(best_model, list(X.columns))
        for feat in selected_names:
            selected_feature_rows.append(
                {
                    "fold": fold_id,
                    "selector": selector_name,
                    "classifier": clf_name,
                    "feature": feat,
                }
            )

    fold_metrics_df = pd.DataFrame(fold_metrics_rows)
    fold_params_df = pd.DataFrame(fold_params_rows)
    threshold_df = pd.DataFrame(threshold_rows)
    selected_features_df = pd.DataFrame(selected_feature_rows)

    overall = compute_binary_metrics(y, oof_pred, oof_score)
    auc_low, auc_high = bootstrap_auc_ci(y, oof_score)
    overall_row = {
        "selector": selector_name,
        "classifier": clf_name,
        "threshold_metric": THRESHOLD_METRIC if ENABLE_THRESHOLD_TUNING else "fixed_0.5",
        "mean_decision_threshold": threshold_df["best_threshold"].mean(),
        "sd_decision_threshold": threshold_df["best_threshold"].std(ddof=1),
        "oof_accuracy": overall["accuracy"],
        "oof_balanced_accuracy": overall["balanced_accuracy"],
        "oof_auc": overall["auc"],
        "oof_auc_ci_low": auc_low,
        "oof_auc_ci_high": auc_high,
        "oof_sensitivity": overall["sensitivity"],
        "oof_specificity": overall["specificity"],
        "oof_precision": overall["precision"],
        "oof_recall": overall["recall"],
        "oof_f1": overall["f1"],
        "oof_tn": overall["tn"],
        "oof_fp": overall["fp"],
        "oof_fn": overall["fn"],
        "oof_tp": overall["tp"],
        "mean_fold_accuracy": fold_metrics_df["accuracy"].mean(),
        "sd_fold_accuracy": fold_metrics_df["accuracy"].std(ddof=1),
        "mean_fold_balanced_accuracy": fold_metrics_df["balanced_accuracy"].mean(),
        "sd_fold_balanced_accuracy": fold_metrics_df["balanced_accuracy"].std(ddof=1),
        "mean_fold_auc": fold_metrics_df["auc"].mean(),
        "sd_fold_auc": fold_metrics_df["auc"].std(ddof=1),
        "mean_fold_sensitivity": fold_metrics_df["sensitivity"].mean(),
        "sd_fold_sensitivity": fold_metrics_df["sensitivity"].std(ddof=1),
        "mean_fold_specificity": fold_metrics_df["specificity"].mean(),
        "sd_fold_specificity": fold_metrics_df["specificity"].std(ddof=1),
        "mean_fold_precision": fold_metrics_df["precision"].mean(),
        "sd_fold_precision": fold_metrics_df["precision"].std(ddof=1),
        "mean_fold_recall": fold_metrics_df["recall"].mean(),
        "sd_fold_recall": fold_metrics_df["recall"].std(ddof=1),
        "mean_fold_f1": fold_metrics_df["f1"].mean(),
        "sd_fold_f1": fold_metrics_df["f1"].std(ddof=1),
    }
    summary_df = pd.DataFrame([overall_row])

    oof_df = pd.DataFrame(
        {
            "sample_id": X.index.astype(str),
            "y_true_raw": y_raw.astype(str).values,
            "y_true_binary": y,
            "y_pred_binary": oof_pred,
            "y_score": oof_score,
            "selector": selector_name,
            "classifier": clf_name,
        }
    )

    fold_metrics_df.to_csv(output_dir / f"{combo_prefix}_fold_metrics.csv", index=False)
    fold_params_df.to_csv(output_dir / f"{combo_prefix}_best_params_by_fold.csv", index=False)
    threshold_df.to_csv(output_dir / f"{combo_prefix}_thresholds_by_fold.csv", index=False)
    summary_df.to_csv(output_dir / f"{combo_prefix}_summary.csv", index=False)
    oof_df.to_csv(output_dir / f"{combo_prefix}_oof_predictions.csv", index=False)

    if not selected_features_df.empty:
        selected_features_df.to_csv(output_dir / f"{combo_prefix}_selected_features_by_fold.csv", index=False)
        freq_df = (
            selected_features_df.groupby("feature")
            .size()
            .reset_index(name="selection_count")
            .sort_values("selection_count", ascending=False)
        )
        freq_df.to_csv(output_dir / f"{combo_prefix}_selected_feature_frequency.csv", index=False)

    if SAVE_PLOTS:
        save_roc_plot(y, oof_score, output_dir / f"{combo_prefix}_roc.png", title=combo_prefix)
        save_confusion_matrix_plot(y, oof_pred, output_dir / f"{combo_prefix}_confusion_matrix.png", title=combo_prefix)

    return summary_df, fold_metrics_df, oof_df


# =========================================================
# 9. 画图
# =========================================================
def save_roc_plot(y_true: np.ndarray, y_score: np.ndarray, out_path: Path, title: str):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    auc_low, auc_high = bootstrap_auc_ci(y_true, y_score)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f} (95% CI {auc_low:.3f}-{auc_high:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_confusion_matrix_plot(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path, title: str):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["APS/negative", f"{POSITIVE_LABEL}/positive"])
    plt.yticks(tick_marks, ["APS/negative", f"{POSITIVE_LABEL}/positive"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"), ha="center", va="center")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# =========================================================
# 10. 跑完整实验
# =========================================================
def run_all_experiments(base_dir: str = ".", output_root: str = "nested_cv_results_enhanced"):
    base_dir = Path(base_dir)
    output_root = ensure_dir(base_dir / output_root)

    all_summaries = []
    selector_list = ["ttest", "rfe", "lasso"]
    classifier_list = ["svm", "rf", "nb", "enet"]

    for _, cfg in MODEL_GROUPS.items():
        if not cfg.active:
            continue

        print("=" * 90)
        print(f"Running model group: {cfg.name}")
        print("=" * 90)

        group_outdir = ensure_dir(output_root / cfg.name)
        X, y, primary_cols, clinical_cols = load_model_group_data(
            ModelGroupConfig(
                name=cfg.name,
                feature_file=str(base_dir / cfg.feature_file),
                class_file=str(base_dir / cfg.class_file),
                clinical_file=str(base_dir / cfg.clinical_file) if cfg.clinical_file else None,
                feature_orientation=cfg.feature_orientation,
                k_grid=cfg.k_grid,
                active=cfg.active,
            )
        )

        max_k = X.shape[1]
        k_grid = tuple(k for k in cfg.k_grid if 1 <= k <= max_k)
        if not k_grid:
            k_grid = (min(5, max_k),)

        info = {
            "n_samples": int(X.shape[0]),
            "n_total_features": int(X.shape[1]),
            "n_primary_features": int(len(primary_cols)),
            "n_clinical_features": int(len(clinical_cols)),
            "classes": pd.Series(y).value_counts().to_dict(),
            "k_grid": list(k_grid),
            "outer_splits": OUTER_SPLITS,
            "inner_splits": INNER_SPLITS,
            "positive_label": POSITIVE_LABEL,
            "refit_metric": REFIT_METRIC,
            "threshold_tuning": ENABLE_THRESHOLD_TUNING,
            "threshold_metric": THRESHOLD_METRIC,
            "use_iterative_imputer_for_clinical": USE_ITERATIVE_IMPUTER_FOR_CLINICAL,
            "classifiers": classifier_list,
            "selectors": selector_list,
        }
        with open(group_outdir / "run_info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

        group_summary_rows = []
        for selector_name in selector_list:
            for clf_name in classifier_list:
                combo_prefix = f"{cfg.name}_{selector_name}_{clf_name}"
                print(f"\n>>> {combo_prefix}")
                summary_df, _, _ = run_nested_cv_for_one_combo(
                    X=X,
                    y_raw=y,
                    primary_cols=primary_cols,
                    clinical_cols=clinical_cols,
                    selector_name=selector_name,
                    clf_name=clf_name,
                    k_grid=k_grid,
                    output_dir=group_outdir,
                    combo_prefix=combo_prefix,
                )
                summary_df.insert(0, "model_group", cfg.name)
                group_summary_rows.append(summary_df)
                all_summaries.append(summary_df)

        if group_summary_rows:
            group_summary = pd.concat(group_summary_rows, axis=0, ignore_index=True)
            group_summary.sort_values(["oof_auc", "oof_balanced_accuracy", "oof_f1"], ascending=False).to_csv(
                group_outdir / f"{cfg.name}_all_combo_summary.csv", index=False
            )

    if all_summaries:
        master = pd.concat(all_summaries, axis=0, ignore_index=True)
        master.sort_values(["oof_auc", "oof_balanced_accuracy", "oof_f1"], ascending=False).to_csv(
            output_root / "MASTER_all_model_groups_summary.csv", index=False
        )
        print("\nAll experiments finished successfully.")
        print(f"Results saved to: {output_root.resolve()}")


if __name__ == "__main__":
    run_all_experiments(base_dir=".", output_root="nested_cv_results_enhanced")
