from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest
from sklearn.impute import SimpleImputer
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
from sklearn.feature_selection import VarianceThreshold

warnings.filterwarnings("ignore")

# =========================================================
# 0. 全局配置
# =========================================================
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 3
POSITIVE_LABEL = "PD"
REFIT_METRIC = "roc_auc"  # 可改为 balanced_accuracy / f1
N_JOBS = -1
SAVE_PLOTS = True
ENABLE_THRESHOLD_TUNING = True
THRESHOLD_METRIC = "balanced_accuracy"  # balanced_accuracy / f1 / youden
THRESHOLD_GRID = np.round(np.linspace(0.20, 0.80, 61), 3)
OUTPUT_ROOT = "single_modality_nested_cv_resume_results"

# 与 enhanced 架构保持一致：3 种 selector × 4 种 classifier
SELECTORS = ("ttest", "rfe", "lasso")
CLASSIFIERS = ("svm", "rf", "nb", "enet")


# =========================================================
# 1. 输入文件配置
# =========================================================
@dataclass
class ModelGroupConfig:
    name: str
    feature_file: str
    class_file: str
    feature_orientation: str = "rows_are_features"  # rows_are_features / rows_are_samples
    k_grid: Tuple[int, ...] = (5, 10)
    active: bool = True


MODEL_GROUPS: Dict[str, ModelGroupConfig] = {
    "clinical_only": ModelGroupConfig(
        name="clinical_only",
        feature_file="临床特征.csv",
        class_file="分类.csv",
        feature_orientation="rows_are_samples",
        k_grid=(3, 5, 8, 10, 15, 20),
        active=True,
    ),
    "radiomics_only": ModelGroupConfig(
        name="radiomics_only",
        feature_file="归一化特征.csv",
        class_file="分类.csv",
        feature_orientation="rows_are_features",
        k_grid=(10, 20, 30, 50, 100),
        active=True,
    ),
    "dl_only": ModelGroupConfig(
        name="dl_only",
        feature_file="DL特征图片归一化.csv",
        class_file="分类.csv",
        feature_orientation="rows_are_features",
        k_grid=(10, 20, 50, 100, 200),
        active=True,
    ),
}


# =========================================================
# 2. 工具函数：路径、读取、创建目录
# =========================================================
def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_input_path(base_dir: str | Path, file_name: str) -> Path:
    """
    优先使用用户真实文件名（无括号数字）；若不存在，则自动匹配同名前缀的 '(数字)' 版本，
    便于当前对话环境直接运行，同时不影响你本地正式使用无数字文件名。
    """
    base_dir = Path(base_dir)
    exact_path = base_dir / file_name
    if exact_path.exists():
        return exact_path

    stem = Path(file_name).stem
    suffix = Path(file_name).suffix
    candidates = sorted(base_dir.glob(f"{stem}*{suffix}"))
    if candidates:
        return candidates[0]

    raise FileNotFoundError(f"Cannot find input file: {file_name}")


def load_csv_pandas(file_path: str | Path) -> pd.DataFrame:
    file_path = str(file_path)
    tried = []
    for encoding in [None, "utf-8", "gbk", "gb18030", "big5", "latin1"]:
        try:
            kwargs = {"index_col": 0, "header": 0}
            if encoding is not None:
                kwargs["encoding"] = encoding
            return pd.read_csv(file_path, **kwargs)
        except Exception as e:
            tried.append((encoding, str(e)))
            continue
    raise RuntimeError(f"Failed to read CSV: {file_path}\nTried: {tried}")


# =========================================================
# 3. 自定义组件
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


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """在训练折内部移除高度相关特征，避免冗余。"""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold
        self.keep_idx_: Optional[np.ndarray] = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n_features = X.shape[1]
        if n_features <= 1:
            self.keep_idx_ = np.arange(n_features)
            return self

        corr = np.corrcoef(X, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        keep = np.ones(n_features, dtype=bool)
        for j in range(1, n_features):
            if not keep[j]:
                continue
            high_corr_prev = np.where(np.abs(corr[:j, j]) > self.threshold)[0]
            high_corr_prev = [idx for idx in high_corr_prev if keep[idx]]
            if len(high_corr_prev) > 0:
                keep[j] = False
        self.keep_idx_ = np.where(keep)[0]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.keep_idx_ is None:
            raise RuntimeError("CorrelationFilter must be fitted before transform.")
        return X[:, self.keep_idx_]


# =========================================================
# 4. 数据读取与对齐
# =========================================================
def load_model_group_data(base_dir: str | Path, cfg: ModelGroupConfig) -> Tuple[pd.DataFrame, pd.Series]:
    class_path = resolve_input_path(base_dir, cfg.class_file)
    feature_path = resolve_input_path(base_dir, cfg.feature_file)

    class_df = load_csv_pandas(class_path)
    if "Class" not in class_df.columns:
        raise ValueError(f"'{class_path.name}' must contain a column named 'Class'.")
    y = class_df["Class"].copy()

    feature_df = load_csv_pandas(feature_path)
    if cfg.feature_orientation == "rows_are_features":
        feature_df = feature_df.T
    elif cfg.feature_orientation != "rows_are_samples":
        raise ValueError("feature_orientation must be 'rows_are_features' or 'rows_are_samples'.")

    feature_df.index = feature_df.index.astype(str)
    y.index = y.index.astype(str)

    common_ids = feature_df.index.intersection(y.index)
    feature_df = feature_df.loc[common_ids].copy()
    y = y.loc[common_ids].copy()

    keep_mask = y.notna()
    feature_df = feature_df.loc[keep_mask].copy()
    y = y.loc[keep_mask].copy()

    for col in feature_df.columns:
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")

    return feature_df, y


# =========================================================
# 5. 构建 selector / classifier / pipeline
# =========================================================
def build_selector(selector_name: str, k_default: int):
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
        return SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE)
    if clf_name == "rf":
        return RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)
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


def make_pipeline_and_param_grid(selector_name: str, clf_name: str, k_grid: Tuple[int, ...]) -> Tuple[Pipeline, List[Dict]]:
    selector = build_selector(selector_name, k_default=min(k_grid))
    classifier = build_classifier(clf_name)

    pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(threshold=0.0)),
            ("corr", CorrelationFilter(threshold=0.95)),
            ("scaler", StandardScaler()),
            ("selector", selector),
            ("clf", classifier),
        ]
    )

    k_grid_valid = sorted(set(int(k) for k in k_grid if k >= 1))
    if not k_grid_valid:
        k_grid_valid = [1]

    if selector_name == "ttest":
        selector_grid = {"selector__k": k_grid_valid}
    elif selector_name == "rfe":
        selector_grid = {"selector__n_features_to_select": k_grid_valid}
    elif selector_name == "lasso":
        selector_grid = {
            "selector__max_features": k_grid_valid,
            "selector__estimator__C": [0.01, 0.1, 1.0, 10.0],
        }
    else:
        raise ValueError(selector_name)

    if clf_name == "svm":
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
    elif clf_name == "rf":
        param_grid = [{
            **selector_grid,
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [None, 5, 10, 20],
            "clf__max_features": ["sqrt", 0.3, 0.5, None],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
        }]
    elif clf_name == "nb":
        param_grid = [{
            **selector_grid,
            "clf__var_smoothing": [1e-10, 1e-9, 1e-8, 1e-7],
        }]
    elif clf_name == "enet":
        param_grid = [{
            **selector_grid,
            "clf__C": [0.01, 0.1, 1, 10],
            "clf__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        }]
    else:
        raise ValueError(clf_name)

    return pipe, param_grid


# =========================================================
# 6. 评价与阈值优化
# =========================================================
def encode_binary_y(y: pd.Series, positive_label: str = POSITIVE_LABEL) -> np.ndarray:
    values = y.astype(str).values
    uniques = sorted(pd.unique(values))
    if len(uniques) != 2:
        raise ValueError(f"Only binary classification is supported. Found classes: {uniques}")
    if positive_label not in uniques:
        raise ValueError(f"positive_label='{positive_label}' not found in classes: {uniques}")
    return np.array([1 if v == positive_label else 0 for v in values], dtype=int)


def get_proba_for_positive_class(estimator: Pipeline, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba[:, 1]
        return np.asarray(proba).ravel()
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
        scores = np.asarray(scores, dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))
    preds = estimator.predict(X)
    return np.asarray(preds, dtype=float)


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, y_score)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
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
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        return sens + spec - 1.0
    raise ValueError(f"Unknown threshold metric: {metric}")


def get_inner_oof_scores(estimator: Pipeline, X_train: pd.DataFrame, y_train: np.ndarray, inner_cv: StratifiedKFold) -> np.ndarray:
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
# 7. 特征名追踪
# =========================================================
def get_selected_feature_names(fitted_estimator: Pipeline, original_feature_names: List[str]) -> List[str]:
    feature_names = list(original_feature_names)

    try:
        variance = fitted_estimator.named_steps["variance"]
        if hasattr(variance, "get_support"):
            mask = variance.get_support()
            feature_names = [name for name, keep in zip(feature_names, mask) if keep]
    except Exception:
        pass

    try:
        corr = fitted_estimator.named_steps["corr"]
        if getattr(corr, "keep_idx_", None) is not None:
            feature_names = [feature_names[i] for i in corr.keep_idx_ if i < len(feature_names)]
    except Exception:
        pass

    try:
        selector = fitted_estimator.named_steps["selector"]
        if hasattr(selector, "get_support"):
            mask = selector.get_support()
            if len(mask) == len(feature_names):
                feature_names = [name for name, keep in zip(feature_names, mask) if keep]
    except Exception:
        pass

    return feature_names


# =========================================================
# 8. 断点续传：按 fold 持久化
# =========================================================
def fold_metrics_path(combo_dir: Path, fold_id: int) -> Path:
    return combo_dir / f"fold{fold_id}_metrics.json"


def fold_oof_path(combo_dir: Path, fold_id: int) -> Path:
    return combo_dir / f"fold{fold_id}_oof_predictions.csv"


def fold_params_path(combo_dir: Path, fold_id: int) -> Path:
    return combo_dir / f"fold{fold_id}_best_params.json"


def fold_threshold_path(combo_dir: Path, fold_id: int) -> Path:
    return combo_dir / f"fold{fold_id}_threshold_curve.csv"


def fold_selected_features_path(combo_dir: Path, fold_id: int) -> Path:
    return combo_dir / f"fold{fold_id}_selected_features.csv"


def is_fold_complete(combo_dir: Path, fold_id: int) -> bool:
    return (
        fold_metrics_path(combo_dir, fold_id).exists()
        and fold_oof_path(combo_dir, fold_id).exists()
        and fold_params_path(combo_dir, fold_id).exists()
    )


def load_fold_artifacts(combo_dir: Path, fold_id: int):
    with open(fold_metrics_path(combo_dir, fold_id), "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(fold_params_path(combo_dir, fold_id), "r", encoding="utf-8") as f:
        params = json.load(f)
    oof_df = pd.read_csv(fold_oof_path(combo_dir, fold_id))
    threshold_df = pd.read_csv(fold_threshold_path(combo_dir, fold_id)) if fold_threshold_path(combo_dir, fold_id).exists() else pd.DataFrame()
    selected_df = pd.read_csv(fold_selected_features_path(combo_dir, fold_id)) if fold_selected_features_path(combo_dir, fold_id).exists() else pd.DataFrame()
    return metrics, params, oof_df, threshold_df, selected_df


# =========================================================
# 9. 汇总与可视化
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
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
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
# 10. 单个 combo 的 nested CV + fold 级断点续传
# =========================================================
def run_nested_cv_for_one_combo(
    X: pd.DataFrame,
    y_raw: pd.Series,
    selector_name: str,
    clf_name: str,
    k_grid: Tuple[int, ...],
    combo_dir: Path,
    combo_prefix: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_dir(combo_dir)
    y = encode_binary_y(y_raw, positive_label=POSITIVE_LABEL)

    outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    fold_metrics_rows = []
    fold_params_rows = []
    threshold_curve_tables = []
    selected_feature_tables = []
    oof_tables = []

    for fold_id, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        if is_fold_complete(combo_dir, fold_id):
            print(f"    [resume] {combo_prefix} fold{fold_id} already finished, skip.")
            metrics_row, params_row, fold_oof_df, threshold_df, selected_df = load_fold_artifacts(combo_dir, fold_id)
            fold_metrics_rows.append(metrics_row)
            fold_params_rows.append(params_row)
            oof_tables.append(fold_oof_df)
            if not threshold_df.empty:
                threshold_curve_tables.append(threshold_df)
            if not selected_df.empty:
                selected_feature_tables.append(selected_df)
            continue

        print(f"    [fit] {combo_prefix} fold{fold_id}")
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]

        pipe, param_grid = make_pipeline_and_param_grid(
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
            threshold_curve_df.insert(0, "fold", fold_id)
            threshold_curve_df.insert(1, "selector", selector_name)
            threshold_curve_df.insert(2, "classifier", clf_name)
            threshold_curve_df.to_csv(fold_threshold_path(combo_dir, fold_id), index=False)
        else:
            best_threshold = 0.50
            threshold_curve_df = pd.DataFrame()

        best_model.fit(X_train, y_train)
        y_score = get_proba_for_positive_class(best_model, X_test)
        y_pred = (y_score >= best_threshold).astype(int)

        metrics = compute_binary_metrics(y_test, y_pred, y_score)
        metrics["fold"] = fold_id
        metrics["selector"] = selector_name
        metrics["classifier"] = clf_name
        metrics["decision_threshold"] = float(best_threshold)
        metrics["best_score_inner_cv"] = float(search.best_score_)

        params_row = {
            "fold": fold_id,
            "selector": selector_name,
            "classifier": clf_name,
            "refit_metric": REFIT_METRIC,
            "best_score_inner_cv": float(search.best_score_),
            "decision_threshold": float(best_threshold),
            "best_params": search.best_params_,
        }

        selected_names = get_selected_feature_names(best_model, list(X.columns))
        selected_df = pd.DataFrame({
            "fold": [fold_id] * len(selected_names),
            "selector": [selector_name] * len(selected_names),
            "classifier": [clf_name] * len(selected_names),
            "feature": selected_names,
        })
        if not selected_df.empty:
            selected_df.to_csv(fold_selected_features_path(combo_dir, fold_id), index=False)

        fold_oof_df = pd.DataFrame(
            {
                "sample_id": X.index[test_idx].astype(str),
                "fold": fold_id,
                "y_true_raw": y_raw.iloc[test_idx].astype(str).values,
                "y_true_binary": y_test,
                "y_pred_binary": y_pred,
                "y_score": y_score,
                "decision_threshold": float(best_threshold),
                "selector": selector_name,
                "classifier": clf_name,
            }
        )
        fold_oof_df.to_csv(fold_oof_path(combo_dir, fold_id), index=False)

        with open(fold_metrics_path(combo_dir, fold_id), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        with open(fold_params_path(combo_dir, fold_id), "w", encoding="utf-8") as f:
            json.dump(params_row, f, ensure_ascii=False, indent=2)

        fold_metrics_rows.append(metrics)
        fold_params_rows.append(params_row)
        oof_tables.append(fold_oof_df)
        if not threshold_curve_df.empty:
            threshold_curve_tables.append(threshold_curve_df)
        if not selected_df.empty:
            selected_feature_tables.append(selected_df)

    fold_metrics_df = pd.DataFrame(fold_metrics_rows).sort_values("fold").reset_index(drop=True)
    fold_params_export_df = pd.DataFrame([
        {
            **{k: v for k, v in row.items() if k != "best_params"},
            "best_params": json.dumps(row["best_params"], ensure_ascii=False),
        }
        for row in fold_params_rows
    ]).sort_values("fold").reset_index(drop=True)

    oof_df = pd.concat(oof_tables, axis=0, ignore_index=True).sort_values(["fold", "sample_id"]).reset_index(drop=True)

    if threshold_curve_tables:
        all_threshold_curves_df = pd.concat(threshold_curve_tables, axis=0, ignore_index=True)
    else:
        all_threshold_curves_df = pd.DataFrame()

    if selected_feature_tables:
        selected_features_df = pd.concat(selected_feature_tables, axis=0, ignore_index=True)
        selected_features_df = selected_features_df.sort_values(["fold", "feature"]).reset_index(drop=True)
    else:
        selected_features_df = pd.DataFrame(columns=["fold", "selector", "classifier", "feature"])

    y_true = oof_df["y_true_binary"].values
    y_pred = oof_df["y_pred_binary"].values
    y_score = oof_df["y_score"].values

    overall = compute_binary_metrics(y_true, y_pred, y_score)
    auc_low, auc_high = bootstrap_auc_ci(y_true, y_score)

    overall_row = {
        "model_group": combo_dir.parent.name,
        "selector": selector_name,
        "classifier": clf_name,
        "refit_metric": REFIT_METRIC,
        "threshold_metric": THRESHOLD_METRIC if ENABLE_THRESHOLD_TUNING else "fixed_0.5",
        "mean_decision_threshold": float(oof_df["decision_threshold"].mean()),
        "sd_decision_threshold": float(oof_df[["fold", "decision_threshold"]].drop_duplicates()["decision_threshold"].std(ddof=1)),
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
        "mean_fold_accuracy": float(fold_metrics_df["accuracy"].mean()),
        "sd_fold_accuracy": float(fold_metrics_df["accuracy"].std(ddof=1)),
        "mean_fold_balanced_accuracy": float(fold_metrics_df["balanced_accuracy"].mean()),
        "sd_fold_balanced_accuracy": float(fold_metrics_df["balanced_accuracy"].std(ddof=1)),
        "mean_fold_auc": float(fold_metrics_df["auc"].mean()),
        "sd_fold_auc": float(fold_metrics_df["auc"].std(ddof=1)),
        "mean_fold_sensitivity": float(fold_metrics_df["sensitivity"].mean()),
        "sd_fold_sensitivity": float(fold_metrics_df["sensitivity"].std(ddof=1)),
        "mean_fold_specificity": float(fold_metrics_df["specificity"].mean()),
        "sd_fold_specificity": float(fold_metrics_df["specificity"].std(ddof=1)),
        "mean_fold_precision": float(fold_metrics_df["precision"].mean()),
        "sd_fold_precision": float(fold_metrics_df["precision"].std(ddof=1)),
        "mean_fold_recall": float(fold_metrics_df["recall"].mean()),
        "sd_fold_recall": float(fold_metrics_df["recall"].std(ddof=1)),
        "mean_fold_f1": float(fold_metrics_df["f1"].mean()),
        "sd_fold_f1": float(fold_metrics_df["f1"].std(ddof=1)),
        "mean_inner_best_score": float(fold_metrics_df["best_score_inner_cv"].mean()),
    }
    summary_df = pd.DataFrame([overall_row])

    fold_metrics_df.to_csv(combo_dir / f"{combo_prefix}_fold_metrics.csv", index=False)
    fold_params_export_df.to_csv(combo_dir / f"{combo_prefix}_best_params_by_fold.csv", index=False)
    summary_df.to_csv(combo_dir / f"{combo_prefix}_summary.csv", index=False)
    oof_df.to_csv(combo_dir / f"{combo_prefix}_oof_predictions.csv", index=False)

    if not all_threshold_curves_df.empty:
        all_threshold_curves_df.to_csv(combo_dir / f"{combo_prefix}_all_threshold_curves.csv", index=False)

    if not selected_features_df.empty:
        selected_features_df.to_csv(combo_dir / f"{combo_prefix}_selected_features_by_fold.csv", index=False)
        freq_df = (
            selected_features_df.groupby("feature")
            .size()
            .reset_index(name="selection_count")
            .sort_values("selection_count", ascending=False)
        )
        freq_df.to_csv(combo_dir / f"{combo_prefix}_selected_feature_frequency.csv", index=False)

    if SAVE_PLOTS:
        save_roc_plot(y_true, y_score, combo_dir / f"{combo_prefix}_roc.png", title=combo_prefix)
        save_confusion_matrix_plot(y_true, y_pred, combo_dir / f"{combo_prefix}_confusion_matrix.png", title=combo_prefix)

    return summary_df, fold_metrics_df, oof_df


# =========================================================
# 11. 汇总 best model，并输出三组对比表
# =========================================================
def build_best_model_comparison(output_root: Path):
    master_path = output_root / "MASTER_all_model_groups_summary.csv"
    if not master_path.exists():
        return

    master = pd.read_csv(master_path)
    if master.empty:
        return

    best_rows = []
    best_oof_tables = []

    for group_name in master["model_group"].dropna().unique():
        sub = master[master["model_group"] == group_name].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(["oof_auc", "oof_balanced_accuracy", "oof_f1"], ascending=False)
        best = sub.iloc[0].copy()
        best_rows.append(best)

        selector_name = best["selector"]
        clf_name = best["classifier"]
        combo_prefix = f"{group_name}_{selector_name}_{clf_name}"
        combo_dir = output_root / group_name / combo_prefix
        oof_path = combo_dir / f"{combo_prefix}_oof_predictions.csv"
        if oof_path.exists():
            tmp = pd.read_csv(oof_path)
            tmp = tmp[["sample_id", "y_true_raw", "y_true_binary", "y_pred_binary", "y_score"]].copy()
            tmp = tmp.rename(
                columns={
                    "y_pred_binary": f"{group_name}_y_pred",
                    "y_score": f"{group_name}_y_score",
                }
            )
            best_oof_tables.append(tmp)

    if best_rows:
        best_df = pd.DataFrame(best_rows)
        best_df.sort_values(["oof_auc", "oof_balanced_accuracy", "oof_f1"], ascending=False).to_csv(
            output_root / "BEST_MODEL_PER_GROUP.csv", index=False
        )

    if best_oof_tables:
        merged = best_oof_tables[0]
        for t in best_oof_tables[1:]:
            merged = merged.merge(t, on=["sample_id", "y_true_raw", "y_true_binary"], how="inner")
        merged.to_csv(output_root / "BEST_MODELS_OOF_COMPARISON_TABLE.csv", index=False)


# =========================================================
# 12. 主程序
# =========================================================
def run_all_experiments(base_dir: str = ".", output_root: str = OUTPUT_ROOT):
    base_dir = Path(base_dir)
    output_root = ensure_dir(base_dir / output_root)

    all_summaries = []

    for _, cfg in MODEL_GROUPS.items():
        if not cfg.active:
            continue

        print("=" * 90)
        print(f"Running model group: {cfg.name}")
        print("=" * 90)

        group_outdir = ensure_dir(output_root / cfg.name)
        X, y = load_model_group_data(base_dir=base_dir, cfg=cfg)

        max_k = X.shape[1]
        k_grid = tuple(k for k in cfg.k_grid if 1 <= k <= max_k)
        if not k_grid:
            k_grid = (min(5, max_k),)

        resolved_feature_path = resolve_input_path(base_dir, cfg.feature_file)
        resolved_class_path = resolve_input_path(base_dir, cfg.class_file)
        info = {
            "config": asdict(cfg),
            "resolved_feature_file": str(resolved_feature_path),
            "resolved_class_file": str(resolved_class_path),
            "n_samples": int(X.shape[0]),
            "n_total_features": int(X.shape[1]),
            "classes": pd.Series(y).value_counts().to_dict(),
            "k_grid": list(k_grid),
            "outer_splits": OUTER_SPLITS,
            "inner_splits": INNER_SPLITS,
            "positive_label": POSITIVE_LABEL,
            "refit_metric": REFIT_METRIC,
            "threshold_tuning": ENABLE_THRESHOLD_TUNING,
            "threshold_metric": THRESHOLD_METRIC,
            "selectors": list(SELECTORS),
            "classifiers": list(CLASSIFIERS),
        }
        with open(group_outdir / "run_info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

        pd.DataFrame({"feature_name": X.columns}).to_csv(group_outdir / "feature_manifest.csv", index=False)

        group_summary_rows = []
        for selector_name in SELECTORS:
            for clf_name in CLASSIFIERS:
                combo_prefix = f"{cfg.name}_{selector_name}_{clf_name}"
                combo_dir = ensure_dir(group_outdir / combo_prefix)
                print(f"\n>>> {combo_prefix}")
                summary_df, _, _ = run_nested_cv_for_one_combo(
                    X=X,
                    y_raw=y,
                    selector_name=selector_name,
                    clf_name=clf_name,
                    k_grid=k_grid,
                    combo_dir=combo_dir,
                    combo_prefix=combo_prefix,
                )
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
        build_best_model_comparison(output_root)
        print("\nAll experiments finished successfully.")
        print(f"Results saved to: {output_root.resolve()}")


if __name__ == "__main__":
    run_all_experiments(base_dir=".", output_root=OUTPUT_ROOT)
