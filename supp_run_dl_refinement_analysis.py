from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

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
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.feature_selection import VarianceThreshold

warnings.filterwarnings("ignore")

# =========================================================
# 0. 全局设置
# =========================================================
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 3
POSITIVE_LABEL = "PD"
N_JOBS = -1
SAVE_DIR = Path("dl_refinement_results")
DL_FEATURE_FILE = "DL特征图片归一化.csv"
CLASS_FILE = "分类.csv"
CLINICAL_FILE = "临床特征.csv"

REFIT_METRICS = ["roc_auc", "balanced_accuracy"]
THRESHOLD_METRIC = "balanced_accuracy"  # balanced_accuracy / f1 / youden
THRESHOLD_GRID = np.round(np.linspace(0.20, 0.80, 61), 3)
USE_THRESHOLD_TUNING = True
TOP_N_FOR_SOFT_VOTING = 3

SPARSE_K_GRID = (10, 20, 30, 50)
MEDIUM_K_GRID = (20, 30, 50, 80, 100)

# 你可以按需收缩模型库；现在保留4个分类器
SELECTORS = ("ttest", "rfe", "lasso")
CLASSIFIERS = ("nb", "enet", "svm", "rf")

# 高缺失铁代谢变量：默认不放入主分支；只在 with_iron_flags 分支中加入
IRON_VARS = ["铁蛋白", "铁", "总铁结合力"]
CORE4 = ["性别", "年龄", "HY分期", "病程"]
CORE6 = CORE4 + ["尿酸", "同型半胱氨酸"]


# =========================================================
# 1. 数据读取
# =========================================================
def load_csv_pandas(file_name: str) -> pd.DataFrame:
    for encoding in [None, "gbk", "gb18030", "big5", "utf-8", "latin1"]:
        try:
            if encoding is None:
                return pd.read_csv(file_name, index_col=0, header=0)
            return pd.read_csv(file_name, index_col=0, header=0, encoding=encoding)
        except Exception:
            continue
    return pd.read_csv(file_name, index_col=0, header=0, encoding="utf-8", errors="ignore")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def encode_binary_y(y: pd.Series, positive_label: str = POSITIVE_LABEL) -> np.ndarray:
    values = y.astype(str).values
    uniq = sorted(pd.unique(values))
    if len(uniq) != 2:
        raise ValueError(f"Only binary classification is supported. Found: {uniq}")
    if positive_label not in uniq:
        raise ValueError(f"positive_label={positive_label} not in classes: {uniq}")
    return np.array([1 if v == positive_label else 0 for v in values], dtype=int)


def load_inputs() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    dl = load_csv_pandas(DL_FEATURE_FILE).T
    clinical = load_csv_pandas(CLINICAL_FILE)
    labels = load_csv_pandas(CLASS_FILE)
    if "Class" not in labels.columns:
        raise ValueError("分类.csv must contain a column named 'Class'.")
    y = labels["Class"].copy()

    dl.index = dl.index.astype(str)
    clinical.index = clinical.index.astype(str)
    y.index = y.index.astype(str)

    common_ids = dl.index.intersection(clinical.index).intersection(y.index)
    dl = dl.loc[common_ids].copy()
    clinical = clinical.loc[common_ids].copy()
    y = y.loc[common_ids].copy()

    for c in dl.columns:
        dl[c] = pd.to_numeric(dl[c], errors="coerce")
    for c in clinical.columns:
        clinical[c] = pd.to_numeric(clinical[c], errors="coerce")

    return dl, clinical, y


# =========================================================
# 2. 自定义组件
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
    """在训练折内部删除高相关特征，避免冗余。"""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold
        self.keep_idx_: np.ndarray | None = None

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
# 3. 分支设计
# =========================================================
@dataclass
class BranchConfig:
    name: str
    clinical_cols: List[str]
    add_iron_missing_flags: bool = False
    k_grid: Tuple[int, ...] = SPARSE_K_GRID


def build_branch_table(dl_df: pd.DataFrame, clinical_df: pd.DataFrame, cfg: BranchConfig) -> pd.DataFrame:
    X = dl_df.copy()
    if cfg.clinical_cols:
        missing_cols = [c for c in cfg.clinical_cols if c not in clinical_df.columns]
        if missing_cols:
            raise ValueError(f"Branch {cfg.name} missing clinical cols: {missing_cols}")
        X = pd.concat([X, clinical_df[cfg.clinical_cols].copy()], axis=1)

    if cfg.add_iron_missing_flags:
        for col in IRON_VARS:
            if col in clinical_df.columns:
                X[f"{col}_missing"] = clinical_df[col].isna().astype(int)

    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    return X


def build_branches(clinical_df: pd.DataFrame) -> Dict[str, BranchConfig]:
    all_clinical = clinical_df.columns.tolist()
    full_no_iron = [c for c in all_clinical if c not in IRON_VARS]
    return {
        "dl_only": BranchConfig("dl_only", clinical_cols=[], add_iron_missing_flags=False, k_grid=SPARSE_K_GRID),
        "dl_core4": BranchConfig("dl_core4", clinical_cols=[c for c in CORE4 if c in all_clinical], add_iron_missing_flags=False, k_grid=SPARSE_K_GRID),
        "dl_core6": BranchConfig("dl_core6", clinical_cols=[c for c in CORE6 if c in all_clinical], add_iron_missing_flags=False, k_grid=SPARSE_K_GRID),
        "dl_full_no_iron": BranchConfig("dl_full_no_iron", clinical_cols=full_no_iron, add_iron_missing_flags=False, k_grid=MEDIUM_K_GRID),
        "dl_full_with_iron_flags": BranchConfig("dl_full_with_iron_flags", clinical_cols=all_clinical, add_iron_missing_flags=True, k_grid=MEDIUM_K_GRID),
    }


# =========================================================
# 4. 模型构建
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
    raise ValueError(selector_name)


def build_classifier(clf_name: str):
    clf_name = clf_name.lower()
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
    if clf_name == "svm":
        return SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE)
    if clf_name == "rf":
        return RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)
    raise ValueError(clf_name)


def make_pipeline_and_param_grid(selector_name: str, clf_name: str, k_grid: Tuple[int, ...]):
    selector = build_selector(selector_name, min(k_grid))
    clf = build_classifier(clf_name)
    pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(threshold=0.0)),
            ("corr", CorrelationFilter(threshold=0.95)),
            ("scaler", StandardScaler()),
            ("selector", selector),
            ("clf", clf),
        ]
    )

    selector_name = selector_name.lower()
    clf_name = clf_name.lower()
    k_grid_valid = sorted({int(k) for k in k_grid if int(k) >= 1})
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

    if clf_name == "nb":
        param_grid = [{**selector_grid, "clf__var_smoothing": [1e-10, 1e-9, 1e-8, 1e-7]}]
    elif clf_name == "enet":
        param_grid = [{
            **selector_grid,
            "clf__C": [0.01, 0.1, 1, 10],
            "clf__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        }]
    elif clf_name == "svm":
        param_grid = [
            {**selector_grid, "clf__kernel": ["linear"], "clf__C": [0.01, 0.1, 1, 10, 50]},
            {**selector_grid, "clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10, 50], "clf__gamma": [0.001, 0.01, 0.1, "scale"]},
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
    else:
        raise ValueError(clf_name)

    return pipe, param_grid


# =========================================================
# 5. 评分与阈值
# =========================================================
def get_proba_for_positive_class(estimator: Pipeline, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X)
        if probs.ndim == 2 and probs.shape[1] == 2:
            return probs[:, 1]
        return probs.ravel()
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
        scores = np.asarray(scores, dtype=float)
        # logistic squash; monotonic for AUC and workable for thresholding
        return 1.0 / (1.0 + np.exp(-scores))
    preds = estimator.predict(X)
    return np.asarray(preds, dtype=float)


def metrics_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = recall_score(y_true, y_pred, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    bacc = balanced_accuracy_score(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    auc_val = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) == 2 else np.nan
    return {
        "threshold": float(threshold),
        "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "auc": float(auc_val),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(prec),
        "recall": float(sens),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def score_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float, metric: str) -> float:
    m = metrics_at_threshold(y_true, y_score, threshold)
    if metric == "balanced_accuracy":
        return m["balanced_accuracy"]
    if metric == "f1":
        return m["f1"]
    if metric == "youden":
        return m["sensitivity"] + m["specificity"] - 1.0
    raise ValueError(metric)


def tune_threshold_with_inner_oof(best_estimator: Pipeline, X_train: pd.DataFrame, y_train: np.ndarray) -> Tuple[float, pd.DataFrame]:
    inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y_train), dtype=float)
    for tr_idx, va_idx in inner_cv.split(X_train, y_train):
        est = clone(best_estimator)
        est.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof[va_idx] = get_proba_for_positive_class(est, X_train.iloc[va_idx])

    rows = []
    best_thr = 0.5
    best_score = -np.inf
    for thr in THRESHOLD_GRID:
        s = score_threshold(y_train, oof, thr, THRESHOLD_METRIC)
        rows.append({"threshold": float(thr), f"{THRESHOLD_METRIC}_score": float(s)})
        if s > best_score:
            best_score = s
            best_thr = float(thr)
    return best_thr, pd.DataFrame(rows)


# =========================================================
# 6. 主流程
# =========================================================
def run_one_combo(
    branch_name: str,
    X: pd.DataFrame,
    y_bin: np.ndarray,
    selector_name: str,
    clf_name: str,
    k_grid: Tuple[int, ...],
    refit_metric: str,
    out_dir: Path,
):
    combo_name = f"{selector_name}_{clf_name}_{refit_metric}"
    combo_dir = ensure_dir(out_dir / branch_name / combo_name)

    existing_summary = summarize_existing_combo(
        combo_dir=combo_dir,
        branch_name=branch_name,
        selector_name=selector_name,
        clf_name=clf_name,
        refit_metric=refit_metric,
    )
    if existing_summary is not None:
        print(f"[{branch_name}] {combo_name} | existing results found, skipping refit")
        fold_df = pd.read_csv(combo_dir / "fold_metrics.csv")
        params_path = combo_dir / "best_params_by_fold.csv"
        threshold_path = combo_dir / "thresholds_by_fold.csv"
        oof_df = pd.read_csv(combo_dir / "oof_predictions.csv")
        params_df = pd.read_csv(params_path) if params_path.exists() else pd.DataFrame()
        threshold_df = pd.read_csv(threshold_path) if threshold_path.exists() else pd.DataFrame()
        return existing_summary, fold_df, params_df, threshold_df, oof_df

    outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    pipe, param_grid = make_pipeline_and_param_grid(selector_name, clf_name, k_grid)

    fold_rows = []
    best_params_rows = []
    threshold_rows = []
    oof_rows = []
    per_fold_test_pred: Dict[int, np.ndarray] = {}
    per_fold_test_score: Dict[int, np.ndarray] = {}
    per_fold_inner_best_score: Dict[int, float] = {}

    for fold_id, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y_bin), start=1):
        X_train = X.iloc[tr_idx].copy()
        X_test = X.iloc[te_idx].copy()
        y_train = y_bin[tr_idx]
        y_test = y_bin[te_idx]

        inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        scoring = {"roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy", "f1": "f1"}
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=inner_cv,
            scoring=scoring,
            refit=refit_metric,
            n_jobs=N_JOBS,
            verbose=0,
        )
        gs.fit(X_train, y_train)
        best_estimator = gs.best_estimator_
        best_score = float(gs.best_score_)
        per_fold_inner_best_score[fold_id] = best_score

        threshold = 0.5
        threshold_curve = None
        if USE_THRESHOLD_TUNING:
            threshold, threshold_curve = tune_threshold_with_inner_oof(best_estimator, X_train, y_train)
            threshold_curve.to_csv(combo_dir / f"fold{fold_id}_threshold_curve.csv", index=False)

        y_score = get_proba_for_positive_class(best_estimator, X_test)
        fold_metric = metrics_at_threshold(y_test, y_score, threshold)
        fold_metric["fold"] = fold_id
        fold_metric["n_test"] = int(len(te_idx))
        fold_metric["inner_best_score"] = best_score
        fold_rows.append(fold_metric)

        best_params_rows.append({
            "fold": fold_id,
            "best_params": json.dumps(gs.best_params_, ensure_ascii=False),
            "best_refit_score": best_score,
        })
        threshold_rows.append({"fold": fold_id, "threshold": float(threshold)})

        y_pred = (y_score >= threshold).astype(int)
        per_fold_test_pred[fold_id] = y_pred
        per_fold_test_score[fold_id] = y_score

        for idx, sample_idx in enumerate(te_idx):
            oof_rows.append({
                "sample_id": X.index[sample_idx],
                "fold": fold_id,
                "y_true": int(y_test[idx]),
                "y_score": float(y_score[idx]),
                "y_pred": int(y_pred[idx]),
                "threshold": float(threshold),
            })

    fold_df = pd.DataFrame(fold_rows)
    params_df = pd.DataFrame(best_params_rows)
    threshold_df = pd.DataFrame(threshold_rows)
    oof_df = pd.DataFrame(oof_rows).sort_values("sample_id")

    fold_df.to_csv(combo_dir / "fold_metrics.csv", index=False)
    params_df.to_csv(combo_dir / "best_params_by_fold.csv", index=False)
    threshold_df.to_csv(combo_dir / "thresholds_by_fold.csv", index=False)
    oof_df.to_csv(combo_dir / "oof_predictions.csv", index=False)

    overall = metrics_at_threshold(oof_df["y_true"].values, oof_df["y_score"].values, threshold=0.5)
    # 同时保留基于各折各自阈值的聚合结果
    tn, fp, fn, tp = confusion_matrix(oof_df["y_true"].values, oof_df["y_pred"].values, labels=[0, 1]).ravel()
    summary = {
        "branch": branch_name,
        "selector": selector_name,
        "classifier": clf_name,
        "refit_metric": refit_metric,
        "combo": combo_name,
        "mean_fold_auc": float(fold_df["auc"].mean()),
        "sd_fold_auc": float(fold_df["auc"].std(ddof=1)),
        "mean_fold_balanced_accuracy": float(fold_df["balanced_accuracy"].mean()),
        "sd_fold_balanced_accuracy": float(fold_df["balanced_accuracy"].std(ddof=1)),
        "mean_fold_sensitivity": float(fold_df["sensitivity"].mean()),
        "mean_fold_specificity": float(fold_df["specificity"].mean()),
        "mean_inner_best_score": float(np.mean(list(per_fold_inner_best_score.values()))),
        "oof_auc": float(roc_auc_score(oof_df["y_true"].values, oof_df["y_score"].values)),
        "oof_balanced_accuracy": float(balanced_accuracy_score(oof_df["y_true"].values, oof_df["y_pred"].values)),
        "oof_accuracy": float(accuracy_score(oof_df["y_true"].values, oof_df["y_pred"].values)),
        "oof_sensitivity": float(recall_score(oof_df["y_true"].values, oof_df["y_pred"].values, zero_division=0)),
        "oof_specificity": float(tn / (tn + fp) if (tn + fp) > 0 else 0.0),
        "oof_precision": float(precision_score(oof_df["y_true"].values, oof_df["y_pred"].values, zero_division=0)),
        "oof_f1": float(f1_score(oof_df["y_true"].values, oof_df["y_pred"].values, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

    return summary, fold_df, params_df, threshold_df, oof_df


def build_soft_voting_from_summaries(branch_dir: Path, branch_name: str, refit_metric: str, top_n: int = TOP_N_FOR_SOFT_VOTING):
    combo_dirs = [p for p in (branch_dir / branch_name).glob(f"*_{refit_metric}") if p.is_dir()]
    summaries = []
    for cdir in combo_dirs:
        oof_path = cdir / "oof_predictions.csv"
        fold_path = cdir / "fold_metrics.csv"
        if oof_path.exists() and fold_path.exists():
            oof_df = pd.read_csv(oof_path)
            fold_df = pd.read_csv(fold_path)
            # 使用外层测试表现做事后排序仅用于探索性总结；正式模型叙述时请注明 secondary exploratory ensemble
            summaries.append({
                "combo": cdir.name,
                "combo_dir": cdir,
                "mean_fold_auc": float(fold_df["auc"].mean()),
                "mean_fold_balanced_accuracy": float(fold_df["balanced_accuracy"].mean()),
            })
    if len(summaries) < 2:
        return None

    ranked = sorted(summaries, key=lambda d: (d["mean_fold_auc"], d["mean_fold_balanced_accuracy"]), reverse=True)[:top_n]
    oof_tables = []
    for item in ranked:
        tmp = pd.read_csv(item["combo_dir"] / "oof_predictions.csv")
        tmp = tmp[["sample_id", "fold", "y_true", "y_score"]].rename(columns={"y_score": f"score_{item['combo']}"})
        oof_tables.append(tmp)

    merged = oof_tables[0]
    for t in oof_tables[1:]:
        merged = merged.merge(t, on=["sample_id", "fold", "y_true"], how="inner")
    score_cols = [c for c in merged.columns if c.startswith("score_")]
    merged["y_score"] = merged[score_cols].mean(axis=1)

    # 采用全局 0.5 阈值，避免再引入额外复杂度；如果需要可后续加 fold-specific tuning
    merged["y_pred"] = (merged["y_score"] >= 0.5).astype(int)
    y_true = merged["y_true"].values
    y_pred = merged["y_pred"].values
    y_score = merged["y_score"].values
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    summary = {
        "branch": branch_name,
        "selector": "soft_voting",
        "classifier": "+".join([item["combo"] for item in ranked]),
        "refit_metric": refit_metric,
        "combo": f"soft_voting_top{len(ranked)}_{refit_metric}",
        "mean_fold_auc": float(np.nan),
        "sd_fold_auc": float(np.nan),
        "mean_fold_balanced_accuracy": float(np.nan),
        "sd_fold_balanced_accuracy": float(np.nan),
        "mean_fold_sensitivity": float(np.nan),
        "mean_fold_specificity": float(np.nan),
        "mean_inner_best_score": float(np.nan),
        "oof_auc": float(roc_auc_score(y_true, y_score)),
        "oof_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "oof_accuracy": float(accuracy_score(y_true, y_pred)),
        "oof_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "oof_specificity": float(tn / (tn + fp) if (tn + fp) > 0 else 0.0),
        "oof_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "oof_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    merged.to_csv(branch_dir / branch_name / f"soft_voting_top{len(ranked)}_{refit_metric}_oof_predictions.csv", index=False)
    ranked_for_json = [{**item, "combo_dir": str(item["combo_dir"])} for item in ranked]
    with open(branch_dir / branch_name / f"soft_voting_top{len(ranked)}_{refit_metric}_members.json", "w", encoding="utf-8") as f:
        json.dump(ranked_for_json, f, ensure_ascii=False, indent=2)
    return summary


def summarize_existing_combo(combo_dir: Path, branch_name: str, selector_name: str, clf_name: str, refit_metric: str):
    fold_path = combo_dir / "fold_metrics.csv"
    oof_path = combo_dir / "oof_predictions.csv"
    if not (fold_path.exists() and oof_path.exists()):
        return None
    fold_df = pd.read_csv(fold_path)
    oof_df = pd.read_csv(oof_path)
    if fold_df.empty or oof_df.empty:
        return None
    tn, fp, fn, tp = confusion_matrix(oof_df["y_true"].values, oof_df["y_pred"].values, labels=[0, 1]).ravel()
    summary = {
        "branch": branch_name,
        "selector": selector_name,
        "classifier": clf_name,
        "refit_metric": refit_metric,
        "combo": combo_dir.name,
        "mean_fold_auc": float(fold_df["auc"].mean()) if "auc" in fold_df.columns else float(np.nan),
        "sd_fold_auc": float(fold_df["auc"].std(ddof=1)) if "auc" in fold_df.columns else float(np.nan),
        "mean_fold_balanced_accuracy": float(fold_df["balanced_accuracy"].mean()) if "balanced_accuracy" in fold_df.columns else float(np.nan),
        "sd_fold_balanced_accuracy": float(fold_df["balanced_accuracy"].std(ddof=1)) if "balanced_accuracy" in fold_df.columns else float(np.nan),
        "mean_fold_sensitivity": float(fold_df["sensitivity"].mean()) if "sensitivity" in fold_df.columns else float(np.nan),
        "mean_fold_specificity": float(fold_df["specificity"].mean()) if "specificity" in fold_df.columns else float(np.nan),
        "mean_inner_best_score": float(np.nan),
        "oof_auc": float(roc_auc_score(oof_df["y_true"].values, oof_df["y_score"].values)),
        "oof_balanced_accuracy": float(balanced_accuracy_score(oof_df["y_true"].values, oof_df["y_pred"].values)),
        "oof_accuracy": float(accuracy_score(oof_df["y_true"].values, oof_df["y_pred"].values)),
        "oof_sensitivity": float(recall_score(oof_df["y_true"].values, oof_df["y_pred"].values, zero_division=0)),
        "oof_specificity": float(tn / (tn + fp) if (tn + fp) > 0 else 0.0),
        "oof_precision": float(precision_score(oof_df["y_true"].values, oof_df["y_pred"].values, zero_division=0)),
        "oof_f1": float(f1_score(oof_df["y_true"].values, oof_df["y_pred"].values, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    return summary


def main():
    save_dir = ensure_dir(SAVE_DIR)
    dl_df, clinical_df, y = load_inputs()
    y_bin = encode_binary_y(y, POSITIVE_LABEL)
    branches = build_branches(clinical_df)

    all_summaries = []
    branch_summary_rows = []

    for branch_name, branch_cfg in branches.items():
        print(f"\n==============================")
        print(f"Running branch: {branch_name}")
        print(f"Clinical cols: {branch_cfg.clinical_cols}")
        print(f"Add iron missing flags: {branch_cfg.add_iron_missing_flags}")
        print(f"k_grid: {branch_cfg.k_grid}")
        print(f"==============================")

        X_branch = build_branch_table(dl_df, clinical_df, branch_cfg)
        branch_dir = ensure_dir(save_dir / branch_name)
        pd.DataFrame({"feature_name": X_branch.columns}).to_csv(branch_dir / "feature_manifest.csv", index=False)

        for refit_metric in REFIT_METRICS:
            combo_summaries = []
            for selector_name in SELECTORS:
                for clf_name in CLASSIFIERS:
                    print(f"[{branch_name}] {selector_name}+{clf_name} | refit={refit_metric}")
                    summary, fold_df, params_df, threshold_df, oof_df = run_one_combo(
                        branch_name=branch_name,
                        X=X_branch,
                        y_bin=y_bin,
                        selector_name=selector_name,
                        clf_name=clf_name,
                        k_grid=branch_cfg.k_grid,
                        refit_metric=refit_metric,
                        out_dir=save_dir,
                    )
                    combo_summaries.append(summary)
                    all_summaries.append(summary)

            combo_summary_df = pd.DataFrame(combo_summaries).sort_values(
                ["oof_auc", "oof_balanced_accuracy", "oof_specificity"], ascending=[False, False, False]
            )
            combo_summary_df.to_csv(branch_dir / f"{branch_name}_{refit_metric}_all_combo_summary.csv", index=False)

            soft_summary = build_soft_voting_from_summaries(save_dir, branch_name, refit_metric, top_n=TOP_N_FOR_SOFT_VOTING)
            if soft_summary is not None:
                all_summaries.append(soft_summary)
                combo_summaries.append(soft_summary)
                pd.DataFrame(combo_summaries).sort_values(
                    ["oof_auc", "oof_balanced_accuracy", "oof_specificity"], ascending=[False, False, False]
                ).to_csv(branch_dir / f"{branch_name}_{refit_metric}_all_combo_summary_with_soft_voting.csv", index=False)

            best_row = pd.DataFrame(combo_summaries).sort_values(
                ["oof_auc", "oof_balanced_accuracy", "oof_specificity"], ascending=[False, False, False]
            ).iloc[0].to_dict()
            best_row["selected_as_best_under"] = refit_metric
            branch_summary_rows.append(best_row)

    master_df = pd.DataFrame(all_summaries).sort_values(
        ["oof_auc", "oof_balanced_accuracy", "oof_specificity"], ascending=[False, False, False]
    )
    master_df.to_csv(save_dir / "MASTER_dl_refinement_summary.csv", index=False)

    branch_df = pd.DataFrame(branch_summary_rows).sort_values(
        ["oof_auc", "oof_balanced_accuracy", "oof_specificity"], ascending=[False, False, False]
    )
    branch_df.to_csv(save_dir / "BEST_PER_BRANCH_AND_REFIT.csv", index=False)

    with open(save_dir / "README_run_notes.txt", "w", encoding="utf-8") as f:
        f.write(
            "DL refinement nested CV results\n"
            "- Primary purpose: secondary refinement analysis for the DL branch only.\n"
            "- Do not replace the original full three-group comparison in the manuscript.\n"
            "- Recommended manuscript role: secondary / exploratory refinement analysis.\n"
            "- Soft voting here is exploratory and based on top ranked single models.\n"
        )

    print("\nDone. Results saved to:", save_dir.resolve())
    print("Main summary:", (save_dir / "MASTER_dl_refinement_summary.csv").resolve())


if __name__ == "__main__":
    main()
