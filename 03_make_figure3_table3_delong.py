# -*- coding: utf-8 -*-
"""
Figure 3 + Table 3 for PD vs APS machine-learning manuscript
================================================================
Purpose
-------
1) Figure 3A: ROC comparison among multimodal models:
   - DL + clinical/lab
   - Radiomics + clinical/lab
   - Conventional + clinical/lab

2) Figure 3B: ROC comparison between the main model and key single-modality controls:
   - DL + clinical/lab
   - DL-only
   - Radiomics-only
   - Clinical-only

3) Table 3: paired DeLong comparisons using the same out-of-fold (OOF) predictions:
   Main model vs Radiomics + clinical/lab
   Main model vs Conventional + clinical/lab
   Main model vs DL-only
   Main model vs Clinical-only

Important
---------
- This script does NOT retrain models. It reads the saved OOF prediction files from your
  nested-CV result folders or ZIP archives.
- Positive class is PD (y_true_binary = 1), negative class is APS (y_true_binary = 0).
- DeLong tests are paired because predictions are aligned by sample_id.

How to use
----------
Put this script in the same folder as these result folders or ZIP files:
  nested_cv_results_enhanced/  or nested_cv_results_enhanced*.zip
  single_modality_nested_cv_resume_results/ or single_modality_nested_cv_resume_results*.zip
Then run:
  python pd_aps_figure3_table3_delong.py

Outputs
-------
  figure3_table3_outputs/Figure3_ROC_comparison.tiff
  figure3_table3_outputs/Figure3_ROC_comparison.pdf
  figure3_table3_outputs/Figure3_ROC_comparison.png
  figure3_table3_outputs/Table3_DeLong_comparisons.csv
  figure3_table3_outputs/Table3_DeLong_comparisons.xlsx
  figure3_table3_outputs/Selected_model_auc_summary.csv
  figure3_table3_outputs/Selected_model_oof_predictions_merged.csv
"""

from __future__ import annotations

import math
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import roc_auc_score, roc_curve


# =========================================================
# 0. User settings
# =========================================================
BASE_DIR = Path(".")  # 改成你的结果文件所在目录；例如 Path(r"C:\Users\Administrator\Desktop\修改代码")
OUTPUT_DIR = Path("figure3_table3_outputs")

RANDOM_STATE = 42
N_BOOT_AUC_CI = 500       # Bootstrap repetitions for AUC 95% CI
N_BOOT_ROC_BAND = 200     # Bootstrap repetitions for ROC confidence band
SHOW_ROC_CI_BAND = False    # 如图中太拥挤，可改为 False；图例仍保留 AUC 95% CI
POSITIVE_CLASS_NAME = "PD"
NEGATIVE_CLASS_NAME = "APS"

# 推荐最优模型来自“模型性能”文件；不要随意改，除非你重新冻结了模型。
MODEL_SPECS: Dict[str, Dict[str, str]] = {
    # Main multimodal models
    "DL + clinical/lab": {
        "role": "Main model",
        "rel_path": "nested_cv_results_enhanced/ResNet50_features_Clinical_Lab/"
                    "ResNet50_features_Clinical_Lab_rfe_nb_oof_predictions.csv",
        "zip_stem": "nested_cv_results_enhanced",
    },
    "Radiomics + clinical/lab": {
        "role": "Key multimodal comparator",
        "rel_path": "nested_cv_results_enhanced/Handcrafted_Radiomics_features_Clinical_Lab/"
                    "Handcrafted_Radiomics_features_Clinical_Lab_rfe_enet_oof_predictions.csv",
        "zip_stem": "nested_cv_results_enhanced",
    },
    "Conventional + clinical/lab": {
        "role": "Conventional TCS comparator",
        "rel_path": "nested_cv_results_enhanced/Conventional_TCS_measures_Clinical_Lab/"
                    "Conventional_TCS_measures_Clinical_Lab_lasso_rf_oof_predictions.csv",
        "zip_stem": "nested_cv_results_enhanced",
    },

    # Single-modality controls
    "DL-only": {
        "role": "Single-modality comparator",
        "rel_path": "single_modality_nested_cv_resume_results/dl_only/dl_only_lasso_nb/"
                    "dl_only_lasso_nb_oof_predictions.csv",
        "zip_stem": "single_modality_nested_cv_resume_results",
    },
    "Radiomics-only": {
        "role": "Single-modality comparator",
        "rel_path": "single_modality_nested_cv_resume_results/radiomics_only/radiomics_only_lasso_enet/"
                    "radiomics_only_lasso_enet_oof_predictions.csv",
        "zip_stem": "single_modality_nested_cv_resume_results",
    },
    "Clinical-only": {
        "role": "Clinical/lab baseline",
        "rel_path": "single_modality_nested_cv_resume_results/clinical_only/clinical_only_lasso_rf/"
                    "clinical_only_lasso_rf_oof_predictions.csv",
        "zip_stem": "single_modality_nested_cv_resume_results",
    },
}

FIGURE3A_MODELS = [
    "DL + clinical/lab",
    "Radiomics + clinical/lab",
    "Conventional + clinical/lab",
]

FIGURE3B_MODELS = [
    "DL + clinical/lab",
    "DL-only",
    "Clinical-only",
]

TABLE3_MAIN_MODEL = "DL + clinical/lab"
TABLE3_COMPARATORS = [
    "Radiomics + clinical/lab",
    "Conventional + clinical/lab",
    "DL-only",
    "Clinical-only",
]

# Colorblind-friendly palette (Okabe-Ito inspired), ensuring strong separation
# and consistent colors across both panels.
MODEL_COLORS = {
    "DL + clinical/lab": "#4C78A8",           # muted blue
    "Radiomics + clinical/lab": "#F58518",   # muted orange
    "Conventional + clinical/lab": "#54A24B",# muted green
    "DL-only": "#E45756",                    # muted red, reassigned from Radiomics-only for stronger separation in panel B
    "Radiomics-only": "#E45756",             # kept for completeness, although not shown in Figure 3B
    "Clinical-only": "#6B6B6B",              # dark gray
}

MODEL_LINESTYLES = {
    "DL + clinical/lab": "-",
    "Radiomics + clinical/lab": "-",
    "Conventional + clinical/lab": "-",
    "DL-only": "-",
    "Radiomics-only": "-",
    "Clinical-only": "-",
}

MODEL_DISPLAY_NAMES = {
    "DL + clinical/lab": "DL-derived TCS + clinical/laboratory",
    "Radiomics + clinical/lab": "Radiomics + clinical/laboratory",
    "Conventional + clinical/lab": "Conventional TCS + clinical/laboratory",
    "DL-only": "DL-derived TCS only",
    "Radiomics-only": "Radiomics only",
    "Clinical-only": "Clinical/laboratory only",
}


# =========================================================
# 1. File reading helpers
# =========================================================
def resolve_zip_file(base_dir: Path, zip_stem: str) -> Path | None:
    """Find zip file by exact name or by prefix, allowing names like stem(9).zip."""
    exact = base_dir / f"{zip_stem}.zip"
    if exact.exists():
        return exact

    candidates = sorted(base_dir.glob(f"{zip_stem}*.zip"))
    return candidates[0] if candidates else None


def read_csv_from_folder_or_zip(base_dir: Path, rel_path: str, zip_stem: str) -> pd.DataFrame:
    """Read a CSV either from an extracted result folder or directly from the ZIP archive."""
    direct_path = base_dir / rel_path
    if direct_path.exists():
        return pd.read_csv(direct_path)

    zip_path = resolve_zip_file(base_dir, zip_stem)
    if zip_path is not None:
        with zipfile.ZipFile(zip_path, "r") as zf:
            if rel_path in zf.namelist():
                with zf.open(rel_path) as f:
                    return pd.read_csv(f)

            # Fallback: same filename under any matching root path.
            target_name = Path(rel_path).name
            hits = [name for name in zf.namelist() if name.endswith("/" + target_name) or name == target_name]
            if len(hits) == 1:
                with zf.open(hits[0]) as f:
                    return pd.read_csv(f)
            if len(hits) > 1:
                raise FileNotFoundError(
                    f"Multiple files named {target_name} were found in {zip_path.name}. "
                    f"Please specify the exact rel_path. Hits: {hits[:5]}"
                )

    raise FileNotFoundError(
        "Cannot find OOF prediction file.\n"
        f"Tried folder path: {direct_path}\n"
        f"Tried ZIP stem: {zip_stem}*.zip in {base_dir.resolve()}\n"
        f"Expected internal path: {rel_path}"
    )


def load_one_model_oof(model_name: str, base_dir: Path = BASE_DIR) -> pd.DataFrame:
    spec = MODEL_SPECS[model_name]
    df = read_csv_from_folder_or_zip(base_dir, spec["rel_path"], spec["zip_stem"]).copy()

    required = {"sample_id", "y_true_binary", "y_score"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{model_name}: missing required columns: {missing}; columns={df.columns.tolist()}")

    out = df[["sample_id", "y_true_binary", "y_score"]].copy()
    out["sample_id"] = out["sample_id"].astype(str)
    out["y_true_binary"] = pd.to_numeric(out["y_true_binary"], errors="coerce").astype(int)
    out["y_score"] = pd.to_numeric(out["y_score"], errors="coerce")
    out = out.dropna(subset=["sample_id", "y_true_binary", "y_score"])
    out = out.drop_duplicates(subset=["sample_id"], keep="first")
    out = out.sort_values("sample_id").reset_index(drop=True)
    out = out.rename(columns={"y_score": model_name})
    return out


def merge_model_predictions(model_names: Iterable[str], base_dir: Path = BASE_DIR) -> pd.DataFrame:
    """Merge OOF probabilities by sample_id and keep only samples common to all models."""
    merged = None
    for model_name in model_names:
        df = load_one_model_oof(model_name, base_dir=base_dir)
        if merged is None:
            merged = df
        else:
            merged = merged.merge(
                df,
                on=["sample_id", "y_true_binary"],
                how="inner",
                validate="one_to_one",
            )
    assert merged is not None
    merged = merged.sort_values("sample_id").reset_index(drop=True)

    n_pos = int(merged["y_true_binary"].sum())
    n_neg = int((1 - merged["y_true_binary"]).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Merged data must contain both positive and negative classes.")
    return merged


# =========================================================
# 2. DeLong test implementation
#    Adapted from the standard fast DeLong algorithm for paired ROC AUC comparison.
# =========================================================
def compute_midrank(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks_sorted = np.zeros(n, dtype=float)

    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        # 1-based midrank: average rank from i+1 to j
        midranks_sorted[i:j] = 0.5 * (i + 1 + j)
        i = j

    midranks = np.empty(n, dtype=float)
    midranks[order] = midranks_sorted
    return midranks


def fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fast DeLong covariance for one or more classifiers.

    predictions_sorted_transposed shape: [n_classifiers, n_examples],
    with positive examples first, then negative examples.
    """
    m = int(label_1_count)
    n = predictions_sorted_transposed.shape[1] - m
    if m <= 0 or n <= 0:
        raise ValueError("DeLong test requires both positive and negative samples.")

    pos_preds = predictions_sorted_transposed[:, :m]
    neg_preds = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)

    for r in range(k):
        tx[r, :] = compute_midrank(pos_preds[r, :])
        ty[r, :] = compute_midrank(neg_preds[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def delong_roc_test(y_true: np.ndarray, pred_ref: np.ndarray, pred_cmp: np.ndarray) -> Dict[str, float]:
    """Paired two-sided DeLong test for two correlated ROC AUCs."""
    y_true = np.asarray(y_true, dtype=int)
    pred_ref = np.asarray(pred_ref, dtype=float)
    pred_cmp = np.asarray(pred_cmp, dtype=float)

    order = np.argsort(-y_true)  # positives first
    y_sorted = y_true[order]
    preds = np.vstack([pred_ref, pred_cmp])[:, order]
    label_1_count = int(y_sorted.sum())

    aucs, cov = fast_delong(preds, label_1_count)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    var = max(float(var), 1e-12)
    z = diff / math.sqrt(var)
    p = 2.0 * stats.norm.sf(abs(z))

    return {
        "auc_reference": float(aucs[0]),
        "auc_comparator": float(aucs[1]),
        "delta_auc": float(diff),
        "z": float(z),
        "p_value": float(p),
        "variance_delta": float(var),
    }


# =========================================================
# 3. Bootstrap CI helpers
# =========================================================
def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = N_BOOT_AUC_CI,
    random_state: int = RANDOM_STATE,
) -> Tuple[float, float]:
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    aucs: List[float] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y_true[idx], y_score[idx])))

    if len(aucs) == 0:
        return float("nan"), float("nan")
    return tuple(np.percentile(aucs, [2.5, 97.5]).astype(float))


def bootstrap_roc_band(
    y_true: np.ndarray,
    y_score: np.ndarray,
    fpr_grid: np.ndarray,
    n_boot: int = N_BOOT_ROC_BAND,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    tprs: List[np.ndarray] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        fpr_b, tpr_b, _ = roc_curve(y_true[idx], y_score[idx])
        interp_tpr = np.interp(fpr_grid, fpr_b, tpr_b)
        interp_tpr[0] = 0.0
        interp_tpr[-1] = 1.0
        tprs.append(interp_tpr)

    if len(tprs) == 0:
        return np.full_like(fpr_grid, np.nan), np.full_like(fpr_grid, np.nan)
    arr = np.vstack(tprs)
    lower = np.percentile(arr, 2.5, axis=0)
    upper = np.percentile(arr, 97.5, axis=0)
    return lower, upper


def p_to_stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def fmt_auc_ci(auc_value: float, ci_low: float, ci_high: float) -> str:
    return f"{auc_value:.3f} ({ci_low:.3f}–{ci_high:.3f})"


# =========================================================
# 4. Plotting
# =========================================================
def configure_matplotlib() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 5.8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_roc_panel(
    ax: plt.Axes,
    merged: pd.DataFrame,
    model_names: List[str],
    panel_label: str,
    panel_title: str,
    auc_ci_cache: Dict[str, Tuple[float, float, float]],
) -> None:
    y_true = merged["y_true_binary"].to_numpy(dtype=int)
    fpr_grid = np.linspace(0, 1, 201)

    for i, model_name in enumerate(model_names):
        y_score = merged[model_name].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc_value = sk_auc(fpr, tpr)

        # Use cached model-specific AUC CI if available; otherwise compute on this panel's common samples.
        if model_name in auc_ci_cache:
            _, ci_low, ci_high = auc_ci_cache[model_name]
        else:
            ci_low, ci_high = bootstrap_auc_ci(
                y_true, y_score, n_boot=N_BOOT_AUC_CI, random_state=RANDOM_STATE + 97 * (i + 1)
            )

        color = MODEL_COLORS.get(model_name, None)
        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        label = f"{display_name} (AUC {auc_value:.3f}, 95% CI {ci_low:.3f}–{ci_high:.3f})"
        ax.plot(
            fpr, tpr, lw=1.35, color=color,
            linestyle=MODEL_LINESTYLES.get(model_name, "-"),
            label=label,
        )

        if SHOW_ROC_CI_BAND:
            low_band, high_band = bootstrap_roc_band(
                y_true, y_score, fpr_grid, n_boot=N_BOOT_ROC_BAND, random_state=RANDOM_STATE + 1009 * (i + 1)
            )
            ax.fill_between(fpr_grid, low_band, high_band, color=color, alpha=0.08, linewidth=0)

    ax.plot([0, 1], [0, 1], linestyle="--", color="0.65", lw=1.0)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(panel_title, loc="center", pad=8, fontweight="bold", fontsize=9.5)
    panel_x = -0.10 if panel_label == "A" else -0.14
    ax.text(panel_x, 1.05, panel_label, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")
    ax.legend(loc="lower right", bbox_to_anchor=(1.04, 0.02), frameon=True, framealpha=0.96, edgecolor="0.82", handlelength=1.7, borderpad=0.45, labelspacing=0.30)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.set_aspect("equal", adjustable="box")


def make_figure3(base_dir: Path, output_dir: Path) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float, float]]]:
    configure_matplotlib()

    all_models = list(dict.fromkeys(FIGURE3A_MODELS + FIGURE3B_MODELS + [TABLE3_MAIN_MODEL] + TABLE3_COMPARATORS))
    merged_all = merge_model_predictions(all_models, base_dir=base_dir)

    # Model-level AUC summary on the common sample set across all selected models.
    y_true_all = merged_all["y_true_binary"].to_numpy(dtype=int)
    auc_ci_cache: Dict[str, Tuple[float, float, float]] = {}
    summary_rows = []
    for i, model_name in enumerate(all_models):
        y_score = merged_all[model_name].to_numpy(dtype=float)
        auc_value = float(roc_auc_score(y_true_all, y_score))
        ci_low, ci_high = bootstrap_auc_ci(
            y_true_all, y_score, n_boot=N_BOOT_AUC_CI, random_state=RANDOM_STATE + 17 * (i + 1)
        )
        auc_ci_cache[model_name] = (auc_value, ci_low, ci_high)
        summary_rows.append({
            "Model": model_name,
            "Role": MODEL_SPECS[model_name]["role"],
            "N": len(merged_all),
            "Positive class": POSITIVE_CLASS_NAME,
            "AUC": auc_value,
            "AUC 95% CI lower": ci_low,
            "AUC 95% CI upper": ci_high,
            "AUC (95% CI)": fmt_auc_ci(auc_value, ci_low, ci_high),
        })
    auc_summary = pd.DataFrame(summary_rows)

    # Panel-specific merged data; this is safer if a future model has missing predictions.
    merged_a = merge_model_predictions(FIGURE3A_MODELS, base_dir=base_dir)
    merged_b = merge_model_predictions(FIGURE3B_MODELS, base_dir=base_dir)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), constrained_layout=True)
    plot_roc_panel(
        axes[0], merged_a, FIGURE3A_MODELS,
        panel_label="A",
        panel_title="Comparison of multimodal models",
        auc_ci_cache=auc_ci_cache,
    )
    plot_roc_panel(
        axes[1], merged_b, FIGURE3B_MODELS,
        panel_label="B",
        panel_title="Comparison of the main model and single-modality models",
        auc_ci_cache=auc_ci_cache,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "Figure3_ROC_comparison.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "Figure3_ROC_comparison.png", dpi=600, bbox_inches="tight")
    try:
        fig.savefig(
            output_dir / "Figure3_ROC_comparison.tiff",
            dpi=600,
            bbox_inches="tight",
            pil_kwargs={"compression": "tiff_lzw"},
        )
    except TypeError:
        # Older matplotlib fallback: uncompressed TIFF
        fig.savefig(output_dir / "Figure3_ROC_comparison.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)

    merged_all.to_csv(output_dir / "Selected_model_oof_predictions_merged.csv", index=False, encoding="utf-8-sig")
    auc_summary.to_csv(output_dir / "Selected_model_auc_summary.csv", index=False, encoding="utf-8-sig")
    return auc_summary, auc_ci_cache


# =========================================================
# 5. Table 3 DeLong comparisons
# =========================================================
def make_table3(base_dir: Path, output_dir: Path, auc_ci_cache: Dict[str, Tuple[float, float, float]] | None = None) -> pd.DataFrame:
    rows = []

    for comparator in TABLE3_COMPARATORS:
        pair_models = [TABLE3_MAIN_MODEL, comparator]
        merged = merge_model_predictions(pair_models, base_dir=base_dir)
        y_true = merged["y_true_binary"].to_numpy(dtype=int)
        y_ref = merged[TABLE3_MAIN_MODEL].to_numpy(dtype=float)
        y_cmp = merged[comparator].to_numpy(dtype=float)

        d = delong_roc_test(y_true, y_ref, y_cmp)

        if auc_ci_cache and TABLE3_MAIN_MODEL in auc_ci_cache:
            ref_auc, ref_low, ref_high = auc_ci_cache[TABLE3_MAIN_MODEL]
        else:
            ref_auc = float(roc_auc_score(y_true, y_ref))
            ref_low, ref_high = bootstrap_auc_ci(y_true, y_ref, random_state=RANDOM_STATE + 11)

        if auc_ci_cache and comparator in auc_ci_cache:
            cmp_auc, cmp_low, cmp_high = auc_ci_cache[comparator]
        else:
            cmp_auc = float(roc_auc_score(y_true, y_cmp))
            cmp_low, cmp_high = bootstrap_auc_ci(y_true, y_cmp, random_state=RANDOM_STATE + 13)

        rows.append({
            "Reference model": TABLE3_MAIN_MODEL,
            "Comparator model": comparator,
            "N": len(merged),
            "Reference AUC (95% CI)": fmt_auc_ci(ref_auc, ref_low, ref_high),
            "Comparator AUC (95% CI)": fmt_auc_ci(cmp_auc, cmp_low, cmp_high),
            "Delta AUC": d["delta_auc"],
            "DeLong z": d["z"],
            "P value": d["p_value"],
            "P value formatted": fmt_p(d["p_value"]),
            "Significance": p_to_stars(d["p_value"]),
        })

    table3 = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    table3.to_csv(output_dir / "Table3_DeLong_comparisons.csv", index=False, encoding="utf-8-sig")
    try:
        table3.to_excel(output_dir / "Table3_DeLong_comparisons.xlsx", index=False)
    except Exception as e:
        print(f"[Warning] Failed to save Excel file: {e}")
    return table3


# =========================================================
# 6. Main
# =========================================================
def main() -> None:
    base_dir = BASE_DIR.resolve()
    output_dir = (BASE_DIR / OUTPUT_DIR).resolve()

    print("=" * 70)
    print("Generating Figure 3 and Table 3 from OOF predictions")
    print(f"Base directory : {base_dir}")
    print(f"Output directory: {output_dir}")
    print("=" * 70)

    # Basic file availability check.
    for name, spec in MODEL_SPECS.items():
        print(f"[Model] {name}")
        print(f"        {spec['rel_path']}")

    auc_summary, auc_ci_cache = make_figure3(base_dir=base_dir, output_dir=output_dir)
    table3 = make_table3(base_dir=base_dir, output_dir=output_dir, auc_ci_cache=auc_ci_cache)

    print("\nSelected model AUC summary:")
    print(auc_summary[["Model", "N", "AUC (95% CI)"]].to_string(index=False))

    print("\nTable 3 DeLong comparisons:")
    display_cols = [
        "Reference model", "Comparator model", "N",
        "Reference AUC (95% CI)", "Comparator AUC (95% CI)",
        "Delta AUC", "DeLong z", "P value formatted", "Significance",
    ]
    print(table3[display_cols].to_string(index=False))

    print("\nDone. Files saved to:")
    for f in sorted(output_dir.glob("*")):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
