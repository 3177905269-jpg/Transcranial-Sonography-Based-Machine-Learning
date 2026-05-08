# -*- coding: utf-8 -*-
"""
Beautified SCI-style Figure 4 and Figure 5 for PD vs APS manuscript revision.
- Figure 4: dual-panel premium dot/errorbar chart
- Figure 5A: gradient confusion matrix with glossy highlight
- Figure 5B: gradient horizontal bars with glossy highlight and full feature labels
"""

from __future__ import annotations

import re
import textwrap
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.patches import Rectangle

BASE_DIR = Path(".").resolve()
OUTPUT_DIR = BASE_DIR / "paper_figures_beautified"
DPI = 600
POSITIVE_LABEL = "PD"
NEGATIVE_LABEL = "APS"
TOP_N_FEATURES = 10
SAVE_FORMATS = ("tiff", "pdf", "png")
FONT_FAMILY_CANDIDATES = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "Noto Sans CJK SC", "Arial", "DejaVu Sans"]

FIG4_WIDTH_IN = 10.2
FIG4_HEIGHT_IN = 5.6
FIG5_WIDTH_IN = 10.6
FIG5_HEIGHT_IN = 5.3

PALETTE = {
    "DL + clinical/lab": "#2E5BFF",
    "Radiomics + clinical/lab": "#17A2B8",
    "Conventional + clinical/lab": "#6F42C1",
    "DL-only": "#FF8A00",
    "Radiomics-only": "#F04E98",
    "Clinical-only": "#4CAF50",
}
GROUP_FILL = {
    "Multimodal": "#EEF4FF",
    "Single modality": "#FFF4E9",
}
MARKER_MAP = {
    "Multimodal": "o",
    "Single modality": "s",
}

@dataclass(frozen=True)
class FrozenModel:
    display_name: str
    short_name: str
    model_set: str
    result_family: str
    group_dir: str
    selector: str
    classifier: str

    @property
    def combo_prefix(self) -> str:
        return f"{self.group_dir}_{self.selector}_{self.classifier}"

FROZEN_MODELS: List[FrozenModel] = [
    FrozenModel("DL + clinical/lab", "DL + clinical/lab", "Multimodal", "multimodal", "ResNet50_features_Clinical_Lab", "rfe", "nb"),
    FrozenModel("Radiomics + clinical/lab", "Radiomics + clinical/lab", "Multimodal", "multimodal", "Handcrafted_Radiomics_features_Clinical_Lab", "rfe", "enet"),
    FrozenModel("Conventional + clinical/lab", "Conventional + clinical/lab", "Multimodal", "multimodal", "Conventional_TCS_measures_Clinical_Lab", "lasso", "rf"),
    FrozenModel("DL-only", "DL-only", "Single modality", "single", "dl_only", "lasso", "nb"),
    FrozenModel("Radiomics-only", "Radiomics-only", "Single modality", "single", "radiomics_only", "lasso", "enet"),
    FrozenModel("Clinical-only", "Clinical-only", "Single modality", "single", "clinical_only", "lasso", "rf"),
]
MAIN_MODEL = FROZEN_MODELS[0]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def choose_available_font(candidates: List[str]) -> str:
    for font_name in candidates:
        try:
            font_manager.findfont(font_name, fallback_to_default=False)
            return font_name
        except Exception:
            continue
    return "DejaVu Sans"


def set_style():
    chosen_font = choose_available_font(FONT_FAMILY_CANDIDATES)
    mpl.rcParams.update({
        "font.family": chosen_font,
        "font.sans-serif": [chosen_font] + FONT_FAMILY_CANDIDATES,
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "figure.titlesize": 12,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "axes.facecolor": "white",
        "figure.facecolor": "white",
    })


def find_existing_dir_or_unzip(base_dir: Path, expected_dir_name: str) -> Path:
    direct = base_dir / expected_dir_name
    if direct.exists() and direct.is_dir():
        return direct
    candidates = sorted([p for p in base_dir.glob(f"{expected_dir_name}*") if p.is_dir()])
    if candidates:
        return candidates[0]
    zip_candidates = sorted(base_dir.glob(f"{expected_dir_name}*.zip"))
    if not zip_candidates:
        raise FileNotFoundError(f"Cannot find directory or zip for {expected_dir_name}")
    with zipfile.ZipFile(zip_candidates[0], "r") as zf:
        zf.extractall(base_dir)
    if direct.exists() and direct.is_dir():
        return direct
    candidates = sorted([p for p in base_dir.glob(f"{expected_dir_name}*") if p.is_dir()])
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"Extracted but cannot find {expected_dir_name}")


def get_roots(base_dir: Path) -> Dict[str, Path]:
    return {
        "multimodal": find_existing_dir_or_unzip(base_dir, "nested_cv_results_enhanced"),
        "single": find_existing_dir_or_unzip(base_dir, "single_modality_nested_cv_resume_results"),
    }


def read_csv_safely(path: Path) -> pd.DataFrame:
    tried = []
    for enc in (None, "utf-8-sig", "utf-8", "gbk", "gb18030", "big5", "latin1"):
        try:
            if enc is None:
                return pd.read_csv(path)
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            tried.append((enc, str(e)))
    raise RuntimeError(f"Failed to read CSV {path}: {tried}")


def model_combo_dir(model: FrozenModel, roots: Dict[str, Path]) -> Path:
    root = roots[model.result_family]
    if model.result_family == "multimodal":
        return root / model.group_dir
    return root / model.group_dir / model.combo_prefix


def model_file_paths(model: FrozenModel, roots: Dict[str, Path]) -> Dict[str, Path]:
    cdir = model_combo_dir(model, roots)
    prefix = model.combo_prefix
    return {
        "fold_metrics": cdir / f"{prefix}_fold_metrics.csv",
        "oof_predictions": cdir / f"{prefix}_oof_predictions.csv",
        "selected_frequency": cdir / f"{prefix}_selected_feature_frequency.csv",
        "selected_by_fold": cdir / f"{prefix}_selected_features_by_fold.csv",
    }


def assert_required_files(model: FrozenModel, paths: Dict[str, Path]):
    required = ["fold_metrics", "oof_predictions"]
    missing = [k for k in required if not paths[k].exists()]
    if missing:
        raise FileNotFoundError(f"Missing files for {model.display_name}: {missing}")


def standardize_prediction_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower_map = {c.lower(): c for c in df.columns}
    rename = {}
    for target, possible in {
        "y_true": ["y_true", "y_true_binary", "y_true_raw", "true", "label", "actual"],
        "y_pred": ["y_pred", "y_pred_binary", "pred", "prediction", "pred_label"],
        "y_score": ["y_score", "proba", "prob", "score", "pred_prob", "probability"],
    }.items():
        for p in possible:
            if p in lower_map:
                rename[lower_map[p]] = target
                break
    df = df.rename(columns=rename)
    if "y_true" not in df.columns or "y_pred" not in df.columns:
        raise ValueError(f"OOF prediction file lacks y_true or y_pred: {df.columns.tolist()}")
    for c in ["y_true", "y_pred"]:
        vals = df[c].astype(str)
        df[c] = np.where(vals == POSITIVE_LABEL, 1, np.where(vals == NEGATIVE_LABEL, 0, pd.to_numeric(vals, errors="coerce")))
    df["y_true"] = pd.to_numeric(df["y_true"], errors="coerce").astype(int)
    df["y_pred"] = pd.to_numeric(df["y_pred"], errors="coerce").astype(int)
    return df


def binary_confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return tn, fp, fn, tp


def load_selected_feature_frequency(model: FrozenModel, roots: Dict[str, Path]) -> pd.DataFrame:
    paths = model_file_paths(model, roots)
    if paths["selected_frequency"].exists():
        freq = read_csv_safely(paths["selected_frequency"])
    elif paths["selected_by_fold"].exists():
        by_fold = read_csv_safely(paths["selected_by_fold"])
        fcol = next((c for c in by_fold.columns if "feature" in c.lower()), by_fold.columns[-1])
        freq = by_fold[fcol].astype(str).value_counts().rename_axis("feature").reset_index(name="selection_count")
    else:
        raise FileNotFoundError("No selected-feature file found for main model")

    cols_lower = {c.lower(): c for c in freq.columns}
    if "feature" not in cols_lower:
        cand = [c for c in freq.columns if "feature" in c.lower() or "name" in c.lower()]
        freq = freq.rename(columns={cand[0] if cand else freq.columns[0]: "feature"})
    else:
        freq = freq.rename(columns={cols_lower["feature"]: "feature"})
    if "selection_count" not in freq.columns:
        cand = [c for c in freq.columns if "count" in c.lower() or "freq" in c.lower()]
        if cand:
            freq = freq.rename(columns={cand[0]: "selection_count"})
        else:
            freq["selection_count"] = 1
    freq["feature"] = freq["feature"].astype(str)
    freq["selection_count"] = pd.to_numeric(freq["selection_count"], errors="coerce").fillna(0)
    freq["_order"] = np.arange(len(freq))
    freq = freq.sort_values(["selection_count", "_order"], ascending=[False, True]).drop(columns="_order").reset_index(drop=True)
    return freq


def pretty_feature_name(name: str) -> str:
    s = str(name).strip()
    translation = {
        "同型半胱氨酸": "Homocysteine",
        "尿酸": "Uric acid",
        "总铁结合力": "Total iron-binding capacity",
        "白蛋白": "Albumin",
        "病程": "Disease duration",
        "年龄": "Age",
        "性别": "Sex",
        "HY分期": "H&Y stage",
        "铁蛋白": "Ferritin",
        "铁": "Serum iron",
    }
    if s in translation:
        return translation[s]
    if re.fullmatch(r"feature_\d+", s):
        return s.replace("feature_", "DL feature ")
    return s


def wrap_label(s: str, width: int = 24) -> str:
    s = str(s)
    if len(s) <= width:
        return s
    return "\n".join(textwrap.wrap(s, width=width, break_long_words=False, break_on_hyphens=False))


def save_figure(fig: plt.Figure, out_stem: Path):
    ensure_dir(out_stem.parent)
    for fmt in SAVE_FORMATS:
        out = out_stem.with_suffix(f".{fmt}")
        if fmt in ("tif", "tiff"):
            fig.savefig(out, dpi=DPI, pil_kwargs={"compression": "tiff_lzw"}, facecolor="white")
        elif fmt == "png":
            fig.savefig(out, dpi=DPI, facecolor="white")
        else:
            fig.savefig(out, facecolor="white")
        print("[SAVED]", out)


def lighten_color(color: str, factor: float = 0.35):
    rgba = np.array(to_rgba(color))
    white = np.array([1, 1, 1, rgba[3]])
    out = rgba * (1 - factor) + white * factor
    out[3] = rgba[3]
    return tuple(out)


def darken_color(color: str, factor: float = 0.2):
    rgba = np.array(to_rgba(color))
    out = rgba.copy()
    out[:3] = out[:3] * (1 - factor)
    return tuple(out)


def gradient_rect(ax, x0, x1, y0, y1, color, alpha=1.0, zorder=1, orientation="horizontal", glossy=True):
    c_light = lighten_color(color, 0.60)
    c_main = to_rgba(color, alpha)
    c_dark = darken_color(color, 0.10)
    if orientation == "horizontal":
        arr = np.linspace(0, 1, 256).reshape(1, -1)
        cmap = LinearSegmentedColormap.from_list("grad_h", [c_light, c_main, c_dark])
    else:
        arr = np.linspace(0, 1, 256).reshape(-1, 1)
        cmap = LinearSegmentedColormap.from_list("grad_v", [c_light, c_main, c_dark])
    ax.imshow(arr, extent=[x0, x1, y0, y1], origin="lower", aspect="auto", cmap=cmap, interpolation="bicubic", zorder=zorder)
    ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, facecolor="none", edgecolor=darken_color(color, 0.18), linewidth=0.8, zorder=zorder+0.2, joinstyle="round"))
    if glossy:
        gloss = np.linspace(1.0, 0.0, 128).reshape(-1, 1)
        gloss_cmap = LinearSegmentedColormap.from_list("gloss", [(1,1,1,0.38), (1,1,1,0.0)])
        ax.imshow(gloss, extent=[x0, x1, y0 + 0.54*(y1-y0), y1], origin="lower", aspect="auto", cmap=gloss_cmap, interpolation="bicubic", zorder=zorder+0.1)


def build_figure4_data(roots: Dict[str, Path]) -> pd.DataFrame:
    rows = []
    for idx, model in enumerate(FROZEN_MODELS):
        paths = model_file_paths(model, roots)
        assert_required_files(model, paths)
        fold = read_csv_safely(paths["fold_metrics"])
        oof = standardize_prediction_columns(read_csv_safely(paths["oof_predictions"]))
        tn, fp, fn, tp = binary_confusion_counts(oof["y_true"], oof["y_pred"])
        rows.append({
            "model": model.display_name,
            "short_name": model.short_name,
            "model_set": model.model_set,
            "selector": "Elastic Net" if model.selector == "enet" else model.selector.upper(),
            "classifier": "Elastic Net" if model.classifier == "enet" else ("Naïve Bayes" if model.classifier == "nb" else model.classifier.upper()),
            "mean_auc": float(fold["auc"].mean()),
            "sd_auc": float(fold["auc"].std(ddof=1)),
            "mean_balanced_accuracy": float(fold["balanced_accuracy"].mean()),
            "sd_balanced_accuracy": float(fold["balanced_accuracy"].std(ddof=1)),
            "oof_tn": tn,
            "oof_fp": fp,
            "oof_fn": fn,
            "oof_tp": tp,
            "order": idx,
        })
    return pd.DataFrame(rows)




def short_method_label(selector: str, classifier: str) -> str:
    sel_map = {
        "RFE": "RFE",
        "LASSO": "LASSO",
        "TTEST": "t-test",
        "T-TEST": "t-test",
        "Elastic Net": "Elastic Net",
    }
    clf_map = {
        "Naïve Bayes": "NB",
        "NB": "NB",
        "RF": "RF",
        "SVM": "SVM",
        "Elastic Net": "Elastic Net",
    }
    s = sel_map.get(str(selector), str(selector))
    c = clf_map.get(str(classifier), str(classifier))
    return f"{s} + {c}"


def add_panel_badge(ax, label: str):
    ax.text(-0.10, 1.06, label, transform=ax.transAxes, fontsize=12.5, fontweight="bold",
            color="#202124", va="center", ha="center",
            bbox=dict(boxstyle="circle,pad=0.30", facecolor="#F3F6FB", edgecolor="#DCE5F2", linewidth=0.9))


def plot_figure4(perf: pd.DataFrame, out_dir: Path):
    df = perf.sort_values("order").copy()
    positions = np.arange(len(df))[::-1]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10.0, 5.2),
        sharey=True,
        gridspec_kw={"wspace": 0.14}
    )

    metric_panels = [
        {
            "ax": axes[0],
            "title": "AUC",
            "mean_col": "mean_auc",
            "sd_col": "sd_auc",
            "badge": "A",
        },
        {
            "ax": axes[1],
            "title": "Balanced accuracy",
            "mean_col": "mean_balanced_accuracy",
            "sd_col": "sd_balanced_accuracy",
            "badge": "B",
        },
    ]

    for panel in metric_panels:
        vals = df[panel["mean_col"]].values
        errs = df[panel["sd_col"]].values
        xmin = max(0.45, float(np.floor((np.min(vals - errs) - 0.02) * 100) / 100))
        xmax = min(0.99, float(np.ceil((np.max(vals + errs) + 0.09) * 100) / 100))
        panel["xlim"] = (xmin, xmax)

    for panel in metric_panels:
        ax = panel["ax"]
        xmin, xmax = panel["xlim"]

        for i, (_, row) in enumerate(df.iterrows()):
            yi = positions[i]
            # subtle row banding only, no crowding
            if i % 2 == 0:
                ax.axhspan(yi - 0.48, yi + 0.48, color="#F8FAFC", zorder=0)

            color = PALETTE[row["short_name"]]
            marker = MARKER_MAP[row["model_set"]]
            ax.errorbar(
                row[panel["mean_col"]], yi,
                xerr=row[panel["sd_col"]],
                fmt=marker,
                markersize=7.4,
                elinewidth=1.8,
                capsize=4,
                capthick=1.6,
                color=color,
                ecolor=color,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=1.0,
                zorder=4,
            )
            # compact numeric annotation kept inside axes to avoid clipping
            x_annot = xmax - 0.005
            ax.text(
                x_annot,
                yi,
                f"{row[panel['mean_col']]:.3f} ± {row[panel['sd_col']]:.3f}",
                va="center",
                ha="right",
                fontsize=7.6,
                color="#334155",
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
            )

        ax.set_xlim(xmin, xmax)
        ax.set_xlabel(panel["title"], labelpad=6)
        ax.set_title(panel["title"], fontsize=10.8, pad=8, color="#223047")
        add_panel_badge(ax, panel["badge"])
        ax.grid(axis="x", linestyle=(0, (3, 3)), color="#CBD5E1", linewidth=0.7, alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(positions)
    detailed_labels = [f"{row['short_name']}\n{short_method_label(row['selector'], row['classifier'])}" for _, row in df.iterrows()]
    axes[0].set_yticklabels(detailed_labels)
    for tick in axes[0].get_yticklabels():
        tick.set_color("#0F172A")
        tick.set_fontweight("semibold")
        tick.set_linespacing(1.35)
        tick.set_fontsize(7.9)
    axes[0].set_ylabel("")
    axes[1].tick_params(axis="y", left=False, labelleft=False)

    # small column header rather than a big axis label
    fig.text(0.040, 0.885, "Frozen models", fontsize=9.5, fontweight="bold", color="#0F172A")

    # compact shape legend only, preventing clutter
    shape_handles = [
        mpl.lines.Line2D([0], [0], marker='o', linestyle='None', markersize=6.2,
                         markerfacecolor='#64748B', markeredgecolor='white', markeredgewidth=0.9,
                         label='Multimodal'),
        mpl.lines.Line2D([0], [0], marker='s', linestyle='None', markersize=6.2,
                         markerfacecolor='#64748B', markeredgecolor='white', markeredgewidth=0.9,
                         label='Single modality'),
    ]
    axes[1].legend(handles=shape_handles, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.48, -0.14))

    fig.suptitle(
        "Figure 4. Comparison of overall performance across the six frozen model groups",
        y=0.98,
        fontsize=12.2,
        fontweight="bold",
        color="#172B4D",
    )
    fig.text(
        0.02, 0.02,
        "Points indicate mean values across outer cross-validation folds; horizontal error bars indicate SD.",
        fontsize=7.9,
        color="#475569",
    )
    fig.subplots_adjust(left=0.205, right=0.955, top=0.82, bottom=0.18)
    save_figure(fig, out_dir / "Figure4_model_comparison_beautified")
    plt.close(fig)


def plot_confusion_matrix_panel(ax: plt.Axes, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    tn, fp, fn, tp = binary_confusion_counts(y_true, y_pred)
    cm = np.array([[tn, fp], [fn, tp]], dtype=int)
    total = cm.sum()
    vmax = max(int(cm.max()), 1)
    cm_cmap = LinearSegmentedColormap.from_list(
        "cm_clean", ["#F4FBFB", "#CDEBE7", "#86C9C0", "#43A99C", "#167A6D"]
    )

    ax.set_xlim(-0.02, 2.02)
    ax.set_ylim(2.02, -0.02)
    ax.set_aspect("equal")

    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            color = cm_cmap(Normalize(vmin=0, vmax=vmax)(val))
            gradient_rect(ax, j, j + 1, i, i + 1, color, orientation="vertical", glossy=True, zorder=1)
            pct = 100 * val / total if total > 0 else 0
            label = [["TN", "FP"], ["FN", "TP"]][i][j]
            ax.text(j + 0.5, i + 0.30, label, ha="center", va="center", fontsize=10.8, fontweight="bold", color="#0F172A")
            ax.text(j + 0.5, i + 0.55, f"{val}", ha="center", va="center", fontsize=16.5, fontweight="bold", color="#0F172A")
            ax.text(j + 0.5, i + 0.80, f"{pct:.1f}%", ha="center", va="center", fontsize=8.8, color="#334155")

    ax.set_xticks([0.5, 1.5])
    ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels(["APS", "PD"], fontsize=9.0)
    ax.set_yticklabels(["APS", "PD"], fontsize=9.0)
    ax.set_xlabel("Predicted label", fontsize=9.2)
    ax.set_ylabel("True label", fontsize=9.2)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Confusion matrix", fontsize=10.5, pad=8, color="#223047")
    add_panel_badge(ax, "A")

    acc = (tn + tp) / total if total else np.nan
    bal_acc = ((tp / (tp + fn) if (tp + fn) else np.nan) + (tn / (tn + fp) if (tn + fp) else np.nan)) / 2
    ax.text(
        0.00, -0.18,
        f"OOF accuracy = {acc:.3f}      OOF balanced accuracy = {bal_acc:.3f}",
        transform=ax.transAxes,
        fontsize=7.8,
        color="#475569",
    )

    return pd.DataFrame(
        cm,
        index=[f"True {NEGATIVE_LABEL}", f"True {POSITIVE_LABEL}"],
        columns=[f"Predicted {NEGATIVE_LABEL}", f"Predicted {POSITIVE_LABEL}"],
    )


def plot_top_features_panel(ax: plt.Axes, freq: pd.DataFrame, n_folds: int, top_n: int = TOP_N_FEATURES) -> pd.DataFrame:
    top = freq.head(top_n).copy()
    top["feature_pretty"] = top["feature"].map(pretty_feature_name)
    top["feature_display"] = top["feature_pretty"].map(lambda s: wrap_label(s, width=22))
    top["selection_percent"] = 100 * top["selection_count"] / max(n_folds, 1)
    top_plot = top.iloc[::-1].copy()
    y = np.arange(len(top_plot))

    ax.set_xlim(0, 110)
    ax.set_ylim(-0.7, len(top_plot) - 0.3)

    for yi, (_, row) in enumerate(top_plot.iterrows()):
        val = row["selection_percent"]
        is_dl = str(row["feature"]).startswith("feature_")
        base_color = "#3F7FD1" if is_dl else "#DB9836"
        # background track
        ax.add_patch(Rectangle((0, yi - 0.32), 100, 0.64, facecolor="#F8FAFC", edgecolor="#E2E8F0", linewidth=0.7, zorder=0))
        if val > 0:
            gradient_rect(ax, 0, float(val), yi - 0.28, yi + 0.28, base_color, orientation="horizontal", glossy=True, zorder=2)
        ax.text(-1.8, yi, row["feature_display"], ha="right", va="center", fontsize=8.2, color="#0F172A", clip_on=False)
        ax.text(min(float(val) + 2.0, 107), yi, f"{int(row['selection_count'])}/{n_folds}", ha="left", va="center", fontsize=7.9, color="#334155")

    ax.set_yticks([])
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlabel("Selection frequency across outer folds (%)", fontsize=9.2)
    ax.set_title("Top selected features", fontsize=10.5, pad=8, color="#223047")
    add_panel_badge(ax, "B")
    ax.grid(axis="x", linestyle=(0, (3, 3)), color="#CBD5E1", linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_visible(False)

    handles = [
        mpl.patches.Patch(facecolor="#3F7FD1", edgecolor="none", label="DL-derived feature"),
        mpl.patches.Patch(facecolor="#DB9836", edgecolor="none", label="Clinical/laboratory variable"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(0.00, -0.17), ncol=2, fontsize=7.6)
    return top


def plot_figure5(roots: Dict[str, Path], out_dir: Path):
    paths = model_file_paths(MAIN_MODEL, roots)
    assert_required_files(MAIN_MODEL, paths)
    oof = standardize_prediction_columns(read_csv_safely(paths["oof_predictions"]))
    fold = read_csv_safely(paths["fold_metrics"])
    n_folds = int(fold["fold"].nunique()) if "fold" in fold.columns else int(len(fold))
    freq = load_selected_feature_frequency(MAIN_MODEL, roots)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10.4, 4.9),
        gridspec_kw={"width_ratios": [1.0, 1.90], "wspace": 0.58}
    )
    cm_df = plot_confusion_matrix_panel(axes[0], oof["y_true"].values, oof["y_pred"].values)
    top_df = plot_top_features_panel(axes[1], freq, n_folds, TOP_N_FEATURES)

    fig.suptitle(
        "Figure 5. Structured interpretation of the frozen main model (DL + clinical/lab; RFE + NB)",
        y=0.98,
        fontsize=12.2,
        fontweight="bold",
        color="#172B4D",
    )
    fig.text(
        0.02, 0.02,
        "Panel A shows the out-of-fold confusion matrix. Panel B shows the top 10 features ranked by selection frequency across outer folds.",
        fontsize=7.9,
        color="#475569",
    )
    fig.subplots_adjust(left=0.14, right=0.98, top=0.82, bottom=0.21)
    save_figure(fig, out_dir / "Figure5_main_model_interpretability_beautified")
    plt.close(fig)

    cm_df.to_csv(out_dir / "Figure5A_confusion_matrix_counts_beautified.csv", encoding="utf-8-sig")
    top_df.to_csv(out_dir / "Figure5B_top_selected_features_beautified.csv", index=False, encoding="utf-8-sig")


def main():
    set_style()
    out_dir = ensure_dir(OUTPUT_DIR)
    roots = get_roots(BASE_DIR)
    perf = build_figure4_data(roots)
    perf.to_csv(out_dir / "Figure4_model_performance_data_beautified.csv", index=False, encoding="utf-8-sig")
    plot_figure4(perf, out_dir)
    plot_figure5(roots, out_dir)
    print("DONE", out_dir)

if __name__ == "__main__":
    main()
