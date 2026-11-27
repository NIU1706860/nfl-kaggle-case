from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def set_plot_style():
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({
        "figure.dpi": 115,
        "savefig.dpi": 170,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
    })


def make_preprocessor(num_cols, bin_cols, scale_numeric=True, add_missing_indicator=True):
    # Imputació i escalat sempre dins del Pipeline per evitar data leakage
    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=add_missing_indicator))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    bin_steps = [("imputer", SimpleImputer(strategy="most_frequent"))]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("bin", Pipeline(bin_steps), bin_cols),
        ],
        remainder="drop",
    )


def compute_temporal_weights(seasons, half_life=15.0):
    # Dona més pes a temporades recents perquè el model s'adapti al joc actual
    seasons = np.asarray(seasons, dtype=float)
    return 0.5 ** ((seasons.max() - seasons) / half_life)


def compute_classification_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
        "PR-AUC": float(average_precision_score(y_true, y_prob)),
        "Log-Loss": float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))),
        "Brier": float(brier_score_loss(y_true, y_prob)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred)),
    }


def evaluate_cv_model(estimator, X, y, cv_splits, seasons=None, half_life=None):
    fold_rows = []
    oof_indices = []
    oof_probs = []

    for fold_num, (tr_idx, va_idx) in enumerate(cv_splits, start=1):
        model = clone(estimator)
        if half_life is not None and seasons is not None:
            w = compute_temporal_weights(seasons[tr_idx], half_life=half_life)
            model.fit(X.iloc[tr_idx], y.iloc[tr_idx], clf__sample_weight=w)
        else:
            model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        probs = model.predict_proba(X.iloc[va_idx])[:, 1]

        metrics = compute_classification_metrics(y.iloc[va_idx].values, probs)
        metrics["Fold"] = fold_num
        fold_rows.append(metrics)
        oof_indices.append(va_idx)
        oof_probs.append(probs)

    fold_df = pd.DataFrame(fold_rows)
    summary = {}
    for col in ["ROC-AUC", "PR-AUC", "Log-Loss", "Brier", "Accuracy", "F1"]:
        summary[f"{col}_mean"] = float(fold_df[col].mean())
        summary[f"{col}_std"] = float(fold_df[col].std(ddof=1))

    return summary, fold_df, np.concatenate(oof_indices), np.concatenate(oof_probs)


def save_fig(fig, filename, figures_dir="../figures"):
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    fig.savefig(out_path, bbox_inches="tight", dpi=170)
    return out_path
