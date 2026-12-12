from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medimg_exp.config import ensure_dir, output_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 4: radiomics prediction models.")
    parser.add_argument("--dataset-xlsx", type=Path, default=Path("dataset.xlsx"))
    parser.add_argument("--sheet-name", default="Sheet1")
    parser.add_argument("--features", type=Path, default=output_root() / "experiment3" / "cohort_radiomics_features.csv")
    parser.add_argument("--labels", type=Path, default=Path("data") / "labels.csv")
    parser.add_argument("--output-dir", type=Path, default=output_root() / "experiment4")
    parser.add_argument("--allow-proxy-labels", action="store_true")
    return parser.parse_args()


TARGET_COLUMNS = {"Mammaprint_type", "GHI_RS_Score"}


def numeric_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    numeric = df.select_dtypes(include=[np.number]).copy()
    drop_cols = [
        col
        for col in numeric.columns
        if col in TARGET_COLUMNS or col.lower().startswith("diagnostics_")
    ]
    numeric = numeric.drop(columns=drop_cols, errors="ignore")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.dropna(axis=1, how="all")
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    feature_cols = list(numeric.columns)
    return numeric, feature_cols


def load_teacher_dataset(path: Path, sheet_name: str) -> tuple[pd.DataFrame, str]:
    df = pd.read_excel(path, sheet_name=sheet_name)
    missing = TARGET_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"{path} sheet {sheet_name!r} is missing columns: {sorted(missing)}")

    subject_col = "Subject ID" if "Subject ID" in df.columns else df.columns[0]
    df = df.rename(columns={subject_col: "Subject ID"})
    df["Subject ID"] = df["Subject ID"].astype(str).str.replace("_", "-", regex=False)
    df = df.dropna(subset=["Mammaprint_type", "GHI_RS_Score"]).copy()
    df["GHI_RS_Score"] = pd.to_numeric(df["GHI_RS_Score"], errors="coerce")
    df = df.dropna(subset=["GHI_RS_Score"])
    return df, f"teacher_excel:{path.name}:{sheet_name}"


def create_proxy_labels(features: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    numeric, _ = numeric_feature_matrix(features)
    if len(numeric) < 5:
        raise RuntimeError("At least 5 feature rows are needed for 5-fold proxy-label CV.")

    volume_col = next((c for c in numeric.columns if c.endswith("shape_VoxelVolume")), numeric.columns[0])
    entropy_col = next((c for c in numeric.columns if c.endswith("firstorder_Entropy")), numeric.columns[min(1, len(numeric.columns) - 1)])
    mean_col = next((c for c in numeric.columns if c.endswith("firstorder_Mean")), numeric.columns[min(2, len(numeric.columns) - 1)])

    volume_rank = numeric[volume_col].rank(pct=True)
    entropy_rank = numeric[entropy_col].rank(pct=True)
    mean_rank = numeric[mean_col].rank(pct=True)
    risk_score = (0.45 * volume_rank + 0.35 * entropy_rank + 0.20 * mean_rank) * 100

    labels = pd.DataFrame(
        {
            "Subject ID": features["Subject ID"],
            "Mammaprint_type": np.where(risk_score >= risk_score.median(), "High", "Low"),
            "GHI_RS_Score": risk_score.round(2),
            "label_source": "proxy_generated_from_radiomics_for_pipeline_demo",
        }
    )
    labels.to_csv(out_dir / "proxy_labels.csv", index=False)
    return labels


def load_or_create_labels(features: pd.DataFrame, labels_path: Path, out_dir: Path, allow_proxy: bool) -> tuple[pd.DataFrame, str]:
    if labels_path.exists():
        labels = pd.read_csv(labels_path)
        return labels, "real_labels_csv"
    if allow_proxy:
        return create_proxy_labels(features, out_dir), "proxy_labels"
    missing = out_dir / "missing_labels_report.md"
    missing.write_text(
        "# Missing Labels\n\n"
        "The local workbook does not contain the required target labels. "
        "Place a `data/labels.csv` file with columns "
        "`Subject ID,Mammaprint_type,GHI_RS_Score` and rerun this script.\n",
        encoding="utf-8",
    )
    raise FileNotFoundError(f"Missing labels file: {labels_path}")


def train_mammaprint_model(X: pd.DataFrame, y: pd.Series, out_dir: Path) -> dict[str, object]:
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y.astype(str))
    class_counts = pd.Series(y_enc).value_counts()
    if len(class_counts) < 2 or class_counts.min() < 5:
        raise RuntimeError("Mammaprint_type needs at least 5 samples per class for 5-fold CV.")

    k = min(10, X.shape[1])
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("select", SelectKBest(score_func=f_classif, k=k)),
            (
                "clf",
                LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42),
            ),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(model, X, y_enc, cv=cv)
    pred_labels = encoder.inverse_transform(y_pred)

    fig, ax = plt.subplots(figsize=(5, 5), dpi=160)
    ConfusionMatrixDisplay.from_predictions(y.astype(str), pred_labels, ax=ax, colorbar=False)
    ax.set_title("Mammaprint_type 5-fold CV")
    fig.tight_layout()
    fig.savefig(out_dir / "mammaprint_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(
        {
            "Subject ID": X.index,
            "true_Mammaprint_type": y.astype(str).values,
            "predicted_Mammaprint_type": pred_labels,
        }
    ).to_csv(out_dir / "mammaprint_predictions.csv", index=False)

    return {
        "model": "LogisticRegression",
        "cv_folds": 5,
        "accuracy": float(accuracy_score(y.astype(str), pred_labels)),
        "balanced_accuracy": float(balanced_accuracy_score(y.astype(str), pred_labels)),
        "classes": list(encoder.classes_),
        "selected_feature_count": k,
    }


def train_ghi_model(X: pd.DataFrame, y: pd.Series, out_dir: Path) -> dict[str, object]:
    if len(X) < 5:
        raise RuntimeError("GHI_RS_Score needs at least 5 samples for 5-fold CV.")
    k = min(10, X.shape[1])
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("select", SelectKBest(score_func=f_regression, k=k)),
            ("svr", SVR(kernel="linear", C=1.0)),
        ]
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(model, X, y.astype(float), cv=cv)

    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=160)
    ax.scatter(y, y_pred, s=45)
    lims = [min(float(np.min(y)), float(np.min(y_pred))), max(float(np.max(y)), float(np.max(y_pred)))]
    ax.plot(lims, lims, color="black", linewidth=1)
    ax.set_xlabel("True GHI_RS_Score")
    ax.set_ylabel("Predicted GHI_RS_Score")
    ax.set_title("GHI_RS_Score 5-fold CV")
    fig.tight_layout()
    fig.savefig(out_dir / "ghi_rs_score_predictions.png", bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(
        {
            "Subject ID": X.index,
            "true_GHI_RS_Score": y.astype(float).values,
            "predicted_GHI_RS_Score": y_pred,
        }
    ).to_csv(out_dir / "ghi_rs_score_predictions.csv", index=False)

    return {
        "model": "LinearSVR",
        "cv_folds": 5,
        "mae": float(mean_absolute_error(y, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
        "r2": float(r2_score(y, y_pred)),
        "selected_feature_count": k,
    }


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    if args.dataset_xlsx.exists():
        merged, label_source = load_teacher_dataset(args.dataset_xlsx, args.sheet_name)
    else:
        if not args.features.exists():
            raise FileNotFoundError(f"Missing radiomics feature table: {args.features}")
        features = pd.read_csv(args.features)
        labels, label_source = load_or_create_labels(features, args.labels, out_dir, args.allow_proxy_labels)
        merged = features.merge(labels, on="Subject ID", how="inner")
        if merged.empty:
            raise RuntimeError("No overlapping Subject ID values between features and labels.")

    X_all, feature_cols = numeric_feature_matrix(merged)
    X_all.index = merged["Subject ID"]
    metrics = {
        "experiment": 4,
        "label_source": label_source,
        "sample_count": int(len(merged)),
        "feature_count": int(len(feature_cols)),
        "mammaprint_class_counts": {
            str(k): int(v) for k, v in merged["Mammaprint_type"].value_counts().items()
        },
        "ghi_rs_score_summary": {
            "min": float(merged["GHI_RS_Score"].min()),
            "mean": float(merged["GHI_RS_Score"].mean()),
            "median": float(merged["GHI_RS_Score"].median()),
            "max": float(merged["GHI_RS_Score"].max()),
        },
    }
    metrics["Mammaprint_type"] = train_mammaprint_model(X_all, merged["Mammaprint_type"], out_dir)
    metrics["GHI_RS_Score"] = train_ghi_model(X_all, merged["GHI_RS_Score"], out_dir)

    (out_dir / "experiment4_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
