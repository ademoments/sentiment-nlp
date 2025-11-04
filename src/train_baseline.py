import json
from pathlib import Path
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix
)
import joblib


@dataclass
class Config:
    input_dir: str = "data/processed_clean"  # train/val/test .jsonl (propres)
    model_dir: str = "models/baseline"
    reports_dir: str = "reports"
    max_features: int = 50000
    ngram_min: int = 1
    ngram_max: int = 2
    min_df: int = 2
    clf_C: float = 2.0              # régularisation de la LogReg
    clf_solver: str = "liblinear"   # "liblinear" OK pour textes ; "saga" aussi
    clf_max_iter: int = 2000
    class_weight: str | None = "balanced"  # gère léger déséquilibre


CFG = Config()


def read_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)

def save_confusion_csv(y_true, y_pred, path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    df = pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=True)

def ensure_dirs():
    Path(CFG.model_dir).mkdir(parents=True, exist_ok=True)
    Path(CFG.reports_dir).mkdir(parents=True, exist_ok=True)


def main():
    ensure_dirs()

    train_path = Path(CFG.input_dir) / "train.jsonl"
    val_path   = Path(CFG.input_dir) / "val.jsonl"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Fichiers manquants dans {CFG.input_dir} (train/val .jsonl)")

    print(f"[INFO] Chargement train/val depuis {CFG.input_dir}")
    df_train = read_jsonl(train_path)
    df_val   = read_jsonl(val_path)

    X_train, y_train = df_train["text"].tolist(), df_train["label"].astype(int).to_numpy()
    X_val,   y_val   = df_val["text"].tolist(),   df_val["label"].astype(int).to_numpy()

    print("[INFO] Construction du pipeline TF-IDF + LogisticRegression")
    pipe = Pipeline(steps=[
        ("tfidf", TfidfVectorizer(
            max_features=CFG.max_features,
            ngram_range=(CFG.ngram_min, CFG.ngram_max),
            min_df=CFG.min_df,
            lowercase=False,     # le texte est déjà en minuscules à l’étape 2
            strip_accents=None,
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            C=CFG.clf_C,
            solver=CFG.clf_solver,
            max_iter=CFG.clf_max_iter,
            class_weight=CFG.class_weight,
            n_jobs=None if CFG.clf_solver == "liblinear" else -1,
            random_state=42
        ))
    ])

    print("[INFO] Entraînement…")
    pipe.fit(X_train, y_train)

    print("[INFO] Évaluation sur validation…")
    y_val_pred = pipe.predict(X_val)
    # proba pour AUC
    try:
        y_val_proba = pipe.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, y_val_proba)
    except Exception:
        auc = float("nan")

    acc = accuracy_score(y_val, y_val_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_val, y_val_pred, average="binary", zero_division=0)

    print("\n[RESULTATS - Validation]")
    print(f"ACC={acc:.4f}  AUC={auc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}")

    # Sauvegardes
    model_path = Path(CFG.model_dir) / "pipeline.joblib"
    joblib.dump(pipe, model_path)
    print(f"[OK] Modèle sauvegardé → {model_path}")

    save_confusion_csv(y_val, y_val_pred, Path(CFG.reports_dir) / "confusion_baseline_val.csv")

    # mini rapport
    md = Path(CFG.reports_dir) / "metrics_baseline_val.md"
    md.write_text(
        "\n".join([
            "# Baseline (Validation)",
            "",
            f"- Accuracy : **{acc:.4f}**",
            f"- ROC-AUC  : **{auc:.4f}**",
            f"- Precision: **{prec:.4f}**",
            f"- Recall   : **{rec:.4f}**",
            f"- F1-score : **{f1:.4f}**",
            "",
            f"_Config_: `{asdict(CFG)}`"
        ]),
        encoding="utf-8"
    )
    print(f"[OK] Rapport → {md}")


if __name__ == "__main__":
    main()
