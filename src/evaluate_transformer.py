import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline

OUT_DIR = Path("reports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = "data/processed_clean"
MODEL_DIR = "models/transformer"

def read_jsonl(path):
    rows=[]
    with open(path,"r",encoding="utf-8") as f:
        for line in f: rows.append(json.loads(line))
    return pd.DataFrame(rows)

def save_cm(y_true, y_pred, path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    df = pd.DataFrame(cm, index=["true_0","true_1"], columns=["pred_0","pred_1"])
    df.to_csv(path, index=True)

def plot_roc(y_true, y_score, path: Path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0,1],[0,1],"--")
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def plot_pr(y_true, y_score, path: Path):
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def main():
    # données test
    test_df = read_jsonl(Path(DATA_DIR)/"test.jsonl")
    texts = test_df["text"].tolist()
    y_true = test_df["label"].astype(int).to_numpy()

    # modèle
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    pipe = TextClassificationPipeline(model=mdl, tokenizer=tok, return_all_scores=False, device=-1)  # CPU

    # proba + préd
    # pipe retourne [{'label': 'POSITIVE', 'score': ...}, ...]
    out = pipe(texts, truncation=True, max_length=256, batch_size=32)
    labels = [o["label"] for o in out]
    scores_pos = np.array([o["score"] if o["label"]=="POSITIVE" else 1-o["score"] for o in out])
    y_pred = (scores_pos >= 0.5).astype(int)

    # métriques
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(y_true, scores_pos)
    except Exception:
        auc = float("nan")

    
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "metrics_transformer_test.md").write_text(
        "\n".join([
            "# Transformer (Test)",
            f"- Accuracy : **{acc:.4f}**",
            f"- ROC-AUC  : **{auc:.4f}**",
            f"- Precision: **{prec:.4f}**",
            f"- Recall   : **{rec:.4f}**",
            f"- F1-score : **{f1:.4f}**",
        ]),
        encoding="utf-8"
    )


    save_cm(y_true, y_pred, OUT_DIR/"confusion_transformer_test.csv")
    (OUT_DIR/"classification_report_transformer_test.txt").write_text(
        classification_report(y_true, y_pred, digits=4),
        encoding="utf-8"
    )
    plot_roc(y_true, scores_pos, OUT_DIR/"roc_transformer_test.png")
    plot_pr(y_true, scores_pos, OUT_DIR/"pr_transformer_test.png")

    # erreurs analysées (top 300 pour inspection)
    err = pd.DataFrame({
        "text": texts, "true": y_true, "pred": y_pred, "proba_pos": scores_pos
    })
    err = err[err["true"]!=err["pred"]].copy()
    # petit extrait pour le repo
    err.head(300).to_csv(OUT_DIR/"errors_transformer_head300.csv", index=False)

    print("[OK] Évaluation test écrite dans reports/:",
          "metrics_transformer_test.md, confusion_transformer_test.csv,",
          "classification_report_transformer_test.txt, roc_*.png, pr_*.png,",
          "errors_transformer_head300.csv")

if __name__ == "__main__":
    main()
