from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)

def main():
    rep = Path("reports"); rep.mkdir(exist_ok=True)
    for split in ["train","val","test"]:
        p = Path("data/processed_clean") / f"{split}.jsonl"
        if not p.exists(): 
            print(f"[WARN] {p} absent, skip")
            continue
        df = read_jsonl(p)
        # Histogramme longueurs
        df["len"] = df["text"].str.split().apply(len)
        ax = df["len"].plot(kind="hist", bins=50, figsize=(6,3), title=f"Lengths ({split})")
        ax.set_xlabel("mots"); ax.figure.tight_layout()
        ax.figure.savefig(rep / f"len_hist_{split}.png", dpi=150)
        plt.close(ax.figure)
        # Répartition labels
        ax = df["label"].value_counts().sort_index().plot(kind="bar", rot=0, title=f"Labels ({split})", figsize=(5,3))
        ax.set_xlabel("label"); ax.set_ylabel("count"); ax.figure.tight_layout()
        ax.figure.savefig(rep / f"label_dist_{split}.png", dpi=150)
        plt.close(ax.figure)
    print("[OK] Figures → reports/len_hist_*.png, label_dist_*.png")

if __name__ == "__main__":
    main()
