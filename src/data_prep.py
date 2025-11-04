from datasets import load_dataset
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import json

print("[INFO] Chargement du dataset IMDb...")
dataset = load_dataset("imdb")
Path("data/processed").mkdir(parents=True, exist_ok=True)

def dataset_to_df(split):
    texts = dataset[split]["text"]
    labels = dataset[split]["label"]
    df = pd.DataFrame({"text": texts, "label": labels})
    return df

train_df = dataset_to_df("train")
test_df = dataset_to_df("test")

val_df = train_df.sample(frac=0.2, random_state=42)
train_df = train_df.drop(val_df.index)

def save_jsonl(df, path):
    with open(path, "w", encoding="utf-8") as f:
        for _, row in tqdm(df.iterrows(), total=len(df)):
            json.dump(row.to_dict(), f, ensure_ascii=False)
            f.write("\n")

print("[INFO] Sauvegarde des splits...")
save_jsonl(train_df, "data/processed/train.jsonl")
save_jsonl(val_df, "data/processed/val.jsonl")
save_jsonl(test_df, "data/processed/test.jsonl")

print("[OK] Données prêtes dans data/processed/")
