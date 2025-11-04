import argparse
import json
from pathlib import Path
from collections import Counter

import pandas as pd
from tqdm import tqdm
from bs4 import BeautifulSoup
from unidecode import unidecode

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

try:
    import spacy
    _HAS_SPACY = True
except ImportError:
    _HAS_SPACY = False


def strip_html(text: str) -> str:
    return BeautifulSoup(text, "html.parser").get_text(separator=" ")


def clean_text(
    text: str,
    strip_html_tags: bool = True,
    to_lower: bool = True,
    remove_accents: bool = False,
    remove_stop: bool = True,
    lemmatize: bool = False,
    lang: str = "en",
):
    if not isinstance(text, str):
        return ""

    if strip_html_tags:
        text = strip_html(text)

    if to_lower:
        text = text.lower().strip()

    # remove weird spacing
    text = " ".join(text.split())

    if remove_accents:
        text = unidecode(text)

    tokens = word_tokenize(text)

    if remove_stop:
        sw = set(stopwords.words("english" if lang == "en" else lang))
        tokens = [t for t in tokens if t.isalpha() and t not in sw]
    else:
        tokens = [t for t in tokens if t.isalpha()]

    if lemmatize:
        if not _HAS_SPACY:
            raise RuntimeError("spaCy non installé. Installez-le puis `python -m spacy download en_core_web_sm`.")
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(" ".join(tokens))
        tokens = [t.lemma_ for t in doc if t.lemma_.isalpha()]

    return " ".join(tokens)


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def write_jsonl(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(args):
    in_dir = Path(args.input).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = ["train", "val", "test"]
    global_stats = {}

    for split in splits:
        src = in_dir / f"{split}.jsonl"
        if not src.exists():
            print(f"[WARN] fichier manquant: {src} (split ignoré)")
            continue

        cleaned_rows = []
        lengths = []
        labels = []

        print(f"[INFO] Nettoyage split: {split}")
        for row in tqdm(read_jsonl(src)):
            text = row.get("text", "")
            label = int(row.get("label", 0))
            text_clean = clean_text(
                text,
                strip_html_tags=not args.keep_html,
                to_lower=True,
                remove_accents=args.remove_accents,
                remove_stop=not args.keep_stopwords,
                lemmatize=args.lemmatize,
                lang=args.lang,
            )
            cleaned_rows.append({"text": text_clean, "label": label})
            lengths.append(len(text_clean.split()))
            labels.append(label)

        # écrire le split nettoyé
        dst = out_dir / f"{split}.jsonl"
        write_jsonl(cleaned_rows, dst)
        print(f"[OK] Écrit → {dst}")

        # stats split
        df = pd.DataFrame({"length": lengths, "label": labels})
        stats = {
            "n_rows": len(df),
            "length_mean": float(df["length"].mean()) if len(df) else 0.0,
            "length_p10": float(df["length"].quantile(0.10)) if len(df) else 0.0,
            "length_p50": float(df["length"].median()) if len(df) else 0.0,
            "length_p90": float(df["length"].quantile(0.90)) if len(df) else 0.0,
            "label_counts": df["label"].value_counts().to_dict(),
        }
        global_stats[split] = stats

        # top tokens (approx) pour debug rapide
        token_counter = Counter()
        for r in cleaned_rows[: min(len(cleaned_rows), 5000)]:
            token_counter.update(r["text"].split())
        top_tokens = token_counter.most_common(20)
        global_stats[split]["top_tokens"] = top_tokens

    # export rapport EDA minimal
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    md = ["# EDA (rapide) – après nettoyage\n"]
    for split in global_stats:
        s = global_stats[split]
        md.append(f"## {split}")
        md.append(f"- lignes : **{s['n_rows']}**")
        md.append(f"- longueur moyenne (mots) : **{s['length_mean']:.1f}**")
        md.append(f"- p10 / p50 / p90 : **{s['length_p10']:.0f} / {s['length_p50']:.0f} / {s['length_p90']:.0f}**")
        md.append(f"- répartition labels : **{s['label_counts']}**")
        tt = ", ".join([f"{w}({c})" for w,c in s["top_tokens"]])
        md.append(f"- top tokens (≤5000 docs): {tt}")
        md.append("")
    (reports / "eda_stats.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[OK] Rapport EDA → reports/eda_stats.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/processed", help="dossier des jsonl bruts (train/val/test)")
    p.add_argument("--output", default="data/processed_clean", help="dossier de sortie jsonl nettoyés")
    p.add_argument("--lang", default="en", choices=["en","fr"], help="langue pour stopwords/lemmatisation")
    p.add_argument("--keep-html", action="store_true", help="ne pas retirer le HTML (défaut: retire)")
    p.add_argument("--keep-stopwords", action="store_true", help="ne pas retirer les stopwords")
    p.add_argument("--remove-accents", action="store_true", help="supprimer les accents")
    p.add_argument("--lemmatize", action="store_true", help="activer la lemmatisation (spaCy requis)")
    args = p.parse_args()
    main(args)
