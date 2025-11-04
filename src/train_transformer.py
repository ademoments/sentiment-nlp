
import os
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, Trainer
)
from transformers.training_args import TrainingArguments  # import explicite et robuste
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score


@dataclass
class CFG:
    model_name: str = "distilbert-base-uncased"
    max_length: int = 128         
    train_files: str = "data/processed_clean/train.jsonl"
    val_files: str = "data/processed_clean/val.jsonl"
    test_files: str = "data/processed_clean/test.jsonl"
    out_dir: str = "models/transformer"
    seed: int = 42
    epochs: int = 1               
    train_bs: int = 8             
    eval_bs: int = 16
    lr: float = 5e-5
    weight_decay: float = 0.01


def build_datasets():
    data_files = {
        "train": CFG.train_files,
        "validation": CFG.val_files,
        "test": CFG.test_files
    }
    raw = load_dataset("json", data_files=data_files)

    tokenizer = AutoTokenizer.from_pretrained(CFG.model_name, use_fast=True)

    def tok_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=CFG.max_length
        )

    tokenized = raw.map(tok_fn, batched=True, remove_columns=["text"])
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(type="torch")

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    return raw, tokenized, tokenizer, collator


def compute_metrics(eval_pred):
    """Compatible HF récent (EvalPrediction) ET tuple fallback."""
    try:
        logits = eval_pred.predictions
        labels = eval_pred.label_ids
    except Exception:
        logits, labels = eval_pred

    
    if logits.ndim == 2 and logits.shape[1] == 2:
        z = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(z); probs /= probs.sum(axis=1, keepdims=True)
        probs_pos = probs[:, 1]
        y_pred = (probs_pos >= 0.5).astype(int)
        try:
            auc = roc_auc_score(labels, probs_pos)
        except Exception:
            auc = float("nan")
    else:
        
        y_pred = (logits >= 0).astype(int)
        auc = float("nan")

    acc = accuracy_score(labels, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, y_pred, average="binary", zero_division=0)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": auc}


def main():
    
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # force CPU

    raw, tokenized, tokenizer, collator = build_datasets()

    id2label = {0: "NEGATIVE", 1: "POSITIVE"}
    label2id = {"NEGATIVE": 0, "POSITIVE": 1}

    model = AutoModelForSequenceClassification.from_pretrained(
        CFG.model_name,
        num_labels=2,
        id2label=id2label,
        label2id=label2id
    )

    Path(CFG.out_dir).mkdir(parents=True, exist_ok=True)

    
    args = TrainingArguments(
        output_dir=CFG.out_dir,
        do_eval=True,                    
        eval_strategy="epoch",           
        save_strategy="epoch",           
        logging_strategy="steps",
        logging_steps=100,

        learning_rate=CFG.lr,
        per_device_train_batch_size=CFG.train_bs,
        per_device_eval_batch_size=CFG.eval_bs,
        num_train_epochs=CFG.epochs,
        weight_decay=CFG.weight_decay,

        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,

        seed=CFG.seed,
        report_to="none",                
        no_cuda=True,                    
        use_cpu=True,                    
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
        tokenizer=tokenizer,             
        compute_metrics=compute_metrics,
    )

    print("[INFO] Entraînement…")
    trainer.train()

    print("[INFO] Évaluation validation")
    eval_val = trainer.evaluate(tokenized["validation"])
    print(eval_val)

    print("[INFO] Évaluation test")
    eval_test = trainer.evaluate(tokenized["test"])
    print(eval_test)

    
    print("[OK] Sauvegarde modèle & tokenizer")
    trainer.save_model(CFG.out_dir)
    tokenizer.save_pretrained(CFG.out_dir)

    
    from transformers import TextClassificationPipeline
    pipe = TextClassificationPipeline(model=trainer.model, tokenizer=tokenizer, return_all_scores=False)
    samples = [
        "This movie was absolutely wonderful, I loved every minute.",
        "Terrible plot and bad acting. Waste of time."
    ]
    for s in samples:
        print(pipe(s))


if __name__ == "__main__":
    main()
