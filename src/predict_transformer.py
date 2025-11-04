import sys, json
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline

MODEL_DIR = "models/transformer"

def main():
    text = " ".join(sys.argv[1:]) or "This was a great movie!"
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    pipe = TextClassificationPipeline(model=mdl, tokenizer=tok, device=-1, top_k=1)
    out = pipe(text)[0]
    print(json.dumps(out, ensure_ascii=False))

if __name__ == "__main__":
    main()
