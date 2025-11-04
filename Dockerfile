# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false \
    CUDA_VISIBLE_DEVICES="" \
    HF_HOME=/root/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt


RUN python -m pip install --upgrade pip \
 && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision torchaudio \
 && python -m pip install --no-cache-dir -r /app/requirements.txt


COPY src/ /app/src/
COPY data/processed_clean/ /app/data/processed_clean/ 


RUN python - << 'PY'
import nltk
for p in ["punkt","punkt_tab","stopwords","wordnet","omw-1.4"]:
    nltk.download(p)
print("NLTK OK")
PY

RUN mkdir -p /app/models/baseline /app/models/transformer /app/reports


CMD ["bash","-lc","echo 'Commands: python src/preprocess.py --input data/processed --output data/processed_clean | python src/train_baseline.py | python src/train_transformer.py | python src/evaluate_transformer.py | python src/predict_transformer.py \"text\"'"]
