# Sentiment Analysis – IMDB Reviews

## Présentation du projet

Dans le cadre de mon parcours en **Master Machine Learning for Data Science** à l’Université **Paris Descartes**, j’ai développé ce projet de **classification de sentiments** appliqué à des critiques de films issues du jeu de données **IMDB Reviews**.  
L’objectif est de construire une **chaîne complète de traitement NLP**, du prétraitement classique à l’utilisation d’un **modèle de langage pré-entraîné (Transformer)**, pour déterminer si un avis est **positif ou négatif**.

Ce projet permet d’explorer et de comparer deux approches :

-  **Approche classique** : Bag of Words + modèle linéaire  
-  **Approche moderne** : Fine-tuning de DistilBERT

---

##  Objectifs

- Préparer et nettoyer le texte (ponctuation, stopwords, lemmatisation)  
- Construire un pipeline de feature engineering classique (TF-IDF)  
- Entraîner plusieurs modèles : Logistic Regression, Random Forest  
- Fine-tuner un modèle **DistilBERT** sur les données prétraitées  
- Évaluer les modèles avec plusieurs métriques (Accuracy, F1, ROC-AUC)  
- Conteneuriser le projet avec **Docker** pour une exécution reproductible  

---

##  Structure du projet

```plaintext

sentiment-nlp/
├── data/
│ ├── raw/ # Fichiers IMDB initiaux
│ └── processed_clean/ # Données nettoyées
├── models/
│ ├── logreg.joblib
│ ├── rf.joblib
│ ├── distilbert/
│ └── tokenizer/
├── reports/
│ ├── metrics.md
│ ├── confusion_matrix.csv
│ └── examples_predictions.csv
├── src/
│ ├── preprocess.py
│ ├── train_baseline.py
│ ├── train_transformer.py
│ ├── evaluate_transformer.py
│ └── predict.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md

```

---

## Prérequis

- **Python 3.12**  
- **Docker** et **Docker Compose**  
- **Environnement Linux** ou **WSL2** (pour Windows)

### Installation des dépendances (si exécution locale)

``` bash
python3 -m venv env
source env/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```


---

## Étapes du projet

### 1 Prétraitement des données

```bash
python src/preprocess.py
```

Nettoie les textes et crée le dossier `data/processed_clean/`.

---

### 2 Entraînement baseline (TF-IDF + modèles classiques)
```bash
python src/train_baseline.py
```

Les modèles suivants sont entraînés et sauvegardés :

- Logistic Regression  
- Random Forest  

Résultats enregistrés dans `models/` et `reports/`.

---

### 3 Fine-tuning DistilBERT
```bash
python src/train_transformer.py
```


Entraîne un modèle **DistilBERT** sur les données IMDB prétraitées.  
Résultats et modèle sauvegardés dans `models/distilbert/`.

---

### 4 Évaluation
```bash
python src/evaluate_transformer.py
```


Génère :

- `reports/metrics.md`  
- `reports/confusion_matrix.csv`

---

### 5 Prédiction sur nouveaux textes
```bash
python src/predict.py "The movie was absolutely wonderful, I loved it!"
```


Renvoie :
```bash
[{"label": "POSITIVE", "score": 0.98}]
```

---

## Exécution complète via Docker

### 1 Construire l’image
```bash
docker compose build
```


### 2 Lancer le pipeline complet
```bash
docker compose run --rm preprocess
docker compose run --rm baseline
docker compose run --rm transformer
docker compose run --rm eval
```

### 3 Prédire un texte directement
```bash
docker compose run --rm predict "The plot was boring but the acting was great."
```

---

## Résultats clés

| Modèle              | Accuracy | F1-Score | ROC-AUC |
|----------------------|----------|----------|----------|
| Logistic Regression  | 0.85     | 0.84     | 0.91     |
| Random Forest        | 0.83     | 0.82     | 0.89     |
| DistilBERT           | 0.88     | 0.88     | 0.95     |

### Principaux enseignements

- Les modèles classiques atteignent déjà de bonnes performances.  
- DistilBERT améliore clairement la **généralisation** et la **robustesse**.  
- Mots les plus corrélés au **sentiment positif** : *wonderful, great, love*.  
- Mots les plus corrélés au **sentiment négatif** : *boring, waste, worst*.

---

## Améliorations futures

- Optimiser les hyperparamètres avec **Optuna**.  
- Déployer une **API FastAPI** ou une interface **Streamlit**.  
- Ajouter un module d’explicabilité (**LIME / SHAP**).  
- Intégrer un pipeline **CI/CD** avec GitHub Actions.

---

## Auteur

**Adem Bounaidja-Rachedi**  
Master 1 – Machine Learning for Data Science  
Université Paris Descartes, France  
[GitHub – ademoments](https://github.com/ademoments)