# Baseline (Validation)

- Accuracy : **0.8966**
- ROC-AUC  : **0.9638**
- Precision: **0.8871**
- Recall   : **0.9074**
- F1-score : **0.8972**

_Config_: `{'input_dir': 'data/processed_clean', 'model_dir': 'models/baseline', 'reports_dir': 'reports', 'max_features': 50000, 'ngram_min': 1, 'ngram_max': 2, 'min_df': 2, 'clf_C': 2.0, 'clf_solver': 'liblinear', 'clf_max_iter': 2000, 'class_weight': 'balanced'}`