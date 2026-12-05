# Automated Bilingual Customer Support Ticket Triage

## 1. Project Overview & Scope
This repository provides an end-to-end machine learning pipeline (`train_and_predict.py`) to classify incoming customer support tickets written in **English, Spanish, or code-switched bilingual text** into six operational queues (`account`, `billing`, `cancellation`, `product_quality`, `shipping`, `technical`) and flag tickets requiring human review (`needs_review = 1`) versus automatic routing (`needs_review = 0`).

> **Runtime Note:** The script benchmarks 5 model families with 5-fold stratified cross-validation, runs randomized hyperparameter search within CV, calibrates the confidence threshold via out-of-fold validation predictions (targeting `>= 92%` automated accuracy to keep a 2% safety buffer over the 90% business floor), evaluates once on a 20% holdout split (`random_state = 42`), and retrains on 100% of the training data (~8 minutes on a 2-vCPU Colab runtime; faster on multi-core local machines).

## 2. Requirements & Execution
- **Python:** 3.9+
- **Dependencies:** `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`

Run from the command line:
```bash
python train_and_predict.py tickets_train.csv nuevos.csv predictions.csv
```

## 3. Data Leakage Prevention & Feature Engineering
- **Leakage-Free Inputs:** Post-resolution columns (`resolution_team`, `resolution_hours`) are strictly excluded. Only intake features (`text`, `channel`, `priority`, `customer_tenure_months`, `order_value`) are used.
- **Generalizable Bilingual Normalization:** Lowercasing, Unicode accent stripping, and punctuation cleanup without dataset-specific typo dictionaries or hardcoded vague-phrase rules.
- **Hybrid Representation:**
  - Word TF-IDF (`1–2` n-grams) and character n-grams (`char_wb`, `3–5`) to capture intent phrases and spelling variations across English and Spanish.
  - Tabular signals including character/word length, empty/short message indicators, uppercase ratio, punctuation counts, multi-clause connectors, normalized `channel`, ordinal `priority`, median-imputed `customer_tenure_months` with missingness indicator, and `log1p(order_value)`.

## 4. Holdout Evaluation Summary (`20%` Test Set, `n = 1,212`, `random_state = 42`)
- **Overall Accuracy:** `79.95%` (`0.7995`)
- **Macro-F1:** `0.7902` | **Weighted-F1:** `0.7987`
- **Selected Confidence Threshold:** `0.66` (calibrated on out-of-fold validation targeting `>= 92%` automated accuracy, yielding `~71.5%` automated volume at `~93.0%` automated accuracy on the holdout set)
- **Per-Class F1-Score:**
  - `account`: `0.8246` (`n = 175`)
  - `technical`: `0.8233` (`n = 254`)
  - `shipping`: `0.8094` (`n = 252`)
  - `billing`: `0.8047` (`n = 276`)
  - `cancellation`: `0.7399` (`n = 91`)
  - `product_quality`: `0.7393` (`n = 164`)

## 5. Diagnostic Visuals

### Automation Rate vs. Automated Accuracy
![Automation Rate vs. Automated Accuracy](automation_vs_accuracy.png)

### Model Comparison (5-Fold Stratified CV Macro-F1)
![Model Comparison](model_comparison.png)

### Per-Class F1-Score (Held-Out 20% Test Set)
![Per-Class F1-Score](f1_by_class.png)

### Confusion Matrix (Held-Out 20% Test Set)
![Confusion Matrix](confusion_matrix.png)

## 6. Deliverables
- `train_and_predict.py`: End-to-end training, evaluation, plotting, and inference script.
- `predictions.csv`: Output predictions (`ticket_id`, `predicted_category`, `confidence`, `needs_review`).
- `model_comparison.png`, `confusion_matrix.png`, `f1_by_class.png`, `automation_vs_accuracy.png`: Diagnostic plots.
- `report.md`: Executive summary for stakeholders.
