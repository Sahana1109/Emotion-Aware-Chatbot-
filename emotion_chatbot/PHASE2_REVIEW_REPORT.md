# Phase 2 Project Review Report

## Project
Emotion-Aware Chatbot (Classification)

## Guideline Reference
This review follows the required items from `Phase 2 Guidelines-V2.0`:
- Feature engineering
- Baseline model implementation (3-5 models)
- Model training/evaluation
- Results comparison
- Visualization
- Insights and observations
- Clean code submission

## 1) Feature Engineering Review
Current implementation status:
- Text feature extraction via TF-IDF is implemented.
- Basic text cleaning and normalization is implemented in preprocessing.
- Missing-value handling for model training data is implemented in the training script.

Assessment:
- Partially complete against generic feature engineering checklist.
- For NLP use case, TF-IDF is appropriate as baseline feature engineering.
- Explicit feature selection justification is not documented as a separate artifact.

## 2) Baseline Models (Mandatory)
Implemented baseline models (3 models):
- Logistic Regression
- SVM
- Random Forest

Status: Meets requirement (3-5 models).

## 3) Training Strategy
Current setup:
- Single train-test split with consistent split across all models.
- Stratified split is attempted first and safely falls back if needed.

Status: Meets requirement.

## 4) Evaluation Metrics (Classification)
Metrics produced:
- Accuracy
- Precision, Recall, F1-score (via classification report)
- Confusion Matrix

Status: Meets requirement.

## 5) Results Comparison Table
Dataset rows used: 16000
Test set size: 3200

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8634 | 0.81 | 0.86 | 0.83 |
| SVM | 0.8347 | 0.83 | 0.77 | 0.79 |
| Random Forest | 0.8359 | 0.83 | 0.80 | 0.81 |

Best performing baseline: Logistic Regression (Accuracy 0.8634).

## 6) Visualization Requirement
Current status:
- Persisted visual artifacts are now generated and saved.

Status: Met.

Generated artifacts:
- `reports/phase2/model_performance_bar_chart.png`
- `reports/phase2/best_model_confusion_matrix.png`
- `reports/phase2/model_comparison.csv`
- `reports/phase2/model_comparison.json`

Reproducibility command:
- `c:/Users/sarat/OneDrive/Desktop/ml/.venv/Scripts/python.exe emotion_chatbot/src/generate_phase2_visuals.py`

## 7) Insights and Observations
Key observations from current run:
- Logistic Regression is best overall baseline on this dataset.
- `love` and `surprise` classes show lower precision/recall than dominant classes.
- This indicates class imbalance and/or semantic overlap between minority emotions.

## 7.1) Neural Network Output and Metrics Review (DL)
Reviewed model:
- `j-hartmann/emotion-english-distilroberta-base` (via `predict_emotion_dl`)

Evaluation setup:
- Dataset: `val.txt`
- Rows evaluated: `2000`
- Label space in dataset: `anger`, `fear`, `joy`, `love`, `sadness`, `surprise`

Measured DL metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.8350 |
| Macro Precision | 0.5830 |
| Macro Recall | 0.6464 |
| Macro F1 | 0.6128 |
| Weighted F1 | 0.7973 |

Neural network output behavior:
- Mean confidence is high (`0.9538`), min `0.2817`, max `0.9963`.
- Despite high confidence, class-wise performance is uneven.
- Strong classes: `joy` (F1 `0.8776`), `sadness` (F1 `0.8975`), `anger` (F1 `0.8712`).
- Weak class: `love` (precision/recall/F1 `0.0000` in this run).
- Extra predicted class `disgust` appears even though it is not present in dataset ground-truth labels, reducing macro metrics.

Comparison vs best ML baseline on same validation set:

| Backend | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| DL (DistilRoBERTa) | 0.8350 | 0.5830 | 0.6464 | 0.6128 |
| ML (Saved best model) | 0.8825 | 0.8402 | 0.8868 | 0.8599 |

Review conclusion for neural network output:
- DL model is functional and stable (no runtime failures, `DL_FAIL_COUNT = 0`).
- However, current DL output calibration/class mapping is not aligned with this dataset's label schema, especially for `love` and extra `disgust` predictions.
- For this project submission, ML backend is currently more reliable for final reported metrics.

Recommended immediate improvement:
- Add label-alignment post-processing for DL outputs (for example, map `disgust` to nearest project label) and re-evaluate.
- Optionally fine-tune a transformer directly on the project emotion dataset for stronger macro F1.

## 7.2) Multiple Deep Learning Algorithms Training and Comparison
Implemented and trained DL algorithms:
- MeanPool DNN
- TextCNN
- BiLSTM

Training/evaluation setup:
- Train split: `train.txt`
- Validation split: `val.txt` (`2000` rows)
- Epochs: `5`
- Selection criterion: highest validation Macro F1

Results:

| DL Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| TextCNN | 0.8965 | 0.8846 | 0.8589 | 0.8704 |
| BiLSTM | 0.8970 | 0.8615 | 0.8722 | 0.8660 |
| MeanPool DNN | 0.8125 | 0.7836 | 0.7169 | 0.7420 |

Best DL model:
- `TextCNN` (best Macro F1 = `0.8704`)

Saved DL artifacts:
- `reports/phase2/dl_model_comparison.csv`
- `reports/phase2/dl_model_comparison.json`
- `reports/phase2/dl_classification_reports.json`
- `reports/phase2/dl_model_performance_bar_chart.png`
- `reports/phase2/dl_training_curves.png`
- `reports/phase2/dl_best_model_confusion_matrix.png`
- `models/best_dl_model.pt`

Reproducibility command:
- `c:/Users/sarat/OneDrive/Desktop/ml/.venv/Scripts/python.exe emotion_chatbot/src/train_multiple_dl_models.py`

Preprocessing impact (same train-test split, Logistic Regression):

| Setup | Accuracy |
|---|---:|
| Before preprocessing (raw text) | 0.8644 |
| After preprocessing (cleaned text) | 0.8756 |

Observed gain from preprocessing: `+0.0112` absolute accuracy (~1.12 percentage points).

Overfitting/underfitting evidence:
- No train vs validation curves currently logged.
- Additional checks are needed to formally claim overfitting/underfitting.

## 8) Code Quality and Reliability Review
The following issues were fixed as part of this review:
1. Safe JSON parsing in API endpoints to avoid crashes on invalid JSON bodies.
2. Correct boolean parsing for `use_cloned_voice` flags.
3. Upload size limit added (`20 MB`) with JSON error response for oversized files.
4. Generated audio cleanup policy added (age-based and count-based cleanup).
5. NLTK corpora downloads moved out of per-request path (lazy one-time initialization).
6. Emotion model/vectorizer caching added to avoid repeated disk load.
7. Response retrieval TF-IDF artifacts caching added to avoid repeated fitting.

## Compliance Summary
- Feature Engineering: Partially met
- Baseline Models: Met
- Model Training: Met
- Evaluation Metrics: Met
- Results Comparison: Met
- Visualization: Met
- Insights/Observations: Partially met (can be strengthened with formal error analysis)
- Clean Structured Code: Improved; mostly met

## Final Review Verdict
Project is in good shape for Phase 2 baseline expectations and demonstrates meaningful model comparison.

Before final submission, add a short written error-analysis paragraph to fully satisfy presentation/reporting expectations.
