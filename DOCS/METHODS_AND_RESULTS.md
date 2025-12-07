# Methods & Results (AI3000R – Legal Help)

## Dataset
We created a balanced synthetic dataset for three legal issue types: Tenancy, Employment, and Consumer Rights. Total samples: 120. Class distribution: {'Tenancy': 40, 'Employment': 40, 'ConsumerRights': 40}.

## Preprocessing
Lowercasing, punctuation/number removal, and whitespace normalization were applied. A cleaned column was used for modeling.

## Model
We trained a TF-IDF + Multinomial Naive Bayes classifier. Train/test split = 80/20 with stratification.

## Evaluation
Accuracy (test): 1.000  
F1-macro (test): 1.000  
5-fold CV F1-macro: mean 0.992 (± 0.017)

See `classification_report.txt` and `confusion_matrix.png` for details.
