# NorthStar Telecom Churn Model Card

## Model
HistGradientBoostingClassifier with a preprocessing pipeline.

## Intended use
Prioritize customers who may churn so retention teams can contact them.

## Data and leakage controls
- Training records: 6400
- Holdout records: 1600
- Post-outcome feature `retention_call_made` excluded from production features.
- Holdout set was not used for model tuning or threshold selection.

## Decision threshold
0.09

## Holdout performance
- ROC AUC: 0.7944
- Average precision: 0.5696
- Precision: 0.3411
- Recall: 0.9563
- F1: 0.5029
- Contact rate: 0.7219
- Estimated business cost: 66750

## Limitations
Performance may change as customer behavior and data distributions evolve.
Monitor input drift and evaluate model performance on newly labelled data.
