# Review Text Ensemble Learning

A text-learning pipeline for review data that supports both classification and regression. It combines TF-IDF representations with decision-tree and SVM base estimators, then compares them with a from-scratch bagging ensemble.

## Pipeline

- TF-IDF feature extraction with a configurable vocabulary size;
- decision-tree and SVM classifiers or regressors;
- bootstrap aggregation with configurable estimator count;
- accuracy/F1 metrics for classification;
- MAE, MSE, R², and explained-variance metrics for regression;
- optional Linear SVM mode for faster experiments.

## Data and run

Place the course dataset at `Exp3/exp3-reviews.csv`, or pass another path with `--file_path`.

```bash
python -m pip install numpy pandas scikit-learn matplotlib tqdm
python review_ensemble.py --task classification
python review_ensemble.py --task regression --sample_size 5000 --n_estimators 10
python review_ensemble.py --use_linear_svm
```

Results are written to `output/`, which is ignored by Git. See `report.pdf` for the experimental setup and findings.
