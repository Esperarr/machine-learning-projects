# Spam Classification with Feature Engineering

A supervised email classification project built around a Naive Bayes model. The pipeline parses raw email messages, extracts token and metadata features, and compares a basic bag-of-words representation with configurable advanced features.

## Features

- raw email and HTML text extraction;
- configurable tokenization and stop-word filtering;
- weekday/date, sender, relay-domain, content, and encoding features;
- stratified evaluation with reproducible random seeds;
- smoothing and training-sample controls.

## Data layout

Place the TREC 2006 corpus under `data/trec06p/` with its `data/` and `label/index` subdirectories. The corpus is not included in this repository; check the dataset's terms before redistributing a copy.

## Run

```bash
python -m pip install -r requirements.txt
python preprocess_email_data.py
python train_spam_classifier.py --mode 1 --json_path data.json
python train_spam_classifier.py --mode 2 --advanced_param D1+D2+M+W+C+E --json_path data.json
```

See `report.pdf` for the experimental design and results.
