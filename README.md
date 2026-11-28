# Machine Learning Projects

Three applied machine learning projects covering spam classification, MNIST clustering, and ensemble learning for review text.

## Projects

| Project | Methods | Main artifact |
| --- | --- | --- |
| [`spam-classification`](spam-classification/) | Email parsing, bag-of-words Naive Bayes, metadata feature engineering | Configurable spam classifier |
| [`mnist-kmeans`](mnist-kmeans/) | K-Means, Euclidean/Manhattan/Cosine distance, initialization comparison, clustering metrics | From-scratch MNIST clustering implementation |
| [`review-ensemble-learning`](review-ensemble-learning/) | TF-IDF, decision trees, SVMs, bagging, classification/regression evaluation | Configurable review-text ensemble pipeline |

Each project includes source code and the original technical report. Datasets are intentionally excluded from version control:

- The MNIST project downloads the standard dataset through `torchvision` when first run.
- The spam-classification materials include a TREC 2006 corpus archive with about 75,785 files and roughly 199 MB of uncompressed content. Keep it local; the archive's redistribution terms should be checked before sharing it.
- The review project dataset is a roughly 152 MB CSV, above GitHub's 100 MB per-file limit. Git LFS could store it, but that adds storage and bandwidth costs and is unnecessary for this code portfolio.

The original K-Means assignment handout also explicitly says not to upload datasets. See each project README for the expected local data path.

## Scope

The implementations emphasize algorithmic understanding, reproducible command-line experiments, evaluation design, and practical text/image feature pipelines. They are course projects and are presented for educational and portfolio purposes.


