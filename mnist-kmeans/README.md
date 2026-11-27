# From-Scratch K-Means on MNIST

An implementation and evaluation of K-Means clustering on MNIST images. The project compares distance functions and centroid initialization strategies, searches for a useful cluster count, and reports both clustering and label-alignment metrics.

## Methods

- Euclidean, Manhattan, and Cosine distance options;
- random and scattered centroid initialization;
- elbow-style search for a candidate `k`;
- accuracy, silhouette, ARI, NMI, and Davies–Bouldin metrics;
- optional t-SNE visualization.

## Run

Install Python 3.6+ dependencies:

```bash
python -m pip install numpy torch torchvision scikit-learn matplotlib tqdm scipy
python find_optimal_k.py --distance euclidean --min_k 6 --max_k 25
python kmeans_mnist.py --k 10 --metrics all --save_path result/mnist.png
```

`torchvision` downloads MNIST into its standard local cache on first use. Generated plots belong in `result/` and are ignored by Git. See `report.pdf` for the comparison and analysis.
