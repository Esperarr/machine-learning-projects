import numpy as np
import torch
from torchvision import datasets, transforms
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, silhouette_score, adjusted_rand_score, normalized_mutual_info_score, davies_bouldin_score
from scipy.stats import mode
import argparse
import os
from tqdm import tqdm

RANDOM_SEED = 42  # 随机数种子
TOLERANCE = 1e-4  # 收敛阈值

def calculate_distance(X, centroids, distance_type='euclidean'):
    n_samples = X.shape[0]
    k = centroids.shape[0]
    distances = np.zeros((n_samples, k))
    # 欧氏距离
    if distance_type == 'euclidean':
        for i in range(n_samples):
            for j in range(k):
                diff = X[i] - centroids[j]
                squared_diff = diff ** 2
                sum_squared_diff = np.sum(squared_diff)
                distances[i, j] = np.sqrt(sum_squared_diff)
    # 曼哈顿距离
    elif distance_type == 'manhattan':
        for i in range(n_samples):
            for j in range(k):
                diff = X[i] - centroids[j]
                abs_diff = np.abs(diff)
                distances[i, j] = np.sum(abs_diff)
    # 余弦距离
    elif distance_type == 'cosine':
        # 余弦相似度距离 = 1 - 余弦相似度
        for i in range(n_samples):
            for j in range(k):
                dot_product = np.dot(X[i], centroids[j])
                norm_x = np.linalg.norm(X[i])
                norm_centroid = np.linalg.norm(centroids[j])
                if norm_x == 0 or norm_centroid == 0:
                    distances[i, j] = 1.0 
                else:
                    similarity = dot_product / (norm_x * norm_centroid)# 余弦相似度
                    distances[i, j] = 1.0 - similarity# 余弦相似度距离
    else:
        raise ValueError("can't support distance type, only support 'euclidean', 'manhattan' or 'cosine'")
    return distances

def random_scattered(X, k, distance_type='euclidean'):
    # scattered 初始化方法，选择距离现有中心较远的点作为新中心
    first_center_idx = np.random.randint(X.shape[0])
    centroids = [X[first_center_idx]]
    for _ in range(1, k):
        current_centroids = np.array(centroids)
        # 计算每个点到最近中心的距离
        distances = calculate_distance(X, current_centroids, distance_type)
        min_distances = np.min(distances, axis=1)
        # 选择新的中心点
        if distance_type == 'euclidean':
            min_distances = min_distances ** 2
        probabilities = min_distances / np.sum(min_distances)
        cumulative_probs = np.cumsum(probabilities)
        random_value = np.random.rand()
        next_center_idx = np.searchsorted(cumulative_probs, random_value)
        centroids.append(X[next_center_idx])
    return np.array(centroids)

def kmeans(X, k, init, max_iter, distance_type):
    # 初始化聚类中心
    if init == 'scattered':
        # scattered 初始化方法，选择距离现有中心较远的点作为新中心
        centroids = random_scattered(X, k, distance_type)
    elif init == 'random':
        # 随机选择k个数据点作为初始中心
        random_indices = np.random.choice(X.shape[0], k, replace=False)
        centroids = X[random_indices]
    else:
        raise ValueError("can't support this method, only support 'scattered' or 'random'")
    prev_centroids = np.zeros_like(centroids)# 存储上一轮聚类中心
    for iteration in tqdm(range(max_iter), desc="K-Means迭代"):
        # 所有点到所有中心的距离矩阵
        distances = calculate_distance(X, centroids, distance_type)
        # 为每个点分配最近的聚类中心
        clusters = np.zeros(X.shape[0], dtype=int)
        for i in range(X.shape[0]):
            # 找出距离最小的中心索引
            closest_center = np.argmin(distances[i])
            clusters[i] = closest_center
        # 更新聚类中心
        for i in range(k):
            cluster_points = []
            for j in range(X.shape[0]):
                if clusters[j] == i:
                    cluster_points.append(X[j])
            if len(cluster_points) > 0:
                # 计算这些点的平均值作为新的聚类中心
                cluster_points = np.array(cluster_points)
                new_center = np.mean(cluster_points, axis=0)
                centroids[i] = new_center
        # 检查是否收敛
        converged = True
        for i in range(k):
            center_change = np.abs(centroids[i] - prev_centroids[i])
            if np.any(center_change >= TOLERANCE):
                converged = False
                break
        if converged:
            # 聚类中心不再变化，则停止迭代
            print(f"Algorithm converged after {iteration+1} iterations")
            break
        prev_centroids = centroids.copy()
    return clusters, centroids

def visualize_centers(centroids, save_path=None):
    # 可视化得到的聚类中心
    fig = plt.figure(figsize=(15, 3))
    for i in range(len(centroids)):
        ax = fig.add_subplot(1, len(centroids), i + 1)
        center_image = centroids[i].reshape(28, 28)
        ax.imshow(center_image, cmap='gray')
        ax.axis('off')
        ax.set_title(f'Cluster {i}')
    plt.tight_layout()
    if save_path:
        # 保存聚类可视化结果到指定文件
        if not os.path.exists(os.path.dirname(save_path)):
            os.makedirs(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Cluster centers visualization saved to: {os.path.abspath(save_path)}")
    else:
        # 显示聚类可视化结果
        plt.show()

def plot_tsne(X, clusters, labels, k, save_path=None):
    # 使用t-SNE可视化聚类结果
    print("Performing t-SNE dimensionality reduction (this might be slow)...")
    tsne = TSNE(n_components=2, random_state=RANDOM_SEED, perplexity=30, n_iter=1000)
    tsne_result = tsne.fit_transform(X)
    plt.figure(figsize=(15, 6))
    plt.subplot(1, 2, 1)
    for i in range(k):
        mask = (labels == i)
        plt.scatter(tsne_result[mask, 0], tsne_result[mask, 1], 
                   label=f'Digit {i}', alpha=0.6, s=20)
    plt.title("True Labels")
    plt.legend()
    plt.subplot(1, 2, 2)
    for i in range(k):
        mask = (clusters == i)
        plt.scatter(tsne_result[mask, 0], tsne_result[mask, 1], 
                   label=f'Cluster {i}', alpha=0.6, s=20)
    plt.title("Clustering Results")
    plt.legend()
    plt.tight_layout()
    if save_path:
        # 保存t-SNE可视化结果到指定文件
        if not os.path.exists(os.path.dirname(save_path)):
            os.makedirs(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"t-SNE visualization saved to: {os.path.abspath(save_path)}")
    else:
        # 显示t-SNE可视化结果
        plt.show()

def evaluate_clustering(X, clusters, labels, k, metrics_str):
    # 评估聚类结果的多种指标
    evaluate_result = {}
    # 解析需要计算的指标
    print("\n评估聚类结果...")
    if 'all' in metrics_str.lower():
        compute_accuracy = True
        compute_sil = True
        compute_ari = True
        compute_nmi = True
        compute_dbi = True
    else:
        metrics_str = metrics_str.lower()
        compute_accuracy = 'accuracy' in metrics_str
        compute_sil = 'sil' in metrics_str
        compute_ari = 'ari' in metrics_str
        compute_nmi = 'nmi' in metrics_str
        compute_dbi = 'dbi' in metrics_str
    # 计算准确率
    if compute_accuracy:
        predicted_labels = np.zeros_like(clusters)
        for i in range(k):
            mask = (clusters == i)
            if np.any(mask):
                true_labels = labels[mask]
                label_counts = np.bincount(true_labels)
                most_common_label = np.argmax(label_counts)
                predicted_labels[mask] = most_common_label
        evaluate_result['accuracy'] = accuracy_score(labels, predicted_labels)
        print(f"Clustering accuracy: {evaluate_result['accuracy']:.4f}")
    # 计算轮廓系数 Silhouette Score
    if compute_sil:
        evaluate_result['silhouette'] = silhouette_score(X, clusters)
        print(f"Silhouette Score: {evaluate_result['silhouette']:.4f} (越高越好)")
    # 计算调整兰德指数 Adjusted Rand Index
    if compute_ari:
        evaluate_result['adjusted_rand_index'] = adjusted_rand_score(labels, clusters)
        print(f"Adjusted Rand Index: {evaluate_result['adjusted_rand_index']:.4f} (越高越好)")
    # 计算归一化互信息 Normalized Mutual Information
    if compute_nmi:
        evaluate_result['normalized_mutual_info'] = normalized_mutual_info_score(labels, clusters)
        print(f"Normalized Mutual Information: {evaluate_result['normalized_mutual_info']:.4f} (越高越好)")
    # 计算戴维森-博uld林指数 Davies-Bouldin Index
    if compute_dbi:
        evaluate_result['davies_bouldin_index'] = davies_bouldin_score(X, clusters)
        print(f"Davies-Bouldin Index: {evaluate_result['davies_bouldin_index']:.4f} (越低越好)")
    return evaluate_result

def load_mnist_data():
    # 加载MNIST数据集并返回图像和标签
    print("Loading MNIST dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),  # 将图像转换为张量
        transforms.Lambda(lambda x: x.view(-1))  # 将28x28的图像展平为784维向量
    ])
    train_data = datasets.MNIST(root='data', train=True, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=len(train_data))
    images, labels = next(iter(train_loader))
    # 将张量转换为numpy数组
    images = images.numpy()
    labels = labels.numpy()
    print(f"Dataset size: {images.shape[0]} samples, {images.shape[1]} features per sample")
    return images, labels

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='K-Means聚类算法')
    parser.add_argument('--distance', type=str, default='euclidean', 
                        choices=['euclidean', 'manhattan', 'cosine'],
                        help='距离度量类型: euclidean(欧氏距离), manhattan(曼哈顿距离), cosine(余弦相似度)')
    parser.add_argument('--k', type=int, default=10, 
                        help='聚类数量，默认为10')
    parser.add_argument('--max_iter', type=int, default=300, 
                        help='最大迭代次数，默认为300')
    parser.add_argument('--init', type=str, default='scattered', 
                        choices=['scattered', 'random'],
                        help='初始化方法: scattered或random，默认为scattered')
    parser.add_argument('--save_path', type=str, default=None,
                        help='保存可视化结果的路径，如果不指定则直接显示')
    parser.add_argument('--metrics', type=str, default='all',
                        help='评估指标，可选：accuracy(准确率), sil(轮廓系数), ari(调整兰德指数), ' +
                             'nmi(归一化互信息), dbi(戴维斯-波尔丁指数), all(所有指标)。' +
                             '可以组合使用，如：accuracy,sil')
    args = parser.parse_args()
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    # 加载数据
    images, labels = load_mnist_data()
    # 运行K-Means聚类
    print(f"Running K-Means clustering with {args.distance} distance...")
    clusters, centroids = kmeans(
        images, 
        args.k, 
        init=args.init, 
        max_iter=args.max_iter, 
        distance_type=args.distance
    )
    # 评估聚类结果
    metrics = evaluate_clustering(images, clusters, labels, args.k, args.metrics)
    # 可视化结果
    # 可视化聚类中心
    print("Visualizing cluster centers...")
    center_path = os.path.join(args.save_path, "cluster_centers.png") if args.save_path else None
    visualize_centers(centroids, center_path)
    # 使用t-SNE可视化聚类结果
    print("Visualizing clustering results...")
    tsne_path = os.path.join(args.save_path, "tsne.png") if args.save_path else None
    sample_size = 5000
    indices = np.random.choice(len(images), sample_size, replace=False)
    plot_tsne(images[indices], clusters[indices], labels[indices], args.k, tsne_path)