import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
import os
from tqdm import tqdm
import argparse
from kmeans_mnist import load_mnist_data, kmeans, RANDOM_SEED, TOLERANCE

def calculate_inertia(X, clusters, centroids):
    # 计算聚类WCSS(总平方和)
    inertia = 0
    for i in range(len(X)):
        cluster_idx = clusters[i]
        inertia += np.sum((X[i] - centroids[cluster_idx]) ** 2)# 计算每个点到其聚类中心的欧氏距离的平方和
    return inertia

def find_optimal_k(X, k_range, distance_type='euclidean', init='scattered', max_iter=100, save_path=None):
    # 使用Elbow法则寻找最优的k值
    inertias = []
    # 对每个k值运行K-Means
    for k in tqdm(k_range, desc="寻找最优k值"):
        print(f"\n测试k={k}...")
        clusters, centroids = kmeans(X, k, init, max_iter, distance_type)
        # 计算惯性(WCSS)
        inertia = calculate_inertia(X, clusters, centroids)
        inertias.append(inertia)
        print(f"k={k}, WCSS={inertia:.2f}")
    # 可视化结果
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, inertias, 'o-')
    plt.xlabel('聚类数量 (k)')
    plt.ylabel('WCSS')
    plt.title('肘部法则评估')
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        if not os.path.exists(os.path.dirname(save_path)):
            os.makedirs(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300)
        print(f"结果图表已保存至: {os.path.abspath(save_path)}")
    else:
        plt.show()
    # 计算WCSS曲线的二阶导数，拐点处二阶导数最大
    inertias_array = np.array(inertias)
    deltas = np.diff(inertias_array, 2)  # 二阶差分
    if len(deltas) > 0:
        optimal_k = k_range[np.argmax(np.abs(deltas)) + 2]  # +2是因为二阶差分会减少两个元素
    else:
        optimal_k = k_range[0]
    print(f"\n基于肘部法则的最优k值: {optimal_k}")
    return optimal_k

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='寻找K-Means聚类的最优k值')
    parser.add_argument('--distance', type=str, default='euclidean', 
                        choices=['euclidean', 'manhattan', 'cosine'],
                        help='距离度量类型: euclidean(欧氏距离), manhattan(曼哈顿距离), cosine(余弦相似度)')
    parser.add_argument('--init', type=str, default='scattered', 
                        choices=['scattered', 'random'],
                        help='初始化方法: scattered或random，默认为scattered')
    parser.add_argument('--max_iter', type=int, default=100, 
                        help='最大迭代次数，默认为100')
    parser.add_argument('--min_k', type=int, default=6, 
                        help='最小k值，默认为2')
    parser.add_argument('--max_k', type=int, default=25, 
                        help='最大k值，默认为50')
    parser.add_argument('--save_path', type=str, default='result/optimal_k.png',
                        help='保存结果图表的路径')
    parser.add_argument('--sample_size', type=int, default=5000, 
                        help='用于寻找最优k的样本数量，默认为10000')
    args = parser.parse_args()
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    # 加载数据
    images, labels = load_mnist_data()
    # 为了提高效率，可以使用部分样本
    if args.sample_size < len(images):
        print(f"使用{args.sample_size}个样本进行最优k值搜索...")
        indices = np.random.choice(len(images), args.sample_size, replace=False)
        sample_images = images[indices]
    else:
        sample_images = images
    # 寻找最优k值
    k_range = range(args.min_k, args.max_k + 1)
    optimal_k = find_optimal_k(
        sample_images, 
        k_range, 
        distance_type=args.distance,
        init=args.init,
        max_iter=args.max_iter,
        save_path=args.save_path
    )
    print(f"\n推荐在main.py中使用以下命令:")
    print(f"python main.py --k {optimal_k} --distance {args.distance} --init {args.init}")
