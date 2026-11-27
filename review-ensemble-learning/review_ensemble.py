import numpy as np
import pandas as pd
import argparse
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, explained_variance_score, accuracy_score, precision_score, recall_score, f1_score 
from sklearn.preprocessing import StandardScaler
from sklearn.base import is_classifier, clone
import matplotlib.pyplot as plt
import time
import re
from collections import Counter
from tqdm import tqdm
import os
import signal
from contextlib import contextmanager

RANDOM_SEED = 42 # 全局随机种子

class Bagging:
    """Bagging集成学习算法实现"""
    def __init__(self, base_estimator, n_estimators=10, random_state=None):
        """初始化Bagging模型"""
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.estimators = []
        self.is_classification = is_classifier(base_estimator)
    def fit(self, X, y):
        """训练Bagging模型"""
        n_samples = X.shape[0]
        if self.random_state is not None:
            np.random.seed(self.random_state)
        # 训练多个基分类器
        for _ in tqdm(range(self.n_estimators), desc="Bagging训练进度"):
            # 有放回地随机抽样，生成bootstrap样本
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_bootstrap = X[indices]
            y_bootstrap = y[indices]
            # 克隆基分类器并训练
            estimator = clone(self.base_estimator)
            estimator.fit(X_bootstrap, y_bootstrap)
            self.estimators.append(estimator)
        return self
    def predict(self, X):
        """预测样本标签"""
        predictions = np.array([estimator.predict(X) for estimator in self.estimators])
        if self.is_classification:
            # 分类任务
            return np.round(np.mean(predictions, axis=0)).astype(int)
        else:
            # 回归任务
            return np.mean(predictions, axis=0)

class AdaBoost:
    """AdaBoost集成学习算法实现"""
    def __init__(self, base_estimator, n_estimators=10, learning_rate=1.0, random_state=None):
        """初始化AdaBoost模型"""
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.estimators = []
        self.estimator_weights = []
        self.is_classification = is_classifier(base_estimator)
        
    def fit(self, X, y):
        """训练AdaBoost模型"""
        n_samples = X.shape[0]
        self.y_classes = np.unique(y)
        if self.random_state is not None:
            np.random.seed(self.random_state)
        # 初始化样本权重
        sample_weights = np.ones(n_samples) / n_samples
        # 训练多个基分类器
        for i in tqdm(range(self.n_estimators), desc="AdaBoost训练进度"):
            # 克隆并训练基分类器
            estimator = clone(self.base_estimator)
            # 使用当前权重训练
            if hasattr(estimator, "sample_weight"):
                estimator.fit(X, y, sample_weight=sample_weights)
            else:
                indices = np.random.choice(n_samples, n_samples, replace=True, 
                                          p=sample_weights/np.sum(sample_weights))
                estimator.fit(X[indices], y[indices])
            # 预测并计算错误率
            y_pred = estimator.predict(X)
            
            if self.is_classification:
                incorrect = y_pred != y
                error = np.sum(sample_weights * incorrect) / np.sum(sample_weights)
            else:
                # 回归任务使用加权平均绝对误差
                errors = np.abs(y_pred - y)
                max_error = np.max(errors) + 1e-10  # 避免除零
                # 归一化误差到[0,1]区间
                normalized_errors = errors / max_error
                error = np.sum(sample_weights * normalized_errors) / np.sum(sample_weights)     
            if self.is_classification and error >= 0.5:
                break
            # 计算基分类器权重
            estimator_weight = self.learning_rate * np.log((1 - error) / max(error, 1e-10))
            # 更新样本权重
            if self.is_classification:
                sample_weights *= np.exp(estimator_weight * incorrect.astype(float))
            else:
                sample_weights *= np.exp(estimator_weight * normalized_errors)
            sample_weights /= np.sum(sample_weights)
            # 保存基分类器和权重
            self.estimators.append(estimator)
            self.estimator_weights.append(estimator_weight)
        return self
    def predict(self, X):
        """预测样本标签"""
        n_samples = X.shape[0]
        if self.is_classification:
            # 分类任务
            predictions = np.zeros((n_samples, len(self.y_classes)))
            for estimator, weight in zip(self.estimators, self.estimator_weights):
                y_pred = estimator.predict(X)
                for i in range(n_samples):
                    class_idx = np.where(self.y_classes == y_pred[i])[0][0]
                    predictions[i, class_idx] += weight
            return self.y_classes[np.argmax(predictions, axis=1)]
        else:
            # 回归任务
            predictions = np.zeros(n_samples)
            for estimator, weight in zip(self.estimators, self.estimator_weights):
                predictions += weight * estimator.predict(X)
            return predictions / sum(self.estimator_weights)

def preprocess_text(text):
    """预处理文本数据"""
    if isinstance(text, str):
        text = text.lower()
        text = re.sub(r'<.*?>', ' ', text) # 去除 HTML 标签
        text = re.sub(r'http\S+|www.\S+', ' ', text) # 去除 URL
        text = re.sub(r'[^\w\s]', '', text) # 去除标点
        text = re.sub(r'\d+', '', text) # 去除数字（按需保留）
        stop_words = set(['the', 'and', 'is', 'in', 'it', 'of', 'at', 'a', 'an'])
        text = ' '.join([word for word in text.split() if word not in stop_words])# 移除停用词
        text = re.sub(r'\s+', ' ', text).strip() # 去除多余空格
        return text
    return ""

def load_and_preprocess_data(file_path, sample_size=None, max_features=3000):
    """加载并预处理数据 """
    print("加载数据...")
    df = pd.read_csv(file_path, sep='\t')
    df['summary'] = df['summary'].fillna('') # 填补 summary 和 reviewText 中的空值（如果有）
    df['reviewText'] = df['reviewText'].fillna('')
    if sample_size is not None and sample_size < len(df):
        df = df.sample(sample_size, random_state=RANDOM_SEED)
    print("预处理文本...")
    tqdm.pandas(desc="处理摘要")
    df['processed_summary'] = df['summary'].progress_apply(preprocess_text)
    tqdm.pandas(desc="处理评论")
    df['processed_review'] = df['reviewText'].progress_apply(preprocess_text)
    df['text'] = df['processed_summary'] + " " + df['processed_review'] # 合并摘要和评论为一条完整文本
    X = df['text'].values
    y = df['overall'].values.astype(float)
    # 划分训练集和测试集(9:1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=RANDOM_SEED)
    # TF-IDF 向量化
    print("提取TF-IDF特征...")
    vectorizer = TfidfVectorizer(max_features=max_features, min_df=5, max_df=0.7)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    # 标准化
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train_tfidf)
    X_test_scaled = scaler.transform(X_test_tfidf)
    return X_train_scaled, X_test_scaled, y_train, y_test

def evaluate_model(model, X_test, y_test, model_name, is_classification=False):
    """评估模型性能"""
    # 预测
    y_pred = model.predict(X_test)
    # 基本评估指标
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    # 额外评估指标
    r2 = r2_score(y_test, y_pred)
    explained_var = explained_variance_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / np.maximum(np.abs(y_test), 0.001))) * 100 # 平均绝对百分比误差
    median_ae = np.median(np.abs(y_test - y_pred)) # 中位数绝对误差
    max_error = np.max(np.abs(y_test - y_pred)) # 最大误差
    results_dict = {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "MSE": mse,
        "MAPE": mape,
        "Median_AE": median_ae,
        "Max_Error": max_error,
        "R2": r2,
        "Explained_Variance": explained_var
    }
    print(f"{model_name} - 评估指标:")
    print(f"  MAE (平均绝对误差): {mae:.4f}")
    print(f"  RMSE (均方根误差): {rmse:.4f}")
    print(f"  MSE (均方误差): {mse:.4f}")
    print(f"  MAPE (平均绝对百分比误差): {mape:.4f}%")
    print(f"  中位数绝对误差: {median_ae:.4f}")
    print(f"  最大误差: {max_error:.4f}")
    print(f"  R² (决定系数): {r2:.4f}")
    print(f"  解释方差: {explained_var:.4f}")
    if is_classification: # 分类任务的额外指标
        try:
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            results_dict.update({
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1": f1
            })
            print(f"  准确率: {accuracy:.4f}")
            print(f"  精确率: {precision:.4f}")
            print(f"  召回率: {recall:.4f}")
            print(f"  F1分数: {f1:.4f}")
        except Exception as e:
            print(f"  计算分类指标时出错: {e}")
    return results_dict

def main():
    parser = argparse.ArgumentParser(description='集成学习算法实现')
    parser.add_argument('--task', type=str, choices=['classification', 'regression'], 
                        default='regression', help='任务类型: classification或regression')
    parser.add_argument('--sample_size', type=int, default=5000, 
                        help='样本大小')
    parser.add_argument('--file_path', type=str, default="./Exp3/exp3-reviews.csv", 
                        help='数据文件路径')
    parser.add_argument('--max_features', type=int, default=3000,
                        help='TF-IDF特征的最大数量')
    parser.add_argument('--n_estimators', type=int, default=10,
                        help='集成学习中基分类器数量')
    parser.add_argument('--max_depth', type=int, default=5,
                        help='决策树最大深度')
    parser.add_argument('--learning_rate', type=float, default=1.0,
                        help='AdaBoost学习率')
    parser.add_argument('--use_linear_svm', action='store_true',
                        help='使用线性SVM代替RBF核SVM')
    args = parser.parse_args()
    
    os.makedirs("./output", exist_ok=True)
    # 加载数据
    file_path = args.file_path
    sample_size = args.sample_size
    X_train, X_test, y_train, y_test = load_and_preprocess_data(file_path, sample_size, args.max_features)
    # 根据任务类型选择基分类器
    if args.task == 'classification':
        print("执行分类任务...")
        # 将评分转换为整数类别
        y_train = y_train.astype(int)
        y_test = y_test.astype(int)
        dt_base = DecisionTreeClassifier(max_depth=args.max_depth, random_state=RANDOM_SEED)
        # 根据参数选择SVM类型
        if args.use_linear_svm:
            print("使用线性SVM...")
            svm_base = LinearSVC(random_state=RANDOM_SEED, max_iter=1000)
        else:
            svm_base = SVC(kernel='rbf', gamma='scale', C=1.0, probability=True, random_state=RANDOM_SEED)
    else:
        print("执行回归任务...")
        dt_base = DecisionTreeRegressor(max_depth=args.max_depth, random_state=RANDOM_SEED)
        # 根据参数选择SVM类型
        if args.use_linear_svm:
            print("使用线性SVM...")
            svm_base = LinearSVR(random_state=RANDOM_SEED, max_iter=1000)
        else:
            svm_base = SVR(kernel='rbf', gamma='scale', C=1.0)
    # 模型列表
    models = [
        (f"Bagging + Decision Tree ({args.task})", Bagging(dt_base, n_estimators=args.n_estimators, random_state=RANDOM_SEED)),
        (f"Bagging + SVM ({args.task})", Bagging(svm_base, n_estimators=args.n_estimators, random_state=RANDOM_SEED)),
        (f"AdaBoost + Decision Tree ({args.task})", AdaBoost(dt_base, n_estimators=args.n_estimators, learning_rate=args.learning_rate, random_state=RANDOM_SEED)),
        (f"AdaBoost + SVM ({args.task})", AdaBoost(svm_base, n_estimators=args.n_estimators, learning_rate=args.learning_rate, random_state=RANDOM_SEED))
    ]
    results = []
    for model_name, model in tqdm(models, desc="模型训练与评估"):
        print(f"\n训练 {model_name}...")
        start_time = time.time()
        try:
            model.fit(X_train, y_train)
            training_time = time.time() - start_time
            print(f"评估 {model_name}...")
            # 获取所有评估指标
            metrics_dict = evaluate_model(model, X_test, y_test, model_name, is_classification=(args.task == 'classification'))
            # 添加训练时间
            metrics_dict["Training_Time"] = training_time
            results.append(metrics_dict)
        except Exception as e:
            print(f"训练 {model_name} 时出错: {e}")
            print(f"跳过 {model_name} 模型")
    # 显示结果
    results_df = pd.DataFrame(results)
    print("\n模型性能比较:")
    print(results_df)
    # 保存结果到CSV
    results_df.to_csv(f"./output/{args.task}_detailed_results.csv", index=False)
    # 绘制结果对比图
    if len(results) > 0:
        plt.figure(figsize=(20, 15))
        metrics_to_plot = ["MAE", "RMSE", "MAPE",  "R2"]
        # 计算子图布局
        n_metrics = len(metrics_to_plot)
        n_rows = (n_metrics + 1) // 2
        # 绘制每个指标的条形图
        for i, metric in enumerate(metrics_to_plot):
            if metric in results_df.columns:
                plt.subplot(n_rows, 2, i+1)
                # 创建条形图
                bars = plt.bar(results_df["Model"], results_df[metric])
                # 在条形上方添加数值标签
                for bar in bars:
                    height = bar.get_height()
                    plt.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.4f}',
                            ha='center', va='bottom', rotation=0)
                plt.title(f"{metric}")
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
        # 调整整体布局并保存
        plt.tight_layout(pad=3.0)
        plt.savefig(f"./output/{args.task}_detailed_metrics.png", dpi=300, bbox_inches='tight')
        plt.show()
    else:
        print("没有成功训练的模型，跳过绘图")

if __name__ == "__main__":
    main()