import json
import random
import argparse
from collections import defaultdict
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


RANDOM_SEED = 10
random.seed(RANDOM_SEED)

def extract_features_basic(mail_info):
    # 文本内容词项
    features = []
    text_words = []
    for sublist in mail_info['content_words']:
        text_words.extend(sublist)
    features.extend(text_words)
    return features

def extract_features_advanced(mail_info, advanced_param):
    features = []
    # 星期特征
    if "D1" in advanced_param:
        date = mail_info['time_sent']
        date_feature_1 = f"date={date[0]}" if date else "date=unknown"
        features.append(date_feature_1)
    # 日期特征
    if "D2" in advanced_param:
        date = mail_info['time_sent']
        date_feature_2 = f"date={date[1]}" if date else "date=unknown"
        features.append(date_feature_2)
    # 发件邮箱特征
    if 'M' in advanced_param:
        xmailer = mail_info['xmail_address']
        xmailer_feature = f"xmailer={xmailer}" if xmailer else "xmailer=unknown"
        features.append(xmailer_feature)
    # 接收和转发服务器特征
    if 'W' in advanced_param:
        received = mail_info['web_router_address']
        if received:
            domain_parts = received.split('.')
            if len(domain_parts) >= 2:
                main_domain = f"{domain_parts[-2]}.{domain_parts[-1]}"
            else:
                main_domain = received
            received_feature = f"received={main_domain}"
        else:
            received_feature = "received=unknown"
        features.append(received_feature)
    # 文本内容词项
    if 'C' in advanced_param:
        text_words = []
        for sublist in mail_info['content_words']:
            text_words.extend(sublist)
        features.extend(text_words)
    if 'E' in advanced_param:
        encoding = mail_info['encoding']
        encoding_feature = f"encoding={encoding}" if encoding else "encoding=unknown"
        features.append(encoding_feature)
    return features

# 用于加载json文件中的数据
def load_data(json_path, mode, advanced_param):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # 定义两个空列表，用于存储特征和标签
    X = []
    y = []
    for mail_info in data.values():
        if mode == 1:
            features = extract_features_basic(mail_info)# 基础wordbag模型
        else:
            features = extract_features_advanced(mail_info, advanced_param)#高级multi_feature模型
        X.append(features)
        y.append(mail_info['label'].strip().lower())
    return X, y# 返回特征和标签列表

def train_naive_bayes(X_train, y_train):
    class_counts = {'spam': 0, 'ham': 0}# 训练集中spam和ham的邮件数量
    vocab = set()# 词汇表
    spam_counts = defaultdict(int)# spam邮件词频表
    ham_counts = defaultdict(int)# ham邮件词频表
    total_spam = 0# spam邮件所有词出现次数总和
    total_ham = 0# ham邮件所有词出现次数总和

    for features, label in zip(X_train, y_train):
        class_counts[label] += 1
        for token in features:
            vocab.add(token)
            if label == 'spam':
                spam_counts[token] += 1
                total_spam += 1
            else:
                ham_counts[token] += 1
                total_ham += 1

    vocab_size = len(vocab)
    if vocab_size == 0:
        print("Vocabulary is empty. Cannot train.")
        return None
    if class_counts['spam'] == 0 or class_counts['ham'] == 0:
        print("Missing one or both classes in training data.")
        return None

    prior_spam = class_counts['spam'] / len(y_train)# spam先验概率
    prior_ham = class_counts['ham'] / len(y_train)# ham先验概率

    return {
        'prior_spam': prior_spam,
        'prior_ham': prior_ham,
        'spam_counts': spam_counts,
        'ham_counts': ham_counts,
        'total_spam': total_spam,
        'total_ham': total_ham,
        'vocab_size': vocab_size
    }

def predict(features, model,ALPHA):
    prior_spam = model['prior_spam']
    prior_ham = model['prior_ham']
    spam_counts = model['spam_counts']
    ham_counts = model['ham_counts']
    total_spam = model['total_spam']
    total_ham = model['total_ham']
    vocab_size = model['vocab_size']

    log_prob_spam = np.log(prior_spam)
    log_prob_ham = np.log(prior_ham)

    for token in features:# 对于每个特征、词项
        count_spam = spam_counts.get(token, 0)
        count_ham = ham_counts.get(token, 0)
        # 计算P(x|spam) = (count_spam + a) / (total_spam + a*vocab_size)
        prob_spam = (count_spam + ALPHA) / (total_spam + ALPHA*len(spam_counts))
        log_prob_spam += np.log(prob_spam)
        # 计算P(x|ham) = (count_ham + a) / (total_ham + a*vocab_size)
        prob_ham = (count_ham + ALPHA) / (total_ham + ALPHA*len(ham_counts))
        log_prob_ham += np.log(prob_ham)

    return 'spam' if log_prob_spam > log_prob_ham else 'ham'# 返回预测结果

def evaluate_model(X, y, proportion,ALPHA):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    metrics = {
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'confusion_matrix': []
    }

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):# 5折交叉验证
        X_train_all = [X[i] for i in train_idx]
        y_train_all = [y[i] for i in train_idx]
        X_test_all = [X[i] for i in test_idx]
        y_test_all = [y[i] for i in test_idx]

        if proportion == 1.0:
            X_train_sample = X_train_all
            y_train_sample = y_train_all
        else:
            try:
                # 从训练集中抽取proportion比例的数据作为训练集
                X_train_sample, _, y_train_sample, _ = train_test_split(X_train_all, y_train_all, train_size=proportion, stratify=y_train_all, random_state=RANDOM_SEED)
            except ValueError as e:
                print(f"Error in train_test_split: {e}")
                continue

        model = train_naive_bayes(X_train_sample, y_train_sample)
        if model is None:
            continue
        # 初始化混淆矩阵
        tp = fp = tn = fn = 0
        for features, true_label in zip(X_test_all, y_test_all):
            pred = predict(features, model,ALPHA)
            if true_label == 'spam':
                if pred == 'spam':
                    tp += 1
                else:
                    fn += 1
            else:
                if pred == 'ham':
                    tn += 1
                else:
                    fp += 1

        # 计算准确率、精确率、召回率、F1值
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        metrics['accuracy'].append(accuracy)
        metrics['precision'].append(precision)
        metrics['recall'].append(recall)
        metrics['f1'].append(f1)
        metrics['confusion_matrix'].append({
            'TP': tp,
            'FP': fp,
            'TN': tn,
            'FN': fn
        })
        # 输出每一折的结果
        print(f"\nFold {fold + 1} Results:")
        print(f"Confusion Matrix:")
        print(f"{'':<10}{'Predicted Spam':<15}{'Predicted Ham':<15}")
        print(f"{'Actual Spam':<10}{tp:<15}{fn:<15}")
        print(f"{'Actual Ham':<10}{fp:<15}{tn:<15}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"Accuracy:  {accuracy:.4f}")

    # 输出5折交叉验证的平均结果
    print("\n\n=== Final Cross-Validation Results ===")
    print(f"Average Precision: {np.mean(metrics['precision']):.4f} ± {np.std(metrics['precision']):.4f}")
    print(f"Average Recall:    {np.mean(metrics['recall']):.4f} ± {np.std(metrics['recall']):.4f}")
    print(f"Average F1:        {np.mean(metrics['f1']):.4f} ± {np.std(metrics['f1']):.4f}")
    print(f"Average Accuracy:  {np.mean(metrics['accuracy']):.4f} ± {np.std(metrics['accuracy']):.4f}")

    sum_tp = sum(cm['TP'] for cm in metrics['confusion_matrix'])
    sum_fp = sum(cm['FP'] for cm in metrics['confusion_matrix'])
    sum_tn = sum(cm['TN'] for cm in metrics['confusion_matrix'])
    sum_fn = sum(cm['FN'] for cm in metrics['confusion_matrix'])
    # 输出平均的混淆矩阵
    print("\nAggregated Confusion Matrix:")
    print(f"{'':<10}{'Predicted Spam':<15}{'Predicted Ham':<15}")
    print(f"{'Actual Spam':<10}{sum_tp:<15}{sum_fn:<15}")
    print(f"{'Actual Ham':<10}{sum_fp:<15}{sum_tn:<15}")

def main():
    parser = argparse.ArgumentParser(description='Run Naive Bayes classifier with different feature extraction modes.')
    parser.add_argument('--mode', type=int, choices=[1, 2], default=1,
                       help='Mode 1: Basic feature extraction (default). Mode 2: Advanced feature extraction.')
    parser.add_argument('--json_path', type=str, default='data.json',
                       help='Path to the JSON file containing the dataset.')
    parser.add_argument('--advanced_param', type=str, default='D1+D2+M+W+C+E',
                       help='Advanced features to extract (e.g., D1 for week_date, D2 for date, M for mail, W for web, C for content, E for encoding).')
    parser.add_argument('--proportion', type=float, default=1.0,
                       help='Proportion of training data to sample (e.g., 0.05, 0.5, 1.0). Must be between 0.0 and 1.0.')
    parser.add_argument('--alpha', type=float, default=1.0,
                       help='parameter for Laplace smoothing')
    args = parser.parse_args()

    # 验证proportion的范围
    if not (0.0 < args.proportion <= 1.0):
        parser.error("proportion must be a float in the range (0.0, 1.0]")

    X, y = load_data(args.json_path, args.mode, args.advanced_param)

    print(f"\n\nProcessing with {args.proportion * 100}% of training data...")
    if args.mode==1:
        print("Using basic word_bag model...\n")
    else:
        print("Using advanced multi_feature model...\n")
        
    evaluate_model(X, y, args.proportion,args.alpha)

if __name__ == "__main__":
    main()