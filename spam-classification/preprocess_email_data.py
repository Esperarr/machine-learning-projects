import json
import argparse
from email.parser import Parser
from tqdm import tqdm
import nltk
import bs4
from nltk.corpus import stopwords
from urllib.parse import unquote

# 下载nltk的停用词和分词器
nltk.download('punkt')
nltk.download('stopwords')
stopwords_set = set(stopwords.words('english'))
# 常见的文本编码格式，用于解析邮件内容
encodings = ['utf-8', 'gbk', 'iso-8859-1', 'cp1252', 'euc-jp', 'big5', 'shift_jis', 'utf-16', 'utf-32', 'koi8-r', 'iso-8859-5', 'windows-1251', 'iso-8859-2', 'cp1257']
# 常见邮件客户端
mailer_map = ["outlook", "gmail", "bat", "frobozz", "devmail", "exchange", "thunderbird", "yahoo", "foxmail", "realmstone","localhost"]

def extract_text(email_content):
    #提取邮件中的纯文本和HTML内容，参考https://github.com/zrporz/THU-CST-Undergraduate/blob/main/%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E6%A6%82%E8%AE%BA/%E5%AE%9E%E9%AA%8C/lab1%E6%9C%B4%E7%B4%A0%E8%B4%9D%E5%8F%B6%E6%96%AF/build_dataset.py
    email = Parser().parsestr(email_content)
    plain = []
    html = []

    def get_payload(part):
        payload = part.get_payload(decode=True)
        if payload:
            for enc in encodings:
                try:
                    return payload.decode(enc, 'replace')
                except:
                    continue
            return payload.decode('utf-8', 'replace')
        return None

    if email.is_multipart():#判断是否为多部分邮件
        # 遍历所有部分
        for part in email.walk():
            ctype = part.get_content_type()
            disposition = part.get('Content-Disposition')
            if not disposition:
                decoded = get_payload(part)
                if decoded:
                    if ctype == 'text/plain':
                        plain.append(decoded)
                    elif ctype == 'text/html':
                        html.append(decoded)
    else:
        # 单部分邮件
        decoded = get_payload(email)
        if decoded:
            ctype = email.get_content_type()
            if ctype == 'text/plain':
                plain.append(decoded)
            elif ctype == 'text/html':
                html.append(decoded)
    return plain, html

def clean_text_data(texts):
    # 清洗文本数据，去除停用词并转小写
    cleaned = []
    for text in texts:
        if text:
            words = nltk.word_tokenize(text)
            filtered = [word.lower() for word in words if word.isalpha() and word.lower() not in stopwords_set]
            cleaned.append(filtered)
    return cleaned

def extract_email_metadata(email):
    # 提取邮件的元数据
    # 提取接收服务器信息
    received = email.get('Received')
    router = None
    if received:
        parts = received.split()
        if len(parts) > 1 and '.' in parts[1]:
            router = parts[1].split('.')[1]
    # 提取发件邮箱信息
    xmailer = email.get('X-Mailer')
    mailer = None
    if xmailer:
        xmailer_lower = xmailer.lower()
        for m in mailer_map:
            if m in xmailer_lower:
                mailer = m
                break
    # 提取日期信息
    date = email.get('Date')
    date_tuple = None
    if date:
        try:
            date_parts = date.split()
            date_tuple = (date_parts[0].strip(','), date_parts[-2].split(':')[0])
        except:
            pass
    return router, mailer, date_tuple

def process_dataset(label_path, data_path, output_path):
    # 处理数据集并保存为JSON
    dataset = {}
    with open(label_path, 'r') as f:
        lines = f.readlines()
    for line in tqdm(lines):# 显示进度条
        label, path = line.strip().split(' ')
        path = data_path+path[2:]
        content = None
        for enc in encodings:
            try:
                with open(path, 'r', encoding=enc, errors='replace') as f:
                    content = f.read()
                break
            except:
                continue
        if not content:
            continue
        
        email = Parser().parsestr(content)
        router, mailer, date = extract_email_metadata(email)
        plain, html = extract_text(content)
        plain = [p for p in plain if p]
        html = [h for h in html if h]
        # 解析邮件内容
        processed_plain = clean_text_data(plain)
        processed_html = []
        for h in html:
            soup = bs4.BeautifulSoup(h, 'html.parser')
            text = soup.get_text()
            processed_html.extend(clean_text_data([text]))
        # 邮件解析出的信息
        dataset[path.strip()] = {
            'label': label,
            'content_words': processed_plain + processed_html,
            'xmail_address': mailer,
            'web_router_address': router,
            'time_sent': date,
            'encoding': enc
        }
    # 保存数据
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=4)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Process email data into a dataset.')
    parser.add_argument('--label_path', type=str, default='data/trec06p/label/index', help='Path to the label file')
    parser.add_argument('--data_path', type=str, default='data/trec06p', help='Path to the data directory')
    parser.add_argument('--output_path', type=str, default='data.json', help='Output JSON file path')
    args = parser.parse_args()
    process_dataset(args.label_path, args.data_path, args.output_path)