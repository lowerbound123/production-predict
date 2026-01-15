import os
import json
import gzip
import urllib.request
from pathlib import Path

def download_miracl_dataset(language="zh", output_dir="./data/miracl"):
    """
    下载MIRACL数据集
    
    MIRACL: Multilingual Information Retrieval Across Countries and Languages
    包含18种语言，包括中文(zh)和英文(en)
    
    Args:
        language: 语言代码 ('zh', 'en', 等)
        output_dir: 输出目录
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    # MIRACL数据集URL
    base_url = "https://huggingface.co/datasets/miracl/miracl/resolve/main/miracl-corpus-v1.0-{lang}"
    
    files_to_download = {
        'corpus': f"{language}/corpus.jsonl.gz",
        'queries_train': f"{language}/queries.train.tsv",
        'queries_dev': f"{language}/queries.dev.tsv",
        'qrels_train': f"{language}/qrels.train.tsv",
        'qrels_dev': f"{language}/qrels.dev.tsv",
    }
    
    print(f"📥 正在下载 MIRACL {language} 数据集...")
    
    for file_type, file_path in files_to_download.items():
        url = base_url.format(lang=language) + "/" + file_path
        output_path = os.path.join(output_dir, file_path.split('/')[-1])
        
        print(f"  下载 {file_type}...")
        
        try:
            urllib.request.urlretrieve(url, output_path)
            
            # 如果是.gz文件，解压
            if output_path.endswith('.gz'):
                with gzip.open(output_path, 'rb') as f_in:
                    with open(output_path[:-3], 'wb') as f_out:
                        f_out.write(f_in.read())
                os.remove(output_path)
                print(f"    ✅ {file_type} 已解压")
            else:
                print(f"    ✅ {file_type} 已下载")
        
        except Exception as e:
            print(f"    ❌ {file_type} 下载失败: {str(e)}")
    
    print(f"✅ MIRACL {language} 数据集下载完成")

def prepare_colbert_training_data(
    corpus_path,
    queries_path,
    qrels_path,
    output_dir="./data/colbert_training"
):
    """
    将MIRACL数据转换为ColBERT训练格式
    
    输出格式:
    - collection.tsv: pid\tpassage
    - queries.tsv: qid\tquery
    - triples.jsonl: [qid, pid_positive, pid_negative]
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("📊 准备ColBERT训练数据...")
    
    # 第1步：加载语料库
    print("  加载语料库...")
    corpus = {}
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            doc = json.loads(line)
            corpus[doc['docid']] = doc['text']
    
    print(f"    ✅ 加载 {len(corpus)} 条文档")
    
    # 第2步：加载查询
    print("  加载查询...")
    queries = {}
    with open(queries_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            queries[parts[0]] = parts[1]
    
    print(f"    ✅ 加载 {len(queries)} 条查询")
    
    # 第3步：加载相关性判断
    print("  加载相关性判断...")
    qrels = {}
    with open(qrels_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            qid, _, docid, rel = parts[0], parts[1], parts[2], int(parts[3])
            if rel > 0:  # 只保留相关的
                if qid not in qrels:
                    qrels[qid] = []
                qrels[qid].append(docid)
    
    print(f"    ✅ 加载 {len(qrels)} 条查询的相关文档")
    
    # 第4步：生成collection.tsv
    print("  生成 collection.tsv...")
    with open(os.path.join(output_dir, 'collection.tsv'), 'w', encoding='utf-8') as f:
        for docid, text in corpus.items():
            f.write(f"{docid}\t{text}\n")
    
    # 第5步：生成queries.tsv
    print("  生成 queries.tsv...")
    with open(os.path.join(output_dir, 'queries.tsv'), 'w', encoding='utf-8') as f:
        for qid, query in queries.items():
            f.write(f"{qid}\t{query}\n")
    
    # 第6步：生成triples.jsonl
    print("  生成 triples.jsonl...")
    import random
    
    triples_count = 0
    with open(os.path.join(output_dir, 'triples.jsonl'), 'w', encoding='utf-8') as f:
        for qid, positive_docs in qrels.items():
            if qid not in queries:
                continue
            
            # 为每个查询生成多个三元组（多个负样本）
            for pos_doc in positive_docs:
                # 随机选择负样本
                neg_doc = random.choice(list(corpus.keys()))
                while neg_doc in positive_docs:
                    neg_doc = random.choice(list(corpus.keys()))
                
                triple = [qid, pos_doc, neg_doc]
                f.write(json.dumps(triple) + '\n')
                triples_count += 1
    
    print(f"    ✅ 生成 {triples_count} 个三元组")
    
    print(f"\n✅ 数据准备完成！")
    print(f"  - collection.tsv: {len(corpus)} 条文档")
    print(f"  - queries.tsv: {len(queries)} 条查询")
    print(f"  - triples.jsonl: {triples_count} 个三元组")

if __name__ == "__main__":
    # 下载中文MIRACL数据集
    print("=" * 60)
    print("🌍 下载MIRACL多语言数据集")
    print("=" * 60)
    
    download_miracl_dataset(language="zh", output_dir="./data/miracl/zh")
    
    # 准备ColBERT训练数据
    print("\n" + "=" * 60)
    print("📊 准备ColBERT训练数据")
    print("=" * 60)
    
    prepare_colbert_training_data(
        corpus_path="./data/miracl/zh/corpus.jsonl",
        queries_path="./data/miracl/zh/queries.train.tsv",
        qrels_path="./data/miracl/zh/qrels.train.tsv",
        output_dir="./data/colbert_training"
    )

