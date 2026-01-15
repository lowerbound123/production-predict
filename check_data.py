import os

data_dir = "data/mmarco"

print("检查数据文件格式...\n")

# 检查collection.tsv
collection_file = os.path.join(data_dir, "collection.tsv")
if os.path.exists(collection_file):
    print(f"collection.tsv 前5行:")
    with open(collection_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i < 5:
                parts = line.strip().split('\t')
                print(f"  行{i+1}: {len(parts)} 列, doc_id={parts[0]}, text_len={len(parts[1]) if len(parts) > 1 else 0}")
            else:
                break
else:
    print(f"✗ {collection_file} 不存在")

print()

# 检查queries.train.tsv
queries_file = os.path.join(data_dir, "queries.train.tsv")
if os.path.exists(queries_file):
    print(f"queries.train.tsv 前5行:")
    with open(queries_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i < 5:
                parts = line.strip().split('\t')
                print(f"  行{i+1}: {len(parts)} 列, query_id={parts[0]}, text={parts[1][:50] if len(parts) > 1 else ''}")
            else:
                break
else:
    print(f"✗ {queries_file} 不存在")

print()

# 检查qrels.train.tsv
qrels_file = os.path.join(data_dir, "qrels.train.tsv")
if os.path.exists(qrels_file):
    print(f"qrels.train.tsv 前5行:")
    with open(qrels_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i < 5:
                parts = line.strip().split('\t')
                print(f"  行{i+1}: {len(parts)} 列, {line.strip()[:80]}")
            else:
                break
else:
    print(f"✗ {qrels_file} 不存在")

