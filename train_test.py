import os
from pathlib import Path
from ragatouille import RAGTrainer
from collections import defaultdict

if __name__ == "__main__":
    data_root = Path("data/mmarco/data")
    
    # ============ 1. 加载数据 ============
    print("=" * 60)
    print("正在加载中文mMarco数据...")
    print("=" * 60)
    
    # 加载查询
    queries_train_path = data_root / "google/queries/train/chinese_queries.train.tsv"
    queries = {}
    with open(queries_train_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                queries[parts[0]] = parts[1]
    print(f"✓ 加载了 {len(queries):,} 个查询")
    
    # 加载文档
    collection_path = data_root / "google/collections/chinese_collection.tsv"
    documents = {}
    with open(collection_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                documents[parts[0]] = parts[1]
            
            if (line_num + 1) % 1000000 == 0:
                print(f"  已加载 {line_num + 1:,} 个文档...")
    
    print(f"✓ 加载了 {len(documents):,} 个文档")
    
    # ============ 2. 加载训练三元组 ============
    print("\n" + "=" * 60)
    print("加载训练三元组...")
    print("=" * 60)
    
    # 尝试加载小版本的三元组（如果存在）
    triples_path = data_root / "triples.train.ids.small.tsv"
    
    if not triples_path.exists():
        print(f"❌ 文件不存在: {triples_path}")
        print("\n可用的文件：")
        for f in data_root.glob("*.tsv"):
            print(f"  - {f.name}")
        exit(1)
    
    training_triplets = []
    skipped = 0
    
    with open(triples_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            parts = line.strip().split('\t')
            
            # 格式：qid pos_doc_id neg_doc_id
            if len(parts) >= 3:
                qid, pos_doc_id, neg_doc_id = parts[0], parts[1], parts[2]
                
                # 检查查询和文档是否存在
                if qid not in queries:
                    skipped += 1
                    continue
                
                if pos_doc_id not in documents or neg_doc_id not in documents:
                    skipped += 1
                    continue
                
                query = queries[qid]
                pos_doc = documents[pos_doc_id]
                neg_doc = documents[neg_doc_id]
                
                training_triplets.append((query, pos_doc, neg_doc))
            
            # 进度显示
            if (line_num + 1) % 100000 == 0:
                print(f"  已处理 {line_num + 1:,} 行，生成了 {len(training_triplets):,} 个三元组...")
            
            # 限制数据量以加快训练
            if len(training_triplets) >= 1000000:
                break
    
    print(f"✓ 生成了 {len(training_triplets):,} 个训练三元组")
    print(f"  (跳过了 {skipped:,} 个无效三元组)")
    
    if len(training_triplets) == 0:
        print("❌ 错误：没有生成任何训练三元组！")
        print("\n调试信息：")
        print(f"  - 查询总数: {len(queries)}")
        print(f"  - 文档总数: {len(documents)}")
        exit(1)
    
    # ============ 3. 准备语料库 ============
    print("\n" + "=" * 60)
    print("准备语料库...")
    print("=" * 60)
    
    full_corpus = list(documents.values())[:5000]
    print(f"✓ 使用 {len(full_corpus):,} 个文档进行硬负例挖掘")
    
    # ============ 4. 训练模型 ============
    print("\n" + "=" * 60)
    print("初始化训练器...")
    print("=" * 60)
    
    trainer = RAGTrainer(
        model_name="ChineseColBERTv2",
        pretrained_model_name="./model/colbertv2.0",
    )
    
    print("准备训练数据...")
    trainer.prepare_training_data(
        raw_data=training_triplets,
        data_out_path="./data/chinese_training/",
        all_documents=full_corpus,
        mine_hard_negatives=False
    )
    
    print("\n" + "=" * 60)
    print("开始训练...")
    print("=" * 60)
    
    trainer.train(
        warmup_steps=100,
        maxsteps=1000
    )
    
    print("\n" + "=" * 60)
    print("✓ 训练完成！")
    print("=" * 60)
