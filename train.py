import os
from pathlib import Path
from ragatouille import RAGTrainer

if __name__ == "__main__":
    # ==================== 配置部分 ====================
    # 选择语言和数据源
    LANGUAGE = "english"  # 修改为你需要的语言: english, chinese, german, french, spanish等
    DATA_SOURCE = "google"  # 或 "helsinki"
    
    # 设置路径
    data_base_dir = f"data/{DATA_SOURCE}"
    collections_dir = os.path.join(data_base_dir, "collections")
    queries_train_dir = os.path.join(data_base_dir, "queries", "train")
    output_dir = "output/colbert_trained"
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 80)
    print(f"mMARCO 训练脚本")
    print("=" * 80)
    print(f"语言: {LANGUAGE}")
    print(f"数据源: {DATA_SOURCE}")
    print(f"输出目录: {output_dir}\n")
    
    # ==================== 加载数据 ====================
    print("=" * 80)
    print("第1步: 加载数据")
    print("=" * 80)
    
    # 1. 加载文档集合
    collection_file = os.path.join(collections_dir, f"{LANGUAGE}_collection.tsv")
    print(f"\n加载文档: {collection_file}")
    
    docs_dict = {}
    if os.path.exists(collection_file):
        try:
            with open(collection_file, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i % 100000 == 0 and i > 0:
                        print(f"  已处理 {i:,} 个文档...")
                    
                    parts = line.strip().split('\t', 1)
                    if len(parts) >= 2:
                        doc_id, doc_text = parts[0], parts[1]
                        docs_dict[doc_id] = doc_text
            
            print(f"✓ 已加载 {len(docs_dict):,} 个文档")
        except Exception as e:
            print(f"✗ 加载文档失败: {e}")
            exit(1)
    else:
        print(f"✗ 文件不存在: {collection_file}")
        print(f"可用的语言: {[f.replace('_collection.tsv', '') for f in os.listdir(collections_dir) if f.endswith('_collection.tsv')]}")
        exit(1)
    
    # 2. 加载训练查询
    queries_file = os.path.join(queries_train_dir, f"{LANGUAGE}_queries.train.tsv")
    print(f"\n加载查询: {queries_file}")
    
    queries_dict = {}
    if os.path.exists(queries_file):
        try:
            with open(queries_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t', 1)
                    if len(parts) >= 2:
                        query_id, query_text = parts[0], parts[1]
                        queries_dict[query_id] = query_text
            
            print(f"✓ 已加载 {len(queries_dict):,} 个查询")
        except Exception as e:
            print(f"✗ 加载查询失败: {e}")
            exit(1)
    else:
        print(f"✗ 文件不存在: {queries_file}")
        exit(1)
    
    # 3. 加载三元组数据 (query_id, positive_doc_id, negative_doc_id)
    triples_file = "data/triples.train.ids.small.tsv"
    print(f"\n加载三元组: {triples_file}")
    
    training_pairs = []
    if os.path.exists(triples_file):
        try:
            with open(triples_file, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i % 100000 == 0 and i > 0:
                        print(f"  已处理 {i:,} 行...")
                    
                    parts = line.strip().split('\t')
                    if len(parts) >= 3:
                        query_id = parts[0]
                        pos_doc_id = parts[1]
                        # neg_doc_id = parts[2]  # 暂不使用，RAGatouille会自动挖掘
                        
                        # 检查数据完整性
                        if query_id in queries_dict and pos_doc_id in docs_dict:
                            query_text = queries_dict[query_id]
                            pos_doc_text = docs_dict[pos_doc_id]
                            # 创建查询-文档对，RAGatouille会自动处理负样本
                            training_pairs.append((query_text, pos_doc_text))
            
            print(f"✓ 生成了 {len(training_pairs):,} 个训练对")
        except Exception as e:
            print(f"✗ 加载三元组失败: {e}")
            exit(1)
    else:
        print(f"✗ 文件不存在: {triples_file}")
        exit(1)
    
    # 检查数据完整性
    if len(training_pairs) == 0:
        print("\n✗ 错误: 没有生成任何训练对!")
        exit(1)
    
    # ==================== 初始化训练器 ====================
    print("\n" + "=" * 80)
    print("第2步: 初始化训练器")
    print("=" * 80)
    
    pretrained_model = "colbert-ir/colbertv2.0"
    
    print(f"\n初始化RAGTrainer...")
    print(f"  模型: {pretrained_model}")
    
    try:
        trainer = RAGTrainer(
            model_name=f"colbert_mmarco_{LANGUAGE}",
            pretrained_model_name=pretrained_model,
            n_usable_gpus=-1  # 自动使用所有可用GPU
        )
        print("✓ 训练器初始化成功")
    except Exception as e:
        print(f"✗ 训练器初始化失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    # ==================== 准备训练数据 ====================
    print("\n" + "=" * 80)
    print("第3步: 准备训练数据")
    print("=" * 80)
    
    all_documents = list(docs_dict.values())
    processed_data_path = os.path.join(output_dir, "processed_data")
    
    print(f"\n数据统计:")
    print(f"  训练对数: {len(training_pairs):,}")
    print(f"  文档总数: {len(all_documents):,}")
    print(f"  处理输出路径: {processed_data_path}")
    
    try:
        print("\n开始数据处理...")
        trainer.prepare_training_data(
            raw_data=training_pairs,
            all_documents=all_documents,
            data_out_path=processed_data_path,
            num_new_negatives=10,  # 每个查询生成10个困难负样本
            hard_negative_minimum_rank=10,  # 从BM25排名前10之外选择困难负样本
            mine_hard_negatives=True,  # 启用困难负样本挖掘
            hard_negative_model_size="small"  # 使用小模型加快速度
        )
        print("✓ 训练数据准备完成")
    except Exception as e:
        print(f"✗ 数据准备失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    # ==================== 执行训练 ====================
    print("\n" + "=" * 80)
    print("第4步: 开始训练")
    print("=" * 80)
    
    print("\n训练参数:")
    print("  batch_size: 32")
    print("  learning_rate: 5e-6")
    print("  maxsteps: 500000")
    print("  dim: 128")
    print("  doc_maxlen: 256")
    print("  warmup_steps: auto (10% of total)")
    
    try:
        print("\n开始训练模型...")
        model_path = trainer.train(
            batch_size=32,
            nbits=2,
            maxsteps=500000,
            use_ib_negatives=True,
            learning_rate=5e-6,
            dim=128,
            doc_maxlen=256,
            use_relu=False,
            warmup_steps="auto",
            accumsteps=1
        )
        
        print("\n" + "=" * 80)
        print("✓ 训练完成!")
        print("=" * 80)
        print(f"\n模型保存在: {model_path}")
        print(f"输出目录: {output_dir}")
        
    except Exception as e:
        print(f"✗ 训练失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

