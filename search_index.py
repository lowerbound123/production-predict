from ragatouille import RAGPretrainedModel
# 1. 加载已创建的索引
RAG = RAGPretrainedModel.from_index(".ragatouille/colbert/indexes/product_index")

# 2. 执行查询
query = "DOG DOG DOG DOG"
results = RAG.search(query, k=5)  # 返回前5个结果

# 3. 处理搜索结果
for result in results:
    print(f"产品ID: {result['document_id']}")
    print(f"相关性分数: {result['score']:.4f}")
    print(f"内容: {result['content']}")
    print("-" * 50)

