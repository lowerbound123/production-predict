import pandas as pd
from ragatouille import RAGPretrainedModel

# 1. 读取TSV文件
# df = pd.read_csv("./data/collection.tsv", sep="\t")
# df = pd.read_csv("./data/collection.tsv", sep="\t", header=None, names=["product_id","passage"], encoding="utf-8").dropna(subset=["passage"]).loc[lambda x: x["passage"].str.strip()!=""]
df = pd.read_csv("./data/collection.tsv", sep="\t", header=None, names=["product_id","passage"], encoding="utf-8").dropna(subset=["passage"]).loc[lambda x: x["passage"].str.strip()!=""]
print(df['passage'].isna().sum(), "missing passages")
print(df[df['passage'].isna()].head())
# 还检查空字符串
print((df['passage'].str.strip() == "").sum(), "empty passages")

# 2. 提取passage列作为文档集合
documents = df['passage'].tolist()

# 3. 使用product_id作为document_id
document_ids = df['product_id'].tolist()

# 4. 加载预训练的ColBERT2.0模型
RAG = RAGPretrainedModel.from_pretrained("model/colbertv2.0")

# 5. 创建索引
index_path = RAG.index(
    index_name="product_index",
    collection=documents,
    document_ids=document_ids,
    max_document_length=180,
    split_documents=True
)

print(f"索引已创建，路径为: {index_path}")

