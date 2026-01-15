import streamlit as st
import pandas as pd
import orjson as json
import os
from ragatouille import RAGPretrainedModel
import re
from typing import Optional
from uuid import uuid4

model_path = "model/colbertv2.0"
base_data = "./data/collection.tsv"
RAG_search = None


_whitespace_re = re.compile(r'\s+')

def _clean_text(s: Optional[str]) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s)
    s = s.replace('\r', ' ').replace('\n', ' ').replace('\t', ' ')
    s = _whitespace_re.sub(' ', s).strip()
    return s

def prepare_colbert_data(input_file: str, output_dir: str = "./data", output_format: str = "tsv"):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(input_file)
    print(f"[info] 读取数据: {len(df)} 条商品")

    required_cols = ["id", "title", "description"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"输入文件缺少必要字段: {c}")

    total = 0

    out_path = os.path.join(output_dir, "collection.tsv")
    with open(out_path, "w", encoding="utf-8") as fw:
        for idx, row in df.iterrows():
            total += 1
            pid = row['id']
            title = _clean_text(row.get('title', ''))
            description = _clean_text(row.get('description', ''))
            passage = f"{title} {description}".strip()
            # 写入严格两列，使用制表符分隔
            fw.write(f"{pid}\t{passage}\n")

        print(f"✅ 已生成 {out_path}")

    # 保存 product_info.json（保留原始 title/description，便于后续查看）
    id_to_text = {}
    for idx, row in df.iterrows():
        pid = row['id']
        if pd.isna(pid):
            continue
        id_to_text[str(pid)] = {
            'title': None if pd.isna(row.get('title')) else str(row.get('title')),
            'description': None if pd.isna(row.get('description')) else str(row.get('description'))
        }

    info_path = os.path.join(output_dir, "collection.json")
    with open(info_path, "wb", encoding="utf-8") as f:
        f.write(json.dumps(id_to_text, option=json.OPT_INDENT_2))

    print(f"✅ 已生成 {info_path}")
    return total

def load_data():
    df = pd.read_csv(
        "data/collection.tsv", 
        sep="\t", 
        header=None, 
        names=["product_id","passage"], 
        encoding="utf-8"
    ).dropna(subset=["passage"]).loc[lambda x: x["passage"].str.strip()!=""]
    for filename in os.listdir("./data/upload"):
        if filename.endswith(".tsv"):
            new_df = pd.concat([df, pd.read_csv(f"./data/upload/{filename}", sep="\t", header=None, names=["product_id","passage"], encoding="utf-8")])
            df = pd.concat([df, new_df])

    metadata = json.loads(open("./data/collection.json", "rb").read())
    for filename in os.listdir("./data/upload"):
        if filename.endswith(".json"):
            new_metadata = json.loads(open(f"./data/upload/{filename}", "rb").read())
            metadata.update(new_metadata)
    return df, metadata


def create_index(RAG):
    df, metadata = load_data()
    df: pd.DataFrame
    metadata: dict
    documents = df['passage'].tolist()
    document_ids = df['product_id'].tolist()
    # document_metadata = [metadata[str(doc_id)] for doc_id in document_ids]
    index_path = RAG.index(
        index_name="product_index",
        collection=documents,
        document_ids=document_ids,
        max_document_length=256,
        split_documents=True,
    )
    print("[[[[[[[成功构建索引]]]]]]]")

def search_query(query, k=5):
    global RAG_search
    if RAG_search is None:
        RAG_search = RAGPretrainedModel.from_index("./index/colbert/indexes/product_index")
    return RAG_search.search(query, k=k)

def add_document(product_id, title, description):
    global RAG_search
    documents, metadata = load_data()
    document_ids = documents['product_id'].tolist()
    documents = documents['passage'].tolist()
    documents.append(f"{title} {description}")
    document_ids.append(product_id)
    RAG = RAGPretrainedModel.from_pretrained(model_path)
    RAG.index(
        index_name="product_index",
        collection=documents,
        document_ids=document_ids,
        max_document_length=256,
        split_documents=True,
    )
    metadata[product_id] = {
        "title": title,
        "description": description
    }
    print("Added")

# create_index(RAG)

st.set_page_config(page_title="RAG 搜索系统", layout="wide")

st.title("🔍 RAG 搜索系统")

# ==================== 第一部分：添加文档 ====================
st.header("📝 添加新商品")

col1, col2, col3 = st.columns(3)

with col1:
    product_id = st.text_input("Product ID", placeholder="输入商品ID")

with col2:
    title = st.text_input("Title", placeholder="输入商品标题")

with col3:
    description = st.text_area("Description", placeholder="输入商品描述", height=100)

# 添加文档按钮
if st.button("➕ Add Document", use_container_width=True, type="primary"):
    if product_id and title and description:
        with st.spinner("正在添加文档..."):
            add_document(product_id, title, description)
        st.success(f"✅ 成功添加商品: {product_id}")
    else:
        st.warning("⚠️ 请填写所有字段")

st.divider()

# ==================== 第二部分：搜索 ====================
st.header("🔎 搜索商品")

search_query_input = st.text_input(
    "搜索关键词",
    placeholder="输入搜索关键词..."
)

col_search, col_spacer = st.columns([1, 4])

with col_search:
    search_button = st.button("🔍 Search", use_container_width=True, type="secondary")

# 显示搜索结果
if search_button:
    if search_query_input.strip():
        with st.spinner("正在搜索..."):
            print("-----------" + search_query_input)
            results = search_query(search_query_input, k=5)
            print(results)
        st.subheader("搜索结果")
        
        if results and len(results) > 0:
            # 创建结果表格
            result_data = []
            for idx, result in enumerate(results, 1):
                result_data.append({
                    "排名": idx,
                    "Product ID": result.get("document_id", "N/A"),
                    "内容": result.get("content", "N/A")[:100] + "...",
                    "相关度": f"{result.get('score', 0):.4f}"
                })
        
            df_results = pd.DataFrame(result_data)
            st.dataframe(df_results, use_container_width=True, hide_index=True)
            
            # 显示详细信息
            st.subheader("详细结果")
            for idx, result in enumerate(results, 1):
                with st.expander(f"结果 {idx}: {result.get('doc_id', 'N/A')}"):
                    col_score, col_content = st.columns([1, 3])
                    
                    with col_score:
                        st.metric("相关度分数", f"{result.get('score', 0):.4f}")
                    
                    with col_content:
                        st.write("**内容:**")
                        st.text(result.get("content", "N/A"))
        else:
            st.info("未找到相关结果")
    else:
        st.warning("⚠️ 请输入搜索关键词")

# ==================== 页脚 ====================
st.divider()
st.caption("💡 提示: 使用关键词搜索相关商品")