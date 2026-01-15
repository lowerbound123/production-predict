import pandas as pd
import json
import os
import re
from typing import Optional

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

    info_path = os.path.join(output_dir, "product_info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(id_to_text, f, ensure_ascii=False, indent=2)

    print(f"✅ 已生成 {info_path}")
    return total


if __name__ == "__main__":
    input_file = "./data/train.csv"  # 修改为你的实际路径
    num_products = prepare_colbert_data(input_file, output_dir="./data", output_format="tsv")
    print(f"\n数据准备完成！共 {num_products} 条商品")
