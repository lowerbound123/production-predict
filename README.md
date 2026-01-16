## 简单使用介绍

初始化
```shell
uv sync
```
建立索引
```shell
uv run build_index.py
```
运行前端
```shell
streamlit run main.py
```
训练
```shell
uv run train.py
```
data文件夹中的train.csv collection.tsv等是用来建立索引的数据，训练数据请前往huggingface自行下载