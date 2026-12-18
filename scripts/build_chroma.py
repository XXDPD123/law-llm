"""Chroma版知识库:把3535道真题灌进持久库"""
#图结构找到相似的，贪心算法
import json

import chromadb
import numpy as np

KB = "/home/xingxing/law-llm/data/processed/law_exam_v2_train.json"
VEC = "/home/xingxing/law-llm/data/processed/kb_vectors.npy"
DB_DIR = "/home/xingxing/law-llm/data/chroma_db"

# 1.复用现成的向量——不用重新embed(你敲过的kb_vectors.npy直接吃)
vecs = np.load(VEC)
kb = json.load(open(KB, encoding="utf-8"))
texts = [d["instruction"] + "\n" + d["input"] for d in kb] 

# 2.连Chroma:本地持久目录(数据落盘,重启不丢)
client = chromadb.PersistentClient(path=DB_DIR)
col = client.get_or_create_collection("law_kb", metadata={"hnsw:space": "cosine"})

# 3.分批灌库:每条=编号(id)+向量(embedding)+原文(document)
B = 1000
for i in range(0, len(texts), B):
    col.upsert(
        ids=[str(j) for j in range(i, min(i + B, len(texts)))],
        embeddings=vecs[i:i + B].tolist(),
        documents=texts[i:i + B],
    )
print(f"已入库: {col.count()} 条")