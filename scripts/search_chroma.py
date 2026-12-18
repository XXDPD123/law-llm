"""双引擎对账:同一道题,numpy手写版和Chroma必须捞出同样的top-3"""
import json

import chromadb
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BGE = "/home/xingxing/models/bge-small-zh-v1.5"
VEC = "/home/xingxing/law-llm/data/processed/kb_vectors.npy"
KB = "/home/xingxing/law-llm/data/processed/law_exam_v2_train.json"
EVAL_PATH = "/home/xingxing/law-llm/data/processed/law_exam_v1_eval.json"
DB_DIR = "/home/xingxing/law-llm/data/chroma_db"

bge_tok = AutoTokenizer.from_pretrained(BGE)
bge = AutoModel.from_pretrained(BGE, device_map="cuda").eval()

def embed_one(text):
    enc = bge_tok(text, truncation=True, max_length=512, return_tensors="pt").to(bge.device)
    with torch.no_grad():
        out = bge(**enc)
        v = out.last_hidden_state[:, 0]
        v = torch.nn.functional.normalize(v, dim=-1)
    return v[0].cpu().numpy()

vecs = np.load(VEC)
col = chromadb.PersistentClient(path=DB_DIR).get_collection("law_kb")
data = json.load(open(EVAL_PATH, encoding="utf-8"))

# 拿评测集前3道题,两台引擎各查一次
for d in data[:3]:
    q = d["instruction"] + "\n" + d["input"]
    qv = embed_one(q)
    top_np = np.argsort(-(vecs @ qv))[:3].tolist()          # 引擎A:你手写的点积
    res = col.query(query_embeddings=[qv.tolist()], n_results=3)
    top_ch = [int(i) for i in res["ids"][0]]                # 引擎B:Chroma
    print(f"numpy: {top_np} | chroma: {top_ch} | 一致: {top_np == top_ch}")