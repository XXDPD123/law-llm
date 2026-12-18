"""RAG第1步:把3535条真题变成向量知识库(外挂书架)"""
import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BGE = "/home/xingxing/models/bge-small-zh-v1.5"
KB = "/home/xingxing/law-llm/data/processed/law_exam_v2_train.json"
OUT = "/home/xingxing/law-llm/data/processed/kb_vectors.npy"

tokenizer = AutoTokenizer.from_pretrained(BGE)
model = AutoModel.from_pretrained(BGE, device_map="cuda")
model.eval()

data = json.load(open(KB, encoding="utf-8"))
texts = [d["instruction"] + "\n" + d["input"] for d in data]
print(f"知识库规模: {len(texts)}条真题")
vecs = []
B = 64   # 每批64条
with torch.no_grad():
    for i in range(0, len(texts), B):
        enc = tokenizer(
            texts[i:i+B], padding=True, truncation=True,
            max_length=512, return_tensors="pt",
        ).to(model.device)
        out = model(**enc)
        emb = out.last_hidden_state[:, 0]                  # CLS pooling
        emb = torch.nn.functional.normalize(emb, dim=-1)   # L2归一化
        vecs.append(emb.float().cpu())
        if (i // B) % 5 == 0:
            print(f"  {i + len(texts[i:i+B])}/{len(texts)}")
    
vecs = torch.cat(vecs).numpy()
np.save(OUT, vecs)
print(f"\n完成: {vecs.shape} → {OUT}")
sims = (vecs[:5] @ vecs[0]).round(3)
print("自检(第1题与自身的相似度应≈1.0,其余<1):", sims)