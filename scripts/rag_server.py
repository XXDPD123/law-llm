"""RAG服务:检索用本地bge+Chroma,生成走vLLM的OpenAI接口"""
import json

import chromadb
import torch
import requests as rq
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer

BGE = "/home/xingxing/models/bge-small-zh-v1.5"
LLM_API = "http://127.0.0.1:8001/v1/chat/completions"
MODEL_NAME = "qwen3-1.7B-law-rank32"    # = vllm serve 路径的最后一段
KB = "/home/xingxing/law-llm/data/processed/law_exam_v2_train.json"
DB_DIR = "/home/xingxing/law-llm/data/chroma_db"

app = FastAPI(title="Law-LLM RAG 服务")

class AskRequest(BaseModel):
    question: str

bge_tok = AutoTokenizer.from_pretrained(BGE)
bge = AutoModel.from_pretrained(BGE, device_map="cuda").eval()
col = chromadb.PersistentClient(path=DB_DIR).get_collection("law_kb")
kb = json.load(open(KB, encoding="utf-8"))

def embed_one(text):
    enc = bge_tok(text, truncation=True, max_length=512, return_tensors="pt").to(bge.device)
    with torch.no_grad():
        out = bge(**enc)
        v = out.last_hidden_state[:, 0]
        v = torch.nn.functional.normalize(v, dim=-1)
    return v[0].cpu().numpy()

@app.post("/ask")
def ask(req: AskRequest):
    qv = embed_one(req.question)
    res = col.query(query_embeddings=[qv.tolist()], n_results=3)
    refs = []
    for j in res["ids"][0]:
        kb_d = kb[int(j)]
        refs.append("参考真题:" + kb_d["instruction"] + "\n" + kb_d["input"]
                    + "\n标准答案:" + kb_d["output"])
    prompt_text = "\n\n".join(refs) + "\n\n现在请回答这道新题:\n" + req.question
    r = rq.post(LLM_API, json={
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": 256,
        "temperature": 0,
    }, timeout=300)
    r.raise_for_status()
    answer = r.json()["choices"][0]["message"]["content"]
    return {"answer": answer, "ref_ids": res["ids"][0]}