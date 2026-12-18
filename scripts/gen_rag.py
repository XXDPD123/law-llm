"""RAG开卷考试:检索3道相似真题塞进prompt,用合并冠军作答"""
import json

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

BGE = "/home/xingxing/models/bge-small-zh-v1.5"
LLM = "/home/xingxing/law-llm/saves/qwen3-1.7B-law-rank32"
KB = "/home/xingxing/law-llm/data/processed/law_exam_v2_train.json"
VEC = "/home/xingxing/law-llm/data/processed/kb_vectors.npy"#知识向量库
EVAL_PATH = "/home/xingxing/law-llm/data/processed/law_exam_v1_eval.json"
OUT = "/home/xingxing/law-llm/eval/results/rag_test.jsonl"
TOP_K = 3

vecs = np.load(VEC)
kb = json.load(open(KB, encoding="utf-8"))

bge_tok = AutoTokenizer.from_pretrained(BGE)
bge = AutoModel.from_pretrained(BGE, device_map="cuda").eval()

def embed_one(text):
    enc = bge_tok(text, truncation=True, max_length=512, return_tensors="pt").to(bge.device)
    with torch.no_grad():
        out = bge(**enc)
        v = out.last_hidden_state[:, 0]
        v = torch.nn.functional.normalize(v, dim=-1)
    return v[0].cpu().numpy()

tok = AutoTokenizer.from_pretrained(LLM)
llm = AutoModelForCausalLM.from_pretrained(LLM, torch_dtype=torch.bfloat16, device_map="auto").eval()

data = json.load(open(EVAL_PATH, encoding="utf-8"))

with open(OUT, "w", encoding="utf-8") as f:
    for i, d in enumerate(data):
        question = d["instruction"] + "\n" + d["input"]
        # ★检索三行(新知识):
        qv = embed_one(question)          # 新题变向量
        sims = vecs @ qv                  # 一次矩阵乘法=和3535道题全部比完相似度
        top = np.argsort(-sims)[:TOP_K]  # 按相似度降序排,取前3名的题号
        # ★拼开卷卷子:3道参考真题(带标准答案) + 新题
        refs = []
        for j in top:
            kb_d = kb[int(j)]
            refs.append(
                "参考真题:" + kb_d["instruction"] + "\n" + kb_d["input"]
                + "\n标准答案:" + kb_d["output"]
            )
        prompt_text = "\n\n".join(refs) + "\n\n现在请回答这道新题:\n" + question
        # 以下=gen_eval.py原封不动
        messages = [{"role": "user", "content": prompt_text}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tok(text, return_tensors="pt").to(llm.device)
        with torch.no_grad():
            out = llm.generate(**inputs, max_new_tokens=256, do_sample=False)
        answer = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        f.write(json.dumps({"gold": d["output"], "pred": answer}, ensure_ascii=False) + "\n")
        f.flush()
        if (i + 1) % 20 == 0:
            print(f"{i+1}/400")

print("完成!结果在", OUT)
