"""通用考试脚本：python scripts/gen_eval.py <适配器路径> <输出文件>"""
import json
import sys
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ADAPTER = sys.argv[1]
OUT = sys.argv[2]
MODEL = sys.argv[3] if len(sys.argv) > 3 else "/home/xingxing/models/Qwen3-1.7B"   # 第3参数:底座,默认原基座
EVAL_PATH = "/home/xingxing/law-llm/data/processed/law_exam_v1_eval.json"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER)   # ★核心:挂上你训练的适配器
model.eval()

data = json.load(open(EVAL_PATH, encoding="utf-8"))

with open(OUT, "w", encoding="utf-8") as f:
    for d in tqdm(data, desc="微调模型考试中"):
        question = d["instruction"] + "\n" + d["input"]
        messages = [{"role": "user", "content": question}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        f.write(json.dumps({"gold": d["output"], "pred": answer}, ensure_ascii=False) + "\n")
        f.flush()

print(f"\n完成!结果在 {OUT}")