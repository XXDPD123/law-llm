"""few-shot基线：给模型看3道例题再考试——测'临时抱佛脚'值多少分"""
import json
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

MODEL = "/home/xingxing/models/Qwen3-1.7B"
TRAIN_PATH = "/home/xingxing/law-llm/data/processed/law_exam_v1_train.json"
EVAL_PATH = "/home/xingxing/law-llm/data/processed/law_exam_v1_eval.json"
OUT = "/home/xingxing/law-llm/eval/results/base_fewshot.jsonl"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
model.eval()

train = json.load(open(TRAIN_PATH, encoding="utf-8"))
data = json.load(open(EVAL_PATH, encoding="utf-8"))

# ★核心区别:用3道训练集的题当"范例对话"(评测集一根手指都不能碰)
example_turns = []
for ex in train[:3]:
    example_turns.append({"role": "user", "content": ex["instruction"] + "\n" + ex["input"]})
    example_turns.append({"role": "assistant", "content": ex["output"]})
    
done = 0
if os.path.exists(OUT):
    with open(OUT, encoding="utf-8") as f:
        done = sum(1 for _ in f)

with open(OUT, "a", encoding="utf-8") as f:
    for d in tqdm(data[done:], desc="few-shot考试中"):
        messages = example_turns + [{"role": "user", "content": d["instruction"] + "\n" + d["input"]}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        f.write(json.dumps({"gold": d["output"], "pred": answer}, ensure_ascii=False) + "\n")
        f.flush()

print(f"\n完成!结果在 {OUT}")