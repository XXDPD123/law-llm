"""让 base 模型零样本答400题，生成 eval/results/base_zeroshot.jsonl"""
import json
import torch
from tqdm import tqdm                       # 进度条(transformers自带依赖)
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/home/xingxing/models/Qwen3-1.7B"
EVAL_PATH = "/home/xingxing/law-llm/data/processed/law_exam_v1_eval.json"
OUT = "/home/xingxing/law-llm/eval/results/base_zeroshot.jsonl"

# data = data[:20]   # ← 冒烟测试时把这行移到data加载后启用，只跑20题

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
model.eval()

data = json.load(open(EVAL_PATH, encoding="utf-8"))

with open(OUT, "w", encoding="utf-8") as f:
    for d in tqdm(data, desc="裸考进行中"):
        # 拼完整题目:指令行 + 题干选项
        question = d["instruction"] + "\n" + d["input"]
        messages = [{"role": "user", "content": question}]
        # enable_thinking=False:关闭思考模式(template_lab里见过的那个<|im_head|>思考槽)
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(  #模型开始调用预测下一个token
                **inputs,    #**表示字典解包，把每一个键值对转换为单独的参数传递进去
                max_new_tokens=256,   # 选择题答案+解析用不了太长
                do_sample=False,      # 贪心解码:评测必须可复现
            )
        # 切掉前缀(题目部分),只留新生成的内容——practice.py学过的手法
        answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        #decode重新转成中文。out[0][inputs["input_ids"].shape[1]:将题目token切除，只要新生成的token。
        f.write(json.dumps({"gold": d["output"], "pred": answer}, ensure_ascii=False) + "\n")
        f.flush()   # 每题落盘,中途断了不丢进度

print(f"\n完成!结果在 {OUT}")