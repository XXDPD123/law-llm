"""手写生成循环:不用model.generate,逐token吐字,对比有无KV-Cache"""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/home/xingxing/law-llm/saves/qwen3-1.7B-law-rank32"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="cuda"
)
model.eval()

question = "甲将电脑借给乙使用，乙擅自以自己的名义卖给不知情的丙，丙已支付价款并拿走电脑。丙能否取得电脑所有权？"
messages = [{"role": "user", "content": question}]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
MAX_NEW = 48   # 生成48个token

def generate_no_cache(prompt, max_new):
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    t0 = time.time()
    for _ in range(max_new):
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=False)
        next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)   # ← 雪球:每步全量重算,越滚越重
    dt = time.time() - t0
    text = tokenizer.decode(ids[0, -max_new:], skip_special_tokens=True)
    return text, dt
def  generate_with_cache(prompt, max_new):
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = [next_id.item()]

    for _ in range(max_new-1):
        with torch.no_grad():
            out = model(input_ids=next_id, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_id.item())
    
    dt = time.time() - t0
    text = tokenizer.decode(generated, skip_special_tokens=True)
    return text, dt

text1, t1 = generate_no_cache(prompt, MAX_NEW)
text2, t2 = generate_with_cache(prompt, MAX_NEW)

print(f"\n问题: {question}")
print(f"\n【无cache】{t1:.2f}秒\n{text1}")
print(f"\n【有cache】{t2:.2f}秒\n{text2}")
print(f"\n加速比: {t1/t2:.1f} 倍")
