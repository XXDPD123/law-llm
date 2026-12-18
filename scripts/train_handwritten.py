"""手写复刻 SFT:目标是追平 LLaMA-Factory 的 36.00% (law_sft_v2 同配置)

第1节:加载基座 + 挂LoRA
第2~5节(token化/collator/Trainer/保存)将逐次加入
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from transformers import TrainingArguments, Trainer
import json

MODEL = "/home/xingxing/models/Qwen3-1.7B"
DATA = "/home/xingxing/law-llm/data/processed/law_exam_v2_train.json"

MAX_LEN = 1024

# 1.加载基座(bf16,6G显存装得下1.7B)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="cuda"
)

# 2.挂LoRA——每一行对照LLaMA-Factory配置
lora_cfg = LoraConfig(
    r=8,                          # ↔ lora_rank: 8 (补丁的容量)
    lora_alpha=16,                # ↔ lora_alpha: 16 (缩放系数,实际缩放=alpha/r=2)
    lora_dropout=0.0,             #   LLaMA-Factory默认0
    target_modules="all-linear",  # ↔ lora_target: all (给所有Linear层挂补丁)
    task_type="CAUSAL_LM",        #   任务类型:因果语言模型
)
model = get_peft_model(model, lora_cfg)

def tokenize_sample(d):
    messages = [
        {"role": "user", "content":d["instruction"] + "\n" + d["input"]},
        {"role": "assistant", "content":d["output"]},
    ]
    prompt = tokenizer.apply_chat_template(
        messages[:1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full = tokenizer.apply_chat_template(
        messages, tokenize=False, enable_thinking=False
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return full_ids[:MAX_LEN], labels[:MAX_LEN]

def collate_fn(batch):
    max_len = max(len(ids) for ids, _ in batch) 
    pad_id = tokenizer.pad_token_id

    input_ids, label_list, attn_masks = [], [], []
    for ids, labs in batch:
        pad_n = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        label_list.append(labs + [-100] * pad_n)
        attn_masks.append([1] * len(ids) + [0] * pad_n)
    
    return {
        "input_ids" : torch.tensor(input_ids),
        "labels" : torch.tensor(label_list),
        "attention_mask" : torch.tensor(attn_masks),
    }

data = json.load(open(DATA, encoding="utf-8"))
SMOKE = True    # True=冒烟(256条,几分钟) / False=全量(3535条,约4小时)

if SMOKE:
    train_data = [tokenize_sample(d) for d in data[:256]]
    epochs, warmup, log_steps = 1, 2, 2
else:
    train_data = [tokenize_sample(d) for d in data]
    epochs, warmup, log_steps = 3, 50, 20

print(f"\n训练集token化完成: {len(train_data)}条")

args = TrainingArguments(
    output_dir="/home/xingxing/law-llm/saves/handwritten",
    per_device_train_batch_size=1,     # ↔ per_device_train_batch_size: 1
    gradient_accumulation_steps=16,    # ↔ gradient_accumulation_steps: 16
    learning_rate=1.0e-4,              # ↔ learning_rate: 1.0e-4
    num_train_epochs=epochs,           # ↔ num_train_epochs: 3
    lr_scheduler_type="cosine",        # ↔ lr_scheduler_type: cosine
    warmup_steps=warmup,               # ↔ warmup_steps: 50
    bf16=True,                         # ↔ bf16: true
    logging_steps=log_steps,           # ↔ logging_steps: 20
    save_strategy="no",                #   中间不存档(最后手动存)
    report_to="none",                  #   冒烟阶段不连TensorBoard
    remove_unused_columns=False,       #   我们喂元组,禁止Trainer自作主张删列
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_data,
    data_collator=collate_fn,
)
trainer.train()

# ===== 保存适配器 =====
model.save_pretrained("/home/xingxing/law-llm/saves/handwritten_v2")
tokenizer.save_pretrained("/home/xingxing/law-llm/saves/handwritten_v2")
print("\n适配器已保存到 saves/handwritten_v2")