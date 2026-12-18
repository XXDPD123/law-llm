"""LLM-as-judge：让DeepSeek给模型回答判对错+解析质量打分"""
import json
import os
import re
import sys
from openai import OpenAI

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "/home/xingxing/law-llm/eval/results/base_zeroshot.jsonl"
EVAL_PATH = "/home/xingxing/law-llm/data/processed/law_exam_v1_eval.json"
OUT = RESULTS.replace(".jsonl", "_judged.jsonl")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 50     # 默认先跑50题,控成本


def load_key():
    """先找环境变量;找不到就自己从~/.bashrc里解析(本地开发的兜底方案)"""
    key = os.environ.get("DEEPSEEK_API_KEY")
    if key:
        return key
    m = re.search(r'DEEPSEEK_API_KEY="?([A-Za-z0-9-]+)"?', open(os.path.expanduser("~/.bashrc")).read())
    return m.group(1) if m else None


key = load_key()
if not key:
    raise SystemExit("找不到key：环境变量和~/.bashrc里都没有，请先配置")

client = OpenAI(api_key=key, base_url="https://api.deepseek.com")

def judge(question, gold, pred):
    prompt = f"""你是严格的阅卷老师。根据题目、标准答案和学生回答，判断：
1. 学生最终结论是否与标准答案一致(学生可能没按格式作答，请从内容判断)
2. 解析质量打分：0=无有效解析或全错；1=方向对但不完整；2=正确且完整

题目：
{question}

标准答案：
{gold}

学生回答：
{pred}

只输出一行JSON，不要任何其他内容：
{{"correct": true或false, "quality": 0或1或2, "reason": "一句话理由"}}"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,          # 裁判要稳定,不能看心情
    )
    text = resp.choices[0].message.content.strip()
    # 模型有时会把JSON包进```围栏,剥掉
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())

data = json.load(open(EVAL_PATH, encoding="utf-8"))
rows = []          # 防御性读取:跳过空行和坏行(中断运行的残留尸块)
with open(RESULTS, encoding="utf-8", errors="replace") as f:
    for raw in f:
        line = raw.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue   # 注:当前坏行在文件尾部,不影响前N条与评测题的对齐
rows = rows[:N]    # 截取前N条

parsed_fail = 0
with open(OUT, "w", encoding="utf-8") as f:
    for i, (d, row) in enumerate(zip(data, rows)):      # 行号对齐:评测集第i题 ↔ 结果第i行
        question = d["instruction"] + "\n" + d["input"]
        try:
            r = judge(question, row["gold"], row["pred"])
        except Exception as e:
            r = {"correct": None, "quality": None, "reason": f"解析失败:{e}"}
            parsed_fail += 1
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(rows)} 已评完")

judged = [json.loads(l) for l in open(OUT, encoding="utf-8")]
ok = [j for j in judged if j["quality"] is not None]
print(f"\n=== 裁判结果(共{len(judged)}题) ===")
print(f"JSON解析失败: {parsed_fail}")
print(f"裁判判对率: {sum(1 for j in ok if j['correct'])/len(ok)*100:.1f}%")
print(f"平均解析质量分: {sum(j['quality'] for j in ok)/len(ok):.2f} / 2.0")