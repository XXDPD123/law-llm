"""公共工具箱：多脚本共用的函数住这里（"第三次出现的代码就该提炼"的落地）"""
import json
import os
import re


def load_key():
    """读取DeepSeek key：环境变量优先，兜底解析~/.bashrc"""
    key = os.environ.get("DEEPSEEK_API_KEY")
    if key:
        return key
    m = re.search(r'DEEPSEEK_API_KEY="?([A-Za-z0-9-]+)"?',
                  open(os.path.expanduser("~/.bashrc")).read())
    return m.group(1) if m else None


def read_jsonl(path, n=None):
    """防御性读取jsonl：跳过空行和坏行"""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if n and len(rows) >= n:
                break
    return rows