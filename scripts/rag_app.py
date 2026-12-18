"""Gradio界面:挂在FastAPI服务上的聊天窗"""
import gradio as gr
import requests

API = "http://127.0.0.1:8000/ask"

def answer(question):
    r = requests.post(API, json={"question": question}, timeout=300)
    r.raise_for_status()
    data = r.json()
    refs = "\n".join(f"参考题号: {i}" for i in data["ref_ids"])
    return data["answer"], refs

demo = gr.Interface(
    fn=answer,                                          # 点按钮时跑谁
    inputs=gr.Textbox(lines=4, label="你的法律问题"),     # 输入框
    outputs=[gr.Textbox(label="回答", lines=12),
             gr.Textbox(label="参考真题编号")],            # 输出框
    title="法律司法考试助手 (SFT + RAG)",
    description="输入法律问题,自动检索3道相似真题后由微调模型作答",
)

demo.launch()