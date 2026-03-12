import requests
import json
import sys

BASE_URL = "http://127.0.0.1:8000"


def parse_sse_line(line):
    """解析 SSE 格式的数据行"""
    decoded_line = line.decode('utf-8').strip()
    if decoded_line.startswith("data: "):
        try:
            return json.loads(decoded_line[6:])
        except json.JSONDecodeError:
            pass
    return None


def test_rag_flow():
    print("==================================================")
    print("🤖 欢迎使用 Paper-Agent RAG 科研问答测试终端")
    print("==================================================\n")

    # 1. 初始化测试
    query = input("👉 请输入你要探索的科研主题 (例如: 自动驾驶中的传感器融合): ")
    if not query:
        query = "大语言模型在医疗领域的应用与局限性"
        print(f"使用默认主题: {query}")

    print(f"\n⏳ [阶段 1/2] 正在联网检索文献并构建知识库 (这可能需要1-2分钟)...")

    try:
        response = requests.get(f"{BASE_URL}/api/research/init", params={"query": query}, stream=True)
    except requests.exceptions.ConnectionError:
        print("❌ 连接失败：请确认 FastAPI 后端已在 8000 端口启动。")
        return

    session_id = None
    # 解析 SSE 流
    for line in response.iter_lines():
        if not line:
            continue

        data = parse_sse_line(line)
        if not data:
            continue

        step = data.get("step")
        state = data.get("state")
        payload = data.get("data")

        # 提取 Session ID
        if step == "system" and state == "session_created":
            session_id = payload.get("session_id")
            print(f"🔑 成功分配会话 ID: {session_id}")

        # 拦截首次 QA 生成的最终回答
        elif step == "qa_answering" and state == "completed":
            print(f"\n✨ 【AI 首次综合回答】\n{'-' * 50}\n{payload}\n{'-' * 50}\n")

        # 打印其他状态流水
        elif state not in ["finished", "session_created"]:
            # 截断过长的数据展示
            display_data = str(payload)[:60] + "..." if len(str(payload)) > 60 else payload
            print(f"   [{step}] {state} -> {display_data}")

    if not session_id:
        print("❌ 未获取到 session_id，测试失败。")
        return

    print("✅ 知识库构建完成！现在进入急速追问模式。\n")

    # 2. 多轮对话测试
    while True:
        question = input("🙋‍♂️ 请输入追问内容 (输入 q 退出): ")
        if question.lower() in ['q', 'quit', 'exit']:
            print("👋 测试结束")
            break

        if not question.strip():
            continue

        print(f"\n⏳ [阶段 2/2] 正在从本地向量库极速检索并回答...")
        print(1)
        chat_res = requests.get(
            f"{BASE_URL}/api/research/chat",
            params={"question": question, "session_id": session_id},
            stream=True
        )
        print(2)

        for line in chat_res.iter_lines():
            if not line:
                continue

            data = parse_sse_line(line)
            if not data:
                continue

            step = data.get("step")
            state = data.get("state")
            payload = data.get("data")

            # 打印状态
            if state in ["retrieving", "generating"]:
                print(f"   [{step}] {state} -> {payload}")

            # 打印最终回答
            elif step == "qa_answering" and state == "completed":
                print(f"\n🤖 【AI 追问回答】\n{'-' * 50}\n{payload}\n{'-' * 50}\n")


if __name__ == "__main__":
    test_rag_flow()