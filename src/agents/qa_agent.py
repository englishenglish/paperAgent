import sys
import os
import json
import asyncio
from typing import Dict, Any, List, Tuple

# 将项目根目录添加到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from autogen_agentchat.agents import AssistantAgent
from src.utils.log_utils import setup_logger
from src.core.model_client import create_qa_model_client  # 【修改1】引入专属的 QA 模型客户端
from src.core.state_models import State, ExecutionState, BackToFrontData
from src.core.config import config
from src.services.chroma_client import ChromaClient
from src.core.prompts import qa_agent_prompt

logger = setup_logger(__name__)

# ==========================================
# 1. 初始化问答 Agent
# ==========================================
qa_model_client = create_qa_model_client()  # 【修改2】使用专属 QA 模型客户端

qa_agent = AssistantAgent(
    name="qa_agent",
    model_client=qa_model_client,
    system_message=qa_agent_prompt,
    model_client_stream=True  # 开启流式输出
)


# ==========================================
# 2. 核心检索逻辑 (Retrieval)
# ==========================================
async def retrieve_context(query: str, top_k: int = 5) -> Tuple[str, List[str]]:
    """
    根据用户问题，从临时知识库中检索最相关的文献片段。
    返回: (拼接好的字符串用于喂给LLM, 原始片段列表用于前端溯源)
    """
    db_id = config.get("tmp_db_id")
    if not db_id:
        logger.warning("未找到临时知识库ID (tmp_db_id)，可能阅读节点未成功建库。")
        return "未能连接到相关文献知识库。", []

    try:
        chroma_client = ChromaClient()
        print(chroma_client.client.list_collections())
        results = chroma_client.query_documents(
            collection_name=db_id,
            query_texts=[query],
            n_results=top_k
        )

        context_str = ""
        raw_contexts = []

        if results and "documents" in results and results["documents"][0]:
            docs = results["documents"][0]
            metas = results["metadatas"][0] if "metadatas" in results else [{}] * len(docs)

            for i, (doc, meta) in enumerate(zip(docs, metas)):
                # 尝试从 metadata 中提取有用的标识（如果有methodology_name优先展示）
                source_title = meta.get("methodology_name", "") or meta.get("core_problem", "") or f"片段 {i + 1}"

                chunk_text = f"【片段 {i + 1}】(关联标识: {source_title})\n内容: {doc}"
                context_str += chunk_text + "\n\n"
                raw_contexts.append(chunk_text)

        return context_str.strip(), raw_contexts

    except Exception as e:
        logger.error(f"检索文献时发生错误: {e}")
        return "", []


# ==========================================
# 3. LangGraph 节点入口函数 (Node)
# ==========================================
async def qa_node(state: State) -> State:
    """
    问答系统节点：接收问题 -> 检索上下文 -> 组装历史会话 -> 大模型生成 -> 状态更新
    """
    state_queue = state["state_queue"]
    current_state = state["value"]

    # 规范使用 Enum
    current_state.current_step = ExecutionState.QA_ANSWERING

    await state_queue.put(
        BackToFrontData(step=ExecutionState.QA_ANSWERING, state="initializing", data="准备分析您的问题..."))

    # 1. 获取用户问题
    user_question = getattr(current_state, "current_question", None)
    if not user_question:
        user_question = current_state.user_request

    # 2. 从向量库检索相关上下文
    await state_queue.put(
        BackToFrontData(step=ExecutionState.QA_ANSWERING, state="retrieving", data="正在检索相关文献片段..."))
    context_str, raw_contexts = await retrieve_context(user_question, top_k=5)

    # 将检索到的片段存入状态，供前端溯源展示
    current_state.retrieved_contexts = raw_contexts

    if not context_str:
        logger.warning("未检索到相关内容，将告知模型信息不足。")
        context_str = "未检索到与该问题相关的文献片段。"

    # 3. 组装多轮对话历史 (取最近的 4 条，防止超出上下文)
    history_prompt = ""
    if current_state.chat_history:
        history_prompt = "【历史对话记录】\n"
        for msg in current_state.chat_history[-4:]:
            role_name = "用户" if msg.get("role") == "user" else "AI助手"
            history_prompt += f"{role_name}：{msg.get('content')}\n"
        history_prompt += "\n====================\n\n"

    # 4. 组装最终发给大模型的 Task Prompt
    task_prompt = f"【检索到的文献片段】\n{context_str}\n\n====================\n\n{history_prompt}【当前用户问题】\n{user_question}"

    # 5. 调用大模型生成回答
    await state_queue.put(
        BackToFrontData(step=ExecutionState.QA_ANSWERING, state="generating", data="正在生成回答..."))
    try:
        result = await qa_agent.run(task=task_prompt)
        final_answer = result.messages[-1].content

    except Exception as e:
        logger.error(f"问答生成失败: {str(e)}")
        final_answer = f"抱歉，生成回答时出现错误：{str(e)}"
        current_state.error.qa_node_error = str(e)

    # 6. 更新状态并推送给前端
    current_state.qa_answer = final_answer

    await state_queue.put(BackToFrontData(step=ExecutionState.QA_ANSWERING, state="completed", data=final_answer))

    return {"value": current_state}


# ==========================================
# 4. 本地测试模块
# ==========================================
if __name__ == "__main__":
    class MockStateValue:
        user_request = "这几篇论文关于无人驾驶的传感器融合用了什么方法？"
        current_question = "那其中表现最好的是哪种？"
        chat_history = [{"role": "user", "content": "这几篇论文关于无人驾驶的传感器融合用了什么方法？"},
                        {"role": "assistant", "content": "主要使用了晚期融合和早期融合..."}]
        current_step = ""
        retrieved_contexts = []
        error = type('obj', (object,), {'qa_node_error': None})()


    class MockQueue:
        async def put(self, item):
            print(f"[Queue Update] Step: {item.step}, State: {item.state}")
            if item.data and item.state == "completed":
                print(f"\n>> Final Answer:\n{item.data}\n")


    async def main():
        config.set("tmp_db_id", "test_collection_name")
        mock_state = {
            "state_queue": MockQueue(),
            "value": MockStateValue()
        }
        print("Starting QA Node test...")
        await qa_node(mock_state)


    asyncio.run(main())