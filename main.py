import asyncio
import uuid
from time import sleep
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from src.utils.log_utils import setup_logger
from src.utils.tool_utils import handlerChunk
from src.agents.userproxy_agent import WebUserProxyAgent, userProxyAgent
from src.knowledge.knowledge_router import knowledge
from src.core.state_models import BackToFrontData, ExecutionState
from src.agents.orchestrator import PaperAgentOrchestrator

# 设置日志
logger = setup_logger(name='main', log_file='project.log')

app = FastAPI()
app.include_router(knowledge)

# === CORS 配置 ===
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 【新增】全局会话管理器 (Session Store)
# 解决多并发问题，并在多轮对话中保持状态
# 格式: { "session_id": {"queue": asyncio.Queue, "state": PaperAgentState} }
# ==========================================
active_sessions = {}


@app.post("/send_input")
async def send_input(data: dict):
    """人类在环（人工审核）的输入接口保持不变"""
    user_input = data.get("input")
    userProxyAgent.set_user_input(user_input)
    return JSONResponse({"status": 200, "msg": "已收到人工输入"})


@app.get('/api/research/init')
async def research_init_stream(query: str, session_id: str = Query(default=None)):
    """
    接口 1：初始化知识库并生成首次问答。
    包含：检索 -> 阅读切片入库 -> 首次 QA 生成
    """
    print("API /api/research/init called")
    if not session_id:
        session_id = str(uuid.uuid4())  # 没传则生成一个唯一的会话 ID
    print(3)
    # 为当前会话创建专属的通信队列
    session_queue = asyncio.Queue()
    active_sessions[session_id] = {"queue": session_queue, "state": None}

    async def event_generator():
        print("SSE generator start")
        yield {"data": BackToFrontData(step="system", state="session_created",
                                       data={"session_id": session_id}).model_dump_json()}

        while True:
            print("waiting queue...")
            state_data = await session_queue.get()
            print("got queue:", state_data)
            yield {"data": state_data.model_dump_json()}
            if state_data.step == ExecutionState.FINISHED:
                break

    async def run_task():
        orchestrator = PaperAgentOrchestrator(state_queue=session_queue)
        try:
            # 运行全流程，并拿回包含知识库 ID 和历史记录的最终状态
            final_state = await orchestrator.run(user_request=query)
            # 存入字典，供多轮聊天使用
            active_sessions[session_id]["state"] = final_state
        except Exception as e:
            logger.error(f"Init workflow failed: {e}")

    # 启动后台异步任务
    asyncio.create_task(run_task())

    return EventSourceResponse(event_generator(), media_type="text/event-stream")


@app.get('/api/research/chat')
async def research_chat_stream(question: str, session_id: str):
    """
    接口 2：多轮问答追问接口。
    跳过文献搜索和建库，直接通过会话状态进行急速 RAG 问答
    """
    if session_id not in active_sessions or active_sessions[session_id]["state"] is None:
        return JSONResponse(status_code=404,
                            content={"status": 404, "msg": "会话不存在或知识库尚未建立，请先调用 /init 接口"})

    session = active_sessions[session_id]
    session_queue = session["queue"]
    current_state = session["state"]

    async def event_generator():
        while True:
            state_data = await session_queue.get()
            yield {"data": state_data.model_dump_json()}
            if state_data.step == ExecutionState.FINISHED:
                break

    async def run_chat_task():
        orchestrator = PaperAgentOrchestrator(state_queue=session_queue)
        try:
            # 直接调用 ask_question 触发问答环
            final_state = await orchestrator.ask_question(current_state=current_state, new_question=question)
            active_sessions[session_id]["state"] = final_state
        except Exception as e:
            logger.error(f"Chat workflow failed: {e}")

    # 启动后台聊天任务
    asyncio.create_task(run_chat_task())

    return EventSourceResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    # 为了防止因为开发热更新导致内存中的 active_sessions 丢失，生产环境建议配合 Redis 存储状态
    uvicorn.run(app, host="0.0.0.0", port=8000)