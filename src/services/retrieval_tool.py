from typing import List, Dict, Any
from src.knowledge.knowledge import knowledge_base
from src.utils.log_utils import setup_logger
import traceback
import json
from src.core.config import config

logger = setup_logger(__name__)


async def retrieval_tool(querys: List[str]) -> List[str]:
    """
    检索工具，从向量数据库中查询相关文档 (RAG 切片升级版)

    :param querys: 查询文本列表
    :return: 包含文档内容的字符串列表
    """
    retrieval_results = []

    try:
        # ==========================================
        # 1. 从临时知识库 (RAG 论文切片) 中检索文档
        # ==========================================
        tmp_db_id = config.get("tmp_db_id")
        if tmp_db_id:
            # 注意：如果 config.get_int 没取到，给个默认值防止报错
            tmpdb_results = await knowledge_base.aquery(
                querys,
                db_id=tmp_db_id,
                top_k=config.get("tmpdb_top_k", 5),
                similarity_threshold=config.get("tmpdb_similarity_threshold", 0.0)
            )

            # 【核心修改】：从 metadatas 提取改为从 documents 提取文本切片
            if tmpdb_results and 'documents' in tmpdb_results and tmpdb_results['documents']:
                # 兼容底层封装可能返回的二维数组 (List[List[str]])
                docs = tmpdb_results['documents'][0] if isinstance(tmpdb_results['documents'][0], list) else \
                tmpdb_results['documents']
                metas = tmpdb_results['metadatas'][0] if 'metadatas' in tmpdb_results and isinstance(
                    tmpdb_results['metadatas'][0], list) else tmpdb_results.get('metadatas', [{}] * len(docs))

                for doc, meta in zip(docs, metas):
                    # 结合 metadata 中的标签和原文切片
                    source_mark = meta.get("methodology_name", "") or meta.get("core_problem", "") or "未知文献片段"
                    formatted_chunk = f"【文献切片】\n{doc}\n(来源标识: {source_mark})"
                    retrieval_results.append(formatted_chunk)

        # ==========================================
        # 2. 从用户创建的长期知识库中检索文档
        # ==========================================
        db_id = config.get("current_db_id", default=None)
        if db_id:
            db_results = await knowledge_base.aquery(
                querys,
                db_id=db_id,
                top_k=config.get("top_k", 5),
                similarity_threshold=config.get("similarity_threshold", 0.0)
            )

            if db_results and 'documents' in db_results and db_results['documents']:
                docs = db_results['documents'][0] if isinstance(db_results['documents'][0], list) else db_results[
                    'documents']
                metas = db_results['metadatas'][0] if 'metadatas' in db_results and isinstance(
                    db_results['metadatas'][0], list) else db_results.get('metadatas', [{}] * len(docs))

                # 【Bug修复】：修复了 enumerate 变量反转的问题，统一采用 zip 遍历
                for doc, meta in zip(docs, metas):
                    source = meta.get('source', '未知来源')
                    formatted_chunk = f"{doc} \n(来源文件：{source})"
                    retrieval_results.append(formatted_chunk)

        return retrieval_results

    except Exception as e:
        logger.error(f"知识库检索失败 {e}, {traceback.format_exc()}")
        return [f"检索失败: {e}"]