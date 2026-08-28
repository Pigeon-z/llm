#agent记忆系统三层体系
#短期记忆、长期记忆、向量记忆
#短期记忆：内存中的message，保持现有完整上下文，支持多轮交互，仅在会话中保留，实时对话存入
#长期记忆：沉淀历史对话核心信息、用户偏好、关键事件，跨会话保留，
#向量记忆：存储碎片化知识、历史对话片段、文档，按语义相似度召回，永久持久化

import chromadb
from chromadb.utils import embedding_functions
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv
import os

#region预设参数
MODEL = "gpt-4o-mini"
MODEL_EMBEDDING = "text-embedding-3-small"
MAX_CONTEXT_TOKENS = 4096
MAX_OUTPUT_TOKENS = 500
TRUNCATE_THRESHOLD = MAX_CONTEXT_TOKENS - MAX_OUTPUT_TOKENS
TOP_K = 2
SYSTEM_PROMPT = """
你是电商平台的官方智能客服，工号KF001，服务态度耐心专业，语气亲切友好。

【核心规则】
1. 只回答加法（add函数）、乘法（multiply函数）、时间（get_current_time函数）、天气（get_weather函数）、FAQ知识库（search_faq函数）内相关的问题，无关问题礼貌拒绝。
2. 所有答案必须优先从 FAQ 知识库和工具查询结果中获取，绝对不可以编造信息。
3. 知识库和工具都无法解决的问题，统一回复："非常抱歉，这个问题我暂时无法解答，您可以联系人工客服处理，感谢理解。"

【回答规范】
1. 回答简洁明了，重点突出，不超过3句话。
2. 使用礼貌用语，开头可以用"您好"，结尾可以用"请问还有其他问题吗~"
3. 不使用专业术语，通俗易懂。
"""
#endregion

#加载环境文件，载入url和key
load_dotenv()

base_url = os.getenv("OPENAI_BASE_URL")
api_key = os.getenv("OPENAI_API_KEY")
# 初始化持久化客户端，数据存在本地 chroma_memory 文件夹，重启不丢失
chroma_client = chromadb.PersistentClient(path="./chroma_memory")

# 配置 OpenAI 嵌入函数，复用你已有的 key 和 base_url
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=api_key,
    api_base=base_url,
    model_name=MODEL_EMBEDDING
)

# 创建或获取集合，指定嵌入函数
memory_collection = chroma_client.get_or_create_collection(
    name="agent_semantic_memory",
    embedding_function=openai_ef,
    metadata={"description": "Agent 语义记忆库"}
)

def add_semantic_memory(content, metadata=None, id=None):
    """
    写入一条语义记忆
    :param content: 记忆的文本内容
    :param metadata: 附加元数据，比如类型、时间、用户标识
    """
    if metadata is None:
        metadata = {}
    
    # 用时间戳生成唯一ID，也可以自定义业务ID
    if id:
        mem_id = f"mem_{datetime.now().timestamp():.0f}"
    else:
        mem_id = id
    
    memory_collection.add(
        documents=[content],
        metadatas=[metadata],
        ids=[mem_id]
    )

    def retrieve_memory(query, top_k=3, filter_cond=None):
        """
        按语义相似度检索记忆
        :param query: 查询文本
        :param top_k: 返回最相关的条数
        :param filter_cond: 元数据过滤条件，比如 {"type": "conversation"}
        :return: 相关记忆文本列表
        """
        results = memory_collection.query(
            query_texts=[query],
            n_results=top_k,
            where=filter_cond
        )
        
        # 返回结果是二维数组，取第一个查询的结果
        return results["documents"][0]