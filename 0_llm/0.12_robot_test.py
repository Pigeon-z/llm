# robot项目复习

from openai import OpenAI
import os
from dotenv import load_dotenv
import numpy as np

#region 预设参数
MODEL = "gpt-4o-mini"
MODEL_EMBEDDING = "text-embedding-3-small"
MAX_CONTEXT_TOKEN = 4096
MAX_OUTPUT_TOKEN = 500
TRUNCATE_THRESHOLD = MAX_CONTEXT_TOKEN - MAX_OUTPUT_TOKEN
TOP_K = 2
SYSTEM_PROMPT = """

"""
#endregion

#region 大模型链接创建
load_dotenv()

base_url = os.getenv("OPENAI_BASE_URL")
api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(
    base_url=base_url,
    api_key=api_key
)
#endregion

#region 向量知识库
FAQ_KNOWLEDGE = [
    {"question":"", "answer":""},
    {"question":"", "answer":""},
    {"question":"", "answer":""},
    {"question":"", "answer":""},
    {"question":"", "answer":""},
    {"question":"", "answer":""},
    {"question":"", "answer":""},
    {"question":"", "answer":""},
]

def get_embedding(text):
    response = client.embeddings.create(
        model=MODEL_EMBEDDING,
        input=text
    )
    return response

def cosine_similarity(vec1, vec2):
    dot = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot / (norm1*norm2)

faq_questions = [item["question"] for item in FAQ_KNOWLEDGE]
faq_embeddings = [get_embedding(faq_question) for faq_question in faq_questions]

# def search_faq(user_query):
#     query_embedding = get_embedding(user_query)
