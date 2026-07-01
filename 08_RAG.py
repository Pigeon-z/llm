from dotenv import load_dotenv
from openai import OpenAI
import os
import numpy as np

load_dotenv(override=True)

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

knowledge_base = [
    "AI Agent的核心组成部分包括：大模型大脑、工具调用模块、记忆模块、规划模块。",
    "提示工程的三大核心技巧是：角色设定、少样本学习、思维链推理。",
    "函数调用允许大模型生成结构化的函数参数，由开发者执行后将结果返回给模型。",
    "嵌入可以将文本转换为固定长度的数字向量，语义相近的文本向量距离更近。",
    "大模型的幻觉指的是生成看似合理但不符合事实的内容，是LLM的核心局限性之一。",
    "RAG的全称是检索增强生成，通过外挂知识库提升大模型回答的准确性。"
]

def build_vec_base(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    embeddings = [item.embedding for item in response.data]
    return np.array(embeddings)

vector_base = build_vec_base(knowledge_base)
# print(vector_base)
print(f"向量库的维度：{vector_base.shape}")

#计算文本余弦相似度
def cosine_similarity(vector_base, query_vector):
    dot_product = np.dot(vector_base, query_vector)
    norms1 = np.linalg.norm(vector_base, axis=1) # axis=1 表示按行计算模长，一次性得到所有知识库向量各自的长度
    # print(norms1)
    norm2 = np.linalg.norm(query_vector)
    return dot_product/(norms1*norm2)

#根据余弦相似度取检索集
def retrieve_top_k(query, vector_base, texts, top_k=2):
    query_response = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )
    query_vector = np.array(query_response.data[0].embedding)

    similarities = cosine_similarity(vector_base, query_vector)

    top_index = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_index:
        results.append({
            "content":texts[idx],
            "similarity":float(similarities[idx])
        })

    return results

#rag问答
def rag_chat(question):
    relevant_docs = retrieve_top_k(question, vector_base, knowledge_base, top_k=2)
    # print(relevant_docs)

    context = ""
    for i, doc in enumerate(relevant_docs):
        context += f"参考资料{i+1}：{doc['content']}\n"

    system_prompt = f"""你是严谨的知识问答助手，请严格只使用下面提供的参考资料回答用户问题。
如果参考资料中没有相关答案，请直接回答"抱歉，我没有相关信息"，绝对不允许编造内容。

{context}
"""
    response = client.chat.completions.create(
        model = "gpt-4o-mini",
        messages=[
            {"role":"system", "content": system_prompt},
            {"role":"system", "content": question}
        ],
        temperature=0
    )

    return response.choices[0].message.content


# 测试1：知识库内的问题
print("测试1：", rag_chat("什么是RAG"))

# 测试2：知识库外的问题
# print("测试2：", rag_chat("请说出世界上最大的公园"))