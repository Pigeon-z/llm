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

#计算文本余弦相似度
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product/(norm1*norm2)

texts = [
    "我喜欢吃苹果",
    "我爱食用苹果",
    "我喜欢开汽车"
]

embeddings = []

for text in texts:
    res = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    embeddings.append(res.data[0].embedding)


sim1 = cosine_similarity(embeddings[0], embeddings[1])
sim2 = cosine_similarity(embeddings[0], embeddings[2])

print(f"文本1和文本2相似度：{sim1:.4f}")
print(f"文本1和文本3相似度：{sim2:.4f}")