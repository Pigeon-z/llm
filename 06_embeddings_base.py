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

response = client.embeddings.create(
    model="text-embedding-3-small",
    input="你好，我正在学习大模型开发"
)

embedding = response.data[0].embedding
print(f"向量长度：{len(embedding)}")
print(f"前五个数：{embedding[:5]}")
