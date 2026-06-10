from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

base_url = os.getenv("OPENAI_BASE_URL")
api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(
        api_key = api_key,
        base_url = base_url,
)

response = client.chat.completions.create(
        model="gpt-oss-20b",
        messages=[
            {"role": "system",
                "content": "你是一个问答助手"},
            {"role": "user",
                "content":"什么是大模型？用中文一句话总结"}
        ],
        temperature=1.5,
        top_p =0.1,
        response_format={"type":"json_object"},
        stream=True,
        max_tokens=100
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
