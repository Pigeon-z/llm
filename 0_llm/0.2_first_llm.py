from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv(override=True)
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

client = OpenAI(
        api_key = api_key,
        base_url = base_url
        )   

response = client.chat.completions.create(
        model="gpt-oss-20b",
        messages=[
            {"role": "system",
            "content": "你是一个问答助手"},
            {"role": "user", 
            "content":"什么是大模型？"}
        ],
        #response_format={"type":"json_object"},
        max_tokens=100
    )

print(response.choices[0].message.content)
print("===================================")
print(response)
print("===================================")
print(response.choices)
