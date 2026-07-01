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
        model="gpt-4o-mini",
        messages=[
            {"role": "system",
                "content": "你是一个问答助手"},
            {"role": "user",
                "content":"请重复介绍3次Python编程语言的特点，每次介绍2句话。"}
        ],
        temperature=0.7,
        stream=True,
        max_tokens=200,
        # frequency_penalty=1.0,
        # presence_penalty=1.0
)

for chunk in response:
    # 第一层判断：choices列表非空，才继续取第0个元素
    if len(chunk.choices) == 0:
        continue  # 跳过空chunk，直接处理下一个
    
    delta = chunk.choices[0].delta
    
    # 第二层判断：delta里有content字段，才打印
    if delta.content is not None:
        print(delta.content, end="", flush=True)
