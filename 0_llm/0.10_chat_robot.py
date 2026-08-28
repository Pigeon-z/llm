from openai import OpenAI
from dotenv import load_dotenv
import os
import tiktoken


load_dotenv()

base_url = os.getenv("OPENAI_BASE_URL")
api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(
        api_key = api_key,
        base_url = base_url,
)

MODEL_NAME = "gpt-4o-mini"
MAX_CONTEXT_TOKENS = 4096
MAX_OUTPUT_TOKENS = 500
TRUNCATE_THRESHOLD = MAX_CONTEXT_TOKENS - MAX_OUTPUT_TOKENS

def count_tokens(messages):
    encoding = tiktoken.encoding_for_model(MODEL_NAME)
    total = 0

    for msg in messages:
        print(msg)
        total += 4
        for i, value in msg.items():
            total += len(encoding.encode(value))
    total += 2
    return total

def truncate_history(messages):
    while count_tokens(messages) > TRUNCATE_THRESHOLD:
        if len(messages) <= 2:
            break

        del messages[1]
        del messages[1]
    
    return messages

def chat_stream(messages):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.7,            
        stream=True,
        max_tokens=MAX_OUTPUT_TOKENS,
        # frequency_penalty=1.0,
        # presence_penalty=1.0
    )

    full_reply = ""

    for chunk in response:
        # 第一层判断：choices列表非空，才继续取第0个元素
        if len(chunk.choices) == 0:
            continue  # 跳过空chunk，直接处理下一个
    
        delta = chunk.choices[0].delta
    
        # 第二层判断：delta里有content字段，才打印
        if delta.content is not None:
            full_reply += delta.content
            print(delta.content, end="", flush=True)
    
        # 判断生成终止原因
        if chunk.choices[0].finish_reason:
            print(f"\n\n生成终止原因：{chunk.choices[0].finish_reason}")

    print()
    return full_reply

def main():
    messages = [
        {"role":"system",
         "content":"你是一个智能问答助手"
        }
    ]
    print("多轮对话机器人启动")
    print("输入exit退出程序")
    print("-" * 30)

    while True:
        user_input = input("\n你：")
        
        if user_input.strip().lower() == "exit":
            print("=====对话结束=====")
            break
        
        messages.append(
            {
                "role":"user",
                "content":user_input
            }
        )

        messages = truncate_history(messages)
        print("\n助手：", end="", flush=True)
        assistant_reply = chat_stream(messages)

        messages.append(
            {
                "role":"assistant",
                "content":assistant_reply
            }
        )

if __name__ == "__main__":
    main()