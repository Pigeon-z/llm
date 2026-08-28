from openai import OpenAI
from dotenv import load_dotenv
import os

def calculate(expression: str):
    """
    计算数学表达式的值
    :param expression: 数学表达式字符串，如"2+2*3"
    :return: 计算结果
    """
    try:
        # 注意：实际生产环境中不要直接使用eval，存在安全风险
        # 这里仅作为示例，生产环境请使用安全的数学表达式解析库
        result = eval(expression)
        return float(result)
    except Exception as e:
        return f"计算错误：{str(e)}"

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式的值，支持加减乘除和括号运算",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "需要计算的数学表达式，如'123+456*789'"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]



load_dotenv(override=True)
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

client = OpenAI(
        api_key = api_key,
        base_url = base_url
        )

def chat_with_tools(messages):
    # 第一次调用API，告诉模型可以使用的工具
    response = client.chat.completions.create(
        model="gpt-oss-20b",
        messages=messages,
        tools=tools,
        tool_choice="auto"  # 让模型自动决定是否调用工具
    )
    
    response_message = response.choices[0].message
    messages.append(response_message)  # 将模型回复添加到对话历史
    
    # 检查模型是否想要调用工具
    if response_message.tool_calls:
        # 遍历所有工具调用（支持同时调用多个工具）
        for tool_call in response_message.tool_calls:
            function_name = tool_call.function.name
            function_args = eval(tool_call.function.arguments)  # 解析JSON参数
            
            # 根据函数名称调用对应的函数
            if function_name == "calculate":
                function_response = calculate(**function_args)
            
            # 将工具执行结果添加到对话历史
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": function_name,
                    "content": str(function_response)
                }
            )
        
        # 第二次调用API，将工具结果返回给模型
        second_response = client.chat.completions.create(
            model="gpt-oss-20b",
            messages=messages
        )
        return second_response.choices[0].message.content
    
    # 如果模型不需要调用工具，直接返回回复
    return response_message.content

if __name__ == "__main__":
    chat_message = [
        {
            "role": "user",
            "content": "123加523等于多少？"
        }
    ]

    answer = chat_with_tools(chat_message)

    print(answer)