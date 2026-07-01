from dotenv import load_dotenv
from openai import OpenAI
import os
from datetime import datetime
import json

def add(a, b):
    return a+b

def multiply(a, b):
    return a*b

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

tools = [
    {
        "type":"function",
        "function":{
            "name":"add",
            "description":"计算两个数的和，返回和",
            "parameters":{
                "type":"object",
                "properties":{
                    "a":{"type":"number", "description":"第一个加数"},
                    "b":{"type":"number", "description":"第二个加数"}
                },
                "required":["a", "b"]
            }
        }
    },

    {
        "type":"function",
        "function":{
            "name":"multiply",
            "description":"计算两个数的乘积，返回乘积",
            "parameters":{
                "type":"object",
                "properties":{
                    "a":{"type":"number", "description":"第一个乘数"},
                    "b":{"type":"number", "description":"第二个乘数"}
                },
                "required":["a", "b"]
            }
        }
    },

    {
        "type":"function",
        "function":{
            "name": "get_current_time",
            "description": "获得当前的日期和时间并返回",
            "parameters":{
                "type": "object",
                "properties":{}
            },
            "required":[]
        }
    }
]

load_dotenv(override=True)

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

def chat(user_message, max_count=5):
    messages = [
        {
            "role":"system",
            "content":"你是一个计算助手，需要计算时请使用工具。可以多步计算，每步用一个工具。遇到加法请使用add工具，遇到乘法请使用multiply工具，遇到查询时间使用get_current_time工具"
        }
    ]
    messages.append(
        {
            "role":"user",
            "content":user_message
        }
    )

    round_count = 0

    while round_count < max_count:
        response = client.chat.completions.create(
            model = "gpt-4o-mini",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        response_message = response.choices[0].message
        print(f"response_message:{response_message}")
        messages.append(response_message)

        if response_message.tool_calls:
            for tool_call in response_message.tool_calls:
                print(f"tool_name:{tool_call.function.name}")
                try:
                    function_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    function_result = "错误，参数不是合法json参数，请重新生成正确参数"
                else:
                    function_name = tool_call.function.name

                    if function_name == "add":
                        try:
                            function_result = add(**function_args)
                        except TypeError:
                            function_result = "add函数需要两个数字a、b，请检查输入的参数"
                        except Exception as e:
                            function_result = f"位置错误,{str(e)}"

                    elif function_name == "multiply":
                        try:
                            function_result = multiply(**function_args)
                        except TypeError:
                            function_result = "multiply函数需要两个数字a、b，请检查输入的参数"
                        except Exception as e:
                            function_result = f"位置错误,{str(e)}"

                    elif function_name == "get_current_time":
                        try:
                            function_result = get_current_time()
                        except Exception as e:
                            function_result = f"位置错误,{str(e)}"

                    else:
                        function_result = f"错误，未知工具{function_name}"

                tool_message = {
                    "role":"tool",
                    "tool_call_id":tool_call.id,
                    "name":tool_call.function.name,
                    "content":str(function_result)
                }
                print(f"tool_message:{tool_message}")
                messages.append(tool_message)
            
            round_count += 1

    return response.choices[0].message.content
    

if __name__ == "__main__":
    user_message = "计算1+2+3*2 的结果 在返回结果的时候同时返回当前的时间"
    response = chat(user_message)
    print(response)