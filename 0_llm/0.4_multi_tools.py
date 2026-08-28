from dotenv import load_dotenv
from openai import OpenAI
import os
from datetime import datetime
import json
import requests

def add(a, b):
    return a+b

def multiply(a, b):
    return a*b

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_weather(city):
    url = f'https://uapis.cn/api/v1/misc/weather?city={city}'

    response = requests.get(url, timeout=10)

    data = response.json()

    province = data["province"]
    weather = data["weather"]
    temperature = data["temperature"]
    humidity = data["humidity"]
    report_time = data["report_time"]

    return f"{province}{city}当前天气：{weather}，温度{temperature}℃，湿度{humidity}%，发布时间{report_time}"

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
    },

    {
        "type":"function",
        "function":{
            "name":"get_weather",
            "description":"获取城市名，返回天气情况",
            "parameters":{
                "type":"object",
                "properties":{
                    "city":{
                        "type":"string",
                        "description":"要查询的城市名称，如北京，上海，深圳"
                    }
                },
                "required":["city"]
            }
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

def chat(user_message):
    messages = [
        {
            "role":"system",
            "content":"你是一个智能问答助手，遇到加法请使用add工具，遇到乘法请使用multiply工具，遇到查询时间使用get_current_time工具, 遇到查询天气时使用get_weathere工具"
        }
    ]
    messages.append(
        {
            "role":"user",
            "content":user_message
        }
    )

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
                        function_result = f"未知错误,{str(e)}"

                elif function_name == "multiply":
                    try:
                        function_result = multiply(**function_args)
                    except TypeError:
                        function_result = "multiply函数需要两个数字a、b，请检查输入的参数"
                    except Exception as e:
                        function_result = f"未知错误,{str(e)}"

                elif function_name == "get_current_time":
                    try:
                        function_result = get_current_time()
                    except Exception as e:
                        function_result = f"未知错误,{str(e)}"
                
                elif function_name == "get_weather":
                    try:
                        function_result = get_weather(**function_args)
                    except Exception as e:
                        function_result = f"未知错误,{str(e)}"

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

        second_response = client.chat.completions.create(
            model = "gpt-4o-mini",
            messages=messages
        )
        print(f"second_response:{second_response}")
        return second_response.choices[0].message.content
    
    else:
        print(f"response:{response}")
        return response.choices[0].message.content
    

if __name__ == "__main__":
    user_message = "3*2 的结果 在返回结果的时候同时返回当前的时间，查询通辽的天气"
    response = chat(user_message)
    print(response)