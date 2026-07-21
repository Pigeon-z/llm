# region 项目介绍
# robot.py
# 阶段项目
# 功能实现
#     流式输出
#     RAG
#       向量相似度计算
#     function tool
#     上下文维护
# endregion

from openai import OpenAI
from dotenv import load_dotenv
import os
import tiktoken
import json
from datetime import datetime
import requests
import numpy as np

#region预设参数
MODEL = "gpt-4o-mini"
MODEL_EMBEDDING = "text-embedding-3-small"
MAX_CONTEXT_TOKENS = 4096
MAX_OUTPUT_TOKENS = 500
TRUNCATE_THRESHOLD = MAX_CONTEXT_TOKENS - MAX_OUTPUT_TOKENS
TOP_K = 2
SYSTEM_PROMPT = """
你是电商平台的官方智能客服，工号KF001，服务态度耐心专业，语气亲切友好。

【核心规则】
1. 只回答加法（add函数）、乘法（multiply函数）、时间（get_current_time函数）、天气（get_weather函数）、FAQ知识库（search_faq函数）内相关的问题，无关问题礼貌拒绝。
2. 所有答案必须优先从 FAQ 知识库和工具查询结果中获取，绝对不可以编造信息。
3. 知识库和工具都无法解决的问题，统一回复："非常抱歉，这个问题我暂时无法解答，您可以联系人工客服处理，感谢理解。"

【回答规范】
1. 回答简洁明了，重点突出，不超过3句话。
2. 使用礼貌用语，开头可以用"您好"，结尾可以用"请问还有其他问题吗~"
3. 不使用专业术语，通俗易懂。
"""
#endregion

#加载环境文件，载入url和key
load_dotenv()

base_url = os.getenv("OPENAI_BASE_URL")
api_key = os.getenv("OPENAI_API_KEY")

#创建agent连接
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

#region FAQ向量知识库构建
# 客服常见问题知识库
FAQ_KNOWLEDGE = [
    {"question": "怎么退换货？", "answer": "收到商品7天内，商品未使用不影响二次销售，可在订单详情页申请退换货，运费由质量问题商家承担，个人原因用户承担。"},
    {"question": "发货时间是多久？", "answer": "下单后48小时内安排发货，周末及节假日顺延，偏远地区可能延迟1-2天。"},
    {"question": "支持哪些支付方式？", "answer": "支持微信支付、支付宝、银行卡支付，暂不支持货到付款。"},
    {"question": "怎么查询物流？", "answer": "可以在订单详情页查看实时物流信息，也可以提供订单号帮您查询。"},
    {"question": "商品有保修吗？", "answer": "全场商品享受全国联保，主机保修1年，配件保修3个月，凭订单即可申请售后。"}
]
#region embedding的response结构
'''
{
    "object": "list",          # 固定值，标识这是一个结果列表
    "data": [                  # 核心：向量结果数组，长度等于输入文本的数量
        {
            "object": "embedding",  # 固定值，标识这是一个向量结果
            "index": 0,             # 对应输入文本的下标，从0开始
            "embedding": [0.00123, -0.00456, 0.02345, ...]  # 浮点型向量数组
        }
    ],
    "model": "text-embedding-ada-002",  # 实际使用的模型名
    "usage": {                   # Token 消耗统计
        "prompt_tokens": 5,      # 输入文本消耗的 Token 数
        "total_tokens": 5        # 总消耗，和 prompt_tokens 一致
    }
}
'''
#endregion
def get_embedding(text):
    response = client.embeddings.create(
        model=MODEL_EMBEDDING,
        input=text
    )
    return response.data[0].embedding

def cosine_similarity(vec1, vec2):
    dot = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot / (norm1 * norm2)

#将知识库的question向量化
faq_question = [item["question"] for item in FAQ_KNOWLEDGE]
faq_embeddings = [get_embedding(q) for q in faq_question]
#endregion

#region 工具定义
def search_faq(user_query):
    query_vec = get_embedding(user_query)
    
    scores = [cosine_similarity(query_vec, vec) for vec in faq_embeddings]

    top_indexs = np.argsort(scores)[::-1][:TOP_K]

    results = []
    for index in top_indexs:
        if scores[index] > 0.5:
            results.append(f"问：{faq_question[index]}\n答：{FAQ_KNOWLEDGE[index]['answer']}")
    
    if not results:
        return "知识库中没有相关问题"
    return "\n\n".join(results)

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
        "type": "function",
        "function": {
            "name": "search_faq",
            "description": "从常见问题知识库中检索相关答案，适用于退换货、发货、支付、保修等常规咨询问题",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_query": {
                        "type": "string",
                        "description": "用户的问题原文"
                    }
                },
                "required": ["user_query"]
            }
        }
    },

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
#endregion

def normalize_for_token_count(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)
#token计算函数
def count_tokens(messages):
    #获取对应模型的编码器
    encoding = tiktoken.encoding_for_model("gpt-4o-mini")
    total_tokens = 0

    #计算整个messages列表里的tokens
    for message in messages:
        #每条信息默认加4个token，代表message中role、分隔符等固定格式的token
        total_tokens += 4
        #region message结构
        '''
        message的格式为：
            1、普通文本：角色包括system、user、assistant
                {
                    "role":"XX",
                    "content":"XXXXXXX"
                }
            2、工具调用：角色包括assistant
                {
                    "role":"XX",
                    "content":null,
                    "tool_call":[
                        {
                            "id":"12312312", #函数唯一标识
                            "type":"function",
                            "function":{
                                "name":"XX", #调用的函数名
                                "arguments":"JSON格式字符串，调用时需要json_loads解析"
                            }
                        }
                    ]
                }
            3、工具执行：角色包括tool
                {
                    ”role":"tool",
                    "tool_call_id":"asd12",
                    "name":"XX",
                    "content":"asdas" #工具调用结果
                }
        '''
        #endregion
        for key, value in message.items():
            value = str(value)
            total_tokens += len(encoding.encode(value))

    #模型回复起始标记消耗
    total_tokens += 2
    return total_tokens

#控制历史消息tokens
def truncate_history(messages):
    while count_tokens(messages) > TRUNCATE_THRESHOLD:
        #至少保留一轮对话
        if len(messages) <= 2:
            break

        #保留message[0],这是system的信息，从1开始删除
        del messages[1]
        #当messages[1]删除后，messages[2]自动变为messages[1]
        del messages[1]

    return messages

#工具调用
def run_tool(tool_call):
    try:
        function_args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError:
        return "错误，参数不是合法json参数，请重新生成正确参数"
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

        elif function_name == "search_faq":
            try:
                function_result = search_faq(**function_args)
            except Exception as e:
                function_result = f"未知错误,{str(e)}"

        else:
            function_result = f"错误，未知工具{function_name}"
        
        return function_result

#流式输出定义
def chat_stream(messages):
    #记录完整的回复
    full_reply = ""
    max_tool_rounds = 5  # 最多允许5轮工具调用
    current_round = 0
    
    while True:
        current_round += 1
        # 超过最大轮次强制结束，防止死循环
        if current_round > max_tool_rounds:
            full_reply = "抱歉，工具调用次数过多，请换一种问法。"
            break

        response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.7,
        stream=True,
        max_tokens=MAX_OUTPUT_TOKENS,
        tools=tools,
        tool_choice="auto"
        )
        #收集完整的消息，判断是否有工具调用
        response_message = None
        delta_content = "" #delta.content为流式输出中存放内容的地方
        tool_calls = []

        #region chunk结构
        '''
        流式输出的response是一个迭代器，需要通过for循环接收
        response并不是数据，只是一个数据传输的通道，print response只会得到一个对象地址
        流式输出中每次迭代输出的是ChatCompletionChunk对象，核心内容在choices[0].delta中
        chunk的结构为：
            {
                "id": "chatcmpl-abc123xyz",          # 本次请求的唯一ID
                "object": "chat.completion.chunk",   # 固定标识：流式分块对象，非流式为chat.completion
                "created": 1718438400,               # 创建时间戳
                "model": "gpt-oss-20b",              # 使用的模型名
                "system_fingerprint": "fp_xxx",      # 模型版本指纹（可选）
                "choices": [                         # 结果数组，n=1 时只有1个元素
                    {
                        "index": 0,                  # 序列索引，从 0 开始。n=1 时永远是 0；n>1 时靠它区分不同的生成结果
                        "delta": {                   # 核心：增量消息内容
                            "role": "assistant",
                            "content": "Python"
                        },
                        "finish_reason": None,       # 结束原因，生成过程中为 null
                        "logprobs": None             # 概率信息，默认不开启
                    }
                ],
                "usage": None                        #  Token 统计，通常最后一包才出现
            }

        第一个chunk：
            {
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "你好"
                    },
                    "finish_reason": None
                }]
            }
        过程中的chunk：
            {
                "choices": [{
                    "index": 0,
                    "delta": {
                        "content": "，我是你的助手"
                    },
                    "finish_reason": None
                }]
            }
        最后一个chunk：
            {
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 8,
                    "total_tokens": 18
                }
            }
        有工具调用的chunk：
        当模型触发 Function Calling 时，delta 中不再有 content，取而代之的是 tool_calls 增量，核心特点：
            每个工具调用靠 index 标识归属
            函数名、调用 ID 通常只在该工具的第一个分块出现
            arguments 是逐字返回的 JSON 字符串，需要全部拼接完成才能解析
            {
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": {
                                "arguments": "\"expression\": \"123+523\""
                            }
                        }]
                    },
                    "finish_reason": None
                }]
            }

        注意事项：
            不要用 delta 是否为空判断结束
                最后一个 chunk 的 delta 经常是空对象 {}，判断生成结束必须看 finish_reason 是否不为 None。
            content 可能为 None
                工具调用场景、思考过程输出场景下，delta.content 会是 None，直接拼接会报错，建议先判空：
        '''
        #endregion
        for chunk in response:
            #chunk中的choices可能为0，需跳过
            if len(chunk.choices) == 0:
                continue
            #delta为chunk中实际存储内容增量的地方
            delta = chunk.choices[0].delta

            #处理文本，content可能为None
            if delta.content is not None:
                delta_content += delta.content
                print(delta.content, end="", flush=True)

            #处理工具调用，此时delta中没有content只有tool_calls
            if delta.tool_calls:
                for tool_call in delta.tool_calls:
                    if tool_call.index >= len(tool_calls):
                        tool_calls.append(tool_call)
                    else:
                        if tool_call.function.arguments:
                            tool_calls[tool_call.index].function.arguments += tool_call.function.arguments

        # 将message填充到messages列表中
        response_message = {
            "role": "assistant",
            "content": delta_content if delta_content else None,
            "tool_calls": tool_calls if tool_calls else None
        }
        
        # print(f"tool_calls内容是{tool_calls}")
        # print("===================================")

        # print(f"response_message内容是{response_message}")
        # print("===================================")
        messages.append(response_message)
        # print(f"messages内容是{messages}")
        # print("===================================")

        ##没有工具调用，返回reply
        if not response_message.get("tool_calls"):
            full_reply = delta_content
            break
        
        #有工具调用，逐个返回结果
        for tool_call in response_message.get("tool_calls", []):
            result = run_tool(tool_call)
            tool_message = {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.function.name,
                "content": str(result)
            }
            messages.append(tool_message)

    print()
    return full_reply

def main():
    # 初始化对话历史
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.strip()}
    ]
    
    print("=" * 40)
    print("  电商智能客服 已上线")
    print("  输入 exit 退出对话")
    print("=" * 40)
    print("\n客服：您好，请问有什么可以帮您？")
    
    while True:
        user_input = input("\n你：")
        if user_input.strip().lower() == "exit":
            print("\n客服：感谢您的咨询，祝您生活愉快~")
            break

        messages.append({"role": "user", "content": user_input})
        messages = truncate_history(messages)
       
        
        print("\n客服：", end="", flush=True)
        reply = chat_stream(messages)
        # print(messages)
        # print(reply)

if __name__ == "__main__":
    main()