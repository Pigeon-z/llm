# region 项目介绍
# planner_robot.py
# 在robot的基础上增加规划器
# 规划器包括三个功能：1、拆解任务，将任务分步骤 2、监控进度，并保证agent朝目标的方向进行 3、根据返回结果反思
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
    result = a+b
    return {
        "result":result
    }

def multiply(a, b):
    result = a*b
    return {
            "result":result
        }

def get_current_time():
    return {
        "result":datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

def get_weather(city):
    url = f'https://uapis.cn/api/v1/misc/weather?city={city}'

    response = requests.get(url, timeout=10)
    response.raise_for_status()
    data = response.json()

    if "code" in data and data["code"] != "SUCCESS":
        return {"success": False, "erro": data.get("message", "未知错误")}

    return {
        "success": True,
        "province": data.get("province", "未知"),
        "weather": data.get("weather", "未知"),
        "temperature": data.get("temperature", "未知"),
        "humidity": data.get("humidity", "未知"),
        "report_time": data.get("report_time", "未知")
    }
    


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
import re

def resolve_params(raw_params, step_results):
    """
    解析参数中的占位符 {{step_X.field}}，替换为历史步骤的真实执行结果
    :param raw_params: 规划生成的原始参数字典
    :param step_results: 已执行步骤的结果字典
    :return: 替换后的真实参数
    """
    resolved = {}
    # 正则匹配 {{step_数字.字段名}} 格式，捕获步骤号和字段名
    pattern = r"\{\{step_(\d+)\.(\w+)\}\}"
    
    for key, value in raw_params.items():
        if not isinstance(value, str):
            # 非字符串类型（数字、布尔）直接保留
            resolved[key] = value
            continue

        matches = re.findall(pattern, value)
        if not matches:
            # 没有占位符，直接保留
            resolved[key] = value
            continue

        # 逐个替换占位符
        final_value = value
        for step_num_str, field_name in matches:
            step_id = int(step_num_str)
            # 校验步骤是否已执行
            if step_id not in step_results:
                continue
            
            step_result = step_results[step_id]
            # 校验字段是否存在
            if not isinstance(step_result, dict) or field_name not in step_result:
                continue

            real_val = step_result[field_name]
            # 如果整个参数就是一个占位符，直接返回原始类型（保证数字还是数字）
            if value == f"{{{{step_{step_id}.{field_name}}}}}":
                final_value = real_val
            else:
                # 部分拼接的场景，转成字符串替换
                final_value = final_value.replace(
                    f"{{{{step_{step_id}.{field_name}}}}}",
                    str(real_val)
                )
        
        resolved[key] = final_value
    
    return resolved

# plan函数
def generate_plan(user_goal):
    """
    任务规划函数，根据用户目标，生成结构化的执行步骤
    """
    system_prompt = """
        你是一个资深的任务规划专家，非常善于将复杂的任务拆解成多个步骤完成。你的工作是将用户的目标，拆解为有序的步骤。

        可用工具列表：
        1. add(a, b)：计算两个数字的和
        2. multiply(a, b)：计算两个数字的乘积
        3. get_weather(city)：查询指定城市的实时天气
        4. get_current_time()：获取当前日期时间
        5. search_faq(user_query)：查询客服常见问题知识库

        拆解规则：
        1、每个步骤只调用一个工具，严格依赖顺序排列
        2、参数如果依赖前面步骤的结果，使用 {{step_步骤号.字段名}} 格式引用，例如 {{step_1.temperature}} 表示引用步骤1返回的temperature字段
        3、只能使用上面标注的函数，严禁编造不存在的函数
        4、输出严格的JSON格式，包含step数组，每个元素有step_id、tool_name、params、description四个字段
        例子如下：
            用户目标：深圳当前的温度，乘以3，结果是多少？
            拆解步骤为：
                {
                    "steps": [
                        {
                        "step_id": 1,
                        "tool_name": "get_weather",
                        "params": {"city": "深圳"},
                        "description": "查询深圳当前天气温度"
                        },
                        {
                        "step_id": 2,
                        "tool_name": "multiply",
                        "params": {"a": "{{step_1.temperature}}", "b": 3},
                        "description": "将温度乘以3"
                        }
                    ]
                }            
    """
    
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_goal}
        ],
        response_format={"type": "json_object"},
        temperature=0.3
    )

    #解析json计划
    plan_result = json.loads(response.choices[0].message.content)["steps"]
    return plan_result

def execute_plan(steps):
    """
    按步骤执行计划，返回每一步的结果
    """
    step_results = {} #保存每一步的结果，key是step_id

    for step in steps:
        step_id = step["step_id"]
        tool_name = step["tool_name"]
        raw_params = step["params"]
        description = step["description"]

        print(f"\n---执行步骤{step_id}，{description}---")

        # ========== 新增：解析替换参数占位符 ==========
        params = resolve_params(raw_params, step_results)
        print(f"解析后参数：{params}")

        # 构造工具调用对象，复用我们已有的run_tool函数
        # 先构造一个模拟的tool_call对象，兼容run_tool的入参格式
        class MockToolCall:
            def __init__(self, name, args):
                self.function = type('obj', (object,), {
                    'name': name,
                    'arguments': json.dumps(args)
                })
                self.id = f"step_{step_id}"
        
        tool_call = MockToolCall(tool_name, params)
        print(f"tool_call.name:{tool_call.function.name}")
        print(f"tool_call.args:{tool_call.function.arguments}")
        result = run_tool(tool_call)
        step_results[step_id] = result
        
        print(f"执行结果：{result}")
    
    return step_results

def summarize_result(user_goal, step_results):
    """
    基于所有步骤的执行结果，生成最终回答
    """
    # 把结果拼成文本
    result_text = ""
    for step_id, result in step_results.items():
        result_text += f"步骤{step_id}结果：{result}\n"
    
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "请基于下面的执行结果，回答用户的原始问题，语言简洁明了。"},
            {"role": "user", "content": f"用户问题：{user_goal}\n\n执行结果：\n{result_text}"}
        ],
        temperature=0.7
    )
    
    return response.choices[0].message.content

def agent_with_planner(user_goal):
    """
    带规划器的Agent完整流程：规划 → 执行 → 汇总
    """
    print("===== 阶段1：任务规划 =====")
    steps = generate_plan(user_goal)
    print(f"生成执行计划，共{len(steps)}步")
    for step in steps:
        print(f"  步骤{step['step_id']}：{step['description']}")
    
    print("\n===== 阶段2：执行计划 =====")
    step_results = execute_plan(steps)
    
    print("\n===== 阶段3：汇总结果 =====")
    print(f"step_results{step_results}")
    final_answer = summarize_result(user_goal, step_results)
    
    print("\n最终回答：")
    print(final_answer)
    return final_answer
    
def main():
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
    
        print("\n客服：", end="", flush=True)
        reply = agent_with_planner(user_input)
        # print(messages)
        # print(reply)

if __name__ == "__main__":
    main()