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
import requests
import chromadb
from chromadb.utils import embedding_functions
from datetime import datetime
import inspect
import re

#region预设参数
MODEL = "gpt-4o-mini"
MODEL_EMBEDDING = "text-embedding-3-small"
MAX_CONTEXT_TOKENS = 4096
MAX_OUTPUT_TOKENS = 500
TRUNCATE_THRESHOLD = MAX_CONTEXT_TOKENS - MAX_OUTPUT_TOKENS
TOP_K = 2
MAX_STEPS = 8  # 最大执行步数，防止死循环
#endregion

#region 任务状态类
class ReActTask:
    def __init__(self, goal):
        self.goal = goal
        self.step_count = 0
        self.status = "running"  # running / success / failed
        self.history = []  # 每一步的记录：{thought, action, observation}
        self.final_answer = ""
        self.error_msg = ""
    
    def add_step(self, thought, action=None, observation=None):
        """记录一步执行历史"""
        self.history.append({
            "thought": thought,
            "action": action,
            "observation": observation
        })
        self.step_count += 1
    
    def finish(self, answer):
        """任务正常完成"""
        self.final_answer = answer
        self.status = "success"
    
    def fail(self, error):
        """任务执行失败"""
        self.error_msg = error
        self.status = "failed"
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

#region chromadb持久化记忆
# 初始化持久化客户端，数据存在本地 chroma_memory 文件夹，重启不丢失
chroma_client = chromadb.PersistentClient(path="./chroma_memory")

# 配置 OpenAI 嵌入函数，复用你已有的 key 和 base_url
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=api_key,
    api_base=base_url,
    model_name=MODEL_EMBEDDING
)

# 创建或获取集合，指定嵌入函数
memory_collection = chroma_client.get_or_create_collection(
    name="agent_semantic_memory",
    embedding_function=openai_ef,
    metadata={"description": "Agent 语义记忆库"}
)

def add_semantic_memory(content, metadata=None, id=None):
    """
    写入一条语义记忆
    :param content: 记忆的文本内容
    :param metadata: 附加元数据，比如类型、时间、用户标识
    """
    if metadata is None:
        metadata = {}
    
    # 用时间戳生成唯一ID，也可以自定义业务ID
    if id is None:
        mem_id = f"mem_{datetime.now().timestamp():.0f}"
    else:
        mem_id = id
    
    memory_collection.add(
        documents=[content],
        metadatas=[metadata],
        ids=[mem_id]
    )

def retrieve_memory(query, top_k=3, filter_cond=None):
    """
    按语义相似度检索记忆
    :param query: 查询文本
    :param top_k: 返回最相关的条数
    :param filter_cond: 元数据过滤条件，比如 {"type": "conversation"}
    :return: 相关记忆文本列表
    """
    results = memory_collection.query(
        query_texts=[query],
        n_results=top_k,
        where=filter_cond
    )
    
    # 返回结果是二维数组，取第一个查询的结果
    return results["documents"][0]
    
def save_conversation_turn(user_input, assistant_reply):
    """保存单轮对话到语义记忆库"""
    memory_text = f"用户提问：{user_input}\n助手回答：{assistant_reply}"
    add_semantic_memory(
        content=memory_text,
        metadata={
            "type": "conversation",
            "timestamp": datetime.now().isoformat()
        }
    )

def save_session_summary(messages):
    """生成会话摘要，存入长期记忆"""
    # 提取对话内容，去掉系统提示
    conversation_text = json.dumps(messages[1:], ensure_ascii=False)
    
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "请用不超过100字总结这段对话的核心内容、用户需求和关键信息，只输出摘要，不要多余内容。"},
            {"role": "user", "content": conversation_text}
        ],
        temperature=0.3
    )
    
    summary = response.choices[0].message.content
    
    # 存入向量库，标记为会话摘要
    add_semantic_memory(
        content=f"会话摘要：{summary}",
        metadata={
            "type": "session_summary",
            "timestamp": datetime.now().isoformat()
        }
    )
    return summary
#endregion

#region FAQ向量知识库构建
# 客服常见问题知识库
faq_collection = chroma_client.get_or_create_collection(
    name="faq_memory",
    embedding_function=openai_ef,
    metadata={"hnsw:space": "cosine"}
)

FAQ_KNOWLEDGE = [
    {"question": "怎么退换货？", "answer": "收到商品7天内，商品未使用不影响二次销售，可在订单详情页申请退换货，运费由质量问题商家承担，个人原因用户承担。"},
    {"question": "发货时间是多久？", "answer": "下单后48小时内安排发货，周末及节假日顺延，偏远地区可能延迟1-2天。"},
    {"question": "支持哪些支付方式？", "answer": "支持微信支付、支付宝、银行卡支付，暂不支持货到付款。"},
    {"question": "怎么查询物流？", "answer": "可以在订单详情页查看实时物流信息，也可以提供订单号帮您查询。"},
    {"question": "商品有保修吗？", "answer": "全场商品享受全国联保，主机保修1年，配件保修3个月，凭订单即可申请售后。"}
]

def init_faq_collection():
    ids = [f"faq_{i}" for i in range(len(FAQ_KNOWLEDGE))]
    documents = [item["question"] for item in FAQ_KNOWLEDGE]
    metadatas = [{"question": item["question"], "answer": item["answer"]} for item in FAQ_KNOWLEDGE]

    faq_collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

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

TOOL_REGISTRY = {}
def register_tool(name=None, description="", params_schema=None):
    def decorator(func):
        tool_name = name if name else func.__name__
        TOOL_REGISTRY[tool_name] = {
            "func":func,
            "name":tool_name,
            "description":description,
            "params_schema":params_schema
        }
        return func
    return decorator

#region 工具定义
@register_tool(
        description="从常见问题知识库中检索相关答案，适用于退换货、发货、支付、保修等常规咨询问题",
        params_schema={
            "type": "object",
            "properties": {
                "user_query": {
                    "type": "string",
                    "description": "用户的问题原文"
                }
            },
            "required": ["user_query"]
        }
)
def search_faq(user_query, top_k=2):
    results = faq_collection.query(
        query_texts=[user_query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    if not docs:
        return "知识库中没有相关问题"

    answer_list = []
    for meta in metas:
        q = meta.get("question", "")
        a = meta.get("answer", "")
        answer_list.append(f"问：{q}\n答：{a}")

    result =  "\n\n".join(answer_list)
    return {"success":True, "result":result}

@register_tool(
        description="计算两个数的和，返回和",
        params_schema={
            "type":"object",
            "properties":{
                "a":{"type":"number", "description":"第一个加数"},
                "b":{"type":"number", "description":"第二个加数"}
            },
            "required":["a", "b"]
        }
)
def add(a, b):
    result = a+b
    return {"success":True, "result":result}

@register_tool(
        description="计算两个数的乘积，返回乘积",
        params_schema={
            "type":"object",
            "properties":{
                "a":{"type":"number", "description":"第一个乘数"},
                "b":{"type":"number", "description":"第二个乘数"}
            },
            "required":["a", "b"]
        }
)
def multiply(a, b):
    result = a*b
    return {"success":True, "result":result}

@register_tool(
        description="获得当前的日期和时间并返回",
        params_schema={
            "type": "object",
            "properties":{},
        "required":[]
        }
)
def get_current_time():
    result = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {"success":True, "result":result}

@register_tool(
        description="获取城市名，返回天气情况",
        params_schema={
            "type":"object",
            "properties":{
                "city":{
                    "type":"string",
                    "description":"要查询的城市名称，如北京，上海，深圳"
                }
            },
            "required":["city"]
        }
)
def get_weather(city):
    url = f'https://uapis.cn/api/v1/misc/weather?city={city}'

    response = requests.get(url, timeout=10)

    data = response.json()

    result = {
        "province": data.get("province", "未知"),
        "weather": data.get("weather", "未知"),
        "temperature": data.get("temperature", "未知"),
        "humidity": data.get("humidity", "未知"),
        "report_time": data.get("report_time", "未知")
    }

    return {"success":True, "result":result}

#endregion

#参数校验
def validate_params(func, params):
    sig = inspect.signature(func)

    for name, param in sig.parameters.items():
        if param.default is inspect.Parameter.empty and name not in params:
            return False, f"缺少必须参数，{name}"

    filter_params = {k: v for k, v in params.items() if k in sig.parameters}

    return True, filter_params

#工具调用
def run_tool(tool_call):
    try:
        function_args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError:
        return "错误，参数不是合法json参数，请重新生成正确参数"

    tool_name = tool_call.function.name

    if tool_name not in TOOL_REGISTRY:
        return{"success":False, "error":f"位置工具：{tool_name}"}

    tool_info = TOOL_REGISTRY[tool_name]
    func = tool_info["func"]

    valid, result = validate_params(func, function_args)
    if not valid:
        return {"success":False, "error":result}
    filter_params = result

    try:
        return func(**filter_params)
    except Exception as e:
        return {"success":False, "error":f"工具执行异常：{str(e)}"}

def build_tool_list():
    tools = []
    for tool_info in TOOL_REGISTRY.values():
        tools.append({
            "type":"function",
            "function":{
                "name":tool_info["name"],
                "description":tool_info["description"],
                "parameters":tool_info["params_schema"]
            }
        })
    return tools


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
        del messages[1:3]

    return messages


def build_react_system_prompt(related_memories=None):
    memory_text = "\n".join([f"- {m}" for m in related_memories]) if related_memories else "暂无"
    
    # 从工具注册中心自动生成工具说明
    tool_descriptions = []
    for tool_info in TOOL_REGISTRY.values():
        params = json.dumps(tool_info["params_schema"], ensure_ascii=False)
        tool_descriptions.append(
            f"- {tool_info['name']}: {tool_info['description']}\n  参数格式：{params}"
        )
    tool_list_text = "\n".join(tool_descriptions)
    
    return f"""
    你是一个擅长推理和工具使用的智能助手，你需要通过「思考-行动-观察」的循环，逐步解决用户的问题。
    可以通过工具查询时，必须优先使用工具，严禁直接调用历史记录内的信息。
    【可用工具列表】
    {tool_list_text}

    【相关历史记忆】
    {memory_text}

    【输出格式要求】
    每一轮你必须严格按照以下两种格式之一输出，不要有多余内容：

    格式1：需要调用工具时
    <thought>你的思考过程，分析当前情况，说明为什么要调用这个工具</thought>
    <action>
    <tool_name>工具名称</tool_name>
    <tool_params>JSON格式的参数字典</tool_params>
    </action>

    格式2：信息足够，给出最终答案时
    <thought>说明为什么可以给出最终答案</thought>
    <final_answer>你的最终回答内容</final_answer>

    【规则】
    1.  每次只执行一个行动，不要一次调用多个工具
    2.  必须严格使用上面列出的工具，不能编造不存在的工具
    3.  调用工具参数必须正确，类型要匹配
    4.  只有当信息足够回答用户问题时，才输出 final_answer
    5.  绝对不可以编造信息，所有事实都必须来自工具返回结果或历史记忆
    6.  所有答案可以调用工具，必须优先从工具查询结果中获取，严禁直接使用历史信息，跳过工具。
    7、 你的输出只能包含指定的 XML 标签，不能有任何额外的问候语、解释语、markdown 标记
    """.strip()

def build_chat_messages(task, system_prompt):
    """根据任务历史，构造当前轮的对话消息"""
    messages = [{"role": "system", "content": system_prompt}]
    
    # 把每一轮的思考、行动、观察转换成对话历史
    for step in task.history:
        # 模型的思考+行动 作为助手消息
        assistant_content = f"<thought>{step['thought']}</thought>\n"
        if step["action"]:
            assistant_content += f"""<action>
            <tool_name>{step['action']['tool_name']}</tool_name>
            <tool_params>{json.dumps(step['action']['tool_params'], ensure_ascii=False)}</tool_params>
            </action>"""
        messages.append({"role": "assistant", "content": assistant_content})
        
        # 观察结果 作为用户角色的工具返回（也可以用tool角色，这里用文本方式更通用）
        if step["observation"]:
            messages.append({"role": "user", "content": f"<observation>{step['observation']}</observation>"})
    
    # 最后加上用户的原始目标，驱动模型继续思考
    messages.append({"role": "user", "content": f"用户目标：{task.goal}"})
    return messages

def parse_react_response(content):
    """
    解析模型的ReAct输出，提取思考、行动或最终答案
    返回：(thought, action_dict, final_answer)
    action_dict 包含 tool_name 和 tool_params；final_answer 非空表示任务完成
    """
    # 提取思考
    thought_match = re.search(r"<thought>(.*?)</thought>", content, re.DOTALL)
    thought = thought_match.group(1).strip() if thought_match else "无思考内容"
    
    # 提取最终答案
    final_match = re.search(r"<final_answer>(.*?)</final_answer>", content, re.DOTALL)
    if final_match:
        return thought, None, final_match.group(1).strip()
    
    # 提取行动
    action_match = re.search(r"<action>(.*?)</action>", content, re.DOTALL)
    if action_match:
        action_block = action_match.group(1)
        name_match = re.search(r"<tool_name>(.*?)</tool_name>", action_block, re.DOTALL)
        params_match = re.search(r"<tool_params>(.*?)</tool_params>", action_block, re.DOTALL)
        
        if name_match and params_match:
            tool_name = name_match.group(1).strip()
            try:
                tool_params = json.loads(params_match.group(1).strip())
            except json.JSONDecodeError:
                return thought, None, None  # 参数解析失败，当作无效格式
            return thought, {"tool_name": tool_name, "tool_params": tool_params}, None
    
    # 都没匹配到，格式错误
    return thought, None, None


def run_react_agent(user_goal):
    """ReAct Agent 主入口，执行完整的思考-行动循环"""
    # 1. 初始化任务
    task = ReActTask(user_goal)
    
    # 2. 召回相关记忆
    related_memories = retrieve_memory(user_goal, top_k=2)
    
    # 3. 构建系统提示
    system_prompt = build_react_system_prompt(related_memories)
    
    print(f"===== 任务开始：{user_goal} =====")
    
    # 4. 主循环
    while task.status == "running":
        # 轮次超限，强制终止
        if task.step_count >= MAX_STEPS:
            task.fail(f"已达到最大执行步数 {MAX_STEPS}，任务终止")
            break
        
        # 4.1 构造当前对话上下文
        messages = build_chat_messages(task, system_prompt)
        
        # 4.2 调用模型思考
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=MAX_OUTPUT_TOKENS
        )
        reply_content = response.choices[0].message.content
        
        # 4.3 解析输出
        thought, action, final_answer = parse_react_response(reply_content)
        
        print(f"\n--- 第 {task.step_count + 1} 步 ---")
        print(f"思考：{thought}")
        
        # 情况1：输出了最终答案，任务完成
        if final_answer:
            task.add_step(thought=thought)
            task.finish(final_answer)
            print(f"最终答案：{final_answer}")
            break
        
        # 情况2：解析出了行动，执行工具
        if action:
            tool_name = action["tool_name"]
            tool_params = action["tool_params"]
            print(f"行动：调用 {tool_name}，参数：{tool_params}")
            
            # 构造模拟工具调用对象，复用 run_tool
            class MockToolCall:
                def __init__(self, name, params):
                    self.function = type('obj', (object,), {
                        'name': name,
                        'arguments': json.dumps(params)
                    })
                    self.id = f"step_{task.step_count}"
            
            tool_call = MockToolCall(tool_name, tool_params)
            result = run_tool(tool_call)
            
            # 统一格式化观察结果
            if result["success"]:
                observation = str(result["result"])
            else:
                observation = f"执行失败：{result['error']}"
            
            print(f"观察：{observation}")
            
            # 记录这一步
            task.add_step(
                thought=thought,
                action=action,
                observation=observation
            )
        
        # 情况3：格式解析失败，让模型重新输出
        else:
            error_obs = "输出格式错误，请严格按照指定的XML标签格式输出，不要有多余内容。"
            print(f"观察：{error_obs}")
            task.add_step(
                thought=thought,
                action=None,
                observation=error_obs
            )
    
    # 5. 任务结束，保存到记忆
    if task.status == "success":
        save_conversation_turn(user_goal, task.final_answer)
    
    print("\n===== 任务结束 =====")
    return task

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


def main():
    # 初始化对话历史
    messages = [
            {"role": "system", "content": build_react_system_prompt()}
        ]
    
    print("=" * 40)
    print("  智能客服 已上线")
    print("  输入 exit 退出对话")
    print("=" * 40)
    print("\n客服：您好，请问有什么可以帮您？")
    
    while True:
        user_input = input("\n你：")
        if user_input.strip().lower() == "exit":
            print("\n客服：感谢您的咨询，祝您生活愉快~")
            break

        related_memories = retrieve_memory(user_input, top_k=3)
        dynamic_prompt = build_react_system_prompt(related_memories)
        messages[0]["content"] = dynamic_prompt

        messages.append({"role": "user", "content": user_input})
        messages = truncate_history(messages)
       
        
        print("\n客服：", end="", flush=True)
        reply = run_react_agent(user_input)
        save_conversation_turn(user_input, reply)
        # print(messages)
        # print(reply)

if __name__ == "__main__":
    if faq_collection.count() == 0:
        init_faq_collection()
    main()