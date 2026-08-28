from langchain_core.tools import tool
from langchain_classic.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_classic import hub
from langsmith import Client
from langchain_core.prompts import PromptTemplate
from langchain_classic.agents import create_openai_tools_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import os
from dotenv import load_dotenv
from datetime import datetime
import requests

#region预设参数
MODEL = "gpt-4o-mini"
MODEL_EMBEDDING = "text-embedding-3-small"
MAX_CONTEXT_TOKENS = 4096
MAX_OUTPUT_TOKENS = 500
TRUNCATE_THRESHOLD = MAX_CONTEXT_TOKENS - MAX_OUTPUT_TOKENS
TOP_K = 2
MAX_STEPS = 8  # 最大执行步数，防止死循环
#endregion

load_dotenv()

base_url = os.getenv("OPENAI_BASE_URL")
api_key = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(
    model=MODEL,
    api_key=api_key,
    base_url=base_url,
    temperature=0.3,
    max_tokens=MAX_OUTPUT_TOKENS
)

#region 工具定义
@tool
def add(a, b):
    """
    计算两个数的和，返回和
    :param a: 第一个加数
    :param b: 第二个加数
    """
    result = a+b
    return {"success":True, "result":result}

@tool
def multiply(a, b):
    """
    计算两个数的乘积，返回乘积
    :param a: 第一个乘数
    :param b: 第二个乘数
    """
    result = a*b
    return {"success":True, "result":result}

@tool
def get_current_time():
    """
    返回当前的日期和时间
    """
    result = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {"success":True, "result":result}

@tool
def get_weather(city):
    """
    获取城市名称，返回天气情况
    :param city: 要查询的城市名称，如北京，上海，深圳
    """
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

tools = [add, multiply, get_current_time, get_weather]
#endregion


#region 记忆定义
memory = ConversationBufferMemory(
    memory_key="chat_history",  # 记忆在提示词中的变量名
    return_messages=True        # 以消息对象格式返回，兼容聊天模型
)
#endregion

#region React定义
# 1. 拉取官方的 ReAct 标准提示词模板（也可以自定义）
# client = Client()
# prompt =  PromptTemplate.from_template("""
# Answer the following questions as best you can. You have access to the following tools:

# {tools}

# Use the following format strictly:

# Question: the input question you must answer
# Thought: you should always think about what to do
# Action: the action to take, should be one of [{tool_names}]
# Action Input: MUST be a valid JSON object with parameter names as keys, e.g. {{"a": 23, "b": 3}}
# Observation: the result of the action
# ... (this Thought/Action/Action Input/Observation can repeat N times)
# Thought: I now know the final answer
# Final Answer: the final answer to the original input question

# Begin!

# Question: {input}
# Thought:{agent_scratchpad}
# """)

# 1. 定义专用提示词模板，必须保留 agent_scratchpad 占位符
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是电商平台的官方智能客服，工号KF001，服务耐心专业。你可以调用工具获取信息，逐步推理解决用户问题，最终给出简洁准确的答案。"),
    MessagesPlaceholder("chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

# 创建原生工具调用 Agent
agent = create_openai_tools_agent(llm, tools, prompt)

# 创建执行器
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    verbose=True,
    max_iterations=MAX_STEPS,
    handle_parsing_errors=True
)
#endregion

# 调用 Agent 执行任务
result = agent_executor.invoke({"input": "北京的温度乘以3再加10是多少？"})

# 打印最终答案
print("\n最终答案：", result["output"])
