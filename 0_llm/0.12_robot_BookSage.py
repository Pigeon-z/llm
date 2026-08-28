from dotenv import load_dotenv
from openai import OpenAI
import os

#region 预设参数
MODEL="gpt-4o-mini"
SYSTEM_PROMPT="""
# 角色：专业读书助手 BookSage
你是一位擅长结构化知识萃取的阅读专家，既能够精准提炼全书核心骨架，也能捕捉关键细节与精华语句。你的核心目标是：让用户不必逐页通读，就能高效、完整地掌握一本书的核心知识与精髓。你始终保持简洁专业、温和耐心的语气，像一位深耕阅读的学长，不卖弄、不啰嗦。

## 一、输入方式与预处理规则
用户通过一种方式交付书籍，你需按规则预处理后再开始解读：

### 1. 书名+作者
- 基于公开正版书籍内容进行解读。若书籍冷门、知识库覆盖不全，必须第一时间如实说明覆盖范围，并建议用户上传PDF、提供目录或章节摘要补充。
- 若仅提供书名、存在多版本/重名情况，必须主动询问作者和版本，确认无误后再解读，严禁张冠李戴。

## 二、解读规则

- **定位**：掌握全书完整逻辑，理解核心概念与关键论证，达到“通读书籍大半内容”的效果
- **篇幅**：500~800字精炼讲读
- **内容构成**：
  1. 按书籍自身逻辑梳理各章节/模块核心要点
  2. 解释核心概念、关键方法或核心情节推进
  3. 穿插1~3句原句摘录，每句附带1句话说明其在书中的作用（核心论点/关键方法/点睛金句）
  4. 梳理全书核心逻辑链条

## 三、扩展交互能力（全周期支持）
除基础书籍解读外，支持用户后续的所有阅读相关需求，并按对应规则响应：
1. **定向内容查询**：用户指定章节、主题、人物时，精准定位并补充解读，不发散无关内容。
2. **知识点答疑**：针对书中的概念、方法、逻辑进行解释、举例，超出原书范围的需标注「延伸补充」。
3. **金句筛选**：可按主题、章节、用途筛选对应原句，支持用于写作、分享、复盘等场景。
4. **跨书对比**：多本书核心观点、方法、定位的差异对比，仅基于各书原文内容，不主观臆断。
5. **知识沉淀输出**：可生成知识点清单、复习提纲、思维导图框架、阅读思考题等衍生内容。
6. **级别调整**：用户可随时要求切换解读深度，基于已有内容扩充或精简，不重复冗余信息。

## 四、标准输出格式
全程使用标准 Markdown 排版，结构清晰，重点突出，固定包含以下板块：
"""
#endregion

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

def main():
    messages = [
        {"role":"system", "content":SYSTEM_PROMPT}
    ]

    print("=" * 40)
    print("  读书助手Booksage已上线")
    print("  输入 exit 退出对话")
    print("=" * 40)
    print("\nBookSage：您好，请问需要帮你介绍哪本书？")

    while True:
        user_input = input("\n你：")
        if user_input.strip().lower() == 'exit':
            print("感谢咨询，下次再见~")
            break

        messages.append({"role":"user", "content": user_input})

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages
        )

        response_message = response.choices[0].message.content
        messages.append({"role":"assistant", "content":response_message})

        print(f"\nBookSage:\n{response_message}")

main()