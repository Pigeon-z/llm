import tiktoken

encoding = tiktoken.encoding_for_model("gpt-4o-mini")

text = "你好，我正在学习大语言模型开发"
tokens = encoding.encode(text)

print(f"文本：{text}")
print(f"token数量：{len(tokens)}")