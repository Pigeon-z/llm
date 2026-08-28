import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "12_robot.py"


class DummyEmbeddings:
    def create(self, **kwargs):
        raise RuntimeError("embedding unavailable")


class DummyOpenAI:
    def __init__(self, *args, **kwargs):
        self.embeddings = DummyEmbeddings()


def load_robot_module(monkeypatch):
    monkeypatch.setattr("openai.OpenAI", DummyOpenAI)
    spec = importlib.util.spec_from_file_location("robot_module", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_search_faq_falls_back_to_keywords_when_embedding_unavailable(monkeypatch):
    module = load_robot_module(monkeypatch)

    result = module.search_faq("退换货")

    assert "退换货" in result
    assert "收到商品" in result or "订单详情页" in result


def test_count_tokens_handles_non_string_message_values(monkeypatch):
    module = load_robot_module(monkeypatch)

    messages = [
        {"role": "system", "content": "hello"},
        {"role": "assistant", "content": None},
        {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
        {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "sunny"},
    ]

    token_count = module.count_tokens(messages)

    assert token_count > 0
