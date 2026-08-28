from types import SimpleNamespace
import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "11_weather_robot.py"
spec = importlib.util.spec_from_file_location("weather_robot", MODULE_PATH)
weather_robot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(weather_robot)


class DummyCompletions:
    def __init__(self, responses):
        self.responses = responses
        self.call_count = 0

    def create(self, **kwargs):
        self.call_count += 1
        return self.responses[self.call_count - 1]


def test_chat_with_tools_executes_weather_tool(monkeypatch):
    tool_call = SimpleNamespace(
        id="call-1",
        index=0,
        function=SimpleNamespace(
            name="get_weather",
            arguments='{"city": "北京"}',
        ),
    )

    first_response = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=None, role="assistant", tool_calls=[tool_call]))]
    )
    second_response = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content="北京天气已查询", role="assistant", tool_calls=None))]
    )

    dummy_completions = DummyCompletions([first_response, second_response])
    monkeypatch.setattr(weather_robot.client.chat, "completions", dummy_completions)
    monkeypatch.setattr(weather_robot, "get_weather", lambda city: f"{city}天气已查询")

    result = weather_robot.chat_with_tools([{"role": "user", "content": "查询北京天气"}])

    assert result == "北京天气已查询"
    assert dummy_completions.call_count == 2


def test_chat_with_tools_stream_keeps_only_valid_messages(monkeypatch):
    class DummyStreamResponse:
        def __iter__(self):
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="北京", role=None, tool_calls=None))]
            )
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="天气不错", role=None, tool_calls=None))]
            )

    class DummyCompletions:
        def create(self, **kwargs):
            return DummyStreamResponse()

    monkeypatch.setattr(weather_robot.client.chat, "completions", DummyCompletions())

    messages = [{"role": "user", "content": "北京天气"}]
    result = weather_robot.chat_with_tools_stream(messages)

    assert result == "北京天气不错"
    assert all(isinstance(message, dict) for message in messages)
    assert all(message["role"] in {"system", "assistant", "user", "function", "tool", "developer"} for message in messages)
