"""Unit tests for ChatMaritalk."""

import warnings
from typing import Any, Dict

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from langchain_community.chat_models.maritalk import (
    ChatMaritalk,
    MaritalkHTTPError,
    _convert_dict_to_message,
    _convert_message_to_dict,
)


def test_maritalk_default_model() -> None:
    llm = ChatMaritalk(api_key="test-key")
    assert llm.model == "sabia-3.1"


def test_maritalk_custom_model() -> None:
    llm = ChatMaritalk(api_key="test-key", model="sabiazinho-3.1")
    assert llm.model == "sabiazinho-3.1"


def test_maritalk_default_params() -> None:
    llm = ChatMaritalk(api_key="test-key")
    assert llm.temperature == 0.7
    assert llm.top_p == 0.95
    assert llm.max_tokens is None
    assert llm.max_retries == 2


def test_maritalk_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARITACA_API_KEY", "env-key")
    llm = ChatMaritalk()
    assert llm.api_key is not None
    assert llm.api_key.get_secret_value() == "env-key"


def test_maritalk_llm_type() -> None:
    llm = ChatMaritalk(api_key="test-key")
    assert llm._llm_type == "maritalk"


def test_maritalk_is_lc_serializable() -> None:
    assert ChatMaritalk.is_lc_serializable()


def test_maritalk_lc_secrets() -> None:
    llm = ChatMaritalk(api_key="test-key")
    assert "api_key" in llm.lc_secrets


def test_maritalk_identifying_params() -> None:
    llm = ChatMaritalk(api_key="test-key", model="sabia-3.1", temperature=0.5)
    params = llm._identifying_params
    assert params["model"] == "sabia-3.1"
    assert params["temperature"] == 0.5


def test_maritalk_deprecated_do_sample() -> None:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ChatMaritalk(api_key="test-key", do_sample=True)
        deprecation_warnings = [
            x for x in w if issubclass(x.category, DeprecationWarning)
        ]
        assert len(deprecation_warnings) >= 1
        assert "do_sample" in str(deprecation_warnings[0].message).lower()


# -- Message conversion tests --


def test_convert_human_message_to_dict() -> None:
    msg = HumanMessage(content="Hello")
    result = _convert_message_to_dict(msg)
    assert result == {"role": "user", "content": "Hello"}


def test_convert_ai_message_to_dict() -> None:
    msg = AIMessage(content="Hi there")
    result = _convert_message_to_dict(msg)
    assert result == {"role": "assistant", "content": "Hi there"}


def test_convert_system_message_to_dict() -> None:
    msg = SystemMessage(content="You are helpful.")
    result = _convert_message_to_dict(msg)
    assert result == {"role": "system", "content": "You are helpful."}


def test_convert_tool_message_to_dict() -> None:
    msg = ToolMessage(content="result", tool_call_id="call_123")
    result = _convert_message_to_dict(msg)
    assert result["role"] == "tool"
    assert result["tool_call_id"] == "call_123"


def test_convert_ai_message_with_tool_calls_to_dict() -> None:
    msg = AIMessage(
        content="",
        tool_calls=[{"name": "get_weather", "args": {"city": "SP"}, "id": "call_1"}],
    )
    result = _convert_message_to_dict(msg)
    assert result["role"] == "assistant"
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["function"]["name"] == "get_weather"


def test_convert_dict_to_ai_message() -> None:
    d = {"role": "assistant", "content": "Hello"}
    msg = _convert_dict_to_message(d)
    assert isinstance(msg, AIMessage)
    assert msg.content == "Hello"


def test_convert_dict_to_ai_message_with_tool_calls() -> None:
    d = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "SP"}',
                },
            }
        ],
    }
    msg = _convert_dict_to_message(d)
    assert isinstance(msg, AIMessage)
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0]["name"] == "get_weather"
    assert msg.tool_calls[0]["args"] == {"city": "SP"}


def test_convert_dict_to_human_message() -> None:
    d = {"role": "user", "content": "Hi"}
    msg = _convert_dict_to_message(d)
    assert isinstance(msg, HumanMessage)


def test_convert_dict_to_system_message() -> None:
    d = {"role": "system", "content": "Be helpful"}
    msg = _convert_dict_to_message(d)
    assert isinstance(msg, SystemMessage)


# -- API result creation tests --


def test_create_chat_result() -> None:
    llm = ChatMaritalk(api_key="test-key")
    response: Dict[str, Any] = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Brasília"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }
    result = llm._create_chat_result(response)
    assert len(result.generations) == 1
    assert result.generations[0].message.content == "Brasília"
    assert result.llm_output["token_usage"]["total_tokens"] == 15


def test_create_chat_result_with_tool_calls() -> None:
    llm = ChatMaritalk(api_key="test-key")
    response: Dict[str, Any] = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location": "São Paulo"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
    }
    result = llm._create_chat_result(response)
    msg = result.generations[0].message
    assert isinstance(msg, AIMessage)
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0]["name"] == "get_weather"


# -- Bind tools tests --


def test_bind_tools_with_pydantic() -> None:
    from pydantic import BaseModel, Field

    class GetWeather(BaseModel):
        """Get the weather."""

        location: str = Field(description="City name")

    llm = ChatMaritalk(api_key="test-key")
    bound = llm.bind_tools([GetWeather])
    assert bound is not None


def test_bind_tools_with_dict() -> None:
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
    }
    llm = ChatMaritalk(api_key="test-key")
    bound = llm.bind_tools([tool])
    assert bound is not None


# -- MaritalkHTTPError backward compat --


def test_maritalk_http_error_preserved() -> None:
    """Ensure MaritalkHTTPError still exists for backward compatibility."""
    assert issubclass(MaritalkHTTPError, Exception)
