"""Maritaca AI chat model integration.

Maritaca AI provides Brazilian Portuguese-optimized language models
(Sabiá family), offering excellent performance for Portuguese text
generation, analysis, and understanding tasks.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import warnings
from http import HTTPStatus
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import requests
from langchain_core.callbacks.manager import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import (
    BaseChatModel,
    agenerate_from_stream,
    generate_from_stream,
)
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.ai import UsageMetadata
from langchain_core.messages.tool import ToolCall
from langchain_core.messages.tool import tool_call as create_tool_call
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.output_parsers.openai_tools import (
    JsonOutputKeyToolsParser,
    PydanticToolsParser,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableMap, RunnablePassthrough
from langchain_core.tools import BaseTool
from langchain_core.utils import get_from_dict_or_env
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from requests import Response
from requests.exceptions import HTTPError

logger = logging.getLogger(__name__)

# HTTP status code for rate limiting
_HTTP_TOO_MANY_REQUESTS = 429


class MaritalkHTTPError(HTTPError):
    """HTTP error from the Maritaca API.

    .. deprecated::
        This error class is kept for backward compatibility.
        New code should catch ``requests.exceptions.HTTPError`` instead.
    """

    def __init__(self, request_obj: Response) -> None:
        self.request_obj = request_obj
        try:
            response_json = request_obj.json()
            if "detail" in response_json:
                api_message = response_json["detail"]
            elif "message" in response_json:
                api_message = response_json["message"]
            else:
                api_message = response_json
        except Exception:
            api_message = request_obj.text

        self.message = api_message
        self.status_code = request_obj.status_code

    def __str__(self) -> str:
        status_code_meaning = HTTPStatus(self.status_code).phrase
        formatted_message = f"HTTP Error: {self.status_code} - {status_code_meaning}"
        formatted_message += f"\nDetail: {self.message}"
        return formatted_message


def _parse_tool_calling(tool_call: dict) -> ToolCall:
    """Parse an OpenAI-format tool call dict into a LangChain ToolCall."""
    name = tool_call.get("function", {}).get("name", "")
    try:
        args = json.loads(tool_call["function"]["arguments"])
    except (json.JSONDecodeError, TypeError, KeyError):
        args = {}
    id_ = tool_call.get("id")
    return create_tool_call(name=name, args=args, id=id_)


def _convert_tool_call_to_dict(tool_call: ToolCall) -> Dict[str, Any]:
    """Convert a LangChain ToolCall to an OpenAI-format dict."""
    return {
        "type": "function",
        "function": {
            "name": tool_call["name"],
            "arguments": json.dumps(tool_call["args"]),
        },
        "id": tool_call.get("id"),
    }


def _convert_message_to_dict(message: BaseMessage) -> Dict[str, Any]:
    """Convert a LangChain message to an OpenAI-format message dict."""
    if isinstance(message, ChatMessage):
        message_dict: Dict[str, Any] = {
            "role": message.role,
            "content": message.content,
        }
    elif isinstance(message, HumanMessage):
        message_dict = {"role": "user", "content": message.content}
    elif isinstance(message, AIMessage):
        message_dict = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            message_dict["tool_calls"] = [
                _convert_tool_call_to_dict(tc) for tc in message.tool_calls
            ]
    elif isinstance(message, SystemMessage):
        message_dict = {"role": "system", "content": message.content}
    elif isinstance(message, ToolMessage):
        message_dict = {
            "role": "tool",
            "content": message.content,
            "tool_call_id": message.tool_call_id,
        }
    else:
        raise ValueError(f"Got unknown message type: {type(message)}")

    if "name" in message.additional_kwargs:
        message_dict["name"] = message.additional_kwargs["name"]
    return message_dict


def _convert_dict_to_message(response_dict: Mapping[str, Any]) -> BaseMessage:
    """Convert an OpenAI-format response message dict to a LangChain message."""
    role = response_dict.get("role", "assistant")
    content = response_dict.get("content", "") or ""

    if role == "assistant":
        tool_calls_data = response_dict.get("tool_calls") or []
        tool_calls = [_parse_tool_calling(tc) for tc in tool_calls_data]
        return AIMessage(content=content, tool_calls=tool_calls)
    elif role == "user":
        return HumanMessage(content=content)
    elif role == "system":
        return SystemMessage(content=content)
    elif role == "tool":
        return ToolMessage(
            content=content,
            tool_call_id=response_dict.get("tool_call_id", ""),
        )
    else:
        return ChatMessage(content=content, role=role)


def _create_usage_metadata(usage: Dict[str, Any]) -> UsageMetadata:
    """Create UsageMetadata from API usage dict."""
    return UsageMetadata(
        input_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("completion_tokens", 0),
        total_tokens=usage.get("total_tokens", 0),
    )


class ChatMaritalk(BaseChatModel):
    """`MariTalk` Chat models API.

    Maritaca AI provides Brazilian Portuguese-optimized language models
    (Sabiá family). This class uses the OpenAI-compatible
    ``/api/chat/completions`` endpoint.

    To use, set the ``MARITACA_API_KEY`` environment variable or pass
    ``api_key`` to the constructor.

    Setup:
        .. code-block:: bash

            export MARITACA_API_KEY="your-api-key"

    Instantiate:
        .. code-block:: python

            from langchain_community.chat_models import ChatMaritalk

            chat = ChatMaritalk(model="sabia-3.1")

    Invoke:
        .. code-block:: python

            messages = [
                ("system", "Você é um assistente prestativo."),
                ("human", "Qual é a capital do Brasil?"),
            ]
            chat.invoke(messages)

    Stream:
        .. code-block:: python

            for chunk in chat.stream(messages):
                print(chunk.text, end="")

    Tool calling:
        .. code-block:: python

            from pydantic import BaseModel, Field

            class GetWeather(BaseModel):
                '''Get the weather for a location.'''
                location: str = Field(description="City name")

            model_with_tools = chat.bind_tools([GetWeather])
            model_with_tools.invoke("Qual o clima em São Paulo?")
    """

    api_key: Optional[SecretStr] = Field(default=None)
    """Maritaca API key.

    Automatically read from ``MARITACA_API_KEY`` env var if not provided.
    """

    model: str = Field(default="sabia-3.1")
    """Model name to use.

    Available models:

    - ``sabia-3.1``: Most capable model, 128k context
    - ``sabiazinho-3.1``: Fast and economical, 32k context
    - ``sabiazinho-4``: Latest fast model with vision, 128k context
    """

    api_base: str = Field(
        default="https://chat.maritaca.ai/api",
    )
    """Base URL for the Maritaca API."""

    temperature: float = 0.7
    """Sampling temperature (0.0 to 2.0)."""

    max_tokens: Optional[int] = None
    """Maximum number of tokens to generate."""

    top_p: float = 0.95
    """Nucleus sampling parameter."""

    stop: Optional[List[str]] = None
    """Default stop sequences."""

    frequency_penalty: float = 0.0
    """Frequency penalty (-2.0 to 2.0)."""

    presence_penalty: float = 0.0
    """Presence penalty (-2.0 to 2.0)."""

    n: int = 1
    """Number of completions to generate."""

    streaming: bool = False
    """Whether to stream results."""

    request_timeout: Optional[float] = Field(default=60.0, alias="timeout")
    """Timeout for requests in seconds."""

    max_retries: int = 2
    """Maximum number of retries on failure."""

    # Deprecated parameters kept for backward compatibility
    do_sample: Optional[bool] = Field(default=None, exclude=True)
    """.. deprecated:: Use ``temperature`` instead."""

    model_config = ConfigDict(
        populate_by_name=True,
    )

    @model_validator(mode="before")
    @classmethod
    def build_extra(cls, values: Dict) -> Any:
        """Validate environment and handle deprecated params."""
        values["api_key"] = get_from_dict_or_env(values, "api_key", "MARITACA_API_KEY")
        # Wrap in SecretStr if it's a plain string
        if isinstance(values.get("api_key"), str):
            values["api_key"] = SecretStr(values["api_key"])

        # Handle deprecated 'do_sample' parameter
        if values.get("do_sample") is not None:
            warnings.warn(
                "The 'do_sample' parameter is deprecated and has no effect. "
                "Use 'temperature' to control sampling behavior.",
                DeprecationWarning,
                stacklevel=2,
            )

        return values

    @property
    def _llm_type(self) -> str:
        return "maritalk"

    @property
    def lc_secrets(self) -> Dict[str, str]:
        return {"api_key": "MARITACA_API_KEY"}

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }

    @property
    def _default_params(self) -> Dict[str, Any]:
        """Default parameters for API calls."""
        params: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "n": self.n,
        }
        if self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens
        if self.stop is not None:
            params["stop"] = self.stop
        return params

    def _headers(self) -> Dict[str, str]:
        api_key = self.api_key.get_secret_value() if self.api_key else ""
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def _url(self) -> str:
        return f"{self.api_base}/chat/completions"

    # -- Core interface --

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        stream: Optional[bool] = None,
        **kwargs: Any,
    ) -> ChatResult:
        should_stream = stream if stream is not None else self.streaming
        if should_stream:
            stream_iter = self._stream(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
            return generate_from_stream(stream_iter)

        message_dicts, params = self._create_message_dicts(messages, stop)
        params = {**params, **kwargs}

        response = self._make_request(message_dicts, params)
        return self._create_chat_result(response)

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        stream: Optional[bool] = None,
        **kwargs: Any,
    ) -> ChatResult:
        should_stream = stream if stream is not None else self.streaming
        if should_stream:
            stream_iter = self._astream(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
            return await agenerate_from_stream(stream_iter)

        message_dicts, params = self._create_message_dicts(messages, stop)
        params = {**params, **kwargs}

        response = await self._amake_request(message_dicts, params)
        return self._create_chat_result(response)

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        message_dicts, params = self._create_message_dicts(messages, stop)
        params = {**params, **kwargs, "stream": True}

        response = requests.post(
            self._url(),
            json={"messages": message_dicts, **params},
            headers=self._headers(),
            stream=True,
            timeout=self.request_timeout,
        )

        if not response.ok:
            raise MaritalkHTTPError(response)

        for line in response.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            data = line[6:].decode("utf-8")
            if data == "[DONE]":
                break
            try:
                chunk_data = json.loads(data)
            except json.JSONDecodeError:
                continue

            choices = chunk_data.get("choices", [])
            if not choices:
                continue

            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content", "")

            # Handle tool call chunks in streaming
            tool_call_chunks = delta.get("tool_calls") or []
            tool_calls = [_parse_tool_calling(tc) for tc in tool_call_chunks]

            message_chunk = AIMessageChunk(content=content, tool_calls=tool_calls)

            generation_info: Optional[Dict[str, Any]] = None
            if finish_reason := choice.get("finish_reason"):
                generation_info = {
                    "finish_reason": finish_reason,
                    "model": self.model,
                }

            gen_chunk = ChatGenerationChunk(
                message=message_chunk, generation_info=generation_info
            )
            if run_manager:
                run_manager.on_llm_new_token(gen_chunk.text, chunk=gen_chunk)
            yield gen_chunk

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        try:
            import httpx
        except ImportError:
            raise ImportError(
                "Could not import httpx python package. "
                "Please install it with `pip install httpx`."
            )

        message_dicts, params = self._create_message_dicts(messages, stop)
        params = {**params, **kwargs, "stream": True}

        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                self._url(),
                json={"messages": message_dicts, **params},
                headers=self._headers(),
                timeout=self.request_timeout,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk_data.get("choices", [])
                    if not choices:
                        continue

                    choice = choices[0]
                    delta = choice.get("delta", {})
                    content = delta.get("content", "")

                    tool_call_chunks = delta.get("tool_calls") or []
                    tool_calls = [_parse_tool_calling(tc) for tc in tool_call_chunks]

                    message_chunk = AIMessageChunk(
                        content=content, tool_calls=tool_calls
                    )

                    generation_info: Optional[Dict[str, Any]] = None
                    if finish_reason := choice.get("finish_reason"):
                        generation_info = {
                            "finish_reason": finish_reason,
                            "model": self.model,
                        }

                    gen_chunk = ChatGenerationChunk(
                        message=message_chunk,
                        generation_info=generation_info,
                    )
                    if run_manager:
                        await run_manager.on_llm_new_token(
                            token=gen_chunk.text, chunk=gen_chunk
                        )
                    yield gen_chunk

    # -- Tool calling --

    def bind_tools(
        self,
        tools: Sequence[Union[Dict[str, Any], Type[BaseModel], Callable, BaseTool]],
        *,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, BaseMessage]:
        """Bind tool-like objects to this chat model.

        Args:
            tools: A list of tool definitions to bind. Can be a dictionary,
                Pydantic model, callable, or BaseTool.
            tool_choice: Control which tool is called:
                - ``"auto"``: Model decides (default)
                - ``"required"``: Model must call a tool
                - ``{"type": "function", "function": {"name": "..."}}``:
                  Force a specific tool
            **kwargs: Additional arguments passed to bind.

        Returns:
            A Runnable that passes the tools to the model.
        """
        formatted_tools = [convert_to_openai_tool(tool) for tool in tools]
        return super().bind(tools=formatted_tools, tool_choice=tool_choice, **kwargs)

    def with_structured_output(
        self,
        schema: Optional[Union[Dict[str, Any], Type[BaseModel]]] = None,
        *,
        method: str = "function_calling",
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        """Create a runnable that returns structured output.

        Args:
            schema: The output schema as a Pydantic BaseModel or JSON Schema.
            method: ``"function_calling"`` (default) or ``"json_mode"``.
            include_raw: If True, returns dict with ``raw``, ``parsed``,
                and ``parsing_error`` keys.
            **kwargs: Additional arguments passed to the model.

        Returns:
            A Runnable that outputs structured data matching the schema.

        Example:
            .. code-block:: python

                from pydantic import BaseModel, Field

                class Person(BaseModel):
                    name: str = Field(description="Person's name")
                    age: int = Field(description="Person's age")

                structured = chat.with_structured_output(Person)
                result = structured.invoke("João tem 25 anos")
        """
        if schema is None:
            raise ValueError("schema must be specified.")

        is_pydantic = isinstance(schema, type) and issubclass(schema, BaseModel)

        if method == "function_calling":
            formatted_tool = convert_to_openai_tool(schema)
            tool_name = formatted_tool["function"]["name"]
            llm = self.bind_tools(
                [schema],
                tool_choice={
                    "type": "function",
                    "function": {"name": tool_name},
                },
                **kwargs,
            )
            if is_pydantic:
                output_parser: Runnable = PydanticToolsParser(
                    tools=[schema],  # type: ignore[list-item]
                    first_tool_only=True,
                )
            else:
                output_parser = JsonOutputKeyToolsParser(
                    key_name=tool_name, first_tool_only=True
                )
        elif method == "json_mode":
            llm = self.bind(response_format={"type": "json_object"}, **kwargs)
            if is_pydantic:
                output_parser = PydanticOutputParser(
                    pydantic_object=schema  # type: ignore[arg-type]
                )
            else:
                output_parser = JsonOutputParser()
        else:
            raise ValueError(
                f"Unrecognized method: '{method}'. "
                "Expected 'function_calling' or 'json_mode'."
            )

        if include_raw:
            parser_assign = RunnablePassthrough.assign(
                parsed=lambda x: x["raw"] | output_parser,
                parsing_error=lambda _: None,
            )
            parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
            parser_with_fallback = parser_assign.with_fallbacks(
                [parser_none], exception_key="parsing_error"
            )
            return RunnableMap(raw=llm) | parser_with_fallback

        return llm | output_parser

    # -- HTTP layer --

    def _make_request(
        self,
        messages: List[Dict[str, Any]],
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Make a sync HTTP request with retry logic."""
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    self._url(),
                    json={"messages": messages, **params},
                    headers=self._headers(),
                    timeout=self.request_timeout,
                )
                response.raise_for_status()
                return response.json()  # type: ignore[no-any-return]
            except requests.exceptions.HTTPError as e:
                resp = e.response
                if (
                    resp is not None
                    and resp.status_code == _HTTP_TOO_MANY_REQUESTS
                    and attempt < self.max_retries
                ):
                    retry_after = int(resp.headers.get("Retry-After", 5))
                    time.sleep(retry_after)
                    continue
                if resp is not None:
                    raise MaritalkHTTPError(resp) from e
                raise
            except requests.exceptions.Timeout:
                if attempt < self.max_retries:
                    time.sleep(2**attempt)
                    continue
                raise

        raise RuntimeError(f"Failed after {self.max_retries + 1} attempts")

    async def _amake_request(
        self,
        messages: List[Dict[str, Any]],
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Make an async HTTP request with retry logic."""
        try:
            import httpx
        except ImportError:
            raise ImportError(
                "Could not import httpx python package. "
                "Please install it with `pip install httpx`."
            )

        async with httpx.AsyncClient() as client:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.post(
                        self._url(),
                        json={"messages": messages, **params},
                        headers=self._headers(),
                        timeout=self.request_timeout,
                    )
                    response.raise_for_status()
                    return response.json()  # type: ignore[no-any-return]
                except httpx.HTTPStatusError as e:
                    if (
                        e.response.status_code == _HTTP_TOO_MANY_REQUESTS
                        and attempt < self.max_retries
                    ):
                        retry_after = int(e.response.headers.get("Retry-After", 5))
                        await asyncio.sleep(retry_after)
                        continue
                    raise
                except httpx.TimeoutException:
                    if attempt < self.max_retries:
                        await asyncio.sleep(2**attempt)
                        continue
                    raise

        raise RuntimeError(f"Failed after {self.max_retries + 1} attempts")

    # -- Helpers --

    def _create_message_dicts(
        self, messages: List[BaseMessage], stop: Optional[List[str]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Convert LangChain messages to API format and merge params."""
        params = self._default_params.copy()
        if stop is not None:
            params["stop"] = stop
        message_dicts = [_convert_message_to_dict(m) for m in messages]
        return message_dicts, params

    def _create_chat_result(self, response: Dict[str, Any]) -> ChatResult:
        """Create a ChatResult from an API response."""
        generations = []
        token_usage = response.get("usage", {})

        for choice in response.get("choices", []):
            message = _convert_dict_to_message(choice.get("message", {}))

            if token_usage and isinstance(message, AIMessage):
                message.usage_metadata = _create_usage_metadata(token_usage)

            gen = ChatGeneration(
                message=message,
                generation_info={"finish_reason": choice.get("finish_reason")},
            )
            generations.append(gen)

        llm_output = {
            "token_usage": token_usage,
            "model": response.get("model", self.model),
        }

        return ChatResult(generations=generations, llm_output=llm_output)
