"""Shared Gemini/OpenAI compatibility helpers for the AI Agent repository."""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import dotenv
from agents import (
    OpenAIChatCompletionsModel,
    RunConfig,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from agents.models.chatcmpl_converter import Converter
from agents.models.chatcmpl_stream_handler import ChatCmplStreamHandler
from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import ChatCompletionChunk, ChatCompletionMessage
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
)

_REPO_ROOT = Path(__file__).resolve().parent
_PLACEHOLDER_ENV_KEYS = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_DEFAULT_MODEL",
    "EXA_API_KEY",
)
_GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
_DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

_PATCH_APPLIED = False
_MAX_CACHED_SIGNATURES = 4096
_THOUGHT_SIGNATURE_CACHE: dict[str, Any] = {}

_SENSITIVE_QUERY_KEYS = (
    "key",
    "api_key",
    "apikey",
    "exaapikey",
    "token",
    "access_token",
    "secret",
    "password",
)
_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"AQ\.[0-9A-Za-z._\-]{16,}"),
    re.compile(r"sk-(?:proj-|svcacct-)?[0-9A-Za-z_\-]{16,}"),
    re.compile(r"(?i)(Bearer\s+)[0-9A-Za-z._\-]+"),
)


def load_project_env() -> None:
    """Load `.env` from the repository root and CWD without overriding existing env vars.

    Empty-string placeholders for API keys/URLs/models are popped so clients like
    `AsyncOpenAI()` do not fail with `UnsupportedProtocol`.
    """
    repo_env = _REPO_ROOT / ".env"
    if repo_env.is_file():
        dotenv.load_dotenv(dotenv_path=repo_env, override=False)

    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        try:
            is_same = cwd_env.resolve() == repo_env.resolve()
        except OSError:
            is_same = False
        if not is_same:
            dotenv.load_dotenv(dotenv_path=cwd_env, override=False)

    for key in _PLACEHOLDER_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None and val.strip() == "":
            os.environ.pop(key, None)


def _normalize_gemini_base_url(base_url: str, api_key: str) -> str:
    cleaned = base_url.strip()
    if not cleaned and api_key.startswith(("AIza", "AQ.")):
        return _GEMINI_OPENAI_BASE_URL

    if cleaned and "generativelanguage.googleapis.com" in cleaned:
        stripped = cleaned.rstrip("/")
        if stripped.endswith("/openai"):
            return f"{stripped}/"
        if "/openai/" not in f"{stripped}/":
            return f"{stripped}/openai/"
        return f"{stripped}/"

    return cleaned


def _cache_signature(call_id: str | None, extra_content: Any) -> None:
    if not call_id or extra_content is None:
        return
    if call_id in _THOUGHT_SIGNATURE_CACHE:
        _THOUGHT_SIGNATURE_CACHE.pop(call_id, None)
    elif len(_THOUGHT_SIGNATURE_CACHE) >= _MAX_CACHED_SIGNATURES:
        oldest_key = next(iter(_THOUGHT_SIGNATURE_CACHE))
        _THOUGHT_SIGNATURE_CACHE.pop(oldest_key, None)
    _THOUGHT_SIGNATURE_CACHE[call_id] = extra_content


def _get_extra_content(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get("extra_content")
    extra = getattr(obj, "extra_content", None)
    if extra is not None:
        return extra
    model_extra = getattr(obj, "model_extra", None)
    if isinstance(model_extra, dict):
        return model_extra.get("extra_content")
    return None


def _attach_extra_content(item: Any, extra_content: Any) -> None:
    if item is None or extra_content is None:
        return
    if isinstance(item, dict):
        item["extra_content"] = extra_content
        return
    pydantic_extra = getattr(item, "__pydantic_extra__", None)
    if pydantic_extra is None:
        object.__setattr__(item, "__pydantic_extra__", {"extra_content": extra_content})
    else:
        pydantic_extra["extra_content"] = extra_content
    fields_set = getattr(item, "__pydantic_fields_set__", None)
    if isinstance(fields_set, set):
        fields_set.add("extra_content")


def _is_complete_json_object(payload: str) -> bool:
    stripped = payload.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    try:
        json.loads(stripped)
        return True
    except (ValueError, TypeError):
        return False


def _set_tool_call_index(tc_delta: Any, new_index: int) -> Any:
    try:
        tc_delta.index = new_index
        return tc_delta
    except Exception:
        if hasattr(tc_delta, "model_copy"):
            return tc_delta.model_copy(update={"index": new_index})
        return tc_delta


def enable_gemini_thought_signatures() -> None:
    """Patch `openai-agents` for Gemini parallel tool-call index collisions and thought signatures."""
    global _PATCH_APPLIED
    if _PATCH_APPLIED:
        return

    orig_handle_stream = ChatCmplStreamHandler.handle_stream.__func__
    orig_message_to_output_items = Converter.message_to_output_items.__func__
    orig_items_to_messages = Converter.items_to_messages.__func__

    async def patched_handle_stream(
        cls: type[ChatCmplStreamHandler],
        response: Response,
        stream: AsyncStream[ChatCompletionChunk],
    ) -> AsyncIterator[Any]:
        id_to_synthetic: dict[str, int] = {}
        raw_to_synthetic: dict[int, int] = {}
        args_by_synthetic: dict[int, str] = {}
        name_by_synthetic: dict[int, str] = {}
        call_id_by_synthetic: dict[int, str] = {}
        extra_by_synthetic: dict[int, Any] = {}
        extra_by_call_id: dict[str, Any] = {}
        next_synthetic = 0

        async def _normalized_stream() -> AsyncIterator[ChatCompletionChunk]:
            nonlocal next_synthetic
            async for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if choices and getattr(choices[0], "delta", None):
                    delta = choices[0].delta
                    tool_calls = getattr(delta, "tool_calls", None)
                    if tool_calls:
                        updated_tool_calls = []
                        replaced = False
                        for tc_delta in tool_calls:
                            raw_idx = getattr(tc_delta, "index", None)
                            if raw_idx is None:
                                raw_idx = 0

                            tc_id = getattr(tc_delta, "id", None) or ""
                            tc_func = getattr(tc_delta, "function", None)
                            tc_name = getattr(tc_func, "name", None) if tc_func else None
                            tc_args = getattr(tc_func, "arguments", None) if tc_func else None

                            if tc_id:
                                if tc_id in id_to_synthetic:
                                    synth_idx = id_to_synthetic[tc_id]
                                else:
                                    synth_idx = next_synthetic
                                    next_synthetic += 1
                                    id_to_synthetic[tc_id] = synth_idx
                                    raw_to_synthetic[raw_idx] = synth_idx
                            else:
                                if raw_idx not in raw_to_synthetic:
                                    synth_idx = next_synthetic
                                    next_synthetic += 1
                                    raw_to_synthetic[raw_idx] = synth_idx
                                else:
                                    cur_synth = raw_to_synthetic[raw_idx]
                                    cur_args = args_by_synthetic.get(cur_synth, "")
                                    if (
                                        tc_name
                                        and name_by_synthetic.get(cur_synth)
                                        and cur_args
                                        and _is_complete_json_object(cur_args)
                                    ):
                                        synth_idx = next_synthetic
                                        next_synthetic += 1
                                        raw_to_synthetic[raw_idx] = synth_idx
                                    else:
                                        synth_idx = cur_synth

                            if tc_id:
                                call_id_by_synthetic[synth_idx] = tc_id
                            if tc_name:
                                name_by_synthetic[synth_idx] = tc_name
                            if tc_args:
                                args_by_synthetic[synth_idx] = (
                                    args_by_synthetic.get(synth_idx, "") + tc_args
                                )

                            extra_content = _get_extra_content(tc_delta)
                            if extra_content is not None:
                                extra_by_synthetic[synth_idx] = extra_content

                            resolved_call_id = call_id_by_synthetic.get(synth_idx)
                            resolved_extra = extra_by_synthetic.get(synth_idx)
                            if resolved_call_id and resolved_extra is not None:
                                extra_by_call_id[resolved_call_id] = resolved_extra
                                _cache_signature(resolved_call_id, resolved_extra)

                            updated_tc = _set_tool_call_index(tc_delta, synth_idx)
                            if updated_tc is not tc_delta:
                                replaced = True
                            updated_tool_calls.append(updated_tc)

                        if replaced:
                            try:
                                delta.tool_calls = updated_tool_calls
                            except Exception:
                                pass

                yield chunk

        async for event in orig_handle_stream(cls, response, _normalized_stream()):
            if isinstance(event, (ResponseOutputItemAddedEvent, ResponseOutputItemDoneEvent)):
                item = event.item
                if isinstance(item, ResponseFunctionToolCall):
                    extra = extra_by_call_id.get(item.call_id) or _THOUGHT_SIGNATURE_CACHE.get(
                        item.call_id
                    )
                    if extra is not None:
                        _attach_extra_content(item, extra)
            elif isinstance(event, ResponseCompletedEvent):
                for out_item in getattr(event.response, "output", None) or []:
                    if isinstance(out_item, ResponseFunctionToolCall):
                        extra = extra_by_call_id.get(
                            out_item.call_id
                        ) or _THOUGHT_SIGNATURE_CACHE.get(out_item.call_id)
                        if extra is not None:
                            _attach_extra_content(out_item, extra)

            yield event

    def patched_message_to_output_items(
        cls: type[Converter], message: ChatCompletionMessage
    ) -> list[Any]:
        items = orig_message_to_output_items(cls, message)
        extra_by_call_id: dict[str, Any] = {}
        for tool_call in getattr(message, "tool_calls", None) or []:
            tc_id = getattr(tool_call, "id", None)
            extra = _get_extra_content(tool_call)
            if tc_id and extra is not None:
                extra_by_call_id[tc_id] = extra
                _cache_signature(tc_id, extra)

        if extra_by_call_id:
            for item in items:
                if isinstance(item, ResponseFunctionToolCall):
                    extra = extra_by_call_id.get(item.call_id)
                    if extra is not None:
                        _attach_extra_content(item, extra)

        return items

    def patched_items_to_messages(
        cls: type[Converter], items: str | Iterable[Any]
    ) -> list[Any]:
        extra_by_call_id: dict[str, Any] = {}
        if not isinstance(items, str):
            items_list = list(items)
            for item in items_list:
                if isinstance(item, dict) and item.get("type") == "function_call":
                    call_id = item.get("call_id")
                    extra = item.get("extra_content")
                    if call_id and extra is not None:
                        extra_by_call_id[call_id] = extra
                        _cache_signature(call_id, extra)
            items = items_list

        messages = orig_items_to_messages(cls, items)
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                tc_id = tc.get("id")
                if not tc_id or "extra_content" in tc:
                    continue
                extra = extra_by_call_id.get(tc_id) or _THOUGHT_SIGNATURE_CACHE.get(tc_id)
                if extra is not None:
                    tc["extra_content"] = extra

        return messages

    ChatCmplStreamHandler.handle_stream = classmethod(patched_handle_stream)
    Converter.message_to_output_items = classmethod(patched_message_to_output_items)
    Converter.items_to_messages = classmethod(patched_items_to_messages)
    _PATCH_APPLIED = True


def build_run_config() -> RunConfig:
    """Build a `RunConfig` configured for Gemini/OpenAI-compatible or standard OpenAI endpoints."""
    load_project_env()
    enable_gemini_thought_signatures()

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    raw_base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    base_url = _normalize_gemini_base_url(raw_base_url, api_key)
    model_name = os.environ.get("OPENAI_DEFAULT_MODEL", "").strip()

    if base_url and api_key:
        set_tracing_disabled(True)
        if not model_name:
            model_name = _DEFAULT_GEMINI_MODEL
            os.environ["OPENAI_DEFAULT_MODEL"] = model_name

        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        set_default_openai_client(client, use_for_tracing=False)
        set_default_openai_api("chat_completions")

        return RunConfig(
            model=OpenAIChatCompletionsModel(
                model=model_name,
                openai_client=client,
            ),
            tracing_disabled=True,
        )

    return RunConfig(model=model_name) if model_name else RunConfig()


def _redact_secrets(text: str) -> str:
    if not text:
        return text

    sanitized = text
    for env_key in (
        "OPENAI_API_KEY",
        "EXA_API_KEY",
        "CHAINLIT_AUTH_SECRET",
        "CHAINLIT_PASSWORD",
    ):
        secret = os.environ.get(env_key, "").strip()
        if secret:
            sanitized = sanitized.replace(secret, "***")

    for pattern in _SECRET_PATTERNS:
        if "Bearer" in pattern.pattern:
            sanitized = pattern.sub(r"\1***", sanitized)
        else:
            sanitized = pattern.sub("***", sanitized)
    return sanitized


def _sanitize_url(raw_url: Any) -> str | None:
    if raw_url is None:
        return None
    url_str = str(raw_url).strip()
    if not url_str:
        return None
    try:
        parts = urlsplit(url_str)
        if not parts.query:
            return _redact_secrets(url_str)
        filtered_pairs = []
        for k, v in parse_qsl(parts.query, keep_blank_values=True):
            lower_k = k.lower()
            if lower_k in _SENSITIVE_QUERY_KEYS or any(
                marker in lower_k for marker in ("key", "token", "secret", "password")
            ):
                filtered_pairs.append((k, "***"))
            else:
                filtered_pairs.append((k, _redact_secrets(v)))
        return urlunsplit(
            (parts.scheme, parts.netloc, parts.path, urlencode(filtered_pairs), parts.fragment)
        )
    except Exception:
        return _redact_secrets(url_str)


def format_agent_error(exc: BaseException, model: str | None = None) -> str:
    """Format an agent/API exception with HTTP status, URL, model name, and response text without leaking secrets."""
    visited: set[int] = set()
    chain: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__

    status_code: int | None = None
    request_url: str | None = None
    response_text: str | None = None

    for err in chain:
        resp = getattr(err, "response", None)
        req = getattr(err, "request", None) or getattr(resp, "request", None)
        if status_code is None:
            status_code = getattr(err, "status_code", None) or getattr(resp, "status_code", None)
        if request_url is None and req is not None:
            request_url = _sanitize_url(getattr(req, "url", None))
        if response_text is None:
            if resp is not None:
                try:
                    raw_text = getattr(resp, "text", None)
                except Exception:
                    raw_text = None
                if raw_text:
                    response_text = raw_text
            if response_text is None:
                body = getattr(err, "body", None)
                if body is not None:
                    try:
                        response_text = (
                            json.dumps(body, ensure_ascii=False)
                            if isinstance(body, (dict, list))
                            else str(body)
                        )
                    except Exception:
                        response_text = str(body)

    if response_text is None:
        response_text = str(chain[-1]) or repr(exc)

    model_name = (model or os.environ.get("OPENAI_DEFAULT_MODEL", "")).strip() or "default"
    clean_text = _redact_secrets(response_text.strip())
    if len(clean_text) > 800:
        clean_text = clean_text[:800] + "..."

    meta_parts = []
    if status_code is not None:
        meta_parts.append(f"HTTP {status_code}")
    meta_parts.append(f"model: {model_name}")
    if request_url:
        meta_parts.append(f"url: {request_url}")

    return f"Agent error ({' | '.join(meta_parts)}): {clean_text}"
