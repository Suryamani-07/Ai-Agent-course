import os
import sys
import uuid
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from gemini_compat import build_run_config, format_agent_error, load_project_env

load_project_env()

import chainlit as cl
from agents import Runner, SQLiteSession
from nutrition_agent import nutrition_agent
from openai.types.responses import ResponseTextDeltaEvent


@cl.on_chat_start
async def on_chat_start():
    session_id = cl.user_session.get("id") or uuid.uuid4().hex
    session = SQLiteSession(f"conversation_{session_id}")
    cl.user_session.set("agent_session", session)


@cl.on_message
async def on_message(message: cl.Message):
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        await cl.Message(
            content="OPENAI_API_KEY is not configured. Please set it in your `.env` file or environment variables."
        ).send()
        return

    session = cl.user_session.get("agent_session")

    msg = cl.Message(content="")
    try:
        result = Runner.run_streamed(
            nutrition_agent,
            message.content,
            session=session,
            run_config=build_run_config(),
        )

        async for event in result.stream_events():
            # Stream final message text to screen
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                await msg.stream_token(token=event.data.delta)

            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                async with cl.Step(name=f"{event.data.item.name}", type="tool") as step:
                    step.input = event.data.item.arguments

        if msg.content:
            await msg.update()
    except Exception as exc:
        err_msg = format_agent_error(exc)
        print(err_msg)
        await cl.Message(content=err_msg).send()


if all(
    os.environ.get(var, "").strip()
    for var in ("CHAINLIT_AUTH_SECRET", "CHAINLIT_USERNAME", "CHAINLIT_PASSWORD")
):

    @cl.password_auth_callback
    def auth_callback(username: str, password: str):
        if (username, password) == (
            os.environ.get("CHAINLIT_USERNAME"),
            os.environ.get("CHAINLIT_PASSWORD"),
        ):
            return cl.User(
                identifier="Student",
                metadata={"role": "student", "provider": "credentials"},
            )
        return None
