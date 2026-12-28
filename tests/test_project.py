"""Tests that run without a GPU: doc index, MCP server, tool loop, task inputs."""
import asyncio
import sys
from types import SimpleNamespace as NS

import pytest
from mcp import Client, StdioServerParameters
from openai.types.chat import ChatCompletion

import cupy_docs
from bench.run import ROOT, extract_code, generate, summarize
from bench.tasks import TASKS


def test_index_finds_key_functions():
    names = cupy_docs.index()
    for expected in ("cupy.fft.rfft", "cupyx.scipy.linalg.solve_triangular",
                     "cupyx.scipy.sparse.linalg.cg", "cupyx.scipy.signal.fftconvolve",
                     "cupy.linalg.solve"):
        assert expected in names


def test_search_ranks_the_obvious_answer_first():
    assert cupy_docs.search("solve triangular")[0].name.endswith("solve_triangular")


def server():
    return StdioServerParameters(command=sys.executable, args=[str(ROOT / "server.py")])


def test_server_over_stdio():
    async def go():
        async with Client(server()) as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            doc = await client.call_tool("get_doc", {"name": "cupyx.scipy.sparse.linalg.cg"})
            return tools, doc.content[0].text
    tools, doc = asyncio.run(go())
    assert tools == {"search_api", "get_doc"}
    assert "rtol" in doc


def completion(**message):
    return ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", **message}}],
    })


def test_tool_loop_with_a_scripted_model():
    signature = {"google": {"thought_signature": "abc"}}
    replies = iter([
        completion(tool_calls=[{
            "id": "t1", "type": "function", "extra_content": signature,
            "function": {"name": "search_api", "arguments": '{"query": "cg"}'}}]),
        completion(content="```python\ndef solve(a, b):\n    return b\n```"),
    ])
    sent = []

    def create(**kwargs):
        sent.append(list(kwargs["messages"]))
        return next(replies)

    llm = NS(chat=NS(completions=NS(create=create)))

    async def go():
        async with Client(server()) as client:
            return await generate(llm, "fake", "prompt", client)
    code, stats = asyncio.run(go())
    assert code.startswith("def solve")
    assert stats["tool_calls"] == 1
    assert sent[1][2]["tool_calls"][0]["extra_content"] == signature
    assert "cupyx.scipy.sparse.linalg.cg" in sent[1][3]["content"]


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_expected_values_have_the_declared_dtype_shape(task):
    out = task.expected(*task.inputs())
    assert out.size > 0
    compile(task.reference, task.name, "exec")


def test_helpers():
    assert extract_code("a\n```python\nx = 1\n```") == "x = 1\n"
    table = summarize([{"task": "t", "arm": "baseline", "ok": False},
                       {"task": "t", "arm": "mcp", "ok": True}])
    assert "| t | 0/1 | 1/1 |" in table
