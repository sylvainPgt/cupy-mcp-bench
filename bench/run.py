"""Compare code generated with and without the MCP server.

    python -m bench.run --check-references   # validate the checkers, no API call
    python -m bench.run --trials 5           # real run (needs GEMINI_API_KEY)
    python -m bench.run --provider openai --model MODEL   # needs OPENAI_API_KEY

Warning: this executes model-written code. Run it in a disposable machine (Colab).
"""
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
import tempfile
from collections import defaultdict
from pathlib import Path

from mcp import Client, StdioServerParameters

from bench.tasks import TASKS

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = (
    "You write CuPy code that runs on an NVIDIA GPU. Answer with a single Python "
    "code block defining the requested function `solve`, with its imports."
)
MAX_TURNS = 8
# provider: (API key variable, base URL, default model)
PROVIDERS = {
    "gemini": ("GEMINI_API_KEY",
               "https://generativelanguage.googleapis.com/v1beta/openai/",
               "gemini-3.5-flash-lite"),
    "openai": ("OPENAI_API_KEY", None, None),
}


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    return blocks[-1] if blocks else text


def run_candidate(task_name: str, code: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_KEY", "_TOKEN"))}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "bench.check", task_name, str(path)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "reason": "timeout"}
    lines = [l for l in proc.stdout.splitlines() if l.startswith("VERDICT ")]
    if not lines:
        return {"ok": False, "reason": "no verdict: " + proc.stderr[-300:]}
    return json.loads(lines[-1][8:])


def ask(llm, **request):
    """One API call. Waits out rate limits and says so, instead of staying silent."""
    from openai import APIConnectionError, InternalServerError, RateLimitError

    for attempt in range(8):
        try:
            return llm.chat.completions.create(**request)
        except (RateLimitError, InternalServerError, APIConnectionError) as error:
            if attempt == 7:
                raise
            wait = min(15 * (attempt + 1), 60)
            print(f"  waiting {wait}s: {type(error).__name__}: {str(error)[:300]}", flush=True)
            time.sleep(wait)


async def generate(llm, model: str, prompt: str, mcp_client=None) -> tuple[str, dict]:
    """One attempt. With an MCP client, the model may call the server's tools."""
    tools = []
    if mcp_client:
        tools = [
            {"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.input_schema}}
            for t in (await mcp_client.list_tools()).tools
        ]
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    stats = {"tool_calls": 0, "input_tokens": 0, "output_tokens": 0}
    for _ in range(MAX_TURNS):
        extra = {"tools": tools} if tools else {}
        reply = ask(llm, model=model, messages=messages, **extra)
        stats["input_tokens"] += reply.usage.prompt_tokens
        stats["output_tokens"] += reply.usage.completion_tokens
        message = reply.choices[0].message
        if not message.tool_calls:
            return extract_code(message.content or ""), stats
        # Send the message back whole: Gemini puts a "thought signature" in an
        # extra field of each tool call and rejects the next request without it.
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            stats["tool_calls"] += 1
            print(f"  tool: {call.function.name} {call.function.arguments}", flush=True)
            answer = await mcp_client.call_tool(
                call.function.name, json.loads(call.function.arguments or "{}")
            )
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": "".join(c.text for c in answer.content if c.type == "text"),
            })
    return "", stats


def make_llm(provider: str):
    from openai import OpenAI

    key_name, base_url, _ = PROVIDERS[provider]
    # Retries are handled in ask(), so that waiting is visible.
    return OpenAI(api_key=os.environ[key_name], base_url=base_url, max_retries=0, timeout=120)


def load_rows(path: Path, model: str) -> list[dict]:
    """Attempts already done with this model, so an interrupted run can resume."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["model"] == model]


def summarize(rows: list[dict]) -> str:
    cells = defaultdict(list)
    for r in rows:
        cells[r["task"], r["arm"]].append(r["ok"])
    lines = ["| Task | without MCP | with MCP |", "|---|---|---|"]
    for name in dict.fromkeys(r["task"] for r in rows):
        score = lambda arm: f"{sum(cells[name, arm])}/{len(cells[name, arm])}"
        lines.append(f"| {name} | {score('baseline')} | {score('mcp')} |")
    calls = [r.get("tool_calls", 0) for r in rows if r["arm"] == "mcp"]
    if calls:
        lines.append(f"\nMean tool calls per MCP attempt: {sum(calls) / len(calls):.1f}")
    return "\n".join(lines)


async def benchmark(trials: int, provider: str, model: str) -> None:
    llm = make_llm(provider)
    server = StdioServerParameters(command=sys.executable, args=[str(ROOT / "server.py")])
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    rows = load_rows(out / "runs.jsonl", model)
    done = {(r["task"], r["arm"], r["trial"]) for r in rows}
    async with Client(server) as mcp_client:
        with open(out / "runs.jsonl", "a", encoding="utf-8") as log:
            for task in TASKS:
                for trial in range(trials):
                    for arm, client in (("baseline", None), ("mcp", mcp_client)):
                        if (task.name, arm, trial) in done:
                            continue
                        code, stats = await generate(llm, model, task.prompt, client)
                        row = {"task": task.name, "arm": arm, "trial": trial,
                               "model": model, **run_candidate(task.name, code),
                               **stats, "code": code}
                        rows.append(row)
                        log.write(json.dumps(row) + "\n")
                        log.flush()
                        print(task.name, arm, trial, "OK" if row["ok"] else row["reason"])
    table = summarize(rows)
    (out / "summary.md").write_text(f"Model: {model}\n\n{table}\n")
    print("\n" + table)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--provider", choices=PROVIDERS, default="gemini")
    parser.add_argument("--model", help="default: the provider's default model")
    parser.add_argument("--check-references", action="store_true")
    args = parser.parse_args()
    if args.check_references:
        failed = 0
        for task in TASKS:
            verdict = run_candidate(task.name, task.reference)
            failed += not verdict["ok"]
            print(task.name, "OK" if verdict["ok"] else verdict["reason"])
        sys.exit(1 if failed else 0)
    model = args.model or PROVIDERS[args.provider][2]
    if not model:
        parser.error("--model is required with this provider")
    asyncio.run(benchmark(args.trials, args.provider, model))


if __name__ == "__main__":
    main()
