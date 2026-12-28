# cupy-mcp-bench

Does giving an LLM the right documentation tool make its GPU math code work more often?

- `server.py`: an MCP server with two tools, `search_api` and `get_doc`, built from the
  source of the **installed** CuPy version (no GPU needed).
- `bench/`: five tasks (FFT, triangular, batched and sparse solves, convolution). Each is
  attempted with and without the server, then executed and checked for values,
  GPU residency and dtype.

## Run

On a machine with an NVIDIA GPU (a free Colab runtime works, see `colab.ipynb`):

    pip install -r requirements.txt "cupy-cuda13x>=14"
    python -m bench.run --check-references   # the checkers accept correct solutions
    GEMINI_API_KEY=... python -m bench.run --trials 5

Gemini is the default (`gemini-3.5-flash-lite`, through its OpenAI-compatible API). For
OpenAI models: `--provider openai --model MODEL` with `OPENAI_API_KEY`.
An interrupted run resumes from `results/runs.jsonl`.

Results go to `results/summary.md` and `results/runs.jsonl`.

The benchmark **executes model-written code**: use a disposable machine and a dedicated
API key with a spending limit.

Without a GPU: `python -m pytest`.

## Results

Not measured yet.

## Limits

Five small tasks and a few trials cannot support a general claim. A strong model may
pass everything in both arms, in which case the tasks are too easy to tell them apart.

Built with AI assistance.
