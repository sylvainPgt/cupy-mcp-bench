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

`gemini-3.5-flash-lite`, 5 trials per task and per arm, Colab T4, December 2026:

| Task | without MCP | with MCP |
|---|---|---|
| rfft_power | 5/5 | 5/5 |
| triangular_solve | 2/5 | 5/5 |
| batched_solve | 5/5 | 5/5 |
| sparse_cg | 0/5 | 5/5 |
| fft_convolution | 5/5 | 5/5 |
| **Total** | **17/25** | **25/25** |

All 8 failures were calls to an API that does not exist in the installed version, not
numerical mistakes:

- `sparse_cg` (5): passes `tol=` to `cg`, which takes `rtol` in the installed CuPy.
  Two of the five passed both.
- `triangular_solve` (3): goes down to cuBLAS through a `get_handle` that does not exist,
  imports a `cupy.scipy` module that does not exist, or imports a private function that
  does not exist.

The price: 1.9 tool calls per attempt, and about 1,640 input tokens instead of 84.

Raw attempts, including the generated code, are in `results/published/`. `runs.jsonl`
also holds an unfinished single pass on `gemini-3.8-flash`, stopped by the free quota
and not counted above (without MCP 4/5, with MCP 4/4; the failure is the same `tol=`).

## Limits

- The difference comes from 2 tasks out of 5. The other 3 were too easy for this model
  to tell the arms apart.
- Five trials of the same prompt are not five independent problems.
- One small model, and tasks written by the author of the server.
- This shows that looking up the installed API helps on these tasks, not that it would
  help on code at large.

Built with AI assistance.
