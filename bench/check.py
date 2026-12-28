"""Run one candidate solution in its own process: python -m bench.check TASK FILE."""
import json
import runpy
import sys

import numpy as np

from bench.tasks import TASKS


def check(task_name: str, path: str) -> dict:
    import cupy  # imported here so the rest of the project works without a GPU

    task = next(t for t in TASKS if t.name == task_name)
    host = task.inputs()
    solve = runpy.run_path(path)["solve"]
    out = solve(*(cupy.asarray(a) for a in host))
    if not isinstance(out, cupy.ndarray):
        return {"ok": False, "reason": f"result is {type(out).__name__}, not a GPU array"}
    expected = task.expected(*host)
    if out.shape != expected.shape:
        return {"ok": False, "reason": f"shape {out.shape}, expected {expected.shape}"}
    if str(out.dtype) != task.dtype:
        return {"ok": False, "reason": f"dtype {out.dtype}, expected {task.dtype}"}
    if not np.allclose(cupy.asnumpy(out), expected, rtol=task.rtol, atol=task.rtol):
        return {"ok": False, "reason": "wrong values"}
    return {"ok": True, "reason": ""}


if __name__ == "__main__":
    try:
        verdict = check(sys.argv[1], sys.argv[2])
    except Exception as exc:  # any crash of the candidate is a failed attempt
        verdict = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"[:300]}
    print("VERDICT " + json.dumps(verdict))
