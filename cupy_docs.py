"""Index the CuPy math API by reading its source files (no GPU, no import needed)."""
import ast
import importlib.util
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MODULES = [
    "cupy.fft", "cupy.linalg",
    "cupyx.scipy.fft", "cupyx.scipy.fftpack", "cupyx.scipy.linalg",
    "cupyx.scipy.signal", "cupyx.scipy.sparse.linalg",
]


@dataclass(frozen=True)
class Entry:
    name: str        # public dotted name, e.g. cupyx.scipy.fft.rfft
    signature: str
    doc: str


def _package_dir(dotted: str) -> Path:
    root, *rest = dotted.split(".")
    spec = importlib.util.find_spec(root)  # locates the package without importing it
    if spec is None:
        raise RuntimeError(f"{root} is not installed (pip install cupy-cuda13x)")
    return Path(spec.submodule_search_locations[0]).joinpath(*rest)


def _public_functions(module: str):
    """Yield the functions that the module's __init__.py re-exports."""
    package = _package_dir(module)
    init = ast.parse((package / "__init__.py").read_text(encoding="utf-8"))
    for node in ast.walk(init):
        if not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        if node.module.split(".")[0] not in ("cupy", "cupyx"):
            continue  # standard library or third-party import
        source = _package_dir(node.module).with_suffix(".py")
        if not source.is_file():
            continue  # compiled module or sub-package
        wanted = {a.name: a.asname or a.name for a in node.names}
        for item in ast.parse(source.read_text(encoding="utf-8")).body:
            if isinstance(item, ast.FunctionDef) and item.name in wanted:
                public = wanted[item.name]
                if not public.startswith("_"):
                    yield Entry(
                        f"{module}.{public}",
                        f"{public}({ast.unparse(item.args)})",
                        ast.get_docstring(item) or "",
                    )


@lru_cache(maxsize=1)
def index() -> dict[str, Entry]:
    return {e.name: e for m in MODULES for e in _public_functions(m)}


def search(query: str, limit: int = 8) -> list[Entry]:
    """Rank by how many query words match, weighting the function name most.

    Words are cut to 6 letters, so "convolution" matches "fftconvolve".
    """
    words = [w[:6] for w in re.split(r"[^a-z0-9]+", query.lower()) if len(w) > 1]
    scored = []
    for entry in index().values():
        module, short = entry.name.lower().rsplit(".", 1)
        summary = entry.doc[:400].lower()
        points = [
            5 * (w in short.split("_")) + 4 * (w in short) + (w in module) + 2 * (w in summary)
            for w in words
        ]
        score = sum(points) * sum(p > 0 for p in points)
        if score:
            scored.append((-score, len(short), entry.name, entry))
    return [entry for *_, entry in sorted(scored)[:limit]]
