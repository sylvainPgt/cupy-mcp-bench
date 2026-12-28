"""MCP server that gives an LLM the CuPy math API of the *installed* version."""
from mcp.server.mcpserver import MCPServer

import cupy_docs

mcp = MCPServer(
    "cupy-math-docs",
    instructions="Look up CuPy signatures before writing GPU math code.",
)


@mcp.tool()
def search_api(query: str) -> str:
    """Find CuPy functions (FFT, linear algebra, sparse, signal) by keywords."""
    hits = cupy_docs.search(query)
    if not hits:
        return "No match. Try other keywords, such as 'triangular solve' or 'fft plan'."
    return "\n".join(
        f"{e.name}{e.signature[e.signature.index('('):]} - {e.doc.splitlines()[0] if e.doc else ''}"
        for e in hits
    )


@mcp.tool()
def get_doc(name: str) -> str:
    """Full signature and docstring for a dotted name returned by search_api."""
    entry = cupy_docs.index().get(name)
    if entry is None:
        return f"Unknown name: {name}. Use search_api first."
    return f"{entry.name}\n{entry.signature}\n\n{entry.doc[:4000]}"


if __name__ == "__main__":
    mcp.run("stdio")
