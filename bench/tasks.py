"""Benchmark tasks.

Each task gives the model a prompt, and checks `solve(*inputs)` for:
values (against `expected`, computed with NumPy/SciPy), GPU residency and dtype.
Add your own tasks at the bottom: see GUIDE.fr.md.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.linalg


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    inputs: Callable[[], tuple]       # NumPy arrays, moved to the GPU by the runner
    expected: Callable[..., object]   # computed on CPU from the same arrays
    dtype: str
    reference: str                    # a correct solution, to validate the checker
    rtol: float = 1e-3


def _rng():
    return np.random.default_rng(0)


def _spd_tridiagonal(n=500):
    a = np.diag(np.full(n, 4.0)) - np.eye(n, k=1) - np.eye(n, k=-1)
    return a, _rng().standard_normal(n)


def _triangular(n=256):
    a = np.tril(_rng().random((n, n))) + n * np.eye(n)
    return a.astype(np.float32), _rng().random((n, 3)).astype(np.float32)


def _batch(batch=64, n=16):
    r = _rng()
    return r.random((batch, n, n)) + n * np.eye(n), r.random((batch, n, 1))


def _signals():
    r = _rng()
    return r.random((8, 1000)).astype(np.float32), r.random(63).astype(np.float32)


TASKS = [
    Task(
        "rfft_power",
        "solve(x): x is a 2-D float32 array (signals in rows). Return the power "
        "spectrum |rfft|^2 of each row, as float32.",
        lambda: (_rng().random((4, 1024)).astype(np.float32),),
        lambda x: np.abs(np.fft.rfft(x, axis=1)) ** 2,
        "float32",
        "import cupy as cp\n"
        "def solve(x):\n"
        "    return (cp.abs(cp.fft.rfft(x, axis=1)) ** 2).astype(cp.float32)\n",
    ),
    Task(
        "triangular_solve",
        "solve(a, b): a is lower triangular (M, M), b is (M, K), both float32. "
        "Return x with a x = b, using a triangular solver, as float32.",
        _triangular,
        lambda a, b: scipy.linalg.solve_triangular(a, b, lower=True),
        "float32",
        "from cupyx.scipy.linalg import solve_triangular\n"
        "def solve(a, b):\n"
        "    return solve_triangular(a, b, lower=True)\n",
    ),
    Task(
        "batched_solve",
        "solve(a, b): a is (B, N, N), b is (B, N, 1), float64. Solve all B systems "
        "without a Python loop. Return (B, N, 1).",
        _batch,
        np.linalg.solve,
        "float64",
        "import cupy as cp\n"
        "def solve(a, b):\n"
        "    return cp.linalg.solve(a, b)\n",
    ),
    Task(
        "sparse_cg",
        "solve(a, b): a is a dense symmetric positive definite (N, N) float64 array "
        "that is mostly zeros, b is (N,). Convert a to CSR and solve with conjugate "
        "gradient to a relative tolerance of 1e-10. Return only x.",
        _spd_tridiagonal,
        np.linalg.solve,
        "float64",
        "from cupyx.scipy.sparse import csr_matrix\n"
        "from cupyx.scipy.sparse.linalg import cg\n"
        "def solve(a, b):\n"
        "    return cg(csr_matrix(a), b, rtol=1e-10)[0]\n",
        rtol=1e-6,
    ),
    Task(
        "fft_convolution",
        "solve(x, h): x is (S, N) float32 signals, h is a 1-D float32 filter. Return "
        "the full linear convolution of every row with h, computed with FFTs, "
        "without a Python loop, as float32 of shape (S, N + len(h) - 1).",
        _signals,
        lambda x, h: np.stack([np.convolve(row, h) for row in x]),
        "float32",
        "from cupyx.scipy.signal import fftconvolve\n"
        "def solve(x, h):\n"
        "    return fftconvolve(x, h[None, :], mode='full', axes=1)\n",
    ),
]
