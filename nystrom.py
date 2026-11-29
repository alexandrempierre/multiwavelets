'''módulo nystrom

Método de Nyström com a regra dos trapézios (malha uniforme ou adaptativa) e
solução na base de multiwavelets de Alpert com truncamento.
'''


__all__ = [
    'trapezoidal_weights', 'kernel_matrix', 'system_matrix', 'solve_dense',
    'wavelet_solve', 'WaveletResult', 'adaptive_nodes', 'AdaptiveMesh',
]
__author__ = 'Alexandre Pierre'
__email__ = 'alexandrempierre [at] gmail [dot] com'


from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg
#
from . import step_5


NDArrayFloat = npt.NDArray[np.float64]


def trapezoidal_weights(xs: NDArrayFloat) -> NDArrayFloat:
    '''pesos da regra dos trapézios composta para nós ordenados quaisquer'''
    h = np.diff(xs)
    ws = np.zeros_like(xs, dtype=float)
    ws[:-1] += h / 2
    ws[1:] += h / 2
    return ws


def kernel_matrix(xs: NDArrayFloat, kernel: Callable) -> NDArrayFloat:
    '''K(x_i, x_j) vetorizado; valores não finitos (singularidade) viram 0,
o que corresponde à regra dos trapézios "furada" (punctured)
'''
    X, T = np.meshgrid(xs, xs, indexing='ij')  # pylint: disable=invalid-name
    with np.errstate(divide='ignore', invalid='ignore'):
        K = np.asarray(kernel(X, T), dtype=float)  # pylint: disable=invalid-name
    K[~np.isfinite(K)] = 0.0
    return K


def system_matrix(
    xs: NDArrayFloat, ws: NDArrayFloat, kernel: Callable, lam: float,
) -> NDArrayFloat:
    '''A = I - lam K W'''
    return np.eye(xs.size) - lam * kernel_matrix(xs, kernel) * ws[None, :]


def solve_dense(A: NDArrayFloat, f: NDArrayFloat) -> NDArrayFloat:  # pylint: disable=invalid-name
    '''solução direta (LU) do sistema denso'''
    return np.linalg.solve(A, f)


@dataclass(frozen=True)
class WaveletResult:
    '''solução na base de multiwavelets'''
    u: NDArrayFloat
    nnz: int
    cond: float


def wavelet_solve(
    A: NDArrayFloat,  # pylint: disable=invalid-name
    f: NDArrayFloat,
    xs: NDArrayFloat,
    k: int,
    eps: float,
    compute_cond: bool = True,
) -> WaveletResult:
    '''resolve A u = f na base de multiwavelets: A' = W A W^T, zera as
entradas com |a| < eps * max|A'|, resolve o sistema esparso (LU esparsa) e
volta para a base original
'''
    W = step_5.wavelet_matrix(xs, k)  # pylint: disable=invalid-name
    At = W @ A @ W.T  # pylint: disable=invalid-name
    if eps > 0:
        At[np.abs(At) < eps * np.abs(At).max()] = 0.0
    At_sparse = sparse.csc_matrix(At)  # pylint: disable=invalid-name
    ut = sparse_linalg.spsolve(At_sparse, W @ f)
    cond = float(np.linalg.cond(At)) if compute_cond else float('nan')
    return WaveletResult(W.T @ ut, int(At_sparse.nnz), cond)


@dataclass(frozen=True)
class AdaptiveMesh:
    '''malha adaptativa e o custo para construí-la'''
    xs: NDArrayFloat
    kernel_evaluations: int


def adaptive_nodes(
    kernel: Callable,
    rhs: Callable[[NDArrayFloat], NDArrayFloat],
    a: float,
    b: float,
    tol: float,
    n_probes: int = 17,
    max_depth: int = 12,
) -> AdaptiveMesh:
    '''malha fixa para Nyström, construída por subdivisão adaptativa.

Um subintervalo [c, d] é dividido ao meio se, para algum x de um conjunto
de pontos de prova, a regra dos trapézios simples e a composta com dois
subintervalos aplicadas a g_x(t) = K(x, t) f(t) diferem mais do que
tol * (d - c) / (b - a). f faz o papel de u, que é desconhecida.
'''
    probes = np.linspace(a, b, n_probes)
    cache: dict[float, NDArrayFloat] = {}
    evaluations = 0

    def g(t: float) -> NDArrayFloat:
        nonlocal evaluations
        if t not in cache:
            with np.errstate(divide='ignore', invalid='ignore'):
                values = np.asarray(kernel(probes, t), dtype=float)
            values = np.where(np.isfinite(values), values, 0.0)
            cache[t] = values * rhs(np.array([t]))[0]
            evaluations += probes.size
        return cache[t]

    nodes = {a, b}
    stack = [(a, b, 0)]
    while stack:
        c, d, depth = stack.pop()
        m = (c + d) / 2
        coarse = (d - c) / 2 * (g(c) + g(d))
        fine = (d - c) / 4 * (g(c) + 2 * g(m) + g(d))
        if depth < max_depth and \
                np.max(np.abs(coarse - fine)) > tol * (d - c) / (b - a):
            nodes.add(m)
            stack.extend(((c, m, depth + 1), (m, d, depth + 1)))
    return AdaptiveMesh(np.array(sorted(nodes)), evaluations)
