'''módulo step_5

Monta a matriz ortogonal W (n x n) da transformação para a base discreta de
multiwavelets de Alpert a partir das matrizes U_{j,i} dos passos 2 e 3.

Ordem das linhas (da escala mais grossa para a mais fina):
    [k linhas de escala do último nível,
     wavelets do último nível (k linhas), ...,
     wavelets do primeiro nível (n/2 linhas)]
'''


__all__ = ['wavelet_matrix', 'level_matrices']
__author__ = 'Alexandre Pierre'
__email__ = 'alexandrempierre [at] gmail [dot] com'


import numpy as np
import numpy.typing as npt
#
from . import step_0, step_1, step_3


NDArrayFloat = npt.NDArray[np.float64]


def level_matrices(xs: NDArrayFloat, k: int) -> list[list[NDArrayFloat]]:
    '''matrizes U_{j,i} de todos os níveis (passos 0 a 3)'''
    n = xs.shape[0]
    mus = step_0.mu_list(xs, k)
    sigmas = step_0.sigma_list(xs, k)
    M1s = step_1.shifted_scaled_moments_matrices(xs, k)
    return step_3.orthonormalized_shifted_scaled_moments_matrices(
        n, k, mus, sigmas, M1s)


def wavelet_matrix(xs: NDArrayFloat, k: int) -> NDArrayFloat:
    # pylint: disable=invalid-name
    '''matriz ortogonal W tal que W v são os coeficientes de v na base de
multiwavelets discreta definida pelos pontos xs com k momentos nulos
'''
    n = xs.shape[0]
    l = int(np.log2(n // k))
    if n != k * 2**l:
        raise ValueError(f'n = {n} deve ser k * 2^l (k = {k})')
    Us = level_matrices(xs, k)
    # nível 0: cada U_{0,i} age sobre 2k pontos consecutivos
    scaling = []
    wavelets_by_level = [[]]
    for i, U in enumerate(Us[0]):
        rows = np.zeros((2*k, n))
        rows[:, i*2*k:(i + 1)*2*k] = U
        scaling.append(rows[:k])
        wavelets_by_level[0].append(rows[k:])
    # níveis j >= 1: U_{j,i} combina as linhas de escala dos filhos 2i, 2i+1
    for j in range(1, l):
        next_scaling = []
        wavelets_by_level.append([])
        for i, U in enumerate(Us[j]):
            V = np.vstack((scaling[2*i], scaling[2*i + 1]))
            rows = U @ V
            next_scaling.append(rows[:k])
            wavelets_by_level[j].append(rows[k:])
        scaling = next_scaling
    blocks = scaling + [
        block
        for level in reversed(wavelets_by_level)
        for block in level
    ]
    return np.vstack(blocks)
