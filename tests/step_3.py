'''módulo step_3'''


__author__ = 'Alexandre Pierre'
__email__ = 'alexandrempierre [at] gmail [dot] com'


import numpy as np
#
from .. import step_0, step_1, step_3


MAX_EXP = 4
INDICES = tuple(
    (n, k)
    for n in np.power(
        2, np.arange(2, MAX_EXP + 1), dtype=int
    )
    for k in np.power(
        2, np.arange(0, MAX_EXP, 1), dtype=int
    )
    if n > k
)


class Test_S1_S2:
    # pylint: disable=invalid-name, missing-function-docstring
    def test_shift_scale_matrices(self):
        n, k = 8, 2
        xs = np.linspace(0, 1, n, endpoint=True)
        mus = step_0.mu_list(xs, k)
        sigmas = step_0.sigma_list(xs, k)
        matrices = next(step_3.shift_scale_matrices(n, k, mus, sigmas), None)
        assert matrices is not None
        S1, S2 = matrices
        S1_test = np.array([
            [1, -4/7,  16/49,  -64/343],
            [0,  3/7, -24/49,  144/343],
            [0,    0,   9/49, -108/343],
            [0,    0,      0,   27/343],
        ])
        S2_test = np.array([
            [1,  4/7,  16/49,   64/343],
            [0,  3/7,  24/49,  144/343],
            [0,    0,   9/49,  108/343],
            [0,    0,      0,   27/343],
        ])
        assert np.allclose(S1, S1_test, rtol=1e-6, atol=1e-8)
        assert np.allclose(S2, S2_test, rtol=1e-6, atol=1e-8)


CASES = ((8, 1), (8, 2), (16, 2), (32, 4), (64, 4), (128, 8))


def _inputs(n, k):
    xs = np.linspace(0, 1, n, endpoint=True)
    mus = step_0.mu_list(xs, k)
    sigmas = step_0.sigma_list(xs, k)
    M1s = step_1.shifted_scaled_moments_matrices(xs, k)
    return mus, sigmas, M1s


class TestRecursion:
    # pylint: disable=invalid-name, missing-function-docstring
    '''a recursão do passo 3 deve produzir, no nível j (base 0), n/(k 2^(j+1))
matrizes ortogonais 2k x 2k, num total de log2(n/k) níveis
'''
    def test_shift_scale_matrices_count(self):
        for n, k in CASES:
            mus, sigmas, _ = _inputs(n, k)
            l = int(np.log2(n // k))
            expected = sum(n // (k * 2**(j + 1)) for j in range(1, l))
            assert len(list(step_3.shift_scale_matrices(n, k, mus, sigmas))) \
                == expected

    def test_levels_shape(self):
        for n, k in CASES:
            mus, sigmas, M1s = _inputs(n, k)
            Us = step_3.orthonormalized_shifted_scaled_moments_matrices(
                n, k, mus, sigmas, M1s)
            l = int(np.log2(n // k))
            assert [len(level) for level in Us] == \
                [n // (k * 2**(j + 1)) for j in range(l)]

    def test_all_U_orthogonal(self):
        for n, k in CASES:
            mus, sigmas, M1s = _inputs(n, k)
            Us = step_3.orthonormalized_shifted_scaled_moments_matrices(
                n, k, mus, sigmas, M1s)
            for level in Us:
                for U in level:
                    assert np.allclose(U @ U.T, np.eye(2*k), atol=1e-10)
