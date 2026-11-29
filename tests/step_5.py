'''módulo step_5'''


__author__ = 'Alexandre Pierre'
__email__ = 'alexandrempierre [at] gmail [dot] com'


import numpy as np
#
from .. import step_5


CASES = ((8, 1), (8, 2), (16, 2), (32, 4), (64, 4), (128, 8), (256, 4))


def _vandermonde(xs, degree):
    '''monômios em [-1, 1] para manter o condicionamento razoável'''
    ys = 2 * (xs - xs[0]) / (xs[-1] - xs[0]) - 1
    return np.vander(ys, degree, increasing=True)


class TestWaveletMatrix:
    # pylint: disable=invalid-name, missing-function-docstring
    '''W (n x n) deve ser ortogonal; as n - k linhas de wavelet devem anular
polinômios de grau < k em todos os níveis
'''
    def test_shape(self):
        for n, k in CASES:
            W = step_5.wavelet_matrix(np.linspace(0, 1, n), k)
            assert W.shape == (n, n)

    def test_orthogonal(self):
        for n, k in CASES:
            W = step_5.wavelet_matrix(np.linspace(0, 1, n), k)
            assert np.allclose(W @ W.T, np.eye(n), atol=1e-10)

    def test_wavelet_rows_have_vanishing_moments(self):
        for n, k in CASES:
            xs = np.linspace(0, 1, n)
            W = step_5.wavelet_matrix(xs, k)
            residual = W[k:] @ _vandermonde(xs, k)
            assert np.allclose(residual, 0, atol=1e-9), (n, k)

    def test_nonuniform_points(self):
        rng = np.random.default_rng(0)
        n, k = 64, 4
        xs = np.sort(rng.uniform(0, 1, n))
        W = step_5.wavelet_matrix(xs, k)
        assert np.allclose(W @ W.T, np.eye(n), atol=1e-10)
        assert np.allclose(W[k:] @ _vandermonde(xs, k), 0, atol=1e-8)
