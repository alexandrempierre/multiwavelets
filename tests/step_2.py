'''módulo step_2'''


__author__ = 'Alexandre Pierre'
__email__ = 'alexandrempierre [at] gmail [dot] com'


import numpy as np
#
from .. import step_1, step_2


CASES = ((8, 1), (16, 2), (32, 4), (64, 8))


class TestOrthonormalize:
    # pylint: disable=invalid-name, missing-function-docstring
    '''U deve ser ortogonal e U M deve ser triangular superior (U = Q^T na
fatoração M = QR), o que garante momentos nulos nas k linhas inferiores
'''
    def test_U_is_orthogonal(self):
        for n, k in CASES:
            xs = np.linspace(0, 1, n)
            for M in step_1.shifted_scaled_moments_matrices(xs, k):
                U = step_2.orthonormalize(M)
                assert np.allclose(U @ U.T, np.eye(2*k), atol=1e-12)

    def test_UM_is_upper_triangular(self):
        for n, k in CASES:
            xs = np.linspace(0, 1, n)
            for M in step_1.shifted_scaled_moments_matrices(xs, k):
                R = step_2.orthonormalize(M) @ M
                assert np.allclose(np.tril(R, -1), 0, atol=1e-10)

    def test_lower_rows_have_vanishing_moments(self):
        for n, k in CASES:
            xs = np.linspace(0, 1, n)
            for M in step_1.shifted_scaled_moments_matrices(xs, k):
                U = step_2.orthonormalize(M)
                assert np.allclose(U[k:] @ M[:, :k], 0, atol=1e-10)
