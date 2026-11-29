'''testes do módulo nystrom'''


__author__ = 'Alexandre Pierre'
__email__ = 'alexandrempierre [at] gmail [dot] com'


import numpy as np
#
from .. import nystrom, problems


class TestTrapezoidalWeights:
    # pylint: disable=missing-function-docstring
    def test_uniform_weights(self):
        xs = np.linspace(0, 1, 5)
        assert np.allclose(nystrom.trapezoidal_weights(xs),
                           [1/8, 1/4, 1/4, 1/4, 1/8])

    def test_weights_sum_to_length(self):
        xs = np.sort(np.random.default_rng(1).uniform(2, 5, 40))
        assert np.isclose(nystrom.trapezoidal_weights(xs).sum(),
                          xs[-1] - xs[0])


class TestKernelMatrix:
    # pylint: disable=missing-function-docstring
    def test_matches_pointwise_evaluation(self):
        xs = np.linspace(0, 1, 7)
        K = nystrom.kernel_matrix(xs, lambda x, t: np.exp(x * t))
        assert np.allclose(K, np.exp(np.outer(xs, xs)))

    def test_singular_entries_become_zero(self):
        xs = np.linspace(0, 1, 6)
        K = nystrom.kernel_matrix(xs, lambda x, t: np.log(np.abs(x - t)))
        assert np.all(np.diag(K) == 0)
        assert np.all(np.isfinite(K))


class TestDenseSolve:
    # pylint: disable=missing-function-docstring
    def test_smooth_problem_second_order_convergence(self):
        p = problems.PROBLEMS['suave']
        errors = []
        for n in (64, 128, 256):
            xs = np.linspace(0, 1, n)
            u = nystrom.solve_dense(nystrom.system_matrix(
                xs, nystrom.trapezoidal_weights(xs), p.kernel, p.lam),
                p.rhs(xs))
            errors.append(np.max(np.abs(u - p.solution(xs))))
        assert errors[-1] < 1e-4
        ratios = [errors[i] / errors[i + 1] for i in range(2)]
        assert all(3.5 < r < 4.5 for r in ratios), ratios


class TestWaveletSolve:
    # pylint: disable=missing-function-docstring, invalid-name
    def _setup(self, name='log', n=128, k=4):
        p = problems.PROBLEMS[name]
        xs = np.linspace(0, 1, n)
        A = nystrom.system_matrix(xs, nystrom.trapezoidal_weights(xs),
                                  p.kernel, p.lam)
        return xs, A, p.rhs(xs), k

    def test_no_truncation_matches_dense(self):
        xs, A, f, k = self._setup()
        result = nystrom.wavelet_solve(A, f, xs, k, eps=0)
        assert np.allclose(result.u, nystrom.solve_dense(A, f), atol=1e-11)

    def test_no_truncation_preserves_condition_number(self):
        xs, A, f, k = self._setup()
        result = nystrom.wavelet_solve(A, f, xs, k, eps=0)
        assert np.isclose(result.cond, np.linalg.cond(A), rtol=1e-8)

    def test_truncation_reduces_nonzeros(self):
        xs, A, f, k = self._setup(n=256)
        loose = nystrom.wavelet_solve(A, f, xs, k, eps=1e-4)
        tight = nystrom.wavelet_solve(A, f, xs, k, eps=1e-12)
        assert loose.nnz < tight.nnz <= A.size
        assert loose.nnz < 0.5 * A.size


class TestAdaptiveNodes:
    # pylint: disable=missing-function-docstring
    def test_endpoints_and_sorted(self):
        p = problems.PROBLEMS['pico']
        mesh = nystrom.adaptive_nodes(p.kernel, p.rhs, 0, 1, tol=1e-4)
        assert mesh.xs[0] == 0 and mesh.xs[-1] == 1
        assert np.all(np.diff(mesh.xs) > 0)
        assert mesh.kernel_evaluations > 0

    def test_refines_near_peak(self):
        p = problems.PROBLEMS['pico']
        xs = nystrom.adaptive_nodes(p.kernel, p.rhs, 0, 1, tol=1e-5).xs
        near = np.sum((xs > 0.2) & (xs < 0.4))
        assert near / xs.size > 0.4

    def test_tighter_tolerance_gives_more_nodes(self):
        p = problems.PROBLEMS['pico']
        coarse = nystrom.adaptive_nodes(p.kernel, p.rhs, 0, 1, tol=1e-3).xs
        fine = nystrom.adaptive_nodes(p.kernel, p.rhs, 0, 1, tol=1e-6).xs
        assert fine.size > coarse.size
