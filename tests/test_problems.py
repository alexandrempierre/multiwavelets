'''testes do módulo problems'''


__author__ = 'Alexandre Pierre'
__email__ = 'alexandrempierre [at] gmail [dot] com'


import numpy as np
from scipy import integrate
#
from .. import problems


class TestProblems:
    # pylint: disable=missing-function-docstring
    def test_rhs_satisfies_equation_at_sample_point(self):
        '''f(x) = u(x) - lam * int K(x, t) u(t) dt, conferido com uma
integração independente (quad sem pesos especiais, separando em x)
'''
        x = 0.37
        for name, p in problems.PROBLEMS.items():
            def integrand(t, p=p):
                return p.kernel(x, t) * p.solution(t)
            left = integrate.quad(integrand, 0, x, limit=500)[0]
            right = integrate.quad(integrand, x, 1, limit=500)[0]
            expected = p.solution(x) - p.lam * (left + right)
            assert np.isclose(p.rhs(np.array([x]))[0], expected,
                              atol=1e-7), name

    def test_contraction_guarantees_well_posedness(self):
        '''lam * max_x int |K(x,t)| dt < 1 (série de Neumann converge)'''
        for name, p in problems.PROBLEMS.items():
            norms = [
                sum(integrate.quad(lambda t, x=x, p=p: abs(p.kernel(x, t)),
                                   a, b, limit=500)[0]
                    for a, b in ((0, x), (x, 1)))
                for x in np.linspace(0, 1, 21)
            ]
            assert p.lam * max(norms) < 1, name
