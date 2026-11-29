'''módulo problems

Problemas-teste de Fredholm do segundo tipo em [0, 1],

    u(x) - lam * int_0^1 K(x, t) u(t) dt = f(x),

com solução manufaturada: escolhe-se u e calcula-se f por quadratura de alta
precisão (QUADPACK, com pesos especiais para as singularidades). lam é
escolhido de modo que lam * max_x int |K(x, t)| dt < 1, o que garante
existência e unicidade pela série de Neumann.
'''


__all__ = ['Problem', 'PROBLEMS']
__author__ = 'Alexandre Pierre'
__email__ = 'alexandrempierre [at] gmail [dot] com'


from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy import integrate


NDArrayFloat = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Problem:
    '''problema-teste; singularity in {"none", "log", "sqrt"}'''
    name: str
    description: str
    kernel: Callable
    solution: Callable
    lam: float
    singularity: str = 'none'
    breakpoints: tuple[float, ...] = field(default_factory=tuple)

    def _integral(self, x: float) -> float:
        u = self.solution
        total = 0.0
        if self.singularity == 'none':
            def g(t):
                return self.kernel(x, t) * u(t)
            for a, b in ((0.0, x), (x, 1.0)):
                if b > a:
                    pts = [p for p in self.breakpoints if a < p < b] or None
                    total += integrate.quad(g, a, b, points=pts,
                                            limit=500, epsabs=1e-13)[0]
            return total
        # pesos do QUADPACK: 'alg' = (t-a)^al (b-t)^be,
        # 'alg-loga' / 'alg-logb' multiplicam por log(t-a) / log(b-t)
        if self.singularity == 'log':
            left = dict(weight='alg-logb', wvar=(0, 0))
            right = dict(weight='alg-loga', wvar=(0, 0))
        elif self.singularity == 'sqrt':
            left = dict(weight='alg', wvar=(0, -0.5))
            right = dict(weight='alg', wvar=(-0.5, 0))
        else:
            raise ValueError(self.singularity)
        if x > 0:
            total += integrate.quad(u, 0.0, x, limit=500, **left)[0]
        if x < 1:
            total += integrate.quad(u, x, 1.0, limit=500, **right)[0]
        return total

    def rhs(self, xs: NDArrayFloat) -> NDArrayFloat:
        '''lado direito f nos pontos xs'''
        return np.array([
            self.solution(x) - self.lam * self._integral(float(x))
            for x in xs
        ])


def _gaussian(x, t):
    return np.exp(-(x - t)**2)


def _log(x, t):
    with np.errstate(divide='ignore'):
        return np.log(np.abs(x - t))


def _inv_sqrt(x, t):
    with np.errstate(divide='ignore'):
        return 1 / np.sqrt(np.abs(x - t))


def _cos(t):
    return np.cos(np.pi * t)


def _peak(t):
    return 1 / (1 + 400 * (t - 0.3)**2)


PROBLEMS = {
    'suave': Problem(
        'suave', 'K = exp(-(x-t)^2), u = cos(pi t), lam = 1',
        _gaussian, _cos, 1.0),
    'log': Problem(
        'log', 'K = log|x-t|, u = cos(pi t), lam = 1/2',
        _log, _cos, 0.5, singularity='log'),
    'raiz': Problem(
        'raiz', 'K = |x-t|^(-1/2), u = cos(pi t), lam = 1/4',
        _inv_sqrt, _cos, 0.25, singularity='sqrt'),
    'pico': Problem(
        'pico', 'K = exp(-(x-t)^2), u = 1/(1 + 400 (t-0.3)^2), lam = 1',
        _gaussian, _peak, 1.0, breakpoints=(0.3,)),
}
