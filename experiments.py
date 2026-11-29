'''módulo experiments

Roda a comparação entre trapézio uniforme, trapézio adaptativo e
multiwavelets de Alpert nos problemas de problems.PROBLEMS e grava
resultados.csv e as figuras em out_dir.

Uso (a partir do diretório pai do repositório):
    python -m multiwavelets.experiments --out multiwavelets/results
'''


__all__ = ['main']
__author__ = 'Alexandre Pierre'
__email__ = 'alexandrempierre [at] gmail [dot] com'


import argparse
import csv
import time
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
from matplotlib import pyplot as plt  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position
#
from . import nystrom, problems, step_5  # pylint: disable=wrong-import-position


NS = (64, 128, 256, 512, 1024, 2048)
KS = (2, 4, 8)
EPSS = (1e-4, 1e-8, 1e-12)
TOLS = {
    'suave': (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7),
    'log': (1e-2, 1e-3, 1e-4, 1e-5),
    'raiz': (1e-2, 1e-3, 1e-4, 1e-5),
    'pico': (1e-3, 1e-4, 1e-5, 1e-6, 1e-7),
}
MAX_NODES = 4096
FIELDS = ('problema', 'metodo', 'n', 'k', 'eps', 'tol', 'erro', 'cond',
          'nnz', 'avaliacoes_kernel', 'tempo_s')

# paleta categórica validada (dataviz, modo claro); cor segue a entidade
COLORS = {
    'trapezio': '#257de0', 'trapezio-adaptativo': '#f47230',
    1e-4: '#00b894', 1e-8: '#f2a600', 1e-12: '#ee7fac',
}
MARKERS = {
    'trapezio': 'o', 'trapezio-adaptativo': 's',
    1e-4: '^', 1e-8: 'D', 1e-12: 'v',
}
INK = '#333333'
GRID = '#dddddd'


def _error(u, p, xs):
    return float(np.max(np.abs(u - p.solution(xs))))


def _uniform_rows(p, ns, ks, epss):
    rows = []
    for n in ns:
        xs = np.linspace(0, 1, n)
        f = p.rhs(xs)
        A = nystrom.system_matrix(  # pylint: disable=invalid-name
            xs, nystrom.trapezoidal_weights(xs), p.kernel, p.lam)
        start = time.perf_counter()
        u = nystrom.solve_dense(A, f)
        rows.append(dict(
            problema=p.name, metodo='trapezio', n=n, k='', eps='', tol='',
            erro=_error(u, p, xs), cond=float(np.linalg.cond(A)),
            nnz=n * n, avaliacoes_kernel=n * n,
            tempo_s=time.perf_counter() - start))
        for k in ks:
            if n % (2 * k) or n // k < 2:
                continue
            for eps in epss:
                start = time.perf_counter()
                r = nystrom.wavelet_solve(A, f, xs, k, eps)
                rows.append(dict(
                    problema=p.name, metodo='multiwavelet', n=n, k=k,
                    eps=eps, tol='', erro=_error(r.u, p, xs), cond=r.cond,
                    nnz=r.nnz, avaliacoes_kernel=n * n,
                    tempo_s=time.perf_counter() - start))
    return rows


def _adaptive_rows(p, tols):
    rows = []
    for tol in tols:
        mesh = nystrom.adaptive_nodes(p.kernel, p.rhs, 0, 1, tol)
        n = mesh.xs.size
        if n > MAX_NODES:
            continue
        xs = mesh.xs
        A = nystrom.system_matrix(  # pylint: disable=invalid-name
            xs, nystrom.trapezoidal_weights(xs), p.kernel, p.lam)
        start = time.perf_counter()
        u = nystrom.solve_dense(A, p.rhs(xs))
        rows.append(dict(
            problema=p.name, metodo='trapezio-adaptativo', n=n, k='',
            eps='', tol=tol, erro=_error(u, p, xs),
            cond=float(np.linalg.cond(A)), nnz=n * n,
            avaliacoes_kernel=n * n + mesh.kernel_evaluations,
            tempo_s=time.perf_counter() - start))
    return rows


def _series(rows, problem, method, k=None, eps=None):
    sel = [r for r in rows if r['problema'] == problem
           and r['metodo'] == method
           and (k is None or r['k'] == k)
           and (eps is None or r['eps'] == eps)]
    sel.sort(key=lambda r: r['n'])
    return [r['n'] for r in sel], sel


def _style(ax, title, ylabel):
    ax.set_title(title, color=INK, fontsize=10)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xlabel('n (número de nós)', color=INK, fontsize=9)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.grid(True, which='major', color=GRID, linewidth=0.6)
    ax.tick_params(colors=INK, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(GRID)


SIZES = {'D': 8, 'v': 8}
ZORDER = {'trapezio': 4}


def _plot(ax, xs, ys, key, label):
    '''séries que coincidem (ex.: trapézio e multiwavelet com ε pequeno) ficam
visíveis: trapézio por cima, com anel branco, e marcadores maiores por baixo
'''
    ax.plot(xs, ys, color=COLORS[key], marker=MARKERS[key],
            markersize=SIZES.get(MARKERS[key], 6), markeredgecolor='white',
            markeredgewidth=1, linewidth=1.5, label=label,
            zorder=ZORDER.get(key, 3))


def _panels(rows, k_plot, epss, metric, ylabel, filename, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    for ax, (name, p) in zip(axes.flat, problems.PROBLEMS.items()):
        for method in ('trapezio', 'trapezio-adaptativo'):
            ns, sel = _series(rows, name, method)
            if ns:
                _plot(ax, ns, [r[metric] for r in sel], method,
                      'trapézio' + (' adaptativo' if 'adapt' in method
                                    else ' uniforme'))
        for eps in epss:
            ns, sel = _series(rows, name, 'multiwavelet', k_plot, eps)
            if ns:
                _plot(ax, ns, [r[metric] for r in sel], eps,
                      f'multiwavelet k={k_plot}, ε={eps:.0e}')
        _style(ax, p.description, ylabel)
        if metric == 'cond':
            # κ >= 1: o eixo começa no mínimo possível, sem ampliar
            # diferenças pequenas
            ax.set_ylim(bottom=1, top=max(r['cond'] for r in rows
                                          if r['problema'] == name) * 2)
            ax.yaxis.set_major_locator(
                matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(
                matplotlib.ticker.FormatStrFormatter('%g'))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if metric == 'cond':
        fig.suptitle('trapézio uniforme e multiwavelet (qualquer ε) coincidem: '
                     'W é ortogonal, então κ₂(W A Wᵀ) = κ₂(A)',
                     color=INK, fontsize=10)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3,
               frameon=False, fontsize=9, labelcolor=INK)
    fig.savefig(out_dir / filename, dpi=150)
    plt.close(fig)


def _plot_nnz(rows, k_plot, epss, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    for ax, (name, p) in zip(axes.flat, problems.PROBLEMS.items()):
        ns, sel = _series(rows, name, 'trapezio')
        _plot(ax, ns, [r['nnz'] for r in sel], 'trapezio',
              'matriz densa (n²)')
        ref = np.array(ns, dtype=float)
        ax.plot(ref, ref * np.log2(ref), color='#999999', linestyle='--',
                linewidth=1, label='referência n log₂ n')
        for eps in epss:
            ns, sel = _series(rows, name, 'multiwavelet', k_plot, eps)
            if ns:
                _plot(ax, ns, [r['nnz'] for r in sel], eps,
                      f'multiwavelet k={k_plot}, ε={eps:.0e}')
        _style(ax, p.description, 'não-nulos')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3,
               frameon=False, fontsize=9, labelcolor=INK)
    fig.savefig(out_dir / 'nnz.png', dpi=150)
    plt.close(fig)


def _plot_sparsity(n, k, eps, out_dir):
    p = problems.PROBLEMS['log']
    xs = np.linspace(0, 1, n)
    A = nystrom.system_matrix(  # pylint: disable=invalid-name
        xs, nystrom.trapezoidal_weights(xs), p.kernel, p.lam)
    W = step_5.wavelet_matrix(xs, k)  # pylint: disable=invalid-name
    At = W @ A @ W.T  # pylint: disable=invalid-name
    mask = np.abs(At) >= eps * np.abs(At).max()
    fig, ax = plt.subplots(figsize=(6, 6.4), constrained_layout=True)
    ax.spy(mask, markersize=0.5, color=INK)
    ax.set_title(f'{p.description}\nn={n}, k={k}, ε={eps:.0e}: '
                 f'{mask.sum() / mask.size:.1%} de não-nulos',
                 color=INK, fontsize=10)
    ax.tick_params(colors=INK, labelsize=8)
    fig.savefig(out_dir / 'esparsidade.png', dpi=150)
    plt.close(fig)


def main(out_dir=Path('results'), ns=NS, ks=KS, epss=EPSS, tols=None):
    '''roda todos os experimentos e grava CSV e figuras em out_dir'''
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tols = TOLS if tols is None else tols
    rows = []
    for name, p in problems.PROBLEMS.items():
        rows += _uniform_rows(p, ns, ks, epss)
        rows += _adaptive_rows(p, tols.get(name, ()))
    with open(out_dir / 'resultados.csv', 'w', newline='',
              encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    k_plot = 4 if 4 in ks else ks[0]
    shown = [e for e in epss if e in (1e-4, 1e-8)] or list(epss[:2])
    _panels(rows, k_plot, shown, 'erro', 'erro absoluto máximo nos nós',
            'erro.png', out_dir)
    _panels(rows, k_plot, shown, 'cond', 'número de condicionamento κ₂',
            'cond.png', out_dir)
    _plot_nnz(rows, k_plot, epss, out_dir)
    _plot_sparsity(min(512, max(ns)), k_plot, epss[len(epss) // 2], out_dir)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='results')
    main(out_dir=parser.parse_args().out)
