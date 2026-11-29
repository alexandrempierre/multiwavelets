'''teste de fumaça do módulo experiments (grade mínima)'''


__author__ = 'Alexandre Pierre'
__email__ = 'alexandrempierre [at] gmail [dot] com'


import csv
#
from .. import experiments


def test_small_grid_writes_results_and_figures(tmp_path):
    experiments.main(
        out_dir=tmp_path, ns=(32, 64), ks=(2,), epss=(1e-4, 1e-8),
        tols={'suave': (1e-2, 1e-3), 'log': (1e-2,), 'raiz': (1e-2,),
              'pico': (1e-3,)},
    )
    with open(tmp_path / 'resultados.csv', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    assert {r['metodo'] for r in rows} == \
        {'trapezio', 'trapezio-adaptativo', 'multiwavelet'}
    assert {r['problema'] for r in rows} == {'suave', 'log', 'raiz', 'pico'}
    for r in rows:
        assert float(r['erro']) >= 0 and float(r['cond']) >= 1
    for name in ('erro', 'cond', 'nnz', 'esparsidade'):
        assert (tmp_path / f'{name}.png').stat().st_size > 0
