# Implementação de Multiwavelets de Alpert

## Resumo

Comparação do método de multiwavelets de Alpert e Trapézio (clássico e adaptativo) para problemas específicos.

Multiwavelets de Alpert são um método de solução numérica de operadores lineares num espaço de funções com um número finito de singularidades. Um método complexo e com vários passos [devido à análise multirresolução?]. A corretude da implementação de cada passo das Multiwavelets de Alpert para Operadores de Fredholm do Segundo Tipo é garantida por testes unitários.

A comparação entre os métodos é feita usando os números de condicionamento dos métodos e comparação de erro absoluto em exemplos específicos retirados da tese do Alpert.


## Como Usar

```bash
make test   # cria .venv a partir de requirements.txt e roda a suíte
make run    # roda os experimentos e grava results/ (CSV + figuras)
```

Os módulos usam imports relativos: o repositório é importado como pacote a partir do diretório pai (`python -m multiwavelets.experiments --out multiwavelets/results`). Testado com Python 3.15 e as versões fixadas em `requirements.txt` (NumPy >= 2 é necessário por causa de `np.concat`).

Uso mínimo da API:

```python
import numpy as np
from multiwavelets import nystrom, problems

p = problems.PROBLEMS['log']                 # K = log|x-t|, lam = 1/2
xs = np.linspace(0, 1, 512)                  # n = k * 2^l para a base de Alpert
A = nystrom.system_matrix(xs, nystrom.trapezoidal_weights(xs), p.kernel, p.lam)
f = p.rhs(xs)

u_dense = nystrom.solve_dense(A, f)                       # trapézio, sistema denso
r = nystrom.wavelet_solve(A, f, xs, k=4, eps=1e-8)        # base de Alpert truncada
print(np.max(np.abs(r.u - p.solution(xs))), r.nnz / A.size, r.cond)
```

## Estrutura

| Módulo              | O que faz                                                                                 |
| ------------------- | ----------------------------------------------------------------------------------------- |
| `step_0.py`         | Parâmetros s, μ (translação) e σ (dilatação) por nível                                    |
| `step_1.py`         | Matrizes de momentos M'₁,ᵢ e matriz de translação/dilatação S(μ, σ)                       |
| `step_2.py`         | Ortonormalização: U = Qᵀ da fatoração QR                                                  |
| `step_3.py`         | Recursão M'ⱼ,ᵢ → Uⱼ,ᵢ para os níveis seguintes                                            |
| `step_4.py`         | Matriz do operador (versão antiga) e partição em blocos da Fig. 4.4 da tese               |
| `step_5.py`         | Matriz ortogonal W (n × n) da transformação para a base de multiwavelets                  |
| `nystrom.py`        | Pesos do trapézio, matriz do sistema, solução densa, solução na base de Alpert, malha adaptativa |
| `problems.py`       | Problemas-teste com solução manufaturada                                                  |
| `experiments.py`    | Grade de experimentos, `results/resultados.csv` e figuras                                 |
| `discretization.py` | Nós/pesos de Gauss-Legendre e trapézio (não usado nos experimentos)                       |

## Decisões e Limitações

- **Exemplos.** A tese do Alpert não estava acessível; os experimentos usam quatro problemas manufaturados em [0, 1] (`problems.py`): kernel gaussiano suave, log|x − t|, |x − t|^(−1/2) e kernel gaussiano com solução em pico. λ é escolhido para que λ‖K‖ < 1, o que garante problema bem posto. O kernel 1/(x − t) ficou de fora: é de valor principal, não compacto.
- **Braço Alpert.** Nyström com trapézios + mudança de base ortogonal W A Wᵀ, truncamento relativo (|a| < ε · max|a| vira 0) e LU esparsa (`spsolve`). A iteração de Schulz e a transformação rápida O(n log n), que avalia só O(n log n) entradas do kernel, não foram implementadas: W A Wᵀ é calculado densamente, então o tempo medido não representa o algoritmo rápido e o número de avaliações do kernel é n² nos dois braços.
- **Trapézio adaptativo.** Nyström precisa de nós fixos. A malha é construída uma vez por subdivisão adaptativa sobre K(x, t) f(t) em 17 pontos de prova (f faz o papel de u, desconhecida). Para kernels singulares na diagonal, a singularidade se move com x, e a malha fixa só pode refinar perto dos pontos de prova.
- **Regra "furada".** Entradas singulares do kernel (K(x, x) infinito) viram 0.
- `step_4.operator_matrix` usa peso 1/(n − 1) em todos os nós (não é o trapézio); foi mantida como estava, e os experimentos usam `nystrom.system_matrix`.

## Resultados (2026-11-28)

Gerados por `make run` (cerca de 40 s); dados em [`results/resultados.csv`](results/resultados.csv), figuras em `results/`.

1. **Condicionamento.** κ₂ é idêntico (até arredondamento) para o trapézio denso e para a base de Alpert com qualquer ε testado: W é ortogonal, então κ₂(W A Wᵀ) = κ₂(A), e o truncamento a ε ≤ 1e-4 não altera κ₂ de forma visível. κ₂ fica limitado em n (≈ 7,4 suave; ≈ 1,77 log; 2,5–2,9 raiz). ([`cond.png`](results/cond.png))
2. **Esparsidade.** Com k = 4 e ε = 1e-8, em n = 2048, a matriz transformada tem 0,07% de não-nulos no problema suave (cerca de 1,4 n entradas) e 2,6% no log (cerca de 54 n), contra 100% da matriz densa. ([`nnz.png`](results/nnz.png), [`esparsidade.png`](results/esparsidade.png))
3. **Erro.** O truncamento introduz um piso de erro da ordem de ε: com ε = 1e-4 o erro para em ~1e-4 nos problemas suaves; com ε = 1e-8 o erro acompanha o trapézio denso até n ≈ 512–1024. Nos problemas singulares, o erro é dominado pela regra furada (ordem ~h no log, ~h^(1/2) na raiz), igual nos dois braços. ([`erro.png`](results/erro.png))
4. **Trapézio adaptativo.** Não melhorou o erro para o mesmo n em nenhum problema e custou mais avaliações do kernel. No problema com pico, o trapézio uniforme foi melhor (2,6e-8 com n = 2048 contra 1,5e-7 com n = 2475): em malha uniforme, a regra dos trapézios tem cancelamento de erro (Euler-Maclaurin) que a malha não uniforme perde. Nos singulares, a malha fixa não acompanha a singularidade, que se move com x.
5. **k.** Em n = 2048, ε = 1e-8, k = 4 deu a matriz mais esparsa nos problemas singulares (54 n a 63 n não-nulos, contra 85 n a 113 n com k = 2 e 58 n a 80 n com k = 8).
