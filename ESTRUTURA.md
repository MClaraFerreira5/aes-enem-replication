# Onde está cada coisa

| Pasta | Conteúdo |
|---|---|
| `src/` | Código do projeto (dados, modelo, treino, métricas) |
| `notebooks_colab/` | **Pipeline atual**: rodar na ordem 00 a 06 |
| `notebooks_anteriores/` | Notebooks das execuções antigas (inclui a execução 2) |
| `data/` | Dados brutos e processados |
| `checkpoints/` | Pesos dos modelos treinados |
| `experiments/exec1_baseline/` | Resultados da execução 1 |
| `experiments/exec2_ajustada/` | Resultados da execução 2 |
| `experiments/essaybr/` | Avaliação no EssayBR |
| `experiments/falhas/` | mDeBERTa (execução que falhou, não usar como resultado) |
| `experiments/rodada_final/` | Criada pelos notebooks do Colab |
| `experiments/experiment_log.md` | Diário (cita os caminhos antigos) |
| `docs/artigo/` | LaTeX do artigo |
| `docs/notas/` | Anotações de estudo |
| `docs/referencias/` | PDF do artigo original |
| `arquivo/` | Logs antigos, registro dos movimentos e cópias dos textos alterados |

`python -m src.train` continua gravando em `experiments/`.
