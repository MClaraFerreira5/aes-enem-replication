# Notebooks para rodar no Colab

**Antes:** envie a pasta `notebooks_colab` inteira (com o `comum.py`) para dentro de `aes-enem-replication` no Google Drive.
Nos notebooks com GPU: *Ambiente de execução → Alterar o tipo → GPU*.

| Ordem | Notebook | GPU | O que faz |
|---|---|---|---|
| 1 | `00_preparacao` | sim | Confere arquivos, registra versões, testa o código de treino |
| 2 | `01_zerorule` | não | ZeroRule |
| 3 | `02_acuracia_e_sem_divergencia` | sim | ACC e teste sem divergência nas execuções 1 e 2 |
| 4 | `03_execucao_fiel` | sim | Treina 15 modelos com lr 1e-4, batch 16, paciência 3 |
| 5 | `04_essaybr_modelos_antigos` | sim | EssayBR com as execuções 1 e 2 |
| 6 | `05_opcional_classificacao_regressao` | sim | Opcional: treina 30 modelos (Tabela 2) |
| 7 | `06_tabelas_finais` | não | Tabelas, gráfico e comparação com o artigo |

Se faltar tempo: rode 00, 01, 02, 03 e 06.

## Saídas
Tudo vai para `experiments/rodada_final/`. Nada em `checkpoints/` ou nos resultados antigos é alterado.

## Se interromper
Rode o mesmo notebook de novo: o que já foi salvo é pulado. Para refazer do zero, apague os arquivos correspondentes em `experiments/rodada_final/pred/`.

## Ao escrever o artigo
- O QWK da **nota total** usa agora a escala fixa de 0 a 1000. Pode diferir um pouco do valor antigo (0,4925 na execução 1). Use os números desta rodada em todas as tabelas.
- Desvio-padrão é o populacional, sobre as sementes.
- A definição do teste sem divergência é uma interpretação: informe qual das duas foi usada.
- O artigo não especifica máximo de épocas, dropout nem número de sementes. Registre as escolhas.
