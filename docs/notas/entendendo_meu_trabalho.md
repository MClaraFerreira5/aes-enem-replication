# Entendendo o meu trabalho antes de escrever o artigo

Reprodução de: Silveira, Barbosa e Mauá, *A New Benchmark for Automatic Essay Scoring in Portuguese* (PROPOR 2024).
Disciplina: Mineração de Texto. **Entrega: até o início da aula de 07/12 (segunda).**

> Montado a partir do código, notebooks, logs e resultados do repositório, do PDF do artigo e das instruções do projeto. Nenhum modelo foi reexecutado. O que está marcado com **[confirmar]** só você sabe responder.

---

## 0. Resumo em um parágrafo

Reproduzi **um recorte** do artigo: o BERTimbau base com regressão ordinal (CORN), treinado só na Fonte A do AES-ENEM, uma nota por competência (Tabela 4, linha "Ordinal Base", teste completo). Fiz uma primeira execução (1 semente) e depois uma segunda com o treino ajustado (3 sementes + ensemble). Como extensão, apliquei o modelo da primeira execução, sem retreino, ao EssayBR, removendo as redações repetidas. Tentei também o mDeBERTa-v3, mas a execução **falhou**. A avaliação com LLM está **prevista no texto, mas não encontrei código nem resultado**.

---

## 1. O que o artigo fez

**Problema:** prever as notas de redações no formato ENEM. São 5 competências (C1 a C5), cada uma com 0, 40, 80, 120, 160 ou 200. A total vai de 0 a 1000.

**Dados:**
- **Fonte A** (Educação UOL): 386 redações. Cada uma tem a nota do site e a de dois avaliadores especialistas.
- **Fonte B** (Brasil Escola): 3.200 redações, só com a nota do site.

**Experimentos e o que eu fiz de cada um:**

| Experimento do artigo | Onde está | Reproduzi? |
|---|---|---|
| Concordância entre avaliadores humanos | Tabela 1 | Não |
| Classificação x regressão x ordinal | Tabela 2 | Não (só ordinal) |
| BERTimbau base x large | texto da seção 7 | Não (só base) |
| Comparação com Handcrafted e ZeroRule | Figura 3 | Não |
| Pré-treino na Fonte B (MLM e Método B) | Tabelas 3 e 4 | Não |
| **Ordinal Base, teste completo** | **Tabela 4** | **Sim** |
| Teste sem divergência entre anotadores | Tabela 4, direita | Não |

**Atenção:** as instruções pedem os "experimentos principais". O recorte é estreito e precisa ser justificado no artigo (tempo, GPU etc.). **[confirmar o motivo real]**

---

## 2. Como eu fiz a reprodução

### 2.1 Dados (AES-ENEM, `sourceAWithGraders`, Hugging Face)

| Divisão | Artigo | Meu |
|---|---|---|
| Treino | 738 | 758 |
| Validação | 204 | 198 |
| Teste | 213 | 209 |

- São 1.165 instâncias, mas só **395 redações únicas** e 41 temas. Cada anotação conta como uma instância.
- O teste tem só **71 redações únicas**, então os resultados são ruidosos.
- Conferi: nenhum tema nem texto se repete entre treino, validação e teste.
- Usei a divisão oficial publicada pelos autores, que difere um pouco dos números do texto deles.
- Uma linha do treino está na escala antiga (notas 2, total 10), que o artigo diz ter descartado.
- Licença: o cartão do dataset diz `apache-2.0` no cabeçalho e "MIT" no texto. Vale citar a divergência.

### 2.2 Pré-processamento e modelo

- Entrada: só o texto da redação (sem tema nem textos de apoio), truncado em 512 tokens.
- Alvo: nota ÷ 40, ou seja, classes de 0 a 5.
- `neuralmind/bert-base-portuguese-cased` → vetor [CLS] → dropout 0,2 → camada linear com 5 saídas → perda CORN.
- **Um modelo independente por competência.** A total é a soma das cinco previsões.

**Por que CORN:** as notas têm ordem. Em vez de 6 classes soltas, o modelo responde 5 perguntas encadeadas ("é maior que 0?", "maior que 40?" etc.), de modo que errar por muito custa mais que errar por um nível.

### 2.3 Treino: duas configurações

| | Execução 1 (baseline) | Execução 2 (ajustada) | Artigo* |
|---|---|---|---|
| Taxa de aprendizado | 3e-5 | 2e-5 | 1e-4 |
| Batch | 8 | 16 | 16 |
| Máx. de épocas | 15 | 20 | não informado |
| Parada antecipada | val_loss, paciência 2 | **val_qwk**, paciência 4 | QWK, 3 épocas |
| Weight decay | 0,01 | 0,01, exceto bias/LayerNorm | 0,01 |
| Warmup + decaimento linear | não | sim (10%) | não informado |
| Corte de gradiente | não | 1,0 | não informado |
| Sementes | 42 | 42, 43, 44 + ensemble | não informado |
| Código | `src/train.py` | `notebooks_anteriores/bertimbau_module_2.ipynb` | |

\* O artigo cita esses valores ao descrever o ajuste fino **dos modelos pré-treinados na Fonte B**. Não deixa claro se valem para o "Ordinal Base". Nenhuma das minhas execuções usou lr 1e-4.

**Ambiente:** Google Colab com GPU (os notebooks indicam G4 na execução 1 e L4 na execução 2), Python 3.13, torch 2.14.1. **Falta registrar** as demais versões e o tempo de treino.

### 2.4 Métricas

- **QWK:** concordância ordinal. Maior é melhor.
- **RMSE:** erro em pontos. Menor é melhor.
- **DIV:** % com diferença acima de 80 pontos na competência (100 na total). Menor é melhor.
- **ACC:** acerto exato. O artigo reporta e **eu ainda não calculei**.

O código usa o limiar 80 também na total. Como as notas totais são múltiplas de 40 no teste, ">80" e ">100" dão o mesmo resultado (ambos significam 120 ou mais). O número não muda, mas o texto deve explicar.

---

## 3. Resultados da reprodução (teste do AES-ENEM, 209 instâncias)

### QWK por competência

| | Artigo | Execução 1 | Execução 2 (média ± dp) | Execução 2 (ensemble) |
|---|---|---|---|---|
| C1 | 0,29 | 0,344 | 0,412 ± 0,022 | 0,434 |
| C2 | 0,37 | 0,291 | 0,348 ± 0,029 | 0,338 |
| C3 | 0,47 | 0,318 | 0,374 ± 0,045 | 0,384 |
| C4 | 0,29 | 0,292 | 0,367 ± 0,043 | 0,453 |
| C5 | 0,50 | 0,480 | 0,523 ± 0,002 | 0,473 |
| **Média** | **0,384** | **0,345** | **0,405 ± 0,013** | **0,416** |
| Total (0 a 1000) | não reporta | 0,493 | 0,568 ± 0,014 | 0,565 |

### Médias das 5 competências nas outras métricas

| | Artigo | Execução 1 | Execução 2 (média) | Ensemble |
|---|---|---|---|---|
| RMSE | 48,20 | 48,94 | 48,10 | 46,01 |
| DIV | 4,62% | 5,84% | 5,01% | 3,35% |

**Leitura honesta:**
- A execução 1 ficou abaixo do artigo na média, principalmente em C3.
- A execução 2 passa o artigo em QWK médio, mas **não em tudo**: C2 e C3 continuam abaixo.
- Mudei várias coisas ao mesmo tempo, então **não dá para dizer qual ajuste causou a melhora**.
- A execução 1 tem uma semente só. O desvio-padrão da execução 2 é o populacional (`np.std`).
- Com 71 redações únicas, diferenças pequenas podem ser acaso. Não há intervalo de confiança.

---

## 4. Como eu evoluí o trabalho

### 4.1 Ajuste do treino (feito)
É a execução 2. **[confirmar]** Por que mudei? Escolhi os hiperparâmetros olhando só a validação, ou também o teste? Se olhei o teste, isso precisa entrar como limitação.

### 4.2 Dados novos: EssayBR (feito, com o modelo da execução 1)
- 6.577 redações, 151 temas, uma nota por competência.
- **Sobreposição:** 383 redações (5,8%) também estão no AES-ENEM. Foram detectadas por trechos de 8 palavras (mais de 30% do texto) e removidas. Restam **6.194**.
- Teste entre bases (*cross-dataset*): treino no AES-ENEM, teste no EssayBR, **sem retreinar**.

| | QWK | RMSE | DIV |
|---|---|---|---|
| C1 | 0,336 | 29,69 | 0,89% |
| C2 | 0,395 | 36,83 | 1,13% |
| C3 | 0,358 | 37,75 | 1,70% |
| C4 | 0,409 | 37,42 | 2,10% |
| C5 | 0,468 | 47,72 | 4,42% |
| Total | 0,565 | 133,68 | 40,98% |

**Como interpretar** (desvios-padrão tirados do `experiment_log.md`):
- RMSE menor **não** significa modelo melhor no EssayBR: as notas lá são menos dispersas.
- Em C1, C2 e C3 o RMSE é quase igual ao de "sempre responder a média" (em C3 é pior).
- O QWK total (0,565 contra 0,493 no AES-ENEM) não basta para afirmar que generaliza melhor.

**Limitação importante:** o próprio artigo critica o Essay-Br (HTML mal processado, comentários do corretor vazando para o texto, falta de procedência). Eu uso a versão estendida e "limpa", mas **o script que gerou `clean_essay_br.parquet` não está no repositório**. **[confirmar]** De onde veio e o que a limpeza fez? Há ainda `notebooks_anteriores/treinando_essay_br.ipynb`, que, apesar do nome, só avalia; não treina no EssayBR.

### 4.3 Modelo novo: mDeBERTa-v3-base (tentado, falhou)
- QWK 0,000 em tudo e RMSE total de 662.
- O log do notebook mostra `val_loss: nan`. O RMSE é compatível com o modelo prevendo **zero para todas as redações**.
- Causa provável (não testada): instabilidade numérica do DeBERTa-v3 com `16-mixed`. Testar `precision="32-true"`.
- **Não entra no artigo como desempenho do mDeBERTa.** No máximo como dificuldade encontrada.
- A versão do `train.py` com `--model-name`, usada nessa execução, **não está no repositório local**.

### 4.4 LLM (não feito, pelo que encontrei)
`docs/artigo/sections/02-metodologia.tex` ainda tem "[NOME E VERSÃO DA LLM]". **[confirmar]** Foi rodado fora desta pasta? Se não, ou faço agora ou retiro do texto.

---

## 5. Minhas contribuições (o que posso afirmar hoje)

1. Reprodução da configuração Ordinal Base nas 5 competências, com resultado também para a nota total.
2. Protocolo de treino ajustado, com 3 sementes e ensemble.
3. Avaliação entre bases no EssayBR sem ajuste fino.
4. Identificação e remoção da sobreposição entre AES-ENEM e EssayBR.

---

## 6. Corrigir antes de escrever

1. **`experiments/exec1_baseline/baseline_results.md` e o README estão errados na linha "Artigo Original".** C5 QWK 0,4820, total QWK 0,5640, RMSE 172,50 e DIV 48,30% **não aparecem no artigo** (o C5 correto é QWK 0,50, RMSE 51,49, DIV 3,24%; não há total). Uma versão antiga no git também cita um "Large 0,6310" que não está lá. **Não usar esses números.**
2. A metodologia em LaTeX descreve só a execução 1 e anuncia a LLM.
3. O comentário no LaTeX sobre o limiar de 100 pontos pode ser resolvido com a explicação da seção 2.4.
4. Resultados novos e dois notebooks ainda não estão commitados. O link do GitHub vai no artigo.
5. `test_easy.parquet` e `test_hard.parquet` existem, mas o código atual não os gera. **[confirmar]** O que são? Se `test_easy` for o teste sem divergência, dá para reproduzir a outra metade da Tabela 4.

---

## 7. Pendências por prioridade

| Prioridade | Tarefa | Precisa de GPU? |
|---|---|---|
| 1 | Corrigir a tabela com números do artigo | Não |
| 1 | Decidir sobre a LLM e o mDeBERTa | Depende |
| 2 | Calcular ACC (execuções 1 e 2, EssayBR) | Sim, só inferência |
| 2 | Adicionar ZeroRule (classe majoritária do treino) | Não |
| 2 | Avaliar o teste sem divergência | Sim, só inferência |
| 3 | Avaliar a execução 2 no EssayBR | Sim, só inferência |
| 3 | Registrar versões e tempo de treino | Não |

---

## Plano de execução nos novos notebooks (anotado em 05/12/2026)

Vou rodar os notebooks de `notebooks_colab/` **até o passo 05**, incluindo classificação e regressão.
**Situação: planejado.** Marcar cada um depois de rodar e conferir.

| Feito | Notebook | O que acrescenta ao artigo | GPU |
|---|---|---|---|
| [ ] | `00_preparacao` | Ambiente e versões; teste do código | sim |
| [ ] | `01_zerorule` | Comparação com ZeroRule (parte da Figura 3) | não |
| [ ] | `02_acuracia_e_sem_divergencia` | ACC e teste sem divergência (execuções 1 e 2) | sim |
| [ ] | `03_execucao_fiel` | Hiperparâmetros citados no artigo (15 modelos) | sim |
| [ ] | `04_essaybr_modelos_antigos` | Execuções 1 e 2 no EssayBR | sim |
| [ ] | `05_opcional_classificacao_regressao` | Comparação da Tabela 2 (30 modelos) | sim |

Depois do 05, rodar o `06_tabelas_finais` (sem GPU) para gerar as tabelas e o gráfico do artigo.

---

## 8. Mapa para o artigo (SBC, 8 a 12 páginas)

| Seção do artigo | De onde tirar |
|---|---|
| Introdução | seções 0 e 5 |
| Trabalhos relacionados | artigo original + referências recentes (a buscar) |
| Fundamentação | BERTimbau, CORN, QWK (seção 2) |
| Metodologia | seções 2 e 4 |
| Resultados | seções 3 e 4.2 |
| Discussão | "Leitura honesta", limitações, seções 4.3 e 6 |
| Considerações finais | seções 5 e 7 |

---

## 9. Perguntas para eu responder

1. Por que escolhi só o "Ordinal Base"?
2. Por que e como ajustei o treino na execução 2?
3. Por que escolhi o EssayBR? Combinei com o professor? (As instruções pedem isso para mudança de dataset.)
4. De onde veio o `clean_essay_br.parquet`?
5. A LLM vai entrar?
