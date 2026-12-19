# lgpd-rag

[![ci](https://github.com/Rafaelcarvalho320/lgpd-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Rafaelcarvalho320/lgpd-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Perguntas em português comum, respostas com o artigo da LGPD que as sustenta. É um RAG pequeno em que **a busca é medida, a citação é conferida e "não sei" é uma resposta possível**.

*[English summary below](#english-summary).*

> Projeto de estudo. Não é aconselhamento jurídico.

## O problema

Montar um RAG que responde bem a três perguntas de demonstração leva uma tarde. Saber se ele acerta as outras é a parte difícil, e quase nenhum projeto mostra esse número.

Aqui o número vem primeiro, inclusive quando não é bonito.

## O que é medido

60 perguntas escritas à mão, com o artigo certo anotado. 24 (`dev`) serviram para tomar decisões e 36 (`test`) só para medir. `Hit@5` é a fração de perguntas em que um artigo correto aparece entre os cinco primeiros trechos.

Resultado no `test` (28 perguntas que a lei responde):

| Busca | Hit@1 | Hit@5 (IC 95%) | MRR |
| --- | --- | --- | --- |
| BM25 (palavras) | 29% | 57% (39%–75%) | 0,41 |
| Vetorial (significado) | 43% | 61% (43%–79%) | 0,53 |
| Híbrida (RRF das duas) | 32% | 68% (50%–86%) | 0,47 |
| **Vetorial, um trecho por artigo (em uso)** | **43%** | **75% (61%–89%)** | **0,55** |

Sobre saber parar: o sistema responde a 89% das perguntas que a lei cobre e recusa 88% das que ela não cobre ("como renovar a carteira de motorista?").

**Como ler isso:** uma em cada quatro perguntas ainda não encontra o artigo certo, e os intervalos são largos porque são poucas perguntas. A diferença entre a última linha e a híbrida no `test` não é conclusiva.

## Como funciona

```
pergunta ─▶ vetor (modelo local) ─▶ parecida com algo na lei? ──não──▶ "não encontrei"
                                              │ sim
                                              ▼
                              5 trechos, no máximo um por artigo
                                              │
                          ┌───────────────────┴───────────────────┐
                          ▼                                       ▼
                  mostra os trechos                   Claude escreve e cita (opcional)
                                                                  │
                                                                  ▼
                                                  cada citação é procurada no trecho
```

- **Corpus:** texto atualizado da lei no [site da Câmara](https://www2.camara.leg.br/legin/fed/lei/2018/lei-13709-14-agosto-2018-787077-normaatualizada-pl.html), com alterações até a Lei nº 15.352/2026. São 246 trechos de 72 artigos.
- **Modelo de vetores:** `paraphrase-multilingual-MiniLM-L12-v2`, em ONNX, na CPU. Cerca de 220 MB, baixados na primeira execução.
- **Sem banco vetorial.** São 246 vetores: uma multiplicação de matriz resolve. Um pgvector aqui seria só mais um serviço para manter.

## Rodando localmente

```bash
git clone https://github.com/Rafaelcarvalho320/lgpd-rag && cd lgpd-rag
pip install ".[dev]"

lgpd-rag ask "Quem pode ver os dados do meu filho num aplicativo?"
lgpd-rag eval      # refaz as tabelas acima; não precisa de chave
pytest             # roda sem rede e sem o modelo
```

Para a resposta escrita, instale `".[anthropic]"`, defina `ANTHROPIC_API_KEY` e use `--generate`.

**O que sai da sua máquina:** sem `--generate`, nada. Com ele, a sua pergunta e os trechos da lei vão para a API da Anthropic.

## Decisões que moldaram o código

- **Busca híbrida não foi a melhor.** É a recomendação padrão, e no `dev` ela perdeu para a vetorial sozinha (62% contra 81%). Quem pergunta "um robô negou meu crédito" não usa nenhuma palavra do artigo 20, e o BM25 só acrescenta ruído. Ele continua no projeto como comparação.
- **Um modelo treinado para busca também não ajudou.** O `multilingual-e5-small` ficou abaixo do MiniLM no `dev`.
- **Um artigo longo ocupava o top 5 inteiro.** Limitar a um trecho por artigo foi a mudança que mais rendeu: de 81% para 88% no `dev`, e de 61% para 75% no `test`.
- **Item de lista repete o enunciado.** "II - o titular" não significa nada sem "Para os fins desta Lei, considera-se".
- **Inciso vetado não derruba os vizinhos.** A primeira versão descartava o trecho inteiro quando um único item tinha sido vetado.
- **Citação inventada é erro, não aviso.** Se o texto citado não existir no trecho indicado, a resposta não é exibida.

## Limitações

- Eu escrevi as perguntas e também o sistema. Perguntas de outras pessoas provavelmente dariam números piores.
- A avaliação mede a **busca**. A qualidade do texto escrito com `--generate` não é medida, e essa etapa é testada com um cliente falso, não contra a API real.
- A citação conferida prova que o trecho existe na lei. Não prova que ele sustenta a conclusão.
- Só a lei está no corpus: nada de regulamentos da ANPD nem de jurisprudência.

## English summary

A small RAG over the Brazilian data protection law where retrieval is measured, quotes are verified and "I don't know" is a valid answer. Sixty hand-written questions are split into `dev` (decisions) and `test` (measurement only). The retriever in use reaches 75% Hit@5 on `test` (95% CI 61–89%), declines 88% of off-topic questions, and runs on a local CPU model with no API key. Hybrid search, the usual advice, lost to plain dense retrieval on `dev`, and the numbers are shown. Optional generation uses Claude with citations, and any quote not found in its source passage raises an error.

## Licença

[MIT](LICENSE). O texto da lei é de domínio público (Lei nº 9.610/1998, art. 8º, IV).
