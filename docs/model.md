# Decisões de dados e modelo (Pessoa A)

Cada decisão tem o motivo e a alternativa que ficou de fora.

## 1. Problema e alvo
- Classificação em 3 classes sobre o atraso à chegada (`ARR_DELAY`): `on_time` (< 15 min), `moderate_delay` (15 a 60 min), `severe_delay` (≥ 60 min).
- 15 min é o limiar oficial do BTS para "atrasado". O corte nos 60 min isola os atrasos graves, que são os que mais custam.
- Voos cancelados, desviados ou sem `ARR_DELAY` são excluídos: não têm alvo.

## 2. Só informação conhecida antes da partida
- O modelo usa 7 colunas (as de `ALLOWED` em `src/config.py`) e o contrato com a API envia exatamente essas.
- Ficam de fora todas as colunas que só existem depois do voo (`DEP_DELAY`, `TAXI_OUT`, causas de atraso, etc.), porque seriam fuga de informação (leakage). `tests/test_no_leakage.py` verifica isto.

## 3. Divisão temporal, não aleatória
- Treino: 2022-01 a 2023-06. Validação: 2023-07 a 2023-12 (`split_date: 2023-07-01`).
- Uma divisão aleatória misturava voos do mesmo dia nos dois conjuntos e dava uma métrica otimista. Em produção prevê-se sempre o futuro.
- A validação apanha o verão e o fim de ano, por isso é mais difícil do que o treino. É propositado.

## 4. Métrica: macro-F1
- As classes são muito desequilibradas (a maioria dos voos chega a tempo). A accuracy premiava um modelo que diz sempre "on_time".
- A macro-F1 dá o mesmo peso às 3 classes.
- Baseline: `DummyClassifier(most_frequent)`, macro-F1 ≈ 0,298. Um modelo só vai para `staging` se bater a baseline.

## 5. Modelo: HistGradientBoostingClassifier
- Lida de forma nativa com NaN e com variáveis categóricas (companhia, origem, destino), sem one-hot. Com ~350 aeroportos, o one-hot era pesado em memória.
- `OrdinalEncoder` com `max_categories=250` (o HGB aceita no máximo 255) e `min_frequency=500`: as categorias raras juntam-se numa só. Categorias nunca vistas na inferência passam a NaN e o modelo não falha.
- `class_weight: balanced`: sem isto o F1 da `severe_delay` era ≈ 0,002 (o modelo ignorava a classe). Com pesos subiu para ≈ 0,19.

## 6. Dados e memória
- Dados: 24 meses do BTS (2022-01 a 2023-12, 13,6 M de voos), descarregados por `src/data/download_bts.py` (repetível, ignora meses já descarregados).
- Guardados em Parquet mensal com tipos compactos. A leitura mensal fez cair a memória (um mês passou de 0,44 GB para 0,06 GB).
- O treino lê mês a mês e amostra no momento da leitura (`sample_frac: 0.2` no treino, `val_sample_frac: 0.5` na validação). Assim cabe no contentor da VM1 (limite de 2 GB) e a amostragem não enviesa o split temporal.
- O `data_version` (hash dos ficheiros e da amostragem) fica registado no MLflow, para cada modelo ser rastreável aos dados.

## 7. Features adicionadas
- `is_weekend`, `holiday_dist` (dias até ao feriado federal dos EUA mais próximo, máx. 7): picos de viagem à volta de feriados.
- `occupancy`: média de voos programados na mesma origem, dia da semana e hora (aproximação da congestão do aeroporto).
- Anti-leakage: a tabela de ocupação só usa datas anteriores ao `split_date`, por isso não vê a validação. Fica guardada dentro do modelo (no pipeline), para a API usar a mesma tabela.
- As features novas vão no fim da lista, para os índices das categóricas não mudarem.
- Sem a tabela (testes) a ocupação é 0 (constante): o HGB rebenta com uma coluna toda NaN.

## 8. Resultados (macro-F1 na validação)
| Versão | Amostra | macro-F1 | baseline |
|---|---|---|---|
| v3 (sem features novas) | 20% / 50% | 0,3745 | 0,2984 |
| dev (sem features novas) | 2% / 5% | 0,3720 | 0,2982 |
| dev (com features novas) | 2% / 5% | 0,3731 | 0,2982 |
| v4 (com features novas) | 20% / 50% | 0,3758 | 0,2984 |

- Com a mesma amostra (20% treino, 50% val): sem features 0,3745, com features 0,3758 (+0,0013; F1 severe 0,189 contra 0,192). O ganho é marginal e vem de uma só semente. O salto da v2 (0,3063) vem do `class_weight: balanced`, não das features.

## 9. Por decidir ou por medir
- Margem do gate de promoção (hoje: bater a baseline). Pode ser mais exigente, por exemplo +0,01.
- Limiares de alerta no monitoring: medir a macro-F1 mês a mês para ver a variação normal, e usar PSI > 0,25 só com um mínimo de amostras.
- Taxa de atraso histórica por companhia ou origem: só com codificação out-of-fold, para não haver fuga de informação.

## 10. Memória medida (treino a 20% / 50%)
- Treino completo com limite de 2 GB (`--memory=2g --memory-swap=2g`): terminou sem ser morto, pico de ≈ 1810 MiB (medido de 2 em 2 s com `docker stats`), 1,6 min.
- Reprodutível: duas corridas com a mesma semente deram o mesmo macro-F1 (0,3758).
- A folga é pequena (≈ 12%). Opções: reduzir `val_sample_frac` ou subir o limite da VM1.
