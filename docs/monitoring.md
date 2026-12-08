# Monitorização do modelo e drift

Código em `src/monitoring/`. Corre na VM2 todos os dias (`monitor.yml`) e antes de cada promoção para produção (gate).

## 0. Onde corre

| Peça | Onde | Ficheiro |
| --- | --- | --- |
| Métricas da API (pedidos, latência, memória, `predictions_total`) | Prometheus da VM2, a cada 15 s | `infra/vm2/monitoring/prometheus/prometheus.yml` |
| Avaliação diária (drift e desempenho) | runner `vm2`, 06:17 UTC (timer `laia-monitor-evaluate`, D12) → Pushgateway | `.github/workflows/monitor.yml` (tarefa `evaluate`) |
| Regras de alerta | Prometheus da VM2 | `infra/vm2/monitoring/prometheus/alerts.yml` |
| Alertas → issues `[alerta]` no GitHub | runner `vm2`, a cada 30 min (:07 e :37, timer `laia-monitor-alerts`, D12) | `.github/workflows/monitor.yml` (tarefa `alerts`) |
| Dashboard | Grafana da VM2 (túnel SSH, porta 3000) | `infra/vm2/monitoring/grafana/dashboards/laia.json` |
| Retreino | o `monitor.yml` lança o `pipeline` quando `retrain` é `true` | idem |

A avaliação usa as predições dos últimos 7 dias (os ficheiros `YYYY-MM-DD.jsonl`) e a referência da versão que está em produção, guardada em `/srv/laia/state/reference-v<versão>.json`. Instalação e comandos: [runbook](runbook.md#monitorização-vm2); decisão: D11.


## 1. O que a API tem de guardar (log de predições)

Cada registo classificado em produção é escrito em `/data/predictions` (volume `/srv/laia/predictions/prod` na VM2). Pode ser `.jsonl`, `.parquet` ou `.csv`, um ficheiro por dia ou por lote. Cada linha tem:

| Coluna | Obrigatória | Conteúdo |
| --- | --- | --- |
| `FL_DATE`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`, `CRS_DEP_TIME`, `CRS_ARR_TIME`, `DISTANCE` | sim | o registo tal como chegou no pedido |
| `prediction` | sim | a classe devolvida |
| `ts` | não | instante do pedido (ISO 8601) |
| `model_version` | não | versão do modelo servido (de `model/VERSION`) |

Exemplo de uma linha `.jsonl`:

```json
{"FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX", "CRS_DEP_TIME": 1430, "CRS_ARR_TIME": 1810, "DISTANCE": 2475, "prediction": "on_time", "ts": "2025-05-15T10:03:11Z", "model_version": "7"}
```

## 2. Labels

A leaderboard envia as labels para o `POST /labels` da API, com o `request_id` do pedido. A API junta-as às colunas e à predição desse pedido e escreve-as em `/srv/laia/labels/` (`YYYY-MM-DD.jsonl`, com `label`, `ARR_DELAY`, `prediction`, `request_id`, `mode` e `idx`). O tráfego `sandbox` (janeiro de 2024) fica em `/srv/laia/predictions/prod/sandbox/`, fora da avaliação.

Labels de outras origens também podem ir para `/srv/laia/labels/` (CSV ou Parquet com as colunas BTS e `ARR_DELAY`). Os voos cancelados ou desviados são excluídos, e a classe calcula-se com os mesmos limites do treino (`src.config.delay_to_label`).

As predições juntam-se às labels pelo voo programado: `FL_DATE`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST` e `CRS_DEP_TIME`. O número do voo não entra porque a API não o recebe. Se dois voos partilharem a mesma chave, são descartados em vez de arriscar juntar a label errada.

## 3. Avaliação diária (`python -m src.monitoring.evaluate`)

```bash
python -m src.monitoring.evaluate \
  --predictions /srv/laia/predictions/prod --labels /srv/laia/labels \
  --reference /srv/laia/state/reference_stats.json \
  --pushgateway localhost:9091 --out /srv/laia/state/eval.json
```

| Sinal | Precisa de labels? | Como |
| --- | --- | --- |
| Drift das entradas | não | PSI de cada feature face ao treino. Os bins numéricos são os decis do treino e as categóricas usam as 30 mais frequentes + "outras" |
| Drift das predições | não | PSI da proporção de classes previstas face à validação |
| Desempenho global | sim | macro-F1 e F1 por classe |
| Desempenho por subgrupo | sim | macro-F1 e nº de voos por `OP_UNIQUE_CARRIER` e por `ORIGIN` |

A distribuição de referência é calculada no treino e guardada no run do modelo (`reference/reference_stats.json`). Se o ficheiro de `--reference` não existir, o script vai buscá-la ao MLflow, ao run da versão `@production`.

### Métricas publicadas (Pushgateway, `job="model_eval"`)

`model_macro_f1{scope="global"}`, `model_f1{class}`, `model_macro_f1_by_carrier{carrier}`, `model_macro_f1_by_origin{origin}`, `model_eval_samples_by_carrier{carrier}`, `model_eval_samples_by_origin{origin}`, `model_eval_samples`, `model_eval_predictions`, `feature_psi{feature}`, `prediction_psi`, `labels_last_update_timestamp_seconds`, `model_eval_last_run_timestamp_seconds`.

### Decisão de retreino (`retrain` no `eval.json`)

Há retreino quando acontece pelo menos uma destas condições:

- o macro-F1 global fica mais de 0,05 abaixo do macro-F1 de validação do modelo;
- o PSI de alguma feature passa de 0,25, com duas exceções: o drift só é avaliado com pelo menos 5000 predições na janela (`--min-drift-predictions`), e as features sazonais `month` e `holiday_dist` não contam. O leaderboard envia os voos por ordem temporal, e uma janela de poucos dias tem sempre PSI alto no mês, nas horas e na distância aos feriados face aos 18 meses de treino. A 8 dez, um único pedido live (1000 voos) deu PSI 8,4 no `month` sem haver drift real. Estas features continuam a ser publicadas e aparecem no Grafana. O alerta FeatureDrift (e o PredictionDrift) usa as mesmas regras.

Há no máximo um retreino a cada 7 dias (`--cooldown-days`), para uma ronda com drift não disparar treinos em cadeia. Os subgrupos degradados (macro-F1 0,10 abaixo do global, com pelo menos 200 voos) aparecem em `degraded_groups` e geram alerta, mas sozinhos não disparam retreino. Uma companhia pode piorar por razões que um retreino com os mesmos dados não resolve.

## 4. Gate de promoção (`python -m src.monitoring.promotion_gate`)

```bash
# antes do deploy de produção; sai com 1 se reprovar
python -m src.monitoring.promotion_gate check --data /data --since 2023-07-01
# depois do deploy de produção correr bem
python -m src.monitoring.promotion_gate promote --version <versão>
```

O gate avalia `@staging` e `@production` nos mesmos dados com labels: o hold-out temporal (a partir de `--since`) ou a última ronda (`--data /srv/laia/labels`). Promove se as duas condições se cumprirem:

- o macro-F1 do candidato não é mais de 0,005 pior;
- o F1 de `severe_delay` não cai mais de 0,02.

Se ainda não houver modelo em produção, o candidato passa. Cada decisão fica como run na experiência `promotion-gate` do MLflow.
