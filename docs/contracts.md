# Contratos entre treino, API e infraestrutura

Interfaces que o código de cada pessoa tem de respeitar para o pipeline funcionar de ponta a ponta:
**push na `main` → CI → treino na VM1 → registo no MLflow → imagem com o modelo → deploy na VM2 → `/classify` responde**.

| Papel | Frente | Código |
| --- | --- | --- |
| Pessoa A | Dados e treino | `src/`, `configs/`, `tests/` do treino |
| Pessoa B | API de inferência | `app/`, `docker/serve.Dockerfile`, `tests/` da API |
| Pessoa C | Infra e CI/CD | `infra/`, `.github/workflows/`, `scripts/`, `docker/train.Dockerfile` |

Este ficheiro só muda por PR aprovada pelas três pessoas. As decisões de infraestrutura estão em [decisions.md](decisions.md).

---

## 1. Contrato comum (fixado pelo enunciado)

| O quê | Valor |
| --- | --- |
| Classes | `on_time` (atraso à chegada < 15 min), `moderate_delay` (≥ 15 e < 60 min), `severe_delay` (≥ 60 min) |
| Dados de desenvolvimento | BTS 2022 e 2023, só voos não cancelados, não desviados e com `ARR_DELAY` válido |
| Features permitidas | Só informação conhecida **antes da partida programada** (ver `src/config.py`: `ALLOWED` e `FORBIDDEN`) |
| Nomes das colunas | Os nomes originais do BTS (`FL_DATE`, `OP_UNIQUE_CARRIER`, `ORIGIN`, ...) no treino, no modelo e na API |
| Pedido | `POST /classify` com `{"instances": [ {registo}, ... ]}` |
| Resposta | `{"classifications": ["on_time", ...]}`: uma classe por registo, **pela mesma ordem** |
| Robustez | Pedidos mal formados dão erro com mensagem útil; categorias nunca vistas não podem partir a inferência |

### Colunas de entrada (fonte única)

O modelo e a API usam **exatamente esta lista**, com estes tipos. Mudar a lista obriga a mudar, na mesma PR, `src/config.py` (A) e `app/columns.py` (B).

| Coluna | Tipo no pedido | Tipo entregue ao modelo | Exemplo |
| --- | --- | --- | --- |
| `FL_DATE` | string ISO `AAAA-MM-DD` | string | `"2025-05-15"` |
| `OP_UNIQUE_CARRIER` | string | string | `"AA"` |
| `ORIGIN` | string | string | `"JFK"` |
| `DEST` | string | string | `"LAX"` |
| `CRS_DEP_TIME` | número hhmm | float64 | `1430` |
| `CRS_ARR_TIME` | número hhmm | float64 | `1810` |
| `DISTANCE` | número (milhas) | float64 | `2475` |

Valores em falta ou inválidos chegam ao modelo como `NaN`/`None` e o modelo tem de devolver na mesma uma classe válida.

> **A decidir nesta PR (ver secção 6, divergência 1):** o treino atual usa também `OP_CARRIER_FL_NUM` e `CRS_ELAPSED_TIME`, que a API não envia.

---

## 2. Pessoa A (treino) ↔ Pessoa C (infra)

| O quê | Valor combinado | Estado |
| --- | --- | --- |
| Comando de treino | `python -m src.train.train --config configs/train.yaml`; código de saída ≠ 0 se falhar | ✅ no código |
| Variáveis lidas | `MLFLOW_TRACKING_URI`, `DATA_DIR` (pasta com os Parquet BTS), `GIT_SHA`, `TRIGGER` | ✅ |
| Dados na VM1 | Parquet 2022–2023 em `/srv/laia/data/`, montados só de leitura em `/data` | ✅ (30 nov, 24 meses) |
| Imagem | `docker/train.Dockerfile` (escreve C, valida A): `COPY requirements.txt`, `src/`, `configs/` | ✅ existe |
| Nome no registry | `flight-delay-classifier` | ✅ |
| Experiência MLflow | `flight-delay` (runs `baseline-majority` e `hgb`) | ✅ |
| O que o treino deixa | Nova versão registada; alias `staging` **só se** bater a baseline de classe maioritária em macro-F1 | ✅ |
| `outputs/run_info.json` | `run_id`, `model_version`, `macro_f1_val`, `baseline_macro_f1`, `promoted_to_staging` | ✅ |
| Tags no run | `git_sha`, `data_version` (hash dos Parquet), `trigger` (`push` / `workflow_dispatch` / `drift`) | ✅ |
| Métricas no run | `macro_f1_val`, `f1_<classe>`, artefacto `confusion_matrix.json` | ✅ |
| Modelo | `mlflow.sklearn` (carregável como `pyfunc`) com o pipeline completo (features + encoder + classificador), `signature` e `input_example`; `code_paths=["src"]` para a API conseguir importar `FlightFeatures` | ✅ |
| Recursos | Corre com `docker run --memory 2g --cpus 2`: ler só as colunas permitidas, tipos compactos (`category` para companhia e aeroportos) | ✅ pico de 1,56 GiB medido com `docker stats` |
| Treino por push | Amostra (`sample_rows` em `configs/train.yaml`); dados completos só se o pico de memória ficar abaixo de 2 GB | ✅ (`sample_rows: 500000`) |

---

## 3. Pessoa B (API) ↔ Pessoa C (infra)

| O quê | Valor combinado | Estado |
| --- | --- | --- |
| Imagem | `docker/serve.Dockerfile`, com `COPY model/ /app/model/` (o modelo vai dentro da imagem, D4); utilizador não-root com UID 10001; `GIT_SHA` como build arg | ✅ (build e smoke test no CI e no pipeline) |
| Modelo em produção | `MODEL_PATH=/app/model` por omissão; carregado com `mlflow.pyfunc.load_model` no arranque | ✅ |
| Desenvolvimento | `MODEL_URI` (opcional, tem prioridade) carrega do MLflow. Sem modelo, a API arranca mas responde `503`; o modelo falso só existe com `ALLOW_FAKE_MODEL=1` (testes) | ✅ |
| Porta | `8000` dentro do contentor; 1 worker do uvicorn. Na VM2, `serve-prod` publica 8080 (leaderboard) e 8000 | ✅ |
| `GET /health` | `200` só com o modelo carregado; JSON com `model_version` (lido de `model/VERSION`) e `git_sha` (variável `GIT_SHA`); `503` sem modelo | ✅ |
| `POST /classify` | Formato da secção 1; `422` para pedidos mal formados (lista vazia, `instances` em falta, mais de `MAX_BATCH_SIZE` registos); `503` sem modelo; `500` se o modelo devolver algo inválido | ✅ |
| Tamanho do lote | `MAX_BATCH_SIZE` (por omissão 10 000); tem de aguentar 1000 registos num pedido dentro dos limites de recursos | ✅ / teste de carga a 27 nov |
| `GET /metrics` | Formato Prometheus (`prometheus-fastapi-instrumentator`) + contador `predictions_total{class="..."}` | ✅ |
| Log de predições | Escrito em `/data/predictions` (volume da VM2), um `.jsonl` por dia (UTC). Se a pasta não existir ou a escrita falhar, a API regista um aviso e responde na mesma | ✅ |
| `request_id` e `mode` (leaderboard) | Opcionais no `/classify`. Vão para o log de predições; `mode: "sandbox"` vai para `/data/predictions/sandbox/` e não conta no `predictions_total`, por isso fica fora da monitorização | ✅ |
| `POST /labels` | Recebe `request_id`, `mode`, `labels` e `outcomes` da leaderboard. Junta-os ao pedido guardado em `/data/predictions/pending/` e escreve as labels em `/data/labels` (volume `/srv/laia/labels`, o que o `evaluate` lê; o sandbox vai para `/data/predictions/sandbox/labels/`). Responde `200`; `503` se não conseguir gravar, para a leaderboard voltar a tentar. Métricas `labels_received_total{mode,status}` e `labels_batch_macro_f1{mode}` | ✅ (falta o volume na VM2) |
| Pedidos de teste | Com o cabeçalho `X-Smoke-Test`, a API responde mas não regista nem conta o pedido (`smoke_test.sh` e `check_endpoint.py` usam-no) | ✅ |
| Pedido de exemplo | `tests/fixtures/sample_request.json`, usado pelo `scripts/smoke_test.sh` no CI e no deploy | ✅ |
| Modelo falso | `scripts/make_dummy_model.py model/`: cria um pyfunc trivial **com a mesma signature** do modelo real, para o CI construir e testar a imagem sem treino | ✅ |
| Recursos | `serve-prod`: 768 MB, 1 CPU; `serve-staging`: 512 MB, 0,5 CPU (só ligado durante o deploy) | ✅ |

---

## 4. O que a Pessoa C dá em troca

| O quê | Valor |
| --- | --- |
| MLflow | `http://10.17.0.247:5000` (variável `MLFLOW_TRACKING_URI` no GitHub). Do portátil, por túnel: `ssh -L 5000:localhost:5000 <user>@10.17.0.247` |
| Stack local | `docker compose up -d mlflow` (MLflow + Postgres iguais aos da VM1) |
| CI | Cada PR corre `ruff check`, `ruff format --check`, `pytest` e gitleaks, o build das imagens e o smoke test |
| Treino e deploy | Workflows `train.yml` (runner `vm1`) e `deploy.yml` (runner `vm2`) |

---

## 5. Dependências: um só `requirements.txt`

O treino e a API usam **o mesmo `requirements.txt`**. O modelo é um pickle do scikit-learn: se a API carregar com versões diferentes das do treino, pode falhar ou prever de forma diferente (*train-serve skew*). As ferramentas de desenvolvimento ficam no `requirements-dev.txt`, que passa a começar por `-r requirements.txt`.

Em vigor no `requirements.txt` (mais `prometheus-client` e `prometheus-fastapi-instrumentator` para o `/metrics`). Resolve sem conflitos para Python 3.11, com `uv pip compile --python-version 3.11`:

```text
mlflow==2.22.0
scikit-learn==1.9.1
pandas==2.3.3
numpy==2.4.6
pyarrow==19.0.1
PyYAML==6.0.3
SQLAlchemy==2.0.57
fastapi==0.115.6
uvicorn[standard]==0.34.0
pydantic==2.10.4
```

| Pacote | Treino (PR #2) | API (`feat/api-skeleton`) | Proposta |
| --- | --- | --- | --- |
| `pandas` | 2.3.3 | 2.2.3 | **2.3.3** |
| `numpy` | (indireto) | 2.5.4 | **2.4.6**: o 2.5.4 exige Python ≥ 3.12 e o projeto usa 3.11 (D6) |
| `mlflow` | 2.22.0 | — | 2.22.0 (a API precisa dele para carregar o modelo; igual ao servidor) |
| `scikit-learn` | 1.9.1 | — | 1.9.1 (a API precisa da mesma versão do treino) |

---

## 6. Divergências encontradas no código atual

Encontradas a 22 nov ao comparar a PR #2 (treino) com a `feat/api-skeleton` (API). **Estado final: todas resolvidas** antes da integração da API na `main` (PR #8, 3 dez); o `tests/test_contract.py` verifica no CI que o modelo e a API usam as mesmas colunas e tipos.

| # | Divergência | Impacto | Proposta | Quem |
| --- | --- | --- | --- | --- |
| 1 | O treino usa 9 colunas (`ALLOWED` inclui `OP_CARRIER_FL_NUM` e `CRS_ELAPSED_TIME`); a API envia 7 | A `signature` do modelo exige as 9 e o `pyfunc` rejeita o pedido da API | O modelo passa a usar só as 7 colunas da secção 1 (as features atuais não usam as outras duas). Se A quiser mantê-las, B junta-as a `app/columns.py` | A + B |
| 2 | Tipos: no treino, `CRS_DEP_TIME`/`CRS_ARR_TIME` são `int64` e `FL_DATE` fica com o tipo do Parquet; a API envia `float64` e `datetime64` | A validação da `signature` do MLflow pode recusar `float64` numa coluna `int64` | Treino e API usam os tipos da secção 1 (horas e distância em `float64`, data em string) | A + B |
| 3 | Dois `requirements.txt` diferentes; `numpy==2.5.4` não instala em Python 3.11 | A imagem da API não instala, e há risco de *train-serve skew* | Ficheiro único da secção 5 | A + B |
| 4 | A API usa `MODEL_URI` e cai no modelo falso se não houver nenhum; o deploy usa `MODEL_PATH=/app/model` | Em produção, a API poderia servir o modelo falso sem ninguém reparar | Ler `MODEL_PATH` primeiro; o modelo falso só em testes | B |
| 5 | `/health` devolve `model: "fake"`, mas não `model_version` nem `git_sha` | Não se consegue confirmar que versão está a ser servida | Ler `model/VERSION` (escrito pelo `fetch_model.py`) e `GIT_SHA` | B |
| 6 | `tests/contract_check.py` não começa por `test_` e usa `sqlite:///mlflow.db` | O pytest não o corre no CI | Passar a `tests/test_contract.py` com o modelo falso, ou mover para `scripts/` como verificação manual | A |
| 7 | Falta `tests/fixtures/sample_request.json` e `scripts/make_dummy_model.py` | O job `build-images` do CI e o smoke test do deploy não correm | B cria os dois ficheiros | B |

---

## Aprovação

- [ ] Pessoa A (treino)
- [ ] Pessoa B (API)
- [ ] Pessoa C (infra)
