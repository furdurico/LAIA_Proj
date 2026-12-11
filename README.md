# LAIA_Proj

Pipeline de MLOps de ponta a ponta para um classificador da gravidade do atraso de voos (`flight-delay-classifier`, dados BTS). Um merge na `main` testa o código, treina o modelo, compara-o com o que está em produção, faz o deploy (staging e depois produção) e vigia o modelo em produção, com alertas e retreino automáticos.

> **Estado (11 dez 2026):** o sistema está completo e em produção. O modelo v3 serve o leaderboard da disciplina (equipa **Group 16**). Macro-F1 de 0,377 na validação e 0,361 nos dados reais do leaderboard (67 mil voos com label).

## Classes

| Classe | Atraso à chegada |
| --- | --- |
| `on_time` | < 15 min |
| `moderate_delay` | ≥ 15 e < 60 min |
| `severe_delay` | ≥ 60 min |

A métrica é o macro-F1. O contrato completo (colunas, tipos, formato dos pedidos) está em [docs/contracts.md](docs/contracts.md).

## Arquitetura

| Onde | O que corre |
| --- | --- |
| **GitHub** | Código, PRs, GitHub Actions (CI/CD), imagens no GHCR e alertas como issues |
| **VM1** (`10.17.0.247`) | MLflow 2.22 com Postgres 16 (experiências e registo de modelos), dados BTS 2022–2023, treino, runner `vm1` |
| **VM2** (`10.17.0.159`) | API em produção (`serve-prod`, portas 8080 e 8000) e staging (`127.0.0.1:8001`); monitorização (Prometheus, Pushgateway, Grafana, node-exporter); timers do monitor; runner `vm2` |

Os runners *self-hosted* fazem o trabalho localmente em cada VM: não há chaves SSH no GitHub (D3). O MLflow só aceita ligações da VM2 (D9).

### Ciclo de vida de um modelo

1. **CI** ([ci.yml](.github/workflows/ci.yml)), em cada PR e push: `ruff`, `pytest`, gitleaks, build da imagem de serving com um modelo falso e smoke test.
2. **Pipeline** ([pipeline.yml](.github/workflows/pipeline.yml)): arranca num merge que muda `src/`, `configs/`, `docker/` ou `requirements.txt`, ou à mão.
   - **Treino** ([train.yml](.github/workflows/train.yml), VM1): treina e regista no MLflow; o alias `@staging` só é dado se o modelo bater a baseline de classe maioritária.
   - **Staging** ([deploy.yml](.github/workflows/deploy.yml), VM2): imagem `ghcr.io/furdurico/laia-serve:sha-<commit>-m<versão>` com o modelo lá dentro (D4), smoke test e rollback automático se falhar ([scripts/deploy.sh](scripts/deploy.sh)).
   - **Gate de promoção** (VM1): compara `@staging` com `@production` nos mesmos dados com label; reprova se o macro-F1 piorar mais de 0,005 ou o F1 de `severe_delay` cair mais de 0,02.
   - **Produção** (VM2): a **mesma imagem** que passou no staging; no fim, o alias `@production` no MLflow.
3. **Monitorização** ([monitor.yml](.github/workflows/monitor.yml)), lançada por timers systemd na VM2 (D12):
   - **diária (06:17 UTC):** drift (PSI) das features e das predições face ao treino, macro-F1 com as labels do leaderboard (global, por companhia e por aeroporto) e decisão de retreino, com cooldown de 7 dias;
   - **a cada 30 min (:07 e :37):** os alertas ativos no Prometheus abrem, comentam e fecham issues `[alerta] <nome>`.
4. **Stack de monitorização** ([monitoring-stack.yml](.github/workflows/monitoring-stack.yml)): instala e atualiza o Prometheus, o Grafana e as 14 regras de alerta na VM2.

As razões de cada escolha estão em [docs/decisions.md](docs/decisions.md) (D1–D12).

## API

| Endpoint | Descrição |
| --- | --- |
| `POST /classify` | Recebe `{"instances": [...]}` e devolve uma classe por voo (até 10 000 por pedido) |
| `POST /labels` | Recebe do leaderboard os resultados reais (`request_id`, `mode`, `labels`, `outcomes`) |
| `GET /health` | Estado, versão do modelo e `git_sha` |
| `GET /metrics` | Métricas Prometheus (pedidos, latência, classes previstas) |

Endpoint registado no leaderboard: `http://10.17.0.159:8080/classify`. Os pedidos com o cabeçalho `X-Smoke-Test` não entram no log de predições.

## Resultados

| Indicador | Valor |
| --- | --- |
| Macro-F1 na validação (v3) | 0,377 (baseline: 0,298) |
| Macro-F1 real no leaderboard (11 dez) | 0,361, com 66 972 voos com label |
| Do merge ao modelo novo em produção | ~10 min, sem intervenção |
| Teste ao endpoint ([scripts/check_endpoint.py](scripts/check_endpoint.py)) | 22/22; 0,26 s por 1000 voos |
| Pico de memória do treino | 1,56 GiB (limite 2 GB) |

## Estrutura do repositório

```text
.
├── app/                    # API FastAPI (/classify, /labels, /health, /metrics)
├── src/
│   ├── config.py           # colunas, tipos e classes (partilhado entre treino e API)
│   ├── features.py         # features do modelo
│   ├── data/               # download dos dados BTS e conversão para Parquet
│   ├── train/train.py      # treino e registo no MLflow
│   └── monitoring/         # avaliação diária, drift (PSI) e gate de promoção
├── configs/                # train.yaml (amostra) e train_full.yaml
├── docker/                 # train.Dockerfile e serve.Dockerfile
├── infra/
│   ├── vm1/                # MLflow + Postgres, backup, firewall do MLflow (D9)
│   └── vm2/                # compose do serving, stack de monitorização, timers do monitor (D12)
├── scripts/                # deploy.sh, smoke_test.sh, fetch_model.py, check_endpoint.py, ...
├── tests/                  # testes da API, do treino, dos contratos e da monitorização
├── docs/                   # contratos, decisões, modelo, monitorização e runbook
└── .github/workflows/      # ci, pipeline, train, deploy, monitor, monitoring-stack
```

## Desenvolvimento local

Usa Python 3.11 e Docker com o Compose v2. Todos os comandos correm a partir da raiz do repositório.

```bash
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest
```

API com o modelo falso dos testes:

```bash
ALLOW_FAKE_MODEL=1 uvicorn app.main:app --reload    # docs em http://127.0.0.1:8000/docs
```

MLflow local, igual ao da VM1:

```bash
cp infra/vm1/.env.example infra/vm1/.env   # muda o POSTGRES_PASSWORD
docker compose up -d mlflow                # http://localhost:5000
```

O cliente `mlflow` tem de ter a mesma versão do servidor (2.22.0, D6). Os `.env` não entram no Git, e o gitleaks no CI impede segredos no repositório.

## Documentação

| Documento | Conteúdo |
| --- | --- |
| [docs/contracts.md](docs/contracts.md) | Interfaces entre treino, API e infraestrutura |
| [docs/decisions.md](docs/decisions.md) | Decisões técnicas D1–D12 e alternativas rejeitadas |
| [docs/model.md](docs/model.md) | Dados, features, divisão temporal e resultados do modelo |
| [docs/monitoring.md](docs/monitoring.md) | Log de predições, labels, avaliação diária e gate de promoção |
| [docs/runbook.md](docs/runbook.md) | Operação: verificar, testar, reiniciar, rollback, backup, runners, timers e problemas conhecidos |

## Equipa

| Papel | Frente |
| --- | --- |
| Pessoa A (ana23guerra) | Dados e modelo |
| Pessoa B (furdurico) | API de inferência |
| Pessoa C (BrunoSebastiao665) | Infraestrutura, CI/CD e monitorização |
