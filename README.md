# LAIA_Proj

Pipeline de MLOps para um classificador de atrasos de voos (`flight-delay-classifier`): treina o modelo, regista-o no MLflow e publica-o numa API, com testes e deploy automáticos.

> **Estado:** projeto em fase inicial. O servidor MLflow com Postgres está pronto a correr. O `docker/train.Dockerfile` e o `scripts/fetch_model.py` já existem, mas o treino ainda não corre porque falta o código (`src/`, `configs/`, `requirements.txt`). A API, a VM2 e o CI/CD ainda não estão implementados.

## Como vai funcionar

1. O CI do GitHub corre o lint, os testes, o gitleaks e o build das imagens.
2. O treino corre na VM1 e regista as experiências e o modelo no MLflow.
3. O modelo é copiado para dentro da imagem da API, que é publicada no GHCR.
4. A imagem é instalada primeiro em staging, na VM2 (porta 8001), e passa por smoke tests.
5. Se passar, a mesma imagem vai para produção (porta 8000). Se falhar, o deploy volta à última imagem boa.

As razões de cada escolha estão em [docs/decisions.md](docs/decisions.md).

## O que já existe

| Componente | Onde | Descrição | Estado |
| --- | --- | --- | --- |
| `db` | VM1 | Postgres 16, base de dados do MLflow | Pronto |
| `mlflow` | VM1 | Servidor MLflow e registo de modelos, na porta 5000 | Pronto |
| `train` | VM1 | Treino do modelo (`docker/train.Dockerfile`) | Dockerfile feito; faltam `requirements.txt`, `src/` e `configs/` |
| `fetch_model.py` | VM2 / local | Descarrega uma versão do modelo do registry | Pronto |
| `api` | VM2 | API do modelo, na porta 8000 | Falta `docker/serve.Dockerfile` |
| VM2 | VM2 | `serve-staging` (8001) e `serve-prod` (8000), `deploy.sh` com rollback | Por fazer |
| CI/CD | GitHub | Workflows do GitHub Actions | Por fazer |

## Ficheiros Docker

| Ficheiro | Ambiente | Serviços | Porta | Estado |
| --- | --- | --- | --- | --- |
| [compose.yaml](compose.yaml) | Local | `train` (profile `train`), `api` (profile `api`); inclui a VM1 | 8000 | Feito |
| [infra/vm1/compose.yaml](infra/vm1/compose.yaml) | VM1 | `db`, `mlflow` | 5000 | Feito |
| [infra/vm1/mlflow.Dockerfile](infra/vm1/mlflow.Dockerfile) | VM1 | `mlflow` (`mlflow:v2.22.0` + `psycopg2-binary`) | — | Feito |
| [docker/train.Dockerfile](docker/train.Dockerfile) | VM1 | `train` | — | Faltam os ficheiros que copia |
| `docker/serve.Dockerfile` | VM2 | `api`, `serve-staging`, `serve-prod` | 8000 / 8001 | Por fazer |
| `infra/vm2/compose.yaml` | VM2 | `serve-staging`, `serve-prod` | 8001 / 8000 | Por fazer |

## Uso

É preciso ter o Docker com o Docker Compose v2. Todos os comandos correm a partir da raiz do repositório.

### MLflow (VM1 ou local)

```bash
cp infra/vm1/.env.example infra/vm1/.env   # muda o POSTGRES_PASSWORD
docker compose up -d mlflow                # MLflow em http://localhost:5000
docker compose ps                          # estado e healthchecks
docker compose logs -f mlflow
```

Para correr só a stack da VM1, sem o compose da raiz: `docker compose -f infra/vm1/compose.yaml up -d`.

O `.env` não entra no Git. Antes de usar a stack fora do teu portátil, muda nele o valor de `POSTGRES_PASSWORD`.

### Treino (VM1)

```bash
docker compose run --rm train              # lê ./data, escreve em ./outputs e regista no MLflow
```

Ainda não funciona: o build precisa de `requirements.txt`, `src/` (ponto de entrada `src.train.train`) e `configs/train.yaml`.

### Modelo e API (VM2)

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 python scripts/fetch_model.py --alias staging --out model/
docker compose --profile api up -d --build api
curl -s localhost:8000/health
```

O `fetch_model.py` funciona e aceita `--name` (por omissão `flight-delay-classifier`), `--alias` ou `--version`, e `--out`. Escreve a versão descarregada em `model/VERSION`. Os dois últimos comandos dependem do `docker/serve.Dockerfile`, que ainda não existe.


```bash
uv venv .venv --python 3.11 && source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install -r requirements-dev.txt
uvicorn app.main:app --reload        # docs em http://127.0.0.1:8000/docs
pytest
```

> **A confirmar:** `CRS_DEP_TIME` e `CRS_ARR_TIME` estão em hhmm (ex.: 1430). A API aceita números ou strings numéricas, mas não valida o intervalo 0–2400.

### Parar

```bash
docker compose down        # os dados ficam guardados em volumes do Docker
docker compose down -v     # apaga também os volumes (pgdata, mlartifacts)
```

## Ambiente Python local

Usa Python 3.11. Os ambientes virtuais `.venv/` e `testes/` estão fora do Git e do contexto Docker.

```bash
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements-dev.txt     # ruff, pytest, pytest-cov
uv pip install mlflow==2.22.0              # para correr scripts/fetch_model.py
ruff check .
pytest --cov
```

A versão do cliente `mlflow` tem de coincidir com a do servidor (2.22.0); ver D6 em [docs/decisions.md](docs/decisions.md).

## Estrutura do repositório

```text
.
├── compose.yaml            # stack local completa; inclui infra/vm1/compose.yaml
├── docker/
│   └── train.Dockerfile    # imagem de treino (serve.Dockerfile por fazer)
├── infra/
│   ├── vm1/                # MLflow e Postgres: compose.yaml, mlflow.Dockerfile, .env.example,
│   │                       #   backup.sh, firewall.sh + laia-firewall.service (D9)
│   └── vm2/                # staging e produção (por fazer)
├── scripts/
│   └── fetch_model.py      # descarrega o modelo do registry para model/
├── docs/decisions.md       # decisões técnicas e alternativas rejeitadas
├── docs/runbook.md         # operação das VMs: verificar, reiniciar, rollback, backup, VM nova
├── .github/workflows/      # CI/CD (por fazer)
└── requirements-dev.txt    # ferramentas de desenvolvimento: ruff, pytest, pytest-cov
```


