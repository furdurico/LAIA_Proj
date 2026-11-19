# LAIA_Proj

Pipeline de MLOps para um classificador de atrasos de voos (`flight-delay-classifier`): treina o modelo, regista-o no MLflow e publica-o numa API, com testes e deploy automáticos.

> **Estado:** projeto em fase inicial. Por agora, só o servidor MLflow com Postgres está pronto a correr. O treino, a API e o CI/CD ainda não estão implementados.

## Como vai funcionar

1. O CI do GitHub corre o lint, os testes, o gitleaks e o build das imagens.
2. O treino corre na VM1 e regista as experiências e o modelo no MLflow.
3. O modelo é copiado para dentro da imagem da API, que é publicada no GHCR.
4. A imagem é instalada primeiro em staging, na VM2 (porta 8001), e passa por smoke tests.
5. Se passar, a mesma imagem vai para produção (porta 8000). Se falhar, o deploy volta à última imagem boa.

As razões de cada escolha estão em [docs/decisions.md](docs/decisions.md).

## O que já existe

| Componente | Descrição | Estado |
| --- | --- | --- |
| `db` | Postgres 16, base de dados do MLflow | Configurado |
| `mlflow` | Servidor MLflow e registo de modelos, na porta 5000 | Configurado |
| `train` | Treino do modelo | Falta `docker/train.Dockerfile` |
| `api` | API do modelo, na porta 8000 | Falta `docker/serve.Dockerfile` |
| CI/CD | Workflows do GitHub Actions | Por fazer |
| VM2 | Configuração de staging e produção | Por fazer |

## Uso

É preciso ter o Docker com o Docker Compose v2.

```bash
cp infra/vm1/.env.example infra/vm1/.env
docker compose up -d mlflow            # MLflow em http://localhost:5000
docker compose run --rm train          # treino, regista no MLflow
MLFLOW_TRACKING_URI=http://localhost:5000 python scripts/fetch_model.py --alias staging --out model/
docker compose --profile api up -d --build api
curl -s localhost:8000/health
```

Por agora, só os dois primeiros comandos funcionam. Os restantes dependem de ficheiros que ainda não existem: `docker/train.Dockerfile`, `scripts/fetch_model.py` e `docker/serve.Dockerfile`.

O `.env` não entra no Git. Antes de usar a stack fora do teu portátil, muda nele o valor de `POSTGRES_PASSWORD`.

Para parar, usa `docker compose down`. Os dados ficam guardados em volumes do Docker; `docker compose down -v` apaga-os.

## Estrutura do repositório

```text
.
├── compose.yaml          # stack local completa; inclui infra/vm1/compose.yaml
├── infra/
│   ├── vm1/              # MLflow e Postgres
│   └── vm2/              # staging e produção (por fazer)
├── docs/decisions.md     # decisões técnicas e alternativas rejeitadas
├── scripts/              # scripts do projeto (por fazer)
├── .github/workflows/    # CI/CD (por fazer)
└── requirements-dev.txt  # ferramentas de desenvolvimento: ruff, pytest, pytest-cov
```
