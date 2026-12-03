# Decisões técnicas — Infra & CI/CD

Registo das decisões de infraestrutura, com o porquê e as alternativas consideradas.
Formato: contexto → decisão → porquê → alternativas rejeitadas → consequências.

---

## D1 — MLflow com backend Postgres e artefactos servidos pelo próprio servidor

- **Contexto:** o MLflow é usado em simultâneo pelo CI (treino na VM1) e pelos três elementos do grupo.
- **Decisão:** servidor MLflow na VM1 em Docker Compose, com Postgres 16 como backend store e artefactos num volume local servidos em proxy (`--serve-artifacts --artifacts-destination /mlartifacts`).
- **Porquê:** o Postgres suporta escritas concorrentes e tem backups simples com `pg_dump`. Com artefactos em proxy, os clientes só precisam do URL HTTP do servidor, sem credenciais de armazenamento.
- **Alternativas rejeitadas:** SQLite, como no PL5 (bloqueia o ficheiro com escritas concorrentes); MinIO/S3 (mais um serviço e mais credenciais, sem ganho real com duas VMs).
- **Consequências:** backup diário do Postgres por cron; os artefactos ficam no disco da VM1.

## D2 — CI em runners do GitHub; treino e deploy em runners self-hosted

- **Contexto:** o MLflow e a VM2 estão na rede do DEI, onde os runners do GitHub não chegam.
- **Decisão:** lint, testes, gitleaks e build das imagens correm em `ubuntu-latest`. O treino corre no runner self-hosted da VM1 (label `vm1`) e o deploy no da VM2 (label `vm2`).
- **Porquê:** o CI não depende das VMs e funciona desde o primeiro dia. O treino usa a CPU da VM e chega ao MLflow.
- **Alternativas rejeitadas:** tudo em self-hosted (o código de qualquer PR correria nas VMs, o que é um risco de segurança).
- **Consequências:** os runners das VMs só correm em push na `main` ou por `workflow_dispatch`; PRs de forks precisam de aprovação; o runner corre com um utilizador dedicado (`ghrunner`).

## D3 — Deploy feito pelo runner da VM2, sem SSH

- **Contexto:** é preciso atualizar os contentores na VM2 a partir do GitHub Actions.
- **Decisão:** o job de deploy corre no runner instalado na própria VM2 e executa `docker compose` localmente.
- **Porquê:** não há chaves SSH nos segredos do repositório nem portas abertas para entrada. O runner só faz ligações de saída para o GitHub.
- **Alternativas rejeitadas:** SSH a partir de um runner do GitHub (não alcança a rede do DEI e obriga a guardar uma chave privada).
- **Consequências:** se o runner da VM2 estiver em baixo, o deploy fica em espera até ele voltar.

## D4 — O modelo vai dentro da imagem de serving

- **Contexto:** a API tem de servir uma versão concreta do modelo registado.
- **Decisão:** no deploy, o modelo é descarregado do registry e copiado para a imagem (`COPY model/`). A imagem fica com a tag `sha-<commit>-m<versão>` e é publicada no GHCR.
- **Porquê:** a imagem é autocontida e imutável. O rollback é voltar à tag anterior, e a API não depende de o MLflow estar disponível para arrancar.
- **Alternativas rejeitadas:** carregar `models:/...@production` no arranque, como no PL6 (se a VM1 cair, a API não arranca, e a mesma tag pode dar modelos diferentes).
- **Consequências:** cada nova versão do modelo gera uma imagem nova; as imagens antigas são limpas com `docker image prune`.

## D5 — Aliases `staging` e `production` em vez de stages

- **Contexto:** o enunciado pede promoção de Staging para Production no model registry.
- **Decisão:** usar os aliases de registo `staging` e `production` (`set_registered_model_alias`).
- **Porquê:** os stages estão descontinuados desde o MLflow 2.9; os aliases fazem o mesmo papel e são o mecanismo usado no PL6. O alias `production` só muda depois de o deploy de produção correr bem, por isso o registry indica sempre o que está a ser servido.
- **Alternativas rejeitadas:** `transition_model_version_stage` (API descontinuada).
- **Consequências:** os scripts de treino, deploy e promoção referem-se sempre a `models:/flight-delay-classifier@<alias>` ou a uma versão explícita.

## D6 — Versões fixas em tudo

- **Contexto:** a reprodutibilidade é um dos critérios de avaliação.
- **Decisão:** fixar as versões das imagens Docker (por exemplo `postgres:16-alpine` e `ghcr.io/mlflow/mlflow:v<versão>`), dos pacotes Python (`requirements.txt` e `requirements-dev.txt`), do Python (3.11) e das versões major das actions (checkout@v5, setup-python@v6). A configuração do ruff fica num `ruff.toml` próprio.
- **Porquê:** o mesmo commit produz sempre o mesmo ambiente. O PL5 usava `mlflow:latest`, que pode mudar sem aviso. O `ruff.toml` separado evita conflitos com o `pyproject.toml` usado pela Pessoa B.
- **Alternativas rejeitadas:** tags `latest`; configuração do ruff dentro do `pyproject.toml`.
- **Consequências:** as atualizações de versão são feitas de propósito, numa PR. A versão do cliente `mlflow` tem de coincidir com a do servidor.

## D7 — O mesmo Docker Compose em local e nas VMs

- **Contexto:** as VMs podem demorar a chegar, e a configuração manual nos servidores não é reprodutível.
- **Decisão:** os mesmos ficheiros `compose.yaml` correm no portátil e nas VMs; só muda o `.env`, que não entra no Git (há um `.env.example` versionado).
- **Porquê:** tudo é testado localmente antes de ir para as VMs, e uma VM nova é configurada com `git clone` e `docker compose up -d`.
- **Alternativas rejeitadas:** instalar serviços diretamente na VM ou configurá-los à mão.
- **Consequências:** os segredos (passwords do Postgres e do Grafana) existem só nos `.env` das VMs.

## D8 — Dois contentores na VM2: staging e produção

- **Contexto:** o endpoint registado é avaliado continuamente e não pode falhar a cada deploy.
- **Decisão:** `serve-staging` (porta 8001) recebe primeiro cada imagem nova e passa smoke tests. Depois, `serve-prod` (porta 8000) recebe exatamente a mesma imagem, sem novo build. Se o smoke test falhar, o `deploy.sh` volta à última imagem boa.
- **Porquê:** "build once, deploy many": o que chega a produção é o que foi testado. O endpoint avaliado só muda depois de a imagem ser validada.
- **Alternativas rejeitadas:** um só contentor (cada deploy arriscaria o endpoint registado).
- **Consequências:** gasta mais memória na VM2 (limites definidos no compose). Na fase 2, a promoção para produção passa também por um gate de métricas e por aprovação no environment `production` do GitHub.

## D9 — Firewall do MLflow na VM1: filtro na cadeia DOCKER-USER

- **Contexto:** o Docker publica as portas diretamente no iptables, por cima do ufw; uma regra `ufw allow from <VM2>` não fecharia a porta 5000.
- **Decisão:** o compose mantém `5000:5000` e uma regra na cadeia `DOCKER-USER` aceita só a VM2 (10.17.0.159) e a própria VM1; o resto é rejeitado. Do portátil, a UI vê-se por túnel SSH (`ssh -L 5000:localhost:5000`).
- **Porquê:** a VM2 tem de chegar ao MLflow para o `fetch_model.py` no deploy; a `DOCKER-USER` é o sítio que o Docker reserva para regras próprias e não é reescrita quando o Docker reinicia.
- **Alternativas rejeitadas:** publicar só em `127.0.0.1:5000` (obrigava a VM2 a usar túnel); confiar no ufw (não tem efeito nas portas do Docker).
- **Consequências:** a regra está em `infra/vm1/firewall.sh` e é reposta em cada arranque, depois do Docker, pelo `laia-firewall.service` (systemd). Não se usa o `netfilter-persistent`: o `iptables-save` guardaria também as cadeias do próprio Docker, que ficariam desatualizadas no arranque seguinte. O tráfego local da VM1 (treino com `--network host`, túnel SSH) não passa pela `DOCKER-USER` e não é afetado. Se o IP da VM2 mudar: `sudo VM2_IP=<novo> bash infra/vm1/firewall.sh` e atualizar o valor por omissão no script.

## D10 — Docker e containerd no disco extra (`/data`), com swap

- **Contexto:** cada VM tem dois discos de 25 GB e 4 GiB de RAM. No Docker 29, com o image store do containerd (`driver-type: io.containerd.snapshotter.v1`), as imagens e camadas ficam em `/var/lib/containerd` e não em `/var/lib/docker`.
- **Decisão:** `"data-root": "/data/docker"` em `/etc/docker/daemon.json` **e** `root = "/data/containerd"` em `/etc/containerd/config.toml`; logs limitados a 3 ficheiros de 10 MB por contentor; `RequiresMountsFor=/data` nos serviços `docker` e `containerd`; swap de 4 GB em `/data/swapfile`; pastas do projeto em `/data/laia`, com o link `/srv/laia`.
- **Porquê:** as imagens, os volumes e os logs não enchem o disco do sistema. Se o `/data` não montar, o Docker não arranca vazio no disco errado. A swap evita que um pico de memória faça o kernel matar o Postgres ou o MLflow.
- **Alternativas rejeitadas:** mudar só o `data-root`, como estava no plano de 20 nov (as imagens continuavam no disco do sistema); manter tudo em `/var/lib`; não ter swap.
- **Consequências:** na VM1 os dados foram copiados com `rsync -aHAX --numeric-ids` com o Docker parado (23 nov); na VM2 a configuração foi feita antes da primeira imagem, sem cópia (28 nov). Confirmado nas duas com `docker info`, `containerd config dump` e um reboot. A swap total é 5.5 GiB, porque as VMs já traziam 1.5 GiB em `/swap.img`. Comandos no [runbook](runbook.md#preparar-uma-vm-nova).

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
