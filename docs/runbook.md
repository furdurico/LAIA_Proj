# Runbook: operação das VMs

Como verificar, reiniciar, recuperar e preparar as duas VMs do projeto. As razões de cada escolha estão em [decisions.md](decisions.md).

## Visão geral

| | VM1 · MLflow e treino | VM2 · serving |
| --- | --- | --- |
| IP | 10.17.0.247 | 10.17.0.159 |
| Recursos | 2 vCPU, 4 GiB RAM, 25 GB sistema + 25 GB `/data` | igual |
| Serviços | MLflow :5000 + Postgres (`infra/vm1/compose.yaml`) | `serve-prod` :8080 (leaderboard, `http://10.17.0.159:8080/classify`) e :8000 (Prometheus, monitor, scripts), `serve-staging` 127.0.0.1:8001 só durante o deploy (`infra/vm2/compose.yaml`); monitorização em 127.0.0.1: Prometheus :9090, Pushgateway :9091, Grafana :3000, node-exporter :9100 (`infra/vm2/monitoring/`, D11) |
| Projeto compose | `laia-vm1` | `laia-vm2` (serving), `laia-mon` (monitorização) |
| Runner GitHub | `vm1` (labels `vm1,train`), utilizador `ghrunner` | `vm2` (labels `vm2,deploy`), utilizador `ghrunner` |
| Código | clone em `/srv/laia/repo` (deploy key só de leitura) | pasta do runner: `/home/ghrunner/actions-runner/_work/LAIA_Proj/LAIA_Proj` |
| Dados e estado | `/srv/laia/data` (24 Parquet BTS 2022–2023, 13,6 M voos, 73 MB), `/srv/laia/backups` | `/srv/laia/state`, `/srv/laia/predictions/{prod,staging}`, `/srv/laia/labels` |
| Portas abertas | 22; 5000 só para a VM2 (D9) | 22, 8000 |

`/srv/laia` é um link para `/data/laia`: tudo o que é do projeto fica no disco extra (D10).

## Verificação rápida

```bash
# nas duas VMs
free -h                                      # Swap: 5.5Gi
df -h / /data                                # nenhum acima de 80%
docker info --format '{{.DockerRootDir}}'    # /data/docker
docker ps --format 'table {{.Names}}\t{{.Status}}'
sudo systemctl status actions.runner.* --no-pager | head -5

# VM1
curl -s localhost:5000/health; echo          # OK
docker compose -p laia-vm1 ps                # db e mlflow "healthy"

# VM2
curl -s localhost:8000/health; echo          # 200 com model_version e git_sha
curl -s localhost:8080/health; echo          # a mesma API, pela porta do leaderboard
cat /srv/laia/state/production.image         # imagem em produção
```

Do portátil, a UI do MLflow vê-se por túnel: `ssh -L 5000:localhost:5000 <user>@10.17.0.247` e abrir http://localhost:5000.

## Testar o endpoint de produção

Do portátil, na rede do DEI ou com a VPN da UC (só usa a biblioteca padrão do Python):

```bash
python3 scripts/check_endpoint.py                          # http://10.17.0.159:8000
python3 scripts/check_endpoint.py --batch 1000 --repeats 20
```

Verifica a saúde, 3 voos válidos, a robustez (valores nunca vistos, campos em falta, colunas extra, um registo mau no lote → 200; corpo inválido → 422), a carga (pedidos de 1000 voos) e o `/metrics` no fim. Sai com 1 se alguma verificação falhar.

Resultado a 6 dez, modelo v1 (`git_sha` 8ca6c1e): **17/17**. Pedidos de 1000 voos com mediana de 0,64 s (mín. 0,57 s, máx. 2,35 s) e o contentor não reiniciou.

⚠️ Os pedidos do teste ficam no log de predições de produção e contam para o drift. Correr só quando for preciso, até a API ignorar os pedidos de teste.

## Monitorização (VM2)

Prometheus, Pushgateway, Grafana e node-exporter, todos presos ao `127.0.0.1` da VM2 (D11). Não abrem portas novas.

```bash
# do portátil: Grafana em http://localhost:3000 (admin + password do .env) e Prometheus em http://localhost:9090
ssh -L 3000:localhost:3000 -L 9090:localhost:9090 admin@10.17.0.159
```

**Preparação única na VM2** (antes do primeiro `monitoring-stack`):

```bash
command -v rsync || sudo apt-get install -y rsync
sudo install -d -o ghrunner -g ghrunner /srv/laia/monitoring
sudo install -d -o 65534 -g 65534 /srv/laia/monitoring/pushgateway
sudo -u ghrunner bash -c 'umask 077; printf "GRAFANA_ADMIN_PASSWORD=%s\n" "$(openssl rand -base64 18)" > /srv/laia/monitoring/.env'
sudo cat /srv/laia/monitoring/.env    # guardar a password num gestor de passwords; não a colar no chat nem no Git
```

**Instalar ou atualizar:** Actions → `monitoring-stack` → Run workflow. Corre sozinho quando muda `infra/vm2/monitoring/` na main. Valida as regras com o `promtool`, copia a pasta para `/srv/laia/monitoring/stack`, faz `docker compose up -d` e `/-/reload`, e falha se algum target do Prometheus estiver em baixo.

**Avaliação e alertas:** o workflow `monitor`, lançado pelos timers da VM2 (ver abaixo), corre a avaliação todos os dias às 06:17 UTC (ou à mão, tarefa `evaluate`) e verifica os alertas a cada 30 min, aos minutos 07 e 37 (tarefa `alerts`). Um alerta `critical` ou `warning` abre uma issue `[alerta] <nome>` no GitHub, que se fecha sozinha quando o alerta acaba.

```bash
# na VM2
docker compose -p laia-mon ps
curl -s localhost:9090/api/v1/targets | jq -r '.data.activeTargets[] | "\(.labels.job) \(.health)"'   # api, node, prometheus, pushgateway: up
curl -s localhost:9090/api/v1/alerts | jq '.data.alerts[] | {alert: .labels.alertname, state}'
cat /srv/laia/state/eval.json | jq '{n_predictions, n_labeled, retrain, retrain_reasons}'
# reiniciar a stack (sem mexer na API)
cd /srv/laia/monitoring/stack && docker compose --env-file ../.env restart
```

**Timers do monitor (D12).** Quem lança o `monitor` são dois timers `systemd` na VM2, porque as crons do GitHub não correm de forma fiável. Instalação única, depois de o token existir:

```bash
# no Mac, na pasta do projeto: copiar os ficheiros para a VM2
scp -r infra/vm2/monitor-timer admin@10.17.0.159:/tmp/

# na VM2
cd /tmp/monitor-timer
sudo install -m 755 laia-monitor-dispatch /usr/local/bin/
sudo install -m 644 laia-monitor@.service laia-monitor-alerts.timer laia-monitor-evaluate.timer /etc/systemd/system/
sudo install -d -m 755 /etc/laia
sudo install -m 600 -o ghrunner -g ghrunner /dev/null /etc/laia/github-dispatch.token
sudo nano /etc/laia/github-dispatch.token        # colar o token (só o valor, sem espaços), gravar e sair
sudo systemctl daemon-reload
sudo systemctl start laia-monitor@alerts.service # teste: tem de aparecer um run "monitor" no Actions
journalctl -u laia-monitor@alerts.service -n 5   # "monitor (alerts) lançado"
sudo systemctl enable --now laia-monitor-alerts.timer laia-monitor-evaluate.timer
systemctl list-timers 'laia-*'                   # próximas execuções
```

Renovar o token: gerar outro com as mesmas permissões, repetir o `sudo nano` e correr de novo o teste. Desligar: `sudo systemctl disable --now laia-monitor-alerts.timer laia-monitor-evaluate.timer`.

A password do Grafana só é lida no primeiro arranque. Para a mudar depois: `docker exec -it laia-mon-grafana-1 grafana cli admin reset-admin-password <nova>`.

## Reiniciar serviços

```bash
# VM1: MLflow ou Postgres
cd /srv/laia/repo/infra/vm1
docker compose restart mlflow            # ou: db
docker compose up -d                     # depois de um git pull que mude o compose

# VM2: produção (sem mudar de imagem)
docker compose -p laia-vm2 restart serve-prod

# Runner (qualquer VM; a pasta /home/ghrunner é privada, por isso tudo com sudo)
sudo bash -c 'cd /home/ghrunner/actions-runner && ./svc.sh stop && ./svc.sh start'
```

Regra: o `serve-prod` só muda de imagem pelo workflow `pipeline` ou `deploy`. A exceção é o rollback manual em baixo, em emergência.

## Rollback manual da produção (VM2)

O `scripts/deploy.sh` já faz rollback sozinho quando o smoke test falha. Isto é para quando o problema só aparece depois.

```bash
sudo -iu ghrunner
cd ~/actions-runner/_work/LAIA_Proj/LAIA_Proj
docker images 'ghcr.io/*/laia-serve'                 # as 3 últimas imagens
cat /srv/laia/state/production.image                 # a atual
echo 'ghcr.io/<owner>/laia-serve:sha-XXXXXXX-mN' > /srv/laia/state/production.image
SERVE_IMAGE_PROD=$(cat /srv/laia/state/production.image) \
  docker compose -f infra/vm2/compose.yaml up -d --no-deps --force-recreate serve-prod
bash scripts/smoke_test.sh http://localhost:8000
cp /srv/laia/state/production.image /srv/laia/state/production.last_good
```

Se a imagem já não estiver na VM2, o compose vai buscá-la ao GHCR (precisa de `docker login ghcr.io`). No fim, repor o alias no MLflow para a versão servida (o `N` da tag), na VM1:

```bash
docker run --rm --network host -e MLFLOW_TRACKING_URI=http://10.17.0.247:5000 \
  --entrypoint python laia-train:<sha> -m src.monitoring.promotion_gate promote --version N
```

## Backup e restauro do Postgres (VM1)

O backup corre todos os dias às 03:00 (`crontab -l`) e guarda 14 dias em `/srv/laia/backups`.

```bash
# backup à mão
/srv/laia/repo/infra/vm1/backup.sh
tail /srv/laia/backups/backup.log

# restaurar
cd /srv/laia/repo/infra/vm1
docker compose stop mlflow
gunzip -c /srv/laia/backups/mlflow_AAAA-MM-DD.sql.gz | docker compose exec -T db psql -U mlflow mlflow
docker compose start mlflow
```

O backup cobre os metadados (experiências, runs, registry). Os artefactos (modelos) estão no volume `laia-vm1_mlartifacts`, em `/data/docker/volumes/`.

## Dados BTS (VM1)

Os Parquet de 2022–2023 ficam em `/srv/laia/data` (montados só de leitura em `/data` no treino). São descarregados pelo script de A, dentro da imagem de treino, com o mesmo limite de memória. Demora cerca de 1 h; corre dentro do `tmux` para não parar se o SSH cair.

```bash
tmux new -s dados                       # sair sem parar: Ctrl+B, largar, d · voltar: tmux attach -t dados
cd /srv/laia/repo && git pull
docker build -f docker/train.Dockerfile -t laia-train:dados .
docker run --rm --memory 2g --cpus 2 --user "$(id -u):$(id -g)" \
  -v /srv/laia/data:/app/data/parquet \
  --entrypoint python laia-train:dados -m src.data.download_bts
```

Se parar a meio (por exemplo com `Ctrl+C`), volta-se a correr o mesmo `docker run`: o script salta os meses que já existem. Antes, confirma-se que nenhum ficheiro ficou gravado a meio:

```bash
docker run --rm -v /srv/laia/data:/d --entrypoint python laia-train:dados -c "
import glob, pyarrow.parquet as pq
fs = sorted(glob.glob('/d/*.parquet')); total = 0
for f in fs:
    try: n = pq.ParquetFile(f).metadata.num_rows; total += n; print('OK  ', f[3:], f'{n:,}')
    except Exception as e: print('MAU ', f[3:], e)
print(len(fs), 'ficheiros,', f'{total:,}', 'voos')
"
docker rmi laia-train:dados             # no fim: a imagem temporária já não é precisa
```

Resultado de referência (30 nov): 24 ficheiros, 13 577 024 voos, entre 495 mil (fevereiro) e 603 mil (agosto de 2023) por mês, 73 MB no total. Um ficheiro marcado `MAU` ou um mês muito abaixo dos outros apaga-se e descarrega-se outra vez.

## Firewall

**VM1, porta 5000 (D9):**

```bash
sudo systemctl status laia-firewall --no-pager
sudo iptables -L DOCKER-USER -n --line-numbers   # ACCEPT da VM2 antes do DROP
sudo VM2_IP=<novo> bash /srv/laia/repo/infra/vm1/firewall.sh   # se o IP da VM2 mudar
```

Teste: da VM2, `curl -s --max-time 5 http://10.17.0.247:5000/health` dá `OK`; do portátil, dá timeout.

**ufw:** ativo nas duas VMs, com OpenSSH (e 8000/tcp e 8080/tcp na VM2). As VMs do DEI trazem regras abertas de origem (80, 443, 8080, 8443, 9001–9010). Uma regra aberta só expõe algo se houver um processo a escutar nessa porta. Verificado a 30 nov com `sudo ss -tlnp`: na VM1 só escutam o `sshd` (22), o DNS local (`127.0.0.53` e `127.0.0.54`) e o `docker-proxy` do MLflow (5000); na VM2 só o `sshd` e o DNS local. Repetir depois de instalar serviços novos. O `ufw` não protege as portas publicadas pelo Docker (por isso existem a D9 e o staging em `127.0.0.1`). As VMs não têm IPv6 público (`ip -6 addr show scope global` vazio), por isso o `[::]:5000` não é alcançável de fora.

## Runners

O runner corre como o utilizador `ghrunner` (no grupo `docker`, sem password) e fica em `/home/ghrunner/actions-runner`. No Ubuntu 24.04 essa pasta é **privada**: o `admin` não consegue fazer `cd` lá para dentro, por isso todos os comandos passam por `sudo -u ghrunner -H bash -c '...'` (como `ghrunner`) ou `sudo bash -c '...'` (como root). Não usar `sudo -iu ghrunner` seguido de comandos colados: o resto da colagem perde-se ou corre no utilizador errado.

**1. Preparar (sem token)**

```bash
sudo adduser --disabled-password --gecos "" ghrunner
sudo usermod -aG docker ghrunner
id ghrunner                                          # tem de incluir docker
# VM1: o runner só lê os dados
sudo -u ghrunner ls /srv/laia/data | head -3
# VM2: o runner escreve o estado do deploy
sudo chown -R ghrunner /srv/laia/state
sudo chown -R 10001:10001 /srv/laia/labels   # a API (utilizador 10001) escreve aqui as labels do POST /labels

# descarregar a versão mais recente (colar o bloco inteiro de uma vez)
sudo -u ghrunner -H bash -c '
set -e
mkdir -p ~/actions-runner && cd ~/actions-runner
V=$(curl -s --max-time 20 https://api.github.com/repos/actions/runner/releases/latest | jq -r .tag_name | sed "s/^v//")
echo "versão: $V"
curl -fL --progress-bar -o runner.tgz "https://github.com/actions/runner/releases/download/v$V/actions-runner-linux-x64-$V.tar.gz"
tar xzf runner.tgz && rm runner.tgz
ls
'
sudo /home/ghrunner/actions-runner/bin/installdependencies.sh
sudo -u ghrunner -H bash -c 'cd ~/actions-runner && ./config.sh --version'   # 2.338.2 a 30 nov
```

**2. Registar (com o token de Settings → Actions → Runners → New self-hosted runner, válido 1 h)**

```bash
sudo -u ghrunner -H bash -c 'cd ~/actions-runner && ./config.sh --url https://github.com/furdurico/LAIA_Proj --token <TOKEN> --name vm1 --labels vm1,train --unattended'
# VM2: --name vm2 --labels vm2,deploy
sudo bash -c 'cd /home/ghrunner/actions-runner && ./svc.sh install ghrunner && ./svc.sh start && ./svc.sh status'
```

O `svc.sh` só aparece depois do `config.sh`. O serviço arranca sozinho em cada reboot.

**3. Estado e novo registo**

```bash
sudo bash -c 'cd /home/ghrunner/actions-runner && ./svc.sh status'

# voltar a registar (token novo)
sudo bash -c 'cd /home/ghrunner/actions-runner && ./svc.sh stop && ./svc.sh uninstall'
sudo -u ghrunner -H bash -c 'cd ~/actions-runner && ./config.sh remove --token <TOKEN>'
# depois, o passo 2
```

Os dois runners foram registados a 5 dez e a primeira execução do `pipeline` (workflow_dispatch, 13:55) correu de ponta a ponta: treino na VM1, staging, gate e produção na VM2. Um job parado em "Waiting for a runner" quer dizer que o runner dessa VM não está ligado; ao fim de 24 h o GitHub cancela-o (foi o que aconteceu ao `pipeline` de 3 dez, antes do registo).

## Libertar disco

```bash
df -h / /data
docker system df
docker image prune -af --filter until=168h
docker builder prune -af
sudo journalctl --vacuum-size=200M
```

Os workflows já guardam só as 2 últimas imagens de treino (VM1) e as 3 últimas `laia-serve` (VM2).

## Preparar uma VM nova

Ordem usada na VM2 a 28 nov. A configuração do Docker vem **antes** da instalação, para não haver nada a copiar (D10).

```bash
# 0. Consola do XO: login admin, mudar a password com passwd. Depois por SSH.
df -h /data && grep /data /etc/fstab        # ~25G e monta no arranque

# 1. Sistema
sudo apt update && sudo apt -y upgrade
sudo apt -y install ca-certificates curl git ufw jq rsync tmux
sudo timedatectl set-timezone Europe/Lisbon

# 2. Docker no /data, antes de instalar
sudo mkdir -p /etc/docker /data/docker /data/containerd
echo '{"log-driver":"json-file","log-opts":{"max-size":"10m","max-file":"3"},
 "data-root":"/data/docker"}' | sudo tee /etc/docker/daemon.json
for s in docker containerd; do
  sudo mkdir -p /etc/systemd/system/$s.service.d
  printf '[Unit]\nRequiresMountsFor=/data\n' | sudo tee /etc/systemd/system/$s.service.d/data.conf
done

# 3. Instalar o Docker e mudar o root do containerd
curl -fsSL https://get.docker.com | sudo sh
sudo systemctl stop docker.socket docker containerd
sudo cp /etc/containerd/config.toml /etc/containerd/config.toml.bak
sudo sed -i 's|^#root = .*|root = "/data/containerd"|' /etc/containerd/config.toml
grep -q '^root' /etc/containerd/config.toml || sudo sed -i '1i root = "/data/containerd"' /etc/containerd/config.toml
sudo systemctl daemon-reload && sudo systemctl start containerd docker
sudo usermod -aG docker $USER && newgrp docker

# 4. Verificar
docker run --rm hello-world
docker info | grep 'Docker Root Dir'              # /data/docker
sudo containerd config dump | grep '^root'        # root = '/data/containerd'

# 5. Swap de 4 GB
sudo fallocate -l 4G /data/swapfile && sudo chmod 600 /data/swapfile
sudo mkswap /data/swapfile && sudo swapon /data/swapfile
echo '/data/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# 6. Firewall (OpenSSH primeiro, para não perder o acesso)
sudo ufw allow OpenSSH
sudo ufw allow 8000/tcp                           # só na VM2
sudo ufw allow 8080/tcp                           # só na VM2 (leaderboard)
sudo ufw enable

# 7. Pastas do projeto no disco extra
sudo mkdir -p /data/laia && sudo ln -s /data/laia /srv/laia
sudo mkdir -p /srv/laia/{state,labels,predictions/prod,predictions/staging}   # VM2
sudo chown -R 10001:10001 /srv/laia/predictions /srv/laia/labels   # utilizador da imagem de serving

# 8. sudo reboot e repetir a verificação
```

**Só na VM1: MLflow, firewall e backup** (feito a 30 nov; precisa da deploy key `~/.ssh/laia_deploy` adicionada ao repo, só de leitura)

```bash
ssh -i ~/.ssh/laia_deploy -o IdentitiesOnly=yes -T git@github.com    # "Hi furdurico/LAIA_Proj!"
sudo mkdir -p /data/laia && sudo chown $USER /data/laia
[ -e /srv/laia ] || sudo ln -s /data/laia /srv/laia
GIT_SSH_COMMAND="ssh -i ~/.ssh/laia_deploy -o IdentitiesOnly=yes" \
  git clone git@github.com:furdurico/LAIA_Proj.git /srv/laia/repo
git -C /srv/laia/repo config core.sshCommand "ssh -i ~/.ssh/laia_deploy -o IdentitiesOnly=yes"

cd /srv/laia/repo/infra/vm1
cp .env.example .env
sed -i "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$(openssl rand -hex 24)|" .env && chmod 600 .env
docker compose up -d --build
docker compose ps && curl -s localhost:5000/health; echo   # db e mlflow healthy; OK
docker stats --no-stream                                    # limites 256MiB e 512MiB

sudo ufw allow OpenSSH && sudo ufw enable
sudo cp /srv/laia/repo/infra/vm1/laia-firewall.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now laia-firewall

./backup.sh
(crontab -l 2>/dev/null; echo '0 3 * * * /srv/laia/repo/infra/vm1/backup.sh >> /srv/laia/backups/backup.log 2>&1') | crontab -
```

Valores de referência a 30 nov, sem runs: MLflow 269 MiB / 512 MiB, Postgres 37 MiB / 256 MiB, primeiro backup 4 KB.

Treino medido a 7 dez (`train.yml` da `feat/data-model-baseline`, features de ocupação, `configs/train.yaml`: 20% do treino e 50% da validação): **pico de 1,56 GiB de 2 GiB** no `docker stats` (de 3 em 3 s), CPU a 175–195% (os 2 vCPU), 8,5 min, swap da VM1 a 130 MiB. A A mediu ~1,8 GiB por outro método; o `docker stats` não conta a cache de ficheiros e pode falhar picos curtos. O limite `--memory 2g` mantém-se: sem `--memory-swap`, se passar dos 2 GB o contentor usa swap em vez de ser morto. Para medir de novo:

```bash
while true; do docker stats --no-stream --format '{{.Name}}\t{{.MemUsage}}\t{{.CPUPerc}}' | grep '2GiB'; sleep 3; done | tee ~/treino-memoria.log
# no fim (Ctrl+C): as 3 medições mais altas
sort -t$'\t' -k2 -h ~/treino-memoria.log | tail -3
```

**Numa VM em que o Docker já tem dados** (VM1, 23 nov), em vez dos passos 2 e 3: parar tudo (`sudo systemctl stop docker.socket docker containerd`), copiar com `sudo rsync -aHAX --numeric-ids /var/lib/docker/ /data/docker/` e o mesmo para `/var/lib/containerd/`, aplicar a configuração, arrancar, fazer reboot e só depois apagar as pastas antigas em `/var/lib`.

## Problemas conhecidos

| Sintoma | Causa e solução |
| --- | --- |
| `WARN ... Configuration migrated from version 0` no `containerd config dump` | Aviso sobre o formato do ficheiro; sem efeito |
| `/health` vazio logo depois de um reboot | O MLflow ainda está a arrancar; esperar ~30 s |
| `client_loop: send disconnect: Broken pipe` depois de `sudo reboot` | Normal: o reboot corta o SSH |
| `Permission denied` no SSH à VM2 (9 nov) | Era a password inicial; entrar pela consola do XO e mudar com `passwd` |
| Swap com 5.5Gi em vez de 4Gi | A VM já trazia 1.5 GiB em `/swap.img`; ficam as duas |
| Imagens a encher o disco do sistema apesar do `data-root` | No Docker 29 também é preciso mudar o `root` do containerd (D10) |
| `cd: /home/ghrunner/actions-runner: Permission denied` | No Ubuntu 24.04 as pastas pessoais são privadas; usar `sudo -u ghrunner -H bash -c '...'` ou `sudo bash -c '...'` (ver Runners) |
| Comandos colados a seguir a `ssh`, `sudo -iu` ou `exit` não correm, ou correm na máquina ou no utilizador errados | O comando muda de máquina ou de utilizador e o resto da colagem fica no buffer. Colar um bloco de cada vez e esperar pelo prompt |
| As duas VMs têm o mesmo prompt (`admin@ubuntu24`) | Confirmar sempre com `hostname -I` (`10.17.0.247` é a VM1, `10.17.0.159` a VM2) |
| `curl -sI https://transtats.bts.gov` dá `404` | Normal: a raiz do site não existe. O script usa `/PREZIP/...zip`, que dá `200` |
| Os Parquet BTS ocupam 73 MB e não 1–2 GB | Só 12 colunas, tipos compactos e compressão zstd. Confirmar com a contagem de linhas (ver Dados BTS) |
| `bash: line 1: <token>: No such file or directory` no `config.sh` | O token foi colado com os `< >` do exemplo e o bash leu `<` como redirecionamento. Colar só o valor |
| `404 (Not Found)` em `POST .../actions/runner-registration` | Token inválido: expirou (1 h) ou ficou colado ao argumento seguinte (falta o espaço antes de `--name`). Recarregar a página do GitHub para gerar outro |
| Job do `pipeline` em "Waiting for a runner" e cancelado ao fim de 24 h | Nenhum runner com essas labels ligado. Ver `./svc.sh status` na VM e a página dos runners |
| `monitoring-stack` falha em "Confirmar a preparação da VM2" | Falta a preparação única (pastas e `.env`); ver Monitorização |
| Pushgateway reinicia em ciclo com `permission denied` em `/data/metrics` | `/srv/laia/monitoring/pushgateway` não pertence ao utilizador 65534: `sudo chown 65534:65534 /srv/laia/monitoring/pushgateway` |
| Issue `[alerta] FeatureDrift` aberta com PSI > 1 em `carrier`, `origin`, `dest`, `distance` (7 dez) | Os voos sintéticos do `check_endpoint` (10 rotas, 10 companhias) estão na janela de 7 dias. O alerta está certo, mas o drift não é real: não retreinar. Fecha-se sozinha quando esses ficheiros saem da janela |
| Painéis do modelo vazios no Grafana | Normal antes da primeira avaliação; o macro-F1 só aparece quando há labels em `/srv/laia/labels` que se juntam às predições |
| A avaliação diária não correu e o `monitor` quase não aparece nos runs agendados (8 dez) | Às 06:30 as duas crons coincidiam e o GitHub criou um só run (`alerts`); os `*/30` foram quase todos descartados (o GitHub atrasa ou descarta crons à hora certa e à meia hora). Passaram para `17 6 * * *` e `7,37 * * * *`. Se faltar uma avaliação, correr à mão (tarefa `evaluate`) |
| O leaderboard não chega ao endpoint ("Connection error"), mas o `check_endpoint` pela VPN funciona (8 dez) | A porta 8000 está bloqueada a partir de fora das VMs 10.17.0.x. O `serve-prod` publica também a 8080 (`"8080:8000"`), que é a registada. Confirmar com `sudo tcpdump -ni any tcp port 8080 and host 193.137.203.131` |
| Uma alteração só em `app/` (API) não chega à produção depois do merge | O `pipeline` só corre com mudanças em `src/`, `configs/`, `docker/` ou `requirements.txt`. Lançar à mão o `deploy` com `target=staging` (e `model_version` = versão em produção) e depois `target=production` |
| `POST /labels` live responde 503 (`directory /data/labels does not exist` ou `Permission denied`) | Falta a montagem `/srv/laia/labels:/data/labels` no `serve-prod` ou a pasta não pertence ao 10001: `sudo chown -R 10001:10001 /srv/laia/labels` e voltar a fazer o deploy de produção |
| `laia-monitor@alerts.service` falha com `HTTP 401` ou `403` | Token expirado, mal colado (com espaços ou `< >`) ou sem `Actions: read and write` no `LAIA_Proj`. Gerar outro e substituir `/etc/laia/github-dispatch.token` |
| `Ctrl+C` a meio do download dos dados | Verificar os ficheiros e voltar a correr o mesmo `docker run`; o script salta os meses que já existem |
