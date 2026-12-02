# Runbook: operação das VMs

Como verificar, reiniciar, recuperar e preparar as duas VMs do projeto. As razões de cada escolha estão em [decisions.md](decisions.md).

## Visão geral

| | VM1 · MLflow e treino | VM2 · serving |
| --- | --- | --- |
| IP | 10.17.0.247 | 10.17.0.159 |
| Recursos | 2 vCPU, 4 GiB RAM, 25 GB sistema + 25 GB `/data` | igual |
| Serviços | MLflow :5000 + Postgres (`infra/vm1/compose.yaml`) | `serve-prod` :8000, `serve-staging` 127.0.0.1:8001 só durante o deploy (`infra/vm2/compose.yaml`) |
| Projeto compose | `laia-vm1` | `laia-vm2` |
| Runner GitHub | `vm1` (labels `vm1,train`), utilizador `ghrunner` | `vm2` (labels `vm2,deploy`), utilizador `ghrunner` |
| Código | clone em `/srv/laia/repo` (deploy key só de leitura) | pasta do runner: `/home/ghrunner/actions-runner/_work/LAIA_Proj/LAIA_Proj` |
| Dados e estado | `/srv/laia/data` (Parquet BTS), `/srv/laia/backups` | `/srv/laia/state`, `/srv/laia/predictions/{prod,staging}`, `/srv/laia/labels` |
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
cat /srv/laia/state/production.image         # imagem em produção
```

Do portátil, a UI do MLflow vê-se por túnel: `ssh -L 5000:localhost:5000 <user>@10.17.0.247` e abrir http://localhost:5000.

## Reiniciar serviços

```bash
# VM1: MLflow ou Postgres
cd /srv/laia/repo/infra/vm1
docker compose restart mlflow            # ou: db
docker compose up -d                     # depois de um git pull que mude o compose

# VM2: produção (sem mudar de imagem)
docker compose -p laia-vm2 restart serve-prod

# Runner (qualquer VM)
cd /home/ghrunner/actions-runner && sudo ./svc.sh stop && sudo ./svc.sh start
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

## Firewall

**VM1, porta 5000 (D9):**

```bash
sudo systemctl status laia-firewall --no-pager
sudo iptables -L DOCKER-USER -n --line-numbers   # ACCEPT da VM2 antes do DROP
sudo VM2_IP=<novo> bash /srv/laia/repo/infra/vm1/firewall.sh   # se o IP da VM2 mudar
```

Teste: da VM2, `curl -s --max-time 5 http://10.17.0.247:5000/health` dá `OK`; do portátil, dá timeout.

**ufw:** as VMs do DEI trazem regras abertas de origem (80, 443, 8080, 8443, 9001–9010). Uma regra aberta só expõe algo se houver um processo a escutar nessa porta; confirmar com `sudo ss -tlnp`. O `ufw` não protege as portas publicadas pelo Docker (por isso existem a D9 e o staging em `127.0.0.1`).

## Runners

```bash
# estado
cd /home/ghrunner/actions-runner && sudo ./svc.sh status

# voltar a registar (token novo em Settings → Actions → Runners → New self-hosted runner)
sudo ./svc.sh stop && sudo ./svc.sh uninstall
sudo -u ghrunner ./config.sh remove --token <TOKEN>
sudo -u ghrunner ./config.sh --url https://github.com/furdurico/LAIA_Proj --token <TOKEN> \
  --name vm1 --labels vm1,train --unattended          # VM2: --name vm2 --labels vm2,deploy
sudo ./svc.sh install ghrunner && sudo ./svc.sh start
```

Teste: Actions → `runner-check` → Run workflow; os dois jobs ficam verdes.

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
sudo ufw enable

# 7. Pastas do projeto no disco extra
sudo mkdir -p /data/laia && sudo ln -s /data/laia /srv/laia
sudo mkdir -p /srv/laia/{state,labels,predictions/prod,predictions/staging}   # VM2
sudo chown -R 10001:10001 /srv/laia/predictions   # utilizador da imagem de serving

# 8. sudo reboot e repetir a verificação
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
