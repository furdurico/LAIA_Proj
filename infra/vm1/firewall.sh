#!/usr/bin/env bash
# Firewall do MLflow na VM1 (D9): de fora, só a VM2 chega à porta 5000.
#
# O Docker publica as portas diretamente no iptables, por cima do ufw, por isso a
# regra vai para a cadeia DOCKER-USER (o sítio que o Docker reserva para regras
# próprias e que não reescreve quando reinicia).
#
# O tráfego local da VM1 (treino com --network host, túnel SSH, curl localhost)
# não passa pela cadeia FORWARD e não é afetado.
#
# Idempotente: pode correr várias vezes. No arranque corre pelo laia-firewall.service.
# Uso:  sudo bash infra/vm1/firewall.sh
#       sudo VM2_IP=10.17.0.x bash infra/vm1/firewall.sh   (se o IP da VM2 mudar)
set -euo pipefail

VM2_IP=${VM2_IP:-10.17.0.159}
PORT=${PORT:-5000}

# --ctorigdstport compara a porta ORIGINAL do pedido, antes do NAT do Docker
# (é o que a documentação do Docker recomenda para a DOCKER-USER)
MATCH=(-p tcp -m conntrack --ctorigdstport "$PORT" --ctdir ORIGINAL)

# A cadeia existe sempre que o Docker está a correr; cria-a se ainda não existir
iptables -N DOCKER-USER 2>/dev/null || true

# Apaga as versões antigas destas regras, para não as duplicar
while iptables -D DOCKER-USER "${MATCH[@]}" -j DROP 2>/dev/null; do :; done
while iptables -D DOCKER-USER "${MATCH[@]}" -s "$VM2_IP" -j ACCEPT 2>/dev/null; do :; done

# -I insere no topo: a ordem final é ACCEPT (VM2) e depois DROP (o resto)
iptables -I DOCKER-USER "${MATCH[@]}" -j DROP
iptables -I DOCKER-USER "${MATCH[@]}" -s "$VM2_IP" -j ACCEPT

echo "porta $PORT: só $VM2_IP chega de fora"
iptables -L DOCKER-USER -n --line-numbers
