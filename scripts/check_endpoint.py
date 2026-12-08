"""Verifica o endpoint em produção: saúde, robustez e carga (1000 voos por pedido).

Só usa a biblioteca padrão do Python, por isso corre em qualquer máquina sem instalar nada.
Tem de correr dentro da rede do DEI (ou com a VPN da UC), porque a VM2 só é acessível aí.

    python scripts/check_endpoint.py                      # VM2, porta 8000
    python scripts/check_endpoint.py http://localhost:8000 --batch 1000 --repeats 5
    python scripts/check_endpoint.py http://10.17.0.159:8080   # a porta da leaderboard

Sai com código 1 se alguma verificação falhar.
"""

import argparse
import json
import random
import statistics
import sys
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://10.17.0.159:8000"
CLASSES = {"on_time", "moderate_delay", "severe_delay"}

# Pares origem-destino reais com a distância em milhas, para gerar voos plausíveis.
ROUTES = [
    ("JFK", "LAX", 2475),
    ("ATL", "ORD", 606),
    ("DFW", "DEN", 641),
    ("SEA", "SFO", 679),
    ("BOS", "MIA", 1258),
    ("LAS", "PHX", 256),
    ("ORD", "LGA", 733),
    ("DEN", "SLC", 391),
    ("CLT", "MCO", 468),
    ("IAH", "MSP", 1034),
]
CARRIERS = ["AA", "DL", "UA", "WN", "B6", "AS", "NK", "F9", "G4", "HA"]

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def request(base, path, body=None, raw=None, timeout=120):
    """Devolve (status, corpo como texto, segundos)."""
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(base + path, data=data, method="POST" if data else "GET")
    # Not logged nor counted by the API, so these tests never reach the monitoring
    req.add_header("X-Smoke-Test", "check_endpoint")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode(), time.perf_counter() - start
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode(), time.perf_counter() - start


def flight(rng):
    origin, dest, distance = rng.choice(ROUTES)
    if rng.random() < 0.5:
        origin, dest = dest, origin
    dep = rng.randrange(5, 23) * 100 + rng.choice([0, 15, 30, 45])
    arr = (dep // 100 + 1 + distance // 500) % 24 * 100 + dep % 100
    return {
        "FL_DATE": f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "OP_UNIQUE_CARRIER": rng.choice(CARRIERS),
        "ORIGIN": origin,
        "DEST": dest,
        "CRS_DEP_TIME": dep,
        "CRS_ARR_TIME": arr,
        "DISTANCE": distance,
    }


def valid_answer(text, n):
    try:
        out = json.loads(text)["classifications"]
    except (ValueError, KeyError, TypeError):
        return False
    return isinstance(out, list) and len(out) == n and all(c in CLASSES for c in out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?", default=DEFAULT_URL)
    ap.add_argument("--batch", type=int, default=1000, help="voos por pedido no teste de carga")
    ap.add_argument("--repeats", type=int, default=5, help="pedidos no teste de carga")
    args = ap.parse_args()
    base = args.url.rstrip("/")
    rng = random.Random(42)

    print(f"Endpoint: {base}\n")
    try:
        status, text, _ = request(base, "/health", timeout=10)
    except OSError as err:
        print(f"Não foi possível ligar a {base}: {err}")
        print("Estás na rede do DEI ou com a VPN da UC ligada?")
        sys.exit(1)

    print("1. Saúde")
    check("/health responde 200", status == 200, text.strip()[:200])

    print("\n2. Pedidos válidos")
    flights = [flight(rng) for _ in range(3)]
    status, text, _ = request(base, "/classify", {"instances": flights})
    check("3 voos: 200, 3 classes válidas", status == 200 and valid_answer(text, 3), text[:120])

    print("\n3. Robustez")
    unseen = dict(flight(rng), OP_UNIQUE_CARRIER="ZZ", ORIGIN="XXX", DEST="YYY")
    status, text, _ = request(base, "/classify", {"instances": [unseen]})
    check("companhia e aeroportos nunca vistos: 200", status == 200 and valid_answer(text, 1))

    partial = [{"FL_DATE": "2025-05-15"}, {}, {"DISTANCE": "abc", "CRS_DEP_TIME": None}]
    status, text, _ = request(base, "/classify", {"instances": partial})
    check("campos em falta ou inválidos: 200", status == 200 and valid_answer(text, 3))

    extra = dict(flight(rng), DEP_DELAY=999, ARR_DELAY=999, FOO="bar")
    status, text, _ = request(base, "/classify", {"instances": [extra]})
    check("colunas extra (incl. DEP_DELAY) ignoradas: 200", status == 200 and valid_answer(text, 1))

    mixed = [flight(rng), "não é um voo", flight(rng)]
    status, text, _ = request(base, "/classify", {"instances": mixed})
    check("um registo mau não rejeita o lote: 200", status == 200 and valid_answer(text, 3))

    for name, body, raw in [
        ("lista vazia", {"instances": []}, None),
        ("sem 'instances'", {"data": [flight(rng)]}, None),
        ("'instances' não é lista", {"instances": "x"}, None),
        ("corpo não é JSON", None, b"isto nao e json"),
    ]:
        status, text, _ = request(base, "/classify", body, raw=raw)
        check(f"{name}: 422", status == 422, text[:100])

    print(f"\n4. Carga: {args.repeats} pedidos de {args.batch} voos")
    times = []
    for i in range(args.repeats):
        batch = [flight(rng) for _ in range(args.batch)]
        status, text, secs = request(base, "/classify", {"instances": batch})
        ok = status == 200 and valid_answer(text, args.batch)
        times.append(secs)
        check(f"pedido {i + 1}: 200 e {args.batch} classes", ok, f"{secs:.2f} s")
    print(
        f"   tempo por pedido: mín {min(times):.2f} s · mediana {statistics.median(times):.2f} s"
        f" · máx {max(times):.2f} s"
    )
    counts = {}
    for c in json.loads(text).get("classifications", []) if status == 200 else []:
        counts[c] = counts.get(c, 0) + 1
    print(f"   classes no último pedido: {counts}")

    print("\n5. Saúde depois da carga e métricas")
    status, text, _ = request(base, "/health", timeout=10)
    check("/health continua 200 (o contentor não reiniciou)", status == 200)
    status, text, _ = request(base, "/metrics", timeout=10)
    check("/metrics tem predictions_total", status == 200 and "predictions_total" in text)
    status, text, _ = request(
        base, "/labels", {"request_id": "check-endpoint", "mode": "sandbox", "labels": []}
    )
    check("/labels existe e responde 200", status == 200, text[:100])

    passed = sum(results)
    print(f"\n{passed}/{len(results)} verificações passaram.")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
