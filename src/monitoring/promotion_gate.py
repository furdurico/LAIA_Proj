"""Gate de promoção: compara @staging (candidato) com @production no mesmo conjunto com labels.

  # antes do deploy de produção (sai com 1 se reprovar)
  python -m src.monitoring.promotion_gate check --data /data --since 2023-07-01
  # depois do deploy de produção correr bem
  python -m src.monitoring.promotion_gate promote --version 7

Regra: promove se o macro-F1 do candidato não for mais de 0,005 pior que o de produção e o
F1 de severe_delay não cair mais de 0,02. Sem modelo em produção, o candidato passa.
A comparação fica registada como run na experiência `promotion-gate` do MLflow.
"""

import argparse
import sys

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.evaluation import classification_metrics
from src.monitoring.io import read_labels


def _fresh_src():
    for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
        del sys.modules[k]


def _version(client, name, alias):
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def gate(cand, champ, macro_tol=0.005, severe_tol=0.02):
    if champ is None:
        return True, ["sem modelo em produção"]
    reasons = []
    if cand["macro_f1"] < champ["macro_f1"] - macro_tol:
        reasons.append(
            f"macro-F1 {cand['macro_f1']:.4f} < produção {champ['macro_f1']:.4f}" f" - {macro_tol}"
        )
    if cand["f1_severe_delay"] < champ["f1_severe_delay"] - severe_tol:
        reasons.append(
            f"F1 severe_delay {cand['f1_severe_delay']:.4f} < produção "
            f"{champ['f1_severe_delay']:.4f} - {severe_tol}"
        )
    return not reasons, reasons


def check(a):
    client = MlflowClient()
    cand_v = _version(client, a.name, a.candidate)
    if cand_v is None:
        sys.exit(f"Não há versão com o alias {a.candidate}")
    champ_v = _version(client, a.name, a.champion)

    data, _ = read_labels(a.data, since=a.since, max_rows=a.max_rows)
    if a.max_rows and len(data) > a.max_rows:
        data = data.sample(a.max_rows, random_state=42)
    if data.empty:
        sys.exit(f"Sem dados com labels em {a.data}")
    X, y = data.drop(columns="label"), data["label"]

    def score(v):
        _fresh_src()
        model = mlflow.pyfunc.load_model(f"models:/{a.name}/{v.version}")
        return classification_metrics(y, model.predict(X))

    cand = score(cand_v)
    champ = None if champ_v is None or champ_v.version == cand_v.version else score(champ_v)
    ok, reasons = gate(cand, champ, a.macro_tol, a.severe_tol)

    mlflow.set_experiment("promotion-gate")
    with mlflow.start_run(
        run_name=f"v{cand_v.version}-vs-" f"{'none' if champ is None else 'v' + champ_v.version}"
    ):
        mlflow.set_tags(
            {
                "candidate_version": cand_v.version,
                "passed": str(ok),
                "champion_version": champ_v.version if champ_v else "none",
            }
        )
        mlflow.log_params(
            {
                "data": a.data,
                "since": a.since,
                "n": len(y),
                "macro_tol": a.macro_tol,
                "severe_tol": a.severe_tol,
            }
        )
        mlflow.log_metrics({f"candidate_{k}": v for k, v in cand.items()})
        if champ:
            mlflow.log_metrics({f"production_{k}": v for k, v in champ.items()})
        mlflow.log_dict({"passed": ok, "reasons": reasons}, "gate.json")

    print(f"candidato v{cand_v.version}: {cand}")
    print(f"produção: {champ}")
    print("APROVADO" if ok else f"REPROVADO: {'; '.join(reasons)}")
    if not ok:
        sys.exit(1)


def promote(a):
    MlflowClient().set_registered_model_alias(a.name, a.champion, a.version)
    print(f"{a.name}@{a.champion} -> v{a.version}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="flight-delay-classifier")
    ap.add_argument("--candidate", default="staging")
    ap.add_argument("--champion", default="production")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--data", required=True, help="pasta/ficheiro com dados BTS com ARR_DELAY")
    c.add_argument("--since", help="só voos a partir desta data (AAAA-MM-DD)")
    c.add_argument("--max-rows", type=int, default=500_000)
    c.add_argument("--macro-tol", type=float, default=0.005)
    c.add_argument("--severe-tol", type=float, default=0.02)
    p = sub.add_parser("promote")
    p.add_argument("--version", required=True)
    a = ap.parse_args(argv)
    check(a) if a.cmd == "check" else promote(a)


if __name__ == "__main__":
    main()
