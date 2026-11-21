import argparse
import os
import shutil

import mlflow
from mlflow import MlflowClient

p = argparse.ArgumentParser()
p.add_argument("--name", default="flight-delay-classifier")
p.add_argument("--alias", default="staging")
p.add_argument("--version")
p.add_argument("--out", default="model")
a = p.parse_args()

c = MlflowClient()
if a.version:
    mv = c.get_model_version(a.name, a.version)
else:
    mv = c.get_model_version_by_alias(a.name, a.alias)

shutil.rmtree(a.out, ignore_errors=True)
mlflow.artifacts.download_artifacts(
    artifact_uri=f"models:/{a.name}/{mv.version}", dst_path=a.out
)
with open(os.path.join(a.out, "VERSION"), "w") as f:
    f.write(mv.version)
print(mv.version)
