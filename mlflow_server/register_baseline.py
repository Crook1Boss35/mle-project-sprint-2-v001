"""Восстановить оценку baseline спринта 1 и зарегистрировать обученный Pipeline."""

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from math import sqrt
from pathlib import Path

import joblib
import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


EXPERIMENT_NAME = "real_estate_price_sprint2"
MODEL_NAME = "real_estate_price_sprint2"
RUN_NAME = "baseline_sprint1_80621e4"
SOURCE_COMMIT = "80621e4e31291e37a519dff2e5ecab8ec0ddb4a8"
SOURCE_REPOSITORY = "https://github.com/Crook1Boss35/mle-project-sprint-1-v001"

DATA_PATH = "data/initial_data.csv"
MODEL_PATH = "models/fitted_model.pkl"
METRICS_PATH = "cv_results/cv_res.json"
SOURCE_ARTIFACTS = {
    DATA_PATH: {"md5": "49acc9a17f2532e88e4c2262a60f5613", "size": 17692208, "s3_version_id": "00065D4590494248"},
    MODEL_PATH: {"md5": "1d1496f9b99147caebcce05e8a48582a", "size": 122938, "s3_version_id": "00065D468AA0B0B5"},
    METRICS_PATH: {"md5": "535848139651168f1785a09fa61a3352", "size": 92, "s3_version_id": "00065D468AA0077A"},
}
PARAMS = {
    "target_col": "price",
    "index_col": "flat_id",
    "drop_cols": ["building_id"],
    "categorical_cols": ["building_type_int"],
    "one_hot_drop": "if_binary",
    "test_size": 0.2,
    "random_state": 42,
    "iterations": 100,
    "model_type": "CatBoostRegressor",
}


def validate_artifacts(root):
    for relative_path, expected in SOURCE_ARTIFACTS.items():
        path = root / relative_path
        digest = hashlib.md5()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        if (path.stat().st_size, digest.hexdigest()) != (expected["size"], expected["md5"]):
            raise ValueError(f"Артефакт {relative_path} расходится с dvc.lock спринта 1")


def evaluate(root):
    validate_artifacts(root)
    data = pd.read_csv(root / DATA_PATH, index_col=PARAMS["index_col"])
    pipeline = joblib.load(root / MODEL_PATH)
    features = data.drop(columns=[PARAMS["target_col"], *PARAMS["drop_cols"]])
    target = data[PARAMS["target_col"]]
    if list(features.columns) != list(pipeline.feature_names_in_):
        raise ValueError("Состав или порядок признаков расходится со схемой обученного Pipeline")

    # Для исходного разбиения важен порядок строк в сохранённом CSV.
    _, x_test, _, y_test = train_test_split(
        features, target, test_size=PARAMS["test_size"], random_state=PARAMS["random_state"],
    )
    predictions = pipeline.predict(x_test)
    metrics = {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 3),
        "rmse": round(sqrt(mean_squared_error(y_test, predictions)), 3),
        "r2": round(float(r2_score(y_test, predictions)), 3),
        "test_size": len(y_test),
    }
    reference = json.loads((root / METRICS_PATH).read_text())
    if metrics != reference:
        raise ValueError(f"Пересчитанные метрики {metrics} расходятся с архивными {reference}")
    return pipeline, x_test, predictions, metrics


def configure_s3(path):
    config = dotenv_values(path)
    required = ("S3_BUCKET_NAME", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise ValueError(f"Заполните переменные в .env: {', '.join(missing)}")
    os.environ.update({
        "MLFLOW_S3_ENDPOINT_URL": config.get("MLFLOW_S3_ENDPOINT_URL") or "https://storage.yandexcloud.net",
        "AWS_ACCESS_KEY_ID": config["AWS_ACCESS_KEY_ID"],
        "AWS_SECRET_ACCESS_KEY": config["AWS_SECRET_ACCESS_KEY"],
        "AWS_DEFAULT_REGION": "ru-central1",
    })
    return config["S3_BUCKET_NAME"]


def log_baseline(client, experiment_id, root, pipeline, x_test, predictions, metrics):
    # Повторный запуск использует завершённый run той же модели из того же коммита.
    candidates = client.search_runs(
        [experiment_id],
        filter_string=f"tags.stage = 'baseline' AND tags.source_commit = '{SOURCE_COMMIT}'",
        max_results=20,
    )
    for run in candidates:
        if run.info.status == "FINISHED" and all(run.data.metrics.get(key) == value for key, value in metrics.items()):
            if any(artifact.path == "model/MLmodel" for artifact in client.list_artifacts(run.info.run_id, "model")):
                return run.info.run_id

    packages = ("mlflow", "catboost", "scikit-learn", "numpy", "pandas", "scipy", "joblib", "cloudpickle")
    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=RUN_NAME,
        tags={"stage": "baseline", "source_commit": SOURCE_COMMIT, "source_repository": SOURCE_REPOSITORY},
    ) as run:
        mlflow.log_params(PARAMS)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(root / METRICS_PATH), artifact_path="evaluation")
        mlflow.log_dict(SOURCE_ARTIFACTS, "source/dvc_artifacts.json")
        mlflow.log_artifact(__file__, artifact_path="source")
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            signature=infer_signature(x_test, predictions),
            pip_requirements=[f"{package}=={version(package)}" for package in packages],
        )
        return run.info.run_id


def ensure_model_version(client, run_id):
    for version_info in client.search_model_versions(f"name = '{MODEL_NAME}'"):
        if version_info.run_id == run_id:
            return version_info.version
    return mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME, await_registration_for=60).version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    args = parser.parse_args()

    bucket = configure_s3(args.env_file)
    pipeline, x_test, predictions, metrics = evaluate(args.artifacts_dir)
    print(f"Метрики исходного Pipeline воспроизведены: {json.dumps(metrics)}", flush=True)

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_registry_uri(args.tracking_uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment = client.get_experiment(client.create_experiment(EXPERIMENT_NAME))
    if not experiment.artifact_location.startswith(f"s3://{bucket}/real_estate_sprint2/"):
        raise ValueError(f"Неожиданный путь эксперимента: {experiment.artifact_location}")

    run_id = log_baseline(client, experiment.experiment_id, args.artifacts_dir, pipeline, x_test, predictions, metrics)
    registered_version = ensure_model_version(client, run_id)
    version_info = client.get_model_version(MODEL_NAME, registered_version)
    run = client.get_run(run_id)
    if version_info.status != "READY" or version_info.run_id != run_id or run.info.status != "FINISHED":
        raise RuntimeError("Регистрация модели или запуск MLflow не завершены")
    if any(run.data.metrics.get(key) != value for key, value in metrics.items()):
        raise ValueError("Метрики в MLflow расходятся с проверенными тестовыми метриками")

    model_uri = f"models:/{MODEL_NAME}/{registered_version}"
    loaded = mlflow.pyfunc.load_model(model_uri)
    if loaded.metadata.signature is None or loaded.metadata.signature.inputs.input_names() != list(x_test.columns):
        raise ValueError("Сигнатура загруженной модели отсутствует или расходится со схемой признаков")
    np.testing.assert_array_equal(loaded.predict(x_test), predictions)
    print(json.dumps({
        "experiment": EXPERIMENT_NAME,
        "experiment_id": experiment.experiment_id,
        "run_name": RUN_NAME,
        "run_id": run_id,
        "model_uri": model_uri,
        "model_status": version_info.status,
        "artifact_uri": run.info.artifact_uri,
        "signature_inputs": loaded.metadata.signature.inputs.input_names(),
        "verified_predictions": len(predictions),
        "metrics": metrics,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
