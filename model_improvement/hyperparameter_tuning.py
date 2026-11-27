"""Подбор гиперпараметров CatBoost на признаках SFS и регистрация этапа 5."""

import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from time import perf_counter

import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import optuna
from mlflow.models import infer_signature
from optuna_integration.mlflow import MLflowCallback
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV

from model_improvement.feature_engineering import RANDOM_STATE, THREADS, prediction_digest


SFS_RUN_ID = "ef5c421cc3c14a0cb14f8e194403f242"
TRIAL_COUNT = 12
INTEGER_SPACE = {"iterations": (400, 1200, 100), "depth": (5, 8, 1)}
LOG_SPACE = {"learning_rate": (0.025, 0.18), "l2_leaf_reg": (0.8, 30.0), "random_strength": (0.05, 3.0)}
METHOD_RUNS = {"optuna": "tune_optuna", "random_search": "tune_random_search"}
FINAL_RUN = "tune_sprint2_selected"
SOURCE = Path(__file__).resolve()
RECIPE = sha256(SOURCE.read_bytes() + SFS_RUN_ID.encode()).hexdigest()


def tuning_tags(method, role):
    return {"stage": "hyperparameter_tuning", "method": method, "role": role,
            "recipe_sha256": RECIPE, "sfs_run_id": SFS_RUN_ID}


def search_runs(client, experiment_id, method, role):
    query = f"tags.recipe_sha256 = '{RECIPE}' AND tags.method = '{method}' AND tags.role = '{role}'"
    return client.search_runs([experiment_id], filter_string=query, max_results=100)


def completed_run(client, experiment_id, method, role):
    return next((run for run in search_runs(client, experiment_id, method, role) if run.info.status == "FINISHED"), None)


def load_search_results(client, run_id):
    with TemporaryDirectory() as directory:
        artifact = client.download_artifacts(run_id, "tuning/trials.json", directory)
        return json.loads(Path(artifact).read_text(encoding="utf-8"))


def log_search_result(method, trials, run_id):
    best = min(trials, key=lambda trial: trial["validation_rmse"])
    result = {"method": method, "run_id": run_id, "best": best, "trials": trials}
    mlflow.log_params({"trial_count": len(trials), "random_state": RANDOM_STATE,
                       **{f"best_{key}": value for key, value in best["params"].items()}})
    mlflow.log_metric("best_validation_rmse", best["validation_rmse"])
    mlflow.log_dict(result, "tuning/trials.json")
    return result


def tune_optuna(client, experiment_id, model, x_fit, y_fit, x_valid, y_valid, cache_dir):
    """Подбирать параметры TPE и передавать каждое испытание в MLflow Callback."""
    stored = completed_run(client, experiment_id, "optuna", "summary")
    if stored is not None:
        return load_search_results(client, stored.info.run_id)

    storage = f"sqlite:///{Path(cache_dir).resolve() / ('optuna_' + RECIPE[:12] + '.sqlite')}"
    study = optuna.create_study(
        study_name=f"sprint2_sfs_{RECIPE[:12]}", direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE, n_startup_trials=4),
        storage=storage, load_if_exists=True,
    )

    def objective(trial):
        params = {
            name: trial.suggest_int(name, low, high, step=step)
            for name, (low, high, step) in INTEGER_SPACE.items()
        }
        params.update({name: trial.suggest_float(name, low, high, log=True) for name, (low, high) in LOG_SPACE.items()})
        candidate = clone(model).set_params(**params)
        started = perf_counter()
        candidate.fit(x_fit, y_fit)
        trial.set_user_attr("fit_seconds", perf_counter() - started)
        trial.set_user_attr("trial_number", trial.number)
        prediction = candidate.predict(x_valid, thread_count=THREADS)
        return float(mean_squared_error(y_valid, prediction) ** 0.5)

    callback = MLflowCallback(
        tracking_uri=mlflow.get_tracking_uri(), metric_name="validation_rmse", create_experiment=False,
        mlflow_kwargs={"experiment_id": experiment_id, "nested": True, "tags": tuning_tags("optuna", "trial")},
    )
    with mlflow.start_run(
        experiment_id=experiment_id, run_name=METHOD_RUNS["optuna"], tags=tuning_tags("optuna", "summary"),
    ) as summary:
        completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        # После прерванного сеанса восстанавливаем пропущенное логирование из локального study.
        logged = {run.data.tags.get("trial_number") for run in search_runs(client, experiment_id, "optuna", "trial")
                  if run.info.status == "FINISHED" and "validation_rmse" in run.data.metrics}
        for trial in completed:
            if str(trial.number) not in logged:
                callback(study, trial)
        remaining = TRIAL_COUNT - len(completed)
        if remaining > 0:
            study.optimize(objective, n_trials=remaining, callbacks=[callback])
        trials = [
            {"number": trial.number, "params": trial.params, "validation_rmse": float(trial.value),
             "fit_seconds": trial.user_attrs["fit_seconds"]}
            for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        ]
        if len(trials) != TRIAL_COUNT:
            raise RuntimeError("Число завершённых испытаний Optuna расходится с бюджетом")
        return log_search_result("optuna", trials, summary.info.run_id)


def tune_random_search(client, experiment_id, model, x_fit, y_fit, x_valid, y_valid):
    """Запустить RandomizedSearchCV на тех же train и validation, что у Optuna."""
    stored = completed_run(client, experiment_id, "random_search", "summary")
    if stored is not None:
        return load_search_results(client, stored.info.run_id)

    space = {name: list(range(low, high + 1, step)) for name, (low, high, step) in INTEGER_SPACE.items()}
    space.update({name: loguniform(low, high) for name, (low, high) in LOG_SPACE.items()})
    split = PredefinedSplit(np.r_[np.full(len(x_fit), -1), np.zeros(len(x_valid), dtype=int)])
    search = RandomizedSearchCV(
        model, param_distributions=space, n_iter=TRIAL_COUNT, cv=split, scoring="neg_root_mean_squared_error",
        refit=False, random_state=RANDOM_STATE, n_jobs=1, verbose=2, error_score="raise",
    )
    search.fit(np.concatenate([x_fit, x_valid]), np.concatenate([y_fit, y_valid]))
    trials = [
        {"number": index, "params": params, "validation_rmse": -float(score), "fit_seconds": float(seconds)}
        for index, (params, score, seconds) in enumerate(zip(
            search.cv_results_["params"], search.cv_results_["mean_test_score"], search.cv_results_["mean_fit_time"],
        ))
    ]
    with mlflow.start_run(
        experiment_id=experiment_id, run_name=METHOD_RUNS["random_search"], tags=tuning_tags("random_search", "summary"),
    ) as summary:
        for trial in trials:
            tags = {**tuning_tags("random_search", "trial"), "trial_number": str(trial["number"])}
            with mlflow.start_run(experiment_id=experiment_id, run_name=f"random_search_{trial['number']:02d}",
                                  nested=True, tags=tags):
                mlflow.log_params(trial["params"])
                mlflow.log_metrics({key: trial[key] for key in ("validation_rmse", "fit_seconds")})
        return log_search_result("random_search", trials, summary.info.run_id)


def register_tuned_model(client, experiment_id, name, winner, selected, searches, test, x_test, predictions, plot_path):
    """Сохранить итоговый Pipeline и подтвердить загрузку из Model Registry."""
    digest = prediction_digest(predictions)
    method = selected["method"]
    existing = completed_run(client, experiment_id, method, "final")
    if existing is None:
        dependencies = ("mlflow", "catboost", "scikit-learn", "numpy", "pandas", "scipy", "joblib", "cloudpickle")
        requirements = [f"{package}=={version(package)}" for package in dependencies]
        tags = {**tuning_tags(method, "final"), "prediction_sha256": digest}
        with TemporaryDirectory() as bundle, mlflow.start_run(
            experiment_id=experiment_id, run_name=FINAL_RUN, tags=tags,
        ) as run:
            code = Path(bundle) / "model_improvement"
            code.mkdir()
            (code / "__init__.py").touch()
            for filename in ("feature_engineering.py", "feature_selection.py"):
                copy2(SOURCE.with_name(filename), code / filename)
            mlflow.log_artifact(str(SOURCE), artifact_path="source")
            mlflow.log_param("tuning_method", method)
            mlflow.log_param("test_rows", len(x_test))
            mlflow.log_params(selected["best"]["params"])
            mlflow.log_metric("validation_rmse", selected["best"]["validation_rmse"])
            mlflow.log_metrics({f"test_{key}": value for key, value in test["tuned_v4"].items()})
            mlflow.log_dict({"searches": searches, "test": test}, "evaluation/comparison.json")
            mlflow.log_dict({"features": winner[:-1].get_feature_names_out().tolist()}, "source/selected_features.json")
            mlflow.log_artifact(str(plot_path), artifact_path="evaluation")
            tuning_packages = ("optuna", "optuna-integration", "matplotlib")
            mlflow.log_text("\n".join([*requirements, *[f"{p}=={version(p)}" for p in tuning_packages]]) + "\n",
                            "source/tuning_requirements.txt")
            mlflow.sklearn.log_model(
                winner, artifact_path="model", signature=infer_signature(x_test, predictions),
                code_paths=[str(code)], pip_requirements=requirements,
            )
            run_id = run.info.run_id
    else:
        run_id = existing.info.run_id

    run = client.get_run(run_id)
    if run.info.status != "FINISHED" or run.data.tags["prediction_sha256"] != digest:
        raise ValueError("Итоговый запуск расходится с предсказаниями ноутбука")
    registered = next((item for item in client.search_model_versions(f"name = '{name}'") if item.run_id == run_id), None)
    if registered is None:
        registered = mlflow.register_model(f"runs:/{run_id}/model", name, await_registration_for=60)
    registered = client.get_model_version(name, registered.version)
    if registered.status != "READY" or registered.run_id != run_id:
        raise RuntimeError("Оптимизированная модель недоступна в Registry")

    model_uri = f"models:/{name}/{registered.version}"
    loaded = mlflow.pyfunc.load_model(model_uri)
    if loaded.metadata.signature.inputs.input_names() != list(x_test.columns):
        raise ValueError("Сигнатура v4 расходится со схемой исходных признаков")
    np.testing.assert_array_equal(loaded.predict(x_test), predictions)
    return {"experiment_id": experiment_id, "run_id": run_id, "run_name": FINAL_RUN, "model_uri": model_uri,
            "model_status": registered.status, "selected_method": method, "prediction_sha256": digest,
            "verified_predictions": len(predictions), "search_run_ids": {key: item["run_id"] for key, item in searches.items()}}
