"""Залогировать выполненный ноутбук и Markdown-выводы EDA в MLflow."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import nbformat
from mlflow.tracking import MlflowClient

from mlflow_server.register_baseline import EXPERIMENT_NAME, SOURCE_COMMIT, configure_s3


def read_conclusions(notebook_path):
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    outputs = [output for cell in code_cells for output in cell.outputs]
    if any(cell.execution_count is None for cell in code_cells) or any(output.output_type == "error" for output in outputs):
        raise ValueError("Сохраните выполненный ноутбук без ошибок")
    figure_count = sum("image/png" in output.get("data", {}) for output in outputs)
    if figure_count < 3:
        raise ValueError("В выполненном ноутбуке должно быть не меньше трёх графиков")

    conclusions = [
        cell.source for cell in notebook.cells
        if cell.cell_type == "markdown" and "eda-conclusions" in cell.metadata.get("tags", [])
    ]
    if len(conclusions) != 1 or sum(line.startswith("- ") for line in conclusions[0].splitlines()) < 3:
        raise ValueError("Добавьте минимум три вывода в Markdown-ячейку с тегом eda-conclusions")
    return conclusions[0].rstrip() + "\n", figure_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    args = parser.parse_args()

    notebook_path = args.notebook.resolve()
    conclusions, figure_count = read_conclusions(notebook_path)
    conclusions_path = notebook_path.with_name("eda_conclusions.md")
    conclusions_path.write_text(conclusions, encoding="utf-8")
    notebook_sha = hashlib.sha256(notebook_path.read_bytes()).hexdigest()

    bucket = configure_s3(args.env_file)
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None or experiment.lifecycle_stage != "active":
        raise ValueError(f"Эксперимент {EXPERIMENT_NAME} недоступен")
    if not experiment.artifact_location.startswith(f"s3://{bucket}/real_estate_sprint2/"):
        raise ValueError(f"Неожиданный путь эксперимента: {experiment.artifact_location}")

    paths = [notebook_path, conclusions_path]
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.stage = 'eda' AND tags.notebook_sha256 = '{notebook_sha}'",
        max_results=10,
    )
    run_id = next((run.info.run_id for run in runs if run.info.status == "FINISHED"), None)
    if run_id is None:
        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name="eda_sprint2",
            tags={"stage": "eda", "source_commit": SOURCE_COMMIT, "notebook_sha256": notebook_sha},
        ) as run:
            for path in paths:
                mlflow.log_artifact(str(path), artifact_path="eda")
            run_id = run.info.run_id

    with TemporaryDirectory() as download_dir:
        for path in paths:
            downloaded = Path(client.download_artifacts(run_id, f"eda/{path.name}", download_dir))
            if downloaded.read_bytes() != path.read_bytes():
                raise ValueError(f"Артефакт {path.name} в MLflow отличается от сохранённого файла")

    run = client.get_run(run_id)
    if run.info.status != "FINISHED":
        raise RuntimeError(f"Неожиданный статус запуска {run.info.status}")
    print(json.dumps({
        "experiment_id": experiment.experiment_id,
        "run_id": run_id,
        "run_name": run.data.tags["mlflow.runName"],
        "status": run.info.status,
        "artifact_uri": run.info.artifact_uri,
        "artifacts": [f"eda/{path.name}" for path in paths],
        "notebook_sha256": notebook_sha,
        "figures": figure_count,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
