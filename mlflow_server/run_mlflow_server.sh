#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Использование: %s ПУТЬ_К_ENV\n' "$0" >&2
    exit 2
fi

exec "${MLFLOW_PYTHON:-python}" - "$1" <<'PY'
import os
import sys

from dotenv import dotenv_values
from sqlalchemy.engine import URL

config = dotenv_values(sys.argv[1])
required = (
    "DB_DESTINATION_HOST", "DB_DESTINATION_PORT", "DB_DESTINATION_NAME",
    "DB_DESTINATION_USER", "DB_DESTINATION_PASSWORD", "S3_BUCKET_NAME",
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
)
missing = [key for key in required if not config.get(key)]
if missing:
    sys.exit(f"Заполните переменные в .env: {', '.join(missing)}")

backend = URL.create(
    "postgresql+psycopg2",
    username=config["DB_DESTINATION_USER"],
    password=config["DB_DESTINATION_PASSWORD"],
    host=config["DB_DESTINATION_HOST"],
    port=int(config["DB_DESTINATION_PORT"]),
    database=config["DB_DESTINATION_NAME"],
    query={"sslmode": "require", "connect_timeout": "7"},
)

# URI с паролем передаётся через окружение процесса.
os.environ.update({
    "PATH": os.pathsep.join((os.path.dirname(sys.executable), os.environ.get("PATH", os.defpath))),
    "MLFLOW_BACKEND_STORE_URI": backend.render_as_string(hide_password=False),
    "MLFLOW_SQLALCHEMYSTORE_POOLCLASS": "NullPool",
    "MLFLOW_S3_ENDPOINT_URL": config.get("MLFLOW_S3_ENDPOINT_URL") or "https://storage.yandexcloud.net",
    "AWS_ACCESS_KEY_ID": config["AWS_ACCESS_KEY_ID"],
    "AWS_SECRET_ACCESS_KEY": config["AWS_SECRET_ACCESS_KEY"],
    "AWS_DEFAULT_REGION": "ru-central1",
})

os.execv(sys.executable, [
    sys.executable, "-m", "mlflow", "server",
    "--host", "127.0.0.1",
    "--port", "5000",
    "--workers", "1",
    "--no-serve-artifacts",
    "--default-artifact-root", f"s3://{config['S3_BUCKET_NAME']}/real_estate_sprint2",
])
PY
