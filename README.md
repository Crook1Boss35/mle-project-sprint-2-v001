# Улучшение модели оценки стоимости квартир

В проекте сравниваем новые версии модели прогнозирования цены квартиры с финальной моделью из спринта 1. Baseline представляет собой `sklearn.Pipeline` с `ColumnTransformer` и `CatBoostRegressor`. MLflow Tracking и Model Registry используют PostgreSQL для метаданных и Yandex Object Storage для артефактов.

Бакет S3 проекта — `mle-20261123-c4ea21805c73`.

## Подготовка на учебной ВМ

Задайте `SPRINT2_REPOSITORY_URL` как адрес репозитория этого спринта на GitHub. Клонируйте проект и создайте окружение с Python 3.10.

```bash
git clone "$SPRINT2_REPOSITORY_URL" mle-project-sprint-2
cd mle-project-sprint-2
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

Заполните `.env` текущими реквизитами личной PostgreSQL и бакета S3. На учебной ВМ исходный комплект уже восстановлен в `$HOME/mle_projects/sprint1-artifacts-80621e4`. В нём лежат снимок `public.flats_dataset_clean` после обработки Airflow, обученная модель и тестовые метрики из `dvc.lock` спринта 1. [Исходный `dvc.lock`](https://github.com/Crook1Boss35/mle-project-sprint-1-v001/blob/80621e4e31291e37a519dff2e5ecab8ec0ddb4a8/part2_dvc/dvc.lock)

Для восстановления на другой ВМ используйте окружение DVC из первого спринта с `dvc==3.48.1` и `dvc-s3==3.0.1`. В отдельной сессии передайте старые ключи бакета `s3-student-mle-20260910-c62279b0cb` через `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. После загрузки задайте `SPRINT1_ARTIFACTS_DIR` в той сессии, где будете регистрировать модель и выполнять ноутбук. [Аутентификация DVC в S3](https://doc.dvc.org/user-guide/data-management/remote-storage/amazon-s3#environment-variables)

```bash
git clone https://github.com/Crook1Boss35/mle-project-sprint-1-v001.git ../mle-project-sprint-1-v001
git -C ../mle-project-sprint-1-v001 checkout --detach 80621e4e31291e37a519dff2e5ecab8ec0ddb4a8
(cd ../mle-project-sprint-1-v001/part2_dvc && dvc pull -r my_storage \
  data/initial_data.csv models/fitted_model.pkl cv_results/cv_res.json)
export SPRINT1_ARTIFACTS_DIR="$(cd ../mle-project-sprint-1-v001/part2_dvc && pwd)"
```

## Этап 1. Развёртывание MLflow и регистрация baseline

Запустите [скрипт MLflow](mlflow_server/run_mlflow_server.sh) на ВМ.

```bash
MLFLOW_PYTHON="$PWD/.venv/bin/python" bash mlflow_server/run_mlflow_server.sh .env
```

В другом терминале на ВМ запустите [регистрацию baseline](mlflow_server/register_baseline.py). Скрипт сверяет контрольные суммы файлов, восстанавливает тестовое разбиение с `test_size=0.2` и `random_state=42`, пересчитывает метрики и сравнивает предсказания исходного Pipeline с результатом загрузки из Registry.

```bash
.venv/bin/python mlflow_server/register_baseline.py \
  --env-file .env \
  --artifacts-dir "${SPRINT1_ARTIFACTS_DIR:-$HOME/mle_projects/sprint1-artifacts-80621e4}"
```

| Запись в MLflow | Значение |
|---|---|
| Эксперимент | `real_estate_price_sprint2` |
| ID эксперимента | `5` |
| Запуск | `baseline_sprint1_80621e4` |
| ID запуска | `a46830ecaa2c46caa00350cf33e74c8b` |
| Версия модели | `models:/real_estate_price_sprint2/1` (`READY`) |
| Артефакты | `s3://mle-20261123-c4ea21805c73/real_estate_sprint2/5/a46830ecaa2c46caa00350cf33e74c8b/artifacts` |

| Тестовая метрика | Значение |
|---|---:|
| MAE | 3 183 070,235 |
| RMSE | 6 641 651,003 |
| R² | 0,894 |
| Объекты | 26 186 |

Сигнатура содержит 15 входных признаков. В артефактах запуска сохранены Pipeline, зависимости модели, тестовые метрики и контрольные суммы файлов спринта 1. [Архивные тестовые метрики в Git](mlflow_server/baseline_metrics.json).

Сервер слушает только `127.0.0.1:5000` на ВМ. Для открытия UI с локального компьютера пробросьте порт через SSH.

```bash
ssh -N -L 5000:127.0.0.1:5000 mle-vm
```

[Открыть baseline-запуск после подключения туннеля](http://127.0.0.1:5000/#/experiments/5/runs/a46830ecaa2c46caa00350cf33e74c8b)

## Этап 2. Исследовательский анализ данных

В [общем ноутбуке](model_improvement/real_estate_sprint2.ipynb) проверены типы, пропуски и дубликаты по всему снимку из 130 926 квартир. Распределения, корреляции и групповые медианы рассчитаны по 104 740 обучающим строкам исходного разбиения. На обучении медиана цены равна 11,80 млн ₽, 99-й перцентиль — 110 млн ₽. Самая сильная ранговая связь с ценой у общей площади (Спирмен 0,761). [Все выводы](model_improvement/eda_conclusions.md).

Выполните и сохраните ноутбук на ВМ в ядре из `.venv`. По умолчанию он читает восстановленный снимок из `$HOME/mle_projects/sprint1-artifacts-80621e4`. Для другого каталога задайте `SPRINT1_ARTIFACTS_DIR` перед запуском ядра. Из корня проекта запустите [логирование](model_improvement/log_eda.py).

```bash
.venv/bin/python -m model_improvement.log_eda \
  --env-file .env \
  --notebook model_improvement/real_estate_sprint2.ipynb
```

В эксперименте `real_estate_price_sprint2` (ID `5`) сохранён запуск `eda_sprint2` с ID `34b6ba7c1cbc486b9a00310d934ff2c3`. В папке артефактов `eda` лежат выполненный ноутбук и Markdown из ячейки выводов. Оба скачанных из MLflow файла побайтово совпали с сохранёнными на ВМ. [Открыть EDA-запуск после подключения туннеля](http://127.0.0.1:5000/#/experiments/5/runs/34b6ba7c1cbc486b9a00310d934ff2c3).

## Этап 3. Генерация признаков и обучение модели

В [общем ноутбуке](model_improvement/real_estate_sprint2.ipynb) ручной `Pipeline` добавляет долю жилой площади, относительный этаж, квадраты и взаимодействие площади с высотой потолка, квантильные интервалы площади и года постройки, а также произведение площади на индикаторы типов здания. Ветка `AutoFeatRegressor` добавила `total_area**2`. Все преобразования обучены внутри `Pipeline`. [Реализация преобразований](model_improvement/feature_engineering.py).

Внутри исходного train выделили 20 948 объектов на валидацию. Параметры CatBoost были одинаковыми. Лучший validation RMSE среди вариантов FE показал sklearn, поэтому его переобучили на полном train из 104 740 объектов. Финальное сравнение выполнено на исходных 26 186 тестовых объектах.

| Метрика на тесте | Baseline | FE sklearn |
|---|---:|---:|
| MAE, ₽ | 3 183 070,23 | 3 154 470,85 |
| RMSE, ₽ | 6 641 651,00 | 6 378 559,89 |
| R² | 0,8937 | 0,9020 |
| Обучение, с | 1,49 | 2,21 |
| Предсказание всего теста, с | 0,066 | 0,116 |
| Выходные признаки | 21 | 45 |

Для замера времени baseline его конфигурацию переобучили в том же окружении. Тестовые метрики baseline получены из исходного сохранённого Pipeline.

| Запуск в эксперименте `5` | Run ID | RMSE на валидации, ₽ |
|---|---|---:|
| `fe_validation_baseline` | `30361ad824a04022846e97b7f582e2a6` | 6 733 484,49 |
| `fe_validation_sklearn` | `eac756c8aa0f437ebc9edc51e508942d` | 6 657 489,35 |
| `fe_validation_sklearn_autofeat` | `58627fc460db4a8eb47e78d358f54e3e` | 6 810 398,21 |
| `fe_sprint2_selected` | `f5aa0bb393614dec8f674850b369b2f4` | — |

Версия `models:/real_estate_price_sprint2/2` имеет статус `READY`. В MLflow сохранены Pipeline, исходный код, окружение, сигнатура, список признаков и метрики. Загрузка в отдельном процессе дала те же предсказания на всех 26 186 тестовых строках. Для воспроизведения выполните общий ноутбук в `.venv` на ВМ с запущенным MLflow. Путь к файлу с подключениями можно задать через `SPRINT2_ENV_FILE`, а к исходным артефактам — через `SPRINT1_ARTIFACTS_DIR`. [Открыть итоговый запуск после подключения туннеля](http://127.0.0.1:5000/#/experiments/5/runs/f5aa0bb393614dec8f674850b369b2f4).

## Этап 4. Отбор признаков

В [общем ноутбуке](model_improvement/real_estate_sprint2.ipynb) SFS и SBS из `mlxtend` отбирают признаки FE v2. Постоянный `studio` исключён из поиска, остальные 44 признака образуют 20 групп. Преобразования обучались на 9 000 поисковых строках, наборы оценивались по RMSE на 3 000 других строках внутри train. Оба набора переоценены на той же валидации из 20 948 квартир, что и на этапе 3. [Код отбора](model_improvement/feature_selection.py).

| Запуск в эксперименте `5` | Run ID | Признаки | RMSE на валидации, ₽ |
|---|---|---:|---:|
| `fs_validation_sfs` | `bfc746b959b34162ada4194b53569fad` | 33 | 6 740 096,81 |
| `fs_validation_sbs` | `55a2003d63304b238a686036154aa538` | 31 | 6 826 791,59 |
| `fs_sprint2_selected` | `ef5c421cc3c14a0cb14f8e194403f242` | 33 | — |

Среди двух методов отбора SFS показал меньшую RMSE на валидации. Его Pipeline переобучен на исходном train и сравнен с сохранёнными версиями на тех же 26 186 тестовых квартирах.

| Тестовая метрика | Baseline v1 | FE v2 | SFS v3 |
|---|---:|---:|---:|
| MAE, ₽ | 3 183 070,23 | 3 154 470,85 | 3 235 328,69 |
| RMSE, ₽ | 6 641 651,00 | 6 378 559,89 | 6 738 049,10 |
| R² | 0,8937 | 0,9020 | 0,8906 |
| Обучение, с | 1,50 | 2,23 | 1,98 |
| Предсказание всего теста, с | 0,068 | 0,116 | 0,104 |

При переходе от FE v2 к SFS v3 число признаков сократилось с 45 до 33, а RMSE выросла на 5,64%. Наибольшая важность CatBoost (`PredictionValuesChange`) у взаимодействия общей площади с высотой потолка, долготы и общей площади.

Версия `models:/real_estate_price_sprint2/3` имеет статус `READY`. При загрузке в отдельном процессе совпали все 26 186 предсказаний. В итоговом запуске сохранены Pipeline, сигнатура, окружение, сравнение, список признаков, график `evaluation/stage4_feature_importance.png` и выполненный ноутбук. [Открыть запуск после подключения туннеля](http://127.0.0.1:5000/#/experiments/5/runs/ef5c421cc3c14a0cb14f8e194403f242).

## Этап 5. Подбор гиперпараметров

На 33 признаках SFS сравнили `Optuna` с TPE и `RandomizedSearchCV`. Оба метода выполнили по 12 испытаний CatBoost на одном разбиении из 83 792 обучающих и 20 948 валидационных строк. Испытания Optuna записаны через `MLflowCallback`, испытания Random Search — как отдельные дочерние запуски. [Код подбора](model_improvement/hyperparameter_tuning.py).

| Запуск в эксперименте `5` | Run ID | Лучшая RMSE на валидации, ₽ |
|---|---|---:|
| `tune_optuna` | `bdb3af4a715f4b668452801ddb22ae32` | 6 183 856,26 |
| `tune_random_search` | `4cc6d5e4b44040bc8ade6ce68d0ab4de` | 6 121 578,63 |
| `tune_sprint2_selected` | `4acb929e55274783bb95f5f00491072b` | 6 121 578,63 |

По RMSE на валидации выбрана конфигурация Random Search с `iterations=900`, `depth=6`, `learning_rate=0.17725366423007427`, `l2_leaf_reg=0.802261199963715` и `random_strength=0.6265352681242149`. Модель переобучена на полном исходном train.

| Тестовая метрика | Baseline v1 | FE v2 | SFS v3 | Tuned v4 |
|---|---:|---:|---:|---:|
| MAE, ₽ | 3 183 070,23 | 3 154 470,85 | 3 235 328,69 | 2 956 623,36 |
| RMSE, ₽ | 6 641 651,00 | 6 378 559,89 | 6 738 049,10 | 6 168 018,51 |
| R² | 0,8937 | 0,9020 | 0,8906 | 0,9083 |
| Обучение, с | 1,53 | 2,23 | 2,05 | 13,98 |
| Предсказание всего теста, с | 0,071 | 0,130 | 0,112 | 0,127 |

На исходных 26 186 тестовых квартирах RMSE v4 снизилась на 7,13% относительно baseline, на 3,30% относительно FE v2 и на 8,46% относительно SFS v3. Для замера времени модели обучались на полном train с двумя потоками. Тестовые предсказания версий v1–v3 получены из сохранённых моделей Registry.

В эксперименте `5` сохранены все 24 испытания, итоговый Pipeline, сигнатура, окружение, график динамики поиска и [общий выполненный ноутбук](model_improvement/real_estate_sprint2.ipynb). Все четыре версии имеют статус `READY`. При загрузке `models:/real_estate_price_sprint2/4` в отдельном процессе совпали все 26 186 предсказаний. [Открыть итоговый запуск после подключения туннеля](http://127.0.0.1:5000/#/experiments/5/runs/4acb929e55274783bb95f5f00491072b).
