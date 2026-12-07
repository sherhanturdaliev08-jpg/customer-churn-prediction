# Customer Churn Prediction

[![tests](https://github.com/sherhanturdaliev08-jpg/customer-churn-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/sherhanturdaliev08-jpg/customer-churn-prediction/actions/workflows/tests.yml)

Классификация оттока клиентов телеком-компании на датасете **IBM Telco Customer Churn** (7043 клиента): модель предсказывает вероятность того, что клиент уйдёт.

Проект собран как портфолио ML-инженера: EDA-ноутбук, сравнение трёх моделей с кросс-валидацией, сохранение лучшей модели, CLI-предсказание, REST API на FastAPI, Docker и тесты в CI.

## Результаты

Отбор модели — по ROC-AUC в 5-fold кросс-валидации на обучающей части, финальная оценка — на отложенном тесте (1409 клиентов):

| Модель | CV ROC-AUC | Test ROC-AUC | Test accuracy |
|---|---|---|---|
| Logistic regression | 0.8459 ± 0.0124 | 0.8413 | 0.7381 |
| Random Forest | 0.8368 ± 0.0093 | 0.8339 | 0.7779 |
| HistGradientBoosting | 0.8341 ± 0.0062 | 0.8308 | 0.7857 |

Выбрана **logistic regression** — у неё лучший CV ROC-AUC. Её accuracy ниже, чем у деревьев: из-за `class_weight="balanced"` порог 0.5 смещён в сторону ухода, модель охотнее помечает клиентов как рискованных. Для задачи удержания важнее именно качество ранжирования (ROC-AUC), а порог потом подбирают под бюджет ретеншн-кампании — это один из следующих шагов (см. «Что улучшить»).

Самые важные признаки (permutation importance на тесте):

| Признак | Importance |
|---|---|
| tenure | 0.1485 |
| InternetService | 0.0491 |
| Contract | 0.0365 |
| MonthlyCharges | 0.0330 |
| TotalCharges | 0.0115 |

Логично: стаж клиента — главный сигнал, дальше тип интернета, контракт и размер платежа.

## Данные

`data/telco_churn.csv` — публичный датасет IBM Telco Customer Churn (также известен как `WA_Fn-UseC_-Telco-Customer-Churn.csv` на Kaggle), 7043 строки, 21 колонка. Скачать свежую копию: `python scripts/download_dataset.py`.

Особенности, которые учтены в пайплайне:

- `TotalCharges` приходит текстом, у клиентов с `tenure=0` встречаются пустые значения → преобразование в число + медианная импутация;
- целевая переменная `Churn` (Yes/No) маппится в 1/0, доля оттока ≈ 26.5% — классы несбалансированы, поэтому стратифицированный сплит и ROC-AUC вместо «голого» accuracy.

## Быстрый старт

```bash
git clone https://github.com/sherhanturdaliev08-jpg/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
python src/predict.py
```

Предсказание для своего клиента:

```bash
python src/predict.py --input '{"tenure": 36, "MonthlyCharges": 55, "Contract": "Two year", "InternetService": "DSL", "TechSupport": "Yes"}'
```

Тесты:

```bash
python -m unittest discover -s tests -v
```

## API

```bash
pip install -r requirements-api.txt
python src/train.py   # если модель ещё не обучена
uvicorn api.main:app --reload
```

`GET /health` — статус, `POST /predict` — вероятность оттока для одного клиента:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
  "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
  "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 105.0, "TotalCharges": 210.0
}'
```

Или через Docker (модель обучается при сборке образа):

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Структура

```
├── data/telco_churn.csv        # датасет IBM Telco Churn
├── notebooks/eda.ipynb         # EDA: распределения, churn rate по признакам, корреляции
├── src/train.py                # сравнение моделей (CV), выбор лучшей, метрики и важность признаков
├── src/predict.py              # CLI-предсказание для одного клиента
├── api/main.py                 # FastAPI: /health, /predict
├── scripts/download_dataset.py # загрузка датасета из источника IBM
├── tests/                      # тесты пайплайна и API
├── reports/metrics.json        # результаты CV и теста (генерируется)
├── Dockerfile
└── .github/workflows/tests.yml # CI: тесты на каждый push/PR
```

## Пайплайн (`src/train.py`)

1. Числовые признаки: медианная импутация + `StandardScaler`, категориальные: импутация самым частым значением + `OneHotEncoder(handle_unknown="ignore")`
2. Кандидаты: logistic regression, random forest, hist gradient boosting
3. Отбор по 5-fold CV ROC-AUC на train, финальная оценка на test
4. Permutation importance выбранной модели, сохранение `models/churn_model.pkl` (в `.gitignore`) и `reports/metrics.json`

## Что улучшить дальше

- Подобрать порог классификации под precision/recall и откалибровать вероятности
- Признаки-взаимодействия (например, `tenure × MonthlyCharges`) и биннинг tenure
- XGBoost/LightGBM в сравнение кандидатов
- Мониторинг дрейфа входных признаков у API

## Стек

Python 3.11+, pandas, scikit-learn, joblib, FastAPI, Docker

Датасет: IBM Telco Customer Churn (sample data sets IBM; также опубликован на Kaggle). Используется в учебных целях.
