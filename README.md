# Customer Churn Prediction

Классификация оттока клиентов телеком-компании: модель предсказывает вероятность того, что клиент расторгнет договор в ближайшее время.

Проект сделан как учебное портфолио для стажировки ML-инженером: пайплайн обучения, сохранение модели, отдельный скрипт предсказания и тесты. Данные — синтетический датасет, сгенерированный скриптом `scripts/generate_dataset.py` (seed=42), потому что реальные клиентские базы обычно недоступны публично.

## Что внутри

- `data/churn.csv` — 1200 клиентов: стаж, тарифы, число обращений в поддержку, тип контракта и т.д., целевая переменная `churned`
- `src/train.py` — обучение модели (RandomForest), разделение train/test, метрики, сохранение модели и отчёта
- `src/predict.py` — предсказание вероятности оттока для одного клиента из командной строки
- `scripts/generate_dataset.py` — генератор синтетического датасета
- `tests/test_pipeline.py` — smoke-тесты пайплайна
- `reports/metrics.json` — метрики на тестовой выборке (генерируется при обучении)

## Быстрый старт

```bash
git clone https://github.com/<username>/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Пересоздать датасет (необязательно, файл уже в репозитории):

```bash
python scripts/generate_dataset.py
```

Обучить модель:

```bash
python src/train.py
```

Предсказать отток для клиента (по умолчанию — пример рискованного профиля):

```bash
python src/predict.py
python src/predict.py --input '{"tenure_months": 36, "monthly_charges": 55, "total_charges": 1980, "support_calls": 0, "age": 52, "dependents": 2, "contract_type": "Two year", "internet_service": "DSL", "payment_method": "Bank transfer"}'
```

Тесты:

```bash
python -m unittest discover -s tests -v
```

## Модель

Пайплайн (`src/train.py`):

1. Числовые признаки: медианная импутация + `StandardScaler`
2. Категориальные признаки: импутация самым частым значением + `OneHotEncoder(handle_unknown="ignore")`
3. Классификатор: `RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5)`
4. Train/test split 80/20 со стратификацией по целевой переменной

## Результаты

На тестовой выборке (240 клиентов):

| Метрика   | Значение |
|-----------|----------|
| Accuracy  | 0.7375   |
| ROC-AUC   | 0.7704   |

Доля оттока в датасете — 41.8%. Полный отчёт (precision/recall по классам) сохраняется в `reports/metrics.json` при каждом обучении.

## Что можно улучшить

- Подобрать гиперпараметры (оптимизация порога классификации под баланс precision/recall)
- Добавить признаки: динамика расходов, время с последнего обращения в поддержку
- Сравнить градиентный бустинг (XGBoost/LightGBM) с RandomForest
- Обернуть предсказание в FastAPI-сервис и добавить Docker

## Стек

Python 3.11+, pandas, scikit-learn, joblib
