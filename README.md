# HH Salary Regression (NN + MLflow)

Проект решает задачу **регрессии зарплаты (RUB)** по признакам резюме HH.ru.

Требования:
- ✅ трекинг экспериментов в **MLflow**
- ✅ модель — **нейронная сеть (FCN)**
- ✅ CLI: `python app path/to/x_data.npy` возвращает список зарплат (float)

---

## System requirements
- Python 3.10+
- RAM: 4+ GB (рекомендуется 8+ GB)
- Для обучения NN желательно CPU с AVX (обычный ноут ок)

---

## MLflow (обязательные настройки)
- Tracking URI: `http://kamnsv.com:55000/`
- Experiment: `LIne Regression HH`
- Model name: `angelina_zolotova_fcn`
- Метрика на тесте: `r2_score_test` (чем выше, тем лучше)

После обучения скрипт печатает:
- `RUN_ID: <...>`
- `Best r2_score_test: ...`

В форму сдачи нужно вставить **RUN_ID лучшего запуска** по `r2_score_test`.

---

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Train (NN + MLflow)
```bash
python scripts/train_nn.py path/to/x_data.npy path/to/y_data.npy
```

Артефакты:
- веса: `resources/nn_model.pt`
- модель/метрики/параметры: в MLflow по адресу tracking URI

---

## Predict (CLI)
По умолчанию используется NN-модель (можно указать `--model-type`).

```bash
python app path/to/x_data.npy
python app path/to/x_data.npy --output preds.txt
```

---

## Tests
Тесты не реализованы (PoC стадия). Минимальная проверка:
```bash
python -m py_compile src/hh_salary_model/*.py scripts/*.py
```
