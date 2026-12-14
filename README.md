# День 6 · NLP. Выполнено: Липская Е.Ю., Абдуллаев Р.И.

Предобработка, TF–IDF, тональность и LDA на **реальных русских корпусах**.

## Источники данных (ссылки преподавателя)

| Источник | Ссылка | Как использовать |
|----------|--------|------------------|
| **Wildberries reviews** | [Kaggle](https://www.kaggle.com/datasets/vladkapitsa/wb-review-dataset-russian-e-commerce-sentiment) · [Hugging Face](https://huggingface.co/datasets/Hplss/wb-review-dataset) | По умолчанию: `--source wb` |
| **Сборник датасетов** | [GitHub searayeah/russian-sentiment-emotion-datasets](https://github.com/searayeah/russian-sentiment-emotion-datasets) | Скачать RuReviews / RuSentiment → CSV `text`+`label` → `--source csv` |

## Структура

```
day6-nlp/
├── data/
│   ├── reviews.csv       # опционально: свой / из GitHub-сборника
│   └── wb_reviews.csv    # кэш WB после первого скачивания
├── src/analyze.py
├── reports/
│   ├── confusion_matrix.png
│   ├── topic_words.png
│   └── summary.txt
├── requirements.txt
└── README.md
```

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Запуск

```powershell
# 1) Wildberries (скачается с Hugging Face, сэмпл 5000 строк)
python src\analyze.py

# 2) Весь WB (~27k после фильтра меток)
python src\analyze.py --full

# 3) Свой CSV или датасет из GitHub-сборника
python src\analyze.py --source csv --csv-path data\reviews.csv
```

### Как подготовить CSV из GitHub-сборника

1. Открой [релизы](https://github.com/searayeah/russian-sentiment-emotion-datasets/releases) или папки репозитория.
2. Возьми, например, **RuReviews** (отзывы).
3. Приведи к двум колонкам: `text`, `label` (`positive` / `negative`).
4. Положи в `data/reviews.csv` и запусти с `--source csv`.

### Как скачать WB с Kaggle (если без HF)

1. Скачай CSV с [Kaggle](https://www.kaggle.com/datasets/vladkapitsa/wb-review-dataset-russian-e-commerce-sentiment).
2. Сохрани как `data/wb_reviews.csv`.
3. `python src\analyze.py` подхватит локальный файл.

## Что делает пайплайн

1. Загрузка WB или CSV, фильтр пустых текстов
2. Метки WB: rating **1–2 → negative**, **4–5 → positive**, 3 отбрасывается
3. Нормализация (ё→е, URL, пробелы; **«не» не удаляется**)
4. **GroupShuffleSplit по `product_id`** (нет утечки одного товара в train и test)
5. Baseline + TF–IDF + LogisticRegression в Pipeline
6. Матрица ошибок и примеры ошибок
7. LDA для K = 4, 6, 8 + график top-слов
8. `reports/summary.txt`

## Зависимости

```
pandas
scikit-learn
matplotlib
joblib
datasets   # только для первого скачивания WB с Hugging Face
```
