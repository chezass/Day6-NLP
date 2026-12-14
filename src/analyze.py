"""
День 6 · NLP
Предобработка → TF–IDF + sentiment → LDA → отчёт

Источники данных (на выбор):
  1. Wildberries reviews (Kaggle / Hugging Face) — по умолчанию
  2. Любой CSV text + label (в т.ч. из
     https://github.com/searayeah/russian-sentiment-emotion-datasets)

Запуск:
  python src/analyze.py                  # WB с Hugging Face, сэмпл
  python src/analyze.py --source csv     # data/reviews.csv
  python src/analyze.py --full           # полный WB (дольше)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def normalize(text: str) -> str:
    text = str(text).lower().replace("ё", "е")
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def rating_to_label(rating: int) -> str | None:
    """1–2 → negative, 4–5 → positive, 3 (нейтраль) отбрасываем."""
    if rating <= 2:
        return "negative"
    if rating >= 4:
        return "positive"
    return None


def load_wb(sample_size: int | None = 5000) -> pd.DataFrame:
    """
    Wildberries e-commerce sentiment.
    Источник: https://www.kaggle.com/datasets/vladkapitsa/wb-review-dataset-russian-e-commerce-sentiment
    Зеркало HF: Hplss/wb-review-dataset
    """
    local = DATA_DIR / "wb_reviews.csv"
    if local.exists():
        print(f"Читаю локальный файл: {local}")
        df = pd.read_csv(local)
    else:
        print("Скачиваю WB dataset с Hugging Face (Hplss/wb-review-dataset)...")
        from datasets import load_dataset

        ds = load_dataset("Hplss/wb-review-dataset", split="train")
        df = ds.to_pandas()
        df.to_csv(local, index=False)
        print(f"Сохранено в {local}")

    text = df["text"].fillna("").astype(str)
    empty = text.str.strip().eq("")
    text = text.mask(
        empty, (df["pros"].fillna("") + " " + df["cons"].fillna("")).str.strip()
    )
    df = df.assign(text=text)
    df = df[df["text"].str.strip().ne("")].copy()

    df["label"] = df["rating"].map(rating_to_label)
    df = df.dropna(subset=["label"]).copy()

    if sample_size and len(df) > sample_size:
        df = df.sample(sample_size, random_state=SEED).reset_index(drop=True)

    if "product_id" not in df.columns:
        df["product_id"] = np.arange(len(df))

    return df[["text", "label", "product_id", "rating"]].reset_index(drop=True)


def load_csv(path: Path) -> pd.DataFrame:
    """Универсальный CSV: text + label (RuReviews и др. из GitHub-сборника)."""
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    text_col = cols.get("text") or cols.get("review") or cols.get("content")
    label_col = cols.get("label") or cols.get("sentiment") or cols.get("target")
    if text_col is None or label_col is None:
        raise ValueError(
            f"В {path} нужны колонки text и label (или review/sentiment). "
            f"Найдено: {list(df.columns)}"
        )
    out = pd.DataFrame(
        {
            "text": df[text_col].fillna("").astype(str),
            "label": df[label_col].astype(str).str.strip().str.lower(),
        }
    )
    mapping = {
        "pos": "positive",
        "positive": "positive",
        "1": "positive",
        "neg": "negative",
        "negative": "negative",
        "0": "negative",
        "-1": "negative",
    }
    out["label"] = out["label"].map(lambda x: mapping.get(x, x))
    out = out[out["label"].isin(["positive", "negative"])].copy()
    out = out[out["text"].str.strip().ne("")].copy()
    out["product_id"] = np.arange(len(out))
    out["rating"] = np.nan
    return out.reset_index(drop=True)


def audit(df: pd.DataFrame) -> pd.DataFrame:
    print("=== Качество данных ===")
    print("shape:", df.shape)
    print(df.head(3))
    print("\nПропуски:\n", df.isna().sum())
    print("\nКлассы:\n", df["label"].value_counts(dropna=False))
    print("Дубликаты text:", int(df["text"].duplicated().sum()))

    df = df.copy()
    df["text_normalized"] = df["text"].map(normalize)

    print("\n=== Аудит нормализации (5 примеров) ===")
    sample = df.sample(min(5, len(df)), random_state=SEED)
    for _, row in sample.iterrows():
        print(f"  RAW:  {str(row['text'])[:90]}")
        print(f"  NORM: {row['text_normalized'][:90]}\n")

    return df


def make_split(df: pd.DataFrame):
    X = df["text_normalized"]
    y = df["label"]
    groups = df["product_id"]

    n_unique_groups = groups.nunique()
    if n_unique_groups > 50 and n_unique_groups < len(df) * 0.95:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
        train_idx, test_idx = next(gss.split(X, y, groups))
        print(f"Split: GroupShuffleSplit по product_id ({n_unique_groups} групп)")
        return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

    print("Split: stratified train_test_split")
    return train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)


def train_sentiment(df: pd.DataFrame):
    X_train, X_test, y_train, y_test = make_split(df)

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    print("=== Baseline (most_frequent) ===")
    print(classification_report(y_test, baseline.predict(X_test), zero_division=0))

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.98,
                    sublinear_tf=True,
                    max_features=50000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=SEED
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("=== LogisticRegression + TF-IDF ===")
    report = classification_report(y_test, pred, zero_division=0)
    print(report)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, xticks_rotation=45, cmap="Blues", ax=ax
    )
    plt.tight_layout()
    cm_path = REPORTS / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=160)
    plt.close()
    print(f"Матрица ошибок: {cm_path}")

    errors = pd.DataFrame({"text": X_test, "true": y_test, "pred": pred})
    errors = errors[errors["true"] != errors["pred"]]
    print("\n=== Ошибочные примеры ===")
    if errors.empty:
        print("Ошибок на test нет.")
    else:
        print(errors.head(12).to_string(index=False))

    joblib.dump(model, REPORTS / "sentiment_model.joblib")
    return model, y_test, pred, report


def run_lda(df: pd.DataFrame) -> None:
    print("\n=== LDA (несколько K) ===")
    texts = df["text_normalized"]
    if len(texts) > 8000:
        texts = texts.sample(8000, random_state=SEED)

    topic_vectorizer = CountVectorizer(
        max_df=0.90, min_df=3, max_features=20000, ngram_range=(1, 1)
    )
    X_bow = topic_vectorizer.fit_transform(texts)
    terms = topic_vectorizer.get_feature_names_out()

    chosen_k = 6
    best_lda = None

    for k in (4, 6, 8):
        lda = LatentDirichletAllocation(
            n_components=k,
            max_iter=12,
            learning_method="batch",
            random_state=SEED,
        )
        lda.fit(X_bow)
        print(f"\nK = {k}, perplexity = {round(lda.perplexity(X_bow), 2)}")
        for topic_id, weights in enumerate(lda.components_):
            top = weights.argsort()[-10:][::-1]
            print(f"  topic {topic_id}: {', '.join(terms[i] for i in top)}")
        if k == chosen_k:
            best_lda = lda

    n_top = 10
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    for topic_id, weights in enumerate(best_lda.components_):
        top = weights.argsort()[-n_top:][::-1]
        ax = axes[topic_id]
        ax.barh([terms[i] for i in top][::-1], weights[top][::-1], color="steelblue")
        ax.set_title(f"Тема {topic_id}")
    for j in range(chosen_k, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    topic_path = REPORTS / "topic_words.png"
    plt.savefig(topic_path, dpi=160)
    plt.close()
    print(f"\nГрафик тем: {topic_path}")


def write_summary(df: pd.DataFrame, report: object, source: str) -> None:
    lines = [
        "День 6 · NLP — краткий отчёт",
        "=" * 40,
        f"Источник: {source}",
        f"Строк после фильтра: {len(df)}",
        f"Классы: {df['label'].value_counts().to_dict()}",
        "",
        "Источники данных:",
        "  - WB: Kaggle wb-review-dataset-russian-e-commerce-sentiment",
        "        / Hugging Face Hplss/wb-review-dataset",
        "  - Альтернатива: CSV из github.com/searayeah/russian-sentiment-emotion-datasets",
        "    (RuReviews, RuSentiment, SentiRuEval и др.)",
        "",
        "Предобработка: lower, ё→е, URL→токен, пробелы; отрицания сохранены",
        "Метки WB: rating 1–2 → negative, 4–5 → positive, 3 отброшен",
        "Split: GroupShuffleSplit по product_id (WB) / stratify (CSV)",
        "TF-IDF внутри Pipeline; test не участвовал в подборе",
        "",
        "Метрики (test):",
        str(report),
        "",
        "LDA: K ∈ {4, 6, 8}, визуализация K=6",
        "",
        "Ограничения: сэмпл корпуса; без лемматизации; темы — интерпретация",
        "Следующий шаг: pymorphy3/spaCy, кросс-валидация только на train",
    ]
    path = REPORTS / "summary.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nОтчёт: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 6 NLP pipeline")
    parser.add_argument(
        "--source",
        choices=["wb", "csv"],
        default="wb",
        help="wb = Wildberries (HF/Kaggle), csv = data/reviews.csv",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=DATA_DIR / "reviews.csv",
        help="Путь к CSV при --source csv",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Взять весь WB без сэмпла (медленнее)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=5000,
        help="Размер сэмпла WB (по умолчанию 5000)",
    )
    args = parser.parse_args()

    if args.source == "wb":
        sample = None if args.full else args.sample
        df = load_wb(sample_size=sample)
        source_name = "Wildberries (Hplss/wb-review-dataset)"
    else:
        df = load_csv(args.csv_path)
        source_name = str(args.csv_path)

    df = audit(df)
    _, _, _, report = train_sentiment(df)
    run_lda(df)
    write_summary(df, report, source_name)
    print("\nГотово.")


if __name__ == "__main__":
    main()
