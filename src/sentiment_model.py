"""
sentiment_model.py
آموزش مدل تحلیل احساسات (مثبت/منفی) با TF-IDF + Logistic Regression
روی دیتاست Persian-Food-Sentiment، و پیش‌بینی sentiment برای جملات جدید.
"""

import csv
import argparse
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report

from preprocessing import preprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.joblib"
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "sentiment_dataset" / "train.csv"
DEFAULT_VAL_PATH = PROJECT_ROOT / "data" / "processed" / "sentiment_dataset" / "validation.csv"
DEFAULT_TEST_PATH = PROJECT_ROOT / "data" / "processed" / "sentiment_dataset" / "test.csv"


def _load_dataset(path: str) -> tuple[list[str], list[int]]:
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["text"])
            labels.append(int(row["label"]))
    return texts, labels


def build_pipeline() -> Pipeline:
    """TF-IDF (کلمه + کاراکتر n-gram برای مقاومت در برابر غلط‌های املایی رایج) + Logistic Regression."""
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=3,
        max_features=50000,
        sublinear_tf=True,
    )
    classifier = LogisticRegression(
        max_iter=1000,
        C=5.0,
        class_weight="balanced",
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def train(
    train_path: str = DEFAULT_TRAIN_PATH,
    val_path: str = DEFAULT_VAL_PATH,
    test_path: str = DEFAULT_TEST_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
) -> dict:
    train_texts, train_labels = _load_dataset(train_path)
    val_texts, val_labels = _load_dataset(val_path)
    test_texts, test_labels = _load_dataset(test_path)

    pipeline = build_pipeline()
    pipeline.fit(train_texts, train_labels)

    metrics = {}
    for name, texts, labels in [
        ("validation", val_texts, val_labels),
        ("test", test_texts, test_labels),
    ]:
        preds = pipeline.predict(texts)
        metrics[name] = {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro"),
        }
        metrics[f"{name}_report"] = classification_report(
            labels, preds, target_names=["negative", "positive"]
        )

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return metrics


def load_model(model_path: str = DEFAULT_MODEL_PATH) -> Pipeline:
    return joblib.load(model_path)


def predict_sentiment(
    texts: list[str], pipeline: Pipeline | None = None, model_path: str = DEFAULT_MODEL_PATH
) -> list[dict]:
    """
    پیش‌بینی sentiment برای یک لیست متن (معمولا جملات پیش‌پردازش‌شده).
    خروجی: لیستی از dict با label ('positive'/'negative') و احتمال مربوطه.
    """
    if pipeline is None:
        pipeline = load_model(model_path)

    cleaned = [preprocess(t) for t in texts]
    preds = pipeline.predict(cleaned)
    probs = pipeline.predict_proba(cleaned)

    results = []
    for pred, prob in zip(preds, probs):
        label = "positive" if pred == 1 else "negative"
        confidence = prob[1] if pred == 1 else prob[0]
        results.append({"sentiment": label, "confidence": round(float(confidence), 4)})
    return results


def _main():
    parser = argparse.ArgumentParser(description="آموزش مدل sentiment")
    parser.add_argument("--train", default=str(DEFAULT_TRAIN_PATH))
    parser.add_argument("--val", default=str(DEFAULT_VAL_PATH))
    parser.add_argument("--test", default=str(DEFAULT_TEST_PATH))
    parser.add_argument("--model-out", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()

    metrics = train(args.train, args.val, args.test, args.model_out)
    for split in ["validation", "test"]:
        print(f"\n=== {split} ===")
        print(f"accuracy: {metrics[split]['accuracy']:.4f}")
        print(f"f1_macro: {metrics[split]['f1_macro']:.4f}")
        print(metrics[f"{split}_report"])
    print(f"\nمدل ذخیره شد در: {args.model_out}")


if __name__ == "__main__":
    _main()
