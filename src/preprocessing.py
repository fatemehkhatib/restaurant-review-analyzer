"""
preprocessing.py
پاکسازی و نرمال‌سازی متن نظرات فارسی + تقسیم به جمله.

این ماژول دو کاربرد دارد:
1. پاکسازی/نرمال‌سازی ساده‌ی متن (برای دیتاست آموزشی sentiment که هر ردیفش
   یک متن کوتاه است).
2. پاکسازی + نرمال‌سازی + تقسیم به جمله برای نظرات محصول‌محور (دیتای دمو)
   که در مراحل بعدی (استخراج آسپکت و sentiment) در سطح جمله پردازش می‌شوند.
"""

import re
import csv
import argparse
from pathlib import Path

from hazm import Normalizer, sent_tokenize

_normalizer = Normalizer()

# کاراکترهای تکراری (کشیدگی) مثل «خییییلی» یا «عالیهههه»
_REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{2,}")
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)
_MULTI_SPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """حذف URL، ایموجی، کشیدگی حروف و فاصله‌های اضافه."""
    if not isinstance(text, str):
        return ""
    text = _URL_PATTERN.sub(" ", text)
    text = _EMOJI_PATTERN.sub(" ", text)
    # کشیدگی حروف را به یک حرف تکرار محدود می‌کنیم (خییییلی -> خیلی)
    text = _REPEATED_CHAR_PATTERN.sub(r"\1", text)
    text = _MULTI_SPACE_PATTERN.sub(" ", text).strip()
    return text


def normalize_text(text: str) -> str:
    """نرمال‌سازی نویسه‌های فارسی/عربی، نیم‌فاصله، اعداد و... با hazm."""
    return _normalizer.normalize(text)


def preprocess(text: str) -> str:
    """پایپ‌لاین کامل پاکسازی + نرمال‌سازی (برای متن‌های کوتاه/آموزشی)."""
    return normalize_text(clean_text(text))


def split_sentences(text: str) -> list[str]:
    """تقسیم متنِ پاکسازی‌شده به جمله‌ها."""
    sentences = sent_tokenize(text)
    # حذف جمله‌های خیلی کوتاه/خالی که معمولا نویز هستن
    return [s.strip() for s in sentences if len(s.strip()) > 1]


def preprocess_sentiment_dataset(input_path: str, output_path: str) -> int:
    """
    پیش‌پردازش دیتاست آموزشی sentiment (ستون‌های text,label).
    خروجی: همان ساختار با متنِ پاکسازی‌شده.
    """
    rows_written = 0
    with open(input_path, encoding="utf-8") as f_in, open(
        output_path, "w", encoding="utf-8", newline=""
    ) as f_out:
        reader = csv.DictReader(f_in)
        writer = csv.DictWriter(f_out, fieldnames=["text", "label"])
        writer.writeheader()
        for row in reader:
            cleaned = preprocess(row["text"])
            if not cleaned:
                continue
            writer.writerow({"text": cleaned, "label": row["label"]})
            rows_written += 1
    return rows_written


def preprocess_product_reviews(input_path: str, output_path: str) -> int:
    """
    پیش‌پردازش نظرات محصول‌محور (ستون‌های product_name,review_text,rating,date).
    خروجی در سطح جمله: هر ردیف = یک جمله از یک نظر، به همراه شناسه نظر.
    """
    rows_written = 0
    with open(input_path, encoding="utf-8") as f_in, open(
        output_path, "w", encoding="utf-8", newline=""
    ) as f_out:
        reader = csv.DictReader(f_in)
        writer = csv.DictWriter(
            f_out,
            fieldnames=[
                "review_id",
                "product_name",
                "sentence_id",
                "sentence_text",
                "rating",
                "date",
            ],
        )
        writer.writeheader()
        for review_id, row in enumerate(reader, start=1):
            cleaned = preprocess(row["review_text"])
            if not cleaned:
                continue
            sentences = split_sentences(cleaned) or [cleaned]
            for sentence_id, sentence in enumerate(sentences, start=1):
                writer.writerow(
                    {
                        "review_id": review_id,
                        "product_name": row["product_name"],
                        "sentence_id": sentence_id,
                        "sentence_text": sentence,
                        "rating": row.get("rating", ""),
                        "date": row.get("date", ""),
                    }
                )
                rows_written += 1
    return rows_written


def _main():
    parser = argparse.ArgumentParser(description="پیش‌پردازش نظرات فارسی")
    parser.add_argument("--mode", choices=["sentiment", "product"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "sentiment":
        n = preprocess_sentiment_dataset(args.input, args.output)
    else:
        n = preprocess_product_reviews(args.input, args.output)
    print(f"{n} ردیف پردازش و در {args.output} ذخیره شد.")


if __name__ == "__main__":
    _main()
