"""
aspect_extraction.py
تشخیص آسپکت(های) مطرح‌شده در یک جمله، بر اساس تطبیق کلمه کلیدی
(keyword matching) با استفاده از لیست تعریف‌شده در config/aspects.json.

هر جمله می‌تواند صفر، یک یا چند آسپکت داشته باشد (مثلا جمله‌ی
«دیر رسید و سرد بود» هم به ارسال و هم به کیفیت مواد اولیه اشاره دارد).
"""

import csv
import json
import argparse
from pathlib import Path

from preprocessing import normalize_text

DEFAULT_ASPECTS_PATH = Path(__file__).resolve().parent.parent / "config" / "aspects.json"


def load_aspects(aspects_path: str = DEFAULT_ASPECTS_PATH) -> dict:
    """
    بارگذاری تعریف آسپکت‌ها از JSON و نرمال‌سازی کلمات کلیدی
    (تا با متنِ نرمال‌شده‌ی نظرات سازگار باشند).
    """
    with open(aspects_path, encoding="utf-8") as f:
        raw = json.load(f)

    aspects = {}
    for aspect_key, info in raw.items():
        normalized_keywords = sorted(
            {normalize_text(kw) for kw in info["keywords"]},
            key=len,
            reverse=True,  # کلمات/عبارات بلندتر اول چک بشن
        )
        aspects[aspect_key] = {
            "label_fa": info["label_fa"],
            "keywords": normalized_keywords,
        }
    return aspects


def extract_aspects(sentence_text: str, aspects: dict) -> list[str]:
    """
    برگرداندن لیست کلیدهای آسپکتی که در جمله تطبیق پیدا کرده‌اند.
    تطبیق به صورت substring روی متنِ نرمال‌شده انجام می‌شود (ساده و کافی
    برای این مرحله؛ در آینده قابل ارتقا به تطبیق مبتنی بر توکن است).
    """
    matched = []
    for aspect_key, info in aspects.items():
        if any(keyword in sentence_text for keyword in info["keywords"]):
            matched.append(aspect_key)
    return matched


def process_file(input_path: str, output_path: str, aspects_path: str = DEFAULT_ASPECTS_PATH) -> int:
    """
    خواندن خروجیِ مرحله‌ی پیش‌پردازش (سطح جمله) و افزودن ستون آسپکت(ها)
    به هر ردیف. خروجی هم به صورت wide (یک ستون boolean برای هر آسپکت)
    و هم ستون matched_aspects (برای خوانایی) دارد.
    """
    aspects = load_aspects(aspects_path)
    aspect_keys = list(aspects.keys())

    rows_written = 0
    with open(input_path, encoding="utf-8") as f_in, open(
        output_path, "w", encoding="utf-8", newline=""
    ) as f_out:
        reader = csv.DictReader(f_in)
        fieldnames = reader.fieldnames + aspect_keys + ["matched_aspects"]
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            matched = extract_aspects(row["sentence_text"], aspects)
            for key in aspect_keys:
                row[key] = int(key in matched)
            row["matched_aspects"] = "|".join(matched)
            writer.writerow(row)
            rows_written += 1
    return rows_written


def _main():
    parser = argparse.ArgumentParser(description="استخراج آسپکت از جملات نظرات")
    parser.add_argument("--input", required=True, help="خروجی preprocessing (سطح جمله)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--aspects", default=str(DEFAULT_ASPECTS_PATH))
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    n = process_file(args.input, args.output, args.aspects)
    print(f"{n} جمله پردازش شد و ستون‌های آسپکت در {args.output} ذخیره شد.")


if __name__ == "__main__":
    _main()
