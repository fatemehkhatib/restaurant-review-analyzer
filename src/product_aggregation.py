"""
product_aggregation.py
تجمیع نتایج sentiment و آسپکت در سطح جمله به سطح محصول.

برای هر محصول:
- درصد رضایت کلی = نسبت جملات positive به کل جملات مربوط به اون محصول
- به ازای هر آسپکت: تعداد اشاره، تعداد مثبت/منفی و درصد رضایت همون آسپکت
- لیست نقاط قوت (آسپکت‌هایی با درصد رضایت بالا) و نقاط ضعف (درصد رضایت پایین)
  با حذف آسپکت‌هایی که تعداد اشاره‌شون خیلی کمه (داده ناکافی)

در پایان هم یک خلاصه‌ی مقایسه‌ای بین همه‌ی محصولات ساخته می‌شه.
"""

import csv
import json
import argparse
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASPECTS_PATH = PROJECT_ROOT / "config" / "aspects.json"

# آستانه‌ها برای تشخیص نقطه قوت/ضعف
STRENGTH_THRESHOLD = 70.0   # درصد رضایت >= این مقدار -> نقطه قوت
WEAKNESS_THRESHOLD = 50.0   # درصد رضایت <= این مقدار -> نقطه ضعف
MIN_MENTIONS = 2            # حداقل تعداد اشاره برای این‌که آسپکت قابل‌اعتماد باشه


def _load_aspect_keys() -> list[str]:
    with open(ASPECTS_PATH, encoding="utf-8") as f:
        return list(json.load(f).keys())


def _load_aspect_labels() -> dict:
    with open(ASPECTS_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: v["label_fa"] for k, v in raw.items()}


def aggregate(input_path: str) -> dict:
    aspect_keys = _load_aspect_keys()
    aspect_labels = _load_aspect_labels()

    # ساختار: product -> {"sentences": [...], "aspects": {key: {"pos":0,"neg":0}}}
    products = defaultdict(lambda: {
        "total": 0,
        "positive": 0,
        "ratings": [],
        "aspects": {k: {"positive": 0, "negative": 0, "total": 0} for k in aspect_keys},
    })

    with open(input_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            product = row["product_name"]
            data = products[product]
            is_positive = row["sentiment"] == "positive"

            data["total"] += 1
            data["positive"] += int(is_positive)
            if row.get("rating"):
                try:
                    data["ratings"].append(float(row["rating"]))
                except ValueError:
                    pass

            for key in aspect_keys:
                if row.get(key) == "1":
                    data["aspects"][key]["total"] += 1
                    if is_positive:
                        data["aspects"][key]["positive"] += 1
                    else:
                        data["aspects"][key]["negative"] += 1

    result = {}
    for product, data in products.items():
        satisfaction_pct = round(100 * data["positive"] / data["total"], 1) if data["total"] else 0.0
        avg_rating = round(sum(data["ratings"]) / len(data["ratings"]), 2) if data["ratings"] else None

        aspects_summary = {}
        strengths, weaknesses, insufficient_data = [], [], []
        for key, counts in data["aspects"].items():
            total = counts["total"]
            if total == 0:
                continue
            pct = round(100 * counts["positive"] / total, 1)
            aspects_summary[key] = {
                "label_fa": aspect_labels[key],
                "mentions": total,
                "positive": counts["positive"],
                "negative": counts["negative"],
                "satisfaction_pct": pct,
            }
            if total < MIN_MENTIONS:
                insufficient_data.append(key)
            elif pct >= STRENGTH_THRESHOLD:
                strengths.append(key)
            elif pct <= WEAKNESS_THRESHOLD:
                weaknesses.append(key)

        # مرتب‌سازی نقاط قوت/ضعف بر اساس تعداد اشاره (مهم‌ترین‌ها اول)
        strengths.sort(key=lambda k: aspects_summary[k]["mentions"], reverse=True)
        weaknesses.sort(key=lambda k: aspects_summary[k]["mentions"], reverse=True)

        result[product] = {
            "total_sentences": data["total"],
            "positive_sentences": data["positive"],
            "satisfaction_pct": satisfaction_pct,
            "avg_rating": avg_rating,
            "aspects": aspects_summary,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "insufficient_data_aspects": insufficient_data,
        }

    # خلاصه‌ی مقایسه‌ای بین محصولات
    ranking = sorted(result.items(), key=lambda kv: kv[1]["satisfaction_pct"], reverse=True)
    comparison = {
        "ranking": [
            {"product_name": name, "satisfaction_pct": info["satisfaction_pct"]}
            for name, info in ranking
        ],
        "best_product": ranking[0][0] if ranking else None,
        "worst_product": ranking[-1][0] if ranking else None,
    }

    return {"products": result, "comparison": comparison}


def _main():
    parser = argparse.ArgumentParser(description="تجمیع sentiment/آسپکت در سطح محصول")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    summary = aggregate(args.input)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"خلاصه‌ی {len(summary['products'])} محصول در {args.output} ذخیره شد.")


if __name__ == "__main__":
    _main()
