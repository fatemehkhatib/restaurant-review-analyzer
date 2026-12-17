"""
recommendation.py
تولید خلاصه‌ی نقاط قوت/ضعف و پیشنهاد بهبود، به صورت قانون‌محور
(rule-based)، بر اساس خروجی product_aggregation.py.

نسخه‌ی فعلی کاملا مبتنی بر قالب (template) ثابت فارسی است.
استفاده از LLM برای نوشتن خلاصه‌ی طبیعی‌تر به‌جای این قالب‌ها،
به‌صورت یک گزینه‌ی پیشرفته/اختیاری برای آینده نگه داشته شده و
در این مرحله پیاده‌سازی نشده است.
"""

import json
import argparse
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# توضیح کوتاه هر آسپکت وقتی به عنوان نقطه قوت ظاهر می‌شود
STRENGTH_PHRASES = {
    "taste": "طعم خوشمزه و دلپذیر",
    "price": "قیمت‌گذاری مناسب و ارزش خرید بالا",
    "delivery": "ارسال و زمان تحویل سریع و مناسب",
    "packaging": "بسته‌بندی مرتب و باکیفیت",
    "service": "برخورد مناسب و محترمانه‌ی پرسنل",
    "ingredient_quality": "مواد اولیه‌ی تازه و باکیفیت",
}

# توضیح کوتاه هر آسپکت وقتی به عنوان نقطه ضعف ظاهر می‌شود
WEAKNESS_PHRASES = {
    "taste": "طعم نامناسب یا نامتناسب با انتظار مشتری",
    "price": "قیمت بالا نسبت به کیفیت/کمیت دریافتی",
    "delivery": "تاخیر در ارسال یا زمان تحویل نامناسب",
    "packaging": "بسته‌بندی ضعیف یا آسیب‌دیده هنگام تحویل",
    "service": "برخورد نامناسب یا ضعیف پرسنل",
    "ingredient_quality": "کیفیت پایین یا کهنگی مواد اولیه",
}

# پیشنهاد مشخص بهبود برای هر آسپکت وقتی نقطه ضعف است
RECOMMENDATION_TEMPLATES = {
    "taste": "دستور پخت و میزان ادویه/نمک این محصول را بازبینی کنید تا طعم آن با سلیقه‌ی اکثر مشتریان همخوانی بیشتری داشته باشد.",
    "price": "قیمت‌گذاری این محصول را نسبت به رقبا بازبینی کنید یا کیفیت/کمیت آن را متناسب با قیمت فعلی افزایش دهید.",
    "delivery": "فرآیند آماده‌سازی و ارسال این محصول را بررسی کنید؛ بهبود زمان‌بندی پیک یا اولویت‌دهی به بسته‌بندی سریع‌تر می‌تواند مؤثر باشد.",
    "packaging": "نوع بسته‌بندی این محصول را تقویت کنید (مثلا استفاده از ظروف درزگیرشده یا مقاوم‌تر) تا در حین حمل آسیب نبیند یا نریزد.",
    "service": "آموزش پرسنل مرتبط با این محصول (پذیرش سفارش، پاسخگویی تلفنی) را برای برخورد محترمانه‌تر با مشتریان تقویت کنید.",
    "ingredient_quality": "کنترل کیفیت و تازگی مواد اولیه‌ی این محصول را جدی‌تر پیگیری کنید، به‌خصوص از نظر زمان نگهداری و دمای مناسب.",
}


def _join_fa(items: list[str]) -> str:
    """اتصال طبیعی یک لیست فارسی با «و» قبل از آیتم آخر."""
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return "، ".join(items[:-1]) + " و " + items[-1]


def generate_product_report(product_name: str, data: dict) -> dict:
    strengths = data["strengths"]
    weaknesses = data["weaknesses"]
    satisfaction_pct = data["satisfaction_pct"]

    if strengths:
        strengths_summary = (
            f"نقاط قوت «{product_name}» شامل "
            f"{_join_fa([STRENGTH_PHRASES[k] for k in strengths])} است."
        )
    else:
        strengths_summary = f"برای «{product_name}» با داده‌ی فعلی نقطه قوت مشخصی (با اطمینان کافی) شناسایی نشد."

    if weaknesses:
        weaknesses_summary = (
            f"نقاط ضعف «{product_name}» شامل "
            f"{_join_fa([WEAKNESS_PHRASES[k] for k in weaknesses])} است."
        )
        recommendations = [RECOMMENDATION_TEMPLATES[k] for k in weaknesses]
    else:
        weaknesses_summary = f"برای «{product_name}» با داده‌ی فعلی نقطه ضعف قابل‌توجهی شناسایی نشد."
        recommendations = [
            f"روند فعلی «{product_name}» رضایت‌بخش است؛ همین کیفیت را حفظ کنید و برای جمع‌آوری نظرات بیشتر تلاش کنید تا تحلیل دقیق‌تر شود."
        ]

    return {
        "product_name": product_name,
        "satisfaction_pct": satisfaction_pct,
        "strengths_summary": strengths_summary,
        "weaknesses_summary": weaknesses_summary,
        "recommendations": recommendations,
    }


def generate_overall_summary(comparison: dict, product_reports: dict) -> str:
    ranking = comparison["ranking"]
    if not ranking:
        return "داده‌ای برای مقایسه محصولات وجود ندارد."

    best = ranking[0]
    worst = ranking[-1]

    lines = [
        f"از بین {len(ranking)} محصول بررسی‌شده، «{best['product_name']}» با {best['satisfaction_pct']}٪ "
        f"رضایت بالاترین بازخورد را دارد و «{worst['product_name']}» با {worst['satisfaction_pct']}٪ "
        f"بیشترین نیاز به بهبود را دارد."
    ]

    # رایج‌ترین آسپکتِ ضعف در کل محصولات (اولویت بهبود در سطح کل مجموعه)
    weakness_counter = Counter()
    for name, report in product_reports.items():
        for key in report.get("_weakness_keys", []):
            weakness_counter[key] += 1

    if weakness_counter:
        common_key, count = weakness_counter.most_common(1)[0]
        if count > 1:
            lines.append(
                f"رایج‌ترین نقطه ضعف مشترک بین محصولات، «{WEAKNESS_PHRASES[common_key]}» است "
                f"که در {count} محصول دیده شده و بهتر است در اولویت بهبود کل مجموعه قرار بگیرد."
            )

    return " ".join(lines)


def generate_all_reports(aggregation_path: str) -> dict:
    with open(aggregation_path, encoding="utf-8") as f:
        agg = json.load(f)

    product_reports = {}
    for name, data in agg["products"].items():
        report = generate_product_report(name, data)
        report["_weakness_keys"] = data["weaknesses"]  # برای محاسبه خلاصه کلی، در خروجی نهایی حذف می‌شود
        product_reports[name] = report

    overall_summary = generate_overall_summary(agg["comparison"], product_reports)

    # حذف فیلد کمکی قبل از خروجی نهایی
    for report in product_reports.values():
        report.pop("_weakness_keys", None)

    return {
        "products": product_reports,
        "overall_summary": overall_summary,
        "ranking": agg["comparison"]["ranking"],
    }


def _main():
    parser = argparse.ArgumentParser(description="تولید گزارش و پیشنهاد قانون‌محور")
    parser.add_argument("--input", required=True, help="خروجی product_aggregation.py")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    result = generate_all_reports(args.input)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(result["overall_summary"])
    print()
    for name, report in result["products"].items():
        print(f"=== {name} (رضایت: {report['satisfaction_pct']}٪) ===")
        print(report["strengths_summary"])
        print(report["weaknesses_summary"])
        for rec in report["recommendations"]:
            print(f"  پیشنهاد: {rec}")
        print()


if __name__ == "__main__":
    _main()
