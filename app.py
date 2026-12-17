"""
app.py
رابط کاربری تحت وب با Streamlit برای سیستم تحلیل نظرات مشتریان رستوران/کافه.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.aspect_extraction import extract_aspects, load_aspects  # noqa: E402
from src.preprocessing import preprocess, split_sentences  # noqa: E402
from src.product_aggregation import (  # noqa: E402
    MIN_MENTIONS,
    STRENGTH_THRESHOLD,
    WEAKNESS_THRESHOLD,
    _load_aspect_keys,
    _load_aspect_labels,
)
from src.recommendation import WEAKNESS_PHRASES, generate_product_report  # noqa: E402
from src.sentiment_model import load_model, predict_sentiment  # noqa: E402

DEFAULT_DEMO_CSV = PROJECT_ROOT / "data" / "raw" / "demo_reviews.csv"
DEFAULT_REPORTS_JSON = PROJECT_ROOT / "data" / "processed" / "product_reports.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.joblib"
DEFAULT_ASPECTS_PATH = PROJECT_ROOT / "config" / "aspects.json"


def apply_rtl_and_style() -> None:
    """تنظیم راست‌به‌چپ (RTL) و استایل تمیز برای رابط کاربری فارسی."""
    st.markdown(
        """
        <style>
            .stApp {
                direction: RTL;
                text-align: right;
            }
            [data-testid="stSidebar"] {
                direction: RTL;
                text-align: right;
            }
            .stMarkdown, .stText, p, h1, h2, h3, h4, label {
                text-align: right !important;
            }
            [data-testid="stMetric"] {
                text-align: right;
                border: 1px solid rgba(128, 128, 128, 0.2);
                border-radius: 10px;
                padding: 12px 16px;
            }
            .rec-box {
                border-right: 4px solid #2b6cb0;
                background-color: rgba(43, 108, 176, 0.08);
                padding: 10px 14px;
                border-radius: 6px;
                margin-bottom: 8px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_cached_model(model_path: str):
    return load_model(model_path)


@st.cache_data
def get_cached_aspects(aspects_path: str):
    return load_aspects(aspects_path)


def _status_badge(satisfaction_pct: float, weaknesses_count: int) -> str:
    if satisfaction_pct >= 80 and weaknesses_count == 0:
        return "عالی"
    if satisfaction_pct >= 65 and weaknesses_count <= 1:
        return "قابل‌قبول (نیازمند توجه)"
    return "نیاز به بهبود"


def _extract_active_aspect_keys(detected: object) -> set[str]:
    if isinstance(detected, dict):
        return {str(k) for k, v in detected.items() if v == 1 or v is True}
    if isinstance(detected, Iterable) and not isinstance(detected, (str, bytes)):
        return {str(item) for item in detected}
    return set()


def _build_overall_summary(
    ranking: list[dict], weakness_counter: Counter[str]
) -> str:
    if not ranking:
        return "داده‌ای برای مقایسه محصولات وجود ندارد."

    best = ranking[0]
    worst = ranking[-1]
    parts = [
        f"از بین {len(ranking)} محصول بررسی‌شده، «{best['product_name']}» با {best['satisfaction_pct']}٪ "
        f"رضایت بالاترین بازخورد را دارد و «{worst['product_name']}» با {worst['satisfaction_pct']}٪ "
        f"بیشترین نیاز به بهبود را دارد."
    ]

    if weakness_counter:
        common_key, count = weakness_counter.most_common(1)[0]
        if count > 1 and common_key in WEAKNESS_PHRASES:
            parts.append(
                f"رایج‌ترین نقطه ضعف مشترک بین محصولات، «{WEAKNESS_PHRASES[common_key]}» است "
                f"که در {count} محصول دیده شده و بهتر است در اولویت بهبود کل مجموعه قرار بگیرد."
            )

    return " ".join(parts)


def run_pipeline_on_dataframe(df: pd.DataFrame) -> dict:
    """اجرای مراحل پیش‌پردازش، آسپکت، سنتیمنت، تجمیع و پیشنهاد روی DataFrame خام."""
    required_cols = {"product_name", "review_text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"ستون‌های الزامی در فایل وجود ندارند: {', '.join(sorted(missing))}"
        )

    clean_df = df.dropna(subset=["product_name", "review_text"]).copy()
    clean_df["product_name"] = clean_df["product_name"].astype(str).str.strip()
    clean_df["review_text"] = clean_df["review_text"].astype(str).str.strip()
    clean_df = clean_df[
        (clean_df["product_name"] != "") & (clean_df["review_text"] != "")
    ]

    if clean_df.empty:
        raise ValueError("هیچ ردیف معتبر با نام محصول و متن نظر پیدا نشد.")

    sentence_rows: list[dict] = []
    has_rating = "rating" in clean_df.columns
    has_date = "date" in clean_df.columns

    for review_id, row in enumerate(clean_df.itertuples(index=False), start=1):
        product_name = getattr(row, "product_name")
        review_text = getattr(row, "review_text")
        rating_val = getattr(row, "rating", "") if has_rating else ""
        date_val = getattr(row, "date", "") if has_date else ""

        cleaned_review = preprocess(review_text)
        if not cleaned_review:
            continue

        sentences = split_sentences(cleaned_review) or [cleaned_review]
        for sentence_id, sent in enumerate(sentences, start=1):
            sentence_rows.append(
                {
                    "review_id": review_id,
                    "product_name": product_name,
                    "sentence_id": sentence_id,
                    "sentence_text": sent,
                    "rating": rating_val,
                    "date": date_val,
                }
            )

    if not sentence_rows:
        raise ValueError("پس از پیش‌پردازش، هیچ جمله معناداری باقی نماند.")

    model = get_cached_model(str(DEFAULT_MODEL_PATH))
    aspects_cfg = get_cached_aspects(str(DEFAULT_ASPECTS_PATH))
    aspect_keys = _load_aspect_keys()
    aspect_labels = _load_aspect_labels()

    texts = [r["sentence_text"] for r in sentence_rows]
    sentiment_preds = predict_sentiment(texts, pipeline=model)

    products_stats: dict[str, dict] = {}
    for row_data, pred in zip(sentence_rows, sentiment_preds):
        prod = row_data["product_name"]
        if prod not in products_stats:
            products_stats[prod] = {
                "total_sentences": 0,
                "positive_sentences": 0,
                "ratings": [],
                "aspects": {
                    k: {"positive": 0, "negative": 0, "total": 0} for k in aspect_keys
                },
            }

        p_stat = products_stats[prod]
        is_pos = pred["sentiment"] == "positive"
        p_stat["total_sentences"] += 1
        p_stat["positive_sentences"] += int(is_pos)

        raw_rating = row_data.get("rating")
        if raw_rating is not None and str(raw_rating).strip() != "":
            try:
                p_stat["ratings"].append(float(raw_rating))
            except (ValueError, TypeError):
                pass

        detected = extract_aspects(row_data["sentence_text"], aspects_cfg)
        active_keys = _extract_active_aspect_keys(detected)

        for key in aspect_keys:
            if key in active_keys:
                p_stat["aspects"][key]["total"] += 1
                if is_pos:
                    p_stat["aspects"][key]["positive"] += 1
                else:
                    p_stat["aspects"][key]["negative"] += 1

    aggregated_products: dict[str, dict] = {}
    product_reports: dict[str, dict] = {}
    weakness_counter: Counter[str] = Counter()

    for prod, stat in products_stats.items():
        total = stat["total_sentences"]
        pos = stat["positive_sentences"]
        sat_pct = round(100 * pos / total, 1) if total else 0.0
        avg_rating = (
            round(sum(stat["ratings"]) / len(stat["ratings"]), 2)
            if stat["ratings"]
            else None
        )

        aspects_summary = {}
        strengths, weaknesses, insufficient = [], [], []
        for key, counts in stat["aspects"].items():
            a_total = counts["total"]
            if a_total == 0:
                continue
            a_pct = round(100 * counts["positive"] / a_total, 1)
            aspects_summary[key] = {
                "label_fa": aspect_labels.get(key, key),
                "mentions": a_total,
                "positive": counts["positive"],
                "negative": counts["negative"],
                "satisfaction_pct": a_pct,
            }
            if a_total < MIN_MENTIONS:
                insufficient.append(key)
            elif a_pct >= STRENGTH_THRESHOLD:
                strengths.append(key)
            elif a_pct <= WEAKNESS_THRESHOLD:
                weaknesses.append(key)

        strengths.sort(key=lambda k: aspects_summary[k]["mentions"], reverse=True)
        weaknesses.sort(key=lambda k: aspects_summary[k]["mentions"], reverse=True)

        agg_item = {
            "total_sentences": total,
            "positive_sentences": pos,
            "satisfaction_pct": sat_pct,
            "avg_rating": avg_rating,
            "aspects": aspects_summary,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "insufficient_data_aspects": insufficient,
        }
        aggregated_products[prod] = agg_item

        report = generate_product_report(prod, agg_item)
        report["avg_rating"] = avg_rating
        report["total_sentences"] = total
        report["strength_labels"] = [aspect_labels.get(k, k) for k in strengths]
        report["weakness_labels"] = [aspect_labels.get(k, k) for k in weaknesses]
        report["aspects_detail"] = aspects_summary
        product_reports[prod] = report

        for w_key in weaknesses:
            weakness_counter[w_key] += 1

    ranking_tuples = sorted(
        aggregated_products.items(),
        key=lambda kv: kv[1]["satisfaction_pct"],
        reverse=True,
    )
    ranking = [
        {"product_name": name, "satisfaction_pct": info["satisfaction_pct"]}
        for name, info in ranking_tuples
    ]

    comparison = {
        "ranking": ranking,
        "best_product": ranking[0]["product_name"] if ranking else None,
        "worst_product": ranking[-1]["product_name"] if ranking else None,
    }

    overall_summary = _build_overall_summary(ranking, weakness_counter)

    return {
        "products": product_reports,
        "overall_summary": overall_summary,
        "ranking": ranking,
        "comparison": comparison,
    }


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(uploaded_file)
    raise ValueError("فرمت فایل پشتیبانی نمی‌شود. لطفاً فایل CSV یا Excel انتخاب کنید.")


def render_comparison_table(data: dict) -> pd.DataFrame:
    rows = []
    rank_map = {
        item["product_name"]: idx + 1
        for idx, item in enumerate(data.get("ranking", []))
    }
    for name, rep in data["products"].items():
        strengths_str = (
            "، ".join(rep.get("strength_labels", []))
            if rep.get("strength_labels")
            else "ثبت نشده"
        )
        weaknesses_str = (
            "، ".join(rep.get("weakness_labels", []))
            if rep.get("weakness_labels")
            else "مورد قابل‌توجهی نیست"
        )
        avg_r = rep.get("avg_rating")
        avg_r_str = f"{avg_r:.2f}" if isinstance(avg_r, (int, float)) else "—"
        total_s = rep.get("total_sentences", "—")
        rows.append(
            {
                "رتبه": rank_map.get(name, 999),
                "محصول": name,
                "درصد رضایت": rep["satisfaction_pct"],
                "میانگین امتیاز": avg_r_str,
                "تعداد جمله": total_s,
                "نقاط قوت": strengths_str,
                "نقاط ضعف": weaknesses_str,
                "وضعیت": _status_badge(
                    rep["satisfaction_pct"], len(rep.get("weakness_labels", []))
                ),
            }
        )

    comp_df = pd.DataFrame(rows).sort_values(
        by=["رتبه", "درصد رضایت"], ascending=[True, False]
    )
    display_df = comp_df.drop(columns=["رتبه"]).copy()
    display_df["درصد رضایت"] = display_df["درصد رضایت"].map(lambda x: f"{x}٪")
    st.dataframe(display_df, width="stretch", hide_index=True)
    return comp_df


def render_satisfaction_chart(ranking: list[dict]) -> None:
    if not ranking:
        return
    chart_df = pd.DataFrame(ranking).rename(
        columns={"product_name": "محصول", "satisfaction_pct": "درصد رضایت"}
    )
    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            x=alt.X(
                "درصد رضایت:Q",
                title="درصد رضایت (%)",
                scale=alt.Scale(domain=[0, 100]),
            ),
            y=alt.Y("محصول:N", title="محصول", sort="-x"),
            color=alt.Color(
                "درصد رضایت:Q",
                title="درصد رضایت",
                scale=alt.Scale(scheme="tealblues"),
            ),
            tooltip=[
                alt.Tooltip("محصول:N", title="محصول"),
                alt.Tooltip("درصد رضایت:Q", title="درصد رضایت (%)"),
            ],
        )
        .properties(height=max(220, len(chart_df) * 45))
    )
    st.altair_chart(chart, width="stretch")


def render_product_card(name: str, rep: dict) -> None:
    st.markdown(f"### {name} — رضایت: **{rep['satisfaction_pct']}٪**")
    st.write(rep["strengths_summary"])
    st.write(rep["weaknesses_summary"])

    aspects_detail = rep.get("aspects_detail")
    if aspects_detail:
        asp_rows = [
            {
                "آسپکت": a_info["label_fa"],
                "تعداد اشاره": a_info["mentions"],
                "مثبت": a_info["positive"],
                "منفی": a_info["negative"],
                "درصد رضایت آسپکت": f"{a_info['satisfaction_pct']}٪",
            }
            for a_info in aspects_detail.values()
        ]
        if asp_rows:
            st.dataframe(pd.DataFrame(asp_rows), width="stretch", hide_index=True)

    st.markdown("**پیشنهادهای بهبود:**")
    for rec in rep.get("recommendations", []):
        st.markdown(f'<div class="rec-box">• {rec}</div>', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="تحلیل نظرات مشتریان رستوران و کافه",
        page_icon="🍽️",
        layout="wide",
    )
    apply_rtl_and_style()

    st.title("🍽️ سیستم تحلیل نظرات مشتریان رستوران و کافه")
    st.caption(
        "تحلیل احساسات و موضوعات (Aspect) در سطح جمله، تجمیع بر اساس محصول و ارائه پیشنهاد بهبود"
    )

    with st.sidebar:
        st.header("منبع داده")
        source_mode = st.radio(
            "انتخاب ورودی:",
            options=["دیتای دمو آماده", "آپلود فایل CSV / Excel"],
            index=0,
        )
        uploaded_file = None
        if source_mode == "آپلود فایل CSV / Excel":
            uploaded_file = st.file_uploader(
                "فایل خود را انتخاب کنید",
                type=["csv", "xlsx", "xls"],
                help="ستون‌های الزامی: product_name و review_text (ستون‌های rating و date اختیاری هستند)",
            )

    try:
        if source_mode == "آپلود فایل CSV / Excel":
            if uploaded_file is None:
                st.info("لطفاً یک فایل CSV یا Excel از منوی کناری آپلود کنید.")
                return
            raw_df = load_uploaded_file(uploaded_file)
            results = run_pipeline_on_dataframe(raw_df)
        elif DEFAULT_DEMO_CSV.exists():
            demo_df = pd.read_csv(DEFAULT_DEMO_CSV)
            results = run_pipeline_on_dataframe(demo_df)
        elif DEFAULT_REPORTS_JSON.exists():
            with open(DEFAULT_REPORTS_JSON, encoding="utf-8") as f:
                results = json.load(f)
        else:
            st.error("فایل دیتای دمو پیدا نشد.")
            return
    except Exception as exc:
        st.error(f"خطا در پردازش داده‌ها: {exc}")
        return

    ranking = results.get("ranking", [])
    products = results.get("products", {})

    st.subheader("خلاصه کلی مجموعه")
    st.info(results.get("overall_summary", ""))

    if ranking:
        best = ranking[0]
        worst = ranking[-1]
        avg_all = round(
            sum(item["satisfaction_pct"] for item in ranking) / len(ranking), 1
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("تعداد محصولات", len(ranking))
        c2.metric("میانگین رضایت محصولات", f"{avg_all}٪")
        c3.metric("بهترین بازخورد", best["product_name"], f"{best['satisfaction_pct']}٪")
        c4.metric(
            "بیشترین نیاز به بهبود",
            worst["product_name"],
            f"{worst['satisfaction_pct']}٪",
        )

    st.subheader("جدول مقایسه‌ای محصولات")
    render_comparison_table(results)

    st.subheader("نمودار مقایسه درصد رضایت محصولات")
    render_satisfaction_chart(ranking)

    st.divider()

    st.subheader("جزئیات و پیشنهادهای بهبود به تفکیک محصول")
    options = ["همه محصولات"] + list(products.keys())
    selected = st.selectbox("محصول مورد نظر را انتخاب کنید:", options=options)

    if selected == "همه محصولات":
        for prod_name, prod_rep in products.items():
            render_product_card(prod_name, prod_rep)
            st.markdown("---")
    else:
        render_product_card(selected, products[selected])


if __name__ == "__main__":
    main()