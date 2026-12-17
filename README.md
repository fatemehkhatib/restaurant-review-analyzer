# 🍽️ سیستم تحلیل نظرات مشتریان رستوران و کافه

سامانه‌ای مبتنی بر پردازش زبان فارسی (NLP) و یادگیری ماشین برای تحلیل نظرات مشتریان در سطح **محصول**، استخراج نقاط قوت و ضعف بر اساس موضوعات کلیدی (**Aspect**)، محاسبه درصد رضایت و ارائه پیشنهادهای بهبود عملی برای صاحبان رستوران، کافه و فست‌فود.

## ✨ ویژگی‌های کلیدی

* **پیش‌پردازش متن فارسی:** پاکسازی نویز و کشیدگی حروف، نرمال‌سازی با `hazm` و تقسیم نظرات به جمله‌های مستقل.
* **استخراج موضوع (Aspect Extraction):** شناسایی موضوعاتی مانند طعم، کیفیت مواد اولیه، ارسال، بسته‌بندی، قیمت و برخورد پرسنل بر اساس پیکربندی `config/aspects.json`.
* **تحلیل احساسات (Sentiment Analysis):** مدل `TF-IDF + Logistic Regression` آموزش‌دیده روی دیتاست `Persian-Food-Sentiment`.
* **تجمیع محصول‌محور:** گروه‌بندی نتایج بر اساس `product_name` برای مقایسه محصولات و تشخیص بهترین/بدترین بازخوردها.
* **پیشنهاد بهبود هوشمند (قانون‌محور):** تولید توصیه‌های مشخص برای رفع نقاط ضعف هر محصول و اولویت‌بندی کل مجموعه.
* **رابط کاربری تحت وب (Streamlit):** آپلود فایل `CSV` یا `Excel`، جدول مقایسه‌ای، نمودار درصد رضایت و بررسی جزئیات هر محصول با منوی کشویی.

## 📁 ساختار پروژه

```text
restaurant-review-analyzer/
├── config/
│   └── aspects.json
├── data/
│   ├── raw/
│   │   ├── demo_reviews.csv
│   │   └── sentiment_dataset/
│   └── processed/
├── src/
│   ├── preprocessing.py
│   ├── aspect_extraction.py
│   ├── sentiment_model.py
│   ├── product_aggregation.py
│   └── recommendation.py
├── models/
│   └── sentiment_model.joblib
├── app.py
├── requirements.txt
└── README.md
```

## 🚀 نصب و راه‌اندازی

### ۱. کلون کردن ریپازیتوری و ساخت محیط مجازی

```bash
git clone [https://github.com/](https://github.com/)<USERNAME>/restaurant-review-analyzer.git
cd restaurant-review-analyzer

python -m venv .venv
# لینوکس / مک:
source .venv/bin/activate
# ویندوز (PowerShell):
.venv\Scripts\Activate.ps1
```

### ۲. نصب وابستگی‌ها

```bash
pip install -r requirements.txt
```

### ۳. اجرای رابط کاربری Streamlit

```bash
streamlit run app.py
```

پس از اجرا، می‌توانید از **دیتای دمو آماده** استفاده کنید یا فایل `CSV` / `Excel` خود را آپلود نمایید.

## 📥 فرمت فایل ورودی

فایل ورودی (`CSV` یا `Excel`) باید شامل ستون‌های زیر باشد:

| نام ستون | وضعیت | توضیح | مثال |
| :--- | :---: | :--- | :--- |
| `product_name` | الزامی | نام غذا، نوشیدنی یا محصول منو | `کباب کوبیده` |
| `review_text` | الزامی | متن نظر مشتری | `طعمش عالی بود ولی دیر رسید` |
| `rating` | اختیاری | امتیاز عددی مشتری | `4` |
| `date` | اختیاری | تاریخ ثبت نظر | `1403/09/01` |

## ⚙️ اجرای مرحله‌به‌مرحله از خط فرمان (CLI)

در صورت نیاز به اجرای مستقل ماژول‌ها:

```bash
# پیش‌پردازش نظرات محصول‌محور
python src/preprocessing.py --mode product --input data/raw/demo_reviews.csv --output data/processed/demo_reviews_processed.csv

# آموزش مجدد مدل تحلیل احساسات
python src/sentiment_model.py

# تجمیع نتایج در سطح محصول
python src/product_aggregation.py --input data/processed/demo_reviews_sentiment.csv --output data/processed/product_aggregation.json

# تولید گزارش و پیشنهادها
python src/recommendation.py --input data/processed/product_aggregation.json --output data/processed/product_reports.json
```

## 🛠️ سفارشی‌سازی

* **کلمات کلیدی و موضوعات:** فایل `config/aspects.json` را ویرایش کنید.
* **آستانه‌های قوت و ضعف:** مقادیر `STRENGTH_THRESHOLD`، `WEAKNESS_THRESHOLD` و `MIN_MENTIONS` را در `src/product_aggregation.py` تغییر دهید.