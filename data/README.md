# داده‌ها

## data/raw/sentiment_dataset/
دیتاست `Persian-Food-Sentiment` (train/validation/test) که توسط کاربر آپلود شد.
- فرمت: `text,label` (label: 0 = منفی, 1 = مثبت)
- حجم: train=56700، validation=6300، test=7000 (balanced 50/50)
- کاربرد: آموزش مدل Sentiment (Logistic Regression + TF-IDF) در مراحل بعدی

## data/raw/demo_reviews.csv
دیتای دموی دستی برای تست کامل pipeline روی سناریوی واقعی (چون این دیتاست فیلد product_name ندارد).
- فرمت: `product_name,review_text,rating,date`
- ۶ محصول نمونه (کباب کوبیده، پیتزا پپرونی، قهوه لاته، سالاد سزار، ساندویچ مرغ، دسر تیرامیسو)، هرکدام ۶ تا ۸ نظر با طیف نظرات مثبت/منفی/ترکیبی و آسپکت‌های مختلف (طعم، ارسال، بسته‌بندی، قیمت، سرویس)

## data/processed/
در مراحل بعدی برای خروجی پیش‌پردازش‌شده استفاده می‌شود.
