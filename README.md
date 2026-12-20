# Mid Scan – رفع التطبيق على الإنترنت (Render مجاناً)

## 1) ارفعي الملفات على GitHub
- اعملي حساب على github.com لو مش عندك.
- New repository ← اسم مثلاً `midscan` ← Create.
- Add file ← Upload files ← ارفعي كل ملفات الفولدر ده.
- لو عندك `eg_drugs.sqlite` و `medicines.json` و `image_62b8922b.jpg` ارفعيهم كمان في نفس المكان.
- **ماترفعيش ملف `.env` أبداً** (فيه المفتاح).

## 2) اربطي Render
- ادخلي render.com وسجلي بحساب GitHub.
- New + ← Blueprint ← اختاري الـ repo بتاع midscan ← هيقرأ `render.yaml` لوحده.
- هيطلب قيمة `GEMINI_API_KEY`: حطي مفتاح Gemini هنا (مش في أي ملف).
- Apply ← استني دقيقتين ← هيديكي رابط زي `https://midscan.onrender.com`.

## ملاحظات
- الكاميرا والموقع (GPS) بيشتغلوا لأن Render بيدي رابط https.
- الخطة المجانية بتنام بعد 15 دقيقة من غير استخدام، وأول فتح بعدها بياخد حوالي 30 ثانية.
- حسابات المستخدمين (data/users.json) بتتمسح لما السيرفر يعيد التشغيل في الخطة المجانية.
