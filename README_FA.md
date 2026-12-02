# سیستم توصیه‌گر ارتقایافته با دانش معنایی (KAR + Gemma 4 E2B محلی + GNResHEA)

<div align="center">

🌐 **[English](README.md)** • **[فارسی](README_FA.md)**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Reference-ACM%20RecSys%20'24-B31B1B?style=flat-square&logo=acm)](https://doi.org/10.1145/3640457.3688104)
[![Dataset](https://img.shields.io/badge/Dataset-MovieLens--1M-blue?style=flat-square)](https://grouplens.org/datasets/movielens/1m/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

پیاده‌سازی پایتورچ یک **سیستم توصیه‌گر ارتقایافته با دانش معنایی** کاملاً محلی (با هزینه `$0` API) با الهام از چارچوب **KAR** (*ACM RecSys '24*، [arXiv:2306.10933](https://arxiv.org/abs/2306.10933)). در این مخزن، دانش جهان‌باز فیلم‌ها و استدلال سلیقه کاربران به‌جای APIهای پولی از مدل محلی **Gemma 4 E2B** (با پرامپت ضدتوهم برای فیلم و استدلال تقابلی `4–5★` در برابر `1–3★` برای کاربر) استخراج شده، ویژگی‌های معنایی آن به‌صورت آفلاین توسط **ستون فقرات فریز شده `ModernBERT-large` مدل `Laya` (1024D)** استخراج می‌شود و از طریق آداپتور پیشنهادی **`GNResHEA`** (پسماند گلوگاهی با گیت حافظ مقیاس) برای جلوگیری از بیش‌برازش کاربران سرد روی بردارهای پُربُعد تطبیق داده می‌شود.

مخزن شامل دو مسیر ارزیابی مکمل و یک داشبورد تعاملی **Streamlit** است:
- **مسیر B (پروتکل رسمی کاربر سرد KAR):** بازتولید دقیق بنچ‌مارک User-ID 90/10 روی `DeepFM`، `DCNv2`، `AutoInt` و `DIN` (`max_hist_len=10`، انکودر `Laya 1024D`) در مقایسه کنترل‌شده با بیس‌لاین رسمی `gpt-3.5-turbo`.
- **مسیر A (`KAR-NCF` روی تفکیک زمانی کاربر گرم):** تلفیق دانش معنایی در مدل پالایش مشارکتی دوشاخه‌ای NeuMF (`GMF` + `MLP`) روی تفکیک زمانی به تفکیک هر کاربر (انکودر `all-MiniLM-L6-v2` 384D و `HybridExpertAdaptor` با اتصال Residual)، همراه با آزمون‌های تخریب خصمانه و امتیازدهی کل کاتالوگ.

---

## معماری سیستم

```mermaid
graph LR
    A[MovieLens-1M<br/>تاریخچه پیش از Split و ژانرها] --> B[Gemma 4 E2B محلی<br/>دانش فیلم و استدلال کاربر]
    B --> C[استخراج‌کننده آفلاین و فریز شده ویژگی<br/>مسیر B: بک‌بون Laya 1024D<br/>مسیر A: MiniLM 384D]
    C --> D[آداپتور MoE نظارت‌شده<br/>GNResHEA · Hybrid MoE]
    D --> E[مدل‌های پایه CTR / CF<br/>DeepFM · DCNv2 · AutoInt · DIN · NCF]
```

> **نکته درباره استفاده از `Laya` به‌عنوان استخراج‌کننده ویژگی:** اگرچه `Laya` در اصل به‌عنوان یک مدل تصمیم‌گیر آموزش دیده است، در این پروژه هدِ تصمیم‌گیری آن کنار گذاشته شده و تنها از ستون فقرات فریز شده `ModernBERT-large` آن (`1024D` با Mean-Pooling و نرمال‌سازی L2) به‌عنوان **استخراج‌کننده آفلاین ویژگی‌های معنایی** استفاده می‌شود — *نه* برای بازیابی شباهت کسینوسی Zero-Shot. آداپتور پایین‌دستی `GNResHEA` یک نگاشت نظارت‌شده از این فضای پُربُعد به فضای مدل‌های پایه CTR یاد می‌گیرد (`--encoder minilm` نیز به‌عنوان جایگزین سبک با دانلود خودکار پشتیبانی می‌شود).

---

## نتایج اصلی (MovieLens-1M، پروتکل کاربر سرد مسیر B)

ارزیابی روی تفکیک بدون نشت User-ID 90/10 (`4,893` کاربر آموزش / `543` اعتبارسنجی / `604` کاربر آزمون دیده‌نشده، `max_hist_len=10`، انکودر `Laya 1024D`، `seed=1234`):

| مدل پایه | بدون دانش — Base (AUC / LogLoss) | Official `gpt-3.5-turbo` + Std HEA | `Gemma 4 E2B` محلی + `GNResHEA` (پیشنهادی) |
| :--- | :---: | :---: | :---: |
| **DeepFM** | `0.7814` / `0.5527` | `0.7859` / `0.5488` | **`0.7871` / `0.5475`** (`+0.72%`) |
| **DCNv2** | `0.7814` / `0.5534` | `0.7866` / `0.5489` | **`0.7873` / `0.5474`** (`+0.75%`) |
| **AutoInt** | `0.7817` / `0.5528` | `0.7861` / `0.5487` | **`0.7868` / `0.5476`** (`+0.65%`) |
| **DIN** | `0.7845` / `0.5497` | `0.7907` / `0.5445` | **`0.7907` / `0.5437`** (`+0.79%`) |

> نتایج کامل مسیر B — شامل مقایسه `Standard HEA` در برابر `Naive Residual HEA`، آزمون هم‌افزایی `RQ5` (`Fact` / `Reas` / `Both`)، تأخیر `RQ6` (`w/ apt` در برابر `w/o apt`) و آزمون‌های `paired t-test` — در فایل‌های `data/processed/kar_protocol_benchmark.csv` و `kar_protocol_ablation.csv` ثبت شده است.

### مسیر A — مدل `KAR-NCF` (تفکیک زمانی کاربر گرم)

روی تفکیک زمانی به تفکیک هر کاربر (حدود ۸۱٪ آموزش / ۹٪ اعتبارسنجی / ۱۰٪ آزمون، `seed=42`) با انکودر `all-MiniLM-L6-v2` (384D) و آداپتور `HybridExpertAdaptor` (`۳` متخصص مشترک + `۳` متخصص اختصاصی در هر شاخه + اتصال Residual)، مدل **KAR-NCF** بردارهای انطباق‌یافته را هم در ضرب عنصری `GMF` و هم در شاخه `MLP` تلفیق می‌کند و برای موجودیت‌های خارج از نمونه ۱۰۰ فیلم / ۱۰۰ کاربر Gemma به‌صورت خودکار روی پروفایل‌های ساختاریافته Train-only fallback می‌کند:

| مدل | Test AUC ↑ | Test LogLoss ↓ | توضیح |
| :--- | :---: | :---: | :--- |
| **Base NCF** | `0.8100` | `0.5350` | مدل پایه NeuMF بدون دانش |
| **KAR-NCF** | **`0.8141`** | **`0.5285`** | بهبود `+0.50%` در AUC ($t = 8.84$, $p = 9.96\times 10^{-19}$) |

در آزمون‌های تخریب دانش (`صفرسازی`: `0.7893`، `نویز گاوسی`: `0.7800`، `جابه‌جایی شناسه‌ها`: `0.7654`) عملکرد مدل به زیر Base NCF سقوط می‌کند (`data/processed/ablation_stats_results.csv`) که استفاده واقعی از سیگنال معنایی را تأیید می‌کند؛ زمان امتیازدهی کل کاتالوگ (`3,883` فیلم) روی GPU به‌طور میانگین `4.00 ms` است.

---

## ساختار مخزن

```text
Phase2_Knowledge_Augmented_RecSys/
├── app/main.py                  # داشبورد تعاملی Streamlit (مسیر A و مسیر B)
├── configs/kar_ml1m_config.yaml # تنظیمات مدل‌ها، LLM و تفکیک داده
├── data/processed/              # فایل‌های CSV نتایج (دیتاست خام و کش‌ها به‌صورت محلی ساخته و gitignore می‌شوند)
├── src/
│   ├── data/                    # پیش‌پردازش زمانی مسیر A و User-ID 90/10 مسیر B
│   ├── knowledge/               # استخراج با Gemma 4 E2B و انکودینگ Laya / MiniLM
│   ├── models/                  # KAR-NCF، HybridExpertAdaptor، FlexibleHEA (GNResHEA) و مدل‌های CTR
│   └── evaluation/              # اجرای بنچ‌مارک، ممیزی RQ5/RQ6، paired t-test و متریک‌ها
├── tests/test_kar_models.py     # تست‌های واحد و یکپارچگی پایتورچ (۱۳ تست)
└── requirements.txt
```

---

## نصب و راه‌اندازی

**پیش‌نیازها:** پایتون `3.11+` و کارت گرافیک CUDA (تست‌شده روی `8 GB+ VRAM`؛ برای تست‌ها و اجراهای کوچک CPU هم کار می‌کند). تمام دستورات زیر را از ریشه مخزن (`Phase2_Knowledge_Augmented_RecSys/`) اجرا کنید.

### ۱. ساخت محیط مجازی و نصب کتابخانه‌ها

```bash
git clone https://github.com/AmirGhz-2030/Phase2_Knowledge_Augmented_RecSys.git
cd Phase2_Knowledge_Augmented_RecSys

python -m venv .venv
# ویندوز: .venv\Scripts\activate | لینوکس/مک: source .venv/bin/activate

# نصب پایتورچ با CUDA 12.1 (یا `pip install torch` برای حالت بدون GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### ۲. دانلود دیتاست (`MovieLens-1M`)

فایل [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) (`ml-1m.zip`) را دانلود کرده و سه فایل `.dat` را **مستقیماً** داخل `data/raw/ml-1m/` قرار دهید (مراقب باشید داخل یک پوشه `ml-1m/` اضافه نمانند):

```text
data/raw/ml-1m/
├── movies.dat
├── ratings.dat
└── users.dat
```

### ۳. مدل‌های پیش‌آموزش‌دیده و LLM محلی

- **استخراج‌کننده ویژگی مسیر B (`Laya`، حدود ۸۴۳ مگابایت):** مدل [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya) را در مسیر `models/laya/` دانلود کنید تا `--encoder laya` به‌صورت محلی بارگذاری شود:
  ```bash
  python -c "from huggingface_hub import snapshot_download; snapshot_download('convaiinnovations/laya', local_dir='models/laya')"
  ```
  *(فایل‌های مورد انتظار: `models/laya/model.safetensors`، `models/laya/encoder/config.json`، `models/laya/tokenizer/`.)*  
  **جایگزین بدون دانلود دستی:** در گام ۳ مسیر B از `--encoder minilm` استفاده کنید؛ مدل `sentence-transformers/all-MiniLM-L6-v2` (که در مسیر A هم استفاده می‌شود) در اولین اجرا خودکار دانلود می‌شود.
- **مدل زبانی محلی (`Gemma 4 E2B` در LM Studio — فقط برای استخراج دانش متنی):**
  1. در نرم‌افزار [LM Studio](https://lmstudio.ai/) مدل `lmstudio-community/gemma-4-E2B-it-GGUF` (نسخه `gemma-4-E2B-it-Q8_0.gguf`، ~5 GB) را دانلود کنید.
  2. آن را با شناسه API `google/gemma-4-e2b` روی سرور محلی `http://localhost:1234/v1` اجرا کنید.
  3. تنظیمات **GPU Offload** = `100%`، **Context Length** = `8192` (حداقل `4096`)، **Max Concurrent Predictions** `>= 8` (یا کاهش `--workers`) و **Separate `reasoning_content` in API** = روشن را اعمال کنید (تنظیمات کامل در `configs/kar_ml1m_config.yaml`).
- **فایل‌های مخزن رسمی KAR (اختیاری):** مسیر B **۱۰۰٪ مستقل** از روی `data/raw/ml-1m/` اجرا می‌شود. فقط اگر می‌خواهید ردیف‌های رقیب `Official gpt-3.5-turbo` را هم بازتولید کنید، فایل‌های `item.klg`، `user.klg` و `begin_index.json` (مربوط به `ml-1m`) را از [مخزن رسمی KAR](https://github.com/YunjiaXi/Open-World-Knowledge-Augmented-Recommendation) در `data/kar_protocol/official_knowledge/` بگذارید.

---

## نحوه اجرا

### مسیر B — پروتکل رسمی کاربر سرد KAR (`DeepFM`، `DCNv2`، `AutoInt`، `DIN`)

```bash
# ۱. پیش‌پردازش بدون نشت User-ID 90/10 (max_hist_len=10) -> data/kar_protocol/proc_data/
python -m src.data.kar_protocol_preprocessor

# ۲. استخراج کامل دانش ML-1M با LM Studio (۳٬۷۰۶ فیلم + ۶٬۰۴۰ کاربر)
#    قابل Resume (ذخیره اتمی هر ۱۰۰ مورد)؛ برای تست سریع از --limit 20 استفاده کنید
python -m src.knowledge.extract_full_ml1m_gemma --part all --workers 8 --max-tokens 180

# ۳. کدگذاری ماتریس‌های دانش -> data/kar_protocol/embeddings/
#    `--encoder laya` (۱۰۲۴ بعدی، نیازمند models/laya/) یا `--encoder minilm` (۳۸۴ بعدی، دانلود خودکار)
python -m src.knowledge.encode_kar_protocol --source gemma --encoder laya --batch-size 16
# اختیاری (فقط در صورت وجود فایل‌های official_knowledge/{item,user}.klg):
# python -m src.knowledge.encode_kar_protocol --source official --encoder laya --batch-size 16

# ۴. اجرای بنچ‌مارک ۴ مدل پایه + ابلیشن RQ5 + تأخیر RQ6 -> data/processed/kar_protocol_*.csv
# اجرای مستقل (فقط Gemma 4 E2B):
python -m src.evaluation.kar_protocol_benchmark --algos DeepFM DCNv2 AutoInt DIN --sources gemma --epochs 15 --seed 1234
# همراه با بیس‌لاین رسمی GPT-3.5 (نیازمند گام ۳ با --source official):
# python -m src.evaluation.kar_protocol_benchmark --algos DeepFM DCNv2 AutoInt DIN --sources official gemma --epochs 15 --seed 1234
```

### مسیر A — نمونه اولیه `KAR-NCF` روی تفکیک زمانی کاربر گرم (اختیاری)

```bash
# ۱. تفکیک زمانی ۹۰/۱۰ به تفکیک هر کاربر -> data/processed/{train,test,movies_clean,users_clean}.csv
python -m src.data.preprocessor

# ۲. (اختیاری) استخراج ۱۰۰ فیلم و ۱۰۰ پروفایل کاربر صرفاً از Train با Gemma 4 E2B در LM Studio
#    اگر LM Studio اجرا نیست این گام را رد کنید؛ گام ۳ خودکار به پروفایل‌های ساختاریافته Train fallback می‌کند.
python -m src.knowledge.production_gemma_pipeline

# ۳. کدگذاری بردارهای ۳۸۴ بعدی (دانلود خودکار all-MiniLM-L6-v2) -> data/knowledge/*.pt
python -m src.knowledge.build_gemma_embeddings

# ۴. آموزش و ارزیابی Base NCF در برابر KAR-NCF (جداسازی ۱۰٪ Val زمانی) -> چک‌پوینت‌ها + kar_benchmark_results.csv
python -m src.evaluation.benchmark

# ۵. اجرای آزمون‌های تخریب خصمانه (Zero / Noise / Shuffled)، paired t-test و Latency کل کاتالوگ
python -m src.evaluation.ablation_and_stats
```

### داشبورد تعاملی و تست‌ها

```bash
# اختیاری: ذخیره وزن‌های DIN مسیر B (نیازمند گام‌های ۱ تا ۳ مسیر B) برای دموی زنده در داشبورد
python -m src.evaluation.export_track_b_demo --epochs 15 --seed 1234

# اجرای استودیوی Streamlit (http://localhost:8502)
# جداول لیدربورد بلافاصله از CSVهای مخزن خوانده می‌شوند؛ دموی زنده به چک‌پوینت‌های تولیدشده نیاز دارد
streamlit run app/main.py --server.port 8502

# اجرای تست‌های واحد و یکپارچگی (مستقل — بدون نیاز به دیتاست، GPU یا LM Studio)
pytest tests/ -v
```

---

## مراجع علمی

- **KAR:** Xi et al., *Towards Open-World Recommendation with Knowledge Augmentation from Large Language Models*, **ACM RecSys '24** ([arXiv:2306.10933](https://arxiv.org/abs/2306.10933) · [مخزن رسمی](https://github.com/YunjiaXi/Open-World-Knowledge-Augmented-Recommendation)).
- **مدل‌های پایه و انکودرها:** `NCF` (WWW '17)، `DeepFM` (IJCAI '17)، `DIN` (KDD '18)، `AutoInt` (CIKM '19)، `DCNv2` (WWW '21)، `ModernBERT` (ACL '25)، `Laya` (ستون فقرات فریز شده `ModernBERT-large`).
- **دیتاست و مدل زبانی:** MovieLens-1M (GroupLens)، Gemma 4 E2B.

---

<div align="center">
  <sub>MIT License • <a href="https://github.com/AmirGhz-2030">@AmirGhz-2030</a></sub>
</div>
