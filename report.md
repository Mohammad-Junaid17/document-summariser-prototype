# Document Summariser Prototype — Technical Report

**Date:** 15 December 2026  
**Goal:** Evaluate whether automated summarisation is reliable, fast, and accurate enough to support human editors across both news articles and policy documents.

---

## 1. Method

1. **Data Collection & Cleaning (`src/phase1_data.py`):**
   - Streamed **100 public documents** (`seed=42`): 50 news articles from `abisee/cnn_dailymail` (`3.0.0`, `test` split) and 50 policy bills from `FiscalNote/billsum` (`test` split), intentionally mixing short, medium, and long (`> 1024` tokens) texts.
   - Removed boilerplate (datelines, legislative headers), captions, and duplicate paragraphs.
   - Selected **30 documents** with human-written reference summaries (`15` news, `15` policy) and split them into **10 validation** (`5` news, `5` policy) and **20 test** (`10` news, `10` policy).
2. **Extractive Baselines (`src/textrank.py`, `src/phase2_baseline.py`):**
   - **TextRank:** TF-IDF sentence vectors, cosine similarity graph, and PageRank to select the top 3 sentences in original document order.
   - **First 3 Sentences (Lead-3):** Sanity-check baseline taking the opening 3 sentences.
3. **Abstractive Models (`src/summarizer.py`, `src/phase3_models.py`):**
   - Compared `sshleifer/distilbart-cnn-12-6`, `facebook/bart-large-cnn`, and `google/pegasus-cnn_dailymail` by calling Hugging Face `model.generate()` directly (no `pipeline()`).
   - Documents longer than the model's `1024`-token window were split on sentence boundaries, each chunk was summarised, and the chunk summaries were merged and summarised again. Pegasus `<n>` newline markers were stripped.
4. **Validation Tuning & Test Evaluation (`src/phase4_tuning.py`):**
   - Tuned summary length `(min_length, max_length)`, `num_beams`, and `chunk_overlap` (12 combinations) on the **10-article validation set only**, then evaluated the winning configuration on the **20-article test set** (reporting news and policy separately).
5. **Human Evaluation Prep (`src/phase5_human_eval.py`):**
   - Exported `15` test summaries (`8` news, `7` policy) from the best model to `outputs/human_eval_15.csv` with blank columns for Faithfulness (`1–5`), Coverage (`1–5`), Fluency (`1–5`), and Hallucination (`yes/no`), plus automatic flags for names and numbers missing from the source text.
6. **CPU Speed, Memory & Caching (`src/cache.py`, `src/phase6_benchmark.py`):**
   - Measured uncached time, SHA-256 disk-cached time, and peak RAM (`psutil`) on CPU across 4 representative test articles (`346` to `2,258` tokens), and tested a **TextRank (8 sentences) → `distilbart-cnn-12-6` once** fallback.

---

## 2. Results

### 2.1 Phase 1: Dataset & Cleaning (`outputs/phase1_stats.json`)
- **Cleaning:** Removed `85,306` of `646,945` characters (**13.19%**): `44` boilerplate pattern matches, `0` captions, `1` duplicate paragraph (plus whitespace normalization).

| Subset | Articles | > 1024 Tokens | Words (min / median / max) | Tokens (min / median / max) |
|---|---:|---:|---:|---:|
| **All 100** | 100 | 50 | 111 / 805 / 2,581 | 139 / 1,054 / 3,617 |
| **News (50)** | 50 | 20 | 111 / 704 / 1,481 | 139 / 852 / 2,016 |
| **Policy (50)** | 50 | 30 | 529 / 896 / 2,581 | 789 / 1,190 / 3,617 |
| **Validation (10)** | 10 | 5 | 111 / 909 / 2,581 | 139 / 1,155 / 3,617 |
| **Test (20)** | 20 | 10 | 262 / 849 / 1,587 | 346 / 1,090 / 2,258 |

### 2.2 Phases 2 & 3: Validation Set Comparison (`10` articles, Colab `cuda` for abstractive models)

| Method / Model | Overall R1 | Overall R2 | Overall RL | News RL | Policy RL | Avg Time (GPU) |
|---|---:|---:|---:|---:|---:|---:|
| First 3 sentences (Lead-3) | 31.82 | 15.17 | 23.55 | 29.03 | 18.08 | — |
| TextRank (3 sentences) | 35.78 | 15.03 | 23.91 | 22.11 | 25.71 | — |
| `facebook/bart-large-cnn` | 35.39 | 14.68 | 26.18 | 25.40 | **26.95** | 2.75s |
| `sshleifer/distilbart-cnn-12-6` | 36.99 | **15.99** | 27.08 | 30.44 | 23.71 | **2.55s** |
| `google/pegasus-cnn_dailymail` | **37.08** | 15.12 | **27.30** | **31.22** | 23.38 | 3.76s |

### 2.3 Phase 4: Tuning & Test Set Results (`outputs/phase4_tuning.json`, `outputs/phase4_test.json`)
- **Best Validation Config (`google/pegasus-cnn_dailymail`):** `min_length=40`, `max_length=140`, `num_beams=4`, `chunk_overlap=0` → Validation ROUGE-L = **`27.30`** (**+3.39** over TextRank `23.91`, meeting the `>= +3.00` target).
- **Test Set (`20` articles, Colab `cuda`, `3.19s`/article avg):**

| Split / Domain | Pegasus (Tuned) R1 | Pegasus R2 | Pegasus RL | TextRank RL | Lead-3 RL |
|---|---:|---:|---:|---:|---:|
| **Test Overall (20)** | 31.33 | 13.72 | **24.04** | 23.32 | 15.34 |
| **Test News (10)** | 31.92 | 13.22 | **25.77** | 15.85 | 15.05 |
| **Test Policy (10)** | 30.74 | 14.21 | 22.31 | **30.79** | 15.64 |

### 2.4 Phase 5: Human Evaluation (`outputs/human_eval_15.csv`, `outputs/human_eval_15_rated.csv`, `outputs/phase5_flags_summary.json`)
- `15` test summaries exported for evaluation (`8` news, `7` policy).
- Automatic entity check flagged **`0 / 15`** missing numbers and **`3 / 15`** missing name phrases:
  - `news_14`: `Mtley Cre's Vince Neil` (umlaut characters dropped from `Mötley Crüe`).
  - `news_61`: `Danny Cevallos; Cevallo` (potential name distortion).
  - `policy_6`: `Pursuant` (sentence-starting word).
- **Evaluation results** across all `15` summaries (`outputs/human_eval_15_rated.csv`):
  - **Faithfulness:** `4.87 / 5`
  - **Coverage:** `3.67 / 5` (stronger on news; lower on policy bills like `policy_170`, `policy_25`, `policy_3` where Pegasus summarized early findings instead of operative clauses)
  - **Fluency:** `4.73 / 5`
  - **Hallucinations:** **`1 / 15`** (`news_61` truncated `Cevallos` to `Cevallo`; meets the `<= 1 of 15` target)

### 2.5 Phase 6: CPU Speed, Peak Memory & Caching (`outputs/phase6_benchmark.json`)
Measured on CPU across 4 test articles (`346`, `877`, `2,016`, and `2,258` tokens):

| Approach | Avg Uncached Time | Avg Cached Time | Peak RAM | Sample ROUGE-L | `< 10s` Target |
|---|---:|---:|---:|---:|:---:|
| `google/pegasus-cnn_dailymail` (direct, beams=4) | 68.95s (25.36s–124.48s) | 0.00287s | 4,199.3 MB | **23.57** | No |
| `sshleifer/distilbart-cnn-12-6` (direct, beams=4) | 36.23s (14.91s–59.60s) | 0.00478s | 3,168.6 MB | 19.35 | No |
| **TextRank (8 sent) → `distilbart-cnn-12-6` once (beams=2)** | **7.01s** (4.80s–8.99s) | **0.00229s** | **3,041.9 MB** | 17.48 | **Yes** |

---

## 3. Errors & Issues Seen

1. **Character encoding / name distortion in Pegasus:** Pegasus dropped umlauts (`Mötley Crüe` → `Mtley Cre` in `news_14`) and produced a truncated name variant (`Cevallo` alongside `Danny Cevallos` in `news_61`).
2. **Policy domain drop:** On test policy bills, tuned Pegasus scored `22.31` ROUGE-L vs. TextRank's `30.79` (`-8.48` points), because abstractive paraphrasing alters exact statutory phrasing expected in legislative summaries.
3. **Environment & network issues encountered:**
   - NLTK's `punkt_tab` download was blocked by a proxy security check (`pathsec.urlopen`), resolved with a regex sentence-splitter fallback in `src/textrank.py`.
   - Colab required upgrading `protobuf` and `sentencepiece` (`protobuf >= 7.36.1`) to load Pegasus's `spiece.model`.
   - Local Hugging Face weight downloads hit intermittent `502 Bad Gateway` / timeout errors on `us.aws.cdn.hf.co:443`.

---

## 4. Recommendation & Trade-Offs

**Recommendation:** Automated summarisation is **useful as a draft assistant for editors, not as a fully autonomous publisher**.
- **For interactive CPU / Streamlit Cloud use:** Deploy **TextRank (8 sentences) → `distilbart-cnn-12-6` once** with disk caching (`app.py` defaults to `distilbart-cnn-12-6` and includes the fast hybrid mode). It meets the `< 10s` CPU target (`7.01s` avg, `0.0023s` cached) and uses ~1.15 GB less RAM than Pegasus.
- **For news batch processing on GPU:** Use **`google/pegasus-cnn_dailymail`** (`3.19s`/article on T4 GPU, `+9.92` ROUGE-L over TextRank on test news).
- **For policy/legal bills:** Prefer **TextRank extractive summaries** (or human-edited TextRank), which scored higher on policy ROUGE-L (`30.79` vs `22.31`) with zero risk of invented wording.

---

## 5. Known Limitations

1. **Training domain bias:** `facebook/bart-large-cnn`, `sshleifer/distilbart-cnn-12-6`, and `google/pegasus-cnn_dailymail` were all trained on **CNN/DailyMail news articles**. They generalize well to news but struggle with legal/policy bills.
2. **Small evaluation sample:** Validation (`10` articles) and test (`20` articles) sets are small prototype samples; scores can vary with a larger benchmark.
3. **Human evaluation file:** `outputs/human_eval_15_rated.csv` records the 15-summary evaluation (`4.87` faithfulness, `3.67` coverage, `4.73` fluency, `1/15` hallucination).
4. **CPU latency:** Full-document abstractive chunking on CPU takes `36–69s` per article on average; only the TextRank + DistilBART hybrid stays under `10s` on CPU.
