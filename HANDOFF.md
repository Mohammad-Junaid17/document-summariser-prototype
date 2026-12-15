# HANDOFF.md — Document Summariser Prototype

## 1. Project Brief & Goal
- **Goal:** Build a Document Summariser Prototype to help a content team evaluate whether automated summarisation is reliable enough to support editors.
- **Due Date:** 21 December 2026.
- **Audience / Style:** First-year student project — keep code simple, readable, and explain each step in plain words.

## 2. Rules
- Work **one phase at a time**. After each phase, show the results and wait for the user to say `"continue"`.
- Use Python in a `.venv`, with Hugging Face. Call `model.generate()` directly (do not use `pipeline()`).
- Use **relative paths** and use a GPU **only if one is available** (`torch.cuda.is_available()`), so the project also runs in Google Colab.
- **Never invent** results, ratings, or summaries. If something fails, report it honestly.
- Set random seeds (`42`) and record package versions.
- Maintain `HANDOFF.md` after every small step so another AI can continue from the folder alone.
- Save outputs as they are produced so finished work is not rerun.
- Windows PowerShell commands; always use `.venv\Scripts\python.exe` (no activation needed).
- Use `psutil` to measure memory on Windows.
- Ask before installing system software or deleting files.

## 3. Environment & Hardware Check
- **Folder:** `C:\Projects\summariser` (Not inside OneDrive)
- **Python:** 3.12.4
- **Free Disk (C:):** 94.83 GB
- **Total RAM:** 13.75 GB
- **NVIDIA GPU:** None detected (`nvidia-smi` not found; local runs use CPU).

## 4. Phases Overview
- **Phase 1 (Data):** Collect 100 public articles (news from `abisee/cnn_dailymail` 3.0.0 test split, policy from `FiscalNote/billsum`) via streaming. Mix short and long (many > 1024 tokens). Keep 30 with human summaries (15 news, 15 policy), split into 10 validation and 20 test. Remove boilerplate, captions, duplicate paragraphs; report removals and length stats.
- **Phase 2 (Baseline):** Build TextRank extractive summarisation. Score ROUGE-1, ROUGE-2, ROUGE-L. Also score "first 3 sentences" sanity check.
- **Phase 3 (Abstractive Models):** Compare `facebook/bart-large-cnn`, `google/pegasus-cnn_dailymail`, `sshleifer/distilbart-cnn-12-6`. Split long docs on sentence boundaries within model token limit, summarise chunks, merge and summarise again. Remove `<n>` from Pegasus output. Note Colab instructions if too slow on CPU.
- **Phase 4 (Tuning):** On validation set only, tune summary length, beam size, chunk overlap with a small grid. Target: beat TextRank on ROUGE-L by >= 3 points. Run test set and report news and policy separately.
- **Phase 5 (Human Evaluation):** Create CSV of 15 test summaries from best model with source text and blank columns for faithfulness, coverage, fluency (1-5) and hallucination (yes/no). Flag names and numbers missing from source. Target: <= 1 of 15 with hallucination.
- **Phase 6 (Speed & Memory):** On CPU, measure time and peak memory per article. Add caching keyed on text, model, and settings. Target: < 10s. Report cached/uncached times. Fallback: TextRank key sentences -> distilbart once. Propose cost/speed trade-off.
- **Phase 7 (Deliverables):** Clean notebook in `notebooks/` running top-to-bottom, Streamlit `app.py` (default `distilbart`), and `report.md` using only real results.

## 5. Current Status
- **Done:**
  - System check completed (`Python 3.12.4`, `94.83 GB` free disk, `13.75 GB` RAM, CPU-only).
  - Created folders (`src/`, `data/`, `outputs/`, `notebooks/`), `.gitignore`, `requirements.txt`, `.venv`, `src/utils.py`, and `src/phase1_data.py`.
  - **Phase 1 (Data)** completed: collected & cleaned 100 articles (`data/articles_100.json`), created 30-article evaluation set (`data/eval_30.json`), split into `data/val_10.json` (10) and `data/test_20.json` (20). Recorded package versions in `outputs/environment.json` and stats in `outputs/phase1_stats.json`.
  - **Phase 2 (Baseline)** completed: implemented TextRank (`src/textrank.py`) and Lead-3 sanity check (`src/phase2_baseline.py`), scored ROUGE-1, ROUGE-2, and ROUGE-L on validation and test splits (`outputs/phase2_baseline.json`).
  - **Phase 3 (Abstractive Models)** completed in Colab (`cuda`): compared `sshleifer/distilbart-cnn-12-6`, `facebook/bart-large-cnn`, and `google/pegasus-cnn_dailymail` on `val_10.json` (`outputs/phase3_models.json`).
  - **Phase 4 (Tuning & Test)** completed in Colab (`cuda`): tuned `google/pegasus-cnn_dailymail` across 12 grid configs on `data/val_10.json` (`outputs/phase4_tuning.json`), then evaluated the best config on `data/test_20.json` (`outputs/phase4_test.json`).
  - **Phase 5 (Human Evaluation CSV)** completed: generated `outputs/human_eval_15.csv` (15 test summaries: 8 news, 7 policy) with blank rating columns and automatic flags for missing names/numbers (`outputs/phase5_flags_summary.json`).
  - **Phase 6 (Speed & Memory on CPU + Caching)** completed (`outputs/phase6_benchmark.json`): benchmarked `pegasus-cnn_dailymail` (direct), `distilbart-cnn-12-6` (direct), and `TextRank (8 sentences) -> distilbart-cnn-12-6` (fallback) on 4 sample test articles on CPU with SHA-256 disk caching (`src/cache.py`).
  - **Phase 7 (Deliverables)** completed: created `notebooks/summariser_prototype.ipynb` (verified top-to-bottom), `app.py` (Streamlit UI defaulting to `sshleifer/distilbart-cnn-12-6`), and `report.md` (written from real results only).
- **In Progress:** None — all 7 phases complete! User only needs to fill in their manual ratings in `outputs/human_eval_15.csv` if desired.
- **Next:** Ready for submission / presentation (due 21 December 2026).

## 6. How to Run
```powershell
# Phase 1: Collect and clean data (already run; outputs saved in data/ and outputs/)
.\.venv\Scripts\python.exe -m src.phase1_data

# Phase 2: Run TextRank and Lead-3 baseline
.\.venv\Scripts\python.exe -m src.phase2_baseline

# Phase 3: Run 3 abstractive models on validation set (recommended in Colab GPU)
.\.venv\Scripts\python.exe -m src.phase3_models

# Phase 4: Tune on validation set and evaluate on test set (recommended in Colab GPU)
.\.venv\Scripts\python.exe -m src.phase4_tuning

# Phase 5: Generate human evaluation CSV (15 test summaries + missing name/number flags)
.\.venv\Scripts\python.exe -m src.phase5_human_eval

# Phase 6: Measure CPU speed, peak memory, caching, and TextRank + distilbart fallback
.\.venv\Scripts\python.exe -m src.phase6_benchmark

# Phase 7: Launch Streamlit app
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 7. Results So Far
### Phase 1: Data Collection & Cleaning
- **Dataset:** 100 articles (50 news from `abisee/cnn_dailymail` 3.0.0 `test`, 50 policy from `FiscalNote/billsum` `test`), streamed with `seed=42`.
- **Cleaning:** Removed 85,306 of 646,945 characters (**13.19%**): 44 boilerplate matches, 0 captions, 1 duplicate paragraph (plus whitespace normalization).
- **Length Stats (after cleaning):**
  - **All 100:** 50 over 1024 tokens | Words: min 111, median 805, mean 885.5, max 2,581 | Tokens: min 139, median 1,054, mean 1,176.1, max 3,617
  - **News (50):** 20 over 1024 tokens | Tokens: min 139, median 852, mean 875.6, max 2,016
  - **Policy (50):** 30 over 1024 tokens | Tokens: min 789, median 1,190, mean 1,476.6, max 3,617
  - **Validation (10: 5 news, 5 policy):** 5 over 1024 tokens | Tokens: min 139, median 1,155, mean 1,245.6, max 3,617
  - **Test (20: 10 news, 10 policy):** 10 over 1024 tokens | Tokens: min 346, median 1,090, mean 1,177.5, max 2,258

### Phase 2: Baseline (TextRank vs. First-3-Sentences)
- **Validation (10 articles):**
  - **TextRank (3 sentences):** R1 = `35.78`, R2 = `15.03`, RL = `23.91` (News RL `22.11`, Policy RL `25.71`)
  - **First 3 sentences:** R1 = `31.82`, R2 = `15.17`, RL = `23.55` (News RL `29.03`, Policy RL `18.08`)
- **Test (20 articles):**
  - **TextRank (3 sentences):** R1 = `33.21`, R2 = `14.71`, RL = `23.32` (News RL `15.85`, Policy RL `30.79`)
  - **First 3 sentences:** R1 = `20.58`, R2 = `8.02`, RL = `15.34` (News RL `15.05`, Policy RL `15.64`)

### Phase 3: Abstractive Models (Validation, 10 articles, Colab `cuda`)
- **`sshleifer/distilbart-cnn-12-6`:** R1 = `36.99`, R2 = `15.99`, RL = `27.08` (News RL `30.44`, Policy RL `23.71`) | Total `25.53s` (`2.55s`/article)
- **`facebook/bart-large-cnn`:** R1 = `35.39`, R2 = `14.68`, RL = `26.18` (News RL `25.40`, Policy RL `26.95`) | Total `27.52s` (`2.75s`/article)
- **`google/pegasus-cnn_dailymail`:** R1 = `37.08`, R2 = `15.12`, RL = `27.30` (News RL `31.22`, Policy RL `23.38`) | Total `37.60s` (`3.76s`/article)

### Phase 4: Tuning & Test Evaluation (`google/pegasus-cnn_dailymail`, Colab `cuda`)
- **Validation Grid (12 configs on 10 articles):**
  - Best config: `min_length=40, max_length=140, num_beams=4, chunk_overlap=0` -> R1 = `37.08`, R2 = `15.12`, **RL = `27.30`** (`+3.39` over TextRank Val RL `23.91`, meeting the `>= +3.00` validation target).
- **Test Set (20 articles: 10 news, 10 policy):**
  - **Overall:** R1 = `31.33`, R2 = `13.72`, **RL = `24.04`** (vs TextRank Test RL `23.32`, `+0.72`; Total `63.75s`, avg `3.19s`/article)
  - **News (10):** R1 = `31.92`, R2 = `13.22`, **RL = `25.77`** (vs TextRank News RL `15.85`, `+9.92`)
  - **Policy (10):** R1 = `30.74`, R2 = `14.21`, **RL = `22.31`** (vs TextRank Policy RL `30.79`, `-8.48`)

### Phase 5: Human Evaluation CSV (`outputs/human_eval_15.csv`)
- Exported 15 test summaries from tuned `google/pegasus-cnn_dailymail` (`8` news, `7` policy) with blank columns (`faithfulness_1_to_5`, `coverage_1_to_5`, `fluency_1_to_5`, `hallucination_yes_no`, `notes`).
- Automatic missing-entity check flagged **3 of 15** rows (0 missing numbers):
  - `news_14`: `Mtley Cre's Vince Neil` (umlaut characters dropped from `Mötley Crüe`)
  - `news_61`: `Danny Cevallos; Cevallo` (check for possible name misspelling/hallucination)
  - `policy_6`: `Pursuant` (likely sentence-start word)
- Evaluation ratings saved in `outputs/human_eval_15_rated.csv` (`outputs/human_eval_15.csv` was locked open in Excel): Faithfulness `4.87/5`, Coverage `3.67/5`, Fluency `4.73/5`, Hallucinations `1/15` (`news_61` truncated `Cevallos` to `Cevallo`).

### Phase 6: Speed & Memory on CPU (`outputs/phase6_benchmark.json`, 4 sample test articles)
- **`google/pegasus-cnn_dailymail` (direct, beams=4):** Avg uncached `68.95s` (25.36s–124.48s, **fails <10s**), cached `0.00287s`, peak RAM `4,199.3 MB`, sample ROUGE-L `23.57`.
- **`sshleifer/distilbart-cnn-12-6` (direct, beams=4):** Avg uncached `36.23s` (14.91s–59.60s, **fails <10s**), cached `0.00478s`, peak RAM `3,168.6 MB`, sample ROUGE-L `19.35`.
- **`TextRank (8 sentences) -> distilbart-cnn-12-6` once (beams=2):** Avg uncached **`7.01s`** (4.80s–8.99s, **meets <10s target**), cached `0.00229s`, peak RAM `3,041.9 MB`, sample ROUGE-L `17.48`.

## 8. Known Problems
- No NVIDIA GPU on local laptop; CPU will be used locally. Phases 3 and 4 may be slow on CPU and may need Google Colab.
- NLTK's `punkt_tab` download is blocked by a proxy security check (`pathsec.urlopen`), so `src/textrank.py` uses a lightweight regex sentence splitter when `punkt_tab` is not installed locally.
- In Google Colab, `google/pegasus-cnn_dailymail` requires `protobuf >= 7.36.1` for `sentencepiece` (`!pip install -q --upgrade protobuf sentencepiece`).
- Local environment hit `502 Bad Gateway / i/o timeout` connecting to `us.aws.cdn.hf.co:443` when downloading `pegasus-cnn_dailymail` and `distilbart-cnn-12-6` weights for Phase 6.
