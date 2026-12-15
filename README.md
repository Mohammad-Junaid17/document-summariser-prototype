# Document Summariser Prototype

A Python and Hugging Face prototype built to evaluate whether automated document summarisation is reliable, fast, and accurate enough to support human editors across **news articles** and **policy documents**.

## Project Structure

- `src/utils.py` — Random seed (`42`), device detection (`cpu`/`cuda`), `psutil` memory tracking, and environment logging.
- `src/phase1_data.py` — Streams 100 public articles (`abisee/cnn_dailymail` 3.0.0 and `FiscalNote/billsum`), cleans boilerplate/captions/duplicates, and splits 30 labelled articles into 10 validation and 20 test.
- `src/textrank.py` & `src/phase2_baseline.py` — TextRank extractive summarisation (TF-IDF + cosine similarity + PageRank) and First-3-Sentences sanity check.
- `src/summarizer.py` & `src/phase3_models.py` — Direct `model.generate()` wrapper with sentence-boundary chunking, hierarchical merging, and Pegasus `<n>` cleanup comparing `distilbart-cnn-12-6`, `bart-large-cnn`, and `pegasus-cnn_dailymail`.
- `src/phase4_tuning.py` — Validation grid search over summary length, beam size, and chunk overlap, followed by test set evaluation.
- `src/phase5_human_eval.py` — Exports 15 test summaries to CSV with missing-name/number entity flags.
- `src/cache.py` & `src/phase6_benchmark.py` — SHA-256 disk cache and CPU latency/memory benchmarking, including the `TextRank -> distilbart` `< 10s` fallback.
- `app.py` — Streamlit web frontend (defaults to `sshleifer/distilbart-cnn-12-6` for Streamlit Community Cloud).
- `notebooks/summariser_prototype.ipynb` — End-to-end walkthrough notebook.
- `report.md` — Full technical report with real experimental results.

## Quick Start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Key Results Summary

- **Validation (10 articles, GPU):** `google/pegasus-cnn_dailymail` achieved `27.30` ROUGE-L (`+3.39` over TextRank `23.91`).
- **Test (20 articles, GPU):** Tuned Pegasus scored `24.04` ROUGE-L overall (`25.77` on news vs. TextRank `15.85`; `22.31` on policy vs. TextRank `30.79`).
- **Human Evaluation (15 summaries):** Faithfulness `4.87/5`, Coverage `3.67/5`, Fluency `4.73/5`, Hallucinations `1/15`.
- **CPU Speed (4 sample articles):** Direct Pegasus averaged `68.95s` (uncached); **TextRank (8 sentences) → `distilbart-cnn-12-6` once** averaged **`7.01s`** uncached and **`0.0023s`** cached.
