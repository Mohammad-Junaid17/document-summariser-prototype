"""
Phase 7: Streamlit Prototype App for the Content Team.
- Defaults to sshleifer/distilbart-cnn-12-6 so it can run on Streamlit Community Cloud.
- Supports text input (or loading a sample test article), model choice, length control,
  time taken, cache status, and automatic missing-name/number flags.
"""

import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import streamlit as st

from src.cache import SummaryCache, make_cache_key
from src.phase5_human_eval import find_missing_names, find_missing_numbers
from src.summarizer import AbstractiveSummarizer
from src.textrank import textrank_summarize
from src.utils import get_device, set_seed

set_seed(42)

MODEL_OPTIONS = {
    "DistilBART (Default - Cloud/CPU friendly)": "sshleifer/distilbart-cnn-12-6",
    "Fast Hybrid: TextRank + DistilBART (<10s CPU)": "textrank+distilbart",
    "TextRank Only (Extractive, Instant)": "textrank",
    "BART-Large-CNN": "facebook/bart-large-cnn",
    "Pegasus-CNN/DailyMail (Best on News, Heavy)": "google/pegasus-cnn_dailymail",
}


@st.cache_resource
def load_abstractive_model(model_name: str) -> AbstractiveSummarizer:
    """Load and cache the Hugging Face model + tokenizer across requests."""
    return AbstractiveSummarizer(model_name)


@st.cache_data
def load_sample_articles() -> list[dict]:
    """Load sample test articles if data/test_20.json exists."""
    path = Path("data/test_20.json")
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    st.set_page_config(page_title="Document Summariser Prototype", layout="wide")
    st.title("Document Summariser Prototype")
    st.caption(
        f"Running on `{get_device()}` | Uses Hugging Face `model.generate()` directly with disk caching."
    )

    samples = load_sample_articles()

    with st.sidebar:
        st.header("Settings")
        model_label = st.selectbox("Model", list(MODEL_OPTIONS.keys()), index=0)
        model_choice = MODEL_OPTIONS[model_label]

        min_len = st.slider("Min summary length (tokens)", min_value=20, max_value=100, value=40, step=5)
        max_len = st.slider("Max summary length (tokens)", min_value=60, max_value=220, value=140, step=10)
        if min_len >= max_len:
            st.warning("Min length must be less than Max length. Adjusting automatically.")
            min_len = max(20, max_len - 20)

        num_beams = st.selectbox("Beam size (quality vs. speed)", options=[1, 2, 4], index=1)
        use_cache = st.checkbox("Use disk cache", value=True)

        if samples:
            sample_names = ["(Paste your own text)"] + [
                f"{d['id']} ({d['source']}, {d['token_count']} tok)" for d in samples
            ]
            chosen_sample = st.selectbox("Load a sample test article", sample_names)
        else:
            chosen_sample = "(Paste your own text)"

    default_text = ""
    if samples and chosen_sample != "(Paste your own text)":
        idx = sample_names.index(chosen_sample) - 1
        default_text = samples[idx]["text"]

    input_text = st.text_area(
        "Paste article or policy document here:",
        value=default_text,
        height=260,
        placeholder="Paste a news article or policy bill here...",
    )

    if st.button("Summarise", type="primary"):
        if not input_text.strip():
            st.error("Please enter or load some text first.")
            return

        cache = SummaryCache("outputs/cache")
        strategy = "textrank_distilbart" if model_choice == "textrank+distilbart" else "direct"
        hf_model = "sshleifer/distilbart-cnn-12-6" if model_choice == "textrank+distilbart" else model_choice
        key = make_cache_key(input_text, hf_model, min_len, max_len, num_beams, 0, strategy)

        t0 = time.perf_counter()
        cache_hit = False

        if use_cache:
            cached = cache.get(key)
            if cached is not None:
                summary = cached["summary"]
                cache_hit = True

        if not cache_hit:
            with st.spinner("Generating summary..."):
                if model_choice == "textrank":
                    summary = textrank_summarize(input_text, num_sentences=3)
                elif model_choice == "textrank+distilbart":
                    summarizer = load_abstractive_model("sshleifer/distilbart-cnn-12-6")
                    extracted = textrank_summarize(input_text, num_sentences=8)
                    summary = summarizer._generate_once(
                        extracted, min_length=min_len, max_length=max_len, num_beams=num_beams
                    )
                else:
                    summarizer = load_abstractive_model(model_choice)
                    res = summarizer.summarize(
                        input_text, min_length=min_len, max_length=max_len, num_beams=num_beams, chunk_overlap=0
                    )
                    summary = res["summary"]

                if use_cache:
                    cache.set(key, {"summary": summary})

        elapsed = round(time.perf_counter() - t0, 3)

        st.subheader("Generated Summary")
        st.write(summary)

        col1, col2, col3 = st.columns(3)
        col1.metric("Time Taken", f"{elapsed} s")
        col2.metric("Cache Hit", "Yes" if cache_hit else "No")
        col3.metric("Summary Words", len(summary.split()))

        # Fact-check helper: flag names and numbers missing from the source text
        missing_names = find_missing_names(summary, input_text)
        missing_nums = find_missing_numbers(summary, input_text)
        if missing_names or missing_nums:
            st.warning(
                f"Editor Check — Items in summary not found in source text: "
                f"Names={missing_names or 'None'} | Numbers={missing_nums or 'None'}"
            )
        else:
            st.success("Editor Check: No missing names or numbers detected.")


if __name__ == "__main__":
    main()
