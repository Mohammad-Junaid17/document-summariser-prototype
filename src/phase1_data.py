"""
Phase 1: Data Collection and Cleaning.
- Streams 100 public articles (50 news from abisee/cnn_dailymail, 50 policy from FiscalNote/billsum).
- Ensures a mix of short, medium, and long (>1024 tokens) documents.
- Removes boilerplate, captions, and duplicate paragraphs, tracking how much was removed.
- Keeps 30 articles with human-written summaries (15 news, 15 policy) and splits into 10 validation and 20 test.
"""

import json
import random
import re
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

from src.utils import record_environment, set_seed

# Patterns for boilerplate and captions
BOILERPLATE_PATTERNS = [
    r"^\(CNN\)\s*--\s*",
    r"^By\s+\.\s+.*?(?:PUBLISHED|UPDATED):.*?\n",
    r"^(?:PUBLISHED|UPDATED):\s+.*$",
    r"^Scroll down for video\.?$",
    r"^Read more:.*$",
    r"^Follow us on (?:Twitter|Facebook).*$",
    r"^Copyright \d{4}.*$",
    r"^SECTION \d+\.\s+SHORT TITLE\.\s*",
    r"^Be it enacted by the Senate and House of Representatives of the United States of America in Congress assembled,\s*",
    r"^This Act may be cited as.*?\.\s*",
]

CAPTION_PATTERNS = [
    r"^(?:Caption|Photo|Image|Credit|FILE)\s*[:\-]\s*.*$",
    r"^\[(?:Image|Photo|Caption).*?\]$",
    r"^\((?:Photo|AP Photo|Getty Images|Reuters).*?\)$",
    r"^.*?\((?:AP|Reuters|Getty Images|AFP)\)\s*$",
]


def clean_text(text: str) -> tuple[str, dict]:
    """
    Remove boilerplate, captions, and duplicate paragraphs from a document.
    Returns the cleaned text and a dictionary of removal counts.
    """
    stats = {
        "chars_before": len(text),
        "boilerplate_removed": 0,
        "captions_removed": 0,
        "duplicate_paragraphs_removed": 0,
        "chars_removed_boilerplate": 0,
        "chars_removed_captions": 0,
        "chars_removed_duplicates": 0,
    }

    # Normalize line endings
    lines = text.replace("\r\n", "\n").split("\n")
    kept_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            kept_lines.append("")
            continue

        # 1. Check captions
        is_caption = False
        for pat in CAPTION_PATTERNS:
            if re.match(pat, stripped, flags=re.IGNORECASE):
                stats["captions_removed"] += 1
                stats["chars_removed_captions"] += len(line)
                is_caption = True
                break
        if is_caption:
            continue

        # 2. Check boilerplate
        cleaned_line = stripped
        for pat in BOILERPLATE_PATTERNS:
            new_line, n_subs = re.subn(pat, "", cleaned_line, flags=re.IGNORECASE)
            if n_subs > 0:
                stats["boilerplate_removed"] += n_subs
                stats["chars_removed_boilerplate"] += len(cleaned_line) - len(new_line)
                cleaned_line = new_line.strip()

        if cleaned_line:
            kept_lines.append(cleaned_line)

    # 3. Remove duplicate paragraphs
    # Rebuild paragraphs separated by blank lines (or single lines if no blank lines)
    joined = "\n".join(kept_lines)
    raw_paragraphs = re.split(r"\n\s*\n", joined)
    if len(raw_paragraphs) == 1:
        # Fallback: treat individual non-empty lines as paragraphs if no blank lines exist
        raw_paragraphs = [p for p in kept_lines if p.strip()]

    seen = set()
    unique_paragraphs = []
    for para in raw_paragraphs:
        norm = re.sub(r"\s+", " ", para).strip()
        if not norm:
            continue
        if norm.lower() in seen:
            stats["duplicate_paragraphs_removed"] += 1
            stats["chars_removed_duplicates"] += len(para)
            continue
        seen.add(norm.lower())
        unique_paragraphs.append(norm)

    cleaned = "\n\n".join(unique_paragraphs)
    stats["chars_after"] = len(cleaned)
    stats["total_chars_removed"] = stats["chars_before"] - stats["chars_after"]
    return cleaned, stats


def count_tokens(text: str, tokenizer) -> int:
    """Count tokens using the Hugging Face tokenizer."""
    return len(tokenizer.encode(text, truncation=False, add_special_tokens=False))


def collect_from_stream(
    dataset_name: str,
    config_name: str | None,
    split: str,
    text_key: str,
    summary_key: str,
    source_label: str,
    target_total: int,
    target_long: int,
    tokenizer,
    max_scan: int = 1500,
) -> list[dict]:
    """
    Stream a dataset and collect `target_total` articles with at least `target_long` > 1024 tokens.
    """
    print(f"Streaming {dataset_name} ({split})...")
    if config_name:
        ds = load_dataset(dataset_name, config_name, split=split, streaming=True)
    else:
        ds = load_dataset(dataset_name, split=split, streaming=True)

    short_med = []  # <= 1024 tokens
    long_docs = []  # > 1024 tokens

    for idx, row in enumerate(ds):
        if idx >= max_scan:
            break
        raw_text = (row.get(text_key) or "").strip()
        raw_summary = (row.get(summary_key) or "").strip()
        if not raw_text or not raw_summary:
            continue

        cleaned_text, clean_stats = clean_text(raw_text)
        if len(cleaned_text.split()) < 60:
            continue

        tok_count = count_tokens(cleaned_text, tokenizer)
        word_count = len(cleaned_text.split())

        item = {
            "id": f"{source_label}_{idx}",
            "source": source_label,
            "text": cleaned_text,
            "reference_summary": re.sub(r"\s+", " ", raw_summary).strip(),
            "word_count": word_count,
            "token_count": tok_count,
            "clean_stats": clean_stats,
        }

        if tok_count > 1024:
            if len(long_docs) < target_long + 10:
                long_docs.append(item)
        else:
            if len(short_med) < (target_total - target_long) + 10:
                short_med.append(item)

        if len(long_docs) >= target_long and len(short_med) >= (target_total - target_long):
            break

    # Take exact targets
    selected_long = long_docs[:target_long]
    needed_short = target_total - len(selected_long)
    selected_short = short_med[:needed_short]
    combined = selected_long + selected_short

    # If still short (unlikely), top up from remaining
    if len(combined) < target_total:
        extra = [d for d in long_docs[target_long:] + short_med[needed_short:]]
        combined.extend(extra[: target_total - len(combined)])

    print(
        f"  Collected {len(combined)} {source_label} articles "
        f"({sum(1 for d in combined if d['token_count'] > 1024)} > 1024 tokens)."
    )
    return combined


def summarize_lengths(docs: list[dict]) -> dict:
    """Compute min, median, mean, max for words and tokens, plus >1024 token count."""
    words = sorted(d["word_count"] for d in docs)
    tokens = sorted(d["token_count"] for d in docs)
    n = len(docs)
    return {
        "count": n,
        "over_1024_tokens": sum(1 for t in tokens if t > 1024),
        "words_min": words[0],
        "words_median": words[n // 2],
        "words_mean": round(sum(words) / n, 1),
        "words_max": words[-1],
        "tokens_min": tokens[0],
        "tokens_median": tokens[n // 2],
        "tokens_mean": round(sum(tokens) / n, 1),
        "tokens_max": tokens[-1],
    }


def main():
    set_seed(42)
    Path("data").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    env_info = record_environment("outputs/environment.json")
    print(f"Environment recorded. Device: {env_info['device']}, Python: {env_info['python_version']}")

    print("Loading tokenizer (sshleifer/distilbart-cnn-12-6) for token counting...")
    tokenizer = AutoTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")

    # Collect 50 news (aim for 20 > 1024 tokens) and 50 policy (aim for 30 > 1024 tokens)
    news_docs = collect_from_stream(
        dataset_name="abisee/cnn_dailymail",
        config_name="3.0.0",
        split="test",
        text_key="article",
        summary_key="highlights",
        source_label="news",
        target_total=50,
        target_long=20,
        tokenizer=tokenizer,
    )

    policy_docs = collect_from_stream(
        dataset_name="FiscalNote/billsum",
        config_name=None,
        split="test",
        text_key="text",
        summary_key="summary",
        source_label="policy",
        target_total=50,
        target_long=30,
        tokenizer=tokenizer,
    )

    all_100 = news_docs + policy_docs
    random.shuffle(all_100)

    # Save all 100 articles
    with open("data/articles_100.json", "w", encoding="utf-8") as f:
        json.dump(all_100, f, indent=2, ensure_ascii=False)

    # Select 30 for evaluation (15 news, 15 policy), keeping a mix of short and long
    news_sorted = sorted(news_docs, key=lambda d: d["token_count"])
    policy_sorted = sorted(policy_docs, key=lambda d: d["token_count"])

    # Pick 15 evenly spaced from sorted lists so short, medium, and long are represented
    news_indices = [round(i * (len(news_sorted) - 1) / 14) for i in range(15)]
    policy_indices = [round(i * (len(policy_sorted) - 1) / 14) for i in range(15)]
    eval_news = [news_sorted[i] for i in news_indices]
    eval_policy = [policy_sorted[i] for i in policy_indices]

    random.shuffle(eval_news)
    random.shuffle(eval_policy)

    val_10 = eval_news[:5] + eval_policy[:5]
    test_20 = eval_news[5:] + eval_policy[5:]

    for d in val_10:
        d["split"] = "validation"
    for d in test_20:
        d["split"] = "test"

    eval_30 = val_10 + test_20

    with open("data/val_10.json", "w", encoding="utf-8") as f:
        json.dump(val_10, f, indent=2, ensure_ascii=False)
    with open("data/test_20.json", "w", encoding="utf-8") as f:
        json.dump(test_20, f, indent=2, ensure_ascii=False)
    with open("data/eval_30.json", "w", encoding="utf-8") as f:
        json.dump(eval_30, f, indent=2, ensure_ascii=False)

    # Aggregate cleaning stats
    cleaning_summary = {
        "total_articles": len(all_100),
        "chars_before_total": sum(d["clean_stats"]["chars_before"] for d in all_100),
        "chars_after_total": sum(d["clean_stats"]["chars_after"] for d in all_100),
        "total_chars_removed": sum(d["clean_stats"]["total_chars_removed"] for d in all_100),
        "boilerplate_hits": sum(d["clean_stats"]["boilerplate_removed"] for d in all_100),
        "captions_removed": sum(d["clean_stats"]["captions_removed"] for d in all_100),
        "duplicate_paragraphs_removed": sum(
            d["clean_stats"]["duplicate_paragraphs_removed"] for d in all_100
        ),
    }
    cleaning_summary["percent_chars_removed"] = round(
        100.0 * cleaning_summary["total_chars_removed"] / max(1, cleaning_summary["chars_before_total"]),
        2,
    )

    phase1_stats = {
        "cleaning": cleaning_summary,
        "all_100": summarize_lengths(all_100),
        "news_50": summarize_lengths(news_docs),
        "policy_50": summarize_lengths(policy_docs),
        "val_10": summarize_lengths(val_10),
        "test_20": summarize_lengths(test_20),
    }

    with open("outputs/phase1_stats.json", "w", encoding="utf-8") as f:
        json.dump(phase1_stats, f, indent=2)

    print("\n--- PHASE 1 COMPLETE ---")
    print(json.dumps(phase1_stats, indent=2))


if __name__ == "__main__":
    main()
