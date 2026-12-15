"""
Phase 5: Human Evaluation CSV & Missing Names/Numbers Flagging.
- Selects 15 test summaries (8 news, 7 policy) from outputs/phase4_test.json.
- Flags numbers and capitalized names in the generated summary that do not appear in the source text.
- Exports outputs/human_eval_15.csv with blank rating columns for the user to fill in:
  faithfulness (1-5), coverage (1-5), fluency (1-5), hallucination (yes/no).
"""

import csv
import json
import re
from pathlib import Path

from src.utils import set_seed

# Common sentence-starting / non-entity capitalized words to reduce false positives
COMMON_CAPS = {
    "The", "A", "An", "In", "On", "At", "By", "For", "To", "Of", "And", "But",
    "Or", "If", "As", "It", "This", "That", "These", "Those", "He", "She",
    "They", "We", "You", "His", "Her", "Their", "Its", "Our", "New", "Under",
    "After", "Before", "During", "While", "When", "Where", "Which", "Who",
    "What", "How", "However", "Also", "More", "Most", "Some", "Many", "All",
    "No", "Not", "Yes", "There", "Here", "One", "Two", "Three", "Four",
    "Five", "Six", "Seven", "Eight", "Nine", "Ten", "First", "Second",
    "Third", "Section", "Act", "Bill", "Title", "Secretary", "Federal",
    "United", "States", "State", "Department", "House", "Senate", "Congress",
}


def find_missing_numbers(summary: str, source: str) -> list[str]:
    """Return numbers/percentages from `summary` that are missing from `source`."""
    sum_nums = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", summary)
    src_norm = source.replace(",", "")
    missing = []
    for num in sum_nums:
        clean_num = num.replace(",", "")
        if clean_num not in src_norm and num not in source:
            if num not in missing:
                missing.append(num)
    return missing


def find_missing_names(summary: str, source: str) -> list[str]:
    """Return capitalized names/proper-noun phrases from `summary` missing from `source`."""
    # Match single or multi-word capitalized phrases (e.g. "John Smith", "London")
    candidates = re.findall(r"\b[A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)*\b", summary)
    src_lower = source.lower()
    missing = []

    for cand in candidates:
        parts = cand.split()
        # Drop leading common words like "The" in "The White House" -> "White House"
        while parts and parts[0] in COMMON_CAPS:
            parts = parts[1:]
        if not parts:
            continue
        cleaned = " ".join(parts)
        if len(cleaned) <= 2:
            continue
        if cleaned.lower() not in src_lower:
            if cleaned not in missing:
                missing.append(cleaned)
    return missing


def main():
    set_seed(42)

    with open("data/test_20.json", "r", encoding="utf-8") as f:
        test_docs = {d["id"]: d for d in json.load(f)}
    with open("outputs/phase4_test.json", "r", encoding="utf-8") as f:
        p4 = json.load(f)

    preds = p4["predictions"]
    news_preds = [p for p in preds if p["source"] == "news"][:8]
    policy_preds = [p for p in preds if p["source"] == "policy"][:7]
    selected = news_preds + policy_preds

    out_csv = Path("outputs/human_eval_15.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    flagged_count = 0

    for item in selected:
        doc = test_docs[item["id"]]
        summary = item["summary"]
        source_text = doc["text"]

        missing_names = find_missing_names(summary, source_text)
        missing_nums = find_missing_numbers(summary, source_text)
        if missing_names or missing_nums:
            flagged_count += 1

        rows.append(
            {
                "id": item["id"],
                "source_type": item["source"],
                "token_count": doc["token_count"],
                "source_text": source_text,
                "generated_summary": summary,
                "flagged_missing_names": "; ".join(missing_names) if missing_names else "None",
                "flagged_missing_numbers": "; ".join(missing_nums) if missing_nums else "None",
                "faithfulness_1_to_5": "",
                "coverage_1_to_5": "",
                "fluency_1_to_5": "",
                "hallucination_yes_no": "",
                "notes": "",
            }
        )

    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_info = {
        "model": p4["model"],
        "total_rows": len(rows),
        "news_rows": len(news_preds),
        "policy_rows": len(policy_preds),
        "rows_with_flags": flagged_count,
        "flags_detail": [
            {
                "id": r["id"],
                "source_type": r["source_type"],
                "flagged_missing_names": r["flagged_missing_names"],
                "flagged_missing_numbers": r["flagged_missing_numbers"],
            }
            for r in rows
            if r["flagged_missing_names"] != "None" or r["flagged_missing_numbers"] != "None"
        ],
    }

    with open("outputs/phase5_flags_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_info, f, indent=2)

    print(f"Saved {len(rows)} rows to {out_csv} ({len(news_preds)} news, {len(policy_preds)} policy).")
    print(f"Articles with missing name/number flags: {flagged_count}/{len(rows)}")
    for d in summary_info["flags_detail"]:
        print(
            f"  - {d['id']} ({d['source_type']}): "
            f"names=[{d['flagged_missing_names']}], numbers=[{d['flagged_missing_numbers']}]"
        )


if __name__ == "__main__":
    main()
