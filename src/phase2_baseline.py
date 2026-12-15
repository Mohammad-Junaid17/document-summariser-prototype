"""
Phase 2: Baseline Evaluation (TextRank vs. First-3-Sentences sanity check).
Scores ROUGE-1, ROUGE-2, and ROUGE-L (F1 * 100) on validation (10) and test (20) splits.
"""

import json
from pathlib import Path

from rouge_score import rouge_scorer

from src.textrank import lead_n_summarize, textrank_summarize
from src.utils import set_seed


def compute_rouge(predictions: list[str], references: list[str]) -> dict:
    """Compute average ROUGE-1, ROUGE-2, and ROUGE-L F1 scores on a 0-100 scale."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl = [], [], []
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        r1.append(scores["rouge1"].fmeasure * 100.0)
        r2.append(scores["rouge2"].fmeasure * 100.0)
        rl.append(scores["rougeL"].fmeasure * 100.0)

    n = max(1, len(predictions))
    return {
        "count": len(predictions),
        "rouge1": round(sum(r1) / n, 2),
        "rouge2": round(sum(r2) / n, 2),
        "rougeL": round(sum(rl) / n, 2),
    }


def evaluate_split(docs: list[dict], split_name: str) -> dict:
    """Run TextRank and Lead-3 on a list of documents and return scores + predictions."""
    refs = [d["reference_summary"] for d in docs]
    tr_preds = [textrank_summarize(d["text"], num_sentences=3) for d in docs]
    lead_preds = [lead_n_summarize(d["text"], num_sentences=3) for d in docs]

    # Overall scores
    results = {
        "textrank": {
            "overall": compute_rouge(tr_preds, refs),
            "news": compute_rouge(
                [p for p, d in zip(tr_preds, docs) if d["source"] == "news"],
                [r for r, d in zip(refs, docs) if d["source"] == "news"],
            ),
            "policy": compute_rouge(
                [p for p, d in zip(tr_preds, docs) if d["source"] == "policy"],
                [r for r, d in zip(refs, docs) if d["source"] == "policy"],
            ),
        },
        "lead_3": {
            "overall": compute_rouge(lead_preds, refs),
            "news": compute_rouge(
                [p for p, d in zip(lead_preds, docs) if d["source"] == "news"],
                [r for r, d in zip(refs, docs) if d["source"] == "news"],
            ),
            "policy": compute_rouge(
                [p for p, d in zip(lead_preds, docs) if d["source"] == "policy"],
                [r for r, d in zip(refs, docs) if d["source"] == "policy"],
            ),
        },
        "predictions": [
            {
                "id": d["id"],
                "source": d["source"],
                "textrank_summary": tr_p,
                "lead_3_summary": l_p,
            }
            for d, tr_p, l_p in zip(docs, tr_preds, lead_preds)
        ],
    }

    print(f"\n=== {split_name.upper()} ({len(docs)} articles) ===")
    for method in ("textrank", "lead_3"):
        ov = results[method]["overall"]
        nw = results[method]["news"]
        pl = results[method]["policy"]
        print(
            f"  {method:8s} | Overall R1={ov['rouge1']:5.2f} R2={ov['rouge2']:5.2f} RL={ov['rougeL']:5.2f} "
            f"| News RL={nw['rougeL']:5.2f} | Policy RL={pl['rougeL']:5.2f}"
        )
    return results


def main():
    set_seed(42)
    with open("data/val_10.json", "r", encoding="utf-8") as f:
        val_docs = json.load(f)
    with open("data/test_20.json", "r", encoding="utf-8") as f:
        test_docs = json.load(f)

    output = {
        "validation": evaluate_split(val_docs, "validation"),
        "test": evaluate_split(test_docs, "test"),
    }

    Path("outputs").mkdir(exist_ok=True)
    with open("outputs/phase2_baseline.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("\nSaved Phase 2 results to outputs/phase2_baseline.json")


if __name__ == "__main__":
    main()
