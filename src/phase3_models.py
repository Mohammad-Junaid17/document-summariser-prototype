"""
Phase 3: Compare 3 Abstractive Models on the Validation Set (10 articles).
Models:
  - facebook/bart-large-cnn
  - google/pegasus-cnn_dailymail
  - sshleifer/distilbart-cnn-12-6

Saves results incrementally after each model so completed work is not rerun.
"""

import gc
import json
from pathlib import Path

import torch

from src.phase2_baseline import compute_rouge
from src.summarizer import AbstractiveSummarizer
from src.utils import get_device, set_seed

MODELS = [
    "sshleifer/distilbart-cnn-12-6",
    "facebook/bart-large-cnn",
    "google/pegasus-cnn_dailymail",
]


def main():
    set_seed(42)
    device = get_device()
    print(f"Running Phase 3 on device: {device}")

    with open("data/val_10.json", "r", encoding="utf-8") as f:
        val_docs = json.load(f)

    out_path = Path("outputs/phase3_models.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing results so we don't rerun already-finished models
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {"device": str(device), "models": {}}

    refs = [d["reference_summary"] for d in val_docs]

    for model_name in MODELS:
        if model_name in results["models"]:
            print(f"\nSkipping {model_name} (already saved in {out_path}).")
            continue

        print(f"\n--- Loading {model_name} ---")
        summarizer = AbstractiveSummarizer(model_name)

        preds = []
        details = []
        total_time = 0.0

        for idx, doc in enumerate(val_docs, start=1):
            res = summarizer.summarize(
                doc["text"],
                min_length=40,
                max_length=140,
                num_beams=4,
                chunk_overlap=0,
            )
            preds.append(res["summary"])
            total_time += res["elapsed_sec"]
            details.append(
                {
                    "id": doc["id"],
                    "source": doc["source"],
                    "num_chunks": res["num_chunks"],
                    "elapsed_sec": res["elapsed_sec"],
                    "peak_memory_mb": res["peak_memory_mb"],
                    "summary": res["summary"],
                }
            )
            print(
                f"  [{idx}/{len(val_docs)}] {doc['id']} "
                f"(chunks={res['num_chunks']}, time={res['elapsed_sec']}s)"
            )

        overall = compute_rouge(preds, refs)
        news_scores = compute_rouge(
            [p for p, d in zip(preds, val_docs) if d["source"] == "news"],
            [r for r, d in zip(refs, val_docs) if d["source"] == "news"],
        )
        policy_scores = compute_rouge(
            [p for p, d in zip(preds, val_docs) if d["source"] == "policy"],
            [r for r, d in zip(refs, val_docs) if d["source"] == "policy"],
        )

        results["models"][model_name] = {
            "overall": overall,
            "news": news_scores,
            "policy": policy_scores,
            "total_time_sec": round(total_time, 2),
            "avg_time_sec": round(total_time / len(val_docs), 2),
            "predictions": details,
        }

        # Save after each model finishes
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(
            f"  DONE {model_name}: Overall R1={overall['rouge1']} R2={overall['rouge2']} "
            f"RL={overall['rougeL']} | News RL={news_scores['rougeL']} | Policy RL={policy_scores['rougeL']} "
            f"| Total time={round(total_time, 1)}s"
        )

        # Free memory before loading the next model
        del summarizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nPhase 3 complete! Results saved to {out_path}")


if __name__ == "__main__":
    main()
