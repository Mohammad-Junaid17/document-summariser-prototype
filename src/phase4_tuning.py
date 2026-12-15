"""
Phase 4: Hyperparameter Tuning on Validation Set + Final Evaluation on Test Set.
- Picks the best model from outputs/phase3_models.json (by validation ROUGE-L).
- Tunes (min_length, max_length), num_beams, and chunk_overlap on data/val_10.json only.
- Saves progress after every grid configuration to outputs/phase4_tuning.json.
- Evaluates the winning configuration on data/test_20.json and reports news & policy separately
  in outputs/phase4_test.json.
"""

import json
from itertools import product
from pathlib import Path

from src.phase2_baseline import compute_rouge
from src.summarizer import AbstractiveSummarizer
from src.utils import get_device, set_seed

LENGTH_OPTIONS = [
    (30, 100),
    (40, 140),
    (60, 180),
]
BEAM_OPTIONS = [2, 4]
OVERLAP_OPTIONS = [0, 2]


def pick_best_phase3_model(phase3_path: str = "outputs/phase3_models.json") -> str:
    """Return the model name with the highest validation ROUGE-L from Phase 3."""
    with open(phase3_path, "r", encoding="utf-8") as f:
        p3 = json.load(f)
    best_model = max(
        p3["models"].items(),
        key=lambda item: item[1]["overall"]["rougeL"],
    )[0]
    return best_model


def main():
    set_seed(42)
    device = get_device()
    print(f"Running Phase 4 on device: {device}")

    best_model = pick_best_phase3_model()
    print(f"Best Phase 3 model selected for tuning: {best_model}")

    with open("data/val_10.json", "r", encoding="utf-8") as f:
        val_docs = json.load(f)
    with open("data/test_20.json", "r", encoding="utf-8") as f:
        test_docs = json.load(f)
    with open("outputs/phase2_baseline.json", "r", encoding="utf-8") as f:
        p2 = json.load(f)

    textrank_val_rl = p2["validation"]["textrank"]["overall"]["rougeL"]
    textrank_test_rl = p2["test"]["textrank"]["overall"]["rougeL"]

    tuning_path = Path("outputs/phase4_tuning.json")
    tuning_path.parent.mkdir(parents=True, exist_ok=True)
    if tuning_path.exists():
        with open(tuning_path, "r", encoding="utf-8") as f:
            tuning_data = json.load(f)
    else:
        tuning_data = {
            "model": best_model,
            "device": str(device),
            "textrank_val_rougeL": textrank_val_rl,
            "runs": {},
        }

    summarizer = AbstractiveSummarizer(best_model)
    val_refs = [d["reference_summary"] for d in val_docs]

    grid = list(product(LENGTH_OPTIONS, BEAM_OPTIONS, OVERLAP_OPTIONS))
    print(f"\nRunning {len(grid)} grid configurations on validation set ({len(val_docs)} articles)...")

    for idx, ((min_len, max_len), beams, overlap) in enumerate(grid, start=1):
        key = f"len_{min_len}_{max_len}_beams_{beams}_overlap_{overlap}"
        if key in tuning_data["runs"]:
            print(f"  [{idx}/{len(grid)}] Skipping {key} (already saved).")
            continue

        preds = []
        total_time = 0.0
        for doc in val_docs:
            res = summarizer.summarize(
                doc["text"],
                min_length=min_len,
                max_length=max_len,
                num_beams=beams,
                chunk_overlap=overlap,
            )
            preds.append(res["summary"])
            total_time += res["elapsed_sec"]

        scores = compute_rouge(preds, val_refs)
        tuning_data["runs"][key] = {
            "min_length": min_len,
            "max_length": max_len,
            "num_beams": beams,
            "chunk_overlap": overlap,
            "overall": scores,
            "total_time_sec": round(total_time, 2),
        }

        with open(tuning_path, "w", encoding="utf-8") as f:
            json.dump(tuning_data, f, indent=2)

        print(
            f"  [{idx}/{len(grid)}] {key}: R1={scores['rouge1']} R2={scores['rouge2']} "
            f"RL={scores['rougeL']} ({round(total_time, 1)}s)"
        )

    # Pick best validation config
    best_key, best_cfg = max(
        tuning_data["runs"].items(),
        key=lambda item: item[1]["overall"]["rougeL"],
    )
    best_val_rl = best_cfg["overall"]["rougeL"]
    val_gain = round(best_val_rl - textrank_val_rl, 2)
    print(
        f"\nBest validation config: {best_key} -> RL={best_val_rl} "
        f"(+{val_gain} over TextRank RL={textrank_val_rl}; target >= +3.00)"
    )

    # Run best config on the Test Set (20 articles: 10 news, 10 policy)
    print(f"\nEvaluating best config on Test Set ({len(test_docs)} articles)...")
    test_refs = [d["reference_summary"] for d in test_docs]
    test_preds = []
    test_details = []
    test_time = 0.0

    for idx, doc in enumerate(test_docs, start=1):
        res = summarizer.summarize(
            doc["text"],
            min_length=best_cfg["min_length"],
            max_length=best_cfg["max_length"],
            num_beams=best_cfg["num_beams"],
            chunk_overlap=best_cfg["chunk_overlap"],
        )
        test_preds.append(res["summary"])
        test_time += res["elapsed_sec"]
        test_details.append(
            {
                "id": doc["id"],
                "source": doc["source"],
                "num_chunks": res["num_chunks"],
                "elapsed_sec": res["elapsed_sec"],
                "peak_memory_mb": res["peak_memory_mb"],
                "summary": res["summary"],
            }
        )
        print(f"  [{idx}/{len(test_docs)}] {doc['id']} (chunks={res['num_chunks']}, time={res['elapsed_sec']}s)")

    overall = compute_rouge(test_preds, test_refs)
    news_scores = compute_rouge(
        [p for p, d in zip(test_preds, test_docs) if d["source"] == "news"],
        [r for r, d in zip(test_refs, test_docs) if d["source"] == "news"],
    )
    policy_scores = compute_rouge(
        [p for p, d in zip(test_preds, test_docs) if d["source"] == "policy"],
        [r for r, d in zip(test_refs, test_docs) if d["source"] == "policy"],
    )

    test_output = {
        "model": best_model,
        "device": str(device),
        "best_config": {
            "key": best_key,
            "min_length": best_cfg["min_length"],
            "max_length": best_cfg["max_length"],
            "num_beams": best_cfg["num_beams"],
            "chunk_overlap": best_cfg["chunk_overlap"],
        },
        "validation_best_rougeL": best_val_rl,
        "textrank_val_rougeL": textrank_val_rl,
        "textrank_test_rougeL": textrank_test_rl,
        "overall": overall,
        "news": news_scores,
        "policy": policy_scores,
        "total_time_sec": round(test_time, 2),
        "avg_time_sec": round(test_time / len(test_docs), 2),
        "predictions": test_details,
    }

    test_path = Path("outputs/phase4_test.json")
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(test_output, f, indent=2, ensure_ascii=False)

    print(
        f"\n--- PHASE 4 TEST COMPLETE ---\n"
        f"  Overall: R1={overall['rouge1']} R2={overall['rouge2']} RL={overall['rougeL']} "
        f"(vs TextRank RL={textrank_test_rl})\n"
        f"  News:    R1={news_scores['rouge1']} R2={news_scores['rouge2']} RL={news_scores['rougeL']}\n"
        f"  Policy:  R1={policy_scores['rouge1']} R2={policy_scores['rouge2']} RL={policy_scores['rougeL']}\n"
        f"Saved to {test_path}"
    )


if __name__ == "__main__":
    main()
