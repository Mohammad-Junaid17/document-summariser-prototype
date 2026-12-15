"""
Phase 6: CPU Speed, Peak Memory, Caching, and TextRank + DistilBART Fallback.
- Runs strictly on CPU to measure real laptop performance using psutil.
- Benchmarks the Phase 4 model (google/pegasus-cnn_dailymail) uncached vs. cached.
- If uncached time >= 10s, benchmarks the fallback:
  TextRank (select key sentences) -> sshleifer/distilbart-cnn-12-6 once.
- Saves results to outputs/phase6_benchmark.json.
"""

import gc
import json
import time
from pathlib import Path

from src.cache import SummaryCache, make_cache_key
from src.phase2_baseline import compute_rouge
from src.summarizer import AbstractiveSummarizer
from src.textrank import textrank_summarize
from src.utils import get_memory_mb, set_seed


def select_sample_articles(test_docs: list[dict]) -> list[dict]:
    """Pick 4 representative test articles: 1 short news, 1 long news, 1 med policy, 1 long policy."""
    news = sorted([d for d in test_docs if d["source"] == "news"], key=lambda d: d["token_count"])
    policy = sorted([d for d in test_docs if d["source"] == "policy"], key=lambda d: d["token_count"])
    return [news[0], news[-1], policy[0], policy[-1]]


def summarize_with_cache(
    cache: SummaryCache,
    text: str,
    model_name: str,
    min_length: int,
    max_length: int,
    num_beams: int,
    chunk_overlap: int,
    strategy: str,
    run_fn,
) -> dict:
    """Check cache first; if miss, run `run_fn()` and store in cache."""
    key = make_cache_key(text, model_name, min_length, max_length, num_beams, chunk_overlap, strategy)
    t0 = time.perf_counter()
    cached = cache.get(key)
    if cached is not None:
        return {
            "summary": cached["summary"],
            "elapsed_sec": round(time.perf_counter() - t0, 5),
            "peak_memory_mb": round(get_memory_mb(), 1),
            "cache_hit": True,
        }

    result = run_fn()
    cache.set(key, {"summary": result["summary"]})
    return {
        "summary": result["summary"],
        "elapsed_sec": result["elapsed_sec"],
        "peak_memory_mb": result["peak_memory_mb"],
        "cache_hit": False,
    }


def main():
    set_seed(42)
    with open("data/test_20.json", "r", encoding="utf-8") as f:
        test_docs = json.load(f)

    sample_docs = select_sample_articles(test_docs)
    refs = [d["reference_summary"] for d in sample_docs]

    # Use a dedicated benchmark cache folder so uncached runs are truly uncached on first run
    bench_cache_dir = Path("outputs/phase6_cache_bench")
    if bench_cache_dir.exists():
        for p in bench_cache_dir.glob("*.json"):
            p.unlink()
    cache = SummaryCache(str(bench_cache_dir))

    print("Sample articles for CPU benchmark:")
    for d in sample_docs:
        print(f"  - {d['id']} ({d['source']}, {d['token_count']} tokens)")

    # 1. Benchmark Phase 4 best model on CPU: google/pegasus-cnn_dailymail
    pegasus_name = "google/pegasus-cnn_dailymail"
    print(f"\n--- Benchmarking {pegasus_name} on CPU ---")
    pegasus_runs = []
    pegasus_preds = []
    pegasus_error = None
    pegasus_avg_uncached = None
    pegasus_avg_cached = None
    pegasus_peak_mem = None
    pegasus_rouge = None

    try:
        pegasus = AbstractiveSummarizer(pegasus_name)
        for d in sample_docs:
            uncached = summarize_with_cache(
                cache, d["text"], pegasus_name, 40, 140, 4, 0, "direct",
                lambda txt=d["text"]: pegasus.summarize(txt, min_length=40, max_length=140, num_beams=4, chunk_overlap=0),
            )
            cached = summarize_with_cache(
                cache, d["text"], pegasus_name, 40, 140, 4, 0, "direct",
                lambda txt=d["text"]: pegasus.summarize(txt, min_length=40, max_length=140, num_beams=4, chunk_overlap=0),
            )
            pegasus_preds.append(uncached["summary"])
            pegasus_runs.append({
                "id": d["id"],
                "source": d["source"],
                "token_count": d["token_count"],
                "uncached_sec": uncached["elapsed_sec"],
                "cached_sec": cached["elapsed_sec"],
                "peak_memory_mb": uncached["peak_memory_mb"],
            })
            print(
                f"  {d['id']} ({d['token_count']} tok): uncached={uncached['elapsed_sec']}s, "
                f"cached={cached['elapsed_sec']}s, peak_mem={uncached['peak_memory_mb']} MB"
            )

        pegasus_avg_uncached = round(sum(r["uncached_sec"] for r in pegasus_runs) / len(pegasus_runs), 2)
        pegasus_avg_cached = round(sum(r["cached_sec"] for r in pegasus_runs) / len(pegasus_runs), 5)
        pegasus_peak_mem = max(r["peak_memory_mb"] for r in pegasus_runs)
        pegasus_rouge = compute_rouge(pegasus_preds, refs)

        del pegasus
        gc.collect()
    except Exception as exc:
        pegasus_error = str(exc)
        print(f"  [WARNING] Could not benchmark {pegasus_name} locally: {pegasus_error}")

    # 2. Benchmark distilbart-cnn-12-6 (direct) AND TextRank + distilbart-cnn-12-6 fallback on CPU
    distil_name = "sshleifer/distilbart-cnn-12-6"
    distil_direct_runs = []
    distil_direct_preds = []
    fallback_runs = []
    fallback_preds = []

    if pegasus_error is not None or (pegasus_avg_uncached is not None and pegasus_avg_uncached >= 10.0):
        print(f"\nBenchmarking {distil_name} (direct) and TextRank + {distil_name} (fallback) on CPU...")
        distil = AbstractiveSummarizer(distil_name)

        # 2a. Direct distilbart
        for d in sample_docs:
            uncached = summarize_with_cache(
                cache, d["text"], distil_name, 40, 140, 4, 0, "direct",
                lambda txt=d["text"]: distil.summarize(txt, min_length=40, max_length=140, num_beams=4, chunk_overlap=0),
            )
            cached = summarize_with_cache(
                cache, d["text"], distil_name, 40, 140, 4, 0, "direct",
                lambda txt=d["text"]: distil.summarize(txt, min_length=40, max_length=140, num_beams=4, chunk_overlap=0),
            )
            distil_direct_preds.append(uncached["summary"])
            distil_direct_runs.append({
                "id": d["id"],
                "source": d["source"],
                "token_count": d["token_count"],
                "uncached_sec": uncached["elapsed_sec"],
                "cached_sec": cached["elapsed_sec"],
                "peak_memory_mb": uncached["peak_memory_mb"],
            })
            print(
                f"  [direct] {d['id']} ({d['token_count']} tok): uncached={uncached['elapsed_sec']}s, "
                f"cached={cached['elapsed_sec']}s, peak_mem={uncached['peak_memory_mb']} MB"
            )

        # 2b. TextRank + distilbart once
        def run_textrank_distil(txt: str) -> dict:
            t0 = time.perf_counter()
            peak = get_memory_mb()
            # Select top 8 key sentences with TextRank, then run distilbart once
            extracted = textrank_summarize(txt, num_sentences=8)
            res = distil._generate_once(extracted, min_length=40, max_length=120, num_beams=2)
            peak = max(peak, get_memory_mb())
            return {
                "summary": res,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "peak_memory_mb": round(peak, 1),
            }

        for d in sample_docs:
            uncached = summarize_with_cache(
                cache, d["text"], distil_name, 40, 120, 2, 0, "textrank_distilbart",
                lambda txt=d["text"]: run_textrank_distil(txt),
            )
            cached = summarize_with_cache(
                cache, d["text"], distil_name, 40, 120, 2, 0, "textrank_distilbart",
                lambda txt=d["text"]: run_textrank_distil(txt),
            )
            fallback_preds.append(uncached["summary"])
            fallback_runs.append({
                "id": d["id"],
                "source": d["source"],
                "token_count": d["token_count"],
                "uncached_sec": uncached["elapsed_sec"],
                "cached_sec": cached["elapsed_sec"],
                "peak_memory_mb": uncached["peak_memory_mb"],
            })
            print(
                f"  [fallback] {d['id']} ({d['token_count']} tok): uncached={uncached['elapsed_sec']}s, "
                f"cached={cached['elapsed_sec']}s, peak_mem={uncached['peak_memory_mb']} MB"
            )

        del distil
        gc.collect()

    output = {
        "device": "cpu",
        "sample_articles": [{"id": d["id"], "source": d["source"], "token_count": d["token_count"]} for d in sample_docs],
        "pegasus_direct": (
            {"model": pegasus_name, "error": pegasus_error}
            if pegasus_error is not None
            else {
                "model": pegasus_name,
                "avg_uncached_sec": pegasus_avg_uncached,
                "avg_cached_sec": pegasus_avg_cached,
                "max_peak_memory_mb": pegasus_peak_mem,
                "target_under_10s_met": pegasus_avg_uncached < 10.0,
                "sample_rouge": pegasus_rouge,
                "runs": pegasus_runs,
            }
        ),
    }

    if distil_direct_runs:
        dd_avg_uncached = round(sum(r["uncached_sec"] for r in distil_direct_runs) / len(distil_direct_runs), 2)
        dd_avg_cached = round(sum(r["cached_sec"] for r in distil_direct_runs) / len(distil_direct_runs), 5)
        dd_peak_mem = max(r["peak_memory_mb"] for r in distil_direct_runs)
        dd_rouge = compute_rouge(distil_direct_preds, refs)
        output["distilbart_direct"] = {
            "model": distil_name,
            "avg_uncached_sec": dd_avg_uncached,
            "avg_cached_sec": dd_avg_cached,
            "max_peak_memory_mb": dd_peak_mem,
            "target_under_10s_met": dd_avg_uncached < 10.0,
            "sample_rouge": dd_rouge,
            "runs": distil_direct_runs,
        }

    if fallback_runs:
        fb_avg_uncached = round(sum(r["uncached_sec"] for r in fallback_runs) / len(fallback_runs), 2)
        fb_avg_cached = round(sum(r["cached_sec"] for r in fallback_runs) / len(fallback_runs), 5)
        fb_peak_mem = max(r["peak_memory_mb"] for r in fallback_runs)
        fb_rouge = compute_rouge(fallback_preds, refs)
        output["textrank_distilbart_fallback"] = {
            "model": distil_name,
            "strategy": "TextRank (8 sentences) -> distilbart once (beams=2)",
            "avg_uncached_sec": fb_avg_uncached,
            "avg_cached_sec": fb_avg_cached,
            "max_peak_memory_mb": fb_peak_mem,
            "target_under_10s_met": fb_avg_uncached < 10.0,
            "sample_rouge": fb_rouge,
            "runs": fallback_runs,
        }

    out_path = Path("outputs/phase6_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nPhase 6 benchmark saved to {out_path}")


if __name__ == "__main__":
    main()
