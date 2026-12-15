"""
Shared abstractive summariser using Hugging Face model.generate() directly.
Supports sentence-boundary chunking with optional sentence overlap and
hierarchical merging for long documents (> model token limit).
"""

import os
import re
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.textrank import split_sentences
from src.utils import get_device, get_memory_mb


def clean_model_output(text: str, model_name: str) -> str:
    """Clean generated summary text (e.g., remove <n> newline markers from Pegasus)."""
    if "pegasus" in model_name.lower():
        text = text.replace("<n>", " ")
    return re.sub(r"\s+", " ", text).strip()


def chunk_sentences(
    sentences: list[str],
    tokenizer,
    max_tokens: int,
    overlap_sentences: int = 0,
) -> list[str]:
    """
    Group sentences into chunks that stay within `max_tokens`.
    If `overlap_sentences` > 0, repeat that many trailing sentences at the start of the next chunk.
    """
    if not sentences:
        return []

    chunks = []
    current_sents = []
    current_tokens = 0

    for sent in sentences:
        sent_tokens = len(tokenizer.encode(sent, add_special_tokens=False))
        # If a single sentence exceeds max_tokens, truncate it safely
        if sent_tokens > max_tokens:
            if current_sents:
                chunks.append(" ".join(current_sents))
                current_sents = []
                current_tokens = 0
            ids = tokenizer.encode(sent, add_special_tokens=False)[:max_tokens]
            chunks.append(tokenizer.decode(ids, skip_special_tokens=True))
            continue

        if current_tokens + sent_tokens > max_tokens and current_sents:
            chunks.append(" ".join(current_sents))
            if overlap_sentences > 0:
                overlap = current_sents[-overlap_sentences:]
                current_sents = list(overlap)
                current_tokens = sum(
                    len(tokenizer.encode(s, add_special_tokens=False)) for s in current_sents
                )
            else:
                current_sents = []
                current_tokens = 0

            # If overlap + new sentence still exceeds max_tokens, drop overlap
            if current_tokens + sent_tokens > max_tokens:
                current_sents = []
                current_tokens = 0

        current_sents.append(sent)
        current_tokens += sent_tokens

    if current_sents:
        chunks.append(" ".join(current_sents))

    return chunks


class AbstractiveSummarizer:
    """Wrapper around a Hugging Face Seq2Seq model calling model.generate() directly."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.device = get_device()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        except ValueError:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.model.eval()

        # Respect model's max input length (1024 for BART/DistilBART/Pegasus), leaving buffer for special tokens
        raw_max = getattr(self.tokenizer, "model_max_length", 1024)
        if raw_max is None or raw_max > 100000:
            raw_max = 1024
        self.max_input_tokens = min(int(raw_max), 1024) - 32

    def _generate_once(
        self,
        text: str,
        min_length: int = 40,
        max_length: int = 140,
        num_beams: int = 4,
    ) -> str:
        """Run a single model.generate() call on text that fits within max_input_tokens."""
        inputs = self.tokenizer(
            text,
            max_length=self.max_input_tokens + 32,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                min_length=min_length,
                max_length=max_length,
                num_beams=num_beams,
                length_penalty=2.0,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )

        decoded = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return clean_model_output(decoded, self.model_name)

    def summarize(
        self,
        text: str,
        min_length: int = 40,
        max_length: int = 140,
        num_beams: int = 4,
        chunk_overlap: int = 0,
    ) -> dict:
        """
        Summarise a document of any length.
        Long documents are split on sentence boundaries, each chunk is summarised,
        and the chunk summaries are merged and summarised again.
        Returns summary text, chunk count, elapsed seconds, and peak memory (MB).
        """
        start_time = time.perf_counter()
        peak_mem = get_memory_mb()

        total_tokens = len(self.tokenizer.encode(text, add_special_tokens=False))
        if total_tokens <= self.max_input_tokens:
            summary = self._generate_once(text, min_length, max_length, num_beams)
            peak_mem = max(peak_mem, get_memory_mb())
            return {
                "summary": summary,
                "num_chunks": 1,
                "elapsed_sec": round(time.perf_counter() - start_time, 2),
                "peak_memory_mb": round(peak_mem, 1),
            }

        # Split long document on sentence boundaries
        sentences = split_sentences(text)
        chunks = chunk_sentences(
            sentences,
            self.tokenizer,
            max_tokens=self.max_input_tokens,
            overlap_sentences=chunk_overlap,
        )

        # Stage 1: summarise each chunk
        chunk_summaries = []
        for chunk in chunks:
            cs = self._generate_once(chunk, min_length=min_length, max_length=max_length, num_beams=num_beams)
            chunk_summaries.append(cs)
            peak_mem = max(peak_mem, get_memory_mb())

        merged = " ".join(chunk_summaries)

        # Stage 2: merge and summarise again (repeat if merged text is still > limit)
        merged_tokens = len(self.tokenizer.encode(merged, add_special_tokens=False))
        if merged_tokens > self.max_input_tokens:
            merged_sents = split_sentences(merged)
            sub_chunks = chunk_sentences(
                merged_sents,
                self.tokenizer,
                max_tokens=self.max_input_tokens,
                overlap_sentences=0,
            )
            merged = " ".join(
                self._generate_once(sc, min_length=min_length, max_length=max_length, num_beams=num_beams)
                for sc in sub_chunks
            )

        final_summary = self._generate_once(merged, min_length=min_length, max_length=max_length, num_beams=num_beams)
        peak_mem = max(peak_mem, get_memory_mb())

        return {
            "summary": final_summary,
            "num_chunks": len(chunks),
            "elapsed_sec": round(time.perf_counter() - start_time, 2),
            "peak_memory_mb": round(peak_mem, 1),
        }
