"""
Simple TextRank extractive summariser using TF-IDF + cosine similarity + PageRank.
Reusable across Phase 2 (baseline) and Phase 6 (extractive-then-abstractive fallback).
"""

import re

import nltk
import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|U\.S|U\.K|Sec|No|Inc|Ltd|Corp|Co|vs|v|e\.g|i\.e|etc|Jan|Feb|Mar|Apr|Aug|Sept|Oct|Nov|Dec)\.$",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """
    Split text into clean, non-empty sentences.
    Uses NLTK's Punkt tokenizer if already installed locally; otherwise uses a
    lightweight regex splitter that avoids downloading files over a proxy.
    """
    try:
        nltk.data.find("tokenizers/punkt_tab/english/")
        sentences = nltk.sent_tokenize(text)
        return [s.strip() for s in sentences if s.strip()]
    except LookupError:
        pass

    # Lightweight regex sentence splitter (handles common abbreviations & decimals)
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", normalized)
    sentences = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if sentences and _ABBREV_RE.search(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def textrank_summarize(text: str, num_sentences: int = 3) -> str:
    """
    Pick the top `num_sentences` most central sentences using TextRank
    and return them in their original document order.
    """
    sentences = split_sentences(text)
    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    # Convert sentences to TF-IDF vectors
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        # Fallback if all words are stop words or empty vocabulary
        return " ".join(sentences[:num_sentences])

    # Measure similarity between every pair of sentences
    sim_matrix = cosine_similarity(tfidf_matrix)
    np.fill_diagonal(sim_matrix, 0.0)

    # Build graph and run PageRank
    graph = nx.from_numpy_array(sim_matrix)
    try:
        scores = nx.pagerank(graph, max_iter=200)
    except nx.PowerIterationFailedConvergence:
        # Fallback to sentence degree if PageRank does not converge
        scores = {i: float(sim_matrix[i].sum()) for i in range(len(sentences))}

    # Pick top sentences, then sort by original position
    ranked_indices = sorted(scores, key=lambda idx: scores[idx], reverse=True)[:num_sentences]
    selected_indices = sorted(ranked_indices)
    return " ".join(sentences[i] for i in selected_indices)


def lead_n_summarize(text: str, num_sentences: int = 3) -> str:
    """Sanity-check baseline: simply take the first `num_sentences` sentences."""
    sentences = split_sentences(text)
    return " ".join(sentences[:num_sentences])
