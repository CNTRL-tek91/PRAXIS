"""
PRAXIS — Clinical Summarizer
===============================
End-to-end clinical note summarization combining the QLoRA-tuned LLM
with RAG retrieval. Supports multiple summarization modes and
evaluation metrics.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ClinicalSummarizer:
    """
    Generate clinical summaries from patient notes.

    Supports three modes:
    1. extractive  — Select key sentences from the note
    2. abstractive — Use the fine-tuned LLM
    3. rag         — RAG-augmented LLM generation
    """

    def __init__(
        self,
        mode: str = "extractive",
        qlora_trainer=None,
        rag_pipeline=None,
    ):
        self.mode = mode
        self.qlora = qlora_trainer
        self.rag = rag_pipeline

    # ── Extractive Summarization ────────────────────────────────

    def extractive_summary(
        self,
        text: str,
        n_sentences: int = 5,
    ) -> str:
        """
        Extract key sentences using TF-IDF importance scoring.
        No LLM required — pure NLP baseline.
        """
        sentences = self._split_sentences(text)
        if len(sentences) <= n_sentences:
            return " ".join(sentences)

        # Score sentences by TF-IDF-like importance
        scores = self._score_sentences(sentences)
        top_idx = np.argsort(scores)[::-1][:n_sentences]

        # Preserve original order
        top_idx = sorted(top_idx)
        return " ".join(sentences[i] for i in top_idx)

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into sentences."""
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    @staticmethod
    def _score_sentences(sentences: list[str]) -> np.ndarray:
        """Score sentences by word importance (simplified TF-IDF)."""
        from collections import Counter

        # Word frequency across all sentences
        all_words = []
        for s in sentences:
            all_words.extend(s.lower().split())
        word_freq = Counter(all_words)
        n_docs = len(sentences)

        # Document frequency
        doc_freq = Counter()
        for s in sentences:
            doc_freq.update(set(s.lower().split()))

        # Score each sentence
        scores = np.zeros(len(sentences))
        for i, s in enumerate(sentences):
            words = s.lower().split()
            if not words:
                continue

            # Clinical keyword boost
            clinical_keywords = {
                "diagnosis", "treatment", "prognosis", "assessment",
                "plan", "medication", "follow-up", "discharge",
                "history", "examination", "lab", "vital", "condition",
                "procedure", "admitted", "presenting", "improved",
            }

            word_scores = []
            for w in words:
                tf = word_freq[w] / len(all_words)
                idf = np.log(n_docs / max(doc_freq[w], 1))
                boost = 2.0 if w in clinical_keywords else 1.0
                word_scores.append(tf * idf * boost)

            scores[i] = np.mean(word_scores) * np.log(len(words) + 1)

            # Position bonus (first and last sentences are important)
            if i < 2 or i >= len(sentences) - 2:
                scores[i] *= 1.3

        return scores

    # ── Abstractive Summarization ───────────────────────────────

    def abstractive_summary(self, text: str, **kwargs) -> str:
        """Generate summary using the fine-tuned LLM."""
        if self.qlora is None:
            logger.warning("No LLM loaded — falling back to extractive")
            return self.extractive_summary(text)

        return self.qlora.generate(text, **kwargs)

    # ── RAG-Augmented Summarization ─────────────────────────────

    def rag_summary(self, text: str, **kwargs) -> str:
        """Generate summary with retrieved clinical context."""
        if self.rag is None or self.qlora is None:
            logger.warning("RAG or LLM not available — falling back to extractive")
            return self.extractive_summary(text)

        # Build RAG prompt
        prompt = self.rag.augmented_prompt(query=text[:200], note_text=text)

        # Generate
        return self.qlora.generate(prompt, **kwargs)

    # ── Main API ────────────────────────────────────────────────

    def summarize(self, text: str, **kwargs) -> dict:
        """Generate summary using the configured mode."""
        if self.mode == "extractive":
            summary = self.extractive_summary(text, **kwargs)
        elif self.mode == "abstractive":
            summary = self.abstractive_summary(text, **kwargs)
        elif self.mode == "rag":
            summary = self.rag_summary(text, **kwargs)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        return {
            "mode": self.mode,
            "summary": summary,
            "input_length": len(text.split()),
            "output_length": len(summary.split()),
            "compression_ratio": len(text.split()) / max(len(summary.split()), 1),
        }

    def batch_summarize(
        self,
        notes_df: pd.DataFrame,
        text_col: str = "note_text",
        max_notes: int = 100,
    ) -> pd.DataFrame:
        """Summarize a batch of clinical notes."""
        results = []

        for idx, row in notes_df.head(max_notes).iterrows():
            text = row[text_col]
            if not isinstance(text, str) or not text.strip():
                continue

            result = self.summarize(text)
            result["note_id"] = row.get("note_id", idx)
            result["admission_id"] = row.get("admission_id")
            result["note_type"] = row.get("note_type")
            results.append(result)

        logger.info("Summarized %d notes (mode=%s)", len(results), self.mode)
        return pd.DataFrame(results)
