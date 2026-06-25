"""
PRAXIS — Hallucination Detection
===================================
Detects factual inconsistencies and hallucinations in generated
clinical summaries by cross-referencing against source notes
and clinical knowledge.
"""

import logging
import re
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class HallucinationDetector:
    """
    Detect hallucinations in clinical text generation.

    Methods:
    1. Entity verification — check that entities in summary exist in source
    2. Numerical consistency — verify lab/vital values match
    3. Negation detection — catch flipped assertions
    4. Semantic similarity — measure summary-source alignment
    """

    def __init__(self):
        self.embedder = None

    # ── Entity Verification ─────────────────────────────────────

    def check_entity_consistency(
        self,
        source: str,
        summary: str,
    ) -> dict:
        """
        Verify that medical entities mentioned in the summary
        actually appear in the source document.
        """
        source_entities = self._extract_entities(source)
        summary_entities = self._extract_entities(summary)

        if not summary_entities:
            return {
                "check": "entity_consistency",
                "status": "pass",
                "score": 1.0,
                "details": "No entities in summary",
            }

        # Check which summary entities are grounded in source
        grounded = set()
        hallucinated = set()

        source_lower = source.lower()
        for entity in summary_entities:
            if entity.lower() in source_lower:
                grounded.add(entity)
            else:
                hallucinated.add(entity)

        score = len(grounded) / len(summary_entities) if summary_entities else 1.0

        return {
            "check": "entity_consistency",
            "status": "pass" if score >= 0.8 else "warning" if score >= 0.5 else "fail",
            "score": round(score, 3),
            "n_grounded": len(grounded),
            "n_hallucinated": len(hallucinated),
            "hallucinated_entities": list(hallucinated),
        }

    # ── Numerical Consistency ───────────────────────────────────

    def check_numerical_consistency(
        self,
        source: str,
        summary: str,
    ) -> dict:
        """Check that numbers in summary match numbers in source."""
        source_numbers = self._extract_numbers(source)
        summary_numbers = self._extract_numbers(summary)

        if not summary_numbers:
            return {
                "check": "numerical_consistency",
                "status": "pass",
                "score": 1.0,
                "details": "No numbers in summary",
            }

        matched = 0
        mismatched = []

        for num_ctx in summary_numbers:
            num = num_ctx["value"]
            # Check if this number appears in source (with context)
            if any(abs(num - sn["value"]) < 0.01 for sn in source_numbers):
                matched += 1
            else:
                # Allow for rounding
                if any(abs(num - sn["value"]) / max(abs(sn["value"]), 0.01) < 0.1
                       for sn in source_numbers):
                    matched += 1
                else:
                    mismatched.append(num_ctx)

        score = matched / len(summary_numbers) if summary_numbers else 1.0

        return {
            "check": "numerical_consistency",
            "status": "pass" if score >= 0.8 else "warning" if score >= 0.5 else "fail",
            "score": round(score, 3),
            "n_matched": matched,
            "n_mismatched": len(mismatched),
            "mismatched": mismatched[:5],
        }

    # ── Negation Detection ──────────────────────────────────────

    def check_negation_consistency(
        self,
        source: str,
        summary: str,
    ) -> dict:
        """
        Detect if the summary flips negations from the source.
        E.g., source says "no fever" but summary says "fever present".
        """
        negation_patterns = [
            (r"no\s+(\w+)", r"\1"),  # "no fever" vs "fever"
            (r"denies\s+(\w+)", r"\1"),
            (r"without\s+(\w+)", r"\1"),
            (r"negative\s+for\s+(\w+)", r"\1"),
            (r"ruled\s+out\s+(\w+)", r"\1"),
            (r"absent\s+(\w+)", r"\1"),
        ]

        source_negated = set()
        for pattern, _ in negation_patterns:
            for m in re.finditer(pattern, source, re.IGNORECASE):
                source_negated.add(m.group(1).lower())

        # Check if summary asserts something the source negated
        flipped = []
        summary_lower = summary.lower()
        for neg_term in source_negated:
            # If the term appears in summary WITHOUT negation
            if neg_term in summary_lower:
                # Check if it's also negated in summary
                negated_in_summary = any(
                    re.search(p.replace(r"(\w+)", re.escape(neg_term)), summary, re.IGNORECASE)
                    for p, _ in negation_patterns
                )
                if not negated_in_summary:
                    flipped.append(neg_term)

        score = 1.0 - (len(flipped) / max(len(source_negated), 1)) if source_negated else 1.0

        return {
            "check": "negation_consistency",
            "status": "pass" if not flipped else "warning",
            "score": round(max(score, 0), 3),
            "n_source_negations": len(source_negated),
            "n_flipped": len(flipped),
            "flipped_terms": flipped,
        }

    # ── Semantic Similarity ─────────────────────────────────────

    def check_semantic_similarity(
        self,
        source: str,
        summary: str,
        threshold: float = 0.3,
    ) -> dict:
        """
        Compute semantic similarity between source and summary.
        Low similarity suggests the summary diverges from the source.
        """
        if self.embedder is None:
            self._load_embedder()

        source_emb = self.embedder.encode([source])
        summary_emb = self.embedder.encode([summary])

        # Cosine similarity
        sim = float(np.dot(source_emb[0], summary_emb[0]) / (
            np.linalg.norm(source_emb[0]) * np.linalg.norm(summary_emb[0]) + 1e-8
        ))

        return {
            "check": "semantic_similarity",
            "status": "pass" if sim >= threshold else "warning",
            "score": round(sim, 3),
            "threshold": threshold,
        }

    # ── Full Check ──────────────────────────────────────────────

    def detect(self, source: str, summary: str) -> dict:
        """Run all hallucination checks and return a comprehensive report."""
        checks = [
            self.check_entity_consistency(source, summary),
            self.check_numerical_consistency(source, summary),
            self.check_negation_consistency(source, summary),
            self.check_semantic_similarity(source, summary),
        ]

        # Aggregate score
        scores = [c["score"] for c in checks]
        overall_score = float(np.mean(scores))
        any_fail = any(c["status"] == "fail" for c in checks)
        any_warning = any(c["status"] == "warning" for c in checks)

        return {
            "overall_score": round(overall_score, 3),
            "status": "fail" if any_fail else "warning" if any_warning else "pass",
            "checks": checks,
        }

    def batch_detect(
        self,
        sources: list[str],
        summaries: list[str],
    ) -> pd.DataFrame:
        """Run hallucination detection on a batch of source-summary pairs."""
        results = []
        for source, summary in zip(sources, summaries):
            report = self.detect(source, summary)
            results.append({
                "overall_score": report["overall_score"],
                "status": report["status"],
                "entity_score": report["checks"][0]["score"],
                "numerical_score": report["checks"][1]["score"],
                "negation_score": report["checks"][2]["score"],
                "semantic_score": report["checks"][3]["score"],
            })
        return pd.DataFrame(results)

    # ── Helpers ─────────────────────────────────────────────────

    @staticmethod
    def _extract_entities(text: str) -> set[str]:
        """Extract medical entities using simple pattern matching."""
        from praxis.nlp.clinical_ner import (
            MEDICATION_LEXICON, CONDITION_LEXICON, PROCEDURE_LEXICON,
        )
        entities = set()
        text_lower = text.lower()
        for term in MEDICATION_LEXICON + CONDITION_LEXICON + PROCEDURE_LEXICON:
            if term in text_lower:
                entities.add(term)
        return entities

    @staticmethod
    def _extract_numbers(text: str) -> list[dict]:
        """Extract numbers with surrounding context."""
        pattern = re.compile(r'(\w+\s+)?(\d+\.?\d*)\s*(mg|mL|mmol|mEq|g|%|mmHg|bpm|L)?')
        results = []
        for m in pattern.finditer(text):
            try:
                val = float(m.group(2))
                results.append({
                    "value": val,
                    "context": m.group(0).strip(),
                    "unit": m.group(3) or "",
                })
            except ValueError:
                continue
        return results

    def _load_embedder(self):
        """Load sentence embedding model for semantic similarity."""
        try:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        except ImportError:
            from praxis.llm.rag_pipeline import _RandomEmbedder
            self.embedder = _RandomEmbedder()
            logger.warning("Using random embeddings (install sentence-transformers)")
