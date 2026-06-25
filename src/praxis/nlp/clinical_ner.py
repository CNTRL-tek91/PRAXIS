"""
PRAXIS — Clinical Named Entity Recognition
=============================================
SpaCy-based NER pipeline for extracting medical entities from clinical
notes: medications, diagnoses, procedures, anatomical locations, and
lab references. Uses SciSpaCy models with custom rule-based matchers.
"""

import logging
import re
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Try to load SpaCy (graceful fallback) ───────────────────────────

try:
    import spacy
    from spacy.matcher import PhraseMatcher
    from spacy.tokens import Span
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning("spacy not installed — NER will use regex fallback")


# ── Medical Lexicons for Rule-Based Matching ────────────────────────

MEDICATION_LEXICON = [
    "norepinephrine", "vasopressin", "propofol", "midazolam", "fentanyl",
    "morphine", "vancomycin", "piperacillin", "tazobactam", "meropenem",
    "heparin", "insulin", "metoprolol", "furosemide", "amiodarone",
    "aspirin", "lisinopril", "metformin", "atorvastatin", "omeprazole",
    "ceftriaxone", "azithromycin", "prednisone", "warfarin", "enoxaparin",
    "dopamine", "epinephrine", "dobutamine", "nitroglycerin", "hydralazine",
    "labetalol", "diltiazem", "pantoprazole", "acetaminophen", "ibuprofen",
]

PROCEDURE_LEXICON = [
    "intubation", "extubation", "ventilation", "mechanical ventilation",
    "central line", "arterial line", "chest tube", "thoracentesis",
    "bronchoscopy", "tracheostomy", "dialysis", "hemodialysis", "crrt",
    "cardioversion", "defibrillation", "cpr", "transfusion",
    "lumbar puncture", "paracentesis", "echocardiogram", "ct scan",
    "mri", "x-ray", "ultrasound", "endoscopy", "colonoscopy",
    "catheterization", "angiography", "biopsy", "surgery",
]

ANATOMY_LEXICON = [
    "heart", "lung", "lungs", "liver", "kidney", "kidneys", "brain",
    "abdomen", "chest", "thorax", "pelvis", "extremities", "spine",
    "airway", "trachea", "bronchi", "pleura", "pericardium", "aorta",
    "carotid", "femoral", "jugular", "subclavian", "radial",
]

CONDITION_LEXICON = [
    "sepsis", "pneumonia", "ards", "acute respiratory distress",
    "heart failure", "chf", "atrial fibrillation", "afib",
    "myocardial infarction", "mi", "stroke", "cva",
    "acute kidney injury", "aki", "renal failure",
    "diabetes", "hypertension", "copd", "cirrhosis",
    "pulmonary embolism", "pe", "deep vein thrombosis", "dvt",
    "gi bleed", "gastrointestinal bleeding", "pancreatitis",
    "encephalopathy", "delirium", "anemia", "coagulopathy",
    "hyperkalemia", "hyponatremia", "acidosis", "alkalosis",
    "hypotension", "hypovolemia", "shock", "cardiogenic shock",
]


# ── NER Entity ──────────────────────────────────────────────────────

class ClinicalEntity:
    """Represents a single extracted clinical entity."""

    __slots__ = ("text", "label", "start_char", "end_char", "confidence")

    def __init__(self, text: str, label: str, start_char: int, end_char: int,
                 confidence: float = 1.0):
        self.text = text
        self.label = label
        self.start_char = start_char
        self.end_char = end_char
        self.confidence = confidence

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "label": self.label,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "confidence": round(self.confidence, 3),
        }

    def __repr__(self):
        return f"ClinicalEntity({self.text!r}, {self.label})"


# ── Pipeline ────────────────────────────────────────────────────────

class ClinicalNERPipeline:
    """Extract medical entities from clinical text."""

    # SciSpaCy model preference order
    SCISPACY_MODELS = [
        "en_core_sci_lg",
        "en_core_sci_md",
        "en_core_sci_sm",
    ]

    def __init__(self, model_name: Optional[str] = None):
        self.nlp = None
        self.matchers: dict[str, PhraseMatcher] = {}
        self._use_spacy = SPACY_AVAILABLE

        if self._use_spacy:
            self._load_model(model_name)

    def _load_model(self, model_name: Optional[str]):
        """Load a SpaCy/SciSpaCy model, falling back through options."""
        if model_name:
            candidates = [model_name]
        else:
            candidates = self.SCISPACY_MODELS + ["en_core_web_sm"]

        for name in candidates:
            try:
                self.nlp = spacy.load(name)
                logger.info("Loaded SpaCy model: %s", name)
                self._build_matchers()
                return
            except OSError:
                continue

        # Final fallback: blank English model with matchers only
        logger.warning("No pretrained model found — using blank English + rule matchers")
        self.nlp = spacy.blank("en")
        self._build_matchers()

    def _build_matchers(self):
        """Build PhraseMatcher instances for each entity type."""
        lexicons = {
            "MEDICATION": MEDICATION_LEXICON,
            "PROCEDURE": PROCEDURE_LEXICON,
            "ANATOMY": ANATOMY_LEXICON,
            "CONDITION": CONDITION_LEXICON,
        }

        for label, terms in lexicons.items():
            matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
            patterns = [self.nlp.make_doc(term) for term in terms]
            matcher.add(label, patterns)
            self.matchers[label] = matcher

    # ── Core Extraction ─────────────────────────────────────────

    def extract(self, text: str) -> list[ClinicalEntity]:
        """Extract all clinical entities from a text string."""
        if self._use_spacy and self.nlp:
            return self._extract_spacy(text)
        return self._extract_regex(text)

    def _extract_spacy(self, text: str) -> list[ClinicalEntity]:
        """SpaCy-based extraction with model NER + rule matchers."""
        doc = self.nlp(text)
        entities = []
        seen_spans = set()

        # 1. Model-detected entities (if model has NER component)
        for ent in doc.ents:
            span_key = (ent.start_char, ent.end_char)
            if span_key not in seen_spans:
                label = self._map_scispacy_label(ent.label_)
                entities.append(ClinicalEntity(
                    text=ent.text, label=label,
                    start_char=ent.start_char, end_char=ent.end_char,
                    confidence=0.85,
                ))
                seen_spans.add(span_key)

        # 2. Rule-based matcher entities
        for label, matcher in self.matchers.items():
            matches = matcher(doc)
            for match_id, start, end in matches:
                span = doc[start:end]
                span_key = (span.start_char, span.end_char)
                if span_key not in seen_spans:
                    entities.append(ClinicalEntity(
                        text=span.text, label=label,
                        start_char=span.start_char, end_char=span.end_char,
                        confidence=0.95,
                    ))
                    seen_spans.add(span_key)

        # 3. Regex-based lab value extraction
        entities.extend(self._extract_lab_values(text))

        return sorted(entities, key=lambda e: e.start_char)

    def _extract_regex(self, text: str) -> list[ClinicalEntity]:
        """Pure regex fallback when SpaCy is unavailable."""
        entities = []
        text_lower = text.lower()

        # Match medications
        for med in MEDICATION_LEXICON:
            for m in re.finditer(re.escape(med), text_lower):
                entities.append(ClinicalEntity(
                    text=text[m.start():m.end()], label="MEDICATION",
                    start_char=m.start(), end_char=m.end(), confidence=0.9,
                ))

        # Match conditions
        for cond in CONDITION_LEXICON:
            for m in re.finditer(re.escape(cond), text_lower):
                entities.append(ClinicalEntity(
                    text=text[m.start():m.end()], label="CONDITION",
                    start_char=m.start(), end_char=m.end(), confidence=0.9,
                ))

        # Match procedures
        for proc in PROCEDURE_LEXICON:
            for m in re.finditer(re.escape(proc), text_lower):
                entities.append(ClinicalEntity(
                    text=text[m.start():m.end()], label="PROCEDURE",
                    start_char=m.start(), end_char=m.end(), confidence=0.9,
                ))

        # Lab values
        entities.extend(self._extract_lab_values(text))

        return sorted(entities, key=lambda e: e.start_char)

    @staticmethod
    def _extract_lab_values(text: str) -> list[ClinicalEntity]:
        """Extract lab values like 'creatinine 2.4 mg/dL'."""
        lab_pattern = re.compile(
            r'\b(creatinine|bun|sodium|potassium|glucose|hemoglobin|wbc|'
            r'platelets|lactate|troponin|albumin|bilirubin|inr|pco2|ph)\b'
            r'\s*[:=]?\s*'
            r'(\d+\.?\d*)\s*'
            r'(mg/dL|mEq/L|g/dL|K/uL|mmol/L|ng/mL|mmHg|%)?',
            re.IGNORECASE
        )
        entities = []
        for m in lab_pattern.finditer(text):
            entities.append(ClinicalEntity(
                text=m.group(0).strip(), label="LAB_VALUE",
                start_char=m.start(), end_char=m.end(),
                confidence=0.92,
            ))
        return entities

    @staticmethod
    def _map_scispacy_label(label: str) -> str:
        """Map SciSpaCy entity labels to our schema."""
        mapping = {
            "ENTITY": "MEDICAL_ENTITY",
            "GGP": "GENE_PROTEIN",
            "SO": "SEQUENCE",
            "TAXON": "ORGANISM",
            "CHEBI": "CHEMICAL",
            "GO": "GENE_ONTOLOGY",
            "CL": "CELL",
            "DNA": "DNA",
            "RNA": "RNA",
            "CELL_TYPE": "CELL",
            "CELL_LINE": "CELL_LINE",
            "PROTEIN": "PROTEIN",
            "DISEASE": "CONDITION",
            "CHEMICAL": "MEDICATION",
        }
        return mapping.get(label, label)

    # ── Batch Processing ────────────────────────────────────────

    def process_notes(self, notes_df: pd.DataFrame,
                      text_col: str = "note_text") -> pd.DataFrame:
        """Extract entities from all clinical notes. Returns entity DataFrame."""
        logger.info("Processing %d clinical notes...", len(notes_df))
        rows = []

        for idx, note in notes_df.iterrows():
            text = note[text_col]
            if not isinstance(text, str) or not text.strip():
                continue

            entities = self.extract(text)
            for ent in entities:
                rows.append({
                    "note_id": note.get("note_id", idx),
                    "admission_id": note.get("admission_id"),
                    "note_type": note.get("note_type"),
                    **ent.to_dict(),
                })

        result = pd.DataFrame(rows)
        if not result.empty:
            logger.info("  Extracted %d entities across %d entity types",
                        len(result), result["label"].nunique())
            logger.info("  Entity distribution:\n%s",
                        result["label"].value_counts().to_string())
        return result

    def entity_summary(self, entities_df: pd.DataFrame) -> pd.DataFrame:
        """Summarize entity counts per admission."""
        if entities_df.empty:
            return pd.DataFrame()

        summary = (
            entities_df.groupby(["admission_id", "label"])
            .agg(
                count=("text", "count"),
                unique_entities=("text", "nunique"),
                entities=("text", lambda x: ", ".join(sorted(set(x.str.lower()))[:5])),
            )
            .reset_index()
        )
        return summary


# ── CLI ─────────────────────────────────────────────────────────────

def main(processed_dir: str = "data/processed", output_dir: str = "data/ner"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    notes = pd.read_parquet(Path(processed_dir) / "clinical_notes.parquet")
    pipeline = ClinicalNERPipeline()
    entities = pipeline.process_notes(notes)

    if not entities.empty:
        entities.to_parquet(out / "entities.parquet", index=False)
        summary = pipeline.entity_summary(entities)
        summary.to_csv(out / "entity_summary.csv", index=False)
        logger.info("NER results saved → %s", out)
    else:
        logger.warning("No entities extracted")


if __name__ == "__main__":
    main()
