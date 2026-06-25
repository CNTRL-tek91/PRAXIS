"""
PRAXIS — Clinical Note Processor
==================================
Handles clinical note sectioning (HPI, Assessment, Plan, etc.),
de-identification verification, and medical abbreviation normalization.
Prepares notes for downstream NLP tasks (NER, embeddings, summarization).
"""

import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


# ── Section Patterns ────────────────────────────────────────────────

SECTION_PATTERNS = [
    (r"\b(chief\s+complaint|cc)\s*:", "chief_complaint"),
    (r"\b(history\s+of\s+present\s+illness|hpi)\s*:", "hpi"),
    (r"\b(past\s+medical\s+history|pmh)\s*:", "pmh"),
    (r"\b(past\s+surgical\s+history|psh)\s*:", "psh"),
    (r"\b(medications|meds|home\s+medications)\s*:", "medications"),
    (r"\b(allergies|nkda)\s*:", "allergies"),
    (r"\b(family\s+history|fhx)\s*:", "family_history"),
    (r"\b(social\s+history|shx)\s*:", "social_history"),
    (r"\b(review\s+of\s+systems|ros)\s*:", "review_of_systems"),
    (r"\b(physical\s+exam|pe|exam|on\s+exam)\s*:", "physical_exam"),
    (r"\b(labs?|laboratory|lab\s+results?)\s*:", "labs"),
    (r"\b(imaging|radiology)\s*:", "imaging"),
    (r"\b(assessment|impression)\s*:", "assessment"),
    (r"\b(assessment\s+and\s+plan|a\s*/\s*p|a&p)\s*:", "assessment_and_plan"),
    (r"\b(plan)\s*:", "plan"),
    (r"\b(discharge\s+diagnosis|discharge\s+dx)\s*:", "discharge_diagnosis"),
    (r"\b(discharge\s+condition)\s*:", "discharge_condition"),
    (r"\b(discharge\s+instructions)\s*:", "discharge_instructions"),
    (r"\b(follow[\s-]?up)\s*:", "followup"),
    (r"\b(condition\s+at\s+discharge)\s*:", "discharge_condition"),
]

# Compile once
_SECTION_REGEXES = [(re.compile(p, re.IGNORECASE), name) for p, name in SECTION_PATTERNS]


# ── Medical Abbreviation Map ───────────────────────────────────────

ABBREVIATIONS = {
    # Vitals / Assessment
    "hr": "heart rate", "bp": "blood pressure", "sbp": "systolic blood pressure",
    "dbp": "diastolic blood pressure", "rr": "respiratory rate",
    "spo2": "oxygen saturation", "temp": "temperature",
    "gcs": "glasgow coma scale", "bmi": "body mass index",
    # Conditions
    "chf": "congestive heart failure", "cad": "coronary artery disease",
    "afib": "atrial fibrillation", "copd": "chronic obstructive pulmonary disease",
    "ckd": "chronic kidney disease", "aki": "acute kidney injury",
    "ards": "acute respiratory distress syndrome", "pe": "pulmonary embolism",
    "dvt": "deep vein thrombosis", "uti": "urinary tract infection",
    "mi": "myocardial infarction", "cva": "cerebrovascular accident",
    "tia": "transient ischemic attack", "sbo": "small bowel obstruction",
    "ams": "altered mental status", "sob": "shortness of breath",
    "doi": "date of injury", "nstemi": "non-st elevation myocardial infarction",
    "stemi": "st elevation myocardial infarction", "esrd": "end stage renal disease",
    "dm": "diabetes mellitus", "htn": "hypertension",
    # Procedures / Equipment
    "iv": "intravenous", "po": "by mouth", "sc": "subcutaneous",
    "im": "intramuscular", "prn": "as needed", "bid": "twice daily",
    "tid": "three times daily", "qid": "four times daily",
    "qd": "once daily", "qhs": "at bedtime", "qam": "every morning",
    "ett": "endotracheal tube", "ngt": "nasogastric tube",
    "picc": "peripherally inserted central catheter",
    "crrt": "continuous renal replacement therapy",
    "bipap": "bilevel positive airway pressure",
    "cpap": "continuous positive airway pressure",
    # Labs
    "cbc": "complete blood count", "bmp": "basic metabolic panel",
    "cmp": "comprehensive metabolic panel", "abg": "arterial blood gas",
    "pt": "prothrombin time", "ptt": "partial thromboplastin time",
    "inr": "international normalized ratio", "lfts": "liver function tests",
    "bun": "blood urea nitrogen", "wbc": "white blood cell count",
    "hgb": "hemoglobin", "hct": "hematocrit", "plt": "platelets",
    "esr": "erythrocyte sedimentation rate", "crp": "c-reactive protein",
    # General
    "pt": "patient", "hx": "history", "dx": "diagnosis", "tx": "treatment",
    "rx": "prescription", "sx": "symptoms", "fx": "fracture",
    "pmh": "past medical history", "fhx": "family history",
    "shx": "social history", "ros": "review of systems",
    "nkda": "no known drug allergies", "nka": "no known allergies",
    "wdwn": "well developed well nourished", "nad": "no acute distress",
    "a&o": "alert and oriented", "wnl": "within normal limits",
    "d/c": "discharge", "f/u": "follow up",
}


# ── De-identification Patterns ──────────────────────────────────────

PHI_PATTERNS = {
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "PHONE": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    "MRN": re.compile(r"\bMRN\s*[:=]?\s*\d{6,10}\b", re.IGNORECASE),
    "DOB": re.compile(r"\b(?:DOB|date\s+of\s+birth)\s*[:=]?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
                       re.IGNORECASE),
    "ADDRESS": re.compile(r"\b\d{1,5}\s+\w+\s+(?:St|Ave|Blvd|Dr|Rd|Ln|Way|Ct)\b\.?",
                          re.IGNORECASE),
    "ZIP": re.compile(r"\b\d{5}(?:-\d{4})?\b"),
}


# ── Note Processor Class ───────────────────────────────────────────

class ClinicalNoteProcessor:
    """Process clinical notes: section, normalize, and verify de-identification."""

    def __init__(self, expand_abbreviations: bool = True):
        self.expand_abbreviations = expand_abbreviations

    # ── Section Extraction ──────────────────────────────────────

    def extract_sections(self, text: str) -> dict[str, str]:
        """Parse a clinical note into named sections."""
        sections = {}
        matches = []

        for regex, section_name in _SECTION_REGEXES:
            for m in regex.finditer(text):
                matches.append((m.start(), m.end(), section_name))

        if not matches:
            return {"full_text": text.strip()}

        # Sort by position
        matches.sort(key=lambda x: x[0])

        # Extract text between section headers
        for i, (start, header_end, name) in enumerate(matches):
            if i + 1 < len(matches):
                next_start = matches[i + 1][0]
                content = text[header_end:next_start].strip()
            else:
                content = text[header_end:].strip()

            if content:
                sections[name] = content

        # Text before first section header
        if matches[0][0] > 0:
            preamble = text[:matches[0][0]].strip()
            if preamble:
                sections["preamble"] = preamble

        return sections

    # ── Text Normalization ──────────────────────────────────────

    def normalize(self, text: str) -> str:
        """Normalize clinical text: whitespace, abbreviations."""
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Expand abbreviations if enabled
        if self.expand_abbreviations:
            text = self._expand_abbreviations(text)

        return text

    @staticmethod
    def _expand_abbreviations(text: str) -> str:
        """Expand medical abbreviations to full form."""
        # Only expand standalone abbreviations (word boundaries)
        for abbr, expansion in ABBREVIATIONS.items():
            pattern = re.compile(r"\b" + re.escape(abbr) + r"\b", re.IGNORECASE)
            text = pattern.sub(expansion, text)
        return text

    # ── De-identification ───────────────────────────────────────

    def check_phi(self, text: str) -> list[dict]:
        """Scan for potential PHI (Protected Health Information) leaks."""
        findings = []
        for phi_type, pattern in PHI_PATTERNS.items():
            for m in pattern.finditer(text):
                findings.append({
                    "phi_type": phi_type,
                    "text": m.group(),
                    "start": m.start(),
                    "end": m.end(),
                })
        return findings

    def redact_phi(self, text: str) -> str:
        """Replace detected PHI with redaction tags."""
        for phi_type, pattern in PHI_PATTERNS.items():
            text = pattern.sub(f"[{phi_type}_REDACTED]", text)
        return text

    # ── Batch Processing ────────────────────────────────────────

    def process_notes(self, notes_df: pd.DataFrame,
                      text_col: str = "note_text") -> pd.DataFrame:
        """Process all notes: normalize, section, check PHI."""
        logger.info("Processing %d notes...", len(notes_df))

        results = []
        phi_count = 0

        for idx, row in notes_df.iterrows():
            text = row[text_col]
            if not isinstance(text, str) or not text.strip():
                continue

            # Normalize
            normalized = self.normalize(text)

            # Section
            sections = self.extract_sections(text)

            # PHI check
            phi_findings = self.check_phi(text)
            phi_count += len(phi_findings)

            # Redact if needed
            clean_text = self.redact_phi(normalized) if phi_findings else normalized

            results.append({
                "note_id": row.get("note_id", idx),
                "admission_id": row.get("admission_id"),
                "note_type": row.get("note_type"),
                "original_length": len(text),
                "normalized_length": len(clean_text),
                "normalized_text": clean_text,
                "n_sections": len(sections),
                "sections_found": ", ".join(sorted(sections.keys())),
                "has_assessment": int("assessment" in sections or "assessment_and_plan" in sections),
                "has_plan": int("plan" in sections or "assessment_and_plan" in sections),
                "n_phi_detected": len(phi_findings),
                "phi_types": ", ".join(set(f["phi_type"] for f in phi_findings)) if phi_findings else "",
            })

        result_df = pd.DataFrame(results)

        logger.info("  Processed %d notes", len(result_df))
        logger.info("  PHI findings: %d across all notes", phi_count)

        if not result_df.empty:
            section_stats = result_df["n_sections"].describe()
            logger.info("  Sections per note: mean=%.1f, max=%d",
                        section_stats["mean"], section_stats["max"])

        return result_df

    def extract_all_sections(self, notes_df: pd.DataFrame,
                              text_col: str = "note_text") -> pd.DataFrame:
        """Extract individual sections as rows for downstream analysis."""
        rows = []
        for idx, note in notes_df.iterrows():
            text = note[text_col]
            if not isinstance(text, str):
                continue

            sections = self.extract_sections(text)
            for section_name, content in sections.items():
                rows.append({
                    "note_id": note.get("note_id", idx),
                    "admission_id": note.get("admission_id"),
                    "note_type": note.get("note_type"),
                    "section_name": section_name,
                    "section_text": content,
                    "section_length": len(content),
                    "section_word_count": len(content.split()),
                })

        return pd.DataFrame(rows)


# ── CLI ─────────────────────────────────────────────────────────────

def main(processed_dir: str = "data/processed", output_dir: str = "data/notes"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    notes = pd.read_parquet(Path(processed_dir) / "clinical_notes.parquet")
    processor = ClinicalNoteProcessor()

    # Process notes
    processed = processor.process_notes(notes)
    processed.to_parquet(out / "processed_notes.parquet", index=False)

    # Extract sections
    sections = processor.extract_all_sections(notes)
    sections.to_parquet(out / "note_sections.parquet", index=False)

    logger.info("Section distribution:")
    if not sections.empty:
        logger.info("\n%s", sections["section_name"].value_counts().to_string())

    logger.info("Note processing complete → %s", out)


if __name__ == "__main__":
    main()
