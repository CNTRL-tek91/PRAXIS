"""
PRAXIS — End-to-End Phase 1 Pipeline Verification
===================================================
Runs the full Phase 1 pipeline: generate → preprocess → SQL → features → NER → notes
Verifies outputs at each step.
"""

import sys
import shutil
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def verify_file(path: str, min_size: int = 100) -> bool:
    p = Path(path)
    if not p.exists():
        logger.error("  MISSING: %s", path)
        return False
    size = p.stat().st_size
    if size < min_size:
        logger.error("  TOO SMALL (%d bytes): %s", size, path)
        return False
    logger.info("  OK: %-45s (%d bytes)", p.name, size)
    return True


def main():
    logger.info("=" * 60)
    logger.info("PRAXIS Phase 1 — End-to-End Pipeline Verification")
    logger.info("=" * 60)

    # Clean previous outputs
    for d in ["data/raw", "data/processed", "data/features", "data/sql_results", "data/ner", "data/notes"]:
        p = Path(d)
        if p.exists():
            shutil.rmtree(p)

    errors = 0

    # ── Step 1: Generate Data ───────────────────────────────────
    logger.info("\n[1/6] Generating clinical data (100 patients)...")
    from praxis.data.generator import ClinicalDataGenerator
    gen = ClinicalDataGenerator(db_path="data/raw/praxis_clinical.db", seed=42)
    gen.generate(n_patients=100)
    if not verify_file("data/raw/praxis_clinical.db", min_size=1000):
        errors += 1

    # ── Step 2: Preprocess ──────────────────────────────────────
    logger.info("\n[2/6] Preprocessing data...")
    from praxis.data.preprocessing import ClinicalDataPreprocessor
    prep = ClinicalDataPreprocessor()
    prep.run()
    for table in ["patients", "admissions", "labs", "vitals", "medications", "diagnoses", "clinical_notes", "cohort"]:
        if not verify_file(f"data/processed/{table}.parquet"):
            errors += 1

    # ── Step 3: SQL Analysis ────────────────────────────────────
    logger.info("\n[3/6] Running SQL analysis queries...")
    from praxis.data.sql_queries import ClinicalSQLAnalyzer
    analyzer = ClinicalSQLAnalyzer()
    results = analyzer.run_all()
    if len(results) < 10:
        logger.error("  Only %d queries ran (expected 14)", len(results))
        errors += 1
    else:
        logger.info("  OK: %d queries executed", len(results))

    # ── Step 4: Feature Engineering ─────────────────────────────
    logger.info("\n[4/6] Running feature engineering...")
    from praxis.data.feature_engineering import ClinicalFeatureEngineer
    eng = ClinicalFeatureEngineer()
    eng.run()
    if not verify_file("data/features/features.parquet"):
        errors += 1
    if not verify_file("data/features/feature_metadata.csv"):
        errors += 1

    # ── Step 5: Clinical NER ────────────────────────────────────
    logger.info("\n[5/6] Running clinical NER...")
    from praxis.nlp.clinical_ner import ClinicalNERPipeline
    import pandas as pd
    notes = pd.read_parquet("data/processed/clinical_notes.parquet")
    ner = ClinicalNERPipeline()
    entities = ner.process_notes(notes)
    Path("data/ner").mkdir(parents=True, exist_ok=True)
    entities.to_parquet("data/ner/entities.parquet", index=False)
    if len(entities) == 0:
        logger.error("  No entities extracted")
        errors += 1
    else:
        logger.info("  OK: %d entities extracted", len(entities))

    # ── Step 6: Note Processing ─────────────────────────────────
    logger.info("\n[6/6] Running note processor...")
    from praxis.nlp.note_processor import ClinicalNoteProcessor
    proc = ClinicalNoteProcessor()
    processed = proc.process_notes(notes)
    Path("data/notes").mkdir(parents=True, exist_ok=True)
    processed.to_parquet("data/notes/processed_notes.parquet", index=False)
    if len(processed) == 0:
        logger.error("  No notes processed")
        errors += 1
    else:
        logger.info("  OK: %d notes processed", len(processed))

    # ── Summary ─────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    if errors == 0:
        logger.info("PHASE 1 VERIFICATION: ALL PASSED")
    else:
        logger.error("PHASE 1 VERIFICATION: %d ERRORS", errors)
    logger.info("=" * 60)

    return errors


if __name__ == "__main__":
    sys.exit(main())
