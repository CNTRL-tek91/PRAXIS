"""Full-scale verification of the 10K patient dataset."""
import sys
sys.path.insert(0, "src")

import pandas as pd
import pathlib
import os

print("=" * 60)
print("PRAXIS — Full-Scale Dataset Verification (10K Patients)")
print("=" * 60)

# Database size
db_path = "data/raw/praxis_clinical.db"
db_size_mb = os.path.getsize(db_path) / (1024 * 1024)
print(f"\nSQLite database: {db_size_mb:.1f} MB")

# Processed parquets
print("\n--- Processed Data ---")
total_rows = 0
for f in sorted(pathlib.Path("data/processed").glob("*.parquet")):
    df = pd.read_parquet(f)
    total_rows += len(df)
    size_kb = os.path.getsize(f) / 1024
    print(f"  {f.stem:20s}: {len(df):>10,} rows  ({size_kb:>8,.1f} KB)")

print(f"  {'TOTAL':20s}: {total_rows:>10,} rows")

# Feature matrix
print("\n--- Feature Matrix ---")
features = pd.read_parquet("data/features/features.parquet")
print(f"  Shape: {features.shape[0]:,} rows x {features.shape[1]} columns")
print(f"  Mortality rate: {features['mortality'].mean():.1%}")
print(f"  Readmission rate: {features['readmission_30d'].mean():.1%}")
print(f"  Median LOS: {features['los_days'].median():.1f} days")

# Module verification
print("\n--- Module Import Verification ---")
modules = [
    "praxis.data.generator",
    "praxis.data.preprocessing",
    "praxis.data.feature_engineering",
    "praxis.data.sql_queries",
    "praxis.nlp.clinical_ner",
    "praxis.nlp.note_processor",
    "praxis.models.structured_encoder",
    "praxis.models.text_encoder",
    "praxis.models.fusion",
    "praxis.models.outcome_predictor",
    "praxis.models.training",
    "praxis.causal.propensity",
    "praxis.causal.treatment_effects",
    "praxis.causal.validation",
    "praxis.llm.qlora_finetuning",
    "praxis.llm.rag_pipeline",
    "praxis.llm.clinical_summarizer",
    "praxis.llm.hallucination_detection",
    "praxis.serving.api",
    "praxis.serving.monitoring",
    "praxis.serving.explainability",
]

ok = 0
for m in modules:
    try:
        __import__(m)
        ok += 1
    except Exception as e:
        print(f"  FAIL: {m} — {e}")

print(f"  {ok}/{len(modules)} modules OK")

# Notebook count
nb_count = len(list(pathlib.Path("notebooks").glob("*.ipynb")))
print(f"\n--- Notebooks: {nb_count} ---")
for f in sorted(pathlib.Path("notebooks").glob("*.ipynb")):
    print(f"  {f.name}")

print("\n" + "=" * 60)
print("PRAXIS FULL-SCALE VERIFICATION COMPLETE")
print("=" * 60)
