"""
PRAXIS — Data Preprocessing & Validation
=========================================
Loads raw SQLite data, cleans it, validates with Great Expectations-style
checks, and exports analysis-ready Parquet files.
"""

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Validation Rules ────────────────────────────────────────────────

EXPECTED_RANGES = {
    "age": (18, 99),
    "weight_kg": (30, 300),
    "height_cm": (120, 220),
    "los_days": (0.1, 90),
}

LAB_VALID_RANGES = {
    "creatinine":    (0.1, 25.0),
    "bun":           (1, 150),
    "sodium":        (100, 180),
    "potassium":     (1.5, 10.0),
    "glucose":       (10, 800),
    "hemoglobin":    (2.0, 25.0),
    "wbc":           (0.1, 100.0),
    "platelets":     (5, 1500),
    "lactate":       (0.1, 30.0),
    "troponin":      (0.0, 50.0),
    "albumin":       (0.5, 7.0),
    "bilirubin":     (0.0, 40.0),
    "inr":           (0.5, 10.0),
    "pco2":          (10, 120),
    "ph":            (6.8, 7.8),
}

VITAL_VALID_RANGES = {
    "heart_rate":       (20, 250),
    "sbp":              (40, 260),
    "dbp":              (20, 160),
    "respiratory_rate": (4, 60),
    "spo2":             (50, 100),
    "temperature":      (30.0, 43.0),
}


# ── Main Preprocessing Class ───────────────────────────────────────

class ClinicalDataPreprocessor:
    """Cleans, validates, and exports clinical data from SQLite to Parquet."""

    def __init__(
        self,
        db_path: str = "data/raw/praxis_clinical.db",
        output_dir: str = "data/processed",
    ):
        self.db_path = Path(db_path)
        self.output_dir = Path(output_dir)
        self.validation_report: dict[str, list[str]] = {}

    # ── Public API ──────────────────────────────────────────────

    def run(self) -> Path:
        """Execute full preprocessing pipeline. Returns output directory."""
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {self.db_path}")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))

        try:
            # Load raw tables
            patients = pd.read_sql("SELECT * FROM patients", conn)
            admissions = pd.read_sql("SELECT * FROM admissions", conn)
            labs = pd.read_sql("SELECT * FROM labs", conn)
            vitals = pd.read_sql("SELECT * FROM vitals", conn)
            meds = pd.read_sql("SELECT * FROM medications", conn)
            diagnoses = pd.read_sql("SELECT * FROM diagnoses", conn)
            notes = pd.read_sql("SELECT * FROM clinical_notes", conn)

            logger.info("Loaded raw data: %d patients, %d admissions",
                        len(patients), len(admissions))

            # Clean each table
            patients = self._clean_patients(patients)
            admissions = self._clean_admissions(admissions)
            labs = self._clean_labs(labs)
            vitals = self._clean_vitals(vitals)
            meds = self._clean_medications(meds)
            diagnoses = self._clean_diagnoses(diagnoses)
            notes = self._clean_notes(notes)

            # Validate referential integrity
            self._validate_referential_integrity(
                patients, admissions, labs, vitals, meds, diagnoses, notes
            )

            # Export to Parquet
            self._export(patients, "patients")
            self._export(admissions, "admissions")
            self._export(labs, "labs")
            self._export(vitals, "vitals")
            self._export(meds, "medications")
            self._export(diagnoses, "diagnoses")
            self._export(notes, "clinical_notes")

            # Create master cohort table (patient + admission level)
            cohort = self._build_cohort(patients, admissions, labs, vitals, meds, diagnoses)
            self._export(cohort, "cohort")

            # Print validation summary
            self._print_validation_report()

        finally:
            conn.close()

        logger.info("Preprocessing complete → %s", self.output_dir)
        return self.output_dir

    # ── Cleaning Functions ──────────────────────────────────────

    def _clean_patients(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean patients table."""
        issues = []
        n_before = len(df)

        # Drop duplicates
        df = df.drop_duplicates(subset=["patient_id"]).copy()

        # Clamp age
        lo, hi = EXPECTED_RANGES["age"]
        mask = (df["age"] < lo) | (df["age"] > hi)
        if mask.any():
            issues.append(f"Clamped {mask.sum()} ages to [{lo}, {hi}]")
            df["age"] = df["age"].clip(lo, hi)

        # Clamp weight/height
        for col in ("weight_kg", "height_cm"):
            lo, hi = EXPECTED_RANGES[col]
            mask = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            if mask.any():
                issues.append(f"Clamped {mask.sum()} {col} to [{lo}, {hi}]")
                df[col] = df[col].clip(lo, hi)

        # Standardize sex
        df["sex"] = df["sex"].str.upper().str.strip()
        invalid_sex = ~df["sex"].isin(["M", "F"])
        if invalid_sex.any():
            issues.append(f"Dropped {invalid_sex.sum()} rows with invalid sex")
            df = df[~invalid_sex]

        # BMI derived column
        df["bmi"] = (df["weight_kg"] / ((df["height_cm"] / 100) ** 2)).round(1)

        issues.append(f"Kept {len(df)}/{n_before} patients")
        self.validation_report["patients"] = issues
        return df

    def _clean_admissions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean admissions table."""
        issues = []
        n_before = len(df)

        df = df.drop_duplicates(subset=["admission_id"]).copy()

        # Parse datetimes (ISO8601 handles microsecond precision)
        df["admit_time"] = pd.to_datetime(df["admit_time"], format="ISO8601", errors="coerce")
        df["discharge_time"] = pd.to_datetime(df["discharge_time"], format="ISO8601", errors="coerce")

        # Drop rows with null admit times
        null_admit = df["admit_time"].isna()
        if null_admit.any():
            issues.append(f"Dropped {null_admit.sum()} rows with null admit_time")
            df = df.dropna(subset=["admit_time"])

        # Recompute LOS from timestamps
        valid_discharge = df["discharge_time"].notna()
        df.loc[valid_discharge, "los_days"] = (
            (df.loc[valid_discharge, "discharge_time"] - df.loc[valid_discharge, "admit_time"])
            .dt.total_seconds() / 86400
        ).round(2)

        # Clamp LOS
        lo, hi = EXPECTED_RANGES["los_days"]
        df["los_days"] = df["los_days"].clip(lo, hi)

        # Ensure binary columns
        for col in ("mortality", "readmission_30d", "icu_stay"):
            df[col] = df[col].astype(int).clip(0, 1)

        # Add year/month for temporal analysis
        df["admit_year"] = df["admit_time"].dt.year
        df["admit_month"] = df["admit_time"].dt.month
        df["admit_dow"] = df["admit_time"].dt.dayofweek  # 0=Mon

        issues.append(f"Kept {len(df)}/{n_before} admissions")
        self.validation_report["admissions"] = issues
        return df

    def _clean_labs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean labs table — remove out-of-range values."""
        issues = []
        n_before = len(df)

        df["chart_time"] = pd.to_datetime(df["chart_time"], format="ISO8601", errors="coerce")
        df = df.dropna(subset=["chart_time", "value"]).copy()

        # Clip each lab to valid physiological range
        clipped_total = 0
        for test_name, (lo, hi) in LAB_VALID_RANGES.items():
            mask = df["test_name"] == test_name
            oob = mask & ((df["value"] < lo) | (df["value"] > hi))
            clipped_total += oob.sum()
            df.loc[mask, "value"] = df.loc[mask, "value"].clip(lo, hi)

        if clipped_total > 0:
            issues.append(f"Clipped {clipped_total} lab values to valid ranges")

        # Recompute abnormal flags
        df.loc[:, "abnormal_flag"] = df.apply(self._compute_lab_flag, axis=1)

        issues.append(f"Kept {len(df)}/{n_before} lab records")
        self.validation_report["labs"] = issues
        return df

    def _clean_vitals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean vitals table."""
        issues = []
        n_before = len(df)

        df["chart_time"] = pd.to_datetime(df["chart_time"], format="ISO8601", errors="coerce")
        df = df.dropna(subset=["chart_time", "value"]).copy()

        clipped_total = 0
        for vital_name, (lo, hi) in VITAL_VALID_RANGES.items():
            mask = df["vital_name"] == vital_name
            oob = mask & ((df["value"] < lo) | (df["value"] > hi))
            clipped_total += oob.sum()
            df.loc[mask, "value"] = df.loc[mask, "value"].clip(lo, hi)

        if clipped_total > 0:
            issues.append(f"Clipped {clipped_total} vital values to valid ranges")

        issues.append(f"Kept {len(df)}/{n_before} vital records")
        self.validation_report["vitals"] = issues
        return df

    def _clean_medications(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean medications table."""
        issues = []
        df["start_time"] = pd.to_datetime(df["start_time"], format="ISO8601", errors="coerce")
        df["end_time"] = pd.to_datetime(df["end_time"], format="ISO8601", errors="coerce")

        # Duration in hours
        valid = df["start_time"].notna() & df["end_time"].notna()
        df.loc[valid, "duration_hours"] = (
            (df.loc[valid, "end_time"] - df.loc[valid, "start_time"])
            .dt.total_seconds() / 3600
        ).round(2)

        # Drop negative durations
        neg = df["duration_hours"] < 0
        if neg.any():
            issues.append(f"Dropped {neg.sum()} meds with negative duration")
            df = df[~neg]

        issues.append(f"Kept {len(df)} medication records")
        self.validation_report["medications"] = issues
        return df

    def _clean_diagnoses(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean diagnoses table."""
        issues = []
        df["icd10_code"] = df["icd10_code"].str.strip().str.upper()

        # Validate ICD-10 format (letter + digits, optional dot)
        valid_pattern = df["icd10_code"].str.match(r"^[A-Z]\d", na=False)
        invalid = ~valid_pattern
        if invalid.any():
            issues.append(f"Dropped {invalid.sum()} invalid ICD-10 codes")
            df = df[valid_pattern]

        issues.append(f"Kept {len(df)} diagnosis records")
        self.validation_report["diagnoses"] = issues
        return df

    def _clean_notes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean clinical notes table."""
        issues = []
        df["chart_time"] = pd.to_datetime(df["chart_time"], format="ISO8601", errors="coerce")

        # Drop empty notes
        empty = df["note_text"].isna() | (df["note_text"].str.strip() == "")
        if empty.any():
            issues.append(f"Dropped {empty.sum()} empty notes")
            df = df[~empty]

        # Add note length feature
        df["note_length"] = df["note_text"].str.len()
        df["note_word_count"] = df["note_text"].str.split().str.len()

        issues.append(f"Kept {len(df)} clinical notes")
        self.validation_report["clinical_notes"] = issues
        return df

    # ── Referential Integrity ───────────────────────────────────

    def _validate_referential_integrity(self, patients, admissions, labs,
                                         vitals, meds, diagnoses, notes):
        """Check foreign key relationships."""
        issues = []
        patient_ids = set(patients["patient_id"])
        admission_ids = set(admissions["admission_id"])

        # Admissions → patients
        orphan_adm = ~admissions["patient_id"].isin(patient_ids)
        if orphan_adm.any():
            issues.append(f"WARNING: {orphan_adm.sum()} admissions reference missing patients")

        # All child tables → admissions
        for name, df in [("labs", labs), ("vitals", vitals), ("medications", meds),
                          ("diagnoses", diagnoses), ("clinical_notes", notes)]:
            orphan = ~df["admission_id"].isin(admission_ids)
            if orphan.any():
                issues.append(f"WARNING: {orphan.sum()} {name} reference missing admissions")

        if not issues:
            issues.append("All referential integrity checks passed")

        self.validation_report["referential_integrity"] = issues

    # ── Cohort Builder ──────────────────────────────────────────

    def _build_cohort(self, patients, admissions, labs, vitals,
                      meds, diagnoses) -> pd.DataFrame:
        """Build admission-level cohort table with aggregated features."""
        logger.info("Building cohort table...")

        cohort = admissions.merge(patients, on="patient_id", how="left",
                                  suffixes=("", "_pt"))

        # --- Lab aggregates per admission ---
        if not labs.empty:
            lab_agg = (
                labs.groupby(["admission_id", "test_name"])["value"]
                .agg(["mean", "min", "max", "std", "count"])
                .reset_index()
            )
            # Pivot: one column per lab stat
            lab_pivot = lab_agg.pivot_table(
                index="admission_id",
                columns="test_name",
                values=["mean", "min", "max"],
                aggfunc="first",
            )
            lab_pivot.columns = [f"lab_{stat}_{test}" for stat, test in lab_pivot.columns]
            lab_pivot = lab_pivot.reset_index()
            cohort = cohort.merge(lab_pivot, on="admission_id", how="left")

            # Abnormal lab count
            abnormal_counts = (
                labs[labs["abnormal_flag"].notna()]
                .groupby("admission_id")
                .size()
                .reset_index(name="n_abnormal_labs")
            )
            cohort = cohort.merge(abnormal_counts, on="admission_id", how="left")
            cohort["n_abnormal_labs"] = cohort["n_abnormal_labs"].fillna(0).astype(int)

        # --- Vital aggregates per admission ---
        if not vitals.empty:
            vital_agg = (
                vitals.groupby(["admission_id", "vital_name"])["value"]
                .agg(["mean", "min", "max"])
                .reset_index()
            )
            vital_pivot = vital_agg.pivot_table(
                index="admission_id",
                columns="vital_name",
                values=["mean", "min", "max"],
                aggfunc="first",
            )
            vital_pivot.columns = [f"vital_{stat}_{vt}" for stat, vt in vital_pivot.columns]
            vital_pivot = vital_pivot.reset_index()
            cohort = cohort.merge(vital_pivot, on="admission_id", how="left")

        # --- Medication counts per admission ---
        if not meds.empty:
            med_counts = (
                meds.groupby("admission_id")
                .agg(
                    n_medications=("drug_name", "nunique"),
                    n_vasopressors=("drug_class", lambda x: (x == "vasopressor").sum()),
                    n_antibiotics=("drug_class", lambda x: (x == "antibiotic").sum()),
                )
                .reset_index()
            )
            cohort = cohort.merge(med_counts, on="admission_id", how="left")

        # --- Diagnosis counts per admission ---
        if not diagnoses.empty:
            dx_counts = (
                diagnoses.groupby("admission_id")
                .agg(n_diagnoses=("icd10_code", "nunique"))
                .reset_index()
            )
            cohort = cohort.merge(dx_counts, on="admission_id", how="left")

        # Fill NaN in count columns
        count_cols = [c for c in cohort.columns if c.startswith("n_")]
        cohort[count_cols] = cohort[count_cols].fillna(0).astype(int)

        logger.info("Cohort table: %d rows, %d columns", len(cohort), len(cohort.columns))
        return cohort

    # ── Helpers ─────────────────────────────────────────────────

    @staticmethod
    def _compute_lab_flag(row) -> Optional[str]:
        """Recompute abnormal flag based on valid ranges."""
        test = row.get("test_name")
        val = row.get("value")
        if test not in LAB_VALID_RANGES or pd.isna(val):
            return None
        from praxis.data.generator import LAB_TESTS
        spec = LAB_TESTS.get(test)
        if not spec:
            return None
        lo, hi = spec["normal"]
        if val < lo:
            return "L"
        elif val > hi:
            flag = "H"
            if spec.get("critical_high") and val > spec["critical_high"]:
                flag = "HH"
            return flag
        return None

    def _export(self, df: pd.DataFrame, name: str):
        """Export DataFrame to Parquet."""
        path = self.output_dir / f"{name}.parquet"
        df.to_parquet(path, index=False, engine="pyarrow")
        logger.info("  Exported %-20s %d rows → %s", name, len(df), path.name)

    def _print_validation_report(self):
        """Log the full validation report."""
        logger.info("=" * 50)
        logger.info("VALIDATION REPORT")
        logger.info("=" * 50)
        for table, issues in self.validation_report.items():
            logger.info("[%s]", table)
            for issue in issues:
                logger.info("  • %s", issue)
        logger.info("=" * 50)


# ── CLI Entry Point ─────────────────────────────────────────────────

def main(
    db_path: str = "data/raw/praxis_clinical.db",
    output_dir: str = "data/processed",
):
    """Run the full preprocessing pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    preprocessor = ClinicalDataPreprocessor(db_path=db_path, output_dir=output_dir)
    preprocessor.run()


if __name__ == "__main__":
    main()
