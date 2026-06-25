"""
PRAXIS — Feature Engineering
==============================
Transforms preprocessed Parquet data into ML-ready feature matrices.
Extracts time-series statistics, demographic encodings, medication
profiles, and diagnosis embeddings at the admission level.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)


class ClinicalFeatureEngineer:
    """Build ML-ready feature matrices from preprocessed clinical data."""

    def __init__(
        self,
        processed_dir: str = "data/processed",
        output_dir: str = "data/features",
    ):
        self.processed_dir = Path(processed_dir)
        self.output_dir = Path(output_dir)
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.scaler: StandardScaler | None = None

    # ── Public API ──────────────────────────────────────────────

    def run(self) -> Path:
        """Execute full feature engineering pipeline."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load preprocessed data
        admissions = pd.read_parquet(self.processed_dir / "admissions.parquet")
        patients = pd.read_parquet(self.processed_dir / "patients.parquet")
        labs = pd.read_parquet(self.processed_dir / "labs.parquet")
        vitals = pd.read_parquet(self.processed_dir / "vitals.parquet")
        meds = pd.read_parquet(self.processed_dir / "medications.parquet")
        diagnoses = pd.read_parquet(self.processed_dir / "diagnoses.parquet")
        notes = pd.read_parquet(self.processed_dir / "clinical_notes.parquet")

        logger.info("Loaded %d admissions, %d patients", len(admissions), len(patients))

        # Start with admission-patient join
        df = admissions.merge(patients, on="patient_id", how="left",
                              suffixes=("", "_pt"))

        # Build feature groups
        demo_feats = self._demographic_features(df)
        lab_feats = self._lab_features(labs, admissions)
        vital_feats = self._vital_features(vitals, admissions)
        med_feats = self._medication_features(meds)
        dx_feats = self._diagnosis_features(diagnoses)
        note_feats = self._note_features(notes)

        # Merge all on admission_id
        feature_df = demo_feats
        for feat_df in [lab_feats, vital_feats, med_feats, dx_feats, note_feats]:
            if feat_df is not None and not feat_df.empty:
                feature_df = feature_df.merge(feat_df, on="admission_id", how="left")

        # Fill remaining NaN with 0 for numeric, 'unknown' for categorical
        num_cols = feature_df.select_dtypes(include=[np.number]).columns
        feature_df[num_cols] = feature_df[num_cols].fillna(0)

        # Add target variables
        targets = admissions[["admission_id", "mortality", "readmission_30d", "los_days"]].copy()
        feature_df = feature_df.merge(targets, on="admission_id", how="left")

        # Separate features and targets, then scale numeric features
        target_cols = ["mortality", "readmission_30d", "los_days"]
        id_cols = ["admission_id", "patient_id"]
        feat_cols = [c for c in feature_df.columns if c not in target_cols + id_cols]

        numeric_feat_cols = [c for c in feat_cols
                             if feature_df[c].dtype in [np.float64, np.float32, np.int64, np.int32]]

        self.scaler = StandardScaler()
        feature_df[numeric_feat_cols] = self.scaler.fit_transform(
            feature_df[numeric_feat_cols]
        )

        # Save
        feature_df.to_parquet(self.output_dir / "features.parquet", index=False)

        # Also save a metadata file with column info
        meta = pd.DataFrame({
            "column": feature_df.columns,
            "dtype": feature_df.dtypes.astype(str).values,
            "n_null": feature_df.isnull().sum().values,
            "group": [self._get_feature_group(c) for c in feature_df.columns],
        })
        meta.to_csv(self.output_dir / "feature_metadata.csv", index=False)

        logger.info("Feature matrix: %d rows × %d cols → %s",
                     len(feature_df), len(feature_df.columns), self.output_dir)
        logger.info("  Numeric features: %d", len(numeric_feat_cols))
        logger.info("  Target columns: %s", target_cols)

        return self.output_dir

    # ── Demographic Features ────────────────────────────────────

    def _demographic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract and encode demographic features."""
        logger.info("Building demographic features...")

        out = df[["admission_id", "patient_id"]].copy()

        # Continuous
        out["age"] = df["age"].astype(float)
        out["weight_kg"] = df["weight_kg"].astype(float)
        out["height_cm"] = df["height_cm"].astype(float)
        out["bmi"] = df.get("bmi", df["weight_kg"] / ((df["height_cm"] / 100) ** 2))

        # Age bins (nonlinear risk)
        out["age_lt_40"] = (df["age"] < 40).astype(int)
        out["age_40_59"] = ((df["age"] >= 40) & (df["age"] < 60)).astype(int)
        out["age_60_74"] = ((df["age"] >= 60) & (df["age"] < 75)).astype(int)
        out["age_gte_75"] = (df["age"] >= 75).astype(int)

        # One-hot encode categoricals
        for col in ["sex", "ethnicity", "insurance"]:
            dummies = pd.get_dummies(df[col], prefix=f"demo_{col}", dtype=int)
            out = pd.concat([out, dummies], axis=1)

        # Temporal features
        if "admit_year" in df.columns:
            out["admit_year"] = df["admit_year"]
            out["admit_month"] = df["admit_month"]
            out["admit_dow"] = df["admit_dow"]
            out["admit_weekend"] = (df["admit_dow"] >= 5).astype(int)

        logger.info("  %d demographic features", len(out.columns) - 2)
        return out

    # ── Lab Features ────────────────────────────────────────────

    def _lab_features(self, labs: pd.DataFrame, admissions: pd.DataFrame) -> pd.DataFrame:
        """Compute per-admission lab summary statistics."""
        logger.info("Building lab features...")

        if labs.empty:
            return pd.DataFrame(columns=["admission_id"])

        # Compute ICU hour for each measurement
        labs = labs.merge(
            admissions[["admission_id", "admit_time"]], on="admission_id", how="left"
        )
        labs["icu_hour"] = (
            (labs["chart_time"] - labs["admit_time"]).dt.total_seconds() / 3600
        )

        features_list = []
        for adm_id, grp in labs.groupby("admission_id"):
            row = {"admission_id": adm_id}

            for test_name, test_grp in grp.groupby("test_name"):
                vals = test_grp["value"].values
                prefix = f"lab_{test_name}"

                # Basic stats
                row[f"{prefix}_mean"] = np.mean(vals)
                row[f"{prefix}_std"] = np.std(vals) if len(vals) > 1 else 0.0
                row[f"{prefix}_min"] = np.min(vals)
                row[f"{prefix}_max"] = np.max(vals)
                row[f"{prefix}_range"] = np.ptp(vals)
                row[f"{prefix}_count"] = len(vals)

                # First and last value (temporal)
                sorted_grp = test_grp.sort_values("chart_time")
                row[f"{prefix}_first"] = sorted_grp["value"].iloc[0]
                row[f"{prefix}_last"] = sorted_grp["value"].iloc[-1]
                row[f"{prefix}_delta"] = row[f"{prefix}_last"] - row[f"{prefix}_first"]

                # Trend (linear slope over ICU time)
                if len(vals) >= 3:
                    hours = sorted_grp["icu_hour"].values
                    if np.std(hours) > 0:
                        slope, _, _, _, _ = stats.linregress(hours, sorted_grp["value"].values)
                        row[f"{prefix}_slope"] = slope
                    else:
                        row[f"{prefix}_slope"] = 0.0
                else:
                    row[f"{prefix}_slope"] = 0.0

                # Abnormality rate
                n_abnormal = test_grp["abnormal_flag"].notna().sum()
                row[f"{prefix}_pct_abnormal"] = n_abnormal / len(vals) if len(vals) > 0 else 0.0

                # Missingness indicator (will be filled later for missing tests)
                row[f"{prefix}_present"] = 1

            features_list.append(row)

        result = pd.DataFrame(features_list)
        logger.info("  %d lab features per admission", len(result.columns) - 1)
        return result

    # ── Vital Features ──────────────────────────────────────────

    def _vital_features(self, vitals: pd.DataFrame, admissions: pd.DataFrame) -> pd.DataFrame:
        """Compute per-admission vital sign statistics."""
        logger.info("Building vital features...")

        if vitals.empty:
            return pd.DataFrame(columns=["admission_id"])

        vitals = vitals.merge(
            admissions[["admission_id", "admit_time"]], on="admission_id", how="left"
        )
        vitals["icu_hour"] = (
            (vitals["chart_time"] - vitals["admit_time"]).dt.total_seconds() / 3600
        )

        features_list = []
        for adm_id, grp in vitals.groupby("admission_id"):
            row = {"admission_id": adm_id}

            for vital_name, vgrp in grp.groupby("vital_name"):
                vals = vgrp["value"].values
                prefix = f"vital_{vital_name}"

                row[f"{prefix}_mean"] = np.mean(vals)
                row[f"{prefix}_std"] = np.std(vals) if len(vals) > 1 else 0.0
                row[f"{prefix}_min"] = np.min(vals)
                row[f"{prefix}_max"] = np.max(vals)

                sorted_vgrp = vgrp.sort_values("chart_time")
                row[f"{prefix}_first"] = sorted_vgrp["value"].iloc[0]
                row[f"{prefix}_last"] = sorted_vgrp["value"].iloc[-1]
                row[f"{prefix}_delta"] = row[f"{prefix}_last"] - row[f"{prefix}_first"]

                if len(vals) >= 3:
                    hours = sorted_vgrp["icu_hour"].values
                    if np.std(hours) > 0:
                        slope, _, _, _, _ = stats.linregress(hours, sorted_vgrp["value"].values)
                        row[f"{prefix}_slope"] = slope
                    else:
                        row[f"{prefix}_slope"] = 0.0
                else:
                    row[f"{prefix}_slope"] = 0.0

            features_list.append(row)

        result = pd.DataFrame(features_list)
        logger.info("  %d vital features per admission", len(result.columns) - 1)
        return result

    # ── Medication Features ─────────────────────────────────────

    def _medication_features(self, meds: pd.DataFrame) -> pd.DataFrame:
        """Compute per-admission medication features."""
        logger.info("Building medication features...")

        if meds.empty:
            return pd.DataFrame(columns=["admission_id"])

        features_list = []
        for adm_id, grp in meds.groupby("admission_id"):
            row = {"admission_id": adm_id}

            row["med_n_total"] = grp["drug_name"].nunique()

            # Per drug class counts
            class_counts = grp.groupby("drug_class")["drug_name"].nunique()
            for cls in ["vasopressor", "sedative", "opioid", "antibiotic",
                        "anticoagulant", "antidiabetic", "beta_blocker",
                        "diuretic", "antiarrhythmic", "antiplatelet"]:
                row[f"med_n_{cls}"] = class_counts.get(cls, 0)

            # Binary flags for key drug classes
            row["med_has_vasopressor"] = int("vasopressor" in class_counts.index)
            row["med_has_antibiotic"] = int("antibiotic" in class_counts.index)

            # Duration features
            if "duration_hours" in grp.columns:
                durations = grp["duration_hours"].dropna()
                if len(durations) > 0:
                    row["med_total_duration_hrs"] = durations.sum()
                    row["med_max_duration_hrs"] = durations.max()

            features_list.append(row)

        result = pd.DataFrame(features_list)
        logger.info("  %d medication features per admission", len(result.columns) - 1)
        return result

    # ── Diagnosis Features ──────────────────────────────────────

    def _diagnosis_features(self, diagnoses: pd.DataFrame) -> pd.DataFrame:
        """Compute per-admission diagnosis features."""
        logger.info("Building diagnosis features...")

        if diagnoses.empty:
            return pd.DataFrame(columns=["admission_id"])

        # ICD-10 chapter mapping (first letter)
        chapter_map = {
            "A": "infectious", "B": "infectious",
            "C": "neoplasm", "D": "blood",
            "E": "endocrine", "F": "mental",
            "G": "nervous", "H": "eye_ear",
            "I": "circulatory", "J": "respiratory",
            "K": "digestive", "L": "skin",
            "M": "musculoskeletal", "N": "genitourinary",
        }

        features_list = []
        for adm_id, grp in diagnoses.groupby("admission_id"):
            row = {"admission_id": adm_id}
            row["dx_n_total"] = grp["icd10_code"].nunique()
            row["dx_n_primary"] = grp["is_primary"].sum()

            # Chapter-level binary flags
            chapters = grp["icd10_code"].str[0].map(chapter_map).dropna()
            for chapter in chapter_map.values():
                row[f"dx_has_{chapter}"] = int(chapter in chapters.values)

            # Charlson-style comorbidity approximation
            comorbidity_codes = {
                "diabetes": ["E11", "E10"],
                "heart_failure": ["I50"],
                "hypertension": ["I10", "I11"],
                "copd": ["J44"],
                "kidney_disease": ["N17", "N18"],
                "liver_disease": ["K70", "K74"],
                "sepsis": ["A41"],
                "mi": ["I21"],
                "stroke": ["I63"],
            }
            comorbidity_score = 0
            for cond, prefixes in comorbidity_codes.items():
                has_cond = grp["icd10_code"].apply(
                    lambda x: any(x.startswith(p) for p in prefixes)
                ).any()
                row[f"dx_has_{cond}"] = int(has_cond)
                comorbidity_score += int(has_cond)

            row["dx_comorbidity_score"] = comorbidity_score
            features_list.append(row)

        result = pd.DataFrame(features_list)
        logger.info("  %d diagnosis features per admission", len(result.columns) - 1)
        return result

    # ── Note Features ───────────────────────────────────────────

    def _note_features(self, notes: pd.DataFrame) -> pd.DataFrame:
        """Compute per-admission clinical note metadata features.
        Text embeddings (BioClinicalBERT) are computed in Phase 2."""
        logger.info("Building note metadata features...")

        if notes.empty:
            return pd.DataFrame(columns=["admission_id"])

        features_list = []
        for adm_id, grp in notes.groupby("admission_id"):
            row = {"admission_id": adm_id}

            row["note_n_total"] = len(grp)
            row["note_n_admission"] = (grp["note_type"] == "admission").sum()
            row["note_n_progress"] = (grp["note_type"] == "progress").sum()
            row["note_n_discharge"] = (grp["note_type"] == "discharge").sum()

            if "note_length" in grp.columns:
                row["note_avg_length"] = grp["note_length"].mean()
                row["note_max_length"] = grp["note_length"].max()
                row["note_total_chars"] = grp["note_length"].sum()

            if "note_word_count" in grp.columns:
                row["note_avg_words"] = grp["note_word_count"].mean()
                row["note_total_words"] = grp["note_word_count"].sum()

            row["note_has_discharge"] = int((grp["note_type"] == "discharge").any())

            features_list.append(row)

        result = pd.DataFrame(features_list)
        logger.info("  %d note features per admission", len(result.columns) - 1)
        return result

    # ── Helpers ─────────────────────────────────────────────────

    @staticmethod
    def _get_feature_group(col_name: str) -> str:
        """Categorize a column into its feature group."""
        if col_name in ("admission_id", "patient_id"):
            return "id"
        if col_name in ("mortality", "readmission_30d", "los_days"):
            return "target"
        if col_name.startswith("lab_"):
            return "lab"
        if col_name.startswith("vital_"):
            return "vital"
        if col_name.startswith("med_"):
            return "medication"
        if col_name.startswith("dx_"):
            return "diagnosis"
        if col_name.startswith("note_"):
            return "note"
        if col_name.startswith("demo_") or col_name.startswith("age") or col_name in ("weight_kg", "height_cm", "bmi"):
            return "demographic"
        if col_name.startswith("admit_"):
            return "temporal"
        return "other"


# ── CLI ─────────────────────────────────────────────────────────────

def main(
    processed_dir: str = "data/processed",
    output_dir: str = "data/features",
):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    eng = ClinicalFeatureEngineer(processed_dir=processed_dir, output_dir=output_dir)
    eng.run()


if __name__ == "__main__":
    main()
