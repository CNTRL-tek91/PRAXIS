"""
PRAXIS — SQL Analysis Queries
==============================
Analytical queries against the clinical SQLite database. Demonstrates
SQL proficiency for cohort extraction, trend analysis, and feature
computation — key skills for Data Science and ML Engineering roles.
"""

import logging
import sqlite3
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class ClinicalSQLAnalyzer:
    """Run analytical SQL queries against the PRAXIS clinical database."""

    def __init__(self, db_path: str = "data/raw/praxis_clinical.db"):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {self.db_path}")

    def _query(self, sql: str) -> pd.DataFrame:
        """Execute a query and return a DataFrame."""
        conn = sqlite3.connect(str(self.db_path))
        try:
            return pd.read_sql_query(sql, conn)
        finally:
            conn.close()

    # ── 1. Cohort Extraction ────────────────────────────────────

    def cohort_summary(self) -> pd.DataFrame:
        """Demographics and outcome summary per patient."""
        return self._query("""
            SELECT
                p.patient_id,
                p.age,
                p.sex,
                p.ethnicity,
                p.insurance,
                p.weight_kg,
                p.height_cm,
                COUNT(DISTINCT a.admission_id)  AS n_admissions,
                SUM(a.mortality)                AS n_deaths,
                SUM(a.readmission_30d)          AS n_readmissions,
                ROUND(AVG(a.los_days), 2)       AS avg_los,
                MIN(a.admit_time)               AS first_admit,
                MAX(a.admit_time)               AS last_admit
            FROM patients p
            JOIN admissions a ON p.patient_id = a.patient_id
            GROUP BY p.patient_id
            ORDER BY n_admissions DESC
        """)

    def mortality_by_demographics(self) -> pd.DataFrame:
        """Mortality rate stratified by age group, sex, and ethnicity."""
        return self._query("""
            SELECT
                CASE
                    WHEN p.age < 40 THEN '18-39'
                    WHEN p.age < 60 THEN '40-59'
                    WHEN p.age < 75 THEN '60-74'
                    ELSE '75+'
                END AS age_group,
                p.sex,
                p.ethnicity,
                COUNT(*)                                    AS n_admissions,
                SUM(a.mortality)                            AS n_deaths,
                ROUND(100.0 * SUM(a.mortality) / COUNT(*), 1) AS mortality_pct
            FROM patients p
            JOIN admissions a ON p.patient_id = a.patient_id
            GROUP BY age_group, p.sex, p.ethnicity
            ORDER BY mortality_pct DESC
        """)

    # ── 2. Lab Value Analysis ───────────────────────────────────

    def lab_statistics(self) -> pd.DataFrame:
        """Aggregate statistics for each lab test."""
        return self._query("""
            SELECT
                test_name,
                unit,
                COUNT(*)                    AS n_measurements,
                ROUND(AVG(value), 2)        AS mean_val,
                ROUND(MIN(value), 2)        AS min_val,
                ROUND(MAX(value), 2)        AS max_val,
                ROUND(AVG(CASE WHEN abnormal_flag IS NOT NULL THEN 1.0 ELSE 0.0 END) * 100, 1)
                    AS pct_abnormal
            FROM labs
            GROUP BY test_name
            ORDER BY pct_abnormal DESC
        """)

    def lab_trends_by_day(self, test_name: str = "creatinine") -> pd.DataFrame:
        """Daily average lab values relative to admission day (day 0, 1, 2...)."""
        return self._query(f"""
            SELECT
                CAST(julianday(l.chart_time) - julianday(a.admit_time) AS INTEGER) AS icu_day,
                ROUND(AVG(l.value), 2)  AS mean_value,
                ROUND(MIN(l.value), 2)  AS min_value,
                ROUND(MAX(l.value), 2)  AS max_value,
                COUNT(*)                AS n_samples
            FROM labs l
            JOIN admissions a ON l.admission_id = a.admission_id
            WHERE l.test_name = '{test_name}'
              AND CAST(julianday(l.chart_time) - julianday(a.admit_time) AS INTEGER) BETWEEN 0 AND 14
            GROUP BY icu_day
            ORDER BY icu_day
        """)

    def abnormal_labs_per_admission(self) -> pd.DataFrame:
        """Count of abnormal lab results per admission, joined with outcomes."""
        return self._query("""
            SELECT
                a.admission_id,
                a.mortality,
                a.readmission_30d,
                a.los_days,
                COUNT(CASE WHEN l.abnormal_flag IS NOT NULL THEN 1 END) AS n_abnormal,
                COUNT(CASE WHEN l.abnormal_flag = 'HH' THEN 1 END)     AS n_critical,
                COUNT(*)                                                 AS n_total_labs
            FROM admissions a
            LEFT JOIN labs l ON a.admission_id = l.admission_id
            GROUP BY a.admission_id
            ORDER BY n_critical DESC
        """)

    # ── 3. Vital Sign Analysis ──────────────────────────────────

    def vital_statistics(self) -> pd.DataFrame:
        """Aggregate vital sign statistics."""
        return self._query("""
            SELECT
                vital_name,
                unit,
                COUNT(*)                    AS n_measurements,
                ROUND(AVG(value), 2)        AS mean_val,
                ROUND(MIN(value), 2)        AS min_val,
                ROUND(MAX(value), 2)        AS max_val
            FROM vitals
            GROUP BY vital_name
            ORDER BY vital_name
        """)

    def hypotension_episodes(self) -> pd.DataFrame:
        """Identify admissions with sustained hypotension (SBP < 90)."""
        return self._query("""
            SELECT
                v.admission_id,
                a.mortality,
                COUNT(*)                    AS n_low_sbp_readings,
                ROUND(MIN(v.value), 1)      AS min_sbp,
                ROUND(AVG(v.value), 1)      AS avg_sbp
            FROM vitals v
            JOIN admissions a ON v.admission_id = a.admission_id
            WHERE v.vital_name = 'sbp' AND v.value < 90
            GROUP BY v.admission_id
            HAVING n_low_sbp_readings >= 2
            ORDER BY n_low_sbp_readings DESC
        """)

    # ── 4. Medication Analysis ──────────────────────────────────

    def medication_frequency(self) -> pd.DataFrame:
        """Most frequently prescribed medications and their drug classes."""
        return self._query("""
            SELECT
                drug_name,
                drug_class,
                COUNT(DISTINCT admission_id) AS n_admissions,
                COUNT(*)                     AS n_prescriptions,
                ROUND(AVG(
                    (julianday(end_time) - julianday(start_time)) * 24
                ), 1)                        AS avg_duration_hours
            FROM medications
            GROUP BY drug_name, drug_class
            ORDER BY n_admissions DESC
        """)

    def vasopressor_and_mortality(self) -> pd.DataFrame:
        """Vasopressor use and its association with mortality — key for causal analysis."""
        return self._query("""
            SELECT
                CASE WHEN m.drug_class = 'vasopressor' THEN 1 ELSE 0 END AS received_vasopressor,
                COUNT(DISTINCT a.admission_id)                            AS n_admissions,
                SUM(a.mortality)                                          AS n_deaths,
                ROUND(100.0 * SUM(a.mortality) / COUNT(DISTINCT a.admission_id), 1) AS mortality_pct,
                ROUND(AVG(a.los_days), 1)                                 AS avg_los
            FROM admissions a
            LEFT JOIN medications m ON a.admission_id = m.admission_id
                AND m.drug_class = 'vasopressor'
            GROUP BY received_vasopressor
            ORDER BY received_vasopressor
        """)

    # ── 5. Diagnosis Analysis ───────────────────────────────────

    def top_diagnoses(self, top_n: int = 15) -> pd.DataFrame:
        """Most common diagnoses by admission count."""
        return self._query(f"""
            SELECT
                icd10_code,
                description,
                COUNT(DISTINCT admission_id) AS n_admissions,
                SUM(is_primary)              AS n_primary,
                ROUND(100.0 * SUM(is_primary) / COUNT(*), 1) AS pct_primary
            FROM diagnoses
            GROUP BY icd10_code, description
            ORDER BY n_admissions DESC
            LIMIT {top_n}
        """)

    def comorbidity_pairs(self) -> pd.DataFrame:
        """Most common diagnosis co-occurrences within the same admission."""
        return self._query("""
            SELECT
                d1.icd10_code AS code_1,
                d2.icd10_code AS code_2,
                d1.description AS desc_1,
                d2.description AS desc_2,
                COUNT(DISTINCT d1.admission_id) AS n_co_occurrences
            FROM diagnoses d1
            JOIN diagnoses d2
              ON d1.admission_id = d2.admission_id
             AND d1.icd10_code < d2.icd10_code
            GROUP BY d1.icd10_code, d2.icd10_code
            HAVING n_co_occurrences >= 5
            ORDER BY n_co_occurrences DESC
            LIMIT 20
        """)

    # ── 6. Readmission Analysis ─────────────────────────────────

    def readmission_risk_factors(self) -> pd.DataFrame:
        """Compare patients with vs. without 30-day readmission."""
        return self._query("""
            SELECT
                a.readmission_30d,
                COUNT(*)                    AS n_admissions,
                ROUND(AVG(p.age), 1)        AS avg_age,
                ROUND(AVG(a.los_days), 1)   AS avg_los,
                ROUND(AVG(dx_ct.n_dx), 1)   AS avg_n_diagnoses,
                ROUND(AVG(med_ct.n_meds), 1) AS avg_n_medications
            FROM admissions a
            JOIN patients p ON a.patient_id = p.patient_id
            LEFT JOIN (
                SELECT admission_id, COUNT(DISTINCT icd10_code) AS n_dx
                FROM diagnoses GROUP BY admission_id
            ) dx_ct ON a.admission_id = dx_ct.admission_id
            LEFT JOIN (
                SELECT admission_id, COUNT(DISTINCT drug_name) AS n_meds
                FROM medications GROUP BY admission_id
            ) med_ct ON a.admission_id = med_ct.admission_id
            WHERE a.mortality = 0
            GROUP BY a.readmission_30d
        """)

    # ── 7. Time-Series Feature Queries ──────────────────────────

    def admission_lab_features(self) -> pd.DataFrame:
        """Compute per-admission lab features: first, last, min, max, mean, delta."""
        return self._query("""
            WITH ordered_labs AS (
                SELECT
                    l.*,
                    ROW_NUMBER() OVER (
                        PARTITION BY l.admission_id, l.test_name
                        ORDER BY l.chart_time ASC
                    ) AS rn_asc,
                    ROW_NUMBER() OVER (
                        PARTITION BY l.admission_id, l.test_name
                        ORDER BY l.chart_time DESC
                    ) AS rn_desc
                FROM labs l
            )
            SELECT
                admission_id,
                test_name,
                ROUND(AVG(value), 2)  AS mean_val,
                ROUND(MIN(value), 2)  AS min_val,
                ROUND(MAX(value), 2)  AS max_val,
                ROUND(MAX(CASE WHEN rn_asc = 1 THEN value END), 2)  AS first_val,
                ROUND(MAX(CASE WHEN rn_desc = 1 THEN value END), 2) AS last_val,
                ROUND(
                    MAX(CASE WHEN rn_desc = 1 THEN value END) -
                    MAX(CASE WHEN rn_asc = 1 THEN value END), 2
                ) AS delta,
                COUNT(*) AS n_measurements
            FROM ordered_labs
            GROUP BY admission_id, test_name
        """)

    # ── Run All ─────────────────────────────────────────────────

    def run_all(self, output_dir: str = "data/sql_results") -> dict[str, pd.DataFrame]:
        """Execute all queries and save results as CSVs."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        queries = {
            "cohort_summary": self.cohort_summary,
            "mortality_by_demographics": self.mortality_by_demographics,
            "lab_statistics": self.lab_statistics,
            "lab_trends_creatinine": lambda: self.lab_trends_by_day("creatinine"),
            "lab_trends_lactate": lambda: self.lab_trends_by_day("lactate"),
            "abnormal_labs": self.abnormal_labs_per_admission,
            "vital_statistics": self.vital_statistics,
            "hypotension_episodes": self.hypotension_episodes,
            "medication_frequency": self.medication_frequency,
            "vasopressor_mortality": self.vasopressor_and_mortality,
            "top_diagnoses": self.top_diagnoses,
            "comorbidity_pairs": self.comorbidity_pairs,
            "readmission_risk_factors": self.readmission_risk_factors,
            "admission_lab_features": self.admission_lab_features,
        }

        results = {}
        for name, fn in queries.items():
            df = fn()
            df.to_csv(out / f"{name}.csv", index=False)
            logger.info("  %-30s %d rows", name, len(df))
            results[name] = df

        logger.info("SQL results saved → %s", out)
        return results


# ── CLI ─────────────────────────────────────────────────────────────

def main(db_path: str = "data/raw/praxis_clinical.db"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    analyzer = ClinicalSQLAnalyzer(db_path=db_path)
    analyzer.run_all()


if __name__ == "__main__":
    main()
