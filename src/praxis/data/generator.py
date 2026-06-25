"""
PRAXIS — Synthetic Clinical Data Generator
==========================================
Generates realistic ICU patient records stored in SQLite.
Tables: patients, admissions, diagnoses, labs, vitals, medications, clinical_notes.
"""

import random
import sqlite3
import hashlib
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Clinical Constants ──────────────────────────────────────────────

ICD10_CODES = {
    "E11.9": "Type 2 diabetes mellitus without complications",
    "I10": "Essential hypertension",
    "I50.9": "Heart failure, unspecified",
    "J44.1": "COPD with acute exacerbation",
    "N17.9": "Acute kidney failure, unspecified",
    "J96.01": "Acute respiratory failure with hypoxia",
    "I21.9": "Acute myocardial infarction, unspecified",
    "A41.9": "Sepsis, unspecified organism",
    "K70.30": "Alcoholic cirrhosis of liver",
    "G93.1": "Anoxic brain damage",
    "J18.9": "Pneumonia, unspecified organism",
    "I63.9": "Cerebral infarction, unspecified",
    "E87.1": "Hypo-osmolality and hyponatremia",
    "D64.9": "Anemia, unspecified",
    "F10.239": "Alcohol dependence with withdrawal",
}

LAB_TESTS = {
    "creatinine":    {"unit": "mg/dL",   "normal": (0.6, 1.2),  "critical_high": 4.0},
    "bun":           {"unit": "mg/dL",   "normal": (7, 20),     "critical_high": 60},
    "sodium":        {"unit": "mEq/L",   "normal": (136, 145),  "critical_high": 155},
    "potassium":     {"unit": "mEq/L",   "normal": (3.5, 5.0),  "critical_high": 6.5},
    "glucose":       {"unit": "mg/dL",   "normal": (70, 100),   "critical_high": 400},
    "hemoglobin":    {"unit": "g/dL",    "normal": (12.0, 17.5),"critical_high": None},
    "wbc":           {"unit": "K/uL",    "normal": (4.5, 11.0), "critical_high": 30.0},
    "platelets":     {"unit": "K/uL",    "normal": (150, 400),  "critical_high": None},
    "lactate":       {"unit": "mmol/L",  "normal": (0.5, 2.0),  "critical_high": 4.0},
    "troponin":      {"unit": "ng/mL",   "normal": (0.0, 0.04), "critical_high": 0.5},
    "albumin":       {"unit": "g/dL",    "normal": (3.5, 5.5),  "critical_high": None},
    "bilirubin":     {"unit": "mg/dL",   "normal": (0.1, 1.2),  "critical_high": 5.0},
    "inr":           {"unit": "",        "normal": (0.8, 1.2),  "critical_high": 3.0},
    "pco2":          {"unit": "mmHg",    "normal": (35, 45),    "critical_high": 60},
    "ph":            {"unit": "",        "normal": (7.35, 7.45),"critical_high": None},
}

VITAL_SIGNS = {
    "heart_rate":       {"unit": "bpm",    "normal": (60, 100)},
    "sbp":              {"unit": "mmHg",   "normal": (100, 140)},
    "dbp":              {"unit": "mmHg",   "normal": (60, 90)},
    "respiratory_rate": {"unit": "/min",   "normal": (12, 20)},
    "spo2":             {"unit": "%",      "normal": (95, 100)},
    "temperature":      {"unit": "°C",     "normal": (36.1, 37.2)},
}

MEDICATIONS = [
    ("Norepinephrine", "vasopressor"),
    ("Vasopressin", "vasopressor"),
    ("Propofol", "sedative"),
    ("Midazolam", "sedative"),
    ("Fentanyl", "opioid"),
    ("Morphine", "opioid"),
    ("Vancomycin", "antibiotic"),
    ("Piperacillin-Tazobactam", "antibiotic"),
    ("Meropenem", "antibiotic"),
    ("Heparin", "anticoagulant"),
    ("Insulin", "antidiabetic"),
    ("Metoprolol", "beta_blocker"),
    ("Furosemide", "diuretic"),
    ("Amiodarone", "antiarrhythmic"),
    ("Aspirin", "antiplatelet"),
]

NOTE_TEMPLATES = {
    "admission": [
        "Pt is a {age}yo {sex} presenting with {chief_complaint}. "
        "PMH significant for {pmh}. {exam_findings} "
        "Assessment: {assessment}. Plan: {plan}",
    ],
    "progress": [
        "Day {day} in ICU. {status}. Vitals: HR {hr}, BP {sbp}/{dbp}, "
        "SpO2 {spo2}%. Labs notable for {lab_finding}. "
        "Continue current management. {plan_update}",
    ],
    "discharge": [
        "Pt discharged after {los} day stay. Discharge diagnosis: {dx}. "
        "Condition at discharge: {condition}. Follow-up: {followup}.",
    ],
}

CHIEF_COMPLAINTS = [
    "shortness of breath", "chest pain", "altered mental status",
    "fever and hypotension", "acute abdominal pain", "syncope",
    "GI bleeding", "seizure activity", "respiratory distress",
]

ETHNICITIES = ["White", "Black", "Hispanic", "Asian", "Other"]
INSURANCE = ["Medicare", "Medicaid", "Private", "Self-Pay"]


# ── Schema ──────────────────────────────────────────────────────────

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS patients (
    patient_id      TEXT PRIMARY KEY,
    age             INTEGER NOT NULL,
    sex             TEXT NOT NULL,
    ethnicity       TEXT NOT NULL,
    insurance       TEXT NOT NULL,
    weight_kg       REAL,
    height_cm       REAL,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS admissions (
    admission_id    TEXT PRIMARY KEY,
    patient_id      TEXT NOT NULL REFERENCES patients(patient_id),
    admit_time      TEXT NOT NULL,
    discharge_time  TEXT,
    los_days        REAL,
    icu_stay        INTEGER DEFAULT 1,
    mortality       INTEGER DEFAULT 0,
    readmission_30d INTEGER DEFAULT 0,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS diagnoses (
    diagnosis_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    admission_id    TEXT NOT NULL REFERENCES admissions(admission_id),
    icd10_code      TEXT NOT NULL,
    description     TEXT NOT NULL,
    is_primary      INTEGER DEFAULT 0,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS labs (
    lab_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    admission_id    TEXT NOT NULL REFERENCES admissions(admission_id),
    test_name       TEXT NOT NULL,
    value           REAL NOT NULL,
    unit            TEXT NOT NULL,
    abnormal_flag   TEXT,
    chart_time      TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vitals (
    vital_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    admission_id    TEXT NOT NULL REFERENCES admissions(admission_id),
    vital_name      TEXT NOT NULL,
    value           REAL NOT NULL,
    unit            TEXT NOT NULL,
    chart_time      TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS medications (
    medication_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    admission_id    TEXT NOT NULL REFERENCES admissions(admission_id),
    drug_name       TEXT NOT NULL,
    drug_class      TEXT NOT NULL,
    start_time      TEXT NOT NULL,
    end_time        TEXT,
    dose            TEXT,
    route           TEXT DEFAULT 'IV',
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clinical_notes (
    note_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    admission_id    TEXT NOT NULL REFERENCES admissions(admission_id),
    note_type       TEXT NOT NULL,
    note_text       TEXT NOT NULL,
    chart_time      TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_admissions_patient ON admissions(patient_id);
CREATE INDEX IF NOT EXISTS idx_labs_admission ON labs(admission_id);
CREATE INDEX IF NOT EXISTS idx_vitals_admission ON vitals(admission_id);
CREATE INDEX IF NOT EXISTS idx_meds_admission ON medications(admission_id);
CREATE INDEX IF NOT EXISTS idx_notes_admission ON clinical_notes(admission_id);
CREATE INDEX IF NOT EXISTS idx_diagnoses_admission ON diagnoses(admission_id);
"""


# ── Generator Class ─────────────────────────────────────────────────

class ClinicalDataGenerator:
    """Generates realistic synthetic ICU patient data and stores it in SQLite."""

    def __init__(
        self,
        db_path: str = "data/raw/praxis_clinical.db",
        seed: int = 42,
    ):
        self.db_path = Path(db_path)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        random.seed(seed)
        self._now = datetime.now().isoformat()

    # ── Public API ──────────────────────────────────────────────

    def generate(
        self,
        n_patients: int = 10_000,
        admissions_per_patient: tuple[int, int] = (1, 5),
        labs_per_day: int = 6,
        vitals_per_day: int = 12,
    ) -> Path:
        """Generate full clinical dataset and return the database path."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Generating %d patients → %s", n_patients, self.db_path)

        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.executescript(SCHEMA_SQL)
            self._generate_all(
                conn, n_patients, admissions_per_patient,
                labs_per_day, vitals_per_day,
            )
            conn.commit()
        finally:
            conn.close()

        logger.info("Done. Database: %s", self.db_path)
        return self.db_path

    # ── Core Generation Logic ───────────────────────────────────

    def _generate_all(self, conn, n_patients, adm_range, labs_pd, vitals_pd):
        """Orchestrate generation of all tables."""
        patients, admissions = [], []
        all_labs, all_vitals = [], []
        all_meds, all_dx, all_notes = [], [], []

        for i in range(n_patients):
            if (i + 1) % 2000 == 0:
                logger.info("  Generated %d / %d patients", i + 1, n_patients)

            pt = self._make_patient(i)
            patients.append(pt)

            n_adm = self.rng.integers(adm_range[0], adm_range[1] + 1)
            prev_discharge = None

            for j in range(n_adm):
                adm = self._make_admission(pt, j, prev_discharge)
                admissions.append(adm)
                prev_discharge = adm["discharge_time"]
                los = max(1, int(adm["los_days"]))

                # Determine severity profile for correlated data
                severity = self._compute_severity(pt, adm)

                # Labs
                for day in range(los):
                    for _ in range(labs_pd):
                        lab = self._make_lab(adm, day, los, severity)
                        all_labs.append(lab)

                # Vitals
                for day in range(los):
                    for _ in range(vitals_pd):
                        vital = self._make_vital(adm, day, los, severity)
                        all_vitals.append(vital)

                # Medications
                meds = self._make_medications(adm, severity)
                all_meds.extend(meds)

                # Diagnoses
                dxs = self._make_diagnoses(adm, severity)
                all_dx.extend(dxs)

                # Clinical notes
                notes = self._make_notes(pt, adm, severity, los)
                all_notes.extend(notes)

        # Bulk insert
        self._bulk_insert(conn, "patients", patients)
        self._bulk_insert(conn, "admissions", admissions)
        self._bulk_insert(conn, "labs", all_labs)
        self._bulk_insert(conn, "vitals", all_vitals)
        self._bulk_insert(conn, "medications", all_meds)
        self._bulk_insert(conn, "diagnoses", all_dx)
        self._bulk_insert(conn, "clinical_notes", all_notes)

        # Mark 30-day readmissions
        self._flag_readmissions(conn)

    # ── Patient ─────────────────────────────────────────────────

    def _make_patient(self, idx: int) -> dict:
        age = int(self.rng.normal(65, 15))
        age = max(18, min(99, age))
        sex = self.rng.choice(["M", "F"])
        weight = float(self.rng.normal(80 if sex == "M" else 70, 15))
        height = float(self.rng.normal(175 if sex == "M" else 162, 8))
        return {
            "patient_id": self._make_id("pt", idx),
            "age": age,
            "sex": sex,
            "ethnicity": self.rng.choice(ETHNICITIES),
            "insurance": self.rng.choice(INSURANCE),
            "weight_kg": round(max(40, weight), 1),
            "height_cm": round(max(140, height), 1),
            "created_at": self._now,
        }

    # ── Admission ───────────────────────────────────────────────

    def _make_admission(self, patient: dict, adm_idx: int, prev_discharge) -> dict:
        if prev_discharge:
            gap = timedelta(days=int(self.rng.exponential(90)))
            admit = datetime.fromisoformat(prev_discharge) + gap
        else:
            admit = datetime(2019, 1, 1) + timedelta(
                days=int(self.rng.uniform(0, 1460))
            )

        los = float(self.rng.lognormal(1.5, 0.8))
        los = max(0.5, min(60, los))
        discharge = admit + timedelta(days=los)

        # Mortality correlates with age and LOS
        mort_prob = 0.02 + 0.003 * max(0, patient["age"] - 60) + 0.005 * min(los, 20)
        mortality = int(self.rng.random() < min(mort_prob, 0.35))

        return {
            "admission_id": self._make_id("adm", hash((patient["patient_id"], adm_idx))),
            "patient_id": patient["patient_id"],
            "admit_time": admit.isoformat(),
            "discharge_time": discharge.isoformat(),
            "los_days": round(los, 2),
            "icu_stay": 1,
            "mortality": mortality,
            "readmission_30d": 0,  # filled later
            "created_at": self._now,
        }

    # ── Severity ────────────────────────────────────────────────

    def _compute_severity(self, patient: dict, admission: dict) -> float:
        """0-1 severity score driving correlated lab/vital abnormalities."""
        base = 0.2
        if patient["age"] > 75:
            base += 0.15
        if admission["mortality"] == 1:
            base += 0.3
        if admission["los_days"] > 10:
            base += 0.1
        return min(base + float(self.rng.normal(0, 0.1)), 1.0)

    # ── Labs ────────────────────────────────────────────────────

    def _make_lab(self, adm: dict, day: int, total_days: int, severity: float) -> dict:
        test_name = self.rng.choice(list(LAB_TESTS.keys()))
        spec = LAB_TESTS[test_name]
        lo, hi = spec["normal"]
        mid = (lo + hi) / 2
        spread = (hi - lo) / 2

        # Severity shifts values toward abnormal
        shift = severity * spread * float(self.rng.normal(1.5, 0.5))
        if test_name in ("ph", "albumin", "hemoglobin", "platelets", "spo2"):
            value = mid - abs(shift)  # these drop when sick
        else:
            value = mid + shift

        # Add noise
        value += float(self.rng.normal(0, spread * 0.2))
        value = round(max(0, value), 2)

        # Abnormal flag
        flag = None
        if value < lo:
            flag = "L"
        elif value > hi:
            flag = "H"
        if spec["critical_high"] and value > spec["critical_high"]:
            flag = "HH"

        admit_dt = datetime.fromisoformat(adm["admit_time"])
        chart_time = admit_dt + timedelta(
            days=day,
            hours=int(self.rng.uniform(0, 24)),
            minutes=int(self.rng.uniform(0, 60)),
        )

        return {
            "admission_id": adm["admission_id"],
            "test_name": test_name,
            "value": value,
            "unit": spec["unit"],
            "abnormal_flag": flag,
            "chart_time": chart_time.isoformat(),
            "created_at": self._now,
        }

    # ── Vitals ──────────────────────────────────────────────────

    def _make_vital(self, adm: dict, day: int, total_days: int, severity: float) -> dict:
        vital_name = self.rng.choice(list(VITAL_SIGNS.keys()))
        spec = VITAL_SIGNS[vital_name]
        lo, hi = spec["normal"]
        mid = (lo + hi) / 2
        spread = (hi - lo) / 2

        shift = severity * spread * float(self.rng.normal(1.0, 0.5))
        if vital_name == "spo2":
            value = mid - abs(shift)
        elif vital_name == "sbp" and severity > 0.5:
            value = mid - abs(shift)  # hypotension in severe patients
        else:
            value = mid + shift

        value += float(self.rng.normal(0, spread * 0.15))
        value = round(max(0, value), 1)

        admit_dt = datetime.fromisoformat(adm["admit_time"])
        chart_time = admit_dt + timedelta(
            days=day,
            hours=int(self.rng.uniform(0, 24)),
            minutes=int(self.rng.uniform(0, 60)),
        )

        return {
            "admission_id": adm["admission_id"],
            "vital_name": vital_name,
            "value": value,
            "unit": spec["unit"],
            "chart_time": chart_time.isoformat(),
            "created_at": self._now,
        }

    # ── Medications ─────────────────────────────────────────────

    def _make_medications(self, adm: dict, severity: float) -> list[dict]:
        n_meds = self.rng.integers(2, 6) + int(severity * 4)
        chosen = random.sample(MEDICATIONS, min(n_meds, len(MEDICATIONS)))
        meds = []
        admit_dt = datetime.fromisoformat(adm["admit_time"])
        discharge_dt = datetime.fromisoformat(adm["discharge_time"])

        for drug_name, drug_class in chosen:
            start = admit_dt + timedelta(hours=float(self.rng.uniform(0, 12)))
            dur = float(self.rng.uniform(0.5, (discharge_dt - admit_dt).total_seconds() / 3600))
            end = min(start + timedelta(hours=dur), discharge_dt)
            meds.append({
                "admission_id": adm["admission_id"],
                "drug_name": drug_name,
                "drug_class": drug_class,
                "start_time": start.isoformat(),
                "end_time": end.isoformat(),
                "dose": f"{self.rng.integers(1, 500)}mg",
                "route": self.rng.choice(["IV", "PO", "SC"]),
                "created_at": self._now,
            })
        return meds

    # ── Diagnoses ───────────────────────────────────────────────

    def _make_diagnoses(self, adm: dict, severity: float) -> list[dict]:
        n_dx = self.rng.integers(1, 4) + int(severity * 3)
        codes = random.sample(list(ICD10_CODES.keys()), min(n_dx, len(ICD10_CODES)))
        dxs = []
        for i, code in enumerate(codes):
            dxs.append({
                "admission_id": adm["admission_id"],
                "icd10_code": code,
                "description": ICD10_CODES[code],
                "is_primary": int(i == 0),
                "created_at": self._now,
            })
        return dxs

    # ── Clinical Notes ──────────────────────────────────────────

    def _make_notes(self, pt: dict, adm: dict, severity: float, los: int) -> list[dict]:
        notes = []
        admit_dt = datetime.fromisoformat(adm["admit_time"])
        complaint = random.choice(CHIEF_COMPLAINTS)

        # Admission note
        pmh_items = random.sample(
            list(ICD10_CODES.values()), min(3, len(ICD10_CODES))
        )
        status = "critically ill" if severity > 0.5 else "acutely ill"
        text = NOTE_TEMPLATES["admission"][0].format(
            age=pt["age"], sex="male" if pt["sex"] == "M" else "female",
            chief_complaint=complaint,
            pmh=", ".join(pmh_items),
            exam_findings=f"On exam: {status}, oriented x{'1' if severity > 0.6 else '3'}.",
            assessment=f"Acute {complaint} in setting of multiple comorbidities",
            plan="Admit to ICU, initiate monitoring, obtain labs",
        )
        notes.append({
            "admission_id": adm["admission_id"],
            "note_type": "admission",
            "note_text": text,
            "chart_time": admit_dt.isoformat(),
            "created_at": self._now,
        })

        # Daily progress notes
        for day in range(1, min(los, 14)):
            hr = int(self.rng.normal(85 if severity < 0.5 else 110, 10))
            text = NOTE_TEMPLATES["progress"][0].format(
                day=day,
                status="Improving" if severity < 0.4 else "Remains critically ill",
                hr=hr, sbp=int(self.rng.normal(120, 15)),
                dbp=int(self.rng.normal(75, 10)),
                spo2=int(self.rng.normal(96 if severity < 0.5 else 91, 2)),
                lab_finding="within normal limits" if severity < 0.3 else "elevated creatinine and lactate",
                plan_update="Continue current regimen" if severity < 0.4 else "Escalate vasopressors",
            )
            notes.append({
                "admission_id": adm["admission_id"],
                "note_type": "progress",
                "note_text": text,
                "chart_time": (admit_dt + timedelta(days=day)).isoformat(),
                "created_at": self._now,
            })

        # Discharge note
        if adm["mortality"] == 0:
            text = NOTE_TEMPLATES["discharge"][0].format(
                los=los,
                dx=random.choice(list(ICD10_CODES.values())),
                condition="stable" if severity < 0.5 else "improved",
                followup="PCP in 1 week, cardiology in 2 weeks",
            )
            notes.append({
                "admission_id": adm["admission_id"],
                "note_type": "discharge",
                "note_text": text,
                "chart_time": adm["discharge_time"],
                "created_at": self._now,
            })

        return notes

    # ── Readmission Flagging ────────────────────────────────────

    def _flag_readmissions(self, conn: sqlite3.Connection):
        """Mark admissions where patient was readmitted within 30 days."""
        conn.execute("""
            UPDATE admissions SET readmission_30d = 1
            WHERE admission_id IN (
                SELECT a1.admission_id
                FROM admissions a1
                JOIN admissions a2
                  ON a1.patient_id = a2.patient_id
                 AND a1.admission_id != a2.admission_id
                 AND julianday(a2.admit_time) - julianday(a1.discharge_time) BETWEEN 0 AND 30
                WHERE a1.mortality = 0
            )
        """)

    # ── Helpers ─────────────────────────────────────────────────

    def _make_id(self, prefix: str, idx) -> str:
        raw = f"{prefix}_{self.seed}_{idx}"
        return f"{prefix}_{hashlib.md5(raw.encode()).hexdigest()[:12]}"

    @staticmethod
    def _bulk_insert(conn: sqlite3.Connection, table: str, rows: list[dict]):
        if not rows:
            return
        cols = list(rows[0].keys())
        placeholders = ", ".join(["?"] * len(cols))
        col_str = ", ".join(cols)
        conn.executemany(
            f"INSERT OR IGNORE INTO {table} ({col_str}) VALUES ({placeholders})",
            [tuple(r[c] for c in cols) for r in rows],
        )


# ── CLI Entry Point ─────────────────────────────────────────────────

def main(
    db_path: str = "data/raw/praxis_clinical.db",
    n_patients: int = 10_000,
    seed: int = 42,
):
    """Generate the PRAXIS clinical dataset."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    gen = ClinicalDataGenerator(db_path=db_path, seed=seed)
    path = gen.generate(n_patients=n_patients)

    # Print summary stats
    conn = sqlite3.connect(str(path))
    for table in ["patients", "admissions", "labs", "vitals", "medications", "diagnoses", "clinical_notes"]:
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        logger.info("  %-20s %d rows", table, count)
    conn.close()


if __name__ == "__main__":
    main()
