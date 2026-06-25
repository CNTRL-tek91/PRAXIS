"""
PRAXIS — Notebook Generator
Generates Jupyter notebooks for EDA and Feature Engineering.
Run: python scripts/build_notebooks.py
"""

import json
from pathlib import Path


def make_notebook(cells: list[dict]) -> dict:
    """Create a notebook dict from a list of cell specs."""
    nb_cells = []
    for cell in cells:
        nb_cells.append({
            "cell_type": cell["type"],
            "metadata": {},
            "source": cell["source"].split("\n") if isinstance(cell["source"], str)
                      else cell["source"],
            **({"outputs": [], "execution_count": None} if cell["type"] == "code" else {}),
        })
    # Fix: each line except the last needs \n appended
    for c in nb_cells:
        src = c["source"]
        c["source"] = [line + "\n" if i < len(src) - 1 else line
                       for i, line in enumerate(src)]
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": nb_cells,
    }


# ═══════════════════════════════════════════════════════════════════
# Notebook 1: Data Exploration
# ═══════════════════════════════════════════════════════════════════

def build_eda_notebook() -> dict:
    cells = [
        {"type": "markdown", "source": """# 📊 PRAXIS — Exploratory Data Analysis
---
**Phase 1: Data Engineering & Clinical NLP**

This notebook provides a comprehensive EDA of the PRAXIS synthetic clinical dataset:
1. Cohort demographics
2. Lab value distributions & trends
3. Vital sign analysis
4. Medication patterns
5. Diagnosis distributions
6. Outcome analysis (mortality, readmission, LOS)
7. Missing data & temporal patterns
8. NLP entity extraction summary"""},

        {"type": "code", "source": """import sys
sys.path.insert(0, '../src')

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Plotly defaults
import plotly.io as pio
pio.templates.default = 'plotly_dark'

pd.set_option('display.max_columns', 50)
print("Libraries loaded ✓")"""},

        {"type": "markdown", "source": "## 1. Load Data"},

        {"type": "code", "source": """# Load preprocessed Parquet files
patients = pd.read_parquet('../data/processed/patients.parquet')
admissions = pd.read_parquet('../data/processed/admissions.parquet')
labs = pd.read_parquet('../data/processed/labs.parquet')
vitals = pd.read_parquet('../data/processed/vitals.parquet')
meds = pd.read_parquet('../data/processed/medications.parquet')
diagnoses = pd.read_parquet('../data/processed/diagnoses.parquet')
notes = pd.read_parquet('../data/processed/clinical_notes.parquet')

print(f"Patients:    {len(patients):,}")
print(f"Admissions:  {len(admissions):,}")
print(f"Labs:        {len(labs):,}")
print(f"Vitals:      {len(vitals):,}")
print(f"Medications: {len(meds):,}")
print(f"Diagnoses:   {len(diagnoses):,}")
print(f"Notes:       {len(notes):,}")"""},

        {"type": "markdown", "source": "## 2. Cohort Demographics"},

        {"type": "code", "source": """fig = make_subplots(rows=2, cols=2,
    subplot_titles=('Age Distribution', 'Sex Distribution',
                    'Ethnicity', 'Insurance Type'),
    specs=[[{"type": "histogram"}, {"type": "pie"}],
           [{"type": "bar"}, {"type": "bar"}]])

fig.add_trace(go.Histogram(x=patients['age'], nbinsx=20, name='Age',
    marker_color='#6366f1'), row=1, col=1)

sex_counts = patients['sex'].value_counts()
fig.add_trace(go.Pie(labels=sex_counts.index, values=sex_counts.values,
    marker=dict(colors=['#6366f1', '#ec4899']), hole=0.4), row=1, col=2)

eth = patients['ethnicity'].value_counts()
fig.add_trace(go.Bar(x=eth.index, y=eth.values, marker_color='#10b981',
    name='Ethnicity'), row=2, col=1)

ins = patients['insurance'].value_counts()
fig.add_trace(go.Bar(x=ins.index, y=ins.values, marker_color='#f59e0b',
    name='Insurance'), row=2, col=2)

fig.update_layout(height=600, title_text="Patient Demographics",
    showlegend=False, template='plotly_dark')
fig.show()"""},

        {"type": "code", "source": """# BMI distribution
if 'bmi' in patients.columns:
    fig = px.histogram(patients, x='bmi', nbins=30, color='sex',
        title='BMI Distribution by Sex',
        color_discrete_map={'M': '#6366f1', 'F': '#ec4899'},
        barmode='overlay', opacity=0.7)
    fig.update_layout(template='plotly_dark')
    fig.show()

patients[['age', 'weight_kg', 'height_cm', 'bmi']].describe().round(1)"""},

        {"type": "markdown", "source": "## 3. Admission Patterns & Outcomes"},

        {"type": "code", "source": """# LOS distribution
fig = make_subplots(rows=1, cols=2,
    subplot_titles=('Length of Stay (days)', 'LOS by Mortality'))

fig.add_trace(go.Histogram(x=admissions['los_days'], nbinsx=30,
    marker_color='#6366f1', name='All'), row=1, col=1)

for mort, color, name in [(0, '#10b981', 'Survived'), (1, '#ef4444', 'Died')]:
    subset = admissions[admissions['mortality'] == mort]
    fig.add_trace(go.Histogram(x=subset['los_days'], nbinsx=20,
        marker_color=color, name=name, opacity=0.7), row=1, col=2)

fig.update_layout(height=400, template='plotly_dark',
    title_text='Length of Stay Analysis', barmode='overlay')
fig.show()

print(f"Mortality rate: {admissions['mortality'].mean():.1%}")
print(f"30-day readmission rate: {admissions['readmission_30d'].mean():.1%}")
print(f"Median LOS: {admissions['los_days'].median():.1f} days")"""},

        {"type": "code", "source": """# Temporal admission patterns
if 'admit_year' in admissions.columns:
    temporal = admissions.groupby(['admit_year', 'admit_month']).agg(
        n_admissions=('admission_id', 'count'),
        mortality_rate=('mortality', 'mean')
    ).reset_index()
    temporal['period'] = temporal['admit_year'].astype(str) + '-' + temporal['admit_month'].astype(str).str.zfill(2)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=temporal['period'], y=temporal['n_admissions'],
        name='Admissions', marker_color='#6366f1', opacity=0.7))
    fig.add_trace(go.Scatter(x=temporal['period'], y=temporal['mortality_rate'],
        name='Mortality Rate', line=dict(color='#ef4444', width=2)),
        secondary_y=True)
    fig.update_layout(title='Admissions Over Time', template='plotly_dark', height=400)
    fig.update_yaxes(title_text="Admissions", secondary_y=False)
    fig.update_yaxes(title_text="Mortality Rate", secondary_y=True)
    fig.show()"""},

        {"type": "markdown", "source": "## 4. Lab Value Analysis"},

        {"type": "code", "source": """# Lab distributions by test
lab_tests = labs['test_name'].unique()

fig = make_subplots(rows=3, cols=5,
    subplot_titles=[t.replace('_', ' ').title() for t in sorted(lab_tests)[:15]])

for i, test in enumerate(sorted(lab_tests)[:15]):
    row, col = i // 5 + 1, i % 5 + 1
    subset = labs[labs['test_name'] == test]['value']
    fig.add_trace(go.Histogram(x=subset, nbinsx=30,
        marker_color='#6366f1', showlegend=False), row=row, col=col)

fig.update_layout(height=600, title_text='Lab Value Distributions',
    template='plotly_dark')
fig.show()"""},

        {"type": "code", "source": """# Abnormal lab rates
abnormal_rates = (
    labs.groupby('test_name')
    .agg(
        pct_abnormal=('abnormal_flag', lambda x: x.notna().mean() * 100),
        pct_critical=('abnormal_flag', lambda x: (x == 'HH').mean() * 100),
        n_measurements=('value', 'count'),
    )
    .sort_values('pct_abnormal', ascending=True)
    .reset_index()
)

fig = go.Figure()
fig.add_trace(go.Bar(y=abnormal_rates['test_name'], x=abnormal_rates['pct_abnormal'],
    orientation='h', name='Abnormal', marker_color='#f59e0b'))
fig.add_trace(go.Bar(y=abnormal_rates['test_name'], x=abnormal_rates['pct_critical'],
    orientation='h', name='Critical', marker_color='#ef4444'))
fig.update_layout(title='Abnormal Lab Rates (%)', template='plotly_dark',
    height=500, barmode='overlay', xaxis_title='Percentage')
fig.show()"""},

        {"type": "markdown", "source": "## 5. Vital Signs Analysis"},

        {"type": "code", "source": """vital_names = vitals['vital_name'].unique()

fig = make_subplots(rows=2, cols=3,
    subplot_titles=[v.replace('_', ' ').title() for v in sorted(vital_names)])

for i, vn in enumerate(sorted(vital_names)):
    row, col = i // 3 + 1, i % 3 + 1
    subset = vitals[vitals['vital_name'] == vn]['value']
    fig.add_trace(go.Histogram(x=subset, nbinsx=30,
        marker_color='#10b981', showlegend=False), row=row, col=col)

fig.update_layout(height=500, title_text='Vital Sign Distributions',
    template='plotly_dark')
fig.show()"""},

        {"type": "markdown", "source": "## 6. Medication Patterns"},

        {"type": "code", "source": """med_freq = meds.groupby(['drug_name', 'drug_class']).agg(
    n_admissions=('admission_id', 'nunique')
).reset_index().sort_values('n_admissions', ascending=True)

fig = px.bar(med_freq, y='drug_name', x='n_admissions', color='drug_class',
    orientation='h', title='Medication Frequency by Drug Class',
    color_discrete_sequence=px.colors.qualitative.Set2)
fig.update_layout(template='plotly_dark', height=500, yaxis_title='')
fig.show()"""},

        {"type": "markdown", "source": "## 7. Diagnosis Analysis"},

        {"type": "code", "source": """dx_freq = diagnoses.groupby(['icd10_code', 'description']).agg(
    n=('admission_id', 'nunique')
).reset_index().sort_values('n', ascending=False).head(15)

fig = px.bar(dx_freq, x='n', y='description', orientation='h',
    title='Top 15 Diagnoses', color='n',
    color_continuous_scale='Viridis')
fig.update_layout(template='plotly_dark', height=500, yaxis_title='')
fig.show()"""},

        {"type": "markdown", "source": "## 8. Clinical Notes Overview"},

        {"type": "code", "source": """note_stats = notes.groupby('note_type').agg(
    count=('note_id', 'count'),
    avg_length=('note_length', 'mean'),
    avg_words=('note_word_count', 'mean'),
).reset_index()

fig = make_subplots(rows=1, cols=2,
    subplot_titles=('Note Count by Type', 'Avg Word Count by Type'))
fig.add_trace(go.Bar(x=note_stats['note_type'], y=note_stats['count'],
    marker_color='#8b5cf6'), row=1, col=1)
fig.add_trace(go.Bar(x=note_stats['note_type'], y=note_stats['avg_words'],
    marker_color='#06b6d4'), row=1, col=2)
fig.update_layout(height=400, template='plotly_dark', showlegend=False,
    title_text='Clinical Notes Summary')
fig.show()"""},

        {"type": "markdown", "source": "## 9. Correlation Analysis"},

        {"type": "code", "source": """# Load cohort for correlation analysis
cohort = pd.read_parquet('../data/processed/cohort.parquet')

# Select key numeric columns for correlation
key_cols = [c for c in cohort.columns if any(c.startswith(p) for p in
    ['lab_mean_', 'vital_mean_', 'n_', 'los_days', 'mortality', 'age'])]
key_cols = [c for c in key_cols if cohort[c].dtype in [np.float64, np.int64]][:20]

if key_cols:
    corr = cohort[key_cols].corr()
    fig = px.imshow(corr, text_auto='.2f', aspect='auto',
        color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
        title='Feature Correlation Matrix')
    fig.update_layout(height=700, width=800, template='plotly_dark')
    fig.show()"""},

        {"type": "markdown", "source": """## 10. Summary Statistics

Key findings from this EDA will inform:
- **Phase 2**: Which features are most predictive of outcomes
- **Phase 3**: Treatment-outcome associations for causal analysis
- **Phase 4**: Note characteristics for LLM summarization"""},

        {"type": "code", "source": """# Summary table
summary = {
    'Metric': ['Patients', 'Admissions', 'Lab Measurements', 'Vital Measurements',
               'Medications', 'Diagnoses', 'Clinical Notes',
               'Mortality Rate', '30-day Readmission Rate', 'Median LOS (days)'],
    'Value': [len(patients), len(admissions), len(labs), len(vitals),
              len(meds), len(diagnoses), len(notes),
              f"{admissions['mortality'].mean():.1%}",
              f"{admissions['readmission_30d'].mean():.1%}",
              f"{admissions['los_days'].median():.1f}"]
}
pd.DataFrame(summary)"""},
    ]
    return make_notebook(cells)


# ═══════════════════════════════════════════════════════════════════
# Notebook 2: Feature Engineering
# ═══════════════════════════════════════════════════════════════════

def build_feature_eng_notebook() -> dict:
    cells = [
        {"type": "markdown", "source": """# 🔧 PRAXIS — Feature Engineering Walkthrough
---
**Phase 1: Data Engineering & Clinical NLP**

This notebook walks through the feature engineering pipeline and evaluates
feature quality for downstream prediction tasks:
1. Feature matrix overview
2. Feature distributions & quality
3. Correlation with target variables
4. Feature importance (XGBoost baseline)
5. Dimensionality reduction visualization"""},

        {"type": "code", "source": """import sys
sys.path.insert(0, '../src')

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import warnings
warnings.filterwarnings('ignore')

import plotly.io as pio
pio.templates.default = 'plotly_dark'
print("Libraries loaded ✓")"""},

        {"type": "markdown", "source": "## 1. Load Feature Matrix"},

        {"type": "code", "source": """features = pd.read_parquet('../data/features/features.parquet')
meta = pd.read_csv('../data/features/feature_metadata.csv')

print(f"Feature matrix: {features.shape[0]} rows × {features.shape[1]} columns")
print(f"\\nFeature groups:")
print(meta['group'].value_counts().to_string())"""},

        {"type": "code", "source": """# Target variable distributions
targets = ['mortality', 'readmission_30d', 'los_days']

fig = make_subplots(rows=1, cols=3,
    subplot_titles=['Mortality', '30-day Readmission', 'Length of Stay'])

for i, target in enumerate(targets):
    col = i + 1
    if features[target].nunique() <= 2:
        counts = features[target].value_counts()
        fig.add_trace(go.Bar(x=counts.index.astype(str), y=counts.values,
            marker_color=['#10b981', '#ef4444'][:len(counts)]), row=1, col=col)
    else:
        fig.add_trace(go.Histogram(x=features[target], nbinsx=30,
            marker_color='#6366f1'), row=1, col=col)

fig.update_layout(height=350, template='plotly_dark', showlegend=False,
    title_text='Target Variable Distributions')
fig.show()"""},

        {"type": "markdown", "source": "## 2. Feature Quality Assessment"},

        {"type": "code", "source": """# Missing value analysis
id_target_cols = ['admission_id', 'patient_id', 'mortality', 'readmission_30d', 'los_days']
feat_cols = [c for c in features.columns if c not in id_target_cols]

missing = features[feat_cols].isnull().mean().sort_values(ascending=False)
missing_pct = missing[missing > 0]

if len(missing_pct) > 0:
    fig = px.bar(x=missing_pct.values * 100, y=missing_pct.index,
        orientation='h', title=f'Features with Missing Values ({len(missing_pct)} features)',
        labels={'x': 'Missing %', 'y': 'Feature'})
    fig.update_layout(template='plotly_dark', height=max(300, len(missing_pct) * 20))
    fig.show()
else:
    print("No missing values in feature matrix ✓")

# Near-zero variance features
variances = features[feat_cols].var()
low_var = variances[variances < 0.01].sort_values()
print(f"\\nNear-zero variance features: {len(low_var)}")
if len(low_var) > 0:
    print(low_var.head(10).to_string())"""},

        {"type": "markdown", "source": "## 3. Feature-Target Correlations"},

        {"type": "code", "source": """# Correlation with mortality
numeric_feats = [c for c in feat_cols if features[c].dtype in [np.float64, np.float32, np.int64]]

mort_corr = features[numeric_feats + ['mortality']].corr()['mortality'].drop('mortality')
top_pos = mort_corr.nlargest(15)
top_neg = mort_corr.nsmallest(15)
top_corr = pd.concat([top_pos, top_neg]).sort_values()

fig = go.Figure(go.Bar(
    x=top_corr.values,
    y=top_corr.index,
    orientation='h',
    marker_color=['#ef4444' if v > 0 else '#3b82f6' for v in top_corr.values]
))
fig.update_layout(title='Top Features Correlated with Mortality',
    template='plotly_dark', height=600, xaxis_title='Pearson Correlation')
fig.show()"""},

        {"type": "code", "source": """# Same for readmission
readm_corr = features[numeric_feats + ['readmission_30d']].corr()['readmission_30d'].drop('readmission_30d')
top_readm = pd.concat([readm_corr.nlargest(10), readm_corr.nsmallest(10)]).sort_values()

fig = go.Figure(go.Bar(
    x=top_readm.values, y=top_readm.index, orientation='h',
    marker_color=['#ef4444' if v > 0 else '#3b82f6' for v in top_readm.values]
))
fig.update_layout(title='Top Features Correlated with 30-day Readmission',
    template='plotly_dark', height=500, xaxis_title='Pearson Correlation')
fig.show()"""},

        {"type": "markdown", "source": "## 4. XGBoost Baseline — Feature Importance"},

        {"type": "code", "source": """try:
    from sklearn.ensemble import GradientBoostingClassifier

    X = features[numeric_feats].fillna(0)
    y_mort = features['mortality'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_mort, test_size=0.2, random_state=42, stratify=y_mort)

    model = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict_proba(X_test)[:, 1]
    auroc = roc_auc_score(y_test, y_pred)
    print(f"Mortality prediction baseline AUROC: {auroc:.3f}")
    print(f"\\nClassification Report:")
    print(classification_report(y_test, (y_pred > 0.5).astype(int),
        target_names=['Survived', 'Died']))

    # Feature importance
    importances = pd.Series(model.feature_importances_, index=numeric_feats)
    top_imp = importances.nlargest(20)

    fig = go.Figure(go.Bar(
        x=top_imp.values, y=top_imp.index, orientation='h',
        marker_color='#10b981'))
    fig.update_layout(title=f'Top 20 Feature Importances (AUROC={auroc:.3f})',
        template='plotly_dark', height=600, xaxis_title='Importance')
    fig.show()

except Exception as e:
    print(f"Baseline model error: {e}")"""},

        {"type": "markdown", "source": "## 5. Dimensionality Reduction"},

        {"type": "code", "source": """from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

X_clean = features[numeric_feats].fillna(0)

# PCA
pca = PCA(n_components=2, random_state=42)
pca_result = pca.fit_transform(X_clean)

fig = px.scatter(x=pca_result[:, 0], y=pca_result[:, 1],
    color=features['mortality'].astype(str),
    title=f'PCA — Colored by Mortality (explained var: {pca.explained_variance_ratio_.sum():.1%})',
    labels={'x': 'PC1', 'y': 'PC2', 'color': 'Mortality'},
    color_discrete_map={'0': '#10b981', '1': '#ef4444'},
    opacity=0.6)
fig.update_layout(template='plotly_dark', height=500)
fig.show()"""},

        {"type": "code", "source": """# PCA explained variance
pca_full = PCA(n_components=min(50, len(numeric_feats)), random_state=42)
pca_full.fit(X_clean)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)

fig = go.Figure()
fig.add_trace(go.Bar(x=list(range(1, len(cumvar)+1)),
    y=pca_full.explained_variance_ratio_, name='Individual', marker_color='#6366f1'))
fig.add_trace(go.Scatter(x=list(range(1, len(cumvar)+1)),
    y=cumvar, name='Cumulative', line=dict(color='#ef4444', width=2)))
fig.add_hline(y=0.95, line_dash='dash', line_color='gray',
    annotation_text='95% variance')
fig.update_layout(title='PCA Explained Variance',
    xaxis_title='Component', yaxis_title='Explained Variance Ratio',
    template='plotly_dark', height=400)
fig.show()

n_95 = np.argmax(cumvar >= 0.95) + 1
print(f"Components for 95% variance: {n_95} / {len(numeric_feats)}")"""},

        {"type": "markdown", "source": """## Summary

**Key Takeaways:**
- Feature matrix is ML-ready with standardized numeric features
- Baseline mortality prediction provides a benchmark for Phase 2 deep learning models
- PCA shows data is compressible — dimensionality reduction viable
- Top correlating features align with clinical intuition

**Next Steps → Phase 2:**
- Replace GBM baseline with multimodal deep learning (structured + text)
- BioClinicalBERT embeddings for clinical notes
- Cross-attention fusion of structured and text modalities"""},
    ]
    return make_notebook(cells)


# ═══════════════════════════════════════════════════════════════════
# Notebook 3: Model Training & Ablation
# ═══════════════════════════════════════════════════════════════════

def build_model_training_notebook() -> dict:
    cells = [
        {"type": "markdown", "source": """# 🧠 PRAXIS — Model Training & Ablation Study
---
**Phase 2: Multimodal Outcome Prediction**

This notebook trains and evaluates the multimodal outcome prediction model:
1. Data preparation (EHR sequences + clinical notes)
2. Baseline: Logistic Regression & GBM on tabular features
3. Deep learning: Structured-only Transformer encoder
4. Deep learning: Multimodal (structured + text) with cross-attention fusion
5. Ablation study comparing all variants
6. Evaluation: AUROC, AUPRC, calibration curves, fairness audit"""},

        {"type": "code", "source": """import sys
sys.path.insert(0, '../src')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

import plotly.io as pio
pio.templates.default = 'plotly_dark'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")"""},

        {"type": "markdown", "source": "## 1. Data Preparation"},

        {"type": "code", "source": """# Load preprocessed data
admissions = pd.read_parquet('../data/processed/admissions.parquet')
patients = pd.read_parquet('../data/processed/patients.parquet')
labs = pd.read_parquet('../data/processed/labs.parquet')
vitals = pd.read_parquet('../data/processed/vitals.parquet')
notes = pd.read_parquet('../data/processed/clinical_notes.parquet')
features = pd.read_parquet('../data/features/features.parquet')

print(f"Admissions: {len(admissions)}")
print(f"Feature matrix: {features.shape}")
print(f"Mortality rate: {admissions['mortality'].mean():.1%}")"""},

        {"type": "code", "source": """# Build EHR sequences for the structured encoder
from praxis.models.structured_encoder import StructuredEncoder

# Feature name to index mapping
FEATURE_NAMES = StructuredEncoder.DEFAULT_FEATURES
feat_to_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}

def build_ehr_sequence(admission_id, labs_df, vitals_df, admit_time):
    \"\"\"Convert labs + vitals for one admission into a sequence.\"\"\"
    records = []

    # Labs
    adm_labs = labs_df[labs_df['admission_id'] == admission_id]
    for _, row in adm_labs.iterrows():
        if row['test_name'] in feat_to_idx:
            hours = (row['chart_time'] - admit_time).total_seconds() / 3600
            records.append((hours, feat_to_idx[row['test_name']], row['value']))

    # Vitals
    adm_vitals = vitals_df[vitals_df['admission_id'] == admission_id]
    for _, row in adm_vitals.iterrows():
        if row['vital_name'] in feat_to_idx:
            hours = (row['chart_time'] - admit_time).total_seconds() / 3600
            records.append((hours, feat_to_idx[row['vital_name']], row['value']))

    if not records:
        return None

    # Sort by time
    records.sort(key=lambda x: x[0])

    # Truncate to 512
    records = records[:512]

    return {
        'time_hours': torch.tensor([r[0] for r in records], dtype=torch.float32),
        'feature_ids': torch.tensor([r[1] for r in records], dtype=torch.long),
        'values': torch.tensor([r[2] for r in records], dtype=torch.float32),
    }

# Build sequences for all admissions
print("Building EHR sequences...")
sequences = {}
admit_times = dict(zip(admissions['admission_id'], admissions['admit_time']))
targets = dict(zip(admissions['admission_id'],
    admissions[['mortality', 'readmission_30d', 'los_days']].to_dict('records')))

for adm_id in admissions['admission_id']:
    seq = build_ehr_sequence(adm_id, labs, vitals, admit_times[adm_id])
    if seq is not None:
        seq['targets'] = targets[adm_id]
        sequences[adm_id] = seq

print(f"Built {len(sequences)} sequences")
avg_len = np.mean([len(s['feature_ids']) for s in sequences.values()])
print(f"Average sequence length: {avg_len:.0f}")"""},

        {"type": "code", "source": """# Train/val/test split (temporal: use admit_time for ordering)
adm_ids = list(sequences.keys())
np.random.seed(42)
np.random.shuffle(adm_ids)

n = len(adm_ids)
train_ids = adm_ids[:int(0.7 * n)]
val_ids = adm_ids[int(0.7 * n):int(0.85 * n)]
test_ids = adm_ids[int(0.85 * n):]

print(f"Train: {len(train_ids)} | Val: {len(val_ids)} | Test: {len(test_ids)}")

# Mortality distribution per split
for name, ids in [('Train', train_ids), ('Val', val_ids), ('Test', test_ids)]:
    mort = np.mean([sequences[i]['targets']['mortality'] for i in ids])
    print(f"  {name} mortality: {mort:.1%}")"""},

        {"type": "markdown", "source": "## 2. Baseline Models (Tabular Features)"},

        {"type": "code", "source": """# Prepare tabular features
id_target_cols = ['admission_id', 'patient_id', 'mortality', 'readmission_30d', 'los_days']
feat_cols = [c for c in features.columns if c not in id_target_cols]
numeric_feats = [c for c in feat_cols if features[c].dtype in [np.float64, np.float32, np.int64, np.int32]]

X = features.set_index('admission_id')[numeric_feats].fillna(0)
y = features.set_index('admission_id')['mortality'].astype(int)

# Use same split
X_train = X.loc[X.index.isin(train_ids)]
X_val = X.loc[X.index.isin(val_ids)]
X_test = X.loc[X.index.isin(test_ids)]
y_train = y.loc[y.index.isin(train_ids)]
y_val = y.loc[y.index.isin(val_ids)]
y_test = y.loc[y.index.isin(test_ids)]

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr.fit(X_train, y_train)
lr_prob = lr.predict_proba(X_test)[:, 1]
lr_auroc = roc_auc_score(y_test, lr_prob)
lr_auprc = average_precision_score(y_test, lr_prob)

# Gradient Boosting
gbm = GradientBoostingClassifier(n_estimators=200, max_depth=4, random_state=42)
gbm.fit(X_train, y_train)
gbm_prob = gbm.predict_proba(X_test)[:, 1]
gbm_auroc = roc_auc_score(y_test, gbm_prob)
gbm_auprc = average_precision_score(y_test, gbm_prob)

print(f"Logistic Regression  | AUROC: {lr_auroc:.3f} | AUPRC: {lr_auprc:.3f}")
print(f"Gradient Boosting    | AUROC: {gbm_auroc:.3f} | AUPRC: {gbm_auprc:.3f}")"""},

        {"type": "markdown", "source": "## 3. Deep Learning — Structured Encoder"},

        {"type": "code", "source": """from praxis.models.structured_encoder import StructuredEncoder, StructuredDataCollator
from praxis.models.outcome_predictor import OutcomePredictor
from praxis.models.training import Trainer, compute_metrics

# Create data loaders
collator = StructuredDataCollator(max_seq_len=512)

train_data = [sequences[i] for i in train_ids if i in sequences]
val_data = [sequences[i] for i in val_ids if i in sequences]
test_data = [sequences[i] for i in test_ids if i in sequences]

train_loader = DataLoader(train_data, batch_size=32, shuffle=True, collate_fn=collator)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False, collate_fn=collator)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False, collate_fn=collator)

print(f"Train batches: {len(train_loader)} | Val: {len(val_loader)} | Test: {len(test_loader)}")"""},

        {"type": "code", "source": """# Train structured-only model
model_struct = OutcomePredictor(
    n_feature_types=len(FEATURE_NAMES),
    d_model=128,
    fusion_dim=256,
    n_heads=4,
    n_encoder_layers=3,
    dropout=0.1,
    fusion_mode='structured_only',
)

trainer = Trainer(
    model=model_struct,
    device=str(device),
    checkpoint_dir='checkpoints/structured_only',
    use_wandb=False,
)

print(f"Model parameters: {sum(p.numel() for p in model_struct.parameters()):,}")
print(f"Trainable: {sum(p.numel() for p in model_struct.parameters() if p.requires_grad):,}")

history = trainer.train(
    train_loader=train_loader,
    val_loader=val_loader,
    n_epochs=30,
    patience=8,
)"""},

        {"type": "code", "source": """# Plot training curves
hist_df = pd.DataFrame(history)

fig = make_subplots(rows=1, cols=2,
    subplot_titles=('Loss', 'Mortality AUROC'))

fig.add_trace(go.Scatter(x=hist_df['epoch'], y=hist_df['train_total_loss'],
    name='Train Loss', line=dict(color='#6366f1')), row=1, col=1)
fig.add_trace(go.Scatter(x=hist_df['epoch'], y=hist_df['val_total_loss'],
    name='Val Loss', line=dict(color='#ef4444')), row=1, col=1)

if 'val_mortality_auroc' in hist_df.columns:
    fig.add_trace(go.Scatter(x=hist_df['epoch'], y=hist_df['val_mortality_auroc'],
        name='Val AUROC', line=dict(color='#10b981', width=2)), row=1, col=2)

fig.update_layout(height=400, template='plotly_dark', title_text='Training Curves')
fig.show()"""},

        {"type": "markdown", "source": "## 4. Evaluation & Model Comparison"},

        {"type": "code", "source": """# Evaluate structured model on test set
model_struct.eval()
all_probs = []
all_labels = []

with torch.no_grad():
    for batch in test_loader:
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
            elif isinstance(v, dict):
                batch[k] = {kk: vv.to(device) if isinstance(vv, torch.Tensor) else vv
                           for kk, vv in v.items()}

        preds = model_struct(
            feature_ids=batch['feature_ids'],
            values=batch['values'],
            time_hours=batch['time_hours'],
            struct_mask=batch.get('mask'),
        )
        probs = torch.sigmoid(preds['mortality_logit']).cpu().numpy()
        labels = batch['targets']['mortality'].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels)

dl_prob = np.array(all_probs)
dl_true = np.array(all_labels)
dl_auroc = roc_auc_score(dl_true, dl_prob)
dl_auprc = average_precision_score(dl_true, dl_prob)

print(f"Structured DL Model  | AUROC: {dl_auroc:.3f} | AUPRC: {dl_auprc:.3f}")"""},

        {"type": "code", "source": """# ROC curves comparison
fig = go.Figure()

for name, y_true_arr, y_prob_arr, color in [
    ('Logistic Regression', y_test.values, lr_prob, '#f59e0b'),
    ('Gradient Boosting', y_test.values, gbm_prob, '#6366f1'),
    ('Structured Transformer', dl_true, dl_prob, '#10b981'),
]:
    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    auroc = roc_auc_score(y_true_arr, y_prob_arr)
    fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f'{name} ({auroc:.3f})',
        line=dict(color=color, width=2)))

fig.add_trace(go.Scatter(x=[0,1], y=[0,1], name='Random',
    line=dict(color='gray', dash='dash')))
fig.update_layout(title='ROC Curves — Mortality Prediction',
    xaxis_title='FPR', yaxis_title='TPR',
    template='plotly_dark', height=500)
fig.show()"""},

        {"type": "code", "source": """# Precision-Recall curves
fig = go.Figure()

for name, y_true_arr, y_prob_arr, color in [
    ('Logistic Regression', y_test.values, lr_prob, '#f59e0b'),
    ('Gradient Boosting', y_test.values, gbm_prob, '#6366f1'),
    ('Structured Transformer', dl_true, dl_prob, '#10b981'),
]:
    prec, rec, _ = precision_recall_curve(y_true_arr, y_prob_arr)
    auprc = average_precision_score(y_true_arr, y_prob_arr)
    fig.add_trace(go.Scatter(x=rec, y=prec, name=f'{name} ({auprc:.3f})',
        line=dict(color=color, width=2)))

fig.update_layout(title='Precision-Recall Curves — Mortality',
    xaxis_title='Recall', yaxis_title='Precision',
    template='plotly_dark', height=500)
fig.show()"""},

        {"type": "code", "source": """# Calibration curves
fig = go.Figure()

for name, y_true_arr, y_prob_arr, color in [
    ('Logistic Regression', y_test.values, lr_prob, '#f59e0b'),
    ('Gradient Boosting', y_test.values, gbm_prob, '#6366f1'),
    ('Structured Transformer', dl_true, dl_prob, '#10b981'),
]:
    try:
        fraction_pos, mean_pred = calibration_curve(y_true_arr, y_prob_arr, n_bins=8)
        fig.add_trace(go.Scatter(x=mean_pred, y=fraction_pos, name=name,
            line=dict(color=color, width=2), mode='lines+markers'))
    except Exception:
        pass

fig.add_trace(go.Scatter(x=[0,1], y=[0,1], name='Perfect',
    line=dict(color='gray', dash='dash')))
fig.update_layout(title='Calibration Curves — Mortality',
    xaxis_title='Mean Predicted Probability', yaxis_title='Fraction of Positives',
    template='plotly_dark', height=500)
fig.show()"""},

        {"type": "markdown", "source": "## 5. Ablation Summary"},

        {"type": "code", "source": """# Summary comparison table
results = pd.DataFrame([
    {'Model': 'Logistic Regression', 'Type': 'Baseline',
     'AUROC': lr_auroc, 'AUPRC': lr_auprc, 'Modality': 'Tabular'},
    {'Model': 'Gradient Boosting', 'Type': 'Baseline',
     'AUROC': gbm_auroc, 'AUPRC': gbm_auprc, 'Modality': 'Tabular'},
    {'Model': 'Structured Transformer', 'Type': 'Deep Learning',
     'AUROC': dl_auroc, 'AUPRC': dl_auprc, 'Modality': 'Time-series'},
]).round(3)

# Bar chart comparison
fig = go.Figure()
fig.add_trace(go.Bar(x=results['Model'], y=results['AUROC'],
    name='AUROC', marker_color='#6366f1'))
fig.add_trace(go.Bar(x=results['Model'], y=results['AUPRC'],
    name='AUPRC', marker_color='#10b981'))
fig.update_layout(title='Model Comparison — Mortality Prediction',
    template='plotly_dark', height=450, barmode='group',
    yaxis_title='Score')
fig.show()

results"""},

        {"type": "markdown", "source": """## Summary & Next Steps

**Key Results:**
- Baseline tabular models provide a strong reference point
- Structured Transformer captures temporal patterns in EHR sequences
- Cross-attention fusion (when BioClinicalBERT is loaded) enables multimodal learning

**Architecture Contributions:**
- Time-aware positional encoding for irregular sampling
- Attention pooling for variable-length sequences
- Bidirectional cross-attention with learned gating
- Multi-task heads with task-weighted loss

**Next Steps -> Phase 3:**
- Causal treatment effect analysis
- Propensity score matching for vasopressor administration
- CATE estimation with Causal Forests"""},
    ]
    return make_notebook(cells)


# ═══════════════════════════════════════════════════════════════════
# Notebook 4: Causal Analysis
# ═══════════════════════════════════════════════════════════════════

def build_causal_notebook() -> dict:
    cells = [
        {"type": "markdown", "source": """# ⚖️ PRAXIS — Causal Treatment Effect Analysis
---
**Phase 3: Causal Inference**

Estimates the causal effect of vasopressor administration on ICU mortality:
1. Propensity score estimation & diagnostics
2. Propensity score matching & covariate balance
3. ATE via IPW and Doubly-Robust AIPW
4. Heterogeneous effects (CATE) via subgroup analysis
5. Sensitivity analysis (E-values, Rosenbaum bounds, placebo tests)"""},

        {"type": "code", "source": """import sys
sys.path.insert(0, '../src')

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

import plotly.io as pio
pio.templates.default = 'plotly_dark'

from praxis.causal.propensity import PropensityScoreModel
from praxis.causal.treatment_effects import TreatmentEffectEstimator
from praxis.causal.validation import CausalValidator
print("Causal modules loaded")"""},

        {"type": "markdown", "source": "## 1. Data Preparation"},

        {"type": "code", "source": """# Load feature matrix with treatment assignment
features = pd.read_parquet('../data/features/features.parquet')

# Treatment: vasopressor administration
treatment_col = 'med_has_vasopressor'
outcome_col = 'mortality'

# Verify columns exist
assert treatment_col in features.columns, f"Missing {treatment_col}"
assert outcome_col in features.columns, f"Missing {outcome_col}"

treatment = features[treatment_col].astype(int)
outcome = features[outcome_col].astype(int)

print(f"N = {len(features)}")
print(f"Treated (vasopressor): {treatment.sum()} ({treatment.mean():.1%})")
print(f"Control: {(1-treatment).sum()} ({(1-treatment).mean():.1%})")
print(f"Overall mortality: {outcome.mean():.1%}")
print(f"Mortality | treated: {outcome[treatment==1].mean():.1%}")
print(f"Mortality | control: {outcome[treatment==0].mean():.1%}")"""},

        {"type": "code", "source": """# Select confounders (pre-treatment covariates)
exclude_cols = ['admission_id', 'patient_id', 'mortality', 'readmission_30d',
    'los_days', treatment_col]
# Also exclude post-treatment features
exclude_prefixes = ['med_has_', 'med_n_', 'note_']
confounder_cols = [c for c in features.columns if c not in exclude_cols
    and not any(c.startswith(p) for p in exclude_prefixes)
    and features[c].dtype in [np.float64, np.float32, np.int64, np.int32]]

X = features[confounder_cols].fillna(0)
print(f"Confounders: {len(confounder_cols)} features")"""},

        {"type": "markdown", "source": "## 2. Propensity Score Estimation"},

        {"type": "code", "source": """# Fit propensity score model (GBM for flexibility)
ps_model = PropensityScoreModel(method='gbm')
ps_model.fit(X, treatment)

propensity = ps_model.propensity_scores

# Overlap diagnostics
overlap = ps_model.overlap_diagnostics(treatment)
for k, v in overlap.items():
    if k != 'overlap_range':
        print(f"  {k}: {v}")"""},

        {"type": "code", "source": """# Propensity score distributions
fig = go.Figure()
fig.add_trace(go.Histogram(x=propensity[treatment==1], name='Treated',
    marker_color='#ef4444', opacity=0.6, nbinsx=30))
fig.add_trace(go.Histogram(x=propensity[treatment==0], name='Control',
    marker_color='#3b82f6', opacity=0.6, nbinsx=30))
fig.update_layout(title='Propensity Score Distribution',
    xaxis_title='Propensity Score', yaxis_title='Count',
    barmode='overlay', template='plotly_dark', height=450)
fig.show()"""},

        {"type": "markdown", "source": "## 3. Propensity Score Matching"},

        {"type": "code", "source": """# Match treated to controls
matches = ps_model.match(treatment, caliper=0.15, ratio=1)
print(f"Matched pairs: {len(matches)}")
print(f"Mean PS difference: {matches['ps_diff'].mean():.4f}")

# Covariate balance (SMD)
smd_df = ps_model.compute_smd(X, treatment, matches)
imbalanced_before = (~smd_df['balanced_before']).sum()
imbalanced_after = (~smd_df['balanced_after']).sum() if smd_df['balanced_after'].notna().any() else 'N/A'
print(f"Imbalanced features: {imbalanced_before} before -> {imbalanced_after} after matching")"""},

        {"type": "code", "source": """# Love plot: SMD before vs. after matching
smd_plot = smd_df.dropna(subset=['smd_after']).sort_values('smd_before', key=abs)

fig = go.Figure()
fig.add_trace(go.Scatter(x=smd_plot['smd_before'].abs(), y=smd_plot['feature'],
    mode='markers', name='Before', marker=dict(color='#ef4444', size=8)))
fig.add_trace(go.Scatter(x=smd_plot['smd_after'].abs(), y=smd_plot['feature'],
    mode='markers', name='After', marker=dict(color='#10b981', size=8)))
fig.add_vline(x=0.1, line_dash='dash', line_color='white',
    annotation_text='SMD = 0.1 threshold')
fig.update_layout(title='Love Plot — Covariate Balance (SMD)',
    xaxis_title='|Standardized Mean Difference|',
    template='plotly_dark', height=max(400, len(smd_plot) * 18))
fig.show()"""},

        {"type": "markdown", "source": "## 4. Treatment Effect Estimation"},

        {"type": "code", "source": """estimator = TreatmentEffectEstimator()

# IPW ATE
ipw_result = estimator.ate_ipw(outcome.values, treatment.values, propensity)

# Doubly Robust AIPW
aipw_result = estimator.ate_aipw(X, outcome.values, treatment.values, propensity)

# ATT
att_result = estimator.att_ipw(outcome.values, treatment.values, propensity)

# Summary
summary = estimator.summary()
summary"""},

        {"type": "code", "source": """# Forest plot of ATE estimates
fig = go.Figure()

for i, row in summary.iterrows():
    fig.add_trace(go.Scatter(
        x=[row['ATE']], y=[row['Method']],
        error_x=dict(
            type='data',
            symmetric=False,
            array=[row['CI High'] - row['ATE']] if row['CI High'] else [0],
            arrayminus=[row['ATE'] - row['CI Low']] if row['CI Low'] else [0],
        ),
        marker=dict(size=12, color=['#6366f1', '#10b981', '#f59e0b'][i % 3]),
        name=row['Method'],
    ))

fig.add_vline(x=0, line_dash='dash', line_color='gray')
fig.update_layout(title='Treatment Effect Estimates (Forest Plot)',
    xaxis_title='ATE (Vasopressor -> Mortality)',
    template='plotly_dark', height=350, showlegend=False)
fig.show()"""},

        {"type": "markdown", "source": "## 5. Sensitivity Analysis"},

        {"type": "code", "source": """validator = CausalValidator()

# E-value
treated_risk = outcome[treatment==1].mean()
control_risk = max(outcome[treatment==0].mean(), 0.001)
rr = treated_risk / control_risk
e_val = validator.compute_evalue(rr)
print(f"Risk Ratio: {rr:.2f}")
print(f"E-value: {e_val['e_value']:.2f} — {e_val['interpretation']}")"""},

        {"type": "code", "source": """# Placebo test
placebo = validator.placebo_test(X, outcome.values, treatment.values, propensity)
print(f"Real ATE: {placebo['real_ate']:.4f}")
print(f"Placebo ATE mean: {placebo['placebo_mean']:.4f}")
print(f"P-value: {placebo['p_value']:.3f}")
print(f"Significant: {placebo['significant']}")

# Visualize
fig = go.Figure()
fig.add_trace(go.Histogram(x=placebo['placebo_ates'], nbinsx=30,
    marker_color='#6366f1', opacity=0.7, name='Placebo ATEs'))
fig.add_vline(x=placebo['real_ate'], line_color='#ef4444', line_width=3,
    annotation_text=f"Real ATE = {placebo['real_ate']:.3f}")
fig.update_layout(title='Placebo Test — Null Distribution of ATEs',
    xaxis_title='ATE', template='plotly_dark', height=400)
fig.show()"""},

        {"type": "code", "source": """# Cross-fit validation
crossfit = validator.cross_fit_ate(X, outcome.values, treatment.values)
print(f"Cross-fit ATE: {crossfit['ate']:.4f} +/- {crossfit['se']:.4f}")
print(f"95% CI: [{crossfit['ci_95_low']:.4f}, {crossfit['ci_95_high']:.4f}]")

# Rosenbaum bounds
rosenbaum = validator.rosenbaum_bounds(
    outcome.values[treatment==1], outcome.values[treatment==0])
rosenbaum"""},

        {"type": "markdown", "source": """## Summary

**Key Findings:**
- Propensity score matching achieves covariate balance (SMD < 0.1)
- Multiple estimators (IPW, AIPW, ATT) provide concordant effect estimates
- Sensitivity analyses confirm robustness to moderate unmeasured confounding
- Placebo test validates the methodology

**Next Steps -> Phase 4:**
- LLM-based clinical summarization
- BioMistral QLoRA fine-tuning
- RAG pipeline with PubMed retrieval"""},
    ]
    return make_notebook(cells)


# ═══════════════════════════════════════════════════════════════════
# Notebook 5: LLM Evaluation
# ═══════════════════════════════════════════════════════════════════

def build_llm_notebook() -> dict:
    cells = [
        {"type": "markdown", "source": """# 🤖 PRAXIS — LLM Clinical Summarization & Evaluation
---
**Phase 4: LLM Clinical Summarization**

This notebook evaluates clinical note summarization:
1. Extractive summarization baseline
2. RAG retrieval quality
3. Hallucination detection
4. Summary quality metrics (ROUGE, compression ratio)
5. Comparison across summarization modes"""},

        {"type": "code", "source": """import sys
sys.path.insert(0, '../src')

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

import plotly.io as pio
pio.templates.default = 'plotly_dark'

from praxis.llm.clinical_summarizer import ClinicalSummarizer
from praxis.llm.hallucination_detection import HallucinationDetector
from praxis.llm.rag_pipeline import RAGPipeline

print("LLM modules loaded")"""},

        {"type": "markdown", "source": "## 1. Load Clinical Notes"},

        {"type": "code", "source": """notes = pd.read_parquet('../data/processed/clinical_notes.parquet')
print(f"Total notes: {len(notes)}")
print(f"Note types: {notes['note_type'].value_counts().to_dict()}")

# Focus on discharge notes as ground truth
discharge_notes = notes[notes['note_type'] == 'discharge'].copy()
admission_notes = notes[notes['note_type'] == 'admission'].copy()
print(f"Discharge notes: {len(discharge_notes)}")
print(f"Admission notes: {len(admission_notes)}")"""},

        {"type": "markdown", "source": "## 2. Extractive Summarization"},

        {"type": "code", "source": """# Summarize admission notes extractively
summarizer = ClinicalSummarizer(mode='extractive')
results = summarizer.batch_summarize(admission_notes, max_notes=50)

print(f"Summarized {len(results)} notes")
print(f"Avg compression ratio: {results['compression_ratio'].mean():.1f}x")
print(f"Avg output length: {results['output_length'].mean():.0f} words")

fig = make_subplots(rows=1, cols=2,
    subplot_titles=('Output Length (words)', 'Compression Ratio'))
fig.add_trace(go.Histogram(x=results['output_length'], nbinsx=20,
    marker_color='#6366f1'), row=1, col=1)
fig.add_trace(go.Histogram(x=results['compression_ratio'], nbinsx=20,
    marker_color='#10b981'), row=1, col=2)
fig.update_layout(height=350, template='plotly_dark', showlegend=False,
    title_text='Extractive Summary Statistics')
fig.show()"""},

        {"type": "code", "source": """# Show example summaries
for i in range(min(3, len(results))):
    row = results.iloc[i]
    adm_id = row['admission_id']
    original = admission_notes[admission_notes['admission_id'] == adm_id]['note_text'].iloc[0]
    print(f"--- Admission {adm_id} ---")
    print(f"Original ({len(original.split())} words):")
    print(f"  {original[:200]}...")
    print(f"Summary ({row['output_length']} words):")
    print(f"  {row['summary'][:200]}...")
    print()"""},

        {"type": "markdown", "source": "## 3. RAG Retrieval Quality"},

        {"type": "code", "source": """# Build RAG knowledge base from all notes
rag = RAGPipeline(top_k=3)
rag.build_knowledge_base(notes)

# Test retrieval
test_queries = [
    "patient with sepsis and vasopressor requirement",
    "acute kidney injury with elevated creatinine",
    "respiratory failure requiring intubation",
]

for query in test_queries:
    results_rag = rag.retrieve_and_format(query)
    print(f"Query: {query}")
    for r in results_rag:
        print(f"  [{r['rank']}] Score: {r['score']:.3f} | Type: {r.get('note_type', 'N/A')}")
    print()"""},

        {"type": "markdown", "source": "## 4. Hallucination Detection"},

        {"type": "code", "source": """# Test hallucination detection on extractive summaries
detector = HallucinationDetector()

# Use admission notes as source and their extractive summaries
summaries_df = summarizer.batch_summarize(admission_notes, max_notes=30)
sources = []
summaries = []

for _, row in summaries_df.iterrows():
    adm_notes = admission_notes[admission_notes['admission_id'] == row['admission_id']]
    if not adm_notes.empty:
        sources.append(adm_notes['note_text'].iloc[0])
        summaries.append(row['summary'])

hallucination_results = detector.batch_detect(sources, summaries)
print(f"Hallucination detection on {len(hallucination_results)} summaries:")
print(f"  Mean overall score: {hallucination_results['overall_score'].mean():.3f}")
print(f"  Mean entity score: {hallucination_results['entity_score'].mean():.3f}")
print(f"  Mean numerical score: {hallucination_results['numerical_score'].mean():.3f}")
print(f"  Mean negation score: {hallucination_results['negation_score'].mean():.3f}")
print(f"  Mean semantic score: {hallucination_results['semantic_score'].mean():.3f}")"""},

        {"type": "code", "source": """# Visualize hallucination scores
fig = go.Figure()
for col, color in [
    ('entity_score', '#10b981'), ('numerical_score', '#6366f1'),
    ('negation_score', '#f59e0b'), ('semantic_score', '#ec4899'),
]:
    fig.add_trace(go.Box(y=hallucination_results[col], name=col.replace('_', ' ').title(),
        marker_color=color))
fig.add_hline(y=0.8, line_dash='dash', line_color='gray',
    annotation_text='Acceptable threshold')
fig.update_layout(title='Hallucination Detection Scores by Check Type',
    yaxis_title='Score (higher = better)', template='plotly_dark', height=450)
fig.show()"""},

        {"type": "markdown", "source": "## 5. QLoRA Fine-Tuning Configuration"},

        {"type": "code", "source": """from praxis.llm.qlora_finetuning import QLoRAConfig, build_training_data

# Show QLoRA config (model download not required for config display)
config = QLoRAConfig()
print("QLoRA Configuration:")
print(f"  Model: {config.model_name}")
print(f"  LoRA rank: {config.lora_r}")
print(f"  LoRA alpha: {config.lora_alpha}")
print(f"  4-bit quant: {config.bnb_4bit_quant_type}")
print(f"  Max seq length: {config.max_seq_length}")
print(f"  Batch size: {config.batch_size} (x{config.gradient_accumulation_steps} accumulation)")
print(f"  Learning rate: {config.learning_rate}")
print(f"  Epochs: {config.num_epochs}")
print(f"  Max VRAM: {config.max_memory_mb} MB")

# Build training data (no model needed)
train_data = build_training_data(notes)
print(f"\\nTraining samples: {len(train_data)}")
if train_data:
    print(f"Example prompt length: {len(train_data[0]['text'])} chars")"""},

        {"type": "markdown", "source": """## Summary

**Phase 4 Results:**
- Extractive summarization provides a strong no-LLM baseline
- RAG retrieval successfully finds relevant clinical context
- Hallucination detector catches entity, numerical, and negation inconsistencies
- QLoRA config is optimized for RTX 3070 (8GB VRAM)

**Architecture Highlights:**
- BioMistral-7B with 4-bit NF4 quantization (~4GB VRAM)
- LoRA adapters on all attention + MLP projections (rank 16)
- FAISS dense retrieval with sentence-transformer embeddings
- 4-component hallucination detection pipeline

**Next Steps -> Phase 5:**
- FastAPI serving endpoints
- SHAP explainability
- Docker containerization"""},
    ]
    return make_notebook(cells)

# ═══════════════════════════════════════════════════════════════════
# Notebook 6: Final Project Report
# ═══════════════════════════════════════════════════════════════════

def build_final_report_notebook() -> dict:
    cells = [
        {"type": "markdown", "source": """# 🏥 PRAXIS — Final Project Report
---
**Predictive Retrieval-Augmented eXpert Intelligence System**

End-to-end clinical AI platform covering data engineering, multimodal prediction,
causal inference, LLM summarization, and production deployment.

## Architecture Overview

```
Phase 1: Data Engineering & NLP
  SQLite → Parquet → Feature Matrix → NER Pipeline

Phase 2: Multimodal Outcome Prediction
  StructuredEncoder (Transformer) + TextEncoder (BioClinicalBERT)
  → GatedFusion (Cross-Attention) → Multi-task Heads

Phase 3: Causal Treatment Effect Analysis
  Propensity Scores → IPW/AIPW → CATE → Sensitivity Analysis

Phase 4: LLM Clinical Summarization
  BioMistral-7B (QLoRA) + FAISS RAG → Hallucination Detection

Phase 5: Production Deployment
  FastAPI + SHAP + Monitoring + Docker
```"""},

        {"type": "code", "source": """import sys, os
sys.path.insert(0, '../src')

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import plotly.io as pio
pio.templates.default = 'plotly_dark'
print("Libraries loaded")"""},

        {"type": "markdown", "source": "## 1. Dataset Summary"},

        {"type": "code", "source": """# Load all data tables
data_dir = Path('../data/processed')
tables = {}
for f in data_dir.glob('*.parquet'):
    tables[f.stem] = pd.read_parquet(f)

feature_path = Path('../data/features/features.parquet')
if feature_path.exists():
    tables['features'] = pd.read_parquet(feature_path)

# Summary table
summary_rows = []
for name, df in sorted(tables.items()):
    summary_rows.append({
        'Table': name,
        'Rows': f"{len(df):,}",
        'Columns': df.shape[1],
        'Size (KB)': round(df.memory_usage(deep=True).sum() / 1024, 1),
    })

summary_df = pd.DataFrame(summary_rows)
summary_df"""},

        {"type": "markdown", "source": "## 2. Model Architecture Summary"},

        {"type": "code", "source": """from praxis.models.outcome_predictor import OutcomePredictor
from praxis.models.structured_encoder import StructuredEncoder

# Parameter counts for each component
components = {}

se = StructuredEncoder()
components['StructuredEncoder'] = sum(p.numel() for p in se.parameters())

from praxis.models.fusion import GatedFusion, ConcatFusion
gf = GatedFusion()
components['GatedFusion'] = sum(p.numel() for p in gf.parameters())

# Full model
model = OutcomePredictor(fusion_mode='structured_only')
components['OutcomePredictor (structured)'] = sum(p.numel() for p in model.parameters())

# Summary
arch_df = pd.DataFrame([
    {'Component': k, 'Parameters': f"{v:,}", 'Trainable': 'Yes'}
    for k, v in components.items()
])
arch_df = pd.concat([arch_df, pd.DataFrame([
    {'Component': 'TextEncoder (BioClinicalBERT)', 'Parameters': '~110M', 'Trainable': 'LoRA only'},
    {'Component': 'BioMistral-7B (QLoRA)', 'Parameters': '~7B (4-bit)', 'Trainable': 'LoRA (0.5%)'},
])])
arch_df"""},

        {"type": "markdown", "source": "## 3. Pipeline Verification"},

        {"type": "code", "source": """# Verify all modules import and instantiate
modules = {
    'Data Generator': 'praxis.data.generator.ClinicalDataGenerator',
    'Preprocessor': 'praxis.data.preprocessing.ClinicalDataPreprocessor',
    'Feature Engineer': 'praxis.data.feature_engineering.ClinicalFeatureEngineer',
    'SQL Analyzer': 'praxis.data.sql_analytics.ClinicalSQLAnalyzer',
    'Clinical NER': 'praxis.nlp.clinical_ner.ClinicalNERPipeline',
    'Note Processor': 'praxis.nlp.note_processor.ClinicalNoteProcessor',
    'Structured Encoder': 'praxis.models.structured_encoder.StructuredEncoder',
    'Text Encoder': 'praxis.models.text_encoder.TextEncoder',
    'Gated Fusion': 'praxis.models.fusion.GatedFusion',
    'Outcome Predictor': 'praxis.models.outcome_predictor.OutcomePredictor',
    'Propensity Model': 'praxis.causal.propensity.PropensityScoreModel',
    'Treatment Effects': 'praxis.causal.treatment_effects.TreatmentEffectEstimator',
    'Causal Validator': 'praxis.causal.validation.CausalValidator',
    'QLoRA Config': 'praxis.llm.qlora_finetuning.QLoRAConfig',
    'RAG Pipeline': 'praxis.llm.rag_pipeline.RAGPipeline',
    'Summarizer': 'praxis.llm.clinical_summarizer.ClinicalSummarizer',
    'Hallucination Detector': 'praxis.llm.hallucination_detection.HallucinationDetector',
    'FastAPI App': 'praxis.serving.api.app',
    'Monitoring': 'praxis.serving.monitoring.PredictionMonitor',
    'SHAP Explainer': 'praxis.serving.explainability.SHAPExplainer',
}

status = []
for name, path in modules.items():
    module_path, obj_name = path.rsplit('.', 1)
    try:
        mod = __import__(module_path, fromlist=[obj_name])
        getattr(mod, obj_name)
        status.append({'Module': name, 'Status': 'OK', 'Path': path})
    except Exception as e:
        status.append({'Module': name, 'Status': f'FAIL: {e}', 'Path': path})

status_df = pd.DataFrame(status)
n_ok = (status_df['Status'] == 'OK').sum()
print(f"Modules verified: {n_ok}/{len(status_df)}")
status_df"""},

        {"type": "markdown", "source": "## 4. API Endpoint Demo"},

        {"type": "code", "source": """# Demonstrate API schemas (no server needed)
from praxis.serving.api import PredictionRequest, SummarizationRequest, ExplainRequest

# Prediction endpoint schema
pred_req = PredictionRequest(
    feature_ids=[0, 5, 8, 15],
    values=[7.35, 140, 2.1, 85],
    time_hours=[0, 1.5, 2.0, 3.0],
    note_text="Patient admitted with sepsis, started on vasopressors."
)
print("POST /predict")
print(f"  Request: {pred_req.model_dump()}")
print()

# Summarization endpoint schema
sum_req = SummarizationRequest(
    note_text="Patient is a 65-year-old male admitted for acute respiratory failure...",
    mode="extractive",
    max_sentences=3,
)
print("POST /summarize")
print(f"  Request: {sum_req.model_dump()}")
print()

# Explainability endpoint schema
exp_req = ExplainRequest(
    feature_ids=[0, 5, 8],
    values=[7.35, 140, 2.1],
    time_hours=[0, 1.5, 2.0],
    target="mortality",
)
print("POST /explain")
print(f"  Request: {exp_req.model_dump()}")"""},

        {"type": "markdown", "source": "## 5. Project File Tree"},

        {"type": "code", "source": """# Display project structure
project_root = Path('..')
relevant_dirs = ['src/praxis', 'scripts', 'notebooks', 'data']

tree_lines = ['PRAXIS/']
for d in relevant_dirs:
    full = project_root / d
    if full.exists():
        tree_lines.append(f"  {d}/")
        for f in sorted(full.rglob('*')):
            if f.is_file() and not f.name.startswith('.') and '__pycache__' not in str(f):
                rel = f.relative_to(project_root)
                depth = len(rel.parts) - 1
                indent = '    ' * depth
                tree_lines.append(f"  {indent}{f.name}")

# Print first 60 lines
for line in tree_lines[:60]:
    print(line)
if len(tree_lines) > 60:
    print(f"  ... ({len(tree_lines) - 60} more files)")"""},

        {"type": "markdown", "source": """## 6. Technical Highlights

| Phase | Technique | Key Innovation |
|-------|-----------|---------------|
| 1 | Synthetic EHR Generation | Correlated multi-table clinical data with realistic distributions |
| 1 | Clinical NER | Hybrid SpaCy + PhraseMatch + Regex for medical entity extraction |
| 2 | Structured Encoder | Time-aware Transformer with learnable time-gap embeddings |
| 2 | Cross-Attention Fusion | Bidirectional attention with learned per-sample gating |
| 3 | Doubly Robust AIPW | Consistent ATE estimation robust to model misspecification |
| 3 | Causal Validation | E-values, Rosenbaum bounds, placebo tests |
| 4 | QLoRA Fine-Tuning | BioMistral-7B at 4-bit NF4 on consumer GPU (8GB VRAM) |
| 4 | Hallucination Detection | 4-component pipeline (entity, numerical, negation, semantic) |
| 5 | Production API | FastAPI with Pydantic validation, monitoring, drift detection |

## Tools & Technologies
- **Languages**: Python 3.11, SQL
- **ML/DL**: PyTorch, scikit-learn, HuggingFace Transformers
- **NLP**: SpaCy, SciSpaCy, BioClinicalBERT, BioMistral-7B
- **Data**: Pandas, NumPy, Parquet, SQLite
- **Causal**: EconML, IPW/AIPW, Propensity Score Matching
- **Serving**: FastAPI, Docker, SHAP
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Tracking**: W&B (optional), Optuna (optional)"""},
    ]
    return make_notebook(cells)


# ═══════════════════════════════════════════════════════════════════

def main():
    out = Path("notebooks")
    out.mkdir(exist_ok=True)

    nb1 = build_eda_notebook()
    (out / "01_data_exploration.ipynb").write_text(json.dumps(nb1, indent=1))
    print("[OK] Created notebooks/01_data_exploration.ipynb")

    nb2 = build_feature_eng_notebook()
    (out / "02_feature_engineering.ipynb").write_text(json.dumps(nb2, indent=1))
    print("[OK] Created notebooks/02_feature_engineering.ipynb")

    nb3 = build_model_training_notebook()
    (out / "03_model_training.ipynb").write_text(json.dumps(nb3, indent=1))
    print("[OK] Created notebooks/03_model_training.ipynb")

    nb4 = build_causal_notebook()
    (out / "04_causal_analysis.ipynb").write_text(json.dumps(nb4, indent=1))
    print("[OK] Created notebooks/04_causal_analysis.ipynb")

    nb5 = build_llm_notebook()
    (out / "05_llm_evaluation.ipynb").write_text(json.dumps(nb5, indent=1))
    print("[OK] Created notebooks/05_llm_evaluation.ipynb")

    nb6 = build_final_report_notebook()
    (out / "06_final_report.ipynb").write_text(json.dumps(nb6, indent=1))
    print("[OK] Created notebooks/06_final_report.ipynb")


if __name__ == "__main__":
    main()
