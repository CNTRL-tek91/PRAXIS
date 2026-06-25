<div align="center">

# PRAXIS

**Predictive Retrieval-Augmented eXpert Intelligence System**

A clinical AI platform for ICU outcome prediction, causal treatment-effect analysis, and LLM-powered clinical note summarization.

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

</div>

## Why I built this

Most student machine learning projects stop at a notebook with a single model. I wanted one project that covers the whole lifecycle, so I could practice and demonstrate data engineering, deep learning, causal inference, large language models, and deployment together in a realistic setting. PRAXIS is the result. Everything runs on a single consumer GPU, and all of the data is synthetic, so there is no patient privacy concern.

## What it does

PRAXIS is organized as five connected stages.

1. **Data engineering and clinical NLP.** A generator builds a synthetic MIMIC-IV-style database, a preprocessor cleans and validates it, and a feature pipeline turns the raw events into a 306-column matrix. A small clinical NER component extracts medications, procedures, and lab values from the notes.
2. **Multimodal outcome prediction.** A time-aware Transformer encodes the irregularly sampled vitals and labs, BioClinicalBERT encodes the clinical text, and a cross-attention fusion layer combines them to predict mortality, 30-day readmission, and length of stay.
3. **Causal inference.** Instead of stopping at correlation, this stage estimates the causal effect of vasopressor treatment on ICU mortality using inverse-probability weighting, doubly-robust AIPW, and Causal Forests, then stress-tests the result with E-values, Rosenbaum bounds, and placebo tests.
4. **LLM clinical summarization.** BioMistral-7B is fine-tuned with 4-bit QLoRA to summarize patient notes, grounded by a FAISS retrieval step and checked by a four-part hallucination detector.
5. **Production serving.** A FastAPI service exposes prediction, summarization, and explanation endpoints, with SHAP explanations, drift monitoring, and a Docker image for deployment.

## Architecture

```
Stage 1  Data + NLP      Generator -> Preprocessor -> 306-feature matrix -> Clinical NER
Stage 2  Prediction      Time-aware Transformer + BioClinicalBERT -> Cross-attention fusion -> Multi-task heads
Stage 3  Causal          Propensity scores -> IPW / AIPW / Causal Forest -> Sensitivity tests
Stage 4  LLM             BioMistral-7B (QLoRA) -> FAISS RAG -> Hallucination detection
Stage 5  Serving         FastAPI -> SHAP -> Drift monitor -> Docker
```

## Dataset

The synthetic dataset follows the MIMIC-IV schema. It is generated from a fixed random seed, so anyone can recreate it.

| Table | Records | Description |
|-------|---------|-------------|
| Patients | 10,000 | Demographics, BMI, insurance |
| Admissions | 30,356 | ICU stays with outcomes |
| Labs | 1,036,686 | 15 lab types (CBC, BMP, LFT, coagulation) |
| Vitals | 2,073,372 | 6 vital signs (HR, BP, SpO2, etc.) |
| Medications | 124,437 | Antibiotics, vasopressors, sedatives |
| Diagnoses | 70,334 | ICD-10 coded conditions |
| Clinical Notes | 185,079 | Admission, progress, and discharge notes |
| **Total** | **3,560,620** | |

Outcome rates: mortality 7.4 percent, 30-day readmission 17.6 percent, median length of stay 4.5 days.

> The generated database and parquet files are large, so they are not committed to the repository. Running `scripts/generate_data.py` recreates them in a couple of minutes.

## Models

**Structured encoder.** A Transformer with learnable time-gap embeddings, so it can handle vitals and labs that arrive at irregular intervals rather than on a fixed grid. It produces a 256-dimensional admission representation through attention pooling.

**Cross-attention fusion.** A bidirectional cross-attention block with a learned per-patient gate that decides how much to trust the structured signal versus the text. I also include structured-only, text-only, and concatenation baselines for ablation.

**Causal analysis.** IPW, doubly-robust AIPW, and a Causal Forest for heterogeneous effects, validated with E-values, Rosenbaum bounds, placebo permutation tests, and cross-fit estimation.

**LLM pipeline.** BioMistral-7B with 4-bit NF4 quantization (QLoRA), which keeps the memory footprint near 4 GB through gradient checkpointing and a paged 8-bit optimizer. Retrieval uses FAISS over sentence-transformer embeddings, and a four-part detector checks entity grounding, numeric consistency, negation, and semantic similarity.

## Results

Full training ran on 30,356 admissions on an NVIDIA RTX 3070 (8 GB).

| Task | Metric | Value |
|------|--------|-------|
| Length of stay | MAE | 0.40 days |
| Length of stay | RMSE | 1.23 days |
| Length of stay | R-squared | up to 0.96 |
| 30-day readmission | AUROC | 0.51 |
| Mortality (time-series Transformer) | AUROC | 0.58 |
| Mortality (tabular baselines) | AUROC | 1.00 |

A note on the perfect baseline score: the tabular models score 1.00 because the engineered feature matrix contains aggregates that are directly predictive of the synthetic mortality label by construction. The Transformer works from the raw event sequences without those precomputed aggregates, which is a harder and more realistic task. On real MIMIC-IV data the gap would close, and I kept the honest number here rather than hide it.

Training details: 10 epochs with early stopping, about 1.4 million trainable parameters, and 73.9 minutes of wall-clock training time.

## Tech stack

| Area | Tools |
|------|-------|
| Languages | Python, SQL |
| Deep learning | PyTorch, scikit-learn, Hugging Face Transformers |
| NLP and models | spaCy, BioClinicalBERT, BioMistral-7B |
| Data | Pandas, NumPy, Parquet, SQLite |
| Causal inference | EconML, statsmodels, propensity score matching |
| LLM and retrieval | PEFT (QLoRA), bitsandbytes, FAISS, sentence-transformers |
| Serving and MLOps | FastAPI, Docker, MLflow, Weights and Biases, ONNX |
| Explainability and viz | SHAP, Plotly, Matplotlib, Seaborn |

## Quick start

```bash
git clone https://github.com/CNTRL-tek91/PRAXIS.git
cd PRAXIS

conda create -n praxis python=3.11 -y
conda activate praxis
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Generate the synthetic dataset (about 2 minutes)
python scripts/generate_data.py --n-patients 10000

# Train the baselines and the Transformer
python scripts/train_model.py

# Serve the API
uvicorn praxis.serving.api:app --host 0.0.0.0 --port 8000
```

API endpoints: `/health`, `/metrics`, `/predict`, `/summarize`, `/explain`.

## Project structure

```
PRAXIS/
├── src/praxis/
│   ├── data/        Generation, preprocessing, feature engineering, SQL analytics
│   ├── nlp/         Clinical NER and note processing
│   ├── models/      Encoders, fusion, multi-task heads, training loop
│   ├── causal/      Propensity scores, treatment effects, sensitivity tests
│   ├── llm/         QLoRA fine-tuning, RAG, summarization, hallucination checks
│   └── serving/     FastAPI app, monitoring, SHAP explainability
├── notebooks/       Six staged notebooks from exploration to final report
├── scripts/         Data generation, training, verification
├── Dockerfile
├── requirements.txt
└── pyproject.toml
```

## A note on the repository

The generated data, model checkpoints, and result artifacts are not tracked in git because of their size. The scripts above recreate everything from scratch.

## License

Released under the MIT License. See [LICENSE](LICENSE).

Built by Kcey Stadalman.
